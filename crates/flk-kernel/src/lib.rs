//! `kernel_v2`: Single-Value-Domain Lean 4 Type Checker.
//!
//! Architecture highlights:
//! - **Hot/Cold separation**: Compact 8-byte hot `SrcExpr` over untouched
//!   `GlobalArena` cold tables (`cold_binders`, `BinderInfo`, `names`).
//! - **Unified persistent `Val` domain**: Zero `ExprPool <-> NbeArena` readback
//!   or rollback churn; `infer`, `check`, `whnf`, `eq`, `quot`, and `inductive`
//!   all execute in one hash-consed `Val` space.
//! - **Zero-hash flat `Memo[v]`**: 20-byte parallel array storing
//!   `{ty, core, wh, delta, top}` indexed directly by `V = u32`.
//! - **Hybrid stack execution**: Inline telescope/chain peeling (`Let`/`Lam`/`Pi`/`App`)
//!   plus native recursion for shallow depths (`< 256`) and heap-backed iterative
//!   fallback for deep trees, keeping stack usage safe on Windows and WASM32.
//! - **Parallel inductive & declaration verification**: Lock-free group chunk
//!   scheduler over immutable `ProgramView<'a>` with zero serial Stage 1 bottleneck.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

pub(crate) use flk_ir::arena;
pub(crate) use flk_ir::types;
pub use flk_ir::nat_fast;

pub use self::readback::{format_level, pretty_print_expr, PrettyPrinter};
pub mod builtins_pin;
mod capture;
mod compute;
pub mod decl;
mod equality;
mod index;
mod inductive;
mod infer;
pub mod level;
mod locals;
mod nat;
mod quot;
mod readback;
mod reduce;
mod source;

/// Policy governing `unsafe`/`partial` declarations and compiler-trust axioms.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CheckPolicy {
    /// Strict Arena semantics (default for `.ndjson` and `check_arena`):
    /// - `unsafe` / `partial` declarations -> `KernelOutcome::Rejected` (exit 1)
    /// - `Lean.trustCompiler` / `ofReduceBool` / `ofReduceNat` -> `KernelOutcome::Declined` (exit 2)
    #[default]
    StrictArena,
    /// Real Lean library (`.olean`) semantics:
    /// - All safe declarations (`Safe Definition`, `Theorem`, `Safe Opaque`, `Safe Axiom`,
    ///   `Safe Inductive`, `Quot`) undergo full kernel verification.
    /// - `Lean.trustCompiler` / `ofReduceBool` / `ofReduceNat` have their types verified and
    ///   are counted in `CheckStats::trust_axioms`.
    /// - `Partial` definitions have their types and bodies verified and remain opaque.
    ///   Lean's compiler-only recursive implementations are invisible to logical declarations.
    ///   Their signatures and bodies are checked in a temporary implementation-only environment.
    /// - `Unsafe` declarations (`is_unsafe` / `DefinitionSafety::Unsafe`) are skipped during
    ///   body verification (counted in `CheckStats::unsafe_skipped`) and remain invisible to
    ///   safe declarations.
    OleanLibrary,
}

use std::ops::{Deref, DerefMut};
#[cfg(feature = "native-io")]
use std::sync::{
    atomic::{AtomicU32, AtomicUsize, Ordering},
    Condvar, Mutex,
};
use std::time::Duration;
#[cfg(feature = "native-io")]
use std::time::Instant;

use num_bigint::BigUint;
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

use crate::arena::intern::{ArenaCheckpoint, GlobalArena, InductiveBlockSpan};
use self::decl::{
    check_header_without_dup, check_reexport_and_upgrade_cycles, check_wave_theorem_cycles,
    collect_unit_direct_deps, decl_unit_span, map_kernel_outcome, prefix_decl_name,
    validate_extra_theorems_against_arena, CacheStats, CheckConfig, CheckStats,
    ElidedDepsCheckpoint, ElidedProofDepGraph,
};
use crate::types::{
    ConstructorInfo, Decl, DeclId, ExprId, ExprTag, FVarId, InductiveInfo, KernelError,
    KernelOutcome, NameId, RecursorInfo,
};

use self::capture::Captures;
use self::compute::{ComputeScratch, SharedNaturals};
use self::index::{fold, mix, Index, ValueCache};
use self::level::{Levels, U};
use self::locals::{absent, mark, merge};
use self::nat::Primitives;
use self::readback::format_name;
use self::source::{
    DeclEntry, DeclKind, List, Name, OwnedFullCheckpoint, OwnedProgram, ProgramView, BVAR_MASK, E,
    NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64, PARTIAL_BIT, SKIPPED_UNSAFE, TAG_APP, TAG_BVAR,
    TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};

pub(crate) type V = u32;
pub(crate) type Env = u32;

/// High bit distinguishing:
/// - In `Scope(tag, body)`: `tag & ABS != 0` => abstracted local `x = tag & !ABS`;
///   `tag & ABS == 0` => delayed source expression `e = tag` with `env = body`.
/// - In `Memo::ty`: `ty & ABS != 0` => conversion-only `known_type` (cannot bypass `infer`).
/// - In `Val::Local(id, _)`: `id & ABS != 0` => unconditionally unique local token.
/// - In `Val::Big(idx)`: `idx & ABS != 0` => source `GlobalArena::cold_bignats[idx & !ABS]`.
pub(crate) const ABS: u32 = 1 << 31;

/// Maximum native Rust recursion depth before switching to heap-backed iteration.
/// Keeps peak stack usage well under 1 MiB in release (Windows/WASM-safe) and
/// under 2 MiB in unoptimized debug test threads.
#[cfg(debug_assertions)]
pub(crate) const NATIVE_DEPTH_LIMIT: u32 = 20;
#[cfg(not(debug_assertions))]
pub(crate) const NATIVE_DEPTH_LIMIT: u32 = 96;

/// Hard cap on native OS-stack recursion (`self.depth`) to prevent `SIGABRT` stack
/// overflow across mutually recursive subsystems even under default 1–8 MiB stacks.
#[cfg(debug_assertions)]
pub(crate) const MAX_NATIVE_OS_DEPTH: u32 = 128;
#[cfg(not(debug_assertions))]
pub(crate) const MAX_NATIVE_OS_DEPTH: u32 = 1024;

/// Hard semantic depth cap (even on heap-backed iteration) to guard pathological inputs.
pub(crate) const MAX_SEMANTIC_DEPTH: u32 = 65_536;

/// Stack-inline small argument list (zero unsafe, zero external crates).
#[derive(Clone, Debug)]
pub(crate) enum SmallArgs {
    Inline { buf: [V; 8], len: u8 },
    Heap(Vec<V>),
}

impl Default for SmallArgs {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmallArgs {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self::Inline {
            buf: [0; 8],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn from_slice(xs: &[V]) -> Self {
        if xs.len() <= 8 {
            let mut buf = [0u32; 8];
            buf[..xs.len()].copy_from_slice(xs);
            Self::Inline {
                buf,
                len: xs.len() as u8,
            }
        } else {
            Self::Heap(xs.to_vec())
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, v: V) {
        match self {
            Self::Inline { buf, len } => {
                let l = *len as usize;
                if l < 8 {
                    buf[l] = v;
                    *len = (l + 1) as u8;
                } else {
                    let mut vec = Vec::with_capacity(16);
                    vec.extend_from_slice(buf);
                    vec.push(v);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.push(v),
        }
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, xs: &[V]) {
        if xs.is_empty() {
            return;
        }
        match self {
            Self::Inline { buf, len } => {
                let l = *len as usize;
                if l + xs.len() <= 8 {
                    buf[l..l + xs.len()].copy_from_slice(xs);
                    *len = (l + xs.len()) as u8;
                } else {
                    let mut vec = Vec::with_capacity((l + xs.len()).max(16));
                    vec.extend_from_slice(&buf[..l]);
                    vec.extend_from_slice(xs);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.extend_from_slice(xs),
        }
    }

    #[inline]
    pub(crate) fn to_vec(&self) -> Vec<V> {
        self.deref().to_vec()
    }
}

impl Deref for SmallArgs {
    type Target = [V];

    #[inline(always)]
    fn deref(&self) -> &[V] {
        match self {
            Self::Inline { buf, len } => &buf[..(*len as usize)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl DerefMut for SmallArgs {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [V] {
        match self {
            Self::Inline { buf, len } => &mut buf[..(*len as usize)],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct V2Diagnostic {
    pub(crate) code: &'static str,
    pub(crate) detail: String,
}

#[derive(Clone, Debug)]
pub(crate) enum V2ErrorKind {
    Invalid(V2Diagnostic),
    Declined(String),
}

/// Thin 1-word cold error type (`BudgetExhausted` uses the `Box` null-pointer niche)
/// so `R<V> = Result<V, V2Error>` fits in 2 registers (`<= 16` bytes on 64-bit).
#[derive(Clone, Debug)]
pub(crate) enum V2Error {
    Boxed(Box<V2ErrorKind>),
    BudgetExhausted,
}

impl V2Error {
    #[cold]
    #[inline(never)]
    pub(crate) fn invalid(code: &'static str, detail: impl Into<String>) -> Self {
        Self::Boxed(Box::new(V2ErrorKind::Invalid(V2Diagnostic {
            code,
            detail: detail.into(),
        })))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn declined(detail: impl Into<String>) -> Self {
        Self::Boxed(Box::new(V2ErrorKind::Declined(detail.into())))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn at(self, decl_name: &str) -> Self {
        match self {
            Self::Boxed(mut kind) => {
                match &mut *kind {
                    V2ErrorKind::Invalid(d) => {
                        let mut err = KernelError::new(d.code, std::mem::take(&mut d.detail));
                        prefix_decl_name(&mut err, decl_name);
                        d.detail = err.detail;
                    }
                    V2ErrorKind::Declined(msg) => {
                        *msg = format!("[decl={decl_name}] {msg}");
                    }
                }
                Self::Boxed(kind)
            }
            Self::BudgetExhausted => Self::BudgetExhausted,
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_outcome(self) -> KernelOutcome {
        match self {
            Self::Boxed(kind) => match *kind {
                V2ErrorKind::Invalid(d) => {
                    KernelOutcome::Rejected(KernelError::new(d.code, d.detail))
                }
                V2ErrorKind::Declined(s) => KernelOutcome::Declined(s),
            },
            Self::BudgetExhausted => KernelOutcome::Declined("speculation budget exhausted".into()),
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_kernel_error(self) -> KernelError {
        match self {
            Self::Boxed(kind) => match *kind {
                V2ErrorKind::Invalid(d) => KernelError::new(d.code, d.detail),
                V2ErrorKind::Declined(msg) => KernelError::new("DECLINED", msg),
            },
            Self::BudgetExhausted => KernelError::new("BUDGET", "budget exhausted"),
        }
    }
}

pub(crate) type R<T> = Result<T, V2Error>;

const _: () = assert!(std::mem::size_of::<V2Error>() == std::mem::size_of::<usize>());
const _: () = assert!(std::mem::size_of::<R<V>>() <= 16);

/// Either a delayed source closure `Scope(body_src_e, env)` (`0 & ABS == 0`),
/// or a checked value abstracted over a local `Scope(ABS | local_v, body_v)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Scope(pub(crate) u32, pub(crate) u32);

/// Unified hash-consed kernel value node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Val {
    Sort(U),
    Local(u32, V),
    Const(Name, List),
    App(V, u32, u32),
    Pi(V, Scope),
    Lam(V, Scope),
    Let(V, V, V),
    Proj(Name, u32, V),
    Small(u64),
    Big(u32),
    Str(u32),
}

/// Persistent lexical environment node with 8-way inline jump table (`jump[0] = self`,
/// `jump[1] = parent`, `jump[8] = 8th ancestor`) for O(1) near `BVar` lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Binding {
    pub(crate) slot: V,
    pub(crate) sub: u32,
    pub(crate) jump: [Env; 9],
    pub(crate) pad: Env,
    pub(crate) top: u32,
}

/// 24-byte zero-hash flat per-value memoization slot indexed directly by `V`.
/// `src` records the first-seen enclosing `Lam`/`Pi` `ExprId` (`u32::MAX` if none)
/// for cold-path binder diagnostics without breaking `Val` alpha-equivalence hash-consing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Memo {
    pub(crate) ty: V,
    pub(crate) core: V,
    pub(crate) wh: V,
    pub(crate) delta: V,
    pub(crate) top: u32,
    pub(crate) src: E,
}

impl Default for Memo {
    #[inline(always)]
    fn default() -> Self {
        Self {
            ty: 0,
            core: 0,
            wh: 0,
            delta: 0,
            top: 0,
            src: u32::MAX,
        }
    }
}

const _: () = assert!(std::mem::size_of::<Memo>() == 24);

pub(crate) struct Heap {
    pub(crate) val: Vec<Val>,
    pub(crate) args: Vec<V>,
    pub(crate) memo: Vec<Memo>,
    pub(crate) ids: Index,
    pub(crate) env: Vec<Binding>,
    pub(crate) roots: Vec<Env>,
    pub(crate) captures: Captures,
    pub(crate) eids: Index,
    pub(crate) eval: ValueCache,
    pub(crate) replaced: Map<(V, V, V), V>,
    pub(crate) big: Vec<BigUint>,
    pub(crate) big_bytes: usize,
    pub(crate) equal: Map<(V, V), bool>,
    pub(crate) checked_binders: Map<V, V>,
    pub(crate) levels: Levels,
    pub(crate) unique: u32,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

impl Heap {
    pub(crate) fn new() -> Self {
        let mut s = Self {
            val: Vec::with_capacity(4096),
            args: Vec::with_capacity(8192),
            memo: Vec::with_capacity(4096),
            ids: Index::default(),
            env: Vec::with_capacity(2048),
            roots: Vec::with_capacity(64),
            captures: Captures::default(),
            eids: Index::default(),
            eval: ValueCache::default(),
            replaced: Map::default(),
            big: Vec::new(),
            big_bytes: 0,
            equal: Map::default(),
            checked_binders: Map::default(),
            levels: Levels::new(),
            unique: 0,
        };
        s.init();
        s
    }

    fn init(&mut self) {
        // ID 0: reserved empty sentinel (`Sort(0)` never returned by `v()`).
        self.val.push(Val::Sort(0));
        self.memo.push(Memo::default());
        // ID 1: canonical `Sort(0)` (`Prop`), also used as the closed unused-slot pad.
        let _ = self.ids.insert(&self.val, Val::Sort(0));
        self.val.push(Val::Sort(0));
        self.memo.push(Memo::default());
        // Env 0: empty root environment with empty universe substitution `sub = 0`.
        self.roots.push(0);
        self.env.push(Binding {
            slot: 0,
            jump: [0; 9],
            sub: 0,
            pad: 0,
            top: 0,
        });
    }

    pub(crate) fn clear(&mut self) {
        if self.val.len() > 524_288 || self.env.len() > 524_288 {
            *self = Self::new();
            return;
        }
        self.env.clear();
        if self.env.capacity() > 131_072 {
            self.env.shrink_to(16_384);
        }
        self.val.clear();
        if self.val.capacity() > 262_144 {
            self.val.shrink_to(32_768);
        }
        self.memo.clear();
        if self.memo.capacity() > 262_144 {
            self.memo.shrink_to(32_768);
        }
        self.args.clear();
        if self.args.capacity() > 262_144 {
            self.args.shrink_to(32_768);
        }
        self.ids.clear_and_shrink(262_144);
        self.eids.clear_and_shrink(262_144);
        self.eval.clear();
        self.roots.clear();
        if self.roots.capacity() > 1_024 {
            self.roots.shrink_to(64);
        }
        self.captures.clear();
        if self.replaced.capacity() > 4_096 {
            self.replaced = Map::default();
        } else {
            self.replaced.clear();
        }
        self.big_bytes = 0;
        self.big.clear();
        if self.big.capacity() > 1_024 {
            self.big.shrink_to(64);
        }
        if self.equal.capacity() > 4_096 {
            self.equal = Map::default();
        } else {
            self.equal.clear();
        }
        if self.checked_binders.capacity() > 4_096 {
            self.checked_binders = Map::default();
        } else {
            self.checked_binders.clear();
        }
        self.levels = Levels::new();
        self.unique = 0;
        self.init();
    }

    #[inline]
    pub(crate) fn maybe_clear(&mut self) {
        if self.val.len() > 262_144
            || self.env.len() > 262_144
            || self.eval.len() > 650_000
            || self.big_bytes > (16 << 20)
        {
            self.clear();
        }
    }
}

pub(crate) struct Check<'a> {
    pub(crate) p: &'a ProgramView<'a>,
    pub(crate) h: Heap,
    pub(crate) compute: ComputeScratch,
    pub(crate) limit: u32,
    pub(crate) allow_partials: bool,
    pub(crate) prim: Primitives,
    pub(crate) naturals: &'a SharedNaturals,
    pub(crate) depth: u32,
    pub(crate) steps: u64,
    pub(crate) budget: u64,
    /// Cold free-variable environment bound ONLY during `V2Transaction` elaborator/LSP queries.
    /// Always `None` during declaration/module checking so `TAG_FVAR` strictly fails with `LOOSE_FVAR`.
    pub(crate) fvar_vals: Option<Map<u32, V>>,
}

impl<'a> Check<'a> {
    pub(crate) fn new(p: &'a ProgramView<'a>, prim: Primitives, naturals: &'a SharedNaturals) -> Self {
        Self {
            p,
            h: Heap::new(),
            compute: ComputeScratch::default(),
            limit: 0,
            allow_partials: false,
            prim,
            naturals,
            depth: 0,
            steps: 0,
            budget: u64::MAX,
            fvar_vals: None,
        }
    }

    #[inline(always)]
    pub(crate) fn big(&self, i: u32) -> &BigUint {
        if (i & ABS) != 0 {
            &self.p.big[(i & !ABS) as usize]
        } else {
            &self.h.big[i as usize]
        }
    }

    #[inline(always)]
    pub(crate) fn node(&self, v: V) -> Val {
        self.h.val[v as usize]
    }

    #[inline(always)]
    pub(crate) fn top(&self, v: V) -> u32 {
        self.h.memo[v as usize].top
    }

    #[inline(always)]
    pub(crate) fn scope_top(&self, s: Scope) -> u32 {
        if (s.0 & ABS) != 0 {
            merge(self.top(s.1), self.top(s.0 & !ABS))
        } else {
            self.h.env[s.1 as usize].top
        }
    }

    #[inline(always)]
    pub(crate) fn v(&mut self, t: Val) -> V {
        if let Some(existing) = self.h.ids.insert(&self.h.val, t) {
            return existing;
        }
        let id = self.h.val.len();
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let top = match t {
            Val::Local(i, ty) => merge(self.top(ty), mark(i)),
            Val::App(..) => unreachable!("App nodes must be created via reg()"),
            Val::Proj(_, _, x) => self.top(x),
            Val::Pi(d, s) | Val::Lam(d, s) => merge(self.top(d), self.scope_top(s)),
            Val::Let(d, x, b) => merge(merge(self.top(d), self.top(x)), self.top(b)),
            Val::Sort(_) | Val::Const(..) | Val::Small(_) | Val::Big(_) | Val::Str(_) => 0,
        };
        self.h.memo.push(Memo {
            top,
            ..Memo::default()
        });
        self.h.val.push(t);
        id as V
    }

    #[inline(always)]
    pub(crate) fn app(&mut self, f: V, arg: V) -> V {
        self.apps(f, &[arg])
    }

    #[inline(always)]
    pub(crate) fn apps(&mut self, f: V, xs: &[V]) -> V {
        if xs.is_empty() {
            return f;
        }
        if let Val::App(g, ..) = self.node(f) {
            let mut args = self.args(f);
            args.extend_from_slice(xs);
            return self.reg(g, &args);
        }
        self.reg(f, xs)
    }

    #[inline(always)]
    fn fixed<const N: usize>(&mut self, f: V, xs: &[V; N]) -> V {
        if matches!(self.node(f), Val::App(..)) {
            return self.apps(f, xs);
        }
        self.reg(f, xs)
    }

    #[inline(always)]
    pub(crate) fn reg(&mut self, f: V, xs: &[V]) -> V {
        let mut h = f;
        for &x in xs {
            h = fold(h, x);
        }
        let n = u32::try_from(xs.len()).expect("application arity overflow");
        let vals = &self.h.val;
        let args = &self.h.args;
        let id = vals.len();
        if let Some(existing) = self.h.ids.register(id, mix(h, n), |j| {
            matches!(vals[j], Val::App(g, start, k)
                if f == g && n == k && *xs == args[start as usize..][..k as usize])
        }) {
            return existing;
        }
        let mut top = self.top(f);
        for &x in xs {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = u32::try_from(self.h.args.len()).expect("argument slice offset overflow");
        self.h.args.extend_from_slice(xs);
        self.h.val.push(Val::App(f, start, n));
        self.h.memo.push(Memo {
            top,
            ..Memo::default()
        });
        id as V
    }

    #[inline(always)]
    pub(crate) fn head(&self, v: V) -> V {
        if let Val::App(f, ..) = self.node(v) {
            f
        } else {
            v
        }
    }

    #[inline(always)]
    pub(crate) fn slice(&self, v: V) -> &[V] {
        if let Val::App(_, start, n) = self.node(v) {
            &self.h.args[start as usize..][..n as usize]
        } else {
            &[]
        }
    }

    #[inline(always)]
    pub(crate) fn args(&self, v: V) -> SmallArgs {
        SmallArgs::from_slice(self.slice(v))
    }

    /// Allocate an unconditionally unique local variable (inductive/alpha paths).
    #[inline]
    pub(crate) fn local(&mut self, ty: V) -> V {
        self.h.unique = self.h.unique.checked_add(1).expect("unique local counter overflow");
        self.v(Val::Local(ABS | self.h.unique, ty))
    }

    /// Allocate a deterministic reusable eigen-variable avoiding all slots in `top` and `domain`.
    #[inline(always)]
    pub(crate) fn eigen(&mut self, domain: V, top: u32) -> V {
        let used = merge(top, self.top(domain));
        self.v(Val::Local(locals::fresh(used, domain), domain))
    }

    #[inline]
    pub(crate) fn abstract_pi(&mut self, x: V, body: V) -> V {
        let Val::Local(_, ty) = self.node(x) else {
            unreachable!("abstract_pi requires Local")
        };
        self.v(Val::Pi(ty, Scope(ABS | x, body)))
    }

    #[inline]
    pub(crate) fn abstract_lam(&mut self, x: V, body: V) -> V {
        let Val::Local(_, ty) = self.node(x) else {
            unreachable!("abstract_lam requires Local")
        };
        self.v(Val::Lam(ty, Scope(ABS | x, body)))
    }

    pub(crate) fn pis(&mut self, xs: &[V], mut body: V) -> V {
        for &x in xs.iter().rev() {
            body = self.abstract_pi(x, body);
        }
        body
    }

    pub(crate) fn lams(&mut self, xs: &[V], mut body: V) -> V {
        for &x in xs.iter().rev() {
            body = self.abstract_lam(x, body);
        }
        body
    }

    #[inline(always)]
    fn binding(&mut self, b: Binding) -> Env {
        let id = Env::try_from(self.h.env.len()).expect("environment table overflow");
        self.h.env.push(b);
        id
    }

    pub(crate) fn root(&mut self, params: List, us: List) -> Env {
        if params == 0 && us == 0 {
            return 0;
        }
        let sub = self.h.levels.bind(params, us);
        if self.h.roots.len() <= sub as usize {
            let id = self.h.env.len() as Env;
            let env = self.binding(Binding {
                slot: 0,
                jump: [id; 9],
                sub,
                pad: 0,
                top: 0,
            });
            self.h.roots.resize(sub as usize + 1, 0);
            self.h.roots[sub as usize] = env;
            return env;
        }
        self.h.roots[sub as usize]
    }

    pub(crate) fn fresh(&mut self, d: DeclEntry) -> (List, Env) {
        let args = self.h.levels.fresh(self.p, d.params);
        (args, self.root(d.params, args))
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, env: Env, x: V) -> Env {
        if x == 1 {
            let v = self.h.env[env as usize].pad;
            if v != 0 {
                return v;
            }
        } else {
            let key = u64::from(x) | (u64::from(env) << 32);
            let hash = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32;
            let nodes = &self.h.env;
            if let Some(id) = self.h.eids.register(nodes.len(), hash, |i| {
                nodes[i].jump[1] == env && nodes[i].slot == x
            }) {
                return id;
            }
        }
        let next_id = self.h.env.len() as Env;
        let parent = self.h.env[env as usize];
        let jump = [
            next_id,
            env,
            parent.jump[1],
            parent.jump[2],
            parent.jump[3],
            parent.jump[4],
            parent.jump[5],
            parent.jump[6],
            parent.jump[7],
        ];
        let b = Binding {
            slot: x,
            sub: parent.sub,
            jump,
            pad: 0,
            top: merge(parent.top, self.top(x)),
        };
        if x == 1 {
            self.h.env[env as usize].pad = next_id;
        }
        self.binding(b)
    }

    #[inline(always)]
    pub(crate) fn extend(&mut self, env: Env, x: V, body: E) -> Env {
        match self.p.uses[body as usize] & BVAR_MASK {
            0 => self.h.roots[self.h.env[env as usize].sub as usize],
            mask if (mask & 1) == 0 => self.push(env, 1),
            _ => self.push(env, x),
        }
    }

    #[inline(always)]
    pub(crate) fn inst(&mut self, s: Scope, arg: V) -> R<V> {
        if (s.0 & ABS) != 0 {
            return self.replace(s.1, s.0 & !ABS, arg);
        }
        let env = self.extend(s.1, arg, s.0);
        self.eval(s.0, env)
    }

    #[inline(always)]
    pub(crate) fn start(&mut self) -> R<()> {
        self.steps += 1;
        if self.steps >= self.budget {
            return Err(V2Error::BudgetExhausted);
        }
        if self.depth >= MAX_NATIVE_OS_DEPTH {
            if self.budget != u64::MAX {
                return Err(V2Error::BudgetExhausted);
            }
            return Err(V2Error::declined("checker recursion depth limit"));
        }
        self.depth += 1;
        Ok(())
    }

    /// Account for one native OS-stack frame AND one logical step (for recursive `eval`/`replace`/`infer`).
    #[inline]
    pub(crate) fn with_native_frame<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        self.start()?;
        let res = f(self);
        self.depth -= 1;
        res
    }

    /// Account for one native OS-stack frame WITHOUT inflating `self.steps`, so speculative
    /// step budgets remain calibrated while mutual recursion stays bounded by `MAX_NATIVE_OS_DEPTH`.
    #[inline(always)]
    pub(crate) fn with_depth_guard<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        if self.depth >= MAX_NATIVE_OS_DEPTH {
            return Err(self.semantic_depth_exceeded());
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    /// Error returned when an iterative driver reaches `MAX_SEMANTIC_DEPTH`.
    /// Under a speculative budget (`self.budget != u64::MAX`), cleanly aborts speculation
    /// via `BudgetExhausted` instead of declining the enclosing declaration.
    #[cold]
    #[inline(never)]
    pub(crate) fn semantic_depth_exceeded(&self) -> V2Error {
        if self.budget != u64::MAX {
            V2Error::BudgetExhausted
        } else {
            V2Error::declined("checker recursion depth limit")
        }
    }

    #[inline(always)]
    pub(crate) fn decl(&self, n: Name) -> R<DeclEntry> {
        let Some(&ix) = self.p.by_name.get(n as usize) else {
            return Err(V2Error::invalid(
                "UNKNOWN_CONST",
                format!("unknown constant {}", self.p.display_name(n)),
            ));
        };
        if ix == u32::MAX || ix == SKIPPED_UNSAFE {
            return Err(V2Error::invalid(
                "UNKNOWN_CONST",
                format!("unknown constant {}", self.p.display_name(n)),
            ));
        }
        if (ix & PARTIAL_BIT) != 0 {
            if !self.allow_partials {
                return Err(V2Error::invalid(
                    "UNKNOWN_CONST",
                    format!("unknown constant {}", self.p.display_name(n)),
                ));
            }
            return Ok(self.p.compiler_partials[(ix & !PARTIAL_BIT) as usize]);
        }
        if ix >= self.limit {
            return Err(V2Error::invalid(
                "UNKNOWN_CONST",
                format!("unknown constant {}", self.p.display_name(n)),
            ));
        }
        Ok(self.p.decls[ix as usize])
    }

    #[inline(always)]
    pub(crate) fn outer(&self, mut env: Env, mut n: u32) -> Env {
        while n >= 8 {
            env = self.h.env[env as usize].jump[8];
            n -= 8;
        }
        self.h.env[env as usize].jump[(n & 7) as usize]
    }

    #[inline(always)]
    pub(crate) fn slot(&self, env: Env, i: u32) -> R<V> {
        if i >= env {
            return Err(V2Error::invalid(
                "LOOSE_BVAR",
                format!("loose bound variable {i}"),
            ));
        }
        let e = self.outer(env, i);
        let v = self.h.env[e as usize].slot;
        if v == 0 {
            return Err(V2Error::invalid(
                "LOOSE_BVAR",
                format!("loose bound variable {i}"),
            ));
        }
        Ok(v)
    }

    #[inline(always)]
    fn eval_cache_key(&self, e: E, env: Env) -> Env {
        let usage = self.p.uses[e as usize];
        if (usage & BVAR_MASK) != 0 {
            if (usage & 1) != 0 {
                env
            } else {
                self.outer(env, usage.trailing_zeros())
            }
        } else if usage == 0 {
            0
        } else {
            self.h.env[env as usize].sub
        }
    }

    #[inline(always)]
    pub(crate) fn eval(&mut self, e: E, env: Env) -> R<V> {
        let node = self.p.expr(e);
        if node.tag() == TAG_BVAR {
            return self.slot(env, node.b());
        }
        let key = self.eval_cache_key(e, env);
        let cached = self.h.eval.get(e, key);
        if cached != 0 {
            return Ok(cached);
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.eval_iter(e, env);
        }
        if node.tag() == TAG_APP {
            self.eval_app(e, env, key, node)
        } else {
            self.evaluate(e, env, key, node)
        }
    }

    #[inline(never)]
    fn eval_app(&mut self, e: E, env: Env, key: Env, node: source::SrcExpr) -> R<V> {
        self.start()?;
        let v = self.eval_call(node, env)?;
        self.depth -= 1;
        self.h.eval.put(e, key, v);
        Ok(v)
    }

    #[inline(always)]
    fn eval_call(&mut self, mut call: source::SrcExpr, env: Env) -> R<V> {
        let last = self.eval(call.b(), env)?;
        let mut p = self.p.expr(call.a());
        if p.tag() != TAG_APP {
            let f = self.eval(call.a(), env)?;
            return Ok(self.fixed(f, &[last]));
        }
        let b = self.eval(p.b(), env)?;
        let mut f = p.a();
        p = self.p.expr(f);
        if p.tag() != TAG_APP {
            let head = self.eval(f, env)?;
            return Ok(self.fixed(head, &[b, last]));
        }
        let c = self.eval(p.b(), env)?;
        f = p.a();
        p = self.p.expr(f);
        if p.tag() != TAG_APP {
            let head = self.eval(f, env)?;
            return Ok(self.fixed(head, &[c, b, last]));
        }
        let d = self.eval(p.b(), env)?;
        f = p.a();
        p = self.p.expr(f);
        if p.tag() != TAG_APP {
            let head = self.eval(f, env)?;
            return Ok(self.fixed(head, &[d, c, b, last]));
        }
        let mut stack = [0u32; 16];
        stack[15] = last;
        stack[14] = b;
        stack[13] = c;
        stack[12] = d;
        call = p;
        for at in (0..12).rev() {
            stack[at] = self.eval(call.b(), env)?;
            let next_f = call.a();
            call = self.p.expr(next_f);
            if call.tag() != TAG_APP {
                let head = self.eval(next_f, env)?;
                return Ok(self.apps(head, &stack[at..]));
            }
        }
        let mut tail = SmallArgs::from_slice(&stack);
        tail.reverse();
        loop {
            tail.push(self.eval(call.b(), env)?);
            let next_f = call.a();
            call = self.p.expr(next_f);
            if call.tag() != TAG_APP {
                let head = self.eval(next_f, env)?;
                tail.reverse();
                return Ok(self.apps(head, &tail));
            }
        }
    }

    #[inline(never)]
    fn evaluate(&mut self, e: E, env: Env, key: Env, node: source::SrcExpr) -> R<V> {
        let (a, b) = (node.a(), node.b());
        if node.tag() == TAG_LET {
            return self.eval_let_chain(e, env, key);
        }
        self.start()?;
        let val = match node.tag() {
            TAG_CONST => {
                let d = self.decl(a)?;
                let sub = self.h.env[env as usize].sub;
                if self.p.lists.get(d.params).len() != self.p.lists.get(b).len() {
                    self.depth -= 1;
                    return Err(V2Error::invalid(
                        "LEVEL_ARITY",
                        format!("incorrect universe arity for {}", self.p.display_name(a)),
                    ));
                }
                let us = self.h.levels.apply(self.p, b, sub)?;
                Val::Const(a, us)
            }
            TAG_SORT => {
                let u = self
                    .h
                    .levels
                    .instantiate(self.p, b, self.h.env[env as usize].sub)?;
                Val::Sort(u)
            }
            TAG_LAM => {
                let dom = self.eval(a, env)?;
                let scope = self.capture(b, env)?;
                Val::Lam(dom, scope)
            }
            TAG_PI => {
                let dom = self.eval(a, env)?;
                let scope = self.capture(b, env)?;
                Val::Pi(dom, scope)
            }
            TAG_NAT => match a {
                NAT_INLINE_U32 => Val::Small(u64::from(b)),
                NAT_TABLE_U64 => Val::Small(self.p.nat64s[b as usize]),
                NAT_COLD_BIG => Val::Big(b | ABS),
                _ => {
                    self.depth -= 1;
                    return Err(V2Error::invalid("INVALID_NAT", "invalid nat encoding"));
                }
            },
            TAG_STR => Val::Str(b),
            TAG_PROJ => {
                let (n, idx) = self.p.projs[a as usize];
                let inner = self.eval(b, env)?;
                Val::Proj(n, idx, inner)
            }
            TAG_FVAR => {
                if let Some(v) = self.fvar_vals.as_ref().and_then(|m| m.get(&b).copied()) {
                    self.depth -= 1;
                    self.h.eval.put(e, key, v);
                    return Ok(v);
                }
                self.depth -= 1;
                return Err(V2Error::invalid("LOOSE_FVAR", "unexpected FVar in source"));
            }
            _ => {
                self.depth -= 1;
                return Err(V2Error::invalid("INVALID_EXPR", "missing expression"));
            }
        };
        self.depth -= 1;
        let v = self.v(val);
        if matches!(node.tag(), TAG_LAM | TAG_PI) && self.h.memo[v as usize].src == u32::MAX {
            self.h.memo[v as usize].src = e;
        }
        self.h.eval.put(e, key, v);
        Ok(v)
    }

    /// Peel arbitrary-length `let x := v in body` chains iteratively in O(1) OS stack.
    fn eval_let_chain(&mut self, first_e: E, first_env: Env, first_key: Env) -> R<V> {
        let mut chain: Vec<(E, Env, V, V)> = Vec::new();
        let mut cur_e = first_e;
        let mut cur_env = first_env;
        let mut cur_key = first_key;
        let tail_val = loop {
            let node = self.p.expr(cur_e);
            if node.tag() != TAG_LET {
                break self.eval(cur_e, cur_env)?;
            }
            if !chain.is_empty() {
                cur_key = self.eval_cache_key(cur_e, cur_env);
                let cached = self.h.eval.get(cur_e, cur_key);
                if cached != 0 {
                    break cached;
                }
            }
            self.start()?;
            let (ty_e, val_e) = self.p.lets[node.a() as usize];
            let ty_v = self.eval(ty_e, cur_env)?;
            let val_v = self.eval(val_e, cur_env)?;
            self.depth -= 1;
            chain.push((cur_e, cur_key, ty_v, val_v));
            cur_env = self.push(cur_env, val_v);
            cur_e = node.b();
        };
        let mut acc = tail_val;
        for (e, k, ty_v, val_v) in chain.into_iter().rev() {
            acc = self.v(Val::Let(ty_v, val_v, acc));
            self.h.eval.put(e, k, acc);
        }
        Ok(acc)
    }

    /// Heap-backed iterative `eval` fallback triggered only when `self.depth >= NATIVE_DEPTH_LIMIT`.
    #[cold]
    fn eval_iter(&mut self, root_e: E, root_env: Env) -> R<V> {
        self.with_depth_guard(|this| this.eval_iter_inner(root_e, root_env))
    }

    #[cold]
    fn eval_iter_inner(&mut self, root_e: E, root_env: Env) -> R<V> {
        enum Frame {
            App {
                e: E,
                key: Env,
                env: Env,
                exprs: Vec<E>,
                vals: Vec<V>,
            },
            Lam {
                e: E,
                key: Env,
                env: Env,
                body: E,
            },
            Pi {
                e: E,
                key: Env,
                env: Env,
                body: E,
            },
            LetTy {
                e: E,
                key: Env,
                env: Env,
                val_e: E,
                body_e: E,
            },
            LetVal {
                e: E,
                key: Env,
                env: Env,
                ty_v: V,
                body_e: E,
            },
            LetBody {
                e: E,
                key: Env,
                ty_v: V,
                val_v: V,
            },
            Proj {
                e: E,
                key: Env,
                name: Name,
                idx: u32,
            },
        }

        let mut stack: Vec<Frame> = Vec::with_capacity(64);
        let mut cur_e = root_e;
        let mut cur_env = root_env;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.steps += 1;
            if self.steps >= self.budget {
                return Err(V2Error::BudgetExhausted);
            }
            let node = self.p.expr(cur_e);
            if node.tag() == TAG_BVAR {
                result = self.slot(cur_env, node.b())?;
            } else {
                let key = self.eval_cache_key(cur_e, cur_env);
                let cached = self.h.eval.get(cur_e, key);
                if cached != 0 {
                    result = cached;
                } else {
                    match node.tag() {
                        TAG_APP => {
                            let mut exprs = Vec::with_capacity(4);
                            let mut cursor = node;
                            let head_e = loop {
                                exprs.push(cursor.b());
                                let next_f = cursor.a();
                                let fnode = self.p.expr(next_f);
                                if fnode.tag() != TAG_APP {
                                    break next_f;
                                }
                                cursor = fnode;
                            };
                            exprs.push(head_e);
                            let first = exprs.pop().unwrap();
                            let count = exprs.len() + 1;
                            stack.push(Frame::App {
                                e: cur_e,
                                key,
                                env: cur_env,
                                exprs,
                                vals: Vec::with_capacity(count),
                            });
                            cur_e = first;
                            continue 'dispatch;
                        }
                        TAG_LAM => {
                            stack.push(Frame::Lam {
                                e: cur_e,
                                key,
                                env: cur_env,
                                body: node.b(),
                            });
                            cur_e = node.a();
                            continue 'dispatch;
                        }
                        TAG_PI => {
                            stack.push(Frame::Pi {
                                e: cur_e,
                                key,
                                env: cur_env,
                                body: node.b(),
                            });
                            cur_e = node.a();
                            continue 'dispatch;
                        }
                        TAG_LET => {
                            let (ty_e, val_e) = self.p.lets[node.a() as usize];
                            stack.push(Frame::LetTy {
                                e: cur_e,
                                key,
                                env: cur_env,
                                val_e,
                                body_e: node.b(),
                            });
                            cur_e = ty_e;
                            continue 'dispatch;
                        }
                        TAG_PROJ => {
                            let (name, idx) = self.p.projs[node.a() as usize];
                            stack.push(Frame::Proj {
                                e: cur_e,
                                key,
                                name,
                                idx,
                            });
                            cur_e = node.b();
                            continue 'dispatch;
                        }
                        TAG_CONST => {
                            let d = self.decl(node.a())?;
                            let sub = self.h.env[cur_env as usize].sub;
                            if self.p.lists.get(d.params).len() != self.p.lists.get(node.b()).len()
                            {
                                return Err(V2Error::invalid(
                                    "LEVEL_ARITY",
                                    format!(
                                        "incorrect universe arity for {}",
                                        self.p.display_name(node.a())
                                    ),
                                ));
                            }
                            let us = self.h.levels.apply(self.p, node.b(), sub)?;
                            let v = self.v(Val::Const(node.a(), us));
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_SORT => {
                            let u = self.h.levels.instantiate(
                                self.p,
                                node.b(),
                                self.h.env[cur_env as usize].sub,
                            )?;
                            let v = self.v(Val::Sort(u));
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_NAT => {
                            let val = match node.a() {
                                NAT_INLINE_U32 => Val::Small(u64::from(node.b())),
                                NAT_TABLE_U64 => Val::Small(self.p.nat64s[node.b() as usize]),
                                NAT_COLD_BIG => Val::Big(node.b() | ABS),
                                _ => {
                                    return Err(V2Error::invalid(
                                        "INVALID_NAT",
                                        "invalid nat encoding",
                                    ));
                                }
                            };
                            let v = self.v(val);
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_STR => {
                            let v = self.v(Val::Str(node.b()));
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_FVAR => {
                            if let Some(v) =
                                self.fvar_vals.as_ref().and_then(|m| m.get(&node.b()).copied())
                            {
                                self.h.eval.put(cur_e, key, v);
                                result = v;
                            } else {
                                return Err(V2Error::invalid(
                                    "LOOSE_FVAR",
                                    "unexpected FVar in source",
                                ));
                            }
                        }
                        _ => {
                            return Err(V2Error::invalid("INVALID_EXPR", "missing expression"));
                        }
                    }
                }
            }

            // Deliver `result` up the continuation stack.
            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::App {
                        e,
                        key,
                        env,
                        mut exprs,
                        mut vals,
                    } => {
                        vals.push(result);
                        if let Some(next_e) = exprs.pop() {
                            stack.push(Frame::App {
                                e,
                                key,
                                env,
                                exprs,
                                vals,
                            });
                            cur_e = next_e;
                            cur_env = env;
                            continue 'dispatch;
                        }
                        let v = self.apps(vals[0], &vals[1..]);
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                    Frame::Lam { e, key, env, body } => {
                        let scope = self.capture(body, env)?;
                        let v = self.v(Val::Lam(result, scope));
                        if self.h.memo[v as usize].src == u32::MAX {
                            self.h.memo[v as usize].src = e;
                        }
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                    Frame::Pi { e, key, env, body } => {
                        let scope = self.capture(body, env)?;
                        let v = self.v(Val::Pi(result, scope));
                        if self.h.memo[v as usize].src == u32::MAX {
                            self.h.memo[v as usize].src = e;
                        }
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                    Frame::LetTy {
                        e,
                        key,
                        env,
                        val_e,
                        body_e,
                    } => {
                        stack.push(Frame::LetVal {
                            e,
                            key,
                            env,
                            ty_v: result,
                            body_e,
                        });
                        cur_e = val_e;
                        cur_env = env;
                        continue 'dispatch;
                    }
                    Frame::LetVal {
                        e,
                        key,
                        env,
                        ty_v,
                        body_e,
                    } => {
                        let next_env = self.push(env, result);
                        stack.push(Frame::LetBody {
                            e,
                            key,
                            ty_v,
                            val_v: result,
                        });
                        cur_e = body_e;
                        cur_env = next_env;
                        continue 'dispatch;
                    }
                    Frame::LetBody {
                        e,
                        key,
                        ty_v,
                        val_v,
                    } => {
                        let v = self.v(Val::Let(ty_v, val_v, result));
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                    Frame::Proj { e, key, name, idx } => {
                        let v = self.v(Val::Proj(name, idx, result));
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                }
            }
            return Ok(result);
        }
    }

    /// Capture-avoiding substitution `v[local := arg]` in the `Val` domain.
    pub(crate) fn replace(&mut self, v: V, local: V, arg: V) -> R<V> {
        if v == local {
            return Ok(arg);
        }
        if v < local || arg == local {
            return Ok(v);
        }
        if let Val::Local(i, _) = self.node(local) {
            if absent(self.top(v), i) {
                return Ok(v);
            }
        }
        if let Some(&r) = self.h.replaced.get(&(v, local, arg)) {
            return Ok(r);
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.replace_iter(v, local, arg);
        }
        let r = self.with_native_frame(|this| match this.node(v) {
            Val::App(f, ..) => {
                let mut xs = this.args(v);
                let g = this.replace(f, local, arg)?;
                for x in xs.iter_mut() {
                    *x = this.replace(*x, local, arg)?;
                }
                Ok(this.apps(g, &xs))
            }
            Val::Proj(n, i, x) => {
                let nx = this.replace(x, local, arg)?;
                Ok(this.v(Val::Proj(n, i, nx)))
            }
            Val::Lam(d, s) => {
                let nd = this.replace(d, local, arg)?;
                let ns = this.replace_scope(s, local, arg)?;
                Ok(this.v(Val::Lam(nd, ns)))
            }
            Val::Pi(d, s) => {
                let nd = this.replace(d, local, arg)?;
                let ns = this.replace_scope(s, local, arg)?;
                Ok(this.v(Val::Pi(nd, ns)))
            }
            Val::Let(d, x, b) => {
                let nd = this.replace(d, local, arg)?;
                let nx = this.replace(x, local, arg)?;
                let nb = this.replace(b, local, arg)?;
                Ok(this.v(Val::Let(nd, nx, nb)))
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => Ok(v),
        })?;
        self.h.replaced.insert((v, local, arg), r);
        Ok(r)
    }

    #[cold]
    fn replace_iter(&mut self, root: V, local: V, arg: V) -> R<V> {
        self.with_depth_guard(|this| this.replace_iter_inner(root, local, arg))
    }

    #[cold]
    fn replace_iter_inner(&mut self, root: V, local: V, arg: V) -> R<V> {
        enum Frame {
            App {
                orig: V,
                pending: Vec<V>,
                done: Vec<V>,
            },
            Proj {
                orig: V,
                name: Name,
                idx: u32,
            },
            Let1 {
                orig: V,
                x: V,
                b: V,
            },
            Let2 {
                orig: V,
                nd: V,
                b: V,
            },
            Let3 {
                orig: V,
                nd: V,
                nx: V,
            },
            BinderDom {
                orig: V,
                is_pi: bool,
                scope: Scope,
            },
            BinderAbsBody {
                orig: V,
                is_pi: bool,
                nd: V,
                bound: V,
            },
            BinderEnv {
                orig: V,
                is_pi: bool,
                nd: V,
                body_e: E,
                root_env: Env,
                pending: Vec<V>,
                done: Vec<V>,
            },
        }

        let local_id = match self.node(local) {
            Val::Local(i, _) => Some(i),
            Val::Sort(_)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => None,
        };

        let mut stack: Vec<Frame> = Vec::with_capacity(64);
        let mut cur = root;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.steps += 1;
            if self.steps >= self.budget {
                return Err(V2Error::BudgetExhausted);
            }
            if cur == local {
                result = arg;
            } else if cur < local
                || arg == local
                || local_id.is_some_and(|i| absent(self.top(cur), i))
            {
                result = cur;
            } else if let Some(&cached) = self.h.replaced.get(&(cur, local, arg)) {
                result = cached;
            } else {
                match self.node(cur) {
                    Val::App(f, ..) => {
                        let slice = self.slice(cur);
                        let mut pending = Vec::with_capacity(slice.len());
                        for &x in slice.iter().rev() {
                            pending.push(x);
                        }
                        let cap = slice.len() + 1;
                        stack.push(Frame::App {
                            orig: cur,
                            pending,
                            done: Vec::with_capacity(cap),
                        });
                        cur = f;
                        continue 'dispatch;
                    }
                    Val::Proj(name, idx, x) => {
                        stack.push(Frame::Proj {
                            orig: cur,
                            name,
                            idx,
                        });
                        cur = x;
                        continue 'dispatch;
                    }
                    Val::Let(d, x, b) => {
                        stack.push(Frame::Let1 { orig: cur, x, b });
                        cur = d;
                        continue 'dispatch;
                    }
                    Val::Lam(d, scope) => {
                        stack.push(Frame::BinderDom {
                            orig: cur,
                            is_pi: false,
                            scope,
                        });
                        cur = d;
                        continue 'dispatch;
                    }
                    Val::Pi(d, scope) => {
                        stack.push(Frame::BinderDom {
                            orig: cur,
                            is_pi: true,
                            scope,
                        });
                        cur = d;
                        continue 'dispatch;
                    }
                    Val::Sort(_)
                    | Val::Local(..)
                    | Val::Const(..)
                    | Val::Small(_)
                    | Val::Big(_)
                    | Val::Str(_) => {
                        result = cur;
                    }
                }
            }

            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::App {
                        orig,
                        mut pending,
                        mut done,
                    } => {
                        done.push(result);
                        if let Some(next_v) = pending.pop() {
                            stack.push(Frame::App {
                                orig,
                                pending,
                                done,
                            });
                            cur = next_v;
                            continue 'dispatch;
                        }
                        let r = self.apps(done[0], &done[1..]);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::Proj { orig, name, idx } => {
                        let r = self.v(Val::Proj(name, idx, result));
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::Let1 { orig, x, b } => {
                        stack.push(Frame::Let2 { orig, nd: result, b });
                        cur = x;
                        continue 'dispatch;
                    }
                    Frame::Let2 { orig, nd, b } => {
                        stack.push(Frame::Let3 {
                            orig,
                            nd,
                            nx: result,
                        });
                        cur = b;
                        continue 'dispatch;
                    }
                    Frame::Let3 { orig, nd, nx } => {
                        let r = self.v(Val::Let(nd, nx, result));
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::BinderDom { orig, is_pi, scope } => {
                        let nd = result;
                        if (scope.0 & ABS) != 0 {
                            let y = scope.0 & !ABS;
                            if y == local {
                                let node = if is_pi {
                                    Val::Pi(nd, scope)
                                } else {
                                    Val::Lam(nd, scope)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            } else if !self.captures(arg, y) {
                                stack.push(Frame::BinderAbsBody {
                                    orig,
                                    is_pi,
                                    nd,
                                    bound: y,
                                });
                                cur = scope.1;
                                continue 'dispatch;
                            } else {
                                // Rare capture-avoiding alpha rename: run through `replace_scope`.
                                let ns = self.replace_scope(scope, local, arg)?;
                                let node = if is_pi {
                                    Val::Pi(nd, ns)
                                } else {
                                    Val::Lam(nd, ns)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            }
                        } else {
                            let mut env = scope.1;
                            let mut slots = Vec::new();
                            while self.h.env[env as usize].slot != 0 {
                                let row = self.h.env[env as usize];
                                slots.push(row.slot);
                                env = row.jump[1];
                            }
                            if let Some(first_slot) = slots.pop() {
                                let cap = slots.len() + 1;
                                stack.push(Frame::BinderEnv {
                                    orig,
                                    is_pi,
                                    nd,
                                    body_e: scope.0,
                                    root_env: env,
                                    pending: slots,
                                    done: Vec::with_capacity(cap),
                                });
                                cur = first_slot;
                                continue 'dispatch;
                            } else {
                                let node = if is_pi {
                                    Val::Pi(nd, scope)
                                } else {
                                    Val::Lam(nd, scope)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            }
                        }
                    }
                    Frame::BinderAbsBody {
                        orig,
                        is_pi,
                        nd,
                        bound,
                    } => {
                        let ns = Scope(ABS | bound, result);
                        let node = if is_pi {
                            Val::Pi(nd, ns)
                        } else {
                            Val::Lam(nd, ns)
                        };
                        let r = self.v(node);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::BinderEnv {
                        orig,
                        is_pi,
                        nd,
                        body_e,
                        root_env,
                        mut pending,
                        mut done,
                    } => {
                        done.push(result);
                        if let Some(next_slot) = pending.pop() {
                            stack.push(Frame::BinderEnv {
                                orig,
                                is_pi,
                                nd,
                                body_e,
                                root_env,
                                pending,
                                done,
                            });
                            cur = next_slot;
                            continue 'dispatch;
                        }
                        let mut env = root_env;
                        for &slot in &done {
                            env = self.push(env, slot);
                        }
                        let ns = Scope(body_e, env);
                        let node = if is_pi {
                            Val::Pi(nd, ns)
                        } else {
                            Val::Lam(nd, ns)
                        };
                        let r = self.v(node);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                }
            }
            return Ok(result);
        }
    }

    pub(crate) fn captures(&self, v: V, y: V) -> bool {
        if v <= y {
            return v == y;
        }
        let Val::Local(i, _) = self.node(y) else {
            unreachable!("captures expects Local")
        };
        if absent(self.top(v), i) {
            return false;
        }
        let mut todo: Vec<V> = vec![v];
        let mut seen: Set<V> = Set::default();
        while let Some(t) = todo.pop() {
            if t == y {
                return true;
            }
            if t < y || !seen.insert(t) {
                continue;
            }
            match self.node(t) {
                Val::App(f, ..) => {
                    todo.push(f);
                    todo.extend_from_slice(self.slice(t));
                }
                Val::Proj(_, _, a) => todo.push(a),
                Val::Let(d, x, b) => {
                    todo.push(d);
                    todo.push(x);
                    todo.push(b);
                }
                Val::Lam(d, s) | Val::Pi(d, s) => {
                    todo.push(d);
                    if (s.0 & ABS) != 0 {
                        if (s.0 & !ABS) != y {
                            todo.push(s.1);
                        }
                    } else {
                        let mut env = s.1;
                        while self.h.env[env as usize].slot != 0 {
                            let row = self.h.env[env as usize];
                            todo.push(row.slot);
                            env = row.jump[1];
                        }
                    }
                }
                Val::Sort(_)
                | Val::Local(..)
                | Val::Const(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_) => {}
            }
        }
        false
    }

    fn replace_scope(&mut self, s: Scope, x: V, a: V) -> R<Scope> {
        if (s.0 & ABS) != 0 {
            let y = s.0 & !ABS;
            if x == y {
                return Ok(s);
            }
            if !self.captures(a, y) {
                return Ok(Scope(s.0, self.replace(s.1, x, a)?));
            }
            let Val::Local(_, ty) = self.node(y) else {
                unreachable!("Scope ABS must hold Local")
            };
            let d = self.replace(ty, x, a)?;
            let z = self.local(d);
            let t = self.replace(s.1, y, z)?;
            return Ok(Scope(ABS | z, self.replace(t, x, a)?));
        }
        let mut env = s.1;
        let mut args = SmallArgs::new();
        while self.h.env[env as usize].slot != 0 {
            let row = self.h.env[env as usize];
            args.push(self.replace(row.slot, x, a)?);
            env = row.jump[1];
        }
        for &k in args.iter().rev() {
            env = self.push(env, k);
        }
        Ok(Scope(s.0, env))
    }

    fn check_group(&mut self, g: source::Group) -> R<usize> {
        let first_decl = self.p.decls[g.first as usize];
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.limit = g.first;
        self.allow_partials = false;
        let res = match first_decl.kind {
            DeclKind::Ind(_) => self.inductive(g),
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => self.declaration(first_decl),
        };
        if let Err(err) = res {
            let name = self.p.display_name(first_decl.name);
            return Err(err.at(&name));
        }
        self.h.maybe_clear();
        Ok((g.end - g.first) as usize)
    }

    fn check_partial_type(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = true;
        if let Err(err) = self.declaration_type_only(d) {
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        self.h.maybe_clear();
        Ok(())
    }

    fn check_partial_body(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = true;
        if let Err(err) = self.declaration_body_only(d) {
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        self.h.maybe_clear();
        Ok(())
    }

    fn check_extra_theorem(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = false;
        if let Err(err) = self.declaration(d) {
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        self.h.maybe_clear();
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Timer {
    #[cfg(feature = "native-io")]
    start: Instant,
}

impl Timer {
    #[inline]
    fn now() -> Self {
        Self {
            #[cfg(feature = "native-io")]
            start: Instant::now(),
        }
    }

    #[inline]
    fn elapsed(self) -> Duration {
        #[cfg(feature = "native-io")]
        {
            self.start.elapsed()
        }
        #[cfg(not(feature = "native-io"))]
        {
            Duration::ZERO
        }
    }
}

#[inline]
fn resolve_threads(requested: usize) -> usize {
    #[cfg(feature = "native-io")]
    {
        let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
        let ceiling = hw.clamp(16, 256);
        if requested == 0 {
            hw.clamp(1, ceiling)
        } else {
            requested.clamp(1, ceiling)
        }
    }
    #[cfg(not(feature = "native-io"))]
    {
        let _ = requested;
        1
    }
}

fn run_groups(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    if groups.is_empty() {
        return Ok(0);
    }
    let eff = workers.min(groups.len());
    if eff <= 1 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        let mut checked = 0usize;
        for &g in groups {
            checked += checker.check_group(g)?;
        }
        return Ok(checked);
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_groups(program, groups, prim, naturals, eff)
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

fn run_compiler_partials(
    program: &ProgramView<'_>,
    partials: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    if partials.is_empty() {
        return Ok(0);
    }
    // Pass 2a (all types) MUST complete before Pass 2b (all bodies) so cross-partial
    // references (`csimp` signatures) only observe validated `Sort` types.
    let eff = workers.min(partials.len());
    if eff <= 1 || partials.len() < 16 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        for &d in partials {
            checker.check_partial_type(d)?;
        }
        for &d in partials {
            checker.check_partial_body(d)?;
        }
        return Ok(partials.len());
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_entries(program, partials, prim, naturals, eff, |c, d| {
            c.check_partial_type(d)
        })?;
        run_parallel_entries(program, partials, prim, naturals, eff, |c, d| {
            c.check_partial_body(d)
        })?;
        Ok(partials.len())
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

fn run_theorems(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    let eff = workers.min(entries.len());
    if eff <= 1 || entries.len() < 8 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        for &d in entries {
            checker.check_extra_theorem(d)?;
        }
        return Ok(entries.len());
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_entries(program, entries, prim, naturals, eff, |c, d| {
            c.check_extra_theorem(d)
        })?;
        Ok(entries.len())
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

/// Verify an immutable `GlobalArena` using the unified single-value-domain `kernel_v2`.
/// One-shot arena verification that immediately releases `GlobalArena::expr_hot` and expression
/// lookup tables right after lowering into compact 8-byte `SrcExpr` tables, cutting peak
/// expression residency during checking from ~28 B/expr down to ~10 B/expr (`SrcExpr` + `uses`).
pub fn check_arena_v2_consuming(
    arena: &mut GlobalArena,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let setup_start = Timer::now();
    let workers = resolve_threads(config.num_threads);
    let owned = match OwnedProgram::from_arena(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };
    if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, &arena.extra_theorems, arena.decls.len())
        {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
        if let Err(outcome) =
            check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
        {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
    }
    // Lowering and pre-validation are complete; drop 16B `expr_hot` + hash tables before checking!
    arena.release_expr_hot_and_tables();

    let program = owned.view(arena);
    stats.unsafe_skipped = program.unsafe_skipped;
    stats.trust_axioms = program.trust_axioms;
    stats.inductive_blocks = program.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> = run_program_phases(&program, &prim, &naturals, workers);

    stats.check_time = check_start.elapsed();
    match checked_res {
        Ok(checked) => {
            stats.safe_checked = checked;
            if let Some(decline_name) = program.first_decline {
                return (
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    )),
                    stats,
                );
            }
            (KernelOutcome::Accepted, stats)
        }
        Err(e) => (e.into_outcome(), stats),
    }
}

pub fn check_arena_v2(arena: &GlobalArena, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let setup_start = Timer::now();
    let workers = resolve_threads(config.num_threads);
    let owned = match OwnedProgram::from_arena(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };
    if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, &arena.extra_theorems, arena.decls.len())
        {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
        if let Err(outcome) =
            check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
        {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
    }
    let program = owned.view(arena);
    stats.unsafe_skipped = program.unsafe_skipped;
    stats.trust_axioms = program.trust_axioms;
    stats.inductive_blocks = program.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> = run_program_phases(&program, &prim, &naturals, workers);

    stats.check_time = check_start.elapsed();
    match checked_res {
        Ok(checked) => {
            stats.safe_checked = checked;
            if let Some(decline_name) = program.first_decline {
                return (
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    )),
                    stats,
                );
            }
            (KernelOutcome::Accepted, stats)
        }
        Err(e) => (e.into_outcome(), stats),
    }
}

/// Execute all verification phases (`groups`, `compiler_partials` Pass 2a + 2b, and
/// `extra_theorems`) inside a single scoped worker pool so `Check` + `Heap` + `ComputeScratch`
/// persist across phases without repeated OS thread spawn/teardown overhead.
fn run_program_phases(
    program: &ProgramView<'_>,
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    let has_partials = program.first_decline.is_none() && !program.compiler_partials.is_empty();
    let has_extras = program.first_decline.is_none() && !program.extra_theorems.is_empty();
    let max_work = program
        .groups
        .len()
        .max(if has_partials {
            program.compiler_partials.len()
        } else {
            0
        })
        .max(if has_extras {
            program.extra_theorems.len()
        } else {
            0
        });
    if max_work == 0 {
        return Ok(0);
    }
    let eff = workers.min(max_work);
    if eff <= 1 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        let mut checked = 0usize;
        for &g in program.groups.iter() {
            checked += checker.check_group(g)?;
        }
        if has_partials {
            for &d in program.compiler_partials.iter() {
                checker.check_partial_type(d)?;
            }
            for &d in program.compiler_partials.iter() {
                checker.check_partial_body(d)?;
            }
            checked += program.compiler_partials.len();
            if has_extras {
                // Phase 2a/2b ran with `allow_partials = true`; clear cached partial
                // constants before checking logical `extra_theorems`.
                checker.h.clear();
            }
        }
        if has_extras {
            for &d in program.extra_theorems.iter() {
                checker.check_extra_theorem(d)?;
            }
            checked += program.extra_theorems.len();
        }
        return Ok(checked);
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_program_phases(program, prim, naturals, eff, has_partials, has_extras)
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

#[cfg(feature = "native-io")]
struct PhaseBarrierState {
    generation: usize,
    arrived: usize,
    aborted: bool,
}

/// Abortable reusable barrier so spawn errors or panics can never deadlock waiting workers.
#[cfg(feature = "native-io")]
struct PhaseBarrier {
    total: usize,
    state: Mutex<PhaseBarrierState>,
    cv: Condvar,
}

#[cfg(feature = "native-io")]
impl PhaseBarrier {
    fn new(total: usize) -> Self {
        Self {
            total,
            state: Mutex::new(PhaseBarrierState {
                generation: 0,
                arrived: 0,
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn wait(&self) -> bool {
        let mut s = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if s.aborted {
            return false;
        }
        let generation = s.generation;
        s.arrived += 1;
        if s.arrived == self.total {
            s.arrived = 0;
            s.generation = generation.wrapping_add(1);
            self.cv.notify_all();
            return true;
        }
        while s.generation == generation && !s.aborted {
            s = match self.cv.wait(s) {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        !s.aborted
    }

    fn abort(&self) {
        let mut s = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        s.aborted = true;
        self.cv.notify_all();
    }
}

#[cfg(feature = "native-io")]
struct BarrierAbortGuard<'a> {
    barrier: &'a PhaseBarrier,
    armed: bool,
}

#[cfg(feature = "native-io")]
impl Drop for BarrierAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.barrier.abort();
        }
    }
}

/// O(1)-amortized static cost estimate for a verification group (inductive block or decl).
#[cfg(feature = "native-io")]
fn estimate_group_weight(
    program: &ProgramView<'_>,
    g: source::Group,
    prev_max_e: &mut u32,
) -> u64 {
    let span = (g.end - g.first) as u64;
    let first = program.decls[g.first as usize];
    let mut cur_max_e = first.ty;
    let mut bonus = 1u64;
    match first.kind {
        DeclKind::Def { rhs, height } => {
            cur_max_e = cur_max_e.max(rhs);
            bonus = (height as u64).saturating_mul(32).saturating_add(4);
        }
        DeclKind::Thm(rhs) | DeclKind::Opaque(rhs) => {
            cur_max_e = cur_max_e.max(rhs);
            bonus = 4;
        }
        DeclKind::Ind(ind_idx) => {
            for ix in (g.first + 1)..g.end {
                let d = program.decls[ix as usize];
                cur_max_e = cur_max_e.max(d.ty);
                if let DeclKind::Rec(rec_idx) = d.kind {
                    for rule in program.recs[rec_idx as usize].rules.iter() {
                        cur_max_e = cur_max_e.max(rule.rhs);
                    }
                }
            }
            let ind = &program.inds[ind_idx as usize];
            bonus = 256u64
                .saturating_add(span.saturating_mul(128))
                .saturating_add(
                    ((ind.ctors.len() as u64) + (ind.params as u64) + (ind.indices as u64))
                        .saturating_mul(32),
                )
                .saturating_add((ind.nested as u64).saturating_mul(128));
        }
        DeclKind::Axiom | DeclKind::Quot(_) | DeclKind::Ctor(_) | DeclKind::Rec(_) => {}
    }
    let delta_e = cur_max_e.saturating_sub(*prev_max_e) as u64;
    *prev_max_e = (*prev_max_e).max(cur_max_e);
    delta_e.saturating_add(bonus)
}

#[cfg(feature = "native-io")]
struct DualQueuePlan {
    /// Queue 1 (Heavy-LPT): indices into `groups`, sorted descending by static weight.
    heavy: Vec<usize>,
    /// Queue 2 (Ascending-Tapered): remaining indices into `groups`, strictly ascending.
    light: Vec<usize>,
}

#[cfg(feature = "native-io")]
impl DualQueuePlan {
    fn build(program: &ProgramView<'_>, groups: &[source::Group], workers: usize) -> Self {
        let n = groups.len();
        if workers <= 1 || n < 16 {
            return Self {
                heavy: Vec::new(),
                light: (0..n).collect(),
            };
        }
        let mut weights = Vec::with_capacity(n);
        let mut prev_max_e = 0u32;
        let mut sum = 0u64;
        for &g in groups {
            let w = estimate_group_weight(program, g, &mut prev_max_e);
            weights.push(w);
            sum = sum.saturating_add(w);
        }
        let avg = sum / (n as u64);
        let heavy_threshold = avg.saturating_mul(2).max(32);
        let k_max = (workers.saturating_mul(16))
            .min(n / 4)
            .max(workers.saturating_mul(2))
            .min(256)
            .min(n);

        let mut heavy_pairs: Vec<(usize, u64)> = Vec::new();
        for (idx, &w) in weights.iter().enumerate() {
            if w >= heavy_threshold {
                heavy_pairs.push((idx, w));
            }
        }
        if heavy_pairs.is_empty() {
            return Self {
                heavy: Vec::new(),
                light: (0..n).collect(),
            };
        }
        if heavy_pairs.len() > k_max {
            heavy_pairs
                .select_nth_unstable_by(k_max, |a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            heavy_pairs.truncate(k_max);
        }
        heavy_pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut is_heavy = vec![false; n];
        let mut heavy = Vec::with_capacity(heavy_pairs.len());
        for (idx, _) in heavy_pairs {
            is_heavy[idx] = true;
            heavy.push(idx);
        }
        let mut light = Vec::with_capacity(n - heavy.len());
        for (idx, &h) in is_heavy.iter().enumerate() {
            if !h {
                light.push(idx);
            }
        }
        Self { heavy, light }
    }
}

#[cfg(feature = "native-io")]
#[inline]
fn record_earliest_err(slot: &mut Option<(u32, V2Error)>, decl_idx: u32, err: V2Error) {
    if slot.as_ref().is_none_or(|(prev, _)| decl_idx < *prev) {
        *slot = Some((decl_idx, err));
    }
}

/// Worker loop for Dual-Queue Heavy-LPT (Queue 1, 1-by-1 with `h_max_decl` monotonicity guard)
/// followed by a single `Heap::clear()` transition into Ascending-Tapered Queue 2.
#[cfg(feature = "native-io")]
fn run_dual_queue_worker(
    checker: &mut Check<'_>,
    groups: &[source::Group],
    plan: &DualQueuePlan,
    workers: usize,
    q1_next: &AtomicUsize,
    q2_next: &AtomicUsize,
    earliest_err: &AtomicU32,
) -> (usize, Option<(u32, V2Error)>) {
    let mut checked = 0usize;
    let mut best_err: Option<(u32, V2Error)> = None;

    // Queue 1: Heavy-LPT (popped 1-by-1; `h_max_decl` guards non-monotonic visibility).
    let q1_len = plan.heavy.len();
    let mut h_max_decl = 0u32;
    let mut ran_q1 = false;
    if q1_len > 0 {
        loop {
            let pos = q1_next.fetch_add(1, Ordering::Relaxed);
            if pos >= q1_len {
                break;
            }
            let g = groups[plan.heavy[pos]];
            if g.first >= earliest_err.load(Ordering::Acquire) {
                continue;
            }
            if g.first < h_max_decl {
                checker.h.clear();
            }
            h_max_decl = h_max_decl.max(g.first);
            ran_q1 = true;
            match checker.check_group(g) {
                Ok(n) => checked += n,
                Err(e) => {
                    earliest_err.fetch_min(g.first, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, g.first, e);
                }
            }
        }
    }

    // Single Q1 -> Q2 transition clear before ascending Queue 2.
    let q2_len = plan.light.len();
    if ran_q1 && q2_len > 0 {
        checker.h.clear();
    }

    // Queue 2: Strictly ascending `g.first` with CAS-tapering chunk size down to 1.
    let max_chunk = if q2_len < 512 {
        16
    } else if q2_len < 16_384 {
        64
    } else {
        2048
    };
    let denom = workers.saturating_mul(4).max(1);
    loop {
        let cur = q2_next.load(Ordering::Relaxed);
        if cur >= q2_len {
            break;
        }
        if groups[plan.light[cur]].first >= earliest_err.load(Ordering::Acquire) {
            break;
        }
        let remaining = q2_len - cur;
        let chunk = (remaining / denom).clamp(1, max_chunk);
        let end = (cur + chunk).min(q2_len);
        if q2_next
            .compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            for &gi in &plan.light[cur..end] {
                let g = groups[gi];
                if g.first >= earliest_err.load(Ordering::Acquire) {
                    break;
                }
                match checker.check_group(g) {
                    Ok(n) => checked += n,
                    Err(e) => {
                        earliest_err.fetch_min(g.first, Ordering::AcqRel);
                        record_earliest_err(&mut best_err, g.first, e);
                        break;
                    }
                }
            }
        }
    }

    (checked, best_err)
}

#[cfg(feature = "native-io")]
fn run_tapered_entries_worker<F>(
    checker: &mut Check<'_>,
    entries: &[DeclEntry],
    workers: usize,
    next: &AtomicUsize,
    earliest_err: &AtomicU32,
    check_one: &F,
) -> Option<(u32, V2Error)>
where
    F: Fn(&mut Check<'_>, DeclEntry) -> R<()>,
{
    let count = entries.len();
    if count == 0 {
        return None;
    }
    let max_chunk = if count < 256 {
        8
    } else if count < 8_192 {
        32
    } else {
        512
    };
    let denom = workers.saturating_mul(4).max(1);
    let mut best_err: Option<(u32, V2Error)> = None;
    loop {
        let cur = next.load(Ordering::Relaxed);
        if cur >= count {
            break;
        }
        if (cur as u32) >= earliest_err.load(Ordering::Acquire) {
            break;
        }
        let remaining = count - cur;
        let chunk = (remaining / denom).clamp(1, max_chunk);
        let end = (cur + chunk).min(count);
        if next
            .compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            for (idx, &entry) in entries.iter().enumerate().take(end).skip(cur) {
                let idx_u32 = idx as u32;
                if idx_u32 >= earliest_err.load(Ordering::Acquire) {
                    break;
                }
                if let Err(e) = check_one(checker, entry) {
                    earliest_err.fetch_min(idx_u32, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, idx_u32, e);
                    break;
                }
            }
        }
    }
    best_err
}

#[cfg(feature = "native-io")]
fn run_parallel_program_phases(
    program: &ProgramView<'_>,
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    has_partials: bool,
    has_extras: bool,
) -> R<usize> {
    const WORKER_STACK: usize = 8 * 1024 * 1024;
    let plan = DualQueuePlan::build(program, &program.groups, workers);
    let q1_next = AtomicUsize::new(0);
    let q2_next = AtomicUsize::new(0);
    let g_earliest_err = AtomicU32::new(u32::MAX);

    let p2a_next = AtomicUsize::new(0);
    let p2a_earliest_err = AtomicU32::new(u32::MAX);
    let p2b_next = AtomicUsize::new(0);
    let p2b_earliest_err = AtomicU32::new(u32::MAX);
    let p3_next = AtomicUsize::new(0);
    let p3_earliest_err = AtomicU32::new(u32::MAX);

    let need_barrier = has_partials || has_extras;
    let barrier = PhaseBarrier::new(workers);

    std::thread::scope(|scope| {
        let mut spawn_guard = BarrierAbortGuard {
            barrier: &barrier,
            armed: true,
        };
        let mut joins = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let plan = &plan;
            let q1_next = &q1_next;
            let q2_next = &q2_next;
            let g_earliest_err = &g_earliest_err;
            let p2a_next = &p2a_next;
            let p2a_earliest_err = &p2a_earliest_err;
            let p2b_next = &p2b_next;
            let p2b_earliest_err = &p2b_earliest_err;
            let p3_next = &p3_next;
            let p3_earliest_err = &p3_earliest_err;
            let barrier = &barrier;
            let prim = prim.clone();
            let join = std::thread::Builder::new()
                .name(format!("kernel-v2-{worker_id}"))
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, move || -> (usize, Option<(u32, V2Error)>) {
                    let mut guard = BarrierAbortGuard {
                        barrier,
                        armed: true,
                    };
                    let mut checker = Check::new(program, prim, naturals);

                    // Phase 1: Safe groups (Dual-Queue Heavy-LPT + Ascending-Tapered).
                    let (checked_g, err_g) = run_dual_queue_worker(
                        &mut checker,
                        &program.groups,
                        plan,
                        workers,
                        q1_next,
                        q2_next,
                        g_earliest_err,
                    );
                    if !need_barrier {
                        guard.armed = false;
                        return (checked_g, err_g);
                    }
                    if !barrier.wait() {
                        guard.armed = false;
                        return (checked_g, err_g);
                    }
                    if g_earliest_err.load(Ordering::Acquire) != u32::MAX {
                        guard.armed = false;
                        return (checked_g, err_g);
                    }

                    // Phase 2a & 2b: Compiler-only `partial` definitions (all types, then all bodies).
                    if has_partials {
                        let err_2a = run_tapered_entries_worker(
                            &mut checker,
                            &program.compiler_partials,
                            workers,
                            p2a_next,
                            p2a_earliest_err,
                            &|c, d| c.check_partial_type(d),
                        );
                        if !barrier.wait() {
                            guard.armed = false;
                            return (checked_g, err_2a);
                        }
                        if p2a_earliest_err.load(Ordering::Acquire) != u32::MAX {
                            guard.armed = false;
                            return (checked_g, err_2a);
                        }

                        let err_2b = run_tapered_entries_worker(
                            &mut checker,
                            &program.compiler_partials,
                            workers,
                            p2b_next,
                            p2b_earliest_err,
                            &|c, d| c.check_partial_body(d),
                        );
                        if !has_extras {
                            guard.armed = false;
                            return (checked_g, err_2b);
                        }
                        if !barrier.wait() {
                            guard.armed = false;
                            return (checked_g, err_2b);
                        }
                        if p2b_earliest_err.load(Ordering::Acquire) != u32::MAX {
                            guard.armed = false;
                            return (checked_g, err_2b);
                        }
                        // Phase 2b ran with `allow_partials = true`; clear cached partial
                        // constants before Phase 3 (`allow_partials = false`).
                        checker.h.clear();
                    }

                    // Phase 3: Extra theorem proofs (logical visibility).
                    let err_3 = if has_extras {
                        run_tapered_entries_worker(
                            &mut checker,
                            &program.extra_theorems,
                            workers,
                            p3_next,
                            p3_earliest_err,
                            &|c, d| c.check_extra_theorem(d),
                        )
                    } else {
                        None
                    };
                    guard.armed = false;
                    (checked_g, err_3)
                })
                .map_err(|e| V2Error::declined(format!("failed to spawn worker thread: {e}")))?;
            joins.push(join);
        }
        spawn_guard.armed = false;

        let mut best_err: Option<(u32, V2Error)> = None;
        let mut total_checked = 0usize;
        let mut panicked = false;
        for join in joins {
            match join.join() {
                Ok((n, err_opt)) => {
                    total_checked += n;
                    if let Some((idx, e)) = err_opt {
                        record_earliest_err(&mut best_err, idx, e);
                    }
                }
                Err(_) => {
                    panicked = true;
                }
            }
        }
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        if panicked {
            return Err(V2Error::declined("kernel_v2 worker thread panicked"));
        }
        if has_partials {
            total_checked += program.compiler_partials.len();
        }
        if has_extras {
            total_checked += program.extra_theorems.len();
        }
        Ok(total_checked)
    })
}

#[cfg(feature = "native-io")]
fn run_parallel_groups(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    const WORKER_STACK: usize = 8 * 1024 * 1024;
    let plan = DualQueuePlan::build(program, groups, workers);
    let q1_next = AtomicUsize::new(0);
    let q2_next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);

    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let plan = &plan;
            let q1_next = &q1_next;
            let q2_next = &q2_next;
            let earliest_err = &earliest_err;
            let prim = prim.clone();
            let join = std::thread::Builder::new()
                .name(format!("kernel-v2-{worker_id}"))
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, move || -> (usize, Option<(u32, V2Error)>) {
                    let mut checker = Check::new(program, prim, naturals);
                    run_dual_queue_worker(
                        &mut checker,
                        groups,
                        plan,
                        workers,
                        q1_next,
                        q2_next,
                        earliest_err,
                    )
                })
                .map_err(|e| V2Error::declined(format!("failed to spawn worker thread: {e}")))?;
            joins.push(join);
        }

        let mut best_err: Option<(u32, V2Error)> = None;
        let mut total_checked = 0usize;
        let mut panicked = false;
        for join in joins {
            match join.join() {
                Ok((n, err_opt)) => {
                    total_checked += n;
                    if let Some((idx, e)) = err_opt {
                        record_earliest_err(&mut best_err, idx, e);
                    }
                }
                Err(_) => {
                    panicked = true;
                }
            }
        }
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        if panicked {
            return Err(V2Error::declined("kernel_v2 worker thread panicked"));
        }
        Ok(total_checked)
    })
}

#[cfg(feature = "native-io")]
fn run_parallel_entries<F>(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    check_one: F,
) -> R<()>
where
    F: Fn(&mut Check<'_>, DeclEntry) -> R<()> + Sync,
{
    const WORKER_STACK: usize = 8 * 1024 * 1024;
    let next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);

    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let next = &next;
            let earliest_err = &earliest_err;
            let prim = prim.clone();
            let check_one = &check_one;
            let join = std::thread::Builder::new()
                .name(format!("kernel-v2-e-{worker_id}"))
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, move || -> Option<(u32, V2Error)> {
                    let mut checker = Check::new(program, prim, naturals);
                    run_tapered_entries_worker(
                        &mut checker,
                        entries,
                        workers,
                        next,
                        earliest_err,
                        check_one,
                    )
                })
                .map_err(|e| V2Error::declined(format!("failed to spawn worker thread: {e}")))?;
            joins.push(join);
        }

        let mut best_err: Option<(u32, V2Error)> = None;
        let mut panicked = false;
        for join in joins {
            match join.join() {
                Ok(err_opt) => {
                    if let Some((idx, e)) = err_opt {
                        record_earliest_err(&mut best_err, idx, e);
                    }
                }
                Err(_) => {
                    panicked = true;
                }
            }
        }
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        if panicked {
            return Err(V2Error::declined("kernel_v2 worker thread panicked"));
        }
        Ok(())
    })
}

fn collect_reachable_items_through_durable(
    arena: &GlobalArena,
    root_unit: usize,
    min_unit: usize,
    unit_to_item: &Map<usize, usize>,
    memo: &mut Map<usize, Vec<usize>>,
    visiting: &mut Set<usize>,
) -> Vec<usize> {
    if let Some(cached) = memo.get(&root_unit) {
        return cached.clone();
    }
    if root_unit < min_unit || !visiting.insert(root_unit) {
        return Vec::new();
    }
    struct Frame {
        unit: usize,
        deps: Vec<usize>,
        next_idx: usize,
        acc: Set<usize>,
    }
    let mut stack = vec![Frame {
        unit: root_unit,
        deps: collect_unit_direct_deps(arena, root_unit, min_unit),
        next_idx: 0,
        acc: Set::default(),
    }];
    while let Some(frame) = stack.last_mut() {
        if frame.next_idx < frame.deps.len() {
            let dep_u = frame.deps[frame.next_idx];
            frame.next_idx += 1;
            if let Some(&item_idx) = unit_to_item.get(&dep_u) {
                frame.acc.insert(item_idx);
            } else if dep_u >= min_unit {
                if let Some(cached) = memo.get(&dep_u) {
                    frame.acc.extend(cached.iter().copied());
                } else if visiting.insert(dep_u) {
                    let child_deps = collect_unit_direct_deps(arena, dep_u, min_unit);
                    stack.push(Frame {
                        unit: dep_u,
                        deps: child_deps,
                        next_idx: 0,
                        acc: Set::default(),
                    });
                }
            }
        } else {
            let finished = stack.pop().expect("non-empty frame stack");
            visiting.remove(&finished.unit);
            let mut out: Vec<usize> = finished.acc.into_iter().collect();
            out.sort_unstable();
            memo.insert(finished.unit, out.clone());
            if let Some(parent) = stack.last_mut() {
                parent.acc.extend(out);
            } else {
                return out;
            }
        }
    }
    Vec::new()
}

/// Partition distinct verification units (`item_units[i]` = arena `unit_start`) into
/// dependency-ordered topological levels so every unit runs strictly AFTER all units it
/// depends on (directly or transitively through intermediate durable declarations).
fn partition_work_levels(arena: &GlobalArena, item_units: &[usize]) -> Vec<Vec<usize>> {
    let n = item_units.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0]];
    }
    let mut unit_to_item: Map<usize, usize> =
        Map::with_capacity_and_hasher(n, Default::default());
    let mut min_unit = usize::MAX;
    for (idx, &u) in item_units.iter().enumerate() {
        unit_to_item.insert(u, idx);
        min_unit = min_unit.min(u);
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0; n];
    let mut reach_memo: Map<usize, Vec<usize>> = Map::default();
    let mut visiting: Set<usize> = Set::default();
    let mut item_deps: Set<usize> = Set::default();

    for (item_i, &u0) in item_units.iter().enumerate() {
        item_deps.clear();
        for dep_u in collect_unit_direct_deps(arena, u0, min_unit) {
            if dep_u == u0 {
                continue;
            }
            if let Some(&dep_item) = unit_to_item.get(&dep_u) {
                if dep_item != item_i {
                    item_deps.insert(dep_item);
                }
            } else if dep_u >= min_unit {
                for dep_item in collect_reachable_items_through_durable(
                    arena,
                    dep_u,
                    min_unit,
                    &unit_to_item,
                    &mut reach_memo,
                    &mut visiting,
                ) {
                    if dep_item != item_i {
                        item_deps.insert(dep_item);
                    }
                }
            }
        }
        in_deg[item_i] = item_deps.len();
        for &dep_item in &item_deps {
            succs[dep_item].push(item_i);
        }
    }

    let mut current: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut levels: Vec<Vec<usize>> = Vec::new();
    let mut emitted = vec![false; n];
    while !current.is_empty() {
        let mut next: Vec<usize> = Vec::new();
        for &u in &current {
            emitted[u] = true;
            for &v in &succs[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    next.push(v);
                }
            }
        }
        levels.push(current);
        current = next;
    }
    let leftover: Vec<usize> = (0..n).filter(|&i| !emitted[i]).collect();
    if !leftover.is_empty() {
        levels.push(leftover);
    }
    levels
}

/// Compute the durable expression high-water mark (`max reachable ExprId + 1`, floored at
/// `floor`) across all durable declarations in `wave_decl_start..arena.decls.len()`, excluding
/// ephemeral `val` bodies of `wave_materialized_set`.
fn compute_durable_expr_hi(
    arena: &GlobalArena,
    wave_decl_start: usize,
    wave_materialized_set: &Set<usize>,
    floor: usize,
) -> usize {
    let total = arena.expr_hot.len();
    let mut hi = floor.min(total);
    let mut stack: Vec<ExprId> = Vec::new();
    let mut seen: Set<ExprId> = Set::default();
    for (off, decl) in arena.decls[wave_decl_start..].iter().enumerate() {
        let decl_idx = wave_decl_start + off;
        let is_ephem = wave_materialized_set.contains(&decl_idx);
        match decl {
            Decl::Axiom { ty, .. } | Decl::Quot { ty, .. } => stack.push(*ty),
            Decl::Definition { ty, val, .. } | Decl::Opaque { ty, val, .. } => {
                stack.push(*ty);
                stack.push(*val);
            }
            Decl::Theorem { ty, val, .. } => {
                stack.push(*ty);
                if !is_ephem {
                    stack.push(*val);
                }
            }
            Decl::Inductive(info) => stack.push(info.ty),
            Decl::Constructor(info) => stack.push(info.ty),
            Decl::Recursor(info) => {
                stack.push(info.ty);
                for r in info.rules.iter() {
                    stack.push(r.rhs);
                }
            }
        }
    }
    while let Some(eid) = stack.pop() {
        let idx = eid.0 as usize;
        if idx >= total || idx < floor || !seen.insert(eid) {
            continue;
        }
        hi = hi.max(idx + 1);
        let e = arena.expr_hot[idx];
        match e.tag {
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.push(ExprId(e.a));
                stack.push(ExprId(e.b));
            }
            ExprTag::LetE => {
                stack.push(ExprId(e.a));
                stack.push(ExprId(e.b));
                stack.push(ExprId(e.c));
            }
            ExprTag::Proj => stack.push(ExprId(e.c)),
            ExprTag::MData => stack.push(ExprId(e.a)),
            ExprTag::BVar
            | ExprTag::Sort
            | ExprTag::Const
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::FVar => {}
        }
    }
    hi
}

#[derive(Clone, Copy, Debug)]
pub struct V2Checkpoint {
    owned: OwnedFullCheckpoint,
    elided_deps: ElidedDepsCheckpoint,
    names_cutoff: u32,
    verified_decl_len: usize,
    waves_verified: usize,
    stats: CheckStats,
}

struct PendingDeltaUndo {
    ckpt: V2Checkpoint,
    by_name_undo: Vec<(u32, u32)>,
    decl_upgrade_undo: Vec<(usize, DeclEntry)>,
}

/// Incremental, transactional multi-wave `kernel_v2` verification session backing:
/// - `--lazy-proofs` streaming wave verification with ephemeral proof reclamation,
/// - `.olean + .kproof` overlays with axiom-to-theorem upgrades,
/// - `--serve-kproof` persistent JSONL daemon with zero-leak per-request rollback.
pub struct V2Session {
    config: CheckConfig,
    owned: OwnedProgram,
    naturals: SharedNaturals,
    elided_proof_deps: ElidedProofDepGraph,
    arena_id: Option<u64>,
    verified_decl_len: usize,
    waves_verified: usize,
    stats: CheckStats,
    failed: bool,
    pending_delta: Option<Box<PendingDeltaUndo>>,
}

/// Backwards-compatible alias for `--lazy-proofs` callers and existing tests.
pub type StreamingV2Session = V2Session;

impl V2Session {
    pub fn new(config: CheckConfig) -> Self {
        Self {
            config,
            owned: OwnedProgram::new(),
            naturals: SharedNaturals::default(),
            elided_proof_deps: ElidedProofDepGraph::default(),
            arena_id: None,
            verified_decl_len: 0,
            waves_verified: 0,
            stats: CheckStats::default(),
            failed: false,
            pending_delta: None,
        }
    }

    /// Verify a base `GlobalArena` once and return a persistent `V2Session` ready for
    /// incremental `.kproof` deltas / `--serve-kproof` requests with O(delta) rollback.
    pub fn from_arena(
        arena: &GlobalArena,
        config: CheckConfig,
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };
        let setup_start = Timer::now();
        let workers = resolve_threads(config.num_threads);
        let owned = match OwnedProgram::from_arena_unfrozen(arena, config.policy, workers) {
            Ok(p) => p,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (Err(err.into_outcome()), stats);
            }
        };
        if !arena.extra_theorems.is_empty() {
            if let Err(outcome) = validate_extra_theorems_against_arena(
                arena,
                &arena.extra_theorems,
                arena.decls.len(),
            ) {
                stats.dag_time = setup_start.elapsed();
                return (Err(outcome), stats);
            }
            if let Err(outcome) =
                check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
            {
                stats.dag_time = setup_start.elapsed();
                return (Err(outcome), stats);
            }
        }
        stats.dag_time = setup_start.elapsed();
        stats.unsafe_skipped = owned.unsafe_skipped;
        stats.trust_axioms = owned.trust_axioms;
        stats.inductive_blocks = owned.inductive_block_count;

        let check_start = Timer::now();
        let naturals = SharedNaturals::default();
        let checked_res: R<usize> = {
            let program = owned.view(arena);
            let prim = Primitives::new(&program);
            run_program_phases(&program, &prim, &naturals, workers)
        };
        stats.check_time = check_start.elapsed();

        match checked_res {
            Ok(checked) => {
                stats.safe_checked = checked;
                if let Some(decline_name) = owned.first_decline {
                    return (
                        Err(KernelOutcome::Declined(format!(
                            "unsupported compiler axiom: {}",
                            format_name(arena, decline_name)
                        ))),
                        stats,
                    );
                }
                let session = Self {
                    config,
                    owned,
                    naturals,
                    elided_proof_deps: ElidedProofDepGraph::default(),
                    arena_id: Some(arena.arena_id()),
                    verified_decl_len: arena.decls.len(),
                    waves_verified: 0,
                    stats,
                    failed: false,
                    pending_delta: None,
                };
                (Ok(session), stats)
            }
            Err(e) => (Err(e.into_outcome()), stats),
        }
    }

    /// Restore a `V2Session` from a pre-verified `.flksnap` snapshot arena without re-running
    /// type checking over the already-verified base declarations. Subsequent `.kproof` deltas,
    /// `--serve-kproof` requests, and `V2Transaction` queries are freshly type-checked against
    /// this restored environment.
    pub fn from_verified_snapshot(
        arena: &GlobalArena,
        config: CheckConfig,
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };
        let setup_start = Timer::now();
        let workers = resolve_threads(config.num_threads);
        let owned = match OwnedProgram::from_arena_unfrozen(arena, config.policy, workers) {
            Ok(p) => p,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (Err(err.into_outcome()), stats);
            }
        };
        stats.dag_time = setup_start.elapsed();
        stats.unsafe_skipped = owned.unsafe_skipped;
        stats.trust_axioms = owned.trust_axioms;
        stats.inductive_blocks = owned.inductive_block_count;
        if let Some(decline_name) = owned.first_decline {
            return (
                Err(KernelOutcome::Declined(format!(
                    "unsupported compiler axiom: {}",
                    format_name(arena, decline_name)
                ))),
                stats,
            );
        }
        let session = Self {
            config,
            owned,
            naturals: SharedNaturals::default(),
            elided_proof_deps: ElidedProofDepGraph::default(),
            arena_id: Some(arena.arena_id()),
            verified_decl_len: arena.decls.len(),
            waves_verified: 0,
            stats,
            failed: false,
            pending_delta: None,
        };
        (Ok(session), stats)
    }

    #[inline]
    pub fn cache_stats(&self) -> CacheStats {
        CacheStats::default()
    }

    pub fn checkpoint(&self, arena: &GlobalArena) -> V2Checkpoint {
        V2Checkpoint {
            owned: self.owned.full_checkpoint(),
            elided_deps: self.elided_proof_deps.checkpoint(),
            names_cutoff: arena.names.len() as u32,
            verified_decl_len: self.verified_decl_len,
            waves_verified: self.waves_verified,
            stats: self.stats,
        }
    }

    /// Begin an RAII transaction over `(self, arena)` that automatically rolls back both
    /// `V2Session` and `GlobalArena` on `Drop` unless `commit()` is called.
    pub fn begin_tx<'a>(&'a mut self, arena: &'a mut GlobalArena) -> V2Transaction<'a> {
        let arena_ckpt = arena.checkpoint();
        let v2_ckpt = self.checkpoint(arena);
        V2Transaction {
            session: self,
            arena,
            arena_ckpt,
            v2_ckpt,
            by_name_undo: Vec::new(),
            decl_upgrade_undo: Vec::new(),
            committed: false,
        }
    }

    /// Convenience wrapper over `check_delta_with_policy` using the session's configured policy.
    pub fn check_delta(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
    ) -> (KernelOutcome, CheckStats) {
        self.check_delta_with_policy(
            arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            self.config.policy,
        )
    }

    /// Verify a `.kproof` delta (newly appended decls `verified_decl_len..arena.decls.len()`,
    /// plus `upgraded_indices` and `extra_theorems`) under `wave_policy` without poisoning
    /// the committed base on error. Caller MUST invoke `rollback_delta()` before rolling
    /// back `arena` (matching `KProofDaemonBackend::rollback_after_check`).
    pub fn check_delta_with_policy(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        if self.pending_delta.is_some() {
            self.rollback_delta();
        }
        let wave_decl_start = self.verified_decl_len;
        let base_ckpt = self.checkpoint(arena);
        let mut by_name_undo: Vec<(u32, u32)> = Vec::new();
        let mut decl_upgrade_undo: Vec<(usize, DeclEntry)> = Vec::new();

        let (outcome, delta_stats) = self.verify_delta_inner(
            arena,
            wave_decl_start,
            num_threads,
            upgraded_indices,
            extra_theorems,
            wave_policy,
            Some(&mut by_name_undo),
            Some(&mut decl_upgrade_undo),
            false,
        );

        // Always stash undo state so `rollback_delta()` restores the base identically whether
        // the delta request was Accepted, Rejected, or Declined.
        self.pending_delta = Some(Box::new(PendingDeltaUndo {
            ckpt: base_ckpt,
            by_name_undo,
            decl_upgrade_undo,
        }));
        (outcome, delta_stats)
    }

    /// Roll back the most recent `check_delta_with_policy()` call in O(delta) time,
    /// restoring `OwnedProgram`, `by_name`, upgraded base decls, `SharedNaturals`, and
    /// `ElidedProofDepGraph` to the committed base checkpoint.
    pub fn rollback_delta(&mut self) {
        self.failed = false;
        let Some(mut undo) = self.pending_delta.take() else {
            return;
        };
        for &(_, old_entry) in &undo.decl_upgrade_undo {
            self.naturals.remove_name(old_entry.name);
        }
        self.naturals.retain_names_below(undo.ckpt.names_cutoff);
        self.owned.rollback_full(
            undo.ckpt.owned,
            &mut undo.by_name_undo,
            &mut undo.decl_upgrade_undo,
        );
        self.elided_proof_deps.rollback(undo.ckpt.elided_deps);
        self.verified_decl_len = undo.ckpt.verified_decl_len;
        self.waves_verified = undo.ckpt.waves_verified;
        self.stats = undo.ckpt.stats;
    }

    #[inline]
    pub fn stats(&self) -> CheckStats {
        self.stats
    }

    #[inline]
    pub fn verified_decl_len(&self) -> usize {
        self.verified_decl_len
    }

    #[inline]
    pub fn waves_verified(&self) -> usize {
        self.waves_verified
    }

    #[inline]
    pub fn arena_id(&self) -> Option<u64> {
        self.arena_id
    }

    fn check_arena_identity(&mut self, arena: &GlobalArena) -> Result<(), KernelOutcome> {
        match self.arena_id {
            Some(expected) if expected != arena.arena_id() => {
                self.failed = true;
                Err(KernelOutcome::Rejected(KernelError::new(
                    "ARENA_MISMATCH",
                    format!(
                        "arena identity {} does not match streaming v2 session arena {expected}",
                        arena.arena_id()
                    ),
                )))
            }
            None => {
                self.arena_id = Some(arena.arena_id());
                Ok(())
            }
            Some(_) => Ok(()),
        }
    }

    /// Phase-A2 durable wave verification: incrementally synchronize durable declarations
    /// in `wave_decl_start..arena.decls.len()` and verify all new logical groups + compiler
    /// partials before ephemeral theorem proofs are materialized.
    pub fn verify_wave_durable(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }
        if wave_decl_start != self.verified_decl_len || wave_decl_start > arena.decls.len() {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "wave_decl_start {wave_decl_start} does not match verified_decl_len {} (arena has {} decls)",
                    self.verified_decl_len,
                    arena.decls.len()
                ),
            ));
        }

        let setup_start = Timer::now();
        let wave_decls = arena.decls.len() - wave_decl_start;
        self.stats.total_decls += wave_decls;

        if let Err(err) = self.owned.sync_exprs(arena) {
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return err.into_outcome();
        }
        let delta = match self.owned.sync_decls(arena, wave_decl_start, self.config.policy) {
            Ok(d) => d,
            Err(err) => {
                self.stats.dag_time += setup_start.elapsed();
                self.failed = true;
                return err.into_outcome();
            }
        };
        self.stats.unsafe_skipped += delta.unsafe_skipped;
        self.stats.trust_axioms += delta.trust_axioms;
        self.stats.inductive_blocks += delta.inductive_blocks;
        self.stats.dag_time += setup_start.elapsed();

        let check_start = Timer::now();
        let workers = resolve_threads(self.config.num_threads);
        let checked_res: R<usize> = (|| {
            let program = self.owned.view(arena);
            let prim = Primitives::new(&program);
            let mut checked = run_groups(
                &program,
                &program.groups[delta.groups_start..],
                &prim,
                &self.naturals,
                workers,
            )?;
            if program.first_decline.is_none() {
                checked += run_compiler_partials(
                    &program,
                    &program.compiler_partials[delta.partials_start..],
                    &prim,
                    &self.naturals,
                    workers,
                )?;
            }
            Ok(checked)
        })();
        self.stats.check_time += check_start.elapsed();

        match checked_res {
            Ok(checked) => {
                self.stats.safe_checked += checked;
                if let Some(decline_name) = self.owned.first_decline {
                    self.failed = true;
                    return KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    ));
                }
                self.verified_decl_len = arena.decls.len();
                KernelOutcome::Accepted
            }
            Err(e) => {
                self.failed = true;
                e.into_outcome()
            }
        }
    }

    /// Phase-C ephemeral theorem verification: cycle-check and verify all materialized wave
    /// theorem proof bodies + `extra_theorems`, then unconditionally restore swapped slots and
    /// roll back ephemeral expressions before Phase-D arena rollback.
    pub fn verify_wave_theorems_with_extras(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }
        let durable_end = self.verified_decl_len;
        if durable_end != arena.decls.len() || wave_decl_start > durable_end {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "verify_wave_theorems requires verified_decl_len ({durable_end}) == arena.decls.len() ({}) and wave_decl_start ({wave_decl_start}) <= durable_end",
                    arena.decls.len()
                ),
            ));
        }
        if materialized_theorem_slots.is_empty() && extra_theorems.is_empty() {
            self.waves_verified += 1;
            return KernelOutcome::Accepted;
        }

        let setup_start = Timer::now();
        for &slot in materialized_theorem_slots {
            if slot >= durable_end {
                self.stats.dag_time += setup_start.elapsed();
                self.failed = true;
                return KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!("materialized theorem slot {slot} exceeds durable_end {durable_end}"),
                ));
            }
            if decl_unit_span(arena, slot).2 {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!(
                        "materialized slot {slot} ({name}) cannot be inside an inductive block"
                    ),
                );
                prefix_decl_name(&mut err, &name);
                self.stats.dag_time += setup_start.elapsed();
                self.failed = true;
                return KernelOutcome::Rejected(err);
            }
            match &arena.decls[slot] {
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    ..
                } => {
                    if let Err(outcome) = map_kernel_outcome(
                        arena,
                        *name,
                        check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
                    ) {
                        self.stats.dag_time += setup_start.elapsed();
                        self.failed = true;
                        return outcome;
                    }
                }
                other @ Decl::Axiom { .. }
                | other @ Decl::Definition { .. }
                | other @ Decl::Opaque { .. }
                | other @ Decl::Quot { .. }
                | other @ Decl::Inductive(_)
                | other @ Decl::Constructor(_)
                | other @ Decl::Recursor(_) => {
                    let name = format_name(arena, other.name());
                    let mut err = KernelError::new(
                        "INVALID_MATERIALIZED_THEOREM",
                        format!("materialized slot {slot} ({name}) must be a Theorem"),
                    );
                    prefix_decl_name(&mut err, &name);
                    self.stats.dag_time += setup_start.elapsed();
                    self.failed = true;
                    return KernelOutcome::Rejected(err);
                }
            }
        }

        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, extra_theorems, durable_end)
        {
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return outcome;
        }
        if let Err(outcome) = check_wave_theorem_cycles(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            &self.elided_proof_deps,
        ) {
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return outcome;
        }

        let ckpt = self.owned.checkpoint();
        if let Err(err) = self.owned.sync_exprs(arena) {
            self.owned.rollback_ephemeral(ckpt);
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return err.into_outcome();
        }

        let mut seen_v2: Set<usize> = Set::default();
        let mut slots_work: Vec<(usize, usize, DeclEntry)> =
            Vec::with_capacity(materialized_theorem_slots.len());
        let mut extra_entries: Vec<DeclEntry> = Vec::with_capacity(extra_theorems.len());

        let prep_res: R<()> = (|| {
            for &slot in materialized_theorem_slots {
                let decl = &arena.decls[slot];
                let name = decl.name();
                let raw = self
                    .owned
                    .by_name
                    .get(name.0 as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                if raw >= PARTIAL_BIT {
                    return Err(V2Error::invalid(
                        "INVALID_MATERIALIZED_THEOREM",
                        format!(
                            "materialized theorem {} has no logical declaration slot",
                            format_name(arena, name)
                        ),
                    ));
                }
                let v2_idx = raw as usize;
                if !seen_v2.insert(v2_idx) {
                    continue;
                }
                let entry = self.owned.translate_theorem_decl(arena, decl)?;
                let mut target_entry = self.owned.decls[v2_idx];
                target_entry.kind = entry.kind;
                slots_work.push((slot, v2_idx, target_entry));
            }
            for td in extra_theorems {
                let entry = self.owned.translate_theorem_decl(arena, td)?;
                extra_entries.push(entry);
            }
            Ok(())
        })();
        let slot_units: Vec<usize> = slots_work.iter().map(|&(slot, _, _)| slot).collect();
        let levels = if prep_res.is_ok() {
            partition_work_levels(arena, &slot_units)
        } else {
            Vec::new()
        };
        self.stats.dag_time += setup_start.elapsed();

        let check_start = Timer::now();
        let mut swapped: Vec<(usize, DeclKind)> = Vec::with_capacity(slots_work.len());
        let check_res: R<()> = match prep_res {
            Ok(()) => {
                let workers = resolve_threads(self.config.num_threads);
                let mut run_res: R<()> = Ok(());
                for level in levels {
                    let level_entries: Vec<DeclEntry> =
                        level.iter().map(|&idx| slots_work[idx].2).collect();
                    let lvl_ok = {
                        let program = self.owned.view(arena);
                        let prim = Primitives::new(&program);
                        run_theorems(&program, &level_entries, &prim, &self.naturals, workers)
                            .map(|_| ())
                    };
                    if let Err(e) = lvl_ok {
                        run_res = Err(e);
                        break;
                    }
                    // Expose verified theorem bodies ONLY after their topological level passes
                    // so no dependent theorem can ever unfold an unverified (possibly diverging) body.
                    for idx in level {
                        let (_, v2_idx, entry) = slots_work[idx];
                        let old_kind = self.owned.decls[v2_idx].kind;
                        self.owned.decls[v2_idx].kind = entry.kind;
                        swapped.push((v2_idx, old_kind));
                    }
                }
                if run_res.is_ok() && !extra_entries.is_empty() {
                    let program = self.owned.view(arena);
                    let prim = Primitives::new(&program);
                    run_res = run_theorems(&program, &extra_entries, &prim, &self.naturals, workers)
                        .map(|_| ());
                }
                run_res
            }
            Err(e) => Err(e),
        };
        self.stats.check_time += check_start.elapsed();

        // Unconditionally restore swapped kinds and roll back ephemeral proof expressions
        // before Phase-D arena rollback.
        for (v2_idx, old_kind) in swapped.into_iter().rev() {
            self.owned.decls[v2_idx].kind = old_kind;
        }
        self.owned.rollback_ephemeral(ckpt);

        match check_res {
            Ok(()) => {
                self.stats.safe_checked += extra_theorems.len();
                self.elided_proof_deps.record_theorem_vals(
                    arena,
                    materialized_theorem_slots,
                    extra_theorems,
                );
                self.waves_verified += 1;
                KernelOutcome::Accepted
            }
            Err(e) => {
                self.failed = true;
                e.into_outcome()
            }
        }
    }

    /// Convenience wrapper over `verify_wave_theorems_with_extras` with no extra theorems.
    pub fn verify_wave_theorems(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
    ) -> KernelOutcome {
        self.verify_wave_theorems_with_extras(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            &[],
        )
    }

    /// Convenience wrapper over `verify_wave_with_extras_and_policy` using the session's policy.
    pub fn verify_wave(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
    ) -> KernelOutcome {
        self.verify_wave_with_extras_and_policy(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            &[],
            self.config.policy,
        )
    }

    /// Convenience wrapper over `verify_wave_with_extras_and_policy` with `extra_theorems`
    /// under the session's configured policy.
    pub fn verify_wave_with_extras(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
    ) -> KernelOutcome {
        self.verify_wave_with_extras_and_policy(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            self.config.policy,
        )
    }

    /// Incrementally verify newly appended wave declarations `wave_decl_start..arena.decls.len()`
    /// plus any upgraded base theorem slots (`< wave_decl_start`) and `extra_theorems` under an
    /// explicit `wave_policy` (e.g., `CheckPolicy::StrictArena` for `.kproof` overlays).
    pub fn verify_wave_with_extras_and_policy(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        wave_policy: CheckPolicy,
    ) -> KernelOutcome {
        let (outcome, _) = self.verify_delta_inner(
            arena,
            wave_decl_start,
            self.config.num_threads,
            materialized_theorem_slots,
            extra_theorems,
            wave_policy,
            None,
            None,
            true,
        );
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_delta_inner(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        num_threads: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        wave_policy: CheckPolicy,
        by_name_undo: Option<&mut Vec<(u32, u32)>>,
        mut decl_upgrade_undo: Option<&mut Vec<(usize, DeclEntry)>>,
        poison_on_error: bool,
    ) -> (KernelOutcome, CheckStats) {
        let mut delta_stats = CheckStats::default();
        if self.failed {
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "SESSION_FAILED",
                    "streaming v2 session already aborted after a prior error",
                )),
                delta_stats,
            );
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            if !poison_on_error {
                self.failed = false;
            }
            return (outcome, delta_stats);
        }
        if wave_decl_start != self.verified_decl_len || wave_decl_start > arena.decls.len() {
            if poison_on_error {
                self.failed = true;
            }
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!(
                        "wave_decl_start {wave_decl_start} does not match verified_decl_len {} (arena has {} decls)",
                        self.verified_decl_len,
                        arena.decls.len()
                    ),
                )),
                delta_stats,
            );
        }

        let setup_start = Timer::now();
        let mut upgraded_base_indices = Vec::new();
        let mut seen_upgraded: Set<usize> = Set::default();
        let mut wave_materialized_slots = Vec::new();
        let mut wave_materialized_set: Set<usize> = Set::default();
        for &slot in materialized_theorem_slots {
            if slot >= arena.decls.len() {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (
                    KernelOutcome::Rejected(KernelError::new(
                        "INVALID_WAVE_RANGE",
                        format!(
                            "materialized theorem slot {slot} exceeds arena decl count {}",
                            arena.decls.len()
                        ),
                    )),
                    delta_stats,
                );
            }
            if decl_unit_span(arena, slot).2 {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!(
                        "materialized slot {slot} ({name}) cannot be inside an inductive block"
                    ),
                );
                prefix_decl_name(&mut err, &name);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (KernelOutcome::Rejected(err), delta_stats);
            }
            if !matches!(arena.decls[slot], Decl::Theorem { .. }) {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!("materialized slot {slot} ({name}) must be a Theorem"),
                );
                prefix_decl_name(&mut err, &name);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (KernelOutcome::Rejected(err), delta_stats);
            }
            if slot < wave_decl_start {
                if seen_upgraded.insert(slot) {
                    upgraded_base_indices.push(slot);
                }
            } else if wave_materialized_set.insert(slot) {
                wave_materialized_slots.push(slot);
            }
        }

        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, extra_theorems, arena.decls.len())
        {
            let dt = setup_start.elapsed();
            self.stats.dag_time += dt;
            delta_stats.dag_time = dt;
            if poison_on_error {
                self.failed = true;
            }
            return (outcome, delta_stats);
        }
        if let Err(outcome) = check_wave_theorem_cycles(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            &self.elided_proof_deps,
        ) {
            let dt = setup_start.elapsed();
            self.stats.dag_time += dt;
            delta_stats.dag_time = dt;
            if poison_on_error {
                self.failed = true;
            }
            return (outcome, delta_stats);
        }

        let wave_decls = arena.decls.len() - wave_decl_start;
        self.stats.total_decls += wave_decls;
        delta_stats.total_decls = wave_decls;

        // In persistent single-phase streaming (`poison_on_error == true`), any materialized
        // theorems or extra theorems may have their proof-exclusive expressions reclaimed by
        // the caller in Phase D (`arena.rollback(proof_ckpt)`). Sync durable expressions first,
        // checkpoint before syncing ephemeral proof expressions, and unconditionally roll back
        // ephemeral expressions + restore theorem stubs after verification.
        let reclaim_ephemeral =
            poison_on_error && (!materialized_theorem_slots.is_empty() || !extra_theorems.is_empty());
        let ephem_set_opt = if wave_materialized_set.is_empty() {
            None
        } else {
            Some(&wave_materialized_set)
        };

        let (delta, ephem_ckpt) = if reclaim_ephemeral {
            let durable_expr_hi = compute_durable_expr_hi(
                arena,
                wave_decl_start,
                &wave_materialized_set,
                self.owned.synced_exprs,
            );
            if let Err(err) = self.owned.sync_exprs_up_to(arena, durable_expr_hi) {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            let delta = match self.owned.sync_decls_tracked(
                arena,
                wave_decl_start,
                wave_policy,
                by_name_undo,
                ephem_set_opt,
            ) {
                Ok(d) => d,
                Err(err) => {
                    let dt = setup_start.elapsed();
                    self.stats.dag_time += dt;
                    delta_stats.dag_time = dt;
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (err.into_outcome(), delta_stats);
                }
            };
            let ckpt = self.owned.checkpoint();
            if let Err(err) = self.owned.sync_exprs(arena) {
                self.owned.rollback_ephemeral(ckpt);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            (delta, Some(ckpt))
        } else {
            if let Err(err) = self.owned.sync_exprs(arena) {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            let delta = match self.owned.sync_decls_tracked(
                arena,
                wave_decl_start,
                wave_policy,
                by_name_undo,
                ephem_set_opt,
            ) {
                Ok(d) => d,
                Err(err) => {
                    let dt = setup_start.elapsed();
                    self.stats.dag_time += dt;
                    delta_stats.dag_time = dt;
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (err.into_outcome(), delta_stats);
                }
            };
            (delta, None)
        };

        self.stats.unsafe_skipped += delta.unsafe_skipped;
        self.stats.trust_axioms += delta.trust_axioms;
        self.stats.inductive_blocks += delta.inductive_blocks;
        delta_stats.unsafe_skipped = delta.unsafe_skipped;
        delta_stats.trust_axioms = delta.trust_axioms;
        delta_stats.inductive_blocks = delta.inductive_blocks;

        enum DeltaWorkItem {
            Group(source::Group),
            Theorem {
                v2_idx: usize,
                entry: DeclEntry,
                counts_safe: bool,
            },
        }

        let need_level_sched =
            !upgraded_base_indices.is_empty() || !wave_materialized_slots.is_empty();
        let mut work_items: Vec<DeltaWorkItem> = Vec::new();
        let mut work_units: Vec<usize> = Vec::new();
        let mut extra_entries: Vec<DeclEntry> = Vec::with_capacity(extra_theorems.len());

        let prep_res: R<()> = (|| {
            if need_level_sched {
                let groups_len = self.owned.groups.len();
                for gi in delta.groups_start..groups_len {
                    let g = self.owned.groups[gi];
                    let first_name = NameId(self.owned.decls[g.first as usize].name);
                    let slot = arena
                        .get_decl_id(first_name)
                        .map(|d| d.0 as usize)
                        .unwrap_or(usize::MAX);
                    if wave_materialized_set.contains(&slot) {
                        continue;
                    }
                    let unit = if slot < arena.decls.len() {
                        decl_unit_span(arena, slot).0
                    } else {
                        slot
                    };
                    work_items.push(DeltaWorkItem::Group(g));
                    work_units.push(unit);
                }
                for &slot in &wave_materialized_slots {
                    let decl = &arena.decls[slot];
                    let name = decl.name();
                    let raw = self
                        .owned
                        .by_name
                        .get(name.0 as usize)
                        .copied()
                        .unwrap_or(u32::MAX);
                    if raw == u32::MAX && self.owned.first_decline.is_some() {
                        continue;
                    }
                    if raw >= PARTIAL_BIT {
                        return Err(V2Error::invalid(
                            "INVALID_MATERIALIZED_THEOREM",
                            format!(
                                "materialized theorem {} has no logical declaration slot",
                                format_name(arena, name)
                            ),
                        ));
                    }
                    let v2_idx = raw as usize;
                    let entry = self.owned.translate_theorem_decl(arena, decl)?;
                    let mut target_entry = self.owned.decls[v2_idx];
                    target_entry.kind = entry.kind;
                    work_items.push(DeltaWorkItem::Theorem {
                        v2_idx,
                        entry: target_entry,
                        counts_safe: true,
                    });
                    work_units.push(slot);
                }
                for &slot in &upgraded_base_indices {
                    let decl = &arena.decls[slot];
                    let name = decl.name();
                    let raw = self
                        .owned
                        .by_name
                        .get(name.0 as usize)
                        .copied()
                        .unwrap_or(u32::MAX);
                    if raw >= PARTIAL_BIT {
                        return Err(V2Error::invalid(
                            "INVALID_MATERIALIZED_THEOREM",
                            format!(
                                "upgraded theorem {} has no logical declaration slot",
                                format_name(arena, name)
                            ),
                        ));
                    }
                    let v2_idx = raw as usize;
                    let entry = self.owned.translate_theorem_decl(arena, decl)?;
                    let mut target_entry = self.owned.decls[v2_idx];
                    target_entry.kind = entry.kind;
                    work_items.push(DeltaWorkItem::Theorem {
                        v2_idx,
                        entry: target_entry,
                        counts_safe: !poison_on_error,
                    });
                    work_units.push(slot);
                }
            }
            for td in extra_theorems {
                let entry = self.owned.translate_theorem_decl(arena, td)?;
                extra_entries.push(entry);
            }
            Ok(())
        })();
        let levels = if prep_res.is_ok() && need_level_sched {
            partition_work_levels(arena, &work_units)
        } else {
            Vec::new()
        };
        let dt = setup_start.elapsed();
        self.stats.dag_time += dt;
        delta_stats.dag_time = dt;
        if let Err(e) = prep_res {
            if let Some(ckpt) = ephem_ckpt {
                self.owned.rollback_ephemeral(ckpt);
            }
            if poison_on_error {
                self.failed = true;
            }
            return (e.into_outcome(), delta_stats);
        }

        let check_start = Timer::now();
        let workers = resolve_threads(num_threads);
        let mut swapped: Vec<(usize, DeclKind)> = Vec::new();
        let checked_res: R<usize> = (|| {
            let mut checked = 0usize;
            if !need_level_sched {
                let program = self.owned.view(arena);
                let prim = Primitives::new(&program);
                checked += run_groups(
                    &program,
                    &program.groups[delta.groups_start..],
                    &prim,
                    &self.naturals,
                    workers,
                )?;
            } else {
                for level in levels {
                    let mut lvl_groups: Vec<source::Group> = Vec::new();
                    let mut lvl_thms: Vec<(usize, DeclEntry, bool)> = Vec::new();
                    for item_idx in level {
                        match work_items[item_idx] {
                            DeltaWorkItem::Group(g) => lvl_groups.push(g),
                            DeltaWorkItem::Theorem {
                                v2_idx,
                                entry,
                                counts_safe,
                            } => lvl_thms.push((v2_idx, entry, counts_safe)),
                        }
                    }
                    {
                        let program = self.owned.view(arena);
                        let prim = Primitives::new(&program);
                        if !lvl_groups.is_empty() {
                            checked +=
                                run_groups(&program, &lvl_groups, &prim, &self.naturals, workers)?;
                        }
                        if !lvl_thms.is_empty() {
                            let entries: Vec<DeclEntry> =
                                lvl_thms.iter().map(|&(_, e, _)| e).collect();
                            let _ =
                                run_theorems(&program, &entries, &prim, &self.naturals, workers)?;
                            for &(_, _, counts_safe) in &lvl_thms {
                                if counts_safe {
                                    checked += 1;
                                }
                            }
                        }
                    }
                    // Expose verified theorem bodies ONLY after their topological level passes.
                    for (v2_idx, entry, _) in lvl_thms {
                        let old_entry = self.owned.decls[v2_idx];
                        if !reclaim_ephemeral {
                            if let Some(undo) = decl_upgrade_undo.as_deref_mut() {
                                undo.push((v2_idx, old_entry));
                            }
                        }
                        self.owned.decls[v2_idx].kind = entry.kind;
                        if reclaim_ephemeral {
                            swapped.push((v2_idx, old_entry.kind));
                        }
                    }
                }
            }
            if !extra_entries.is_empty() {
                let program = self.owned.view(arena);
                let prim = Primitives::new(&program);
                checked +=
                    run_theorems(&program, &extra_entries, &prim, &self.naturals, workers)?;
            }
            if self.owned.first_decline.is_none()
                && delta.partials_start < self.owned.compiler_partials.len()
            {
                let program = self.owned.view(arena);
                let prim = Primitives::new(&program);
                checked += run_compiler_partials(
                    &program,
                    &program.compiler_partials[delta.partials_start..],
                    &prim,
                    &self.naturals,
                    workers,
                )?;
            }
            Ok(checked)
        })();
        let ct = check_start.elapsed();
        self.stats.check_time += ct;
        delta_stats.check_time = ct;

        if let Some(ckpt) = ephem_ckpt {
            for (v2_idx, old_kind) in swapped.into_iter().rev() {
                self.owned.decls[v2_idx].kind = old_kind;
            }
            self.owned.rollback_ephemeral(ckpt);
        }

        match checked_res {
            Ok(checked) => {
                self.stats.safe_checked += checked;
                delta_stats.safe_checked = checked;
                if let Some(decline_name) = self.owned.first_decline {
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (
                        KernelOutcome::Declined(format!(
                            "unsupported compiler axiom: {}",
                            format_name(arena, decline_name)
                        )),
                        delta_stats,
                    );
                }
                self.verified_decl_len = arena.decls.len();
                self.elided_proof_deps.record_theorem_vals(
                    arena,
                    materialized_theorem_slots,
                    extra_theorems,
                );
                self.waves_verified += 1;
                (KernelOutcome::Accepted, delta_stats)
            }
            Err(e) => {
                if poison_on_error {
                    self.failed = true;
                }
                (e.into_outcome(), delta_stats)
            }
        }
    }
}

/// Single local declaration (`FVarId` hypothesis or `let`-binding) inside a `LocalCtx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalDecl {
    pub fvar_id: FVarId,
    pub user_name: NameId,
    pub ty: ExprId,
    pub let_val: Option<ExprId>,
}

/// Checkpoint token for O(delta) rollback of a `LocalCtx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalCtxCheckpoint {
    len: usize,
}

/// Ordered local context mapping free variables (`FVarId`) to their declared types
/// and optional `let`-values for elaborator / LSP queries on `V2Transaction`.
#[derive(Clone, Debug, Default)]
pub struct LocalCtx {
    decls: Vec<LocalDecl>,
    by_id: Map<FVarId, usize>,
}

impl LocalCtx {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.decls.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.decls.is_empty()
    }

    #[inline]
    pub fn decls(&self) -> &[LocalDecl] {
        &self.decls
    }

    #[inline]
    pub fn get(&self, id: FVarId) -> Option<&LocalDecl> {
        self.by_id.get(&id).map(|&idx| &self.decls[idx])
    }

    /// Push a local hypothesis `(fvar_id : ty)`. Rejects duplicate `FVarId`s.
    pub fn push_local(
        &mut self,
        fvar_id: FVarId,
        user_name: NameId,
        ty: ExprId,
    ) -> Result<(), KernelError> {
        if self.by_id.contains_key(&fvar_id) {
            return Err(KernelError::new(
                "DUPLICATE_FVAR",
                format!("duplicate local FVarId {}", fvar_id.0),
            ));
        }
        let idx = self.decls.len();
        self.decls.push(LocalDecl {
            fvar_id,
            user_name,
            ty,
            let_val: None,
        });
        self.by_id.insert(fvar_id, idx);
        Ok(())
    }

    /// Push a local `let`-binding `(fvar_id : ty := val)`. Rejects duplicate `FVarId`s.
    pub fn push_let(
        &mut self,
        fvar_id: FVarId,
        user_name: NameId,
        ty: ExprId,
        val: ExprId,
    ) -> Result<(), KernelError> {
        if self.by_id.contains_key(&fvar_id) {
            return Err(KernelError::new(
                "DUPLICATE_FVAR",
                format!("duplicate local FVarId {}", fvar_id.0),
            ));
        }
        let idx = self.decls.len();
        self.decls.push(LocalDecl {
            fvar_id,
            user_name,
            ty,
            let_val: Some(val),
        });
        self.by_id.insert(fvar_id, idx);
        Ok(())
    }

    /// Pop the most recently pushed local declaration.
    pub fn pop(&mut self) -> Option<LocalDecl> {
        let decl = self.decls.pop()?;
        self.by_id.remove(&decl.fvar_id);
        Some(decl)
    }

    #[inline]
    pub fn checkpoint(&self) -> LocalCtxCheckpoint {
        LocalCtxCheckpoint {
            len: self.decls.len(),
        }
    }

    /// Roll back all locals pushed after `ckpt`.
    pub fn rollback(&mut self, ckpt: LocalCtxCheckpoint) {
        while self.decls.len() > ckpt.len {
            if let Some(d) = self.decls.pop() {
                self.by_id.remove(&d.fvar_id);
            }
        }
    }
}

fn validate_tx_expr(arena: &GlobalArena, expr: ExprId) -> R<()> {
    let Some(hot) = arena.expr_hot.get(expr.0 as usize) else {
        return Err(V2Error::invalid(
            "INVALID_EXPR",
            format!("expression id {} out of bounds", expr.0),
        ));
    };
    if hot.loose_bvar_range > 0 {
        return Err(V2Error::invalid(
            "LOOSE_BVAR",
            format!("expression {} contains loose bound variables", expr.0),
        ));
    }
    Ok(())
}

impl Check<'_> {
    fn prepare_local_ctx(
        &mut self,
        ctx: &LocalCtx,
        root_env: Env,
    ) -> R<Map<u32, FVarId>> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = false;
        let mut local_to_fvar: Map<u32, FVarId> = Map::default();
        self.fvar_vals = Some(Map::default());
        for decl in ctx.decls() {
            validate_tx_expr(self.p.arena, decl.ty)?;
            let ty_v = self.eval(decl.ty.0, root_env)?;
            let _ = self.sort(ty_v)?;
            if let Some(val_e) = decl.let_val {
                validate_tx_expr(self.p.arena, val_e)?;
                let val_v = self.eval(val_e.0, root_env)?;
                self.check(val_v, ty_v)?;
                self.fvar_vals
                    .as_mut()
                    .expect("fvar_vals initialized")
                    .insert(decl.fvar_id.0, val_v);
            } else {
                let lv = self.local(ty_v);
                let Val::Local(raw_id, _) = self.node(lv) else {
                    unreachable!("local returns Val::Local")
                };
                local_to_fvar.insert(raw_id, decl.fvar_id);
                self.fvar_vals
                    .as_mut()
                    .expect("fvar_vals initialized")
                    .insert(decl.fvar_id.0, lv);
            }
        }
        Ok(local_to_fvar)
    }

    fn bind_query_level_params(&mut self, params: List) -> Env {
        if params == 0 {
            return 0;
        }
        let n = self.p.lists.get(params).len();
        let mut xs = SmallArgs::new();
        for i in 1..=n {
            xs.push(self.h.levels.param(i as u32));
        }
        let args = self.h.levels.lists.intern(&xs);
        self.root(params, args)
    }
}

/// RAII transactional guard over `(V2Session, GlobalArena)`.
/// Automatically rolls back both `V2Session` and `GlobalArena` on `Drop` unless `commit()` is called.
pub struct V2Transaction<'a> {
    session: &'a mut V2Session,
    arena: &'a mut GlobalArena,
    arena_ckpt: ArenaCheckpoint,
    v2_ckpt: V2Checkpoint,
    by_name_undo: Vec<(u32, u32)>,
    decl_upgrade_undo: Vec<(usize, DeclEntry)>,
    committed: bool,
}

impl<'a> V2Transaction<'a> {
    #[inline]
    pub fn arena(&self) -> &GlobalArena {
        self.arena
    }

    #[inline]
    pub fn arena_mut(&mut self) -> &mut GlobalArena {
        self.arena
    }

    fn ensure_tx_ready(&mut self) -> Result<(), KernelError> {
        if self.session.failed {
            return Err(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if let Err(outcome) = self.session.check_arena_identity(self.arena) {
            return Err(match outcome {
                KernelOutcome::Rejected(err) => err,
                KernelOutcome::Declined(msg) => KernelError::new("DECLINED", msg),
                KernelOutcome::Accepted => unreachable!(),
            });
        }
        Ok(())
    }

    fn intern_query_level_params(&mut self, level_params: &[NameId]) -> Result<List, KernelError> {
        if level_params.is_empty() {
            return Ok(0);
        }
        let mut seen: Set<NameId> = Set::default();
        let mut raw = Vec::with_capacity(level_params.len());
        for &n in level_params {
            if (n.0 as usize) >= self.arena.names.len() {
                return Err(KernelError::new(
                    "INVALID_LEVEL_PARAM",
                    format!("level parameter name {} out of bounds", n.0),
                ));
            }
            if !seen.insert(n) {
                return Err(KernelError::new(
                    "DUPLICATE_LEVEL_PARAM",
                    format!("duplicate level parameter {}", format_name(self.arena, n)),
                ));
            }
            raw.push(n.0);
        }
        Ok(self.session.owned.lists.intern(&raw))
    }

    /// Infer the type of `expr` under local context `ctx` and universe parameters `level_params`,
    /// reading the resulting `Val` back into `GlobalArena`.
    pub fn infer_expr(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        level_params: &[NameId],
    ) -> Result<ExprId, KernelError> {
        self.ensure_tx_ready()?;
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        self.session
            .owned
            .sync_exprs(self.arena)
            .map_err(V2Error::into_kernel_error)?;
        let params_list = self.intern_query_level_params(level_params)?;
        let readback = {
            let program = self.session.owned.view(self.arena);
            let prim = Primitives::new(&program);
            let mut checker = Check::new(&program, prim, &self.session.naturals);
            let root_env = checker.bind_query_level_params(params_list);
            let local_to_fvar = checker
                .prepare_local_ctx(ctx, root_env)
                .map_err(V2Error::into_kernel_error)?;
            let v = checker
                .eval(expr.0, root_env)
                .map_err(V2Error::into_kernel_error)?;
            let ty = checker.infer(v).map_err(V2Error::into_kernel_error)?;
            checker
                .readback_val(ty, level_params, &local_to_fvar)
                .map_err(V2Error::into_kernel_error)?
        };
        Ok(readback.intern_into(self.arena))
    }

    /// Verify that `expected_ty` is a valid type (`Sort _`) and `expr : expected_ty`
    /// under `ctx` and `level_params`.
    pub fn check_expr(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        expected_ty: ExprId,
        level_params: &[NameId],
    ) -> Result<(), KernelError> {
        self.ensure_tx_ready()?;
        validate_tx_expr(self.arena, expected_ty).map_err(V2Error::into_kernel_error)?;
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        self.session
            .owned
            .sync_exprs(self.arena)
            .map_err(V2Error::into_kernel_error)?;
        let params_list = self.intern_query_level_params(level_params)?;
        let program = self.session.owned.view(self.arena);
        let prim = Primitives::new(&program);
        let mut checker = Check::new(&program, prim, &self.session.naturals);
        let root_env = checker.bind_query_level_params(params_list);
        let _ = checker
            .prepare_local_ctx(ctx, root_env)
            .map_err(V2Error::into_kernel_error)?;
        let exp_v = checker
            .eval(expected_ty.0, root_env)
            .map_err(V2Error::into_kernel_error)?;
        let _ = checker.sort(exp_v).map_err(V2Error::into_kernel_error)?;
        let v = checker
            .eval(expr.0, root_env)
            .map_err(V2Error::into_kernel_error)?;
        checker.check(v, exp_v).map_err(V2Error::into_kernel_error)
    }

    /// Decide definitional equality `lhs ≡ rhs` under `ctx` and `level_params`.
    pub fn is_def_eq(
        &mut self,
        ctx: &LocalCtx,
        lhs: ExprId,
        rhs: ExprId,
        level_params: &[NameId],
    ) -> Result<bool, KernelError> {
        self.ensure_tx_ready()?;
        validate_tx_expr(self.arena, lhs).map_err(V2Error::into_kernel_error)?;
        validate_tx_expr(self.arena, rhs).map_err(V2Error::into_kernel_error)?;
        self.session
            .owned
            .sync_exprs(self.arena)
            .map_err(V2Error::into_kernel_error)?;
        let params_list = self.intern_query_level_params(level_params)?;
        let program = self.session.owned.view(self.arena);
        let prim = Primitives::new(&program);
        let mut checker = Check::new(&program, prim, &self.session.naturals);
        let root_env = checker.bind_query_level_params(params_list);
        let _ = checker
            .prepare_local_ctx(ctx, root_env)
            .map_err(V2Error::into_kernel_error)?;
        let lv = checker
            .eval(lhs.0, root_env)
            .map_err(V2Error::into_kernel_error)?;
        let rv = checker
            .eval(rhs.0, root_env)
            .map_err(V2Error::into_kernel_error)?;
        checker.eq(lv, rv).map_err(V2Error::into_kernel_error)
    }

    /// Reduce `expr` to weak-head normal form under `ctx` and `level_params`,
    /// reading the reduced value back into `GlobalArena`.
    pub fn whnf(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        level_params: &[NameId],
    ) -> Result<ExprId, KernelError> {
        self.ensure_tx_ready()?;
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        self.session
            .owned
            .sync_exprs(self.arena)
            .map_err(V2Error::into_kernel_error)?;
        let params_list = self.intern_query_level_params(level_params)?;
        let readback = {
            let program = self.session.owned.view(self.arena);
            let prim = Primitives::new(&program);
            let mut checker = Check::new(&program, prim, &self.session.naturals);
            let root_env = checker.bind_query_level_params(params_list);
            let local_to_fvar = checker
                .prepare_local_ctx(ctx, root_env)
                .map_err(V2Error::into_kernel_error)?;
            let v = checker
                .eval(expr.0, root_env)
                .map_err(V2Error::into_kernel_error)?;
            let w = checker.whnf(v).map_err(V2Error::into_kernel_error)?;
            checker
                .readback_val(w, level_params, &local_to_fvar)
                .map_err(V2Error::into_kernel_error)?
        };
        Ok(readback.intern_into(self.arena))
    }

    fn verify_appended_tx_slice(
        &mut self,
        decl_start: usize,
        sub_arena_ckpt: ArenaCheckpoint,
        sub_owned_ckpt: OwnedFullCheckpoint,
        sub_by_name_len: usize,
        sub_stats: CheckStats,
    ) -> Result<(), KernelError> {
        let policy = self.session.config.policy;
        let res: Result<(), KernelError> = (|| {
            self.session
                .owned
                .sync_exprs(self.arena)
                .map_err(V2Error::into_kernel_error)?;
            let delta = self
                .session
                .owned
                .sync_decls_tracked(
                    self.arena,
                    decl_start,
                    policy,
                    Some(&mut self.by_name_undo),
                    None,
                )
                .map_err(V2Error::into_kernel_error)?;
            let checked = {
                let program = self.session.owned.view(self.arena);
                let prim = Primitives::new(&program);
                let mut checker = Check::new(&program, prim, &self.session.naturals);
                let mut n = 0usize;
                for &g in &program.groups[delta.groups_start..] {
                    n += checker.check_group(g).map_err(V2Error::into_kernel_error)?;
                }
                if program.first_decline.is_none() {
                    let partials = &program.compiler_partials[delta.partials_start..];
                    for &d in partials {
                        checker
                            .check_partial_type(d)
                            .map_err(V2Error::into_kernel_error)?;
                    }
                    for &d in partials {
                        checker
                            .check_partial_body(d)
                            .map_err(V2Error::into_kernel_error)?;
                    }
                    n += partials.len();
                }
                n
            };
            if let Some(decline_name) = self.session.owned.first_decline {
                return Err(KernelError::new(
                    "DECLINED",
                    format!(
                        "unsupported compiler axiom: {}",
                        format_name(self.arena, decline_name)
                    ),
                ));
            }
            self.session.stats.total_decls += self.arena.decls.len() - decl_start;
            self.session.stats.safe_checked += checked;
            self.session.stats.unsafe_skipped += delta.unsafe_skipped;
            self.session.stats.trust_axioms += delta.trust_axioms;
            self.session.stats.inductive_blocks += delta.inductive_blocks;
            self.session.verified_decl_len = self.arena.decls.len();
            Ok(())
        })();

        if res.is_err() {
            let mut tail_by_name = self.by_name_undo.split_off(sub_by_name_len);
            let mut empty_upgrades = Vec::new();
            self.session
                .owned
                .rollback_full(sub_owned_ckpt, &mut tail_by_name, &mut empty_upgrades);
            self.session.stats = sub_stats;
            self.session.verified_decl_len = decl_start;
            self.arena.rollback(sub_arena_ckpt);
        }
        res
    }

    /// Incrementally add and type-check a single non-inductive declaration inside this transaction.
    /// On error, atomically rolls back just this declaration so the transaction remains clean.
    pub fn add_decl(&mut self, decl: Decl) -> Result<DeclId, KernelError> {
        self.ensure_tx_ready()?;
        if matches!(
            decl,
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
        ) {
            return Err(KernelError::new(
                "ORPHAN_IND_DECL",
                "use add_inductive_block for Inductive/Constructor/Recursor declarations",
            ));
        }
        if self.session.verified_decl_len != self.arena.decls.len() {
            return Err(KernelError::new(
                "INVALID_WAVE_RANGE",
                "arena contains unverified declarations before add_decl",
            ));
        }
        let decl_start = self.arena.decls.len();
        let sub_arena_ckpt = self.arena.checkpoint();
        let sub_owned_ckpt = self.session.owned.full_checkpoint();
        let sub_by_name_len = self.by_name_undo.len();
        let sub_stats = self.session.stats;

        let id = self.arena.push_decl(decl);
        self.verify_appended_tx_slice(
            decl_start,
            sub_arena_ckpt,
            sub_owned_ckpt,
            sub_by_name_len,
            sub_stats,
        )?;
        Ok(id)
    }

    /// Incrementally add and type-check a complete inductive family block (`types`, `ctors`, `recs`)
    /// inside this transaction. On error, atomically rolls back just this block.
    pub fn add_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) -> Result<InductiveBlockSpan, KernelError> {
        self.ensure_tx_ready()?;
        if types.is_empty() {
            return Err(KernelError::new(
                "INVALID_IND_BLOCK_SPAN",
                "inductive block must contain at least one inductive type",
            ));
        }
        if self.session.verified_decl_len != self.arena.decls.len() {
            return Err(KernelError::new(
                "INVALID_WAVE_RANGE",
                "arena contains unverified declarations before add_inductive_block",
            ));
        }
        let decl_start = self.arena.decls.len();
        let sub_arena_ckpt = self.arena.checkpoint();
        let sub_owned_ckpt = self.session.owned.full_checkpoint();
        let sub_by_name_len = self.by_name_undo.len();
        let sub_stats = self.session.stats;

        let types_start = self.arena.decls.len() as u32;
        for ind in types {
            self.arena.push_decl(Decl::Inductive(ind));
        }
        let types_end = self.arena.decls.len() as u32;
        let ctors_start = types_end;
        for ctor in ctors {
            self.arena.push_decl(Decl::Constructor(ctor));
        }
        let ctors_end = self.arena.decls.len() as u32;
        let recs_start = ctors_end;
        for rec in recs {
            self.arena.push_decl(Decl::Recursor(rec));
        }
        let recs_end = self.arena.decls.len() as u32;
        let span = InductiveBlockSpan {
            types_start,
            types_end,
            ctors_start,
            ctors_end,
            recs_start,
            recs_end,
        };
        self.arena.inductive_blocks.push(span);

        self.verify_appended_tx_slice(
            decl_start,
            sub_arena_ckpt,
            sub_owned_ckpt,
            sub_by_name_len,
            sub_stats,
        )?;
        Ok(span)
    }

    pub fn verify_delta_with_policy(
        &mut self,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        self.session.check_delta_with_policy(
            self.arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            wave_policy,
        )
    }

    pub fn commit(mut self) {
        self.session.pending_delta = None;
        self.by_name_undo.clear();
        self.decl_upgrade_undo.clear();
        self.committed = true;
    }

    pub fn rollback(self) {
        drop(self);
    }
}

impl Drop for V2Transaction<'_> {
    fn drop(&mut self) {
        if !self.committed {
            if self.session.pending_delta.is_some() {
                self.session.rollback_delta();
            }
            for &(_, old_entry) in &self.decl_upgrade_undo {
                self.session.naturals.remove_name(old_entry.name);
            }
            self.session
                .naturals
                .retain_names_below(self.v2_ckpt.names_cutoff);
            self.session.owned.rollback_full(
                self.v2_ckpt.owned,
                &mut self.by_name_undo,
                &mut self.decl_upgrade_undo,
            );
            self.session
                .elided_proof_deps
                .rollback(self.v2_ckpt.elided_deps);
            self.session.verified_decl_len = self.v2_ckpt.verified_decl_len;
            self.session.waves_verified = self.v2_ckpt.waves_verified;
            self.session.stats = self.v2_ckpt.stats;
            self.session.failed = false;
            self.arena.rollback(self.arena_ckpt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace_scope_non_capturing_substitutes() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let prop = c.v(Val::Sort(0));
        let x = c.local(prop);
        let y = c.local(prop);
        let w = c.local(prop);
        let z = c.local(prop);
        let body = c.app(x, y);
        let scope = Scope(ABS | y, body);
        let replaced = c.replace_scope(scope, x, w).unwrap();
        let inst = c.inst(replaced, z).unwrap();
        assert_eq!(inst, c.app(w, z));
    }

    #[test]
    fn replace_scope_avoids_variable_capture() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let prop = c.v(Val::Sort(0));
        let f = c.local(prop);
        let x = c.local(prop);
        let y = c.local(prop);
        let w = c.local(prop);
        // `fun y => f x`: substituting `x := y` MUST alpha-rename binder `y` so `y` is NOT captured!
        let body = c.app(f, x);
        let scope = Scope(ABS | y, body);
        let replaced = c.replace_scope(scope, x, y).unwrap();
        assert_ne!(replaced.0, ABS | y, "binder y must be alpha-renamed to avoid capture");
        let inst = c.inst(replaced, w).unwrap();
        assert_eq!(
            inst,
            c.app(f, y),
            "instantiating renamed binder with w must preserve free y"
        );
    }

    #[test]
    fn dual_queue_deterministic_earliest_error_across_threads() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

        let mut a = GlobalArena::new_uninterned();
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.push_uninterned_sort(l1);
        let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        // 40 declarations:
        // - index 3 is a light decl with an intentional type mismatch (`Prop : Prop` is invalid)
        // - index 35 is a HUGE heavy decl (200 nested binders -> guaranteed Queue 1 Heavy-LPT)
        //   that ALSO has a type mismatch!
        // Across all thread counts, deterministic earliest-error selection MUST report index 3!
        for i in 1..40usize {
            let name = a.intern_name_str(NameId::ANONYMOUS, &format!("d_{i}"));
            if i == 3 {
                a.push_decl(Decl::Definition {
                    name,
                    level_params: Box::new([]),
                    ty: p_const,
                    val: prop, // invalid: `Prop : Type`, not `P`
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([]),
                });
            } else if i == 35 {
                let mut e = a.push_uninterned_bvar(0);
                for _ in 0..200 {
                    e = a.push_uninterned_lam(x_name, prop, e, BinderInfo::Default);
                }
                a.push_decl(Decl::Definition {
                    name,
                    level_params: Box::new([]),
                    ty: p_const,
                    val: e, // invalid heavy decl!
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([]),
                });
            } else {
                let ty = a.push_uninterned_sort(if i % 2 == 0 { LevelId::ZERO } else { l1 });
                let _ = type0;
                a.push_decl(Decl::Axiom {
                    name,
                    level_params: Box::new([]),
                    ty,
                    is_unsafe: false,
                });
            }
        }
        a.finalize_readonly();

        let (base_out, _) = check_arena_v2(
            &a,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let KernelOutcome::Rejected(base_err) = base_out else {
            panic!("expected Rejected on 1T, got {base_out:?}");
        };
        assert!(
            base_err.detail.contains("[decl=d_3]"),
            "expected earliest decl d_3, got: {}",
            base_err.detail
        );

        for threads in [2, 4, 8] {
            let (out, _) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            let KernelOutcome::Rejected(err) = out else {
                panic!("expected Rejected on {threads}T, got {out:?}");
            };
            assert_eq!(err.code, base_err.code);
            assert!(
                err.detail.contains("[decl=d_3]"),
                "{threads}T must deterministically report earliest decl d_3 (not heavy d_35): {}",
                err.detail
            );
        }
    }

    #[test]
    fn dual_queue_heavy_lpt_monotonicity_prevents_visibility_leak() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

        let mut a = GlobalArena::new_uninterned();
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        let late_name = a.intern_name_str(NameId::ANONYMOUS, "late_helper");
        let late_const = a.push_uninterned_const(late_name, &[]);

        // Build 32 decls:
        // - d_10 is heavy (~180 nodes) and illegally references `late_helper` (at index 28).
        // - d_28 (`late_helper`) is even heavier (~400 nodes) so Queue 1 pops d_28 BEFORE d_10!
        // `h_max_decl` monotonicity MUST clear `checker.h` before d_10 so d_10 cannot see `late_helper`.
        for i in 1..32usize {
            if i == 10 {
                let d10 = a.intern_name_str(NameId::ANONYMOUS, "d_10");
                let mut body = late_const;
                let mut ty = p_const;
                for _ in 0..90 {
                    body = a.push_uninterned_lam(x_name, prop, body, BinderInfo::Default);
                    ty = a.push_uninterned_forall(x_name, prop, ty, BinderInfo::Default);
                }
                a.push_decl(Decl::Definition {
                    name: d10,
                    level_params: Box::new([]),
                    ty,
                    val: body,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([]),
                });
            } else if i == 28 {
                let mut body = a.push_uninterned_bvar(0);
                let mut ty = p_const;
                for _ in 0..200 {
                    body = a.push_uninterned_lam(x_name, p_const, body, BinderInfo::Default);
                    ty = a.push_uninterned_forall(x_name, p_const, ty, BinderInfo::Default);
                }
                a.push_decl(Decl::Definition {
                    name: late_name,
                    level_params: Box::new([]),
                    ty,
                    val: body,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([]),
                });
            } else {
                let n = a.intern_name_str(NameId::ANONYMOUS, &format!("ok_{i}"));
                a.push_decl(Decl::Axiom {
                    name: n,
                    level_params: Box::new([]),
                    ty: prop,
                    is_unsafe: false,
                });
            }
        }
        a.finalize_readonly();

        for threads in [1, 2, 4] {
            let (out, _) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            let KernelOutcome::Rejected(err) = out else {
                panic!("expected UNKNOWN_CONST on {threads}T, got {out:?}");
            };
            assert_eq!(err.code, "UNKNOWN_CONST", "{err}");
            assert!(err.detail.contains("[decl=d_10]"), "{err}");
        }
    }

    #[test]
    fn single_scoped_pool_enforces_partial_to_extra_theorem_soundness_barrier() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

        let mut a = GlobalArena::new_uninterned();
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let p_to_p = a.push_uninterned_forall(x_name, p_const, p_const, BinderInfo::Default);
        let b0 = a.push_uninterned_bvar(0);
        let id_p = a.push_uninterned_lam(x_name, p_const, b0, BinderInfo::Default);

        for i in 0..20usize {
            let n = a.intern_name_str(NameId::ANONYMOUS, &format!("ax_{i}"));
            a.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
        let part_name = a.intern_name_str(NameId::ANONYMOUS, "my_partial");
        let part_const = a.push_uninterned_const(part_name, &[]);
        let part_b0 = a.push_uninterned_bvar(0);
        let part_rec_app = a.push_uninterned_app(part_const, part_b0);
        let part_body = a.push_uninterned_lam(x_name, p_const, part_rec_app, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: part_name,
            level_params: Box::new([]),
            ty: p_to_p,
            val: part_body,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Partial,
            all: Box::new([part_name]),
        });
        // A valid theorem in main arena, plus an extra theorem whose proof illegally references
        // `my_partial` — MUST be rejected after Phase 2b -> Phase 3 heap clear!
        let thm_name = a.intern_name_str(NameId::ANONYMOUS, "t_extra");
        a.push_decl(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: p_to_p,
            val: id_p,
            all: Box::new([]),
        });
        a.extra_theorems.push(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: p_to_p,
            val: part_const,
            all: Box::new([]),
        });
        a.finalize_readonly();

        for threads in [1, 2, 4] {
            let (out, _) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            let KernelOutcome::Rejected(err) = out else {
                panic!("expected Rejected on {threads}T, got {out:?}");
            };
            assert_eq!(err.code, "UNKNOWN_CONST", "{err}");
            assert!(err.detail.contains("[decl=t_extra]"), "{err}");
        }
    }

    #[test]
    fn v2_tx_local_ctx_infer_check_whnf_defeq_and_unbound_fvar_rejection() {
        use crate::types::{BinderInfo, LevelId, LevelNode};

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let t_name = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let p_name = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let t_const = arena.intern_const(t_name, &[]);
        let p_const = arena.intern_const(p_name, &[]);
        arena.push_decl(Decl::Axiom {
            name: t_name,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        let (session, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut session = session.expect("base session valid");

        {
            let mut tx = session.begin_tx(&mut arena);
            let x_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "x");
            let f_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "f");
            let y_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "y");
            let z_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "z");
            let u_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "u");
            let t_to_t =
                tx.arena_mut()
                    .intern_forall(z_name, t_const, t_const, BinderInfo::Default);
            let fv_x = tx.arena_mut().intern_fvar(FVarId(10));
            let fv_f = tx.arena_mut().intern_fvar(FVarId(11));
            let fv_y = tx.arena_mut().intern_fvar(FVarId(12));
            let fv_hp1 = tx.arena_mut().intern_fvar(FVarId(13));
            let fv_hp2 = tx.arena_mut().intern_fvar(FVarId(14));
            let fv_unbound = tx.arena_mut().intern_fvar(FVarId(999));
            let fx = tx.arena_mut().intern_app(fv_f, fv_x);
            let b0 = tx.arena_mut().intern_bvar(0);
            let f_b0 = tx.arena_mut().intern_app(fv_f, b0);
            let lam_f = tx
                .arena_mut()
                .intern_lam(z_name, t_const, f_b0, BinderInfo::Default);
            let beta_redex = tx.arena_mut().intern_app(lam_f, fv_x);

            let mut ctx = LocalCtx::new();
            ctx.push_local(FVarId(10), x_name, t_const).unwrap();
            ctx.push_local(FVarId(11), f_name, t_to_t).unwrap();
            ctx.push_local(FVarId(13), x_name, p_const).unwrap();
            ctx.push_local(FVarId(14), y_name, p_const).unwrap();
            assert_eq!(
                ctx.push_local(FVarId(10), x_name, t_const)
                    .unwrap_err()
                    .code,
                "DUPLICATE_FVAR"
            );
            let ckpt = ctx.checkpoint();
            ctx.push_let(FVarId(12), y_name, t_const, fx).unwrap();

            // 1. infer_expr + check_expr
            let inferred_fx = tx.infer_expr(&ctx, fx, &[]).unwrap();
            assert!(tx.is_def_eq(&ctx, inferred_fx, t_const, &[]).unwrap());
            let inferred_lam = tx.infer_expr(&ctx, lam_f, &[]).unwrap();
            assert!(tx.is_def_eq(&ctx, inferred_lam, t_to_t, &[]).unwrap());
            tx.check_expr(&ctx, fv_y, t_const, &[]).unwrap();
            assert_eq!(
                tx.check_expr(&ctx, fv_x, prop, &[]).unwrap_err().code,
                "TYPE_MISMATCH"
            );

            // 2. whnf unfolds let-binding `y := f x` and reduces beta-redex `(fun z => f z) x`
            let whnf_y = tx.whnf(&ctx, fv_y, &[]).unwrap();
            assert!(tx.is_def_eq(&ctx, whnf_y, fx, &[]).unwrap());
            assert_eq!(pretty_print_expr(tx.arena(), whnf_y, 8), "_f11 _f10");
            let whnf_beta = tx.whnf(&ctx, beta_redex, &[]).unwrap();
            assert_eq!(pretty_print_expr(tx.arena(), whnf_beta, 8), "_f11 _f10");

            // 3. is_def_eq distinguishes distinct `Type` terms and respects proof irrelevance in `Prop`
            assert!(tx.is_def_eq(&ctx, fv_y, fx, &[]).unwrap());
            assert!(tx.is_def_eq(&ctx, beta_redex, fv_y, &[]).unwrap());
            assert!(!tx.is_def_eq(&ctx, fv_x, fx, &[]).unwrap());
            assert!(tx.is_def_eq(&ctx, fv_hp1, fv_hp2, &[]).unwrap());

            // 4. Unbound FVar strictly fails with LOOSE_FVAR
            assert_eq!(
                tx.infer_expr(&ctx, fv_unbound, &[]).unwrap_err().code,
                "LOOSE_FVAR"
            );
            assert_eq!(
                tx.whnf(&ctx, fv_unbound, &[]).unwrap_err().code,
                "LOOSE_FVAR"
            );

            // 5. LocalCtx rollback removes `y`, turning `fv_y` into LOOSE_FVAR
            ctx.rollback(ckpt);
            assert_eq!(ctx.len(), 4);
            assert_eq!(
                tx.infer_expr(&ctx, fv_y, &[]).unwrap_err().code,
                "LOOSE_FVAR"
            );

            // 6. Universe-polymorphic infer_expr (`Sort u : Sort (u + 1)`)
            let u_lv = tx.arena_mut().intern_level(LevelNode::Param(u_name));
            let sort_u = tx.arena_mut().intern_sort(u_lv);
            let sort_u_ty = tx.infer_expr(&ctx, sort_u, &[u_name]).unwrap();
            assert_eq!(pretty_print_expr(tx.arena(), sort_u_ty, 8), "Type u");
            assert_eq!(
                tx.infer_expr(&ctx, sort_u, &[]).unwrap_err().code,
                "UNDECLARED_LEVEL_PARAM"
            );
        }
        // Transaction dropped without commit -> arena restored to base state.
        assert_eq!(arena.decls.len(), 2);
    }

    #[test]
    fn v2_tx_add_decl_add_inductive_block_and_raii_rollback() {
        use crate::types::{
            BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
            RecursorInfo, RecursorRule, ReducibilityHints,
        };

        let mut arena = GlobalArena::new();
        let (session, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut session = session.expect("empty session valid");

        // Helper to build a valid `MyBool` inductive block inside any transaction.
        let build_my_bool = |tx: &mut V2Transaction<'_>| {
            let l1 = tx.arena_mut().intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = tx.arena_mut().intern_sort(l1);
            let u_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "u");
            let u_lv = tx.arena_mut().intern_level(LevelNode::Param(u_name));
            let sort_u = tx.arena_mut().intern_sort(u_lv);

            let mb = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "MyBool");
            let mb_f = tx.arena_mut().intern_name_str(mb, "false");
            let mb_t = tx.arena_mut().intern_name_str(mb, "true");
            let mb_rec = tx.arena_mut().intern_name_str(mb, "rec");
            let m_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "motive");
            let mf_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "h_false");
            let mt_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "h_true");
            let t_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "t");

            let mb_c = tx.arena_mut().intern_const(mb, &[]);
            let mb_fc = tx.arena_mut().intern_const(mb_f, &[]);
            let mb_tc = tx.arena_mut().intern_const(mb_t, &[]);
            let b0 = tx.arena_mut().intern_bvar(0);
            let b1 = tx.arena_mut().intern_bvar(1);
            let b3 = tx.arena_mut().intern_bvar(3);

            let motive_ty =
                tx.arena_mut()
                    .intern_forall(t_name, mb_c, sort_u, BinderInfo::Default);
            // Recursor type: `∀ (motive : MyBool → Sort u) (h_false : motive MyBool.false)
            //   (h_true : motive MyBool.true) (t : MyBool), motive t`
            let m_t = tx.arena_mut().intern_app(b3, b0);
            let pi_t = tx
                .arena_mut()
                .intern_forall(t_name, mb_c, m_t, BinderInfo::Default);
            let m_true = tx.arena_mut().intern_app(b1, mb_tc);
            let pi_ht = tx
                .arena_mut()
                .intern_forall(mt_name, m_true, pi_t, BinderInfo::Default);
            let m_false = tx.arena_mut().intern_app(b0, mb_fc);
            let pi_hf = tx
                .arena_mut()
                .intern_forall(mf_name, m_false, pi_ht, BinderInfo::Default);
            let rec_ty = tx
                .arena_mut()
                .intern_forall(m_name, motive_ty, pi_hf, BinderInfo::Implicit);

            // Rule rhs for `false`: `fun motive h_false h_true => h_false` (b1)
            let rhs_f2 = tx
                .arena_mut()
                .intern_lam(mt_name, m_true, b1, BinderInfo::Default);
            let rhs_f1 = tx
                .arena_mut()
                .intern_lam(mf_name, m_false, rhs_f2, BinderInfo::Default);
            let rhs_f = tx
                .arena_mut()
                .intern_lam(m_name, motive_ty, rhs_f1, BinderInfo::Implicit);

            // Rule rhs for `true`: `fun motive h_false h_true => h_true` (b0)
            let rhs_t2 = tx
                .arena_mut()
                .intern_lam(mt_name, m_true, b0, BinderInfo::Default);
            let rhs_t1 = tx
                .arena_mut()
                .intern_lam(mf_name, m_false, rhs_t2, BinderInfo::Default);
            let rhs_t = tx
                .arena_mut()
                .intern_lam(m_name, motive_ty, rhs_t1, BinderInfo::Implicit);

            let ind = InductiveInfo {
                name: mb,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([mb]),
                ctors: Box::new([mb_f, mb_t]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            };
            let c_false = ConstructorInfo {
                name: mb_f,
                level_params: Box::new([]),
                ty: mb_c,
                indep_ind: mb,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            };
            let c_true = ConstructorInfo {
                name: mb_t,
                level_params: Box::new([]),
                ty: mb_c,
                indep_ind: mb,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            };
            let rec = RecursorInfo {
                name: mb_rec,
                level_params: Box::new([u_name]),
                ty: rec_ty,
                all: Box::new([mb]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: mb_f,
                        nfields: 0,
                        rhs: rhs_f,
                    },
                    RecursorRule {
                        ctor: mb_t,
                        nfields: 0,
                        rhs: rhs_t,
                    },
                ]),
                k: false,
                is_unsafe: false,
            };
            (mb, mb_f, mb_t, mb_rec, vec![ind], vec![c_false, c_true], vec![rec])
        };

        // 1. Add inductive block + valid decl + failed decl inside a rolled-back transaction.
        {
            let mut tx = session.begin_tx(&mut arena);
            let (mb, mb_f, mb_t, mb_rec, inds, ctors, recs) = build_my_bool(&mut tx);
            let span = tx.add_inductive_block(inds, ctors, recs).unwrap();
            assert_eq!((span.types_start, span.recs_end), (0, 4));

            // Add valid definition `my_id : MyBool → MyBool := fun b => b`.
            let mb_c = tx.arena_mut().intern_const(mb, &[]);
            let b_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "b");
            let mb_to_mb =
                tx.arena_mut()
                    .intern_forall(b_name, mb_c, mb_c, BinderInfo::Default);
            let b0 = tx.arena_mut().intern_bvar(0);
            let id_body = tx
                .arena_mut()
                .intern_lam(b_name, mb_c, b0, BinderInfo::Default);
            let id_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "my_id");
            tx.add_decl(Decl::Definition {
                name: id_name,
                level_params: Box::new([]),
                ty: mb_to_mb,
                val: id_body,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([id_name]),
            })
            .unwrap();

            // Failed `add_decl` rolls back cleanly without poisoning the transaction!
            let bad_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "bad_def");
            let prop = tx.arena_mut().intern_sort(LevelId::ZERO);
            let err = tx
                .add_decl(Decl::Definition {
                    name: bad_name,
                    level_params: Box::new([]),
                    ty: mb_c,
                    val: prop, // invalid!
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([bad_name]),
                })
                .unwrap_err();
            assert_eq!(err.code, "TYPE_MISMATCH");

            // Transaction is still healthy: verify `MyBool.rec` iota-reduces `MyBool.true` to `MyBool.false`!
            let l1 = tx.arena_mut().intern_level(LevelNode::Succ(LevelId::ZERO));
            let rec_c = tx.arena_mut().intern_const(mb_rec, &[l1]);
            let motive = tx
                .arena_mut()
                .intern_lam(b_name, mb_c, mb_c, BinderInfo::Default);
            let mb_fc = tx.arena_mut().intern_const(mb_f, &[]);
            let mb_tc = tx.arena_mut().intern_const(mb_t, &[]);
            let e1 = tx.arena_mut().intern_app(rec_c, motive);
            let e2 = tx.arena_mut().intern_app(e1, mb_tc); // h_false = true
            let e3 = tx.arena_mut().intern_app(e2, mb_fc); // h_true = false
            let not_true = tx.arena_mut().intern_app(e3, mb_tc);
            let ctx = LocalCtx::new();
            let reduced = tx.whnf(&ctx, not_true, &[]).unwrap();
            assert!(tx.is_def_eq(&ctx, reduced, mb_fc, &[]).unwrap());
            // Drop `tx` without calling `commit()` -> full RAII rollback!
        }

        // Verify zero state leaked into `arena` or `session`.
        assert_eq!(arena.decls.len(), 0);
        assert_eq!(session.verified_decl_len(), 0);

        // 2. Commit a transaction and verify persistence!
        {
            let mut tx = session.begin_tx(&mut arena);
            let (_, _, _, _, inds, ctors, recs) = build_my_bool(&mut tx);
            tx.add_inductive_block(inds, ctors, recs).unwrap();
            tx.commit();
        }
        assert_eq!(arena.decls.len(), 4);
        assert_eq!(session.verified_decl_len(), 4);
    }
}

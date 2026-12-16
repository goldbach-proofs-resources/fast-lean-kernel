//! Isolated demand-driven call-by-need scalar evaluator for closed `Nat`/`Bool`
//! observations in `kernel_v2`.
//!
//! Soundness invariants:
//! - Only returns concrete `Val::Small` / `Val::Big` or `Bool.true` / `Bool.false`.
//! - Any unfamiliar, open, stuck, erased-proof, or over-budget term cleanly returns `Ok(None)`,
//!   handing control back to the general checker with zero state pollution.
//! - Uses `crate::nat_fast` for big-integer arithmetic and enforces the
//!   same `MAX_BITS` / `shift_count` / `power_count` limits as `nat.rs`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::FxHashMap as Map;

use super::nat::{power_count, shift_count, NatOp, Primitives, MAX_BITS};
use super::source::{
    DeclKind, Name, ProgramView, BVAR_MASK, E, HIGH_USE, NAT_COLD_BIG, NAT_INLINE_U32,
    NAT_TABLE_U64, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_CONST, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI,
    TAG_PROJ, TAG_SORT,
};
use super::{Check, Val, R, V};
use crate::nat_fast::{self, NatVal};
use crate::types::QuotKind;

type T = u32;
const KIND: u32 = 3 << 30;
const ID_MASK: u32 = !KIND;
/// Immediate unevaluated constant reference (`Name < 2^30`).
const SYM_TAG: u32 = 1 << 30;
/// Immediate small natural number (`0..2^30`).
const NUM_TAG: u32 = 2 << 30;
/// Immediate evaluated 0-field constructor (`Name < 2^30`, e.g., `Bool.true`, `Nat.zero`, `List.nil`).
const DATA0_TAG: u32 = 3 << 30;
/// Marker bit inside `Cell::Evacuated(_, _, id)` indicating the full slot chain was evacuated.
const COPIED_ALL: u32 = 1 << 31;

const INITIAL_CELL_THRESHOLD: usize = 1 << 17;
const RAMP_CELL_THRESHOLD: usize = 1 << 20;
const MAX_GC_GROWTH_STEP: usize = 4 << 20;
const MAX_LIVE_CELLS: usize = 8_000_000;
const MAX_CLOSED_CACHE: usize = 16_384;

/// Cross-worker immutable cache for large closed `Nat` constants (optional).
#[derive(Default)]
pub(crate) struct SharedNaturals {
    active: AtomicBool,
    store: Mutex<(usize, Map<Name, Arc<BigUint>>)>,
}

impl SharedNaturals {
    fn get(&self, name: Name) -> Option<Arc<BigUint>> {
        if !self.active.load(Ordering::Relaxed) {
            return None;
        }
        self.store.lock().ok()?.1.get(&name).cloned()
    }

    fn save(&self, name: Name, n: &BigUint) {
        let bytes = (n.bits() as usize).div_ceil(8);
        if bytes < 256 {
            return;
        }
        let Ok(mut guard) = self.store.lock() else {
            return;
        };
        if guard.0 + bytes > (64 << 20) || guard.1.contains_key(&name) {
            return;
        }
        guard.0 += bytes;
        guard.1.insert(name, Arc::new(n.clone()));
        self.active.store(true, Ordering::Relaxed);
    }

    /// Evict cached entries for ephemeral `NameId`s `>= cutoff` on transactional rollback
    /// so a subsequent request reusing those `NameId`s cannot observe stale `BigUint`s.
    pub(crate) fn retain_names_below(&self, cutoff: u32) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut guard) = self.store.lock() else {
            return;
        };
        let mut removed_bytes = 0usize;
        guard.1.retain(|&name, val| {
            if name < cutoff {
                true
            } else {
                removed_bytes += (val.bits() as usize).div_ceil(8);
                false
            }
        });
        guard.0 = guard.0.saturating_sub(removed_bytes);
        if guard.1.is_empty() {
            self.active.store(false, Ordering::Relaxed);
        }
    }

    /// Evict a single constant name (e.g., if a base axiom was upgraded and then rolled back).
    pub(crate) fn remove_name(&self, name: Name) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut guard) = self.store.lock() else {
            return;
        };
        if let Some(val) = guard.1.remove(&name) {
            let bytes = (val.bits() as usize).div_ceil(8);
            guard.0 = guard.0.saturating_sub(bytes);
            if guard.1.is_empty() {
                self.active.store(false, Ordering::Relaxed);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Fields {
    start: u32,
    len: u32,
}

impl Fields {
    #[inline]
    fn slice(self, packed: &[T]) -> &[T] {
        &packed[self.start as usize..][..self.len as usize]
    }

    #[inline]
    fn append(packed: &mut Vec<T>, xs: &[T]) -> Self {
        let start = u32::try_from(packed.len()).expect("scalar field offset overflow");
        let len = u32::try_from(xs.len()).expect("scalar field count overflow");
        packed.extend_from_slice(xs);
        Self { start, len }
    }
}

#[derive(Clone, Copy, Debug)]
enum Cell {
    Thunk(E, T),
    Lam(E, T),
    App(T, T),
    Proj(u32, T),
    Data(Name, Fields),
    Family(Name, T),
    TypeConst(Name),
    Slot(T, T),
    Evacuated(T, T, T),
    Wide(u64),
    Big(u32),
    Saved(u32),
    Alias(T),
    Moved(T),
    Busy,
    Empty,
}

const _: () = assert!(std::mem::size_of::<Cell>() == 16);

#[derive(Clone, Copy, Debug)]
enum Control {
    Atom(T),
    Code(E, T),
}

#[derive(Clone, Copy, Debug)]
enum Need {
    Update,
    Observe(Name),
    Succ,
    Left(NatOp),
    Right(NatOp, T),
    Project(u32),
    Rec(u32),
    Quot,
    KLeft,
    FieldLeft(T),
    KRight(T),
}

struct Frame {
    need: Need,
    base: usize,
    update: T,
}

enum RecFields {
    Empty,
    One(T),
    Packed(Fields),
}

impl RecFields {
    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Packed(f) => f.len as usize,
        }
    }
}

enum Scalar {
    Small(u64),
    Big(BigUint),
    Bool(bool),
}

/// Per-worker reusable buffers for `compute()` so repeated scalar observations
/// (e.g., `grind-ring-5` with 400+ calls) avoid repeated heap alloc/free churn while
/// releasing any large temporary spike immediately after the call returns.
pub(crate) struct ComputeScratch {
    cells: Vec<Cell>,
    packed: Vec<T>,
    bigs: Vec<Option<BigUint>>,
    alt_cells: Vec<Cell>,
    alt_packed: Vec<T>,
    alt_bigs: Vec<Option<BigUint>>,
    saved: Vec<Arc<BigUint>>,
    args: Vec<T>,
    frames: Vec<Frame>,
    closed: Map<E, T>,
    val_memo: Map<V, T>,
    mask_cache: Map<E, u32>,
    /// Direct-mapped L1 cache `(expr_id ^ 1, state)` for `is_erased_src_expr`:
    /// `0` = empty, `1` = not erased, `2` = erased. Invalidated when `limit` changes.
    erased_cache: Box<[(u32, u8); 4096]>,
    erased_limit: u32,
}

impl Default for ComputeScratch {
    fn default() -> Self {
        Self {
            cells: Vec::new(),
            packed: Vec::new(),
            bigs: Vec::new(),
            alt_cells: Vec::new(),
            alt_packed: Vec::new(),
            alt_bigs: Vec::new(),
            saved: Vec::new(),
            args: Vec::new(),
            frames: Vec::new(),
            closed: Map::default(),
            val_memo: Map::default(),
            mask_cache: Map::default(),
            erased_cache: vec![(0u32, 0u8); 4096]
                .into_boxed_slice()
                .try_into()
                .expect("fixed erased_cache size"),
            erased_limit: u32::MAX,
        }
    }
}

impl ComputeScratch {
    fn prepare(&mut self, limit: u32) {
        self.cells.clear();
        self.cells.push(Cell::Empty);
        self.packed.clear();
        self.bigs.clear();
        self.alt_cells.clear();
        self.alt_packed.clear();
        self.alt_bigs.clear();
        self.saved.clear();
        self.args.clear();
        self.frames.clear();
        self.closed.clear();
        self.val_memo.clear();
        if self.mask_cache.len() > 4_096 {
            self.mask_cache.clear();
        }
        if self.erased_limit != limit {
            self.erased_cache.fill((0, 0));
            self.erased_limit = limit;
        }
    }

    fn reset_and_shrink(&mut self) {
        self.cells.clear();
        if self.cells.capacity() > 16_384 {
            self.cells = Vec::new();
        }
        self.packed.clear();
        if self.packed.capacity() > 16_384 {
            self.packed = Vec::new();
        }
        self.bigs.clear();
        if self.bigs.capacity() > 1_024 {
            self.bigs = Vec::new();
        }
        self.alt_cells.clear();
        if self.alt_cells.capacity() > 16_384 {
            self.alt_cells = Vec::new();
        }
        self.alt_packed.clear();
        if self.alt_packed.capacity() > 16_384 {
            self.alt_packed = Vec::new();
        }
        self.alt_bigs.clear();
        if self.alt_bigs.capacity() > 1_024 {
            self.alt_bigs = Vec::new();
        }
        self.saved.clear();
        if self.saved.capacity() > 256 {
            self.saved = Vec::new();
        }
        self.args.clear();
        if self.args.capacity() > 4_096 {
            self.args = Vec::new();
        }
        self.frames.clear();
        if self.frames.capacity() > 4_096 {
            self.frames = Vec::new();
        }
        if self.closed.capacity() > 4_096 {
            self.closed = Map::default();
        } else {
            self.closed.clear();
        }
        if self.val_memo.capacity() > 4_096 {
            self.val_memo = Map::default();
        } else {
            self.val_memo.clear();
        }
        if self.mask_cache.capacity() > 8_192 {
            self.mask_cache = Map::default();
        }
    }
}

fn refined_mask(p: &ProgramView<'_>, cache: &mut Map<E, u32>, e: E, depth: u8) -> u32 {
    let uses = p.uses[e as usize];
    if (uses & HIGH_USE) == 0 {
        return u32::from(uses & !HIGH_USE & !OPEN_LEVELS);
    }
    if depth == 0 {
        return u32::MAX;
    }
    if let Some(&m) = cache.get(&e) {
        return m;
    }
    let node = p.expr(e);
    let bound = |m: u32| if m == u32::MAX { m } else { m >> 1 };
    let r = match node.tag() {
        TAG_BVAR => {
            if node.b() < 31 {
                1u32 << node.b()
            } else {
                u32::MAX
            }
        }
        TAG_APP => {
            refined_mask(p, cache, node.a(), depth - 1)
                | refined_mask(p, cache, node.b(), depth - 1)
        }
        TAG_PROJ => refined_mask(p, cache, node.b(), depth - 1),
        TAG_LAM | TAG_PI => {
            refined_mask(p, cache, node.a(), depth - 1)
                | bound(refined_mask(p, cache, node.b(), depth - 1))
        }
        TAG_LET => {
            let (ty, val) = p.lets[node.a() as usize];
            refined_mask(p, cache, ty, depth - 1)
                | refined_mask(p, cache, val, depth - 1)
                | bound(refined_mask(p, cache, node.b(), depth - 1))
        }
        _ => 0,
    };
    if cache.len() < 4_096 {
        cache.insert(e, r);
    }
    r
}

struct GcState<'a> {
    old_cells: &'a mut [Cell],
    old_packed: &'a [T],
    old_bigs: &'a mut [Option<BigUint>],
    new_cells: Vec<Cell>,
    new_packed: Vec<T>,
    new_bigs: Vec<Option<BigUint>>,
    new_big_bytes: usize,
}

impl GcState<'_> {
    #[inline]
    fn evacuate(&mut self, mut cur: T) -> T {
        while (cur & KIND) == 0 && cur != 0 {
            if let Cell::Alias(next) = self.old_cells[cur as usize] {
                cur = next;
            } else {
                break;
            }
        }
        if cur == 0 || (cur & KIND) != 0 {
            return cur;
        }
        if let Cell::Moved(dst) = self.old_cells[cur as usize] {
            return dst;
        }
        let dst = self.new_cells.len() as T;
        let cell = self.old_cells[cur as usize];
        let copied = match cell {
            Cell::Data(name, fields) => {
                let f = Fields::append(&mut self.new_packed, fields.slice(self.old_packed));
                Cell::Data(name, f)
            }
            Cell::Big(i) => {
                let b = self.old_bigs[i as usize].take();
                if let Some(ref big) = b {
                    self.new_big_bytes += (big.bits() as usize).div_ceil(8);
                }
                let ni = self.new_bigs.len() as u32;
                self.new_bigs.push(b);
                Cell::Big(ni)
            }
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Saved(_)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => cell,
        };
        self.old_cells[cur as usize] = Cell::Moved(dst);
        self.new_cells.push(copied);
        dst
    }

    /// Evacuate a `Cell::Slot` lexical environment chain, copying ONLY slots whose bits are
    /// set in `mask` and truncating dead tails once `mask == 0`.
    fn copy_env(&mut self, mut env: T, mut mask: u32) -> Option<T> {
        let mut prev = 0u32;
        let mut head = 0u32;
        while mask != 0 && env != 0 {
            if (env & KIND) != 0 {
                return None;
            }
            let (x, p, id) = match self.old_cells[env as usize] {
                Cell::Slot(x, p) => {
                    let id = u32::try_from(self.new_cells.len()).ok()?;
                    if id > ID_MASK {
                        return None;
                    }
                    self.new_cells.push(Cell::Slot(0, 0));
                    (x, p, id)
                }
                Cell::Evacuated(x, p, id) => (x, p, id),
                Cell::Thunk(..)
                | Cell::Lam(..)
                | Cell::App(..)
                | Cell::Proj(..)
                | Cell::Data(..)
                | Cell::Family(..)
                | Cell::TypeConst(_)
                | Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Saved(_)
                | Cell::Alias(_)
                | Cell::Moved(_)
                | Cell::Busy
                | Cell::Empty => return None,
            };
            let idx = id & !COPIED_ALL;
            if prev == 0 {
                head = idx;
            } else {
                let Cell::Slot(_, ref mut next_slot) = self.new_cells[prev as usize] else {
                    return None;
                };
                *next_slot = idx;
            }
            if (id & COPIED_ALL) != 0 {
                break;
            }
            self.old_cells[env as usize] = Cell::Evacuated(
                x,
                p,
                if mask == u32::MAX {
                    id | COPIED_ALL
                } else {
                    id
                },
            );
            if (mask & 1) != 0 {
                let nx = self.evacuate(x);
                let Cell::Slot(ref mut v, _) = self.new_cells[idx as usize] else {
                    return None;
                };
                *v = nx;
            }
            if mask != u32::MAX {
                mask >>= 1;
            }
            prev = idx;
            env = p;
        }
        Some(head)
    }
}

struct Machine<'a> {
    p: &'a ProgramView<'a>,
    prim: &'a Primitives,
    naturals: &'a SharedNaturals,
    limit: u32,
    s: &'a mut ComputeScratch,
    big_bytes: usize,
    byte_target: usize,
    threshold: usize,
    base: usize,
    update: T,
    fuel: u64,
    short_probe: bool,
}

impl<'a> Machine<'a> {
    fn new(
        p: &'a ProgramView<'a>,
        prim: &'a Primitives,
        naturals: &'a SharedNaturals,
        limit: u32,
        s: &'a mut ComputeScratch,
        short_probe: bool,
    ) -> Self {
        s.prepare(limit);
        Self {
            p,
            prim,
            naturals,
            limit,
            s,
            big_bytes: 0,
            byte_target: 64 << 20,
            threshold: INITIAL_CELL_THRESHOLD,
            base: 0,
            update: 0,
            fuel: if short_probe { 4096 } else { 2_000_000_000 },
            short_probe,
        }
    }

    #[inline(always)]
    fn alloc(&mut self, cell: Cell) -> Option<T> {
        if self.s.cells.len() >= (ID_MASK as usize - 16) {
            return None;
        }
        let id = self.s.cells.len() as T;
        self.s.cells.push(cell);
        Some(id)
    }

    #[inline(always)]
    fn num(&mut self, n: u64) -> Option<T> {
        if n <= u64::from(ID_MASK) {
            Some(NUM_TAG | (n as u32))
        } else {
            self.alloc(Cell::Wide(n))
        }
    }

    fn bigint(&mut self, n: BigUint) -> Option<T> {
        if let Some(k) = n.to_u64() {
            return self.num(k);
        }
        if n.bits() > MAX_BITS {
            return None;
        }
        let bytes = (n.bits() as usize).div_ceil(8);
        self.big_bytes += bytes;
        let idx = u32::try_from(self.s.bigs.len()).ok()?;
        self.s.bigs.push(Some(n));
        self.alloc(Cell::Big(idx))
    }

    fn nat_val_to_t(&mut self, nv: NatVal) -> Option<T> {
        match nv {
            NatVal::Small(k) => self.num(k),
            NatVal::Big(b) => self.bigint(b),
        }
    }

    #[inline(always)]
    fn deref(&self, mut t: T) -> T {
        while (t & KIND) == 0 && t != 0 {
            if let Cell::Alias(next) = self.s.cells[t as usize] {
                t = next;
            } else {
                break;
            }
        }
        t
    }

    #[inline(always)]
    fn is_erased_const(&self, name: Name) -> bool {
        let Some(&ix) = self.p.by_name.get(name as usize) else {
            return false;
        };
        if ix >= self.limit {
            return false;
        }
        matches!(
            self.p.decls[ix as usize].kind,
            DeclKind::Thm(_) | DeclKind::Opaque(_) | DeclKind::Axiom
        )
    }

    #[inline(always)]
    fn is_erased_src_expr(&mut self, e: E) -> bool {
        let slot = (e.wrapping_mul(0x9e37_79b1) >> 20) as usize;
        let (k, state) = self.s.erased_cache[slot];
        if state != 0 && k == e {
            return state == 2;
        }
        let mut cur = e;
        let mut erased = false;
        for _ in 0..16 {
            let node = self.p.expr(cur);
            match node.tag() {
                TAG_APP => cur = node.a(),
                TAG_CONST => {
                    erased = self.is_erased_const(node.a());
                    break;
                }
                _ => break,
            }
        }
        self.s.erased_cache[slot] = (e, if erased { 2 } else { 1 });
        erased
    }

    fn as_u64(&self, t: T) -> Option<u64> {
        let t = self.deref(t);
        let kind = t & KIND;
        if kind == NUM_TAG {
            return Some(u64::from(t & ID_MASK));
        }
        if kind == DATA0_TAG {
            let name = t & ID_MASK;
            return (name == self.prim.zero && name != 0).then_some(0);
        }
        if kind != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Wide(k) => Some(k),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Big(_)
            | Cell::Saved(_)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    fn as_nat_val(&self, t: T) -> Option<NatVal> {
        let t = self.deref(t);
        let kind = t & KIND;
        if kind == NUM_TAG {
            return Some(NatVal::Small(u64::from(t & ID_MASK)));
        }
        if kind == DATA0_TAG {
            let name = t & ID_MASK;
            return (name == self.prim.zero && name != 0).then_some(NatVal::Small(0));
        }
        if kind != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Wide(k) => Some(NatVal::Small(k)),
            Cell::Big(i) => self.s.bigs[i as usize].clone().map(NatVal::Big),
            Cell::Saved(i) => Some(NatVal::Big((*self.s.saved[i as usize]).clone())),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    #[inline(always)]
    fn boolean(&self, b: bool) -> Option<T> {
        let n = if b { self.prim.yes } else { self.prim.no };
        if n == 0 || n > ID_MASK {
            return None;
        }
        let ix = *self.p.by_name.get(n as usize)?;
        if ix >= self.limit {
            return None;
        }
        Some(DATA0_TAG | n)
    }

    fn translate_val(&mut self, c: &Check<'_>, root: V) -> Option<T> {
        self.translate_val_depth(c, root, 256)
    }

    fn translate_val_depth(&mut self, c: &Check<'_>, root: V, rem_depth: u32) -> Option<T> {
        if rem_depth == 0 {
            return None;
        }
        if let Some(&t) = self.s.val_memo.get(&root) {
            return Some(t);
        }
        if self.s.val_memo.len() > 250_000 {
            return None;
        }
        let t = match c.node(root) {
            Val::Small(k) => self.num(k)?,
            Val::Big(i) => self.bigint(c.big(i).clone())?,
            // Erased types (`Sort`/`Pi`) MUST map to sentinel `0` (never `self.num(0)`),
            // so `same_endpoint` can never equate distinct types or confuse them with `0 : Nat`.
            Val::Sort(_) | Val::Pi(..) => 0,
            Val::Local(..) => {
                if self.short_probe {
                    0
                } else {
                    return None;
                }
            }
            Val::Str(_) => return None,
            Val::Const(n, _) => {
                let ix = *self.p.by_name.get(n as usize)?;
                if ix >= self.limit || n > ID_MASK {
                    return None;
                }
                if matches!(
                    self.p.decls[ix as usize].kind,
                    DeclKind::Thm(_) | DeclKind::Opaque(_) | DeclKind::Axiom
                ) {
                    0
                } else {
                    SYM_TAG | n
                }
            }
            Val::Let(_, _, body) => self.translate_val_depth(c, body, rem_depth - 1)?,
            Val::Proj(_, idx, x) => {
                let inner = self.translate_val_depth(c, x, rem_depth - 1)?;
                self.alloc(Cell::Proj(idx, inner))?
            }
            Val::Lam(_, scope) => {
                if (scope.0 & super::ABS) != 0 {
                    return None;
                }
                let env_t = self.translate_env(c, scope.1, rem_depth - 1)?;
                self.alloc(Cell::Lam(scope.0, env_t))?
            }
            Val::App(head, _, _) => {
                if let Val::Const(n, _) = c.node(head) {
                    if self.is_erased_const(n) {
                        self.s.val_memo.insert(root, 0);
                        return Some(0);
                    }
                }
                let args = c.slice(root);
                let mut acc = self.translate_val_depth(c, head, rem_depth - 1)?;
                for &a in args {
                    let at = self.translate_val_depth(c, a, rem_depth - 1)?;
                    acc = self.alloc(Cell::App(acc, at))?;
                }
                acc
            }
        };
        self.s.val_memo.insert(root, t);
        Some(t)
    }

    fn translate_env(&mut self, c: &Check<'_>, env: super::Env, rem_depth: u32) -> Option<T> {
        let mut slots = Vec::new();
        let mut cur = env;
        while c.h.env[cur as usize].slot != 0 {
            let row = c.h.env[cur as usize];
            slots.push(row.slot);
            cur = row.jump[1];
        }
        let mut t_env = 0u32;
        for &slot in slots.iter().rev() {
            let v = if slot == 1 {
                0
            } else {
                self.translate_val_depth(c, slot, rem_depth)?
            };
            t_env = self.alloc(Cell::Slot(v, t_env))?;
        }
        Some(t_env)
    }

    #[inline(always)]
    fn push_frame(&mut self, need: Need) {
        self.s.frames.push(Frame {
            need,
            base: self.base,
            update: self.update,
        });
        self.base = self.s.args.len();
        self.update = 0;
    }

    #[inline(always)]
    fn begin_value_update(&mut self, cell_id: T) {
        if self.s.args.len() != self.base {
            return;
        }
        if self.update != 0 {
            self.push_frame(Need::Update);
        }
        self.s.cells[cell_id as usize] = Cell::Busy;
        self.update = cell_id;
    }

    #[inline(always)]
    fn finish_value(&mut self, val: T) -> Option<Control> {
        if self.update != 0 {
            let u = self.update;
            self.update = 0;
            self.s.cells[u as usize] = Cell::Alias(val);
        }
        let Some(frame) = self.s.frames.pop() else {
            return Some(Control::Atom(val));
        };
        self.base = frame.base;
        self.update = frame.update;
        match frame.need {
            Need::Update => Some(Control::Atom(val)),
            Need::Observe(name) => {
                if (val & KIND) == 0 && val != 0 {
                    if let Cell::Big(i) = self.s.cells[val as usize] {
                        if let Some(b) = &self.s.bigs[i as usize] {
                            self.naturals.save(name, b);
                        }
                    }
                }
                Some(Control::Atom(val))
            }
            Need::Succ => {
                let res = if let Some(k) = self.as_u64(val) {
                    if k != u64::MAX {
                        self.num(k + 1)?
                    } else {
                        self.bigint(BigUint::from(k) + 1u32)?
                    }
                } else {
                    let nv = self.as_nat_val(val)?;
                    self.nat_val_to_t(nv.succ())?
                };
                Some(Control::Atom(res))
            }
            Need::Left(op) => {
                let rhs = self.s.args.pop()?;
                self.push_frame(Need::Right(op, val));
                Some(Control::Atom(rhs))
            }
            Need::Right(op, lhs) => {
                let res = self.eval_nat_op(op, lhs, val)?;
                Some(Control::Atom(res))
            }
            Need::Project(idx) => {
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Data(_, fields) = self.s.cells[v as usize] else {
                    return None;
                };
                // Fields are stored in reverse order (last field at offset 0).
                let fidx = (fields.len as usize).checked_sub(1 + idx as usize)?;
                let field_val = fields.slice(&self.s.packed)[fidx];
                Some(Control::Atom(field_val))
            }
            Need::Rec(rec_idx) => {
                let rec = &self.p.recs[rec_idx as usize];
                let v = self.deref(val);
                let kind = v & KIND;
                let (ctor_name, field_vals): (Name, RecFields) = if kind == NUM_TAG {
                    let k = u64::from(v & ID_MASK);
                    if k == 0 {
                        (self.prim.zero, RecFields::Empty)
                    } else {
                        (self.prim.succ, RecFields::One(self.num(k - 1)?))
                    }
                } else if kind == DATA0_TAG {
                    (v & ID_MASK, RecFields::Empty)
                } else if kind != 0 || v == 0 {
                    return None;
                } else {
                    match self.s.cells[v as usize] {
                        Cell::Wide(k) => (self.prim.succ, RecFields::One(self.num(k - 1)?)),
                        Cell::Big(i) => {
                            let b = self.s.bigs[i as usize].as_ref()?;
                            let pred = self.nat_val_to_t(nat_fast::sub_big_small_ref(b, 1))?;
                            (self.prim.succ, RecFields::One(pred))
                        }
                        Cell::Saved(i) => {
                            let pred = self.nat_val_to_t(nat_fast::sub_big_small_ref(
                                &self.s.saved[i as usize],
                                1,
                            ))?;
                            (self.prim.succ, RecFields::One(pred))
                        }
                        Cell::Data(name, fields) => (name, RecFields::Packed(fields)),
                        Cell::Thunk(..)
                        | Cell::Lam(..)
                        | Cell::App(..)
                        | Cell::Proj(..)
                        | Cell::Family(..)
                        | Cell::TypeConst(_)
                        | Cell::Slot(..)
                        | Cell::Evacuated(..)
                        | Cell::Alias(_)
                        | Cell::Moved(_)
                        | Cell::Busy
                        | Cell::Empty => return None,
                    }
                };
                let rule = rec.rules.iter().find(|r| r.ctor == ctor_name)?;
                if field_vals.len() != rule.fields as usize {
                    return None;
                }
                // `self.s.args` holds `[..., major, idx_{k-1}, ..., idx_0, minor_m, ..., param_0]`.
                let keep = (rec.params + rec.motives + rec.minors) as usize;
                let drop_after_keep = rec.indices as usize + 1; // indices + major
                if self.s.args.len() < self.base + keep + drop_after_keep {
                    return None;
                }
                // Peel the `keep` prefix lambdas of `rule.rhs` directly into `env` (zero Vec allocs).
                let mut rhs = rule.rhs;
                let mut env = 0u32;
                let mut rem = keep;
                while rem > 0 {
                    let node = self.p.expr(rhs);
                    if node.tag() != TAG_LAM {
                        break;
                    }
                    let arg = self.s.args.pop()?;
                    let body = node.b();
                    let mask = self.p.uses[body as usize] & BVAR_MASK;
                    env = if mask == 0 {
                        0
                    } else if (mask & 1) == 0 {
                        self.alloc(Cell::Slot(0, env))?
                    } else {
                        self.alloc(Cell::Slot(arg, env))?
                    };
                    rhs = body;
                    rem -= 1;
                }
                if rem == 0 {
                    let new_len = self.s.args.len() - drop_after_keep;
                    self.s.args.truncate(new_len);
                    match field_vals {
                        RecFields::Empty => {}
                        RecFields::One(pred) => self.s.args.push(pred),
                        RecFields::Packed(f) => {
                            let st = f.start as usize;
                            let en = st + f.len as usize;
                            self.s.args.extend_from_slice(&self.s.packed[st..en]);
                        }
                    }
                } else {
                    // Rare eta-contracted recursor rule fallback.
                    let prefix_start = self.s.args.len() - rem;
                    let mut saved_prefix = super::SmallArgs::from_slice(&self.s.args[prefix_start..]);
                    let new_len = prefix_start - drop_after_keep;
                    self.s.args.truncate(new_len);
                    match field_vals {
                        RecFields::Empty => {}
                        RecFields::One(pred) => self.s.args.push(pred),
                        RecFields::Packed(f) => {
                            let st = f.start as usize;
                            let en = st + f.len as usize;
                            self.s.args.extend_from_slice(&self.s.packed[st..en]);
                        }
                    }
                    self.s.args.extend_from_slice(&saved_prefix);
                    let _ = &mut saved_prefix;
                }
                Some(Control::Code(rhs, env))
            }
            Need::Quot => {
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Data(name, fields) = self.s.cells[v as usize] else {
                    return None;
                };
                let ix = *self.p.by_name.get(name as usize)?;
                if ix >= self.limit
                    || !matches!(self.p.decls[ix as usize].kind, DeclKind::Quot(QuotKind::Ctor))
                {
                    return None;
                }
                let &inner = fields.slice(&self.s.packed).first()?;
                let f = self.s.args.pop()?;
                self.s.args.push(inner);
                Some(Control::Atom(f))
            }
            Need::KLeft => {
                let rhs = self.s.args.pop()?;
                self.push_frame(Need::KRight(val));
                Some(Control::Atom(rhs))
            }
            Need::FieldLeft(rhs) => {
                self.push_frame(Need::KRight(val));
                Some(Control::Atom(rhs))
            }
            Need::KRight(lhs) => {
                if !self.same_endpoint(lhs, val) {
                    let (fa, fb) = self.nat_wrapper_fields(lhs, val)?;
                    self.push_frame(Need::FieldLeft(fb));
                    return Some(Control::Atom(fa));
                }
                let minor = self.s.args.pop()?;
                Some(Control::Atom(minor))
            }
        }
    }

    /// True iff `self.prim.nat` has canonical `Nat : Type 0` inductive shape (`Nat.zero`, `Nat.succ`)
    /// and all three declarations are already in scope (`< self.limit`).
    #[inline]
    fn has_canonical_nat(&self) -> bool {
        if !self.prim.nat_canonical {
            return false;
        }
        let in_scope = |n: Name| {
            self.p
                .by_name
                .get(n as usize)
                .is_some_and(|&ix| ix < self.limit)
        };
        in_scope(self.prim.nat) && in_scope(self.prim.zero) && in_scope(self.prim.succ)
    }

    /// Recognizes a fully applied constant whose registered type ends syntactically in `Sort 0` (`Prop`).
    fn is_syntactic_prop_type(&self, mut ty: E) -> bool {
        let mut args = 0usize;
        loop {
            let h = self.p.expr(ty);
            if h.tag() == TAG_APP {
                ty = h.a();
                args += 1;
                if args > 1024 {
                    return false;
                }
            } else {
                break;
            }
        }
        let head = self.p.expr(ty);
        if head.tag() != TAG_CONST {
            return false;
        }
        let Some(&ix) = self.p.by_name.get(head.a() as usize) else {
            return false;
        };
        if ix >= self.limit {
            return false;
        }
        let mut cur = self.p.decls[ix as usize].ty;
        for _ in 0..args {
            let h = self.p.expr(cur);
            if h.tag() != TAG_PI {
                return false;
            }
            cur = h.b();
        }
        let end = self.p.expr(cur);
        end.tag() == TAG_SORT && end.b() == 0
    }

    /// Extracts the single `Nat` data field pair from two equal-head `Nat`-wrapper constructors
    /// (e.g. `Fin.mk val isLt`, where all other fields are syntactically in `Prop`) or two
    /// equal-head monomorphic `Nat -> Sort _` inductive families (e.g. `Fin n`).
    fn nat_wrapper_fields(&self, x: T, y: T) -> Option<(T, T)> {
        let x = self.deref(x);
        let y = self.deref(y);
        if x == 0 || y == 0 || (x & KIND) != 0 || (y & KIND) != 0 {
            return None;
        }
        if !self.has_canonical_nat() {
            return None;
        }
        if let (Cell::Family(n, a), Cell::Family(m, b)) =
            (self.s.cells[x as usize], self.s.cells[y as usize])
        {
            return (n == m).then_some((a, b));
        }
        let nat_n = self.prim.nat;
        let (Cell::Data(n, fa), Cell::Data(m, fb)) =
            (self.s.cells[x as usize], self.s.cells[y as usize])
        else {
            return None;
        };
        if n != m || fa.len != fb.len {
            return None;
        }
        let ix = *self.p.by_name.get(n as usize)?;
        if ix >= self.limit {
            return None;
        }
        let ctor = self.p.ctor(n)?;
        let mut t = self.p.decls[ix as usize].ty;
        for _ in 0..ctor.params {
            let h = self.p.expr(t);
            if h.tag() != TAG_PI {
                return None;
            }
            t = h.b();
        }
        let mut data_idx: Option<usize> = None;
        for i in 0..ctor.fields {
            let h = self.p.expr(t);
            if h.tag() != TAG_PI {
                return None;
            }
            let dom = h.a();
            let dh = self.p.expr(dom);
            if data_idx.is_none()
                && dh.tag() == TAG_CONST
                && dh.a() == nat_n
                && self.p.lists.get(dh.b()).is_empty()
            {
                // Fields in `Cell::Data` are stored in reverse order (last field at offset 0).
                data_idx = (ctor.fields as usize).checked_sub(1 + i as usize);
            } else if !self.is_syntactic_prop_type(dom) {
                return None;
            }
            t = h.b();
        }
        let idx = data_idx?;
        let sa = fa.slice(&self.s.packed);
        let sb = fb.slice(&self.s.packed);
        Some((*sa.get(idx)?, *sb.get(idx)?))
    }

    fn same_endpoint(&self, a: T, b: T) -> bool {
        let mut work: Option<Vec<(T, T)>> = None;
        let mut visited = 0usize;
        let mut cur = (a, b);
        loop {
            let mut next = None;
            if !self.same_endpoint_one(cur.0, cur.1, &mut next, &mut work, &mut visited) {
                return false;
            }
            if let Some(pair) = next {
                cur = pair;
                continue;
            }
            let Some(pair) = work.as_mut().and_then(Vec::pop) else {
                return true;
            };
            cur = pair;
        }
    }

    fn same_endpoint_one(
        &self,
        a: T,
        b: T,
        next: &mut Option<(T, T)>,
        work: &mut Option<Vec<(T, T)>>,
        visited: &mut usize,
    ) -> bool {
        const MAX_PAIRS: usize = 4096;
        let a = self.deref(a);
        let b = self.deref(b);
        // Soundness guard: erased proof / empty sentinel `0` MUST NEVER equate with `0`.
        if a == 0 || b == 0 {
            return false;
        }
        if a == b {
            if (a & KIND) == SYM_TAG {
                // Unevaluated `SYM_TAG` drops universe arguments; only equate monomorphic constants.
                let n = a & ID_MASK;
                return self.p.by_name.get(n as usize).is_some_and(|&ix| {
                    ix < self.limit && self.p.lists.get(self.p.decls[ix as usize].params).is_empty()
                });
            }
            return true;
        }
        if let (Some(nx), Some(ny)) = (self.as_u64(a), self.as_u64(b)) {
            return nx == ny;
        }
        if let (Some(nx), Some(ny)) = (self.as_nat_val(a), self.as_nat_val(b)) {
            return nx.beq(&ny);
        }
        if (a & KIND) == 0 && (b & KIND) == 0 {
            return match (self.s.cells[a as usize], self.s.cells[b as usize]) {
                (Cell::TypeConst(na), Cell::TypeConst(nb)) => na == nb,
                (Cell::Data(na, fa), Cell::Data(nb, fb)) if na == nb && fa.len == fb.len => {
                    let is_quot_ctor = self.p.by_name.get(na as usize).is_some_and(|&ix| {
                        ix < self.limit
                            && matches!(
                                self.p.decls[ix as usize].kind,
                                DeclKind::Quot(QuotKind::Ctor)
                            )
                    });
                    if is_quot_ctor {
                        let sa = fa.slice(&self.s.packed);
                        let sb = fb.slice(&self.s.packed);
                        if let (Some(&lx), Some(&ly)) = (sa.first(), sb.first()) {
                            *visited += 1;
                            if *visited > MAX_PAIRS {
                                return false;
                            }
                            *next = Some((lx, ly));
                            return true;
                        }
                        false
                    } else if let Some(c) = self.p.ctor(na) {
                        if c.params == 0 {
                            let sa = fa.slice(&self.s.packed);
                            let sb = fb.slice(&self.s.packed);
                            let stack = work.get_or_insert_with(Vec::new);
                            for (&fx, &fy) in sa.iter().zip(sb.iter()) {
                                *visited += 1;
                                if *visited > MAX_PAIRS {
                                    return false;
                                }
                                stack.push((fx, fy));
                            }
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                _ => false,
            };
        }
        false
    }

    fn eval_nat_op(&mut self, op: NatOp, a: T, b: T) -> Option<T> {
        if let (Some(x), Some(y)) = (self.as_u64(a), self.as_u64(b)) {
            let small = match op {
                NatOp::Add => x.checked_add(y),
                NatOp::Sub => Some(x.saturating_sub(y)),
                NatOp::Mul => x.checked_mul(y),
                NatOp::Div => Some(x.checked_div(y).unwrap_or(0)),
                NatOp::Mod => Some(x.checked_rem(y).unwrap_or(x)),
                NatOp::Pow if y <= u64::from(u32::MAX) => x.checked_pow(y as u32),
                NatOp::Pow => None,
                NatOp::Gcd => Some(nat_fast::gcd_u64(x, y)),
                NatOp::And => Some(x & y),
                NatOp::Or => Some(x | y),
                NatOp::Xor => Some(x ^ y),
                NatOp::Shl => {
                    if y < 64 && y <= u64::from(x.leading_zeros()) {
                        Some(x << y)
                    } else {
                        None
                    }
                }
                NatOp::Shr => Some(if y >= 64 { 0 } else { x >> y }),
                NatOp::Beq => return self.boolean(x == y),
                NatOp::Ble => return self.boolean(x <= y),
            };
            if let Some(z) = small {
                return self.num(z);
            }
        }
        let x = self.as_nat_val(a)?;
        let y = self.as_nat_val(b)?;
        match op {
            NatOp::Beq => self.boolean(x.beq(&y)),
            NatOp::Ble => self.boolean(x.ble(&y)),
            NatOp::Add => self.nat_val_to_t(x.add(&y)),
            NatOp::Sub => self.nat_val_to_t(x.sub(&y)),
            NatOp::Mul => self.nat_val_to_t(x.mul(&y)),
            NatOp::Div => self.nat_val_to_t(x.div(&y)),
            NatOp::Mod => self.nat_val_to_t(x.mod_(&y)),
            NatOp::Gcd => self.nat_val_to_t(x.gcd(&y)),
            NatOp::And => self.nat_val_to_t(x.land(&y)),
            NatOp::Or => self.nat_val_to_t(x.lor(&y)),
            NatOp::Xor => self.nat_val_to_t(x.xor(&y)),
            NatOp::Shr => self.nat_val_to_t(x.shift_right(&y)),
            NatOp::Shl => {
                let xb = x.bit_len();
                if xb == 0 {
                    return self.num(0);
                }
                let NatVal::Small(count) = y else {
                    return None;
                };
                let bits = shift_count(xb, count)?;
                let res = match x {
                    NatVal::Small(k) => {
                        if bits < 64 && u64::from(bits) <= u64::from(k.leading_zeros()) {
                            NatVal::Small(k << bits)
                        } else {
                            NatVal::from_biguint(BigUint::from(k) << (bits as usize))
                        }
                    }
                    NatVal::Big(big) => {
                        NatVal::from_biguint(nat_fast::shift_left_big_u32_checked(&big, bits)?)
                    }
                };
                self.nat_val_to_t(res)
            }
            NatOp::Pow => {
                let xb = x.bit_len();
                if xb == 0 {
                    return self.num(u64::from(y.bit_len() == 0));
                }
                if xb == 1 {
                    return self.num(1);
                }
                let NatVal::Small(k) = y else {
                    return None;
                };
                let exp = u32::try_from(k).ok().and_then(|e| power_count(xb, e))?;
                let res = x.checked_pow(&NatVal::Small(u64::from(exp)))?;
                self.nat_val_to_t(res)
            }
        }
    }

    fn drive(&mut self, mut ctrl: Control) -> Option<T> {
        loop {
            if self.fuel == 0 {
                return None;
            }
            self.fuel -= 1;

            if self.s.cells.len() >= self.threshold
                || self.s.packed.len() >= self.threshold
                || self.big_bytes >= self.byte_target
            {
                ctrl = self.gc(ctrl)?;
            }

            match ctrl {
                Control::Atom(t) => {
                    let t = self.deref(t);
                    let kind = t & KIND;
                    if kind == NUM_TAG || kind == DATA0_TAG {
                        if self.s.args.len() != self.base {
                            return None;
                        }
                        if self.s.frames.is_empty() && self.update == 0 {
                            return Some(t);
                        }
                        ctrl = self.finish_value(t)?;
                        continue;
                    }
                    if kind == SYM_TAG {
                        ctrl = self.dispatch_const(t & ID_MASK)?;
                        continue;
                    }
                    if t == 0 {
                        return None;
                    }
                    match self.s.cells[t as usize] {
                        Cell::Wide(_)
                        | Cell::Big(_)
                        | Cell::Saved(_)
                        | Cell::Data(..)
                        | Cell::Family(..)
                        | Cell::TypeConst(_) => {
                            if self.s.args.len() != self.base {
                                return None;
                            }
                            if self.s.frames.is_empty() && self.update == 0 {
                                return Some(t);
                            }
                            ctrl = self.finish_value(t)?;
                        }
                        Cell::Thunk(e, env) => {
                            self.begin_value_update(t);
                            ctrl = Control::Code(e, env);
                        }
                        Cell::App(f, x) => {
                            self.begin_value_update(t);
                            self.s.args.push(x);
                            ctrl = Control::Atom(f);
                        }
                        Cell::Proj(idx, x) => {
                            self.begin_value_update(t);
                            self.push_frame(Need::Project(idx));
                            ctrl = Control::Atom(x);
                        }
                        Cell::Lam(body, env) => {
                            if self.s.args.len() > self.base {
                                let arg = self.s.args.pop()?;
                                let mask = self.p.uses[body as usize] & BVAR_MASK;
                                let next_env = if mask == 0 {
                                    0
                                } else if (mask & 1) == 0 {
                                    self.alloc(Cell::Slot(0, env))?
                                } else {
                                    self.alloc(Cell::Slot(arg, env))?
                                };
                                ctrl = Control::Code(body, next_env);
                            } else {
                                if self.s.frames.is_empty() && self.update == 0 {
                                    return Some(t);
                                }
                                ctrl = self.finish_value(t)?;
                            }
                        }
                        Cell::Alias(next) => ctrl = Control::Atom(next),
                        Cell::Busy
                        | Cell::Empty
                        | Cell::Slot(..)
                        | Cell::Evacuated(..)
                        | Cell::Moved(_) => return None,
                    }
                }
                Control::Code(mut e, mut env) => {
                    let mut node = self.p.expr(e);
                    match node.tag() {
                        TAG_BVAR => {
                            let mut idx = node.b();
                            let mut cur = env;
                            while idx > 0 {
                                if cur == 0 || (cur & KIND) != 0 {
                                    return None;
                                }
                                let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                                    return None;
                                };
                                cur = prev;
                                idx -= 1;
                            }
                            if cur == 0 || (cur & KIND) != 0 {
                                return None;
                            }
                            let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
                                return None;
                            };
                            ctrl = Control::Atom(val);
                        }
                        TAG_APP => {
                            for _ in 0..8 {
                                let arg = self.make_thunk(node.b(), env)?;
                                self.s.args.push(arg);
                                e = node.a();
                                node = self.p.expr(e);
                                if node.tag() != TAG_APP {
                                    break;
                                }
                            }
                            ctrl = Control::Code(e, env);
                        }
                        TAG_LAM => {
                            if self.s.args.len() > self.base {
                                for _ in 0..8 {
                                    let arg = self.s.args.pop()?;
                                    let body = node.b();
                                    let mask = self.p.uses[body as usize] & BVAR_MASK;
                                    env = if mask == 0 {
                                        0
                                    } else if (mask & 1) == 0 {
                                        self.alloc(Cell::Slot(0, env))?
                                    } else {
                                        self.alloc(Cell::Slot(arg, env))?
                                    };
                                    e = body;
                                    node = self.p.expr(e);
                                    if node.tag() != TAG_LAM || self.s.args.len() <= self.base {
                                        break;
                                    }
                                }
                                ctrl = Control::Code(e, env);
                            } else {
                                let lam_env =
                                    if (self.p.uses[node.b() as usize] & BVAR_MASK) < 2 {
                                        0
                                    } else {
                                        env
                                    };
                                let lam = self.alloc(Cell::Lam(node.b(), lam_env))?;
                                ctrl = Control::Atom(lam);
                            }
                        }
                        TAG_LET => {
                            let mask = self.p.uses[node.b() as usize] & BVAR_MASK;
                            let next_env = if mask == 0 {
                                0
                            } else if (mask & 1) == 0 {
                                self.alloc(Cell::Slot(0, env))?
                            } else {
                                let (_, val_e) = self.p.lets[node.a() as usize];
                                let val_t = self.make_thunk(val_e, env)?;
                                self.alloc(Cell::Slot(val_t, env))?
                            };
                            ctrl = Control::Code(node.b(), next_env);
                        }
                        TAG_PROJ => {
                            let (_, idx) = self.p.projs[node.a() as usize];
                            self.push_frame(Need::Project(idx));
                            ctrl = Control::Code(node.b(), env);
                        }
                        TAG_NAT => {
                            let v = match node.a() {
                                NAT_INLINE_U32 => self.num(u64::from(node.b()))?,
                                NAT_TABLE_U64 => self.num(self.p.nat64s[node.b() as usize])?,
                                NAT_COLD_BIG => self.bigint(self.p.big[node.b() as usize].clone())?,
                                _ => return None,
                            };
                            ctrl = Control::Atom(v);
                        }
                        TAG_SORT | TAG_PI => {
                            ctrl = Control::Atom(0);
                        }
                        TAG_CONST => {
                            ctrl = self.dispatch_const(node.a())?;
                        }
                        _ => return None,
                    }
                }
            }
        }
    }

    fn dispatch_const(&mut self, name: Name) -> Option<Control> {
        let ix = *self.p.by_name.get(name as usize)?;
        if ix >= self.limit {
            return None;
        }
        let d = self.p.decls[ix as usize];
        match d.kind {
            DeclKind::Def { rhs, .. } => {
                if self.s.args.len() >= self.base + 2 {
                    if let Some(&op) = self.prim.ops.get(&name) {
                        let a = self.s.args.pop()?;
                        let b = self.s.args.pop()?;
                        self.s.args.push(b);
                        self.push_frame(Need::Left(op));
                        return Some(Control::Atom(a));
                    }
                } else if self.s.args.len() == self.base {
                    if let Some(arc) = self.naturals.get(name) {
                        let idx = u32::try_from(self.s.saved.len()).ok()?;
                        self.s.saved.push(arc);
                        let c = self.alloc(Cell::Saved(idx))?;
                        return Some(Control::Atom(c));
                    }
                    if !self.short_probe && self.p.lists.get(d.params).is_empty() {
                        self.push_frame(Need::Observe(name));
                    }
                }
                Some(Control::Code(rhs, 0))
            }
            DeclKind::Ctor(ci) => {
                if name == self.prim.succ && name != 0 && self.s.args.len() > self.base {
                    let a = self.s.args.pop()?;
                    self.push_frame(Need::Succ);
                    return Some(Control::Atom(a));
                }
                let ctor = self.p.ctors[ci as usize];
                let arity = (ctor.params + ctor.fields) as usize;
                if self.s.args.len() < self.base + arity {
                    return None;
                }
                let drop_top = self.s.args.len() - ctor.params as usize;
                self.s.args.truncate(drop_top);
                if ctor.fields == 0 {
                    if name > ID_MASK {
                        return None;
                    }
                    return Some(Control::Atom(DATA0_TAG | name));
                }
                let field_start = self.s.args.len() - ctor.fields as usize;
                let fields = Fields::append(&mut self.s.packed, &self.s.args[field_start..]);
                self.s.args.truncate(field_start);
                let data = self.alloc(Cell::Data(name, fields))?;
                Some(Control::Atom(data))
            }
            DeclKind::Rec(ri) => {
                let rec = &self.p.recs[ri as usize];
                let pos = rec.major();
                if self.s.args.len() <= self.base + pos {
                    return None;
                }
                let major_idx = self.s.args.len() - 1 - pos;
                if rec.k
                    && rec.rules.len() == 1
                    && rec.rules[0].ctor == self.prim.eq_refl
                    && self.prim.eq_refl != 0
                    && rec.params == 2
                    && rec.motives == 1
                    && rec.minors == 1
                    && rec.indices == 1
                {
                    let top = self.s.args.len();
                    let a = self.s.args[top - 2];
                    let minor = self.s.args[top - 4];
                    let b = self.s.args[top - 5];
                    self.s.args.truncate(top - 6);
                    self.s.args.push(minor);
                    self.s.args.push(b);
                    self.push_frame(Need::KLeft);
                    return Some(Control::Atom(a));
                }
                // Leave `major` in place on `self.s.args`; `Need::Rec` truncates it in O(1).
                let major = self.s.args[major_idx];
                self.push_frame(Need::Rec(ri));
                Some(Control::Atom(major))
            }
            DeclKind::Quot(QuotKind::Ctor) => {
                if self.s.args.len() < self.base + 3 {
                    return None;
                }
                let top = self.s.args.len();
                let val = self.s.args[top - 3];
                self.s.args.truncate(top - 3);
                let fields = Fields::append(&mut self.s.packed, &[val]);
                let data = self.alloc(Cell::Data(name, fields))?;
                Some(Control::Atom(data))
            }
            DeclKind::Quot(qk @ (QuotKind::Lift | QuotKind::Ind)) => {
                let pos = if qk == QuotKind::Lift { 5 } else { 4 };
                if self.s.args.len() <= self.base + pos {
                    return None;
                }
                let top = self.s.args.len();
                let f = self.s.args[top - 4];
                let q = self.s.args[top - 1 - pos];
                self.s.args.truncate(top - 1 - pos);
                self.s.args.push(f);
                self.push_frame(Need::Quot);
                Some(Control::Atom(q))
            }
            DeclKind::Ind(_) => {
                if self.s.args.len() == self.base + 1
                    && self.has_canonical_nat()
                    && self.p.lists.get(d.params).is_empty()
                {
                    let th = self.p.expr(d.ty);
                    if th.tag() == TAG_PI {
                        let dh = self.p.expr(th.a());
                        let ch = self.p.expr(th.b());
                        if dh.tag() == TAG_CONST
                            && dh.a() == self.prim.nat
                            && self.p.lists.get(dh.b()).is_empty()
                            && ch.tag() == TAG_SORT
                        {
                            let arg = self.s.args.pop()?;
                            let fam = self.alloc(Cell::Family(name, arg))?;
                            return Some(Control::Atom(fam));
                        }
                    }
                }
                if self.s.args.len() == self.base && self.p.lists.get(d.params).is_empty() {
                    let tc = self.alloc(Cell::TypeConst(name))?;
                    return Some(Control::Atom(tc));
                }
                None
            }
            DeclKind::Axiom
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(QuotKind::Type) => None,
        }
    }

    #[inline(always)]
    fn make_thunk(&mut self, e: E, env: T) -> Option<T> {
        let node = self.p.expr(e);
        match node.tag() {
            TAG_NAT => match node.a() {
                NAT_INLINE_U32 => self.num(u64::from(node.b())),
                NAT_TABLE_U64 => self.num(self.p.nat64s[node.b() as usize]),
                NAT_COLD_BIG => self.bigint(self.p.big[node.b() as usize].clone()),
                _ => None,
            },
            TAG_BVAR => {
                let mut idx = node.b();
                let mut cur = env;
                while idx > 0 {
                    if cur == 0 || (cur & KIND) != 0 {
                        return None;
                    }
                    let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                        return None;
                    };
                    cur = prev;
                    idx -= 1;
                }
                if cur == 0 || (cur & KIND) != 0 {
                    return None;
                }
                let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
                    return None;
                };
                Some(val)
            }
            TAG_SORT | TAG_PI => Some(0),
            TAG_CONST => {
                let name = node.a();
                if self.is_erased_const(name) {
                    return Some(0);
                }
                if name > ID_MASK {
                    return None;
                }
                Some(SYM_TAG | name)
            }
            _ => {
                if node.tag() == TAG_APP && self.is_erased_src_expr(e) {
                    return Some(0);
                }
                let uses = self.p.uses[e as usize] & BVAR_MASK;
                if uses == 0 {
                    if let Some(&cached) = self.s.closed.get(&e) {
                        return Some(cached);
                    }
                    let t = self.alloc(Cell::Thunk(e, 0))?;
                    if self.s.closed.len() < MAX_CLOSED_CACHE {
                        self.s.closed.insert(e, t);
                    }
                    return Some(t);
                }
                self.alloc(Cell::Thunk(e, env))
            }
        }
    }

    /// Copying garbage collector with uses-mask lexical environment trimming:
    /// evacuates only live cells reachable from `ctrl`, `args`, `frames`, `update`, and
    /// (on non-bigint GC) `closed`, dropping dead closures, unused bindings, and dead bigints.
    #[cold]
    fn gc(&mut self, ctrl: Control) -> Option<Control> {
        let big_gc = self.big_bytes >= self.byte_target;
        let mut old_cells = std::mem::take(&mut self.s.cells);
        let old_packed = std::mem::take(&mut self.s.packed);
        let mut old_bigs = std::mem::take(&mut self.s.bigs);

        // Reuse ping-pong `alt_*` buffers pre-sized to `self.threshold` to avoid
        // repeated `memmove` Vec doublings and page-fault churn across GCs.
        let mut new_cells = std::mem::take(&mut self.s.alt_cells);
        new_cells.clear();
        if new_cells.capacity() < self.threshold {
            new_cells.reserve(self.threshold);
        }
        new_cells.push(Cell::Empty);
        let mut new_packed = std::mem::take(&mut self.s.alt_packed);
        new_packed.clear();
        if new_packed.capacity() < (old_packed.len().max(1024)) {
            new_packed.reserve(old_packed.len().max(1024));
        }
        let mut new_bigs = std::mem::take(&mut self.s.alt_bigs);
        new_bigs.clear();

        let mut gc = GcState {
            old_cells: &mut old_cells,
            old_packed: &old_packed,
            old_bigs: &mut old_bigs,
            new_cells,
            new_packed,
            new_bigs,
            new_big_bytes: 0,
        };

        let new_ctrl = match ctrl {
            Control::Atom(t) => Control::Atom(gc.evacuate(t)),
            Control::Code(e, env) => {
                let mask = refined_mask(self.p, &mut self.s.mask_cache, e, 16);
                let nenv = gc.copy_env(env, mask)?;
                Control::Code(e, nenv)
            }
        };
        for a in &mut self.s.args {
            *a = gc.evacuate(*a);
        }
        self.update = gc.evacuate(self.update);
        for f in &mut self.s.frames {
            f.update = gc.evacuate(f.update);
            match &mut f.need {
                Need::Right(_, lhs) => *lhs = gc.evacuate(*lhs),
                Need::FieldLeft(rhs) => *rhs = gc.evacuate(*rhs),
                Need::KRight(lhs) => *lhs = gc.evacuate(*lhs),
                Need::Update
                | Need::Observe(_)
                | Need::Succ
                | Need::Left(_)
                | Need::Project(_)
                | Need::Rec(_)
                | Need::Quot
                | Need::KLeft => {}
            }
        }
        if big_gc {
            self.s.closed.clear();
        } else {
            for t in self.s.closed.values_mut() {
                *t = gc.evacuate(*t);
            }
        }

        // Cheney scan over newly copied cells, trimming closure environments by free-bvar masks.
        let mut scan = 1usize;
        while scan < gc.new_cells.len() {
            match gc.new_cells[scan] {
                Cell::Thunk(e, env) => {
                    let mask = refined_mask(self.p, &mut self.s.mask_cache, e, 16);
                    let nenv = gc.copy_env(env, mask)?;
                    gc.new_cells[scan] = Cell::Thunk(e, nenv);
                }
                Cell::Lam(e, env) => {
                    let m = refined_mask(self.p, &mut self.s.mask_cache, e, 16);
                    let lm = if m == u32::MAX { u32::MAX } else { m >> 1 };
                    let nenv = gc.copy_env(env, lm)?;
                    gc.new_cells[scan] = Cell::Lam(e, nenv);
                }
                Cell::App(f, x) => {
                    let nf = gc.evacuate(f);
                    let nx = gc.evacuate(x);
                    gc.new_cells[scan] = Cell::App(nf, nx);
                }
                Cell::Proj(idx, x) => {
                    let nx = gc.evacuate(x);
                    gc.new_cells[scan] = Cell::Proj(idx, nx);
                }
                Cell::Data(_, fields) => {
                    let start = fields.start as usize;
                    let end = start + fields.len as usize;
                    for slot_idx in start..end {
                        let old_v = gc.new_packed[slot_idx];
                        gc.new_packed[slot_idx] = gc.evacuate(old_v);
                    }
                }
                Cell::Family(name, arg) => {
                    let narg = gc.evacuate(arg);
                    gc.new_cells[scan] = Cell::Family(name, narg);
                }
                // `Cell::Slot` entries are evacuated directly by `gc.copy_env`.
                Cell::TypeConst(_)
                | Cell::Slot(..)
                | Cell::Evacuated(..)
                | Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Saved(_)
                | Cell::Alias(_)
                | Cell::Moved(_)
                | Cell::Busy
                | Cell::Empty => {}
            }
            scan += 1;
        }

        let live_cells = gc.new_cells.len();
        self.s.cells = gc.new_cells;
        self.s.packed = gc.new_packed;
        self.s.bigs = gc.new_bigs;
        self.big_bytes = gc.new_big_bytes;

        // Return old buffers to ping-pong slots (dropping if oversized from a temporary spike).
        old_cells.clear();
        self.s.alt_cells = if old_cells.capacity() <= (self.threshold * 2).max(2 << 20) {
            old_cells
        } else {
            Vec::new()
        };
        let mut old_packed = old_packed;
        old_packed.clear();
        self.s.alt_packed = if old_packed.capacity() <= (self.threshold * 2).max(2 << 20) {
            old_packed
        } else {
            Vec::new()
        };
        old_bigs.clear();
        self.s.alt_bigs = if old_bigs.capacity() <= 4_096 {
            old_bigs
        } else {
            Vec::new()
        };

        if live_cells > MAX_LIVE_CELLS {
            return None;
        }
        let used = live_cells.max(self.s.packed.len());
        // Ramp GC threshold smoothly from 128K -> 1M cells across GCs so normal `.olean`
        // workers stay within ~2 MiB while heavy compute workloads avoid frequent GC cycles.
        let ramped = self.threshold.saturating_mul(2).min(RAMP_CELL_THRESHOLD);
        self.threshold = (used + used.min(MAX_GC_GROWTH_STEP)).max(ramped);
        self.byte_target = (self.big_bytes * 2).max(64 << 20);
        Some(new_ctrl)
    }

    fn extract_scalar(&self, t: T) -> Option<Scalar> {
        let t = self.deref(t);
        let kind = t & KIND;
        if kind == NUM_TAG {
            return Some(Scalar::Small(u64::from(t & ID_MASK)));
        }
        if kind == DATA0_TAG {
            let n = t & ID_MASK;
            if n == 0 {
                return None;
            }
            if n == self.prim.zero {
                return Some(Scalar::Small(0));
            }
            if n == self.prim.yes {
                return Some(Scalar::Bool(true));
            }
            if n == self.prim.no {
                return Some(Scalar::Bool(false));
            }
            return None;
        }
        if kind != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Wide(k) => Some(Scalar::Small(k)),
            Cell::Big(i) => self.s.bigs[i as usize].clone().map(Scalar::Big),
            Cell::Saved(i) => Some(Scalar::Big((*self.s.saved[i as usize]).clone())),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }
}

impl Check<'_> {
    /// Attempt to evaluate a closed (or short-probed numeric) `Val` to a concrete
    /// scalar (`Nat` literal or `Bool` constructor). Returns `Ok(None)` if stuck or unsupported.
    pub(crate) fn compute(&mut self, root: V) -> R<Option<V>> {
        let short_probe = self.top(root) != 0;
        let mut scratch = std::mem::take(&mut self.compute);
        let scalar_opt = {
            let mut machine = Machine::new(
                self.p,
                &self.prim,
                self.naturals,
                self.limit,
                &mut scratch,
                short_probe,
            );
            machine
                .translate_val(self, root)
                .and_then(|entry| machine.drive(Control::Atom(entry)))
                .and_then(|final_t| machine.extract_scalar(final_t))
        };
        scratch.reset_and_shrink();
        self.compute = scratch;

        let Some(scalar) = scalar_opt else {
            return Ok(None);
        };
        let v = match scalar {
            Scalar::Small(k) => self.v(Val::Small(k)),
            Scalar::Big(b) => self.intern_big(b)?,
            Scalar::Bool(b) => self.boolean(b)?,
        };
        if !short_probe && self.h.memo[root as usize].wh == 0 {
            self.h.memo[root as usize].wh = v;
        }
        Ok(Some(v))
    }

    /// Fast structure separator: checks if two closed non-recursive structure terms
    /// provably differ on a scalar field without expanding both full structures in `Heap`.
    pub(crate) fn separated(&mut self, a: V, b: V) -> bool {
        let Ok(t) = self.known_type(a) else {
            return false;
        };
        let Val::Const(ind, _) = self.node(self.head(t)) else {
            return false;
        };
        let Some((_, nfields)) = self.structure(ind) else {
            return false;
        };
        if nfields == 0 || nfields > 16 {
            return false;
        }
        let mut scratch = std::mem::take(&mut self.compute);
        let mut diff = false;
        for i in 0..nfields {
            let pa = self.v(Val::Proj(ind, i, a));
            let pb = self.v(Val::Proj(ind, i, b));
            let mut m = Machine::new(
                self.p,
                &self.prim,
                self.naturals,
                self.limit,
                &mut scratch,
                true,
            );
            let (Some(ta), Some(tb)) = (m.translate_val(self, pa), m.translate_val(self, pb))
            else {
                continue;
            };
            let Some(ra) = m.drive(Control::Atom(ta)) else {
                continue;
            };
            let Some(sa) = m.extract_scalar(ra) else {
                continue;
            };
            m.fuel = 4096;
            let Some(rb) = m.drive(Control::Atom(tb)) else {
                continue;
            };
            let Some(sb) = m.extract_scalar(rb) else {
                continue;
            };
            let same = match (sa, sb) {
                (Scalar::Small(x), Scalar::Small(y)) => x == y,
                (Scalar::Big(x), Scalar::Big(y)) => x == y,
                (Scalar::Bool(x), Scalar::Bool(y)) => x == y,
                _ => continue,
            };
            if !same {
                diff = true;
                break;
            }
        }
        scratch.reset_and_shrink();
        self.compute = scratch;
        diff
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::CheckPolicy;

    #[test]
    fn shared_naturals_retains_base_entries() {
        let sn = SharedNaturals::default();
        let big = BigUint::from(1u32) << 2100usize;
        sn.save(10, &big);
        sn.retain_names_below(15);
        assert_eq!(sn.get(10).as_deref(), Some(&big));
    }

    #[test]
    fn shared_naturals_retain_names_below_evicts_ephemeral() {
        let sn = SharedNaturals::default();
        let big_base = BigUint::from(1u32) << 2100usize;
        let big_ephem = BigUint::from(3u32) << 2100usize;
        sn.save(10, &big_base);
        sn.save(20, &big_ephem);
        sn.retain_names_below(15);
        assert_eq!(sn.get(10).as_deref(), Some(&big_base));
        assert!(
            sn.get(20).is_none(),
            "retain_names_below must evict ephemeral NameIds >= cutoff"
        );
    }

    #[test]
    fn same_endpoint_accepts_equal_small() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
        let x = m.num(42).unwrap();
        assert!(m.same_endpoint(x, x));
    }

    #[test]
    fn same_endpoint_rejects_zero_sentinel() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
        assert!(
            !m.same_endpoint(0, 0),
            "erased proof / empty sentinel 0 must NEVER equate with 0"
        );
    }

    #[test]
    fn eval_nat_div_nonzero() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
        let x = m.num(7).unwrap();
        let y = m.num(2).unwrap();
        let r = m.eval_nat_op(NatOp::Div, x, y).unwrap();
        assert_eq!(m.as_u64(r), Some(3));
    }

    #[test]
    fn eval_nat_div_by_zero_is_zero() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
        let x = m.num(7).unwrap();
        let z = m.num(0).unwrap();
        let r = m.eval_nat_op(NatOp::Div, x, z).unwrap();
        assert_eq!(m.as_u64(r), Some(0));
    }

    struct KComputeFixture {
        arena: GlobalArena,
        nat: crate::types::NameId,
        bool_ty: crate::types::NameId,
        btrue: crate::types::NameId,
        eq_rec: crate::types::NameId,
        intro: crate::types::NameId,
        quot_mk: crate::types::NameId,
        fin: crate::types::NameId,
        fin_mk: crate::types::NameId,
        nat_add: crate::types::NameId,
        phantom: crate::types::NameId,
    }

    /// Build a minimal arena with canonical `Nat`, `Bool`, `True`, `Eq`, `Quot`, `Fin`, and `Nat.add`
    /// for direct `Check::compute` / `Machine` K-reduction and Cheney GC testing.
    fn build_k_compute_arena() -> KComputeFixture {
        use crate::types::{
            BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
            NameId, RecursorInfo, RecursorRule, ReducibilityHints,
        };
        let mut a = GlobalArena::new();
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let prop = a.intern_sort(l0);
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lv = a.intern_level(LevelNode::Param(nv));
        let sort_u = a.intern_sort(lu);
        let sort_v = a.intern_sort(lv);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);

        // 1. Canonical Nat
        let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let zero_n = a.intern_name_str(nat_n, "zero");
        let succ_n = a.intern_name_str(nat_n, "succ");
        let nat_rec_n = a.intern_name_str(nat_n, "rec");
        let nat_c = a.intern_const(nat_n, &[]);
        let zero_c = a.intern_const(zero_n, &[]);
        let succ_c = a.intern_const(succ_n, &[]);
        let succ_ty = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat_mot_ty = a.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
        let nat_min_z = a.intern_app(b0, zero_c);
        let nat_min_s = {
            let sb1 = a.intern_app(succ_c, b1);
            let m_sb1 = a.intern_app(b3, sb1);
            let m_b0 = a.intern_app(b2, b0);
            let arr = a.intern_forall(nx, m_b0, m_sb1, BinderInfo::Default);
            a.intern_forall(nx, nat_c, arr, BinderInfo::Default)
        };
        let nat_rec_ty = {
            let ret = a.intern_app(b3, b0);
            let t = a.intern_forall(nx, nat_c, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, nat_min_s, t, BinderInfo::Default);
            let t = a.intern_forall(nx, nat_min_z, t, BinderInfo::Default);
            a.intern_forall(nx, nat_mot_ty, t, BinderInfo::Default)
        };
        let nat_rhs_z = {
            let t = a.intern_lam(nx, nat_min_s, b1, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_min_z, t, BinderInfo::Default);
            a.intern_lam(nx, nat_mot_ty, t, BinderInfo::Default)
        };
        let nat_rhs_s = {
            let rec_u = a.intern_const(nat_rec_n, &[lu]);
            let r1 = a.intern_app(rec_u, b3);
            let r2 = a.intern_app(r1, b2);
            let r3 = a.intern_app(r2, b1);
            let ih = a.intern_app(r3, b0);
            let s1 = a.intern_app(b1, b0);
            let body = a.intern_app(s1, ih);
            let t = a.intern_lam(nx, nat_c, body, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_min_s, t, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_min_z, t, BinderInfo::Default);
            a.intern_lam(nx, nat_mot_ty, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nat_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nat_n]),
                ctors: Box::new([zero_n, succ_n]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: zero_n,
                    level_params: Box::new([]),
                    ty: nat_c,
                    indep_ind: nat_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ_n,
                    level_params: Box::new([]),
                    ty: succ_ty,
                    indep_ind: nat_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nat_rec_n,
                level_params: Box::new([nu]),
                ty: nat_rec_ty,
                all: Box::new([nat_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: zero_n,
                        nfields: 0,
                        rhs: nat_rhs_z,
                    },
                    RecursorRule {
                        ctor: succ_n,
                        nfields: 1,
                        rhs: nat_rhs_s,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // Nat.add (simple Peano def so compute's native NatOp::Add triggers)
        let add_n = a.intern_name_str(nat_n, "add");
        let add_ty = {
            let t = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
            a.intern_forall(nx, nat_c, t, BinderInfo::Default)
        };
        let add_val = {
            let rec1 = a.intern_const(nat_rec_n, &[l1]);
            let mot = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
            let step = {
                let s = a.intern_app(succ_c, b0);
                let t = a.intern_lam(nx, nat_c, s, BinderInfo::Default);
                a.intern_lam(nx, nat_c, t, BinderInfo::Default)
            };
            let r1 = a.intern_app(rec1, mot);
            let r2 = a.intern_app(r1, b1);
            let r3 = a.intern_app(r2, step);
            let r4 = a.intern_app(r3, b0);
            let t = a.intern_lam(nx, nat_c, r4, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        a.push_decl(Decl::Definition {
            name: add_n,
            level_params: Box::new([]),
            ty: add_ty,
            val: add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([add_n]),
        });

        // 2. Bool
        let bool_n = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let bfalse_n = a.intern_name_str(bool_n, "false");
        let btrue_n = a.intern_name_str(bool_n, "true");
        let brec_n = a.intern_name_str(bool_n, "rec");
        let bool_c = a.intern_const(bool_n, &[]);
        let bfalse_c = a.intern_const(bfalse_n, &[]);
        let btrue_c = a.intern_const(btrue_n, &[]);
        let bmot = a.intern_forall(nx, bool_c, sort_u, BinderInfo::Default);
        let bmin_f = a.intern_app(b0, bfalse_c);
        let bmin_t = a.intern_app(b1, btrue_c);
        let brec_ty = {
            let ret = a.intern_app(b3, b0);
            let t = a.intern_forall(nx, bool_c, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, bmin_t, t, BinderInfo::Default);
            let t = a.intern_forall(nx, bmin_f, t, BinderInfo::Default);
            a.intern_forall(nx, bmot, t, BinderInfo::Default)
        };
        let brhs_f = {
            let t = a.intern_lam(nx, bmin_t, b1, BinderInfo::Default);
            let t = a.intern_lam(nx, bmin_f, t, BinderInfo::Default);
            a.intern_lam(nx, bmot, t, BinderInfo::Default)
        };
        let brhs_t = {
            let t = a.intern_lam(nx, bmin_t, b0, BinderInfo::Default);
            let t = a.intern_lam(nx, bmin_f, t, BinderInfo::Default);
            a.intern_lam(nx, bmot, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: bool_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bool_n]),
                ctors: Box::new([bfalse_n, btrue_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: bfalse_n,
                    level_params: Box::new([]),
                    ty: bool_c,
                    indep_ind: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: btrue_n,
                    level_params: Box::new([]),
                    ty: bool_c,
                    indep_ind: bool_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: brec_n,
                level_params: Box::new([nu]),
                ty: brec_ty,
                all: Box::new([bool_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: bfalse_n,
                        nfields: 0,
                        rhs: brhs_f,
                    },
                    RecursorRule {
                        ctor: btrue_n,
                        nfields: 0,
                        rhs: brhs_t,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 3. True
        let true_n = a.intern_name_str(NameId::ANONYMOUS, "True");
        let intro_n = a.intern_name_str(true_n, "intro");
        let trec_n = a.intern_name_str(true_n, "rec");
        let true_c = a.intern_const(true_n, &[]);
        let intro_c = a.intern_const(intro_n, &[]);
        let tmot = a.intern_forall(nx, true_c, sort_u, BinderInfo::Default);
        let tmin = a.intern_app(b0, intro_c);
        let trec_ty = {
            let ret = a.intern_app(b2, b0);
            let t = a.intern_forall(nx, true_c, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, tmin, t, BinderInfo::Default);
            a.intern_forall(nx, tmot, t, BinderInfo::Default)
        };
        let trhs = {
            let t = a.intern_lam(nx, tmin, b0, BinderInfo::Default);
            a.intern_lam(nx, tmot, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: true_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([true_n]),
                ctors: Box::new([intro_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: intro_n,
                level_params: Box::new([]),
                ty: true_c,
                indep_ind: true_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: trec_n,
                level_params: Box::new([nu]),
                ty: trec_ty,
                all: Box::new([true_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: intro_n,
                    nfields: 0,
                    rhs: trhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // 4. Eq
        let eq_n = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let eq_refl_n = a.intern_name_str(eq_n, "refl");
        let eq_rec_n = a.intern_name_str(eq_n, "rec");
        let eq_u = a.intern_const(eq_n, &[lu]);
        let refl_u = a.intern_const(eq_refl_n, &[lu]);
        let eq_ty = {
            let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
            let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
            a.intern_forall(nx, sort_u, t, BinderInfo::Default)
        };
        let eq_refl_ty = {
            let r1 = a.intern_app(eq_u, b1);
            let r2 = a.intern_app(r1, b0);
            let r3 = a.intern_app(r2, b0);
            let t = a.intern_forall(nx, b0, r3, BinderInfo::Default);
            a.intern_forall(nx, sort_u, t, BinderInfo::Default)
        };
        let eq_mot_ty = {
            let e1 = a.intern_app(eq_u, b2);
            let e2 = a.intern_app(e1, b1);
            let e3 = a.intern_app(e2, b0);
            let t = a.intern_forall(nx, e3, sort_v, BinderInfo::Default);
            a.intern_forall(nx, b1, t, BinderInfo::Default)
        };
        let eq_minor_ty = {
            let r1 = a.intern_app(refl_u, b2);
            let r2 = a.intern_app(r1, b1);
            let m1 = a.intern_app(b0, b1);
            a.intern_app(m1, r2)
        };
        let eq_rec_ty = {
            let e1 = a.intern_app(eq_u, b4);
            let e2 = a.intern_app(e1, b3);
            let e3 = a.intern_app(e2, b0);
            let ret1 = a.intern_app(b3, b1);
            let ret = a.intern_app(ret1, b0);
            let t = a.intern_forall(nx, e3, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, b3, t, BinderInfo::Default);
            let t = a.intern_forall(nx, eq_minor_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, eq_mot_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
            a.intern_forall(nx, sort_u, t, BinderInfo::Default)
        };
        let eq_rhs = {
            let t = a.intern_lam(nx, eq_minor_ty, b0, BinderInfo::Default);
            let t = a.intern_lam(nx, eq_mot_ty, t, BinderInfo::Default);
            let t = a.intern_lam(nx, b0, t, BinderInfo::Default);
            a.intern_lam(nx, sort_u, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: eq_n,
                level_params: Box::new([nu]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([eq_n]),
                ctors: Box::new([eq_refl_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: eq_refl_n,
                level_params: Box::new([nu]),
                ty: eq_refl_ty,
                indep_ind: eq_n,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: eq_rec_n,
                level_params: Box::new([nv, nu]),
                ty: eq_rec_ty,
                all: Box::new([eq_n]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: eq_refl_n,
                    nfields: 0,
                    rhs: eq_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // 5. Quot / Quot.mk
        let quot_n = a.intern_name_str(NameId::ANONYMOUS, "Quot");
        let quot_mk_n = a.intern_name_str(quot_n, "mk");
        let rel_ty = {
            let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
            a.intern_forall(nx, b0, t, BinderInfo::Default)
        };
        let quot_ty = {
            let t = a.intern_forall(nx, rel_ty, sort_u, BinderInfo::Default);
            a.intern_forall(nx, sort_u, t, BinderInfo::Default)
        };
        let quot_u = a.intern_const(quot_n, &[lu]);
        let quot_mk_ty = {
            let q1 = a.intern_app(quot_u, b2);
            let q2 = a.intern_app(q1, b1);
            let t = a.intern_forall(nx, b1, q2, BinderInfo::Default);
            let t = a.intern_forall(nx, rel_ty, t, BinderInfo::Default);
            a.intern_forall(nx, sort_u, t, BinderInfo::Default)
        };
        a.push_decl(Decl::Quot {
            name: quot_n,
            level_params: Box::new([nu]),
            ty: quot_ty,
            kind: QuotKind::Type,
        });
        a.push_decl(Decl::Quot {
            name: quot_mk_n,
            level_params: Box::new([nu]),
            ty: quot_mk_ty,
            kind: QuotKind::Ctor,
        });

        // 6. Fin (Nat -> Type 0) with Fin.mk (n : Nat) (val : Nat) (isLt : True) : Fin n
        let fin_n = a.intern_name_str(NameId::ANONYMOUS, "Fin");
        let fin_mk_n = a.intern_name_str(fin_n, "mk");
        let fin_rec_n = a.intern_name_str(fin_n, "rec");
        let fin_c = a.intern_const(fin_n, &[]);
        let fin_mk_c = a.intern_const(fin_mk_n, &[]);
        let fin_ty = a.intern_forall(nx, nat_c, type0, BinderInfo::Default);
        let fin_mk_ty = {
            let f_b2 = a.intern_app(fin_c, b2);
            let t = a.intern_forall(nx, true_c, f_b2, BinderInfo::Default);
            let t = a.intern_forall(nx, nat_c, t, BinderInfo::Default);
            a.intern_forall(nx, nat_c, t, BinderInfo::Default)
        };
        let fin_mot = {
            let f_b0 = a.intern_app(fin_c, b0);
            a.intern_forall(nx, f_b0, sort_u, BinderInfo::Default)
        };
        let fin_min = {
            let m1 = a.intern_app(fin_mk_c, b3);
            let m2 = a.intern_app(m1, b1);
            let m3 = a.intern_app(m2, b0);
            let ret = a.intern_app(b2, m3);
            let t = a.intern_forall(nx, true_c, ret, BinderInfo::Default);
            a.intern_forall(nx, nat_c, t, BinderInfo::Default)
        };
        let fin_rec_ty = {
            let f_b2 = a.intern_app(fin_c, b2);
            let ret = a.intern_app(b2, b0);
            let t = a.intern_forall(nx, f_b2, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, fin_min, t, BinderInfo::Default);
            let t = a.intern_forall(nx, fin_mot, t, BinderInfo::Default);
            a.intern_forall(nx, nat_c, t, BinderInfo::Default)
        };
        let fin_rhs = {
            let c1 = a.intern_app(b2, b1);
            let c2 = a.intern_app(c1, b0);
            let t = a.intern_lam(nx, true_c, c2, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_c, t, BinderInfo::Default);
            let t = a.intern_lam(nx, fin_min, t, BinderInfo::Default);
            let t = a.intern_lam(nx, fin_mot, t, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: fin_n,
                level_params: Box::new([]),
                ty: fin_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([fin_n]),
                ctors: Box::new([fin_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: fin_mk_n,
                level_params: Box::new([]),
                ty: fin_mk_ty,
                indep_ind: fin_n,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: fin_rec_n,
                level_params: Box::new([nu]),
                ty: fin_rec_ty,
                all: Box::new([fin_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: fin_mk_n,
                    nfields: 2,
                    rhs: fin_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 7. Universe-polymorphic 0-arg `Phantom.{u} : Type 0`
        let ph_n = a.intern_name_str(NameId::ANONYMOUS, "Phantom");
        let ph_mk_n = a.intern_name_str(ph_n, "mk");
        let ph_rec_n = a.intern_name_str(ph_n, "rec");
        let ph_u = a.intern_const(ph_n, &[lu]);
        let ph_mk_u = a.intern_const(ph_mk_n, &[lu]);
        let ph_mot = a.intern_forall(nx, ph_u, sort_v, BinderInfo::Default);
        let ph_min = a.intern_app(b0, ph_mk_u);
        let ph_rec_ty = {
            let ret = a.intern_app(b2, b0);
            let t = a.intern_forall(nx, ph_u, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, ph_min, t, BinderInfo::Default);
            a.intern_forall(nx, ph_mot, t, BinderInfo::Default)
        };
        let ph_rhs = {
            let t = a.intern_lam(nx, ph_min, b0, BinderInfo::Default);
            a.intern_lam(nx, ph_mot, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: ph_n,
                level_params: Box::new([nu]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ph_n]),
                ctors: Box::new([ph_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ph_mk_n,
                level_params: Box::new([nu]),
                ty: ph_u,
                indep_ind: ph_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ph_rec_n,
                level_params: Box::new([nv, nu]),
                ty: ph_rec_ty,
                all: Box::new([ph_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ph_mk_n,
                    nfields: 0,
                    rhs: ph_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        a.finalize_readonly();
        let _ = (eq_n, true_n, quot_n);
        KComputeFixture {
            arena: a,
            nat: nat_n,
            bool_ty: bool_n,
            btrue: btrue_n,
            eq_rec: eq_rec_n,
            intro: intro_n,
            quot_mk: quot_mk_n,
            fin: fin_n,
            fin_mk: fin_mk_n,
            nat_add: add_n,
            phantom: ph_n,
        }
    }

    #[test]
    fn compute_k_reduction_fin_wrapper_family_quot_and_typeconst() {
        let KComputeFixture {
            arena: a,
            nat: nat_n,
            bool_ty: bool_n,
            btrue: btrue_n,
            eq_rec: eq_rec_n,
            intro: intro_n,
            quot_mk: quot_mk_n,
            fin: fin_n,
            fin_mk: fin_mk_n,
            nat_add: add_n,
            phantom: ph_n,
        } = build_k_compute_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        assert!(prim.nat_canonical, "canonical Nat must be recognized");
        let nats = SharedNaturals::default();
        let limit = view.decls.len() as u32;

        let run_eq_rec = |build_endpoints: &dyn Fn(&mut Machine<'_>) -> (T, T), force_gc: bool| {
            let mut scratch = ComputeScratch::default();
            let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
            if force_gc {
                m.threshold = 2;
            }
            let (lhs, rhs) = build_endpoints(&mut m);
            let rec = SYM_TAG | eq_rec_n.0;
            let minor = DATA0_TAG | btrue_n.0;
            let mut app = m.alloc(Cell::App(rec, 0)).unwrap();
            app = m.alloc(Cell::App(app, lhs)).unwrap();
            app = m.alloc(Cell::App(app, 0)).unwrap();
            app = m.alloc(Cell::App(app, minor)).unwrap();
            app = m.alloc(Cell::App(app, rhs)).unwrap();
            app = m.alloc(Cell::App(app, 0)).unwrap();
            m.drive(Control::Atom(app))
                .and_then(|res| m.extract_scalar(res))
        };

        // 1. Fin.mk (Nat-wrapper with Prop field): Fin.mk 10 (2 + 3) True.intro == Fin.mk 10 5 True.intro
        let fin_res = run_eq_rec(
            &|m| {
                let n10 = m.num(10).unwrap();
                let n2 = m.num(2).unwrap();
                let n3 = m.num(3).unwrap();
                let n5 = m.num(5).unwrap();
                let add_2 = m.alloc(Cell::App(SYM_TAG | add_n.0, n2)).unwrap();
                let add_2_3 = m.alloc(Cell::App(add_2, n3)).unwrap();
                let mk = SYM_TAG | fin_mk_n.0;
                let intro = DATA0_TAG | intro_n.0;
                let l1 = m.alloc(Cell::App(mk, n10)).unwrap();
                let l2 = m.alloc(Cell::App(l1, add_2_3)).unwrap();
                let lhs = m.alloc(Cell::App(l2, intro)).unwrap();
                let r1 = m.alloc(Cell::App(mk, n10)).unwrap();
                let r2 = m.alloc(Cell::App(r1, n5)).unwrap();
                let rhs = m.alloc(Cell::App(r2, intro)).unwrap();
                (lhs, rhs)
            },
            false,
        );
        assert!(matches!(fin_res, Some(Scalar::Bool(true))));

        // 2. Fin n (Nat -> Sort _ family) WITH forced Cheney GC while Cell::Family & Need::FieldLeft are live!
        let fam_res = run_eq_rec(
            &|m| {
                let n2 = m.num(2).unwrap();
                let n3 = m.num(3).unwrap();
                let n5 = m.num(5).unwrap();
                let add_2 = m.alloc(Cell::App(SYM_TAG | add_n.0, n2)).unwrap();
                let add_2_3 = m.alloc(Cell::App(add_2, n3)).unwrap();
                let lhs = m.alloc(Cell::App(SYM_TAG | fin_n.0, add_2_3)).unwrap();
                let rhs = m.alloc(Cell::App(SYM_TAG | fin_n.0, n5)).unwrap();
                (lhs, rhs)
            },
            true,
        );
        assert!(matches!(fam_res, Some(Scalar::Bool(true))));

        // 3. Quot.mk on equal Nat values succeeds; Quot.mk on erased Sort/Pi (0) MUST abort (None).
        let quot_ok = run_eq_rec(
            &|m| {
                let n5 = m.num(5).unwrap();
                let qmk = SYM_TAG | quot_mk_n.0;
                let l1 = m.alloc(Cell::App(qmk, 0)).unwrap();
                let l2 = m.alloc(Cell::App(l1, 0)).unwrap();
                let lhs = m.alloc(Cell::App(l2, n5)).unwrap();
                let r1 = m.alloc(Cell::App(qmk, 0)).unwrap();
                let r2 = m.alloc(Cell::App(r1, 0)).unwrap();
                let rhs = m.alloc(Cell::App(r2, n5)).unwrap();
                (lhs, rhs)
            },
            false,
        );
        assert!(matches!(quot_ok, Some(Scalar::Bool(true))));

        let quot_erased = run_eq_rec(
            &|m| {
                let qmk = SYM_TAG | quot_mk_n.0;
                let l1 = m.alloc(Cell::App(qmk, 0)).unwrap();
                let l2 = m.alloc(Cell::App(l1, 0)).unwrap();
                let lhs = m.alloc(Cell::App(l2, 0)).unwrap();
                let r1 = m.alloc(Cell::App(qmk, 0)).unwrap();
                let r2 = m.alloc(Cell::App(r1, 0)).unwrap();
                let rhs = m.alloc(Cell::App(r2, 0)).unwrap();
                (lhs, rhs)
            },
            false,
        );
        assert!(quot_erased.is_none(), "Quot.mk with erased payload 0 must never K-reduce");

        // 4. Monomorphic 0-arg Ind: Nat == Nat succeeds; Nat == Bool & polymorphic Phantom MUST abort.
        let nat_eq_nat = run_eq_rec(&|_| (SYM_TAG | nat_n.0, SYM_TAG | nat_n.0), false);
        assert!(matches!(nat_eq_nat, Some(Scalar::Bool(true))));

        let nat_eq_bool = run_eq_rec(&|_| (SYM_TAG | nat_n.0, SYM_TAG | bool_n.0), false);
        assert!(nat_eq_bool.is_none(), "Nat and Bool must never equate in compute");

        let poly_quot = run_eq_rec(
            &|m| {
                let qmk = SYM_TAG | quot_mk_n.0;
                let l1 = m.alloc(Cell::App(qmk, 0)).unwrap();
                let l2 = m.alloc(Cell::App(l1, 0)).unwrap();
                let lhs = m.alloc(Cell::App(l2, SYM_TAG | ph_n.0)).unwrap();
                let r1 = m.alloc(Cell::App(qmk, 0)).unwrap();
                let r2 = m.alloc(Cell::App(r1, 0)).unwrap();
                let rhs = m.alloc(Cell::App(r2, SYM_TAG | ph_n.0)).unwrap();
                (lhs, rhs)
            },
            false,
        );
        assert!(
            poly_quot.is_none(),
            "Quot.mk with universe-polymorphic SYM_TAG must never K-reduce"
        );
    }

    #[test]
    fn same_endpoint_handles_deep_nested_quot_without_stack_overflow() {
        let fx = build_k_compute_arena();
        let a = fx.arena;
        let quot_mk_n = fx.quot_mk;
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, view.decls.len() as u32, &mut scratch, false);
        let mut lhs = m.num(1).unwrap();
        let mut rhs = m.num(1).unwrap();
        for _ in 0..6000 {
            let fl = Fields::append(&mut m.s.packed, &[lhs]);
            lhs = m.alloc(Cell::Data(quot_mk_n.0, fl)).unwrap();
            let fr = Fields::append(&mut m.s.packed, &[rhs]);
            rhs = m.alloc(Cell::Data(quot_mk_n.0, fr)).unwrap();
        }
        assert!(
            !m.same_endpoint(lhs, rhs),
            "exceeding MAX_PAIRS must cleanly return false without overflowing OS stack"
        );
    }
}

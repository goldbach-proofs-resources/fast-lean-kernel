//! Isolated demand-driven call-by-need scalar evaluator for closed `Nat`/`Bool`
//! observations in `kernel_v2`.
//!
//! Soundness invariants:
//! - Only returns concrete `Val::Small` / `Val::Big` or `Bool.true` / `Bool.false`.
//! - Any unfamiliar, open, stuck, erased-proof, or over-budget term cleanly returns `Ok(None)`,
//!   handing control back to the general checker with zero state pollution.
//! - Uses `crate::kernel::nat_fast` for big-integer arithmetic and enforces the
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
use crate::kernel::nat_fast::{self, NatVal};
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
        if let Some(&t) = self.s.val_memo.get(&root) {
            return Some(t);
        }
        if self.s.val_memo.len() > 250_000 {
            return None;
        }
        let t = match c.node(root) {
            Val::Small(k) => self.num(k)?,
            Val::Big(i) => self.bigint(c.big(i).clone())?,
            Val::Sort(_) | Val::Pi(..) => self.num(0)?,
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
            Val::Let(_, _, body) => self.translate_val(c, body)?,
            Val::Proj(_, idx, x) => {
                let inner = self.translate_val(c, x)?;
                self.alloc(Cell::Proj(idx, inner))?
            }
            Val::Lam(_, scope) => {
                if (scope.0 & super::ABS) != 0 {
                    return None;
                }
                let env_t = self.translate_env(c, scope.1)?;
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
                let mut acc = self.translate_val(c, head)?;
                for &a in args {
                    let at = self.translate_val(c, a)?;
                    acc = self.alloc(Cell::App(acc, at))?;
                }
                acc
            }
        };
        self.s.val_memo.insert(root, t);
        Some(t)
    }

    fn translate_env(&mut self, c: &Check<'_>, env: super::Env) -> Option<T> {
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
                self.num(0)?
            } else {
                self.translate_val(c, slot)?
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

    /// Recognizes a fully applied constant whose registered type ends syntactically in `Sort 0` (`Prop`).
    fn is_syntactic_prop_type(&self, mut ty: E) -> bool {
        let mut args = 0usize;
        loop {
            let h = self.p.expr(ty);
            if h.tag() == TAG_APP {
                ty = h.a();
                args += 1;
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
        if let (Cell::Family(n, a), Cell::Family(m, b)) =
            (self.s.cells[x as usize], self.s.cells[y as usize])
        {
            return (n == m).then_some((a, b));
        }
        let nat_n = self.prim.nat;
        if nat_n == 0 {
            return None;
        }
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
        let a = self.deref(a);
        let b = self.deref(b);
        // Soundness guard: erased proof / empty sentinel `0` MUST NEVER equate with `0`.
        if a == 0 || b == 0 {
            return false;
        }
        if a == b {
            return true;
        }
        if let (Some(x), Some(y)) = (self.as_u64(a), self.as_u64(b)) {
            return x == y;
        }
        if let (Some(x), Some(y)) = (self.as_nat_val(a), self.as_nat_val(b)) {
            return x.beq(&y);
        }
        if (a & KIND) == 0 && (b & KIND) == 0 {
            if let (Cell::Data(na, fa), Cell::Data(nb, fb)) =
                (self.s.cells[a as usize], self.s.cells[b as usize])
            {
                if na == nb && fa.len == fb.len {
                    if let Some(&ix) = self.p.by_name.get(na as usize) {
                        if ix < self.limit
                            && matches!(
                                self.p.decls[ix as usize].kind,
                                DeclKind::Quot(QuotKind::Ctor)
                            )
                        {
                            let sa = fa.slice(&self.s.packed);
                            let sb = fb.slice(&self.s.packed);
                            return matches!(
                                (sa.first(), sb.first()),
                                (Some(&lx), Some(&ly)) if self.same_endpoint(lx, ly)
                            );
                        }
                    }
                    if let Some(c) = self.p.ctor(na) {
                        if c.params == 0 {
                            let sa = fa.slice(&self.s.packed);
                            let sb = fb.slice(&self.s.packed);
                            return sa.iter().zip(sb).all(|(&x, &y)| self.same_endpoint(x, y));
                        }
                    }
                }
            }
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
                        | Cell::Family(..) => {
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
                            let z = self.num(0)?;
                            ctrl = Control::Atom(z);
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
                    && self.prim.nat != 0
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
                if self.s.args.len() != self.base {
                    return None;
                }
                let z = self.num(0)?;
                Some(Control::Atom(z))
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
            TAG_SORT | TAG_PI => self.num(0),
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
                Cell::Slot(..)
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

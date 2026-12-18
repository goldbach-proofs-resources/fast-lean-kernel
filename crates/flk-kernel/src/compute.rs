//! Isolated demand-driven call-by-need scalar evaluator and structural
//! separator for `kernel_v2`.
//!
//! Soundness invariants:
//! - Scalar evaluation only returns concrete `Val::Small` / `Val::Big` or `Bool.true` / `Bool.false`.
//! - Any unfamiliar, open, stuck, erased-proof, or over-budget term cleanly returns `Ok(None)`,
//!   handing control back to the general checker with zero state pollution.
//! - Binary typeclass wrapper shortcuts (e.g., `HAdd.hAdd`) NEVER trust names alone:
//!   every wrapper is dynamically verified via symbolic probes against the registered definitions
//!   strictly below `self.limit`.
//! - Custom `ite`, `dite`, `List.brecOn`, `List.length`, and `List.get*` prelude shortcuts are
//!   intentionally absent (IND-001); those constants reduce through standard delta/iota rules.
//! - Structural separation (`separated`) ONLY returns `true` (provably unequal) when both sides
//!   reduce in one shared GC'd machine to distinct `Nat` literals, distinct `Bool` constructors,
//!   or distinct constructors of a syntactically non-`Prop` inductive (`returns_type == true`).
//!   For open terms, substitution separation is ONLY permitted when EVERY reachable `Val::Local`
//!   has closed type `Nat` or `Bool` (zero dependent hypotheses, sound by CIC substitution congruence).
//! - Uses `crate::nat_fast` for big-integer arithmetic and enforces the same `MAX_BITS` /
//!   `shift_count` / `power_count` limits as `nat.rs`.

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

use super::nat::{power_count, shift_count, NatOp, Primitives, MAX_BITS};
use super::source::{
    DeclKind, Name, ProgramView, BVAR_MASK, E, HIGH_USE, NAT_COLD_BIG, NAT_INLINE_U32,
    NAT_TABLE_U64, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_CONST, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI,
    TAG_PROJ, TAG_SORT, TAG_STR,
};
use super::{Check, Val, ABS, R, V};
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
const MAX_CAPTURED_CACHE: usize = 4_096;
const CAP_PROBE_WINDOW: u32 = 4_096;
const CAP_REPROBE_WINDOW: u32 = 512;
const CAP_INITIAL_BACKOFF: u32 = 65_536;
const CAP_MAX_BACKOFF: u32 = 1_048_576;
const ERASED_CACHE_SIZE: usize = 2048;
const BINARY_OPS_SIZE: usize = 1024;

/// Cross-worker immutable cache for large closed `Nat` constants (optional).
///
/// Uses a lock-free 1024-bit atomic Bloom filter ahead of a `RwLock` so 99.99% of
/// 0-arg constant lookups never touch any lock.
pub(crate) struct SharedNaturals {
    active: AtomicBool,
    bloom: [AtomicU64; 16],
    store: RwLock<(usize, Map<Name, Arc<BigUint>>)>,
}

impl Default for SharedNaturals {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(false),
            bloom: std::array::from_fn(|_| AtomicU64::new(0)),
            store: RwLock::new((0, Map::default())),
        }
    }
}

impl SharedNaturals {
    #[inline(always)]
    fn bloom_slot(name: Name) -> (usize, u64) {
        let h = name.wrapping_mul(0x9e37_79b1);
        let word = (h & 15) as usize;
        let b1 = (h >> 4) & 63;
        let b2 = (h >> 10) & 63;
        (word, (1u64 << b1) | (1u64 << b2))
    }

    fn rebuild_bloom(&self, map: &Map<Name, Arc<BigUint>>) {
        let mut bits = [0u64; 16];
        for &name in map.keys() {
            let (w, m) = Self::bloom_slot(name);
            bits[w] |= m;
        }
        for (slot, val) in self.bloom.iter().zip(bits) {
            slot.store(val, Ordering::Release);
        }
    }

    fn get(&self, name: Name) -> Option<Arc<BigUint>> {
        if !self.active.load(Ordering::Relaxed) {
            return None;
        }
        let (word, mask) = Self::bloom_slot(name);
        if (self.bloom[word].load(Ordering::Acquire) & mask) != mask {
            return None;
        }
        self.store.read().ok()?.1.get(&name).cloned()
    }

    fn save(&self, name: Name, n: &BigUint) {
        let bytes = (n.bits() as usize).div_ceil(8);
        if bytes < 256 {
            return;
        }
        let Ok(mut guard) = self.store.write() else {
            return;
        };
        if guard.0 + bytes > (64 << 20) || guard.1.contains_key(&name) {
            return;
        }
        guard.0 += bytes;
        guard.1.insert(name, Arc::new(n.clone()));
        let (word, mask) = Self::bloom_slot(name);
        self.bloom[word].fetch_or(mask, Ordering::Release);
        self.active.store(true, Ordering::Release);
    }

    /// Evict cached entries for ephemeral `NameId`s `>= cutoff` on transactional rollback
    /// so a subsequent request reusing those `NameId`s cannot observe stale `BigUint`s.
    pub(crate) fn retain_names_below(&self, cutoff: u32) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut guard) = self.store.write() else {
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
        self.rebuild_bloom(&guard.1);
        if guard.1.is_empty() {
            self.active.store(false, Ordering::Release);
        }
    }

    /// Evict a single constant name (e.g., if a base axiom was upgraded and then rolled back).
    pub(crate) fn remove_name(&self, name: Name) {
        if !self.active.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut guard) = self.store.write() else {
            return;
        };
        if let Some(val) = guard.1.remove(&name) {
            let bytes = (val.bits() as usize).div_ceil(8);
            guard.0 = guard.0.saturating_sub(bytes);
            self.rebuild_bloom(&guard.1);
            if guard.1.is_empty() {
                self.active.store(false, Ordering::Release);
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
    fn append(packed: &mut Vec<T>, xs: &[T]) -> Option<Self> {
        let start = u32::try_from(packed.len()).ok()?;
        let len = u32::try_from(xs.len()).ok()?;
        packed.extend_from_slice(xs);
        Some(Self { start, len })
    }
}

#[derive(Clone, Copy, Debug)]
enum Cell {
    Thunk(E, T),
    Lam(E, T),
    App(T, T),
    Proj(u32, T),
    /// 1-field constructor stored inline (field 0).
    Data1(Name, T),
    /// 2-field constructor stored inline in logical field order `(field_0, field_1)`.
    Data2(Name, T, T),
    /// 3+-field constructor with fields stored in reversed stack order in `packed`.
    Data(Name, Fields),
    /// `Quot.mk` constructor stored inline (`(quot_ctor_name, inner_val)`).
    Quot(Name, T),
    Family(Name, T),
    TypeConst(Name),
    Slot(T, T),
    Evacuated(T, T, T),
    Wide(u64),
    Big(u32),
    Saved(u32),
    /// Symbolic bit-vector `base >> offset` (where `base` is `Cell::Big` or `Cell::Saved`).
    Shifted(T, u32),
    /// Symbolic exact power of two `1 << k`.
    Power(u32),
    /// Symbolic bitmask `(1 << k) - 1`.
    Ones(u32),
    /// Symbolic bitwise complement `((1 << width) - 1) ^ base`.
    Inverted(T, u32),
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
    Two(T, T),
    Packed(Fields),
}

impl RecFields {
    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::One(_) => 1,
            Self::Two(_, _) => 2,
            Self::Packed(f) => f.len as usize,
        }
    }
}

enum Scalar {
    Small(u64),
    Big(BigUint),
    Bool(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DisjointStatus {
    Disjoint,
    Equal,
    Unknown,
}

#[inline(always)]
fn encode_binop_tag(op: Option<NatOp>) -> u8 {
    match op {
        None => 1,
        Some(NatOp::Add) => 2,
        Some(NatOp::Sub) => 3,
        Some(NatOp::Mul) => 4,
        Some(NatOp::Pow) => 5,
        Some(NatOp::Div) => 6,
        Some(NatOp::Mod) => 7,
        Some(NatOp::Gcd) => 8,
        Some(NatOp::Beq) => 9,
        Some(NatOp::Ble) => 10,
        Some(NatOp::And) => 11,
        Some(NatOp::Or) => 12,
        Some(NatOp::Xor) => 13,
        Some(NatOp::Shl) => 14,
        Some(NatOp::Shr) => 15,
    }
}

#[inline(always)]
fn decode_binop_tag(tag: u8) -> Option<Option<NatOp>> {
    match tag {
        0 => None,
        1 => Some(None),
        2 => Some(Some(NatOp::Add)),
        3 => Some(Some(NatOp::Sub)),
        4 => Some(Some(NatOp::Mul)),
        5 => Some(Some(NatOp::Pow)),
        6 => Some(Some(NatOp::Div)),
        7 => Some(Some(NatOp::Mod)),
        8 => Some(Some(NatOp::Gcd)),
        9 => Some(Some(NatOp::Beq)),
        10 => Some(Some(NatOp::Ble)),
        11 => Some(Some(NatOp::And)),
        12 => Some(Some(NatOp::Or)),
        13 => Some(Some(NatOp::Xor)),
        14 => Some(Some(NatOp::Shl)),
        15 => Some(Some(NatOp::Shr)),
        _ => None,
    }
}

/// Per-worker cache of dynamically probed binary operators & `Nat`-wrapper constructor metadata.
/// Never trusts names alone; every entry is verified against the actual registered definitions
/// strictly below `limit`.
#[derive(Debug)]
struct VerifiedPrims {
    /// Direct-mapped 1024-slot self-evicting table `(expr_id, min_limit, tag)` (empty for symbolic probes).
    binary_ops: Box<[(E, u32, u8)]>,
    /// Cached `nat_wrapper_fields` metadata per constructor `Name`:
    /// `(min_limit, Some(logical_data_field_idx) | None)`.
    nat_wrappers: Map<Name, (u32, Option<usize>)>,
}

impl VerifiedPrims {
    fn new_empty() -> Self {
        Self {
            binary_ops: Box::new([]),
            nat_wrappers: Map::default(),
        }
    }
}

impl Default for VerifiedPrims {
    fn default() -> Self {
        Self {
            binary_ops: vec![(0u32, 0u32, 0u8); BINARY_OPS_SIZE].into_boxed_slice(),
            nat_wrappers: Map::default(),
        }
    }
}

/// Per-worker reusable buffers for `compute()` and `separated()` so repeated scalar
/// observations avoid heap alloc/free churn while releasing large spikes immediately.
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
    extra_roots: Vec<T>,
    closed: Map<E, T>,
    /// Single-free-variable call-by-need cache `(expr, heap_cell_key) -> thunk`,
    /// weakly retained across non-`big_gc` cycles (entries whose key dies are evicted).
    captured: Map<(E, T), T>,
    /// Reusable swap buffer for `gc()` weak relocation of `captured` (zero GC reallocs).
    alt_captured: Map<(E, T), T>,
    val_memo: Map<V, T>,
    mask_cache: Map<E, u32>,
    prims: VerifiedPrims,
    /// Direct-mapped L1 cache `(expr_id, (gen << 2) | state)` for `is_erased_src_expr`:
    /// `state`: `0` = empty, `1` = not erased, `2` = erased. O(1) generation bump when `limit` changes.
    /// Sized to 512 slots (4 KiB) for normal execution, empty for symbolic probes.
    erased_cache: Box<[(u32, u32)]>,
    erased_limit: u32,
    erased_gen: u32,
    /// Lightweight reusable scratch for `resolve_binary` symbolic probes (zero 32 KiB allocs).
    probe_scratch: Option<Box<ComputeScratch>>,
}

impl ComputeScratch {
    fn new_symbolic() -> Self {
        Self {
            cells: Vec::with_capacity(64),
            packed: Vec::new(),
            bigs: Vec::new(),
            alt_cells: Vec::new(),
            alt_packed: Vec::new(),
            alt_bigs: Vec::new(),
            saved: Vec::new(),
            args: Vec::with_capacity(32),
            frames: Vec::with_capacity(16),
            extra_roots: Vec::new(),
            closed: Map::default(),
            captured: Map::default(),
            alt_captured: Map::default(),
            val_memo: Map::default(),
            mask_cache: Map::default(),
            prims: VerifiedPrims::new_empty(),
            erased_cache: Box::new([]),
            erased_limit: u32::MAX,
            erased_gen: 1,
            probe_scratch: None,
        }
    }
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
            extra_roots: Vec::new(),
            closed: Map::default(),
            captured: Map::default(),
            alt_captured: Map::default(),
            val_memo: Map::default(),
            mask_cache: Map::default(),
            prims: VerifiedPrims::default(),
            erased_cache: vec![(0u32, 0u32); ERASED_CACHE_SIZE].into_boxed_slice(),
            erased_limit: u32::MAX,
            erased_gen: 1,
            probe_scratch: None,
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
        self.extra_roots.clear();
        self.closed.clear();
        self.captured.clear();
        self.alt_captured.clear();
        self.val_memo.clear();
        if self.mask_cache.len() > 4_096 {
            self.mask_cache.clear();
        }
        if !self.erased_cache.is_empty() && self.erased_limit != limit {
            self.erased_gen = self.erased_gen.wrapping_add(1) & 0x3fff_ffff;
            if self.erased_gen == 0 {
                self.erased_cache.fill((0, 0));
                self.erased_gen = 1;
            }
            self.erased_limit = limit;
        }
    }

    fn reset_and_shrink(&mut self) {
        self.cells.clear();
        if self.cells.capacity() > 131_072 {
            self.cells = Vec::new();
        }
        self.packed.clear();
        if self.packed.capacity() > 65_536 {
            self.packed = Vec::new();
        }
        self.bigs.clear();
        if self.bigs.capacity() > 4_096 {
            self.bigs = Vec::new();
        }
        self.alt_cells.clear();
        if self.alt_cells.capacity() > 32_768 {
            self.alt_cells = Vec::new();
        }
        self.alt_packed.clear();
        if self.alt_packed.capacity() > 32_768 {
            self.alt_packed = Vec::new();
        }
        self.alt_bigs.clear();
        if self.alt_bigs.capacity() > 4_096 {
            self.alt_bigs = Vec::new();
        }
        self.saved.clear();
        if self.saved.capacity() > 1_024 {
            self.saved = Vec::new();
        }
        self.args.clear();
        if self.args.capacity() > 16_384 {
            self.args = Vec::new();
        }
        self.frames.clear();
        if self.frames.capacity() > 16_384 {
            self.frames = Vec::new();
        }
        self.extra_roots.clear();
        if self.extra_roots.capacity() > 16_384 {
            self.extra_roots = Vec::new();
        }
        if self.closed.capacity() > 16_384 {
            self.closed = Map::default();
        } else {
            self.closed.clear();
        }
        if self.captured.capacity() > 8_192 {
            self.captured = Map::default();
        } else {
            self.captured.clear();
        }
        if self.alt_captured.capacity() > 8_192 {
            self.alt_captured = Map::default();
        } else {
            self.alt_captured.clear();
        }
        if self.val_memo.capacity() > 16_384 {
            self.val_memo = Map::default();
        } else {
            self.val_memo.clear();
        }
        if self.mask_cache.capacity() > 8_192 {
            self.mask_cache = Map::default();
        }
    }

    /// Clear all `ExprId`-/`Name`-/`limit`-keyed caches while preserving warm backing capacities
    /// across waves or rolled-back arenas.
    pub(crate) fn clear_for_new_program(&mut self) {
        self.reset_and_shrink();
        self.mask_cache.clear();
        self.prims.binary_ops.fill((0, 0, 0));
        self.prims.nat_wrappers.clear();
        if self.prims.nat_wrappers.capacity() > 1_024 {
            self.prims.nat_wrappers = Map::default();
        }
        self.erased_cache.fill((0, 0));
        self.erased_limit = u32::MAX;
        self.erased_gen = 1;
        if let Some(p) = self.probe_scratch.as_mut() {
            p.clear_for_new_program();
        }
    }
}

/// Extract `(a >> shift) & ((1 << width) - 1)` reading only the relevant limbs.
fn slice_big_bits(a: &BigUint, shift: u64, width: u32) -> Option<BigUint> {
    if width == 0 || shift >= a.bits() {
        return Some(BigUint::zero());
    }
    if u64::from(width) > MAX_BITS {
        return None;
    }
    let avail = a.bits() - shift;
    let take_bits = avail.min(u64::from(width));
    let n_u32 = take_bits.div_ceil(32) as usize;
    let word_shift = usize::try_from(shift / 32).ok()?;
    let bit_shift = (shift % 32) as u32;
    let mut out = vec![0u32; n_u32];
    let mut src = a.iter_u32_digits().skip(word_shift);
    if bit_shift == 0 {
        for dst in &mut out {
            *dst = src.next().unwrap_or(0);
        }
    } else {
        let mut lo = src.next().unwrap_or(0);
        for dst in &mut out {
            let hi = src.next().unwrap_or(0);
            *dst = (lo >> bit_shift) | (hi << (32 - bit_shift));
            lo = hi;
        }
    }
    let rem_bits = (take_bits % 32) as u32;
    if rem_bits != 0 {
        if let Some(last) = out.last_mut() {
            *last &= (1u32 << rem_bits) - 1;
        }
    }
    Some(BigUint::new(out))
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
    fn evacuate(&mut self, mut cur: T) -> Option<T> {
        while (cur & KIND) == 0 && cur != 0 {
            if let Cell::Alias(next) = self.old_cells[cur as usize] {
                cur = next;
            } else {
                break;
            }
        }
        if cur == 0 || (cur & KIND) != 0 {
            return Some(cur);
        }
        if let Cell::Moved(dst) = self.old_cells[cur as usize] {
            return Some(dst);
        }
        let dst = u32::try_from(self.new_cells.len()).ok()?;
        if dst > ID_MASK {
            return None;
        }
        let cell = self.old_cells[cur as usize];
        let copied = match cell {
            Cell::Data(name, fields) => {
                let f = Fields::append(&mut self.new_packed, fields.slice(self.old_packed))?;
                Cell::Data(name, f)
            }
            Cell::Big(i) => {
                let b = self.old_bigs[i as usize].take();
                if let Some(ref big) = b {
                    self.new_big_bytes += (big.bits() as usize).div_ceil(8);
                }
                let ni = u32::try_from(self.new_bigs.len()).ok()?;
                self.new_bigs.push(b);
                Cell::Big(ni)
            }
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Saved(_)
            | Cell::Shifted(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => cell,
        };
        self.old_cells[cur as usize] = Cell::Moved(dst);
        self.new_cells.push(copied);
        Some(dst)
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
                | Cell::Data1(..)
                | Cell::Data2(..)
                | Cell::Data(..)
                | Cell::Quot(..)
                | Cell::Family(..)
                | Cell::TypeConst(_)
                | Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Saved(_)
                | Cell::Shifted(..)
                | Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Inverted(..)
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
                let nx = self.evacuate(x)?;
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

    fn scan_from(
        &mut self,
        scan: &mut usize,
        p: &ProgramView<'_>,
        mask_cache: &mut Map<E, u32>,
    ) -> Option<()> {
        while *scan < self.new_cells.len() {
            match self.new_cells[*scan] {
                Cell::Thunk(e, env) => {
                    let mask = refined_mask(p, mask_cache, e, 16);
                    let nenv = self.copy_env(env, mask)?;
                    self.new_cells[*scan] = Cell::Thunk(e, nenv);
                }
                Cell::Lam(e, env) => {
                    let m = refined_mask(p, mask_cache, e, 16);
                    let lm = if m == u32::MAX { u32::MAX } else { m >> 1 };
                    let nenv = self.copy_env(env, lm)?;
                    self.new_cells[*scan] = Cell::Lam(e, nenv);
                }
                Cell::App(f, x) => {
                    let nf = self.evacuate(f)?;
                    let nx = self.evacuate(x)?;
                    self.new_cells[*scan] = Cell::App(nf, nx);
                }
                Cell::Proj(idx, x) => {
                    let nx = self.evacuate(x)?;
                    self.new_cells[*scan] = Cell::Proj(idx, nx);
                }
                Cell::Shifted(k, off) => {
                    let nk = self.evacuate(k)?;
                    self.new_cells[*scan] = Cell::Shifted(nk, off);
                }
                Cell::Inverted(base, w) => {
                    let nb = self.evacuate(base)?;
                    self.new_cells[*scan] = Cell::Inverted(nb, w);
                }
                Cell::Data1(name, f0) => {
                    let nf0 = self.evacuate(f0)?;
                    self.new_cells[*scan] = Cell::Data1(name, nf0);
                }
                Cell::Data2(name, f0, f1) => {
                    let nf0 = self.evacuate(f0)?;
                    let nf1 = self.evacuate(f1)?;
                    self.new_cells[*scan] = Cell::Data2(name, nf0, nf1);
                }
                Cell::Data(_, fields) => {
                    let start = fields.start as usize;
                    let end = start + fields.len as usize;
                    for slot_idx in start..end {
                        let old_v = self.new_packed[slot_idx];
                        self.new_packed[slot_idx] = self.evacuate(old_v)?;
                    }
                }
                Cell::Quot(name, inner) => {
                    let ni = self.evacuate(inner)?;
                    self.new_cells[*scan] = Cell::Quot(name, ni);
                }
                Cell::Family(name, arg) => {
                    let narg = self.evacuate(arg)?;
                    self.new_cells[*scan] = Cell::Family(name, narg);
                }
                Cell::TypeConst(_)
                | Cell::Slot(..)
                | Cell::Evacuated(..)
                | Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Saved(_)
                | Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Alias(_)
                | Cell::Moved(_)
                | Cell::Busy
                | Cell::Empty => {}
            }
            *scan += 1;
        }
        Some(())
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
    prev_live_cells: usize,
    prev_live_packed: usize,
    base: usize,
    update: T,
    fuel: u64,
    short_probe: bool,
    string_canonical: bool,
    can_nat: bool,
    can_bool: bool,
    bool_true_t: T,
    bool_false_t: T,
    max_decl_seen: u32,
    found_binop: Option<NatOp>,
    sparse_factors: nat_fast::SparseFactors,
    /// Adaptive hit-rate gate state for `s.captured`.
    cap_probes: u32,
    cap_hits: u32,
    cap_cooldown: u32,
    cap_backoff: u32,
    cap_window: u32,
}

impl<'a> Machine<'a> {
    #[inline]
    fn compute_scope_flags(
        p: &ProgramView<'_>,
        prim: &Primitives,
        limit: u32,
    ) -> (bool, bool, T, T) {
        let in_scope = |n: Name| n != 0 && p.by_name.get(n as usize).is_some_and(|&ix| ix < limit);
        let can_nat =
            prim.nat_canonical && in_scope(prim.nat) && in_scope(prim.zero) && in_scope(prim.succ);
        let yes_ok = prim.yes != 0 && prim.yes <= ID_MASK && in_scope(prim.yes);
        let no_ok = prim.no != 0 && prim.no <= ID_MASK && in_scope(prim.no);
        let can_bool = prim.bool_canonical && in_scope(prim.bool_ty) && yes_ok && no_ok;
        let bool_true_t = if yes_ok { DATA0_TAG | prim.yes } else { 0 };
        let bool_false_t = if no_ok { DATA0_TAG | prim.no } else { 0 };
        (can_nat, can_bool, bool_true_t, bool_false_t)
    }

    fn new(
        p: &'a ProgramView<'a>,
        prim: &'a Primitives,
        naturals: &'a SharedNaturals,
        limit: u32,
        s: &'a mut ComputeScratch,
        short_probe: bool,
    ) -> Self {
        s.prepare(limit);
        let (can_nat, can_bool, bool_true_t, bool_false_t) =
            Self::compute_scope_flags(p, prim, limit);
        Self {
            p,
            prim,
            naturals,
            limit,
            s,
            big_bytes: 0,
            byte_target: 64 << 20,
            threshold: INITIAL_CELL_THRESHOLD,
            prev_live_cells: 4_096,
            prev_live_packed: 1_024,
            base: 0,
            update: 0,
            fuel: if short_probe { 4096 } else { 2_000_000_000 },
            short_probe,
            string_canonical: false,
            can_nat,
            can_bool,
            bool_true_t,
            bool_false_t,
            max_decl_seen: 0,
            found_binop: None,
            sparse_factors: nat_fast::SparseFactors::default(),
            cap_probes: 0,
            cap_hits: 0,
            cap_cooldown: 0,
            cap_backoff: CAP_INITIAL_BACKOFF,
            cap_window: CAP_PROBE_WINDOW,
        }
    }

    fn new_symbolic_probe(
        p: &'a ProgramView<'a>,
        prim: &'a Primitives,
        naturals: &'a SharedNaturals,
        limit: u32,
        s: &'a mut ComputeScratch,
        fuel: u64,
    ) -> Self {
        s.prepare(limit);
        let (can_nat, can_bool, bool_true_t, bool_false_t) =
            Self::compute_scope_flags(p, prim, limit);
        Self {
            p,
            prim,
            naturals,
            limit,
            s,
            big_bytes: 0,
            byte_target: 64 << 20,
            threshold: INITIAL_CELL_THRESHOLD,
            prev_live_cells: 4_096,
            prev_live_packed: 1_024,
            base: 0,
            update: 0,
            fuel,
            short_probe: true,
            string_canonical: false,
            can_nat,
            can_bool,
            bool_true_t,
            bool_false_t,
            max_decl_seen: 0,
            found_binop: None,
            sparse_factors: nat_fast::SparseFactors::default(),
            cap_probes: 0,
            cap_hits: 0,
            cap_cooldown: 0,
            cap_backoff: CAP_INITIAL_BACKOFF,
            cap_window: CAP_PROBE_WINDOW,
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

    /// Returns `true` iff a `DeclKind::Thm` has a syntactic return head that is a
    /// single-constructor inductive with `>= 1` field (e.g. `Acc`, `WellFounded`),
    /// which may be forced by `Acc.rec` / `WellFounded.fix` in `compute`.
    /// All other theorems (`Eq`, `LT`, `LE`, `Or`, `True`, etc.) can never be demanded
    /// by non-K `Rec` elimination and are erased to `0` in O(1) without translating proofs.
    #[inline]
    fn thm_may_be_rec_major(&self, ty: E) -> bool {
        let mut cur = ty;
        for _ in 0..32 {
            let node = self.p.expr(cur);
            match node.tag() {
                TAG_PI => cur = node.b(),
                TAG_APP => cur = node.a(),
                TAG_CONST => {
                    let Some(ind) = self.p.ind(node.a()) else {
                        return false;
                    };
                    if ind.ctors.len() != 1 {
                        return false;
                    }
                    return self.p.ctor(ind.ctors[0]).is_some_and(|c| c.fields >= 1);
                }
                _ => return false,
            }
        }
        false
    }

    #[inline(always)]
    fn is_erased_const(&self, name: Name) -> bool {
        let Some(&ix) = self.p.by_name.get(name as usize) else {
            return false;
        };
        if ix >= self.limit {
            return false;
        }
        let d = self.p.decls[ix as usize];
        match d.kind {
            DeclKind::Opaque(_) | DeclKind::Axiom => true,
            DeclKind::Thm(_) => !self.thm_may_be_rec_major(d.ty),
            DeclKind::Def { .. }
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_)
            | DeclKind::Quot(_) => false,
        }
    }

    #[inline(always)]
    fn is_syntactic_nat_type(&self, ty: E) -> bool {
        let nat = self.prim.nat;
        if nat == 0 {
            return false;
        }
        let node = self.p.expr(ty);
        node.tag() == TAG_CONST && node.a() == nat && node.b() == 0
    }

    /// Lower a canonical Lean 4 string literal (`Val::Str(idx)` / `TAG_STR(idx)`) to
    /// `String.ofList (List.cons (Char.ofNat c_0) ... List.nil)` strictly under
    /// verified canonical `String` / `List` / `Char` declarations.
    fn build_string_literal(&mut self, str_idx: u32) -> Option<T> {
        if !self.string_canonical {
            return None;
        }
        let of_list = self.prim.string_of_list;
        let char_of_nat = self.prim.char_of_nat;
        let list_nil = self.prim.list_nil;
        let list_cons = self.prim.list_cons;
        if of_list == 0
            || char_of_nat == 0
            || list_nil == 0
            || list_cons == 0
            || of_list > ID_MASK
            || char_of_nat > ID_MASK
            || list_nil > ID_MASK
            || list_cons > ID_MASK
        {
            return None;
        }
        for name in [of_list, char_of_nat, list_nil, list_cons] {
            let ix = *self.p.by_name.get(name as usize)?;
            if ix >= self.limit {
                return None;
            }
        }
        let nil_ctor = self.p.ctor(list_nil)?;
        let cons_ctor = self.p.ctor(list_cons)?;
        if nil_ctor.induct != self.prim.list
            || nil_ctor.fields != 0
            || cons_ctor.induct != self.prim.list
            || cons_ctor.fields != 2
        {
            return None;
        }
        let text = self.p.strings.get(str_idx as usize)?.as_ref();
        if text.len() > 4096 {
            return None;
        }
        let mut list = DATA0_TAG | list_nil;
        for ch in text.chars().rev() {
            let n = self.num(u64::from(ch as u32))?;
            let c_val = self.alloc(Cell::App(SYM_TAG | char_of_nat, n))?;
            // `Cell::Data2` stores constructor fields in logical order: `(head, tail)`.
            list = self.alloc(Cell::Data2(list_cons, c_val, list))?;
        }
        self.alloc(Cell::App(SYM_TAG | of_list, list))
    }

    /// Cache closed string-literal expansions in `self.s.closed` so repeated references
    /// to the same `TAG_STR` expression share one memoized `String` cell across calls and GCs.
    #[inline]
    fn build_string_literal_cached(&mut self, e: E, str_idx: u32) -> Option<T> {
        if let Some(&cached) = self.s.closed.get(&e) {
            return Some(cached);
        }
        let t = self.build_string_literal(str_idx)?;
        if self.s.closed.len() < MAX_CLOSED_CACHE {
            self.s.closed.insert(e, t);
        }
        Some(t)
    }

    #[inline(always)]
    fn is_erased_src_expr(&mut self, e: E) -> bool {
        let slot = (e.wrapping_mul(0x9e37_79b1) >> 21) as usize;
        let gen_prefix = self.s.erased_gen << 2;
        let (k, tag) = self.s.erased_cache[slot];
        if k == e && (tag & !3) == gen_prefix {
            return (tag & 3) == 2;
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
        self.s.erased_cache[slot] = (e, gen_prefix | if erased { 2 } else { 1 });
        erased
    }

    /// Cached check for bare `TAG_CONST` nodes: fast-returns on `Def`/`Ind`/`Ctor`/`Rec`/`Quot`/`Axiom`/`Opaque`
    /// and caches `DeclKind::Thm` results in `erased_cache` to avoid repeating `thm_may_be_rec_major` walks.
    #[inline(always)]
    fn is_erased_const_expr(&mut self, e: E, name: Name) -> bool {
        let Some(&ix) = self.p.by_name.get(name as usize) else {
            return false;
        };
        if ix >= self.limit {
            return false;
        }
        let d = self.p.decls[ix as usize];
        match d.kind {
            DeclKind::Opaque(_) | DeclKind::Axiom => true,
            DeclKind::Thm(_) => {
                let slot = (e.wrapping_mul(0x9e37_79b1) >> 21) as usize;
                let gen_prefix = self.s.erased_gen << 2;
                let (k, tag) = self.s.erased_cache[slot];
                if k == e && (tag & !3) == gen_prefix {
                    return (tag & 3) == 2;
                }
                let erased = !self.thm_may_be_rec_major(d.ty);
                self.s.erased_cache[slot] = (e, gen_prefix | if erased { 2 } else { 1 });
                erased
            }
            DeclKind::Def { .. }
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_)
            | DeclKind::Quot(_) => false,
        }
    }

    #[inline]
    fn ctor_head(&self, t: T) -> Option<(Name, RecFields)> {
        let t = self.deref(t);
        let kind = t & KIND;
        if kind == DATA0_TAG {
            let n = t & ID_MASK;
            return (n != 0).then_some((n, RecFields::Empty));
        }
        if kind != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Data1(n, f0) => Some((n, RecFields::One(f0))),
            Cell::Data2(n, f0, f1) => Some((n, RecFields::Two(f0, f1))),
            Cell::Data(n, f) => Some((n, RecFields::Packed(f))),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Saved(_)
            | Cell::Shifted(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    fn as_u64(&self, t: T) -> Option<u64> {
        let t = self.deref(t);
        let kind = t & KIND;
        if kind == NUM_TAG {
            return Some(u64::from(t & ID_MASK));
        }
        if kind == DATA0_TAG {
            let name = t & ID_MASK;
            return (name == self.prim.zero && name != 0 && self.has_canonical_nat()).then_some(0);
        }
        if kind != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Wide(k) => Some(k),
            Cell::Power(k) if k < 64 => Some(1u64 << k),
            Cell::Ones(k) if k <= 64 => Some(if k == 64 { u64::MAX } else { (1u64 << k) - 1 }),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Big(_)
            | Cell::Saved(_)
            | Cell::Shifted(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    #[inline]
    fn big_ref(&self, t: T) -> Option<(&BigUint, u32)> {
        let t = self.deref(t);
        if (t & KIND) != 0 || t == 0 {
            return None;
        }
        let (v, shift) = match self.s.cells[t as usize] {
            Cell::Shifted(k, offset) => (self.deref(k), offset),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Saved(_)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => (t, 0),
        };
        if (v & KIND) != 0 || v == 0 {
            return None;
        }
        match self.s.cells[v as usize] {
            Cell::Big(i) => self.s.bigs[i as usize].as_ref().map(|b| (b, shift)),
            Cell::Saved(i) => Some((&self.s.saved[i as usize], shift)),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Shifted(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    fn materialize_bits(&self, t: T) -> Option<BigUint> {
        let t = self.deref(t);
        if let Some(n) = self.as_u64(t) {
            return Some(BigUint::from(n));
        }
        if (t & KIND) != 0 || t == 0 {
            return None;
        }
        match self.s.cells[t as usize] {
            Cell::Big(i) => self.s.bigs[i as usize].clone(),
            Cell::Saved(i) => Some((*self.s.saved[i as usize]).clone()),
            Cell::Shifted(k, offset) => {
                let (b, extra) = self.big_ref(k)?;
                let total = u64::from(offset.checked_add(extra)?);
                if total >= b.bits() {
                    Some(BigUint::zero())
                } else {
                    Some(b >> (total as usize))
                }
            }
            Cell::Power(k) => {
                if u64::from(k) >= MAX_BITS {
                    return None;
                }
                Some(BigUint::one() << (k as usize))
            }
            Cell::Ones(k) => {
                if u64::from(k) > MAX_BITS {
                    return None;
                }
                if k == 0 {
                    Some(BigUint::zero())
                } else {
                    Some((BigUint::one() << (k as usize)) - BigUint::one())
                }
            }
            Cell::Inverted(base, width) => {
                if u64::from(width) > MAX_BITS {
                    return None;
                }
                let mask = if width == 0 {
                    BigUint::zero()
                } else {
                    (BigUint::one() << (width as usize)) - BigUint::one()
                };
                let inner = self.operand(base)?;
                Some(mask ^ inner.as_ref())
            }
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Data1(..)
            | Cell::Data2(..)
            | Cell::Data(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    fn operand(&self, t: T) -> Option<Cow<'_, BigUint>> {
        if let Some(x) = self.as_u64(t) {
            return Some(Cow::Owned(BigUint::from(x)));
        }
        if let Some((b, shift)) = self.big_ref(t) {
            return if shift == 0 {
                Some(Cow::Borrowed(b))
            } else if u64::from(shift) >= b.bits() {
                Some(Cow::Owned(BigUint::zero()))
            } else {
                Some(Cow::Owned(b >> (shift as usize)))
            };
        }
        self.materialize_bits(t).map(Cow::Owned)
    }

    fn as_nat_val(&self, t: T) -> Option<NatVal> {
        if let Some(k) = self.as_u64(t) {
            return Some(NatVal::Small(k));
        }
        let b = self.operand(t)?.into_owned();
        if let Some(k) = b.to_u64() {
            Some(NatVal::Small(k))
        } else {
            Some(NatVal::Big(b))
        }
    }

    #[inline(always)]
    fn boolean(&self, b: bool) -> Option<T> {
        let t = if b {
            self.bool_true_t
        } else {
            self.bool_false_t
        };
        (t != 0).then_some(t)
    }

    #[inline(always)]
    fn is_nat_whnf(&self, t: T) -> bool {
        let kind = t & KIND;
        if kind == NUM_TAG {
            return true;
        }
        if kind == DATA0_TAG {
            return self.can_nat && self.prim.zero != 0 && (t & ID_MASK) == self.prim.zero;
        }
        if kind != 0 || t == 0 {
            return false;
        }
        matches!(
            self.s.cells[t as usize],
            Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Saved(_)
                | Cell::Shifted(..)
                | Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Inverted(..)
        )
    }

    #[inline(always)]
    fn is_rec_major_whnf(&self, t: T) -> bool {
        let kind = t & KIND;
        if kind == NUM_TAG || kind == DATA0_TAG {
            return true;
        }
        if kind != 0 || t == 0 {
            return false;
        }
        matches!(
            self.s.cells[t as usize],
            Cell::Data1(..)
                | Cell::Data2(..)
                | Cell::Data(..)
                | Cell::Wide(_)
                | Cell::Big(_)
                | Cell::Saved(_)
                | Cell::Shifted(..)
                | Cell::Power(_)
                | Cell::Ones(_)
                | Cell::Inverted(..)
        )
    }

    #[inline(always)]
    fn project_data_field(&self, v: T, idx: u32) -> Option<T> {
        if (v & KIND) != 0 || v == 0 {
            return None;
        }
        match self.s.cells[v as usize] {
            Cell::Data1(_, f0) => (idx == 0).then_some(f0),
            Cell::Data2(_, f0, f1) => match idx {
                0 => Some(f0),
                1 => Some(f1),
                _ => None,
            },
            Cell::Data(_, fields) => {
                // Fields in `Cell::Data` are stored in reverse order (last field at offset 0).
                let fidx = (fields.len as usize).checked_sub(1 + idx as usize)?;
                Some(fields.slice(&self.s.packed)[fidx])
            }
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Saved(_)
            | Cell::Shifted(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => None,
        }
    }

    fn translate_val(&mut self, c: &Check<'_>, root: V, subst: Option<&[(V, T)]>) -> Option<T> {
        self.translate_bounded(c, root, subst, 256)
    }

    fn translate_bounded(
        &mut self,
        c: &Check<'_>,
        root: V,
        subst: Option<&[(V, T)]>,
        depth_limit: usize,
    ) -> Option<T> {
        const MAX_VALUES: usize = 250_000;
        // A constructor chain can be much deeper than the native stack.
        // Keep the same postorder as the recursive translation. Publish a
        // value only after every child has translated successfully.
        enum Pending {
            Let(V),
            Proj(V, u32),
            App(V, usize, T),
            Lam(V, E, usize, T),
        }
        let mut stack = Vec::new();
        let mut slots = Vec::new();
        let mut root = root;
        'visit: loop {
            if stack.len() >= depth_limit {
                return None;
            }
            let mut result = if let Some(&t) = self.s.val_memo.get(&root) {
                t
            } else {
                // Include unfinished parents in the existing translation budget.
                if self.s.val_memo.len() + stack.len() > MAX_VALUES {
                    return None;
                }
                let t = match c.node(root) {
                    Val::Small(k) => self.num(k)?,
                    Val::Big(i) => self.bigint(c.big(i).clone())?,
                    // Erased types (`Sort`/`Pi`) MUST map to sentinel `0` (never `self.num(0)`),
                    // so `same_endpoint` can never equate distinct types or confuse them with `0 : Nat`.
                    Val::Sort(_) | Val::Pi(..) => 0,
                    Val::Local(..) => {
                        if let Some(map) = subst {
                            map.iter().find(|&&(v, _)| v == root).map(|&(_, tv)| tv)?
                        } else if self.short_probe {
                            0
                        } else {
                            return None;
                        }
                    }
                    Val::Str(i) => self.build_string_literal(i)?,
                    Val::Const(n, _) => {
                        let ix = *self.p.by_name.get(n as usize)?;
                        if ix >= self.limit || n > ID_MASK {
                            return None;
                        }
                        if self.is_erased_const(n) {
                            0
                        } else {
                            SYM_TAG | n
                        }
                    }
                    Val::Let(_, _, body) => {
                        stack.push(Pending::Let(root));
                        root = body;
                        continue;
                    }
                    Val::Proj(_, idx, x) => {
                        stack.push(Pending::Proj(root, idx));
                        root = x;
                        continue;
                    }
                    Val::Lam(_, scope) => {
                        if scope.0 & ABS != 0 {
                            return None;
                        }
                        let start = slots.len();
                        let mut cur = scope.1;
                        while c.h.env[cur as usize].slot != 0 {
                            let row = c.h.env[cur as usize];
                            if slots.len() >= MAX_VALUES {
                                return None;
                            }
                            slots.push(row.slot);
                            cur = row.parent();
                        }
                        let mut env = 0;
                        while slots.len() > start {
                            let slot = *slots.last()?;
                            if slot != 1 {
                                stack.push(Pending::Lam(root, scope.0, start, env));
                                root = slot;
                                continue 'visit;
                            }
                            slots.pop();
                            env = self.alloc(Cell::Slot(0, env))?;
                        }
                        self.alloc(Cell::Lam(scope.0, env))?
                    }
                    Val::App(head, _, _) => {
                        if matches!(c.node(head), Val::Const(n, _) if self.is_erased_const(n)) {
                            0
                        } else {
                            stack.push(Pending::App(root, 0, 0));
                            root = head;
                            continue;
                        }
                    }
                };
                self.s.val_memo.insert(root, t);
                t
            };
            while let Some(frame) = stack.pop() {
                match frame {
                    Pending::Let(parent) => root = parent,
                    Pending::Proj(parent, idx) => {
                        root = parent;
                        result = self.alloc(Cell::Proj(idx, result))?;
                    }
                    Pending::App(parent, next, acc) => {
                        let f = if next == 0 {
                            result
                        } else {
                            self.alloc(Cell::App(acc, result))?
                        };
                        if let Some(&arg) = c.slice(parent).get(next) {
                            stack.push(Pending::App(parent, next + 1, f));
                            root = arg;
                            continue 'visit;
                        }
                        root = parent;
                        result = f;
                    }
                    Pending::Lam(parent, body, start, mut env) => {
                        if slots.len() > start {
                            slots.pop();
                            env = self.alloc(Cell::Slot(result, env))?;
                        }
                        while slots.len() > start {
                            root = *slots.last()?;
                            if root != 1 {
                                stack.push(Pending::Lam(parent, body, start, env));
                                continue 'visit;
                            }
                            slots.pop();
                            env = self.alloc(Cell::Slot(0, env))?;
                        }
                        root = parent;
                        result = self.alloc(Cell::Lam(body, env))?;
                    }
                }
                self.s.val_memo.insert(root, result);
            }
            return Some(result);
        }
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
            if u == val {
                return None;
            }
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
                let v = self.deref(val);
                if (v & KIND) == NUM_TAG && (v & ID_MASK) < ID_MASK {
                    return Some(Control::Atom(v + 1));
                }
                let res = self.eval_nat_op(NatOp::Add, v, NUM_TAG | 1)?;
                Some(Control::Atom(res))
            }
            Need::Left(op) => {
                let raw_rhs = self.s.args.pop()?;
                let rhs = self.deref(raw_rhs);
                if self.is_nat_whnf(rhs) {
                    let res = self.eval_nat_op(op, val, rhs)?;
                    return Some(Control::Atom(res));
                }
                self.push_frame(Need::Right(op, val));
                Some(Control::Atom(rhs))
            }
            Need::Right(op, lhs) => {
                let res = self.eval_nat_op(op, lhs, val)?;
                Some(Control::Atom(res))
            }
            Need::Project(idx) => {
                let v = self.deref(val);
                let field_val = self.project_data_field(v, idx)?;
                Some(Control::Atom(field_val))
            }
            Need::Rec(rec_idx) => self.reduce_rec(rec_idx, val),
            Need::Quot => {
                let v = self.deref(val);
                if (v & KIND) != 0 || v == 0 {
                    return None;
                }
                let Cell::Quot(_, inner) = self.s.cells[v as usize] else {
                    return None;
                };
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

    /// Reduce a recursor elimination once its major premise `val` is in WHNF.
    /// Uses `RecRuleEntry::simple_minor` fast path when validated, falling back to full
    /// `rule.rhs` lambda peeling otherwise.
    #[inline]
    fn reduce_rec(&mut self, rec_idx: u32, val: T) -> Option<Control> {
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
                Cell::Data1(name, f0) => (name, RecFields::One(f0)),
                Cell::Data2(name, f0, f1) => (name, RecFields::Two(f0, f1)),
                Cell::Data(name, fields) => (name, RecFields::Packed(fields)),
                Cell::Wide(k) => (self.prim.succ, RecFields::One(self.num(k - 1)?)),
                Cell::Big(i) => {
                    let b = self.s.bigs[i as usize].as_ref()?;
                    let pred = self.nat_val_to_t(nat_fast::sub_big_small_ref(b, 1))?;
                    (self.prim.succ, RecFields::One(pred))
                }
                Cell::Saved(i) => {
                    let pred = self
                        .nat_val_to_t(nat_fast::sub_big_small_ref(&self.s.saved[i as usize], 1))?;
                    (self.prim.succ, RecFields::One(pred))
                }
                Cell::Power(k) => {
                    if k == 0 {
                        (self.prim.succ, RecFields::One(NUM_TAG))
                    } else if k <= 64 {
                        let pred = self.num(if k == 64 { u64::MAX } else { (1u64 << k) - 1 })?;
                        (self.prim.succ, RecFields::One(pred))
                    } else {
                        let pred = self.alloc(Cell::Ones(k))?;
                        (self.prim.succ, RecFields::One(pred))
                    }
                }
                Cell::Ones(k) => {
                    if k >= 65_536 {
                        return None;
                    }
                    if k == 0 {
                        (self.prim.zero, RecFields::Empty)
                    } else if k <= 64 {
                        let n = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        let pred = self.num(n - 1)?;
                        (self.prim.succ, RecFields::One(pred))
                    } else {
                        let nv = self.as_nat_val(v)?;
                        (
                            self.prim.succ,
                            RecFields::One(self.nat_val_to_t(nv.pred())?),
                        )
                    }
                }
                Cell::Shifted(..) | Cell::Inverted(..) => {
                    let nv = self.as_nat_val(v)?;
                    if nv.bit_len() == 0 {
                        (self.prim.zero, RecFields::Empty)
                    } else {
                        (
                            self.prim.succ,
                            RecFields::One(self.nat_val_to_t(nv.pred())?),
                        )
                    }
                }
                Cell::Thunk(..)
                | Cell::Lam(..)
                | Cell::App(..)
                | Cell::Proj(..)
                | Cell::Quot(..)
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
        // Fast path for validated non-recursive `λ p_0 .. p_{P-1} f_0 .. f_{F-1} => p_m f_0 .. f_{F-1}`
        // rules (`Bool.rec`, `Decidable.rec`, `Option.rec`, `Fin.rec`, `List.nil`, etc.):
        // skip `Cell::Slot` allocation and lambda peeling completely.
        if rule.simple_minor != u32::MAX && (rule.simple_minor as usize) < keep {
            let top = self.s.args.len();
            let minor = self.s.args[top - 1 - rule.simple_minor as usize];
            self.s.args.truncate(top - keep - drop_after_keep);
            match field_vals {
                RecFields::Empty => {}
                RecFields::One(f0) => self.s.args.push(f0),
                RecFields::Two(f0, f1) => {
                    self.s.args.push(f1);
                    self.s.args.push(f0);
                }
                RecFields::Packed(f) => {
                    let st = f.start as usize;
                    let en = st + f.len as usize;
                    self.s.args.extend_from_slice(&self.s.packed[st..en]);
                }
            }
            return Some(Control::Atom(minor));
        }
        // Peel the `keep` prefix lambdas of `rule.rhs` directly into `env`.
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
                RecFields::One(f0) => self.s.args.push(f0),
                RecFields::Two(f0, f1) => {
                    self.s.args.push(f1);
                    self.s.args.push(f0);
                }
                RecFields::Packed(f) => {
                    let st = f.start as usize;
                    let en = st + f.len as usize;
                    self.s.args.extend_from_slice(&self.s.packed[st..en]);
                }
            }
        } else {
            let prefix_start = self.s.args.len() - rem;
            let saved_prefix = super::SmallArgs::from_slice(&self.s.args[prefix_start..]);
            let new_len = prefix_start - drop_after_keep;
            self.s.args.truncate(new_len);
            match field_vals {
                RecFields::Empty => {}
                RecFields::One(f0) => self.s.args.push(f0),
                RecFields::Two(f0, f1) => {
                    self.s.args.push(f1);
                    self.s.args.push(f0);
                }
                RecFields::Packed(f) => {
                    let st = f.start as usize;
                    let en = st + f.len as usize;
                    self.s.args.extend_from_slice(&self.s.packed[st..en]);
                }
            }
            self.s.args.extend_from_slice(&saved_prefix);
        }
        Some(Control::Code(rhs, env))
    }

    /// True iff `self.prim.nat` has canonical `Nat : Type 0` inductive shape (`Nat.zero`, `Nat.succ`)
    /// and all three declarations are already in scope (`< self.limit`).
    #[inline(always)]
    fn has_canonical_nat(&self) -> bool {
        self.can_nat
    }

    /// True iff `self.prim.bool_ty` has canonical `Bool : Type 0` inductive shape
    /// (`Bool.false`, `Bool.true`) and all three declarations are already in scope (`< self.limit`).
    #[inline(always)]
    fn has_canonical_bool(&self) -> bool {
        self.can_bool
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
    fn nat_wrapper_fields(&mut self, x: T, y: T) -> Option<(T, T)> {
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
        let (n, fa_fields) = match self.s.cells[x as usize] {
            Cell::Data1(n, f0) => (n, RecFields::One(f0)),
            Cell::Data2(n, f0, f1) => (n, RecFields::Two(f0, f1)),
            Cell::Data(n, fa) => (n, RecFields::Packed(fa)),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Saved(_)
            | Cell::Shifted(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => return None,
        };
        let (m, fb_fields) = match self.s.cells[y as usize] {
            Cell::Data1(m, f0) => (m, RecFields::One(f0)),
            Cell::Data2(m, f0, f1) => (m, RecFields::Two(f0, f1)),
            Cell::Data(m, fb) => (m, RecFields::Packed(fb)),
            Cell::Thunk(..)
            | Cell::Lam(..)
            | Cell::App(..)
            | Cell::Proj(..)
            | Cell::Quot(..)
            | Cell::Family(..)
            | Cell::TypeConst(_)
            | Cell::Slot(..)
            | Cell::Evacuated(..)
            | Cell::Wide(_)
            | Cell::Big(_)
            | Cell::Saved(_)
            | Cell::Shifted(..)
            | Cell::Power(_)
            | Cell::Ones(_)
            | Cell::Inverted(..)
            | Cell::Alias(_)
            | Cell::Moved(_)
            | Cell::Busy
            | Cell::Empty => return None,
        };
        if n != m || fa_fields.len() != fb_fields.len() {
            return None;
        }
        let cached = self
            .s
            .prims
            .nat_wrappers
            .get(&n)
            .copied()
            .filter(|&(min_lim, _)| self.limit >= min_lim);
        let data_idx = if let Some((_, opt_idx)) = cached {
            opt_idx
        } else {
            let ix = *self.p.by_name.get(n as usize)?;
            if ix >= self.limit {
                return None;
            }
            let ctor = self.p.ctor(n)?;
            let mut t = self.p.decls[ix as usize].ty;
            let mut found: Option<usize> = None;
            let mut ok = true;
            for _ in 0..ctor.params {
                let h = self.p.expr(t);
                if h.tag() != TAG_PI {
                    ok = false;
                    break;
                }
                t = h.b();
            }
            if ok {
                for i in 0..ctor.fields {
                    let h = self.p.expr(t);
                    if h.tag() != TAG_PI {
                        ok = false;
                        break;
                    }
                    let dom = h.a();
                    let dh = self.p.expr(dom);
                    if found.is_none()
                        && dh.tag() == TAG_CONST
                        && dh.a() == nat_n
                        && self.p.lists.get(dh.b()).is_empty()
                    {
                        // Store logical 0-based field index.
                        found = Some(i as usize);
                    } else if !self.is_syntactic_prop_type(dom) {
                        ok = false;
                        break;
                    }
                    t = h.b();
                }
            }
            let res = if ok { found } else { None };
            if self.s.prims.nat_wrappers.len() < 4_096 {
                self.s
                    .prims
                    .nat_wrappers
                    .insert(n, (ix.saturating_add(1), res));
            }
            res
        };
        let idx = data_idx?;
        let extract = |rf: RecFields| -> Option<T> {
            match rf {
                RecFields::Empty => None,
                RecFields::One(f0) => (idx == 0).then_some(f0),
                RecFields::Two(f0, f1) => match idx {
                    0 => Some(f0),
                    1 => Some(f1),
                    _ => None,
                },
                RecFields::Packed(f) => {
                    let rev = (f.len as usize).checked_sub(1 + idx)?;
                    f.slice(&self.s.packed).get(rev).copied()
                }
            }
        };
        Some((extract(fa_fields)?, extract(fb_fields)?))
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
                    ix < self.limit
                        && self
                            .p
                            .lists
                            .get(self.p.decls[ix as usize].params)
                            .is_empty()
                });
            }
            return true;
        }
        if let Some(eq) = self.nat_eq_opt(a, b) {
            return eq;
        }
        if (a & KIND) == 0 && (b & KIND) == 0 {
            return match (self.s.cells[a as usize], self.s.cells[b as usize]) {
                (Cell::TypeConst(na), Cell::TypeConst(nb)) => na == nb,
                (Cell::Quot(na, lx), Cell::Quot(nb, ly)) if na == nb => {
                    *visited += 1;
                    if *visited > MAX_PAIRS {
                        return false;
                    }
                    *next = Some((lx, ly));
                    true
                }
                (Cell::Data1(na, fa0), Cell::Data1(nb, fb0)) if na == nb => {
                    if self.p.ctor(na).is_some_and(|c| c.params == 0) {
                        *visited += 1;
                        if *visited > MAX_PAIRS {
                            return false;
                        }
                        *next = Some((fa0, fb0));
                        true
                    } else {
                        false
                    }
                }
                (Cell::Data2(na, fa0, fa1), Cell::Data2(nb, fb0, fb1)) if na == nb => {
                    if self.p.ctor(na).is_some_and(|c| c.params == 0) {
                        *visited += 2;
                        if *visited > MAX_PAIRS {
                            return false;
                        }
                        work.get_or_insert_with(Vec::new).push((fa1, fb1));
                        *next = Some((fa0, fb0));
                        true
                    } else {
                        false
                    }
                }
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

    /// Fast symbolic/concrete equality check between two `Nat` values.
    /// Returns `Some(true/false)` iff BOTH `a` and `b` are concrete `Nat` values.
    fn nat_eq_opt(&self, a: T, b: T) -> Option<bool> {
        let a = self.deref(a);
        let b = self.deref(b);
        if let (Some(x), Some(y)) = (self.as_u64(a), self.as_u64(b)) {
            return Some(x == y);
        }
        let ca = ((a & KIND) == 0 && a != 0).then(|| self.s.cells[a as usize]);
        let cb = ((b & KIND) == 0 && b != 0).then(|| self.s.cells[b as usize]);
        match (ca, cb) {
            (Some(Cell::Power(k1)), Some(Cell::Power(k2))) => return Some(k1 == k2),
            (Some(Cell::Ones(k1)), Some(Cell::Ones(k2))) => return Some(k1 == k2),
            (Some(Cell::Power(k)), _) if k >= 64 && self.as_u64(b).is_some() => return Some(false),
            (_, Some(Cell::Power(k))) if k >= 64 && self.as_u64(a).is_some() => return Some(false),
            (Some(Cell::Ones(k)), _) if k > 64 && self.as_u64(b).is_some() => return Some(false),
            (_, Some(Cell::Ones(k))) if k > 64 && self.as_u64(a).is_some() => return Some(false),
            _ => {}
        }
        let x = self.operand(a)?;
        let y = self.operand(b)?;
        Some(x.as_ref() == y.as_ref())
    }

    fn op_bits(&mut self, op: NatOp, a: T, b: T) -> Option<T> {
        use NatOp::*;
        let a = self.deref(a);
        let b = self.deref(b);
        let ca = ((a & KIND) == 0 && a != 0).then(|| self.s.cells[a as usize]);
        let cb = ((b & KIND) == 0 && b != 0).then(|| self.s.cells[b as usize]);

        // Constructing symbolic `Power(k)` = `1 << k`.
        if matches!(op, Shl) {
            if self.as_u64(a) == Some(1) {
                if let Some(y) = self.as_u64(b) {
                    if y < MAX_BITS {
                        return self.alloc(Cell::Power(y as u32));
                    }
                    return None;
                }
            }
            if let (Some(Cell::Power(k)), Some(y)) = (ca, self.as_u64(b)) {
                let sum = u64::from(k).checked_add(y)?;
                if sum < MAX_BITS {
                    return self.alloc(Cell::Power(sum as u32));
                }
                return None;
            }
        }
        if matches!(op, Pow) && self.as_u64(a) == Some(2) {
            if let Some(y) = self.as_u64(b) {
                if y < MAX_BITS {
                    return self.alloc(Cell::Power(y as u32));
                }
                return None;
            }
        }
        // `Power(k) - 1 == Ones(k)`, `Ones(k) + 1 == Power(k)`.
        if matches!(op, Sub) {
            if let (Some(Cell::Power(k)), Some(1)) = (ca, self.as_u64(b)) {
                return if k <= 64 {
                    self.num(if k == 64 { u64::MAX } else { (1u64 << k) - 1 })
                } else {
                    self.alloc(Cell::Ones(k))
                };
            }
        }
        if matches!(op, Add) {
            if let (Some(Cell::Ones(k)), Some(1)) = (ca, self.as_u64(b)) {
                return if k < 64 {
                    self.num(1u64 << k)
                } else if u64::from(k) < MAX_BITS {
                    self.alloc(Cell::Power(k))
                } else {
                    None
                };
            }
            if let (Some(1), Some(Cell::Ones(k))) = (self.as_u64(a), cb) {
                return if k < 64 {
                    self.num(1u64 << k)
                } else if u64::from(k) < MAX_BITS {
                    self.alloc(Cell::Power(k))
                } else {
                    None
                };
            }
        }
        // `Shr` on `Power(k)` / `Ones(k)`.
        if matches!(op, Shr) {
            if let Some(s) = self.as_u64(b) {
                match ca {
                    Some(Cell::Power(k)) => {
                        if s > u64::from(k) {
                            return Some(NUM_TAG);
                        }
                        let rem = u64::from(k) - s;
                        return if rem < 64 {
                            self.num(1u64 << rem)
                        } else {
                            self.alloc(Cell::Power(rem as u32))
                        };
                    }
                    Some(Cell::Ones(k)) => {
                        if s >= u64::from(k) {
                            return Some(NUM_TAG);
                        }
                        let rem = u64::from(k) - s;
                        return if rem <= 64 {
                            self.num(if rem == 64 {
                                u64::MAX
                            } else {
                                (1u64 << rem) - 1
                            })
                        } else {
                            self.alloc(Cell::Ones(rem as u32))
                        };
                    }
                    _ => {}
                }
            }
        }
        // `Xor` with `Ones(w)` creates `Inverted(base, w)`.
        if matches!(op, Xor) {
            if let (Some(Cell::Ones(w)), Some(x)) = (ca, self.as_u64(b)) {
                if w > 64 {
                    return self.alloc(Cell::Inverted(b, w));
                }
                let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                return self.num(mask ^ x);
            }
            if let (Some(x), Some(Cell::Ones(w))) = (self.as_u64(a), cb) {
                if w > 64 {
                    return self.alloc(Cell::Inverted(a, w));
                }
                let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                return self.num(mask ^ x);
            }
        }
        // `And` on `Power(k)` / `Ones(k)`.
        if matches!(op, And) {
            if let (Some(Cell::Power(k)), Some(y)) = (ca, self.as_u64(b)) {
                return if k >= 64 {
                    Some(NUM_TAG)
                } else {
                    self.num((1u64 << k) & y)
                };
            }
            if let (Some(x), Some(Cell::Power(k))) = (self.as_u64(a), cb) {
                return if k >= 64 {
                    Some(NUM_TAG)
                } else {
                    self.num(x & (1u64 << k))
                };
            }
            if let (Some(Cell::Power(k)), Some(Cell::Ones(w))) = (ca, cb) {
                return if k >= w { Some(NUM_TAG) } else { Some(a) };
            }
            if let (Some(Cell::Ones(w)), Some(Cell::Power(k))) = (ca, cb) {
                return if k >= w { Some(NUM_TAG) } else { Some(b) };
            }
            if let Some(Cell::Ones(k)) = cb {
                if let Some(x) = self.as_u64(a) {
                    if k >= 64 {
                        return Some(a);
                    }
                    return self.num(x & ((1u64 << k) - 1));
                }
                if let Some((x, offset)) = self.big_ref(a) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(nat_fast::big_shr_to_u64(x, u64::from(offset)) & mask);
                    }
                    if let Some(sliced) = slice_big_bits(x, u64::from(offset), k) {
                        return self.bigint(sliced);
                    }
                }
            }
            if let Some(Cell::Ones(k)) = ca {
                if let Some(y) = self.as_u64(b) {
                    if k >= 64 {
                        return Some(b);
                    }
                    return self.num(y & ((1u64 << k) - 1));
                }
                if let Some((y, offset)) = self.big_ref(b) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(nat_fast::big_shr_to_u64(y, u64::from(offset)) & mask);
                    }
                    if let Some(sliced) = slice_big_bits(y, u64::from(offset), k) {
                        return self.bigint(sliced);
                    }
                }
            }
        }
        // `Mod` by `Power(k)` or `Power(k) % y`.
        if matches!(op, Mod) {
            if let (Some(Cell::Power(k)), Some(Cell::Power(w))) = (ca, cb) {
                return if k >= w { Some(NUM_TAG) } else { Some(a) };
            }
            if let (Some(Cell::Power(k)), Some(y)) = (ca, self.as_u64(b)) {
                if y == 0 {
                    return Some(a);
                }
                if y.is_power_of_two() && k >= y.trailing_zeros() {
                    return Some(NUM_TAG);
                }
            }
            if let Some(Cell::Power(k)) = cb {
                if let Some(x) = self.as_u64(a) {
                    if k >= 64 {
                        return Some(a);
                    }
                    return self.num(x & ((1u64 << k) - 1));
                }
                if let Some((x, offset)) = self.big_ref(a) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(nat_fast::big_shr_to_u64(x, u64::from(offset)) & mask);
                    }
                    if let Some(sliced) = slice_big_bits(x, u64::from(offset), k) {
                        return self.bigint(sliced);
                    }
                }
            }
        }
        if matches!(op, Div) {
            if let Some(Cell::Power(k)) = cb {
                let shift_cell = self.num(u64::from(k))?;
                return self.eval_nat_op(Shr, a, shift_cell);
            }
            if let (Some(Cell::Power(_)), Some(y)) = (ca, self.as_u64(b)) {
                if y == 0 {
                    return Some(NUM_TAG);
                }
                if y.is_power_of_two() {
                    let shift_cell = self.num(u64::from(y.trailing_zeros()))?;
                    return self.eval_nat_op(Shr, a, shift_cell);
                }
            }
        }
        // Fast `Beq`/`Ble` on `Power`/`Ones`.
        match (op, ca, cb) {
            (Beq, Some(Cell::Power(k1)), Some(Cell::Power(k2))) => return self.boolean(k1 == k2),
            (Ble, Some(Cell::Power(k1)), Some(Cell::Power(k2))) => return self.boolean(k1 <= k2),
            (Beq, Some(Cell::Ones(k1)), Some(Cell::Ones(k2))) => return self.boolean(k1 == k2),
            (Ble, Some(Cell::Ones(k1)), Some(Cell::Ones(k2))) => return self.boolean(k1 <= k2),
            (Beq, Some(Cell::Power(k)), _) if k >= 64 && self.as_u64(b).is_some() => {
                return self.boolean(false);
            }
            (Beq, _, Some(Cell::Power(k))) if k >= 64 && self.as_u64(a).is_some() => {
                return self.boolean(false);
            }
            (Ble, Some(Cell::Power(k)), _) if k >= 64 && self.as_u64(b).is_some() => {
                return self.boolean(false);
            }
            (Ble, _, Some(Cell::Power(k))) if k >= 64 && self.as_u64(a).is_some() => {
                return self.boolean(true);
            }
            _ => {}
        }
        None
    }

    fn eval_nat_op(&mut self, op: NatOp, a: T, b: T) -> Option<T> {
        let a = self.deref(a);
        let b = self.deref(b);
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
        self.eval_nat_op_big(op, a, b)
    }

    #[cold]
    fn eval_nat_op_big(&mut self, op: NatOp, a: T, b: T) -> Option<T> {
        if let Some(v) = self.op_bits(op, a, b) {
            return Some(v);
        }
        // Fast `(Big/Shifted, small)` shortcuts without copying shifted BigUints.
        if let (Some((x, offset)), Some(y)) = (self.big_ref(a), self.as_u64(b)) {
            let rem_bits = x.bits().saturating_sub(u64::from(offset));
            match op {
                NatOp::Shr => {
                    if y >= rem_bits {
                        return Some(NUM_TAG);
                    }
                    let shift = offset.checked_add(u32::try_from(y).ok()?)?;
                    if x.bits().saturating_sub(u64::from(shift)) <= 64 {
                        return self.num(nat_fast::big_shr_to_u64(x, u64::from(shift)));
                    }
                    let base = if let Cell::Shifted(k, _) = self.s.cells[a as usize] {
                        k
                    } else {
                        a
                    };
                    return self.alloc(Cell::Shifted(base, shift));
                }
                NatOp::And => {
                    return self.num(nat_fast::big_shr_to_u64(x, u64::from(offset)) & y);
                }
                NatOp::Mod if y == 0 => return Some(a),
                NatOp::Mod if y.is_power_of_two() => {
                    return self.num(nat_fast::big_shr_to_u64(x, u64::from(offset)) & (y - 1));
                }
                NatOp::Mod if offset == 0 => return self.num(nat_fast::big_rem_u64(x, y)),
                NatOp::Div if y == 0 => return Some(NUM_TAG),
                NatOp::Div if y.is_power_of_two() => {
                    let amt = self.num(u64::from(y.trailing_zeros()))?;
                    return self.eval_nat_op_big(NatOp::Shr, a, amt);
                }
                NatOp::Div if offset == 0 => {
                    let nv = nat_fast::div_big_u64_ref(x, y);
                    return self.nat_val_to_t(nv);
                }
                NatOp::Mul if y == 0 => return Some(NUM_TAG),
                NatOp::Mul if y == 1 => return Some(a),
                NatOp::Mul if offset == 0 => {
                    let prod = nat_fast::mul_big_small_ref(x, y);
                    return self.bigint(prod);
                }
                NatOp::Add if y == 0 => return Some(a),
                NatOp::Add if offset == 0 => {
                    let sum = nat_fast::add_big_small_ref(x, y);
                    return self.bigint(sum);
                }
                NatOp::Sub if y == 0 => return Some(a),
                NatOp::Sub if offset == 0 => {
                    let diff = nat_fast::sub_big_small_ref(x, y);
                    return self.nat_val_to_t(diff);
                }
                NatOp::Beq | NatOp::Ble if rem_bits > 64 => return self.boolean(false),
                NatOp::Add
                | NatOp::Sub
                | NatOp::Mul
                | NatOp::Pow
                | NatOp::Div
                | NatOp::Mod
                | NatOp::Gcd
                | NatOp::Beq
                | NatOp::Ble
                | NatOp::Or
                | NatOp::Xor
                | NatOp::Shl => {}
            }
        }
        // Fast `(small, Big/Shifted)` shortcuts.
        if let (Some(x), Some((y, offset))) = (self.as_u64(a), self.big_ref(b)) {
            let rem_bits = y.bits().saturating_sub(u64::from(offset));
            match op {
                NatOp::Beq if rem_bits > 64 => return self.boolean(false),
                NatOp::Ble if rem_bits > 64 => return self.boolean(true),
                NatOp::Mod if rem_bits > 64 => return Some(a),
                NatOp::Div | NatOp::Sub | NatOp::Shr if rem_bits > 64 => return Some(NUM_TAG),
                NatOp::And => {
                    return self.num(nat_fast::big_shr_to_u64(y, u64::from(offset)) & x);
                }
                NatOp::Mul if x == 0 => return Some(NUM_TAG),
                NatOp::Mul if x == 1 => return Some(b),
                NatOp::Mul if offset == 0 => {
                    let prod = nat_fast::mul_big_small_ref(y, x);
                    return self.bigint(prod);
                }
                NatOp::Add if x == 0 => return Some(b),
                NatOp::Add if offset == 0 => {
                    let sum = nat_fast::add_big_small_ref(y, x);
                    return self.bigint(sum);
                }
                NatOp::Add
                | NatOp::Sub
                | NatOp::Mul
                | NatOp::Pow
                | NatOp::Div
                | NatOp::Mod
                | NatOp::Gcd
                | NatOp::Beq
                | NatOp::Ble
                | NatOp::Or
                | NatOp::Xor
                | NatOp::Shl
                | NatOp::Shr => {}
            }
        }

        // Fast `(Shifted, Big)` masked right shift without copying unmasked upper limbs.
        if matches!(op, NatOp::And) {
            if let (Some((x, off_x)), Some((y, 0))) = (self.big_ref(a), self.big_ref(b)) {
                if off_x > 0 {
                    if let Some(res) = nat_fast::masked_shr(x, u64::from(off_x), y) {
                        return self.bigint(res);
                    }
                    let res = nat_fast::shifted_land_big(x, u64::from(off_x), y);
                    return self.bigint(res);
                }
            }
            if let (Some((x, 0)), Some((y, off_y))) = (self.big_ref(a), self.big_ref(b)) {
                if off_y > 0 {
                    if let Some(res) = nat_fast::masked_shr(y, u64::from(off_y), x) {
                        return self.bigint(res);
                    }
                    let res = nat_fast::shifted_land_big(y, u64::from(off_y), x);
                    return self.bigint(res);
                }
            }
        }

        // Fast `(Big, Big)` sparse multiplication via `nat_fast::SparseFactors`.
        if matches!(op, NatOp::Mul) && (a & KIND) == 0 && (b & KIND) == 0 && a != 0 && b != 0 {
            if let (Cell::Big(ia), Cell::Big(ib)) =
                (self.s.cells[a as usize], self.s.cells[b as usize])
            {
                if let (Some(xa), Some(xb)) = (
                    self.s.bigs[ia as usize].as_ref(),
                    self.s.bigs[ib as usize].as_ref(),
                ) {
                    if xa.bits().saturating_add(xb.bits()) > MAX_BITS {
                        return None;
                    }
                    let prod = self.sparse_factors.mul_refs(xa, xb, ia, ib);
                    return self.bigint(prod);
                }
            }
        }

        // General `BigUint` fallback borrowing operands via `Cow::Borrowed` (zero BigUint clones!).
        let left = self.operand(a)?;
        let right = self.operand(b)?;
        let (x, y) = (left.as_ref(), right.as_ref());
        match op {
            NatOp::Beq => self.boolean(x == y),
            NatOp::Ble => self.boolean(x <= y),
            NatOp::Add => self.bigint(nat_fast::add_big_ref(x, y)),
            NatOp::Sub => self.nat_val_to_t(nat_fast::sub_big_ref(x, y)),
            NatOp::Mul => {
                if x.bits().saturating_add(y.bits()) > MAX_BITS {
                    return None;
                }
                self.bigint(nat_fast::mul_big_ref(x, y))
            }
            NatOp::Div => self.nat_val_to_t(nat_fast::div_big_ref(x, y)),
            NatOp::Mod => self.nat_val_to_t(nat_fast::rem_big_ref(x, y)),
            NatOp::Gcd => self.nat_val_to_t(nat_fast::gcd_big_ref(x, y)),
            NatOp::And => self.bigint(x & y),
            NatOp::Or => self.bigint(x | y),
            NatOp::Xor => self.bigint(x ^ y),
            NatOp::Shr => {
                if let Some(s) = y.to_u64() {
                    if s >= x.bits() {
                        Some(NUM_TAG)
                    } else {
                        self.bigint(x >> (s as usize))
                    }
                } else {
                    Some(NUM_TAG)
                }
            }
            NatOp::Shl => {
                let xb = x.bits();
                if xb == 0 {
                    return Some(NUM_TAG);
                }
                let count = y.to_u64()?;
                let bits = shift_count(xb, count)?;
                self.bigint(nat_fast::shift_left_big_u32_checked(x, bits)?)
            }
            NatOp::Pow => {
                let xb = x.bits();
                if xb == 0 {
                    return self.num(u64::from(y.is_zero()));
                }
                if xb == 1 {
                    return Some(NUM_TAG | 1);
                }
                let k = y.to_u32()?;
                let exp = power_count(xb, k)?;
                self.bigint(nat_fast::pow_big_u32_ref(x, exp)?)
            }
        }
    }

    #[inline(always)]
    fn lookup_binary(&mut self, bin_fn: E) -> Option<NatOp> {
        let slot = (bin_fn.wrapping_mul(0x9e37_79b1) >> 22) as usize;
        let (k, min_l, tag) = self.s.prims.binary_ops[slot];
        if k == bin_fn && tag != 0 && self.limit >= min_l {
            return decode_binop_tag(tag)?;
        }
        self.resolve_binary(bin_fn, slot)
    }

    #[inline]
    fn bin_fn_candidate_ok(&self, bin_fn: E) -> bool {
        let mut cur = bin_fn;
        for _ in 0..16 {
            let node = self.p.expr(cur);
            match node.tag() {
                TAG_APP => cur = node.a(),
                TAG_CONST => {
                    let name = node.a();
                    if cur == bin_fn && self.prim.nat_op(name).is_some() {
                        return false;
                    }
                    let Some(&ix) = self.p.by_name.get(name as usize) else {
                        return false;
                    };
                    return ix < self.limit
                        && matches!(
                            self.p.decls[ix as usize].kind,
                            DeclKind::Def { .. } | DeclKind::Rec(_)
                        );
                }
                _ => return false,
            }
        }
        false
    }

    #[cold]
    fn resolve_binary(&mut self, bin_fn: E, slot: usize) -> Option<NatOp> {
        if !self.bin_fn_candidate_ok(bin_fn) {
            if self.s.prims.binary_ops[slot].2 <= 1 {
                self.s.prims.binary_ops[slot] = (bin_fn, 0, 1);
            }
            return None;
        }
        let mut probe_scratch = self
            .s
            .probe_scratch
            .take()
            .unwrap_or_else(|| Box::new(ComputeScratch::new_symbolic()));
        let (found, min_l) = {
            let mut test = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                &mut probe_scratch,
                128,
            );
            // Reserve two opaque distinct cells `1` and `2`, push `[2, 1]` onto args
            // (so first arg popped is `1`, second arg popped is `2`).
            test.s.cells.push(Cell::Empty); // 1
            test.s.cells.push(Cell::Empty); // 2
            test.s.args.push(2);
            test.s.args.push(1);
            test.drive::<true>(Control::Code(bin_fn, 0));
            (test.found_binop, test.max_decl_seen.saturating_add(1))
        };
        self.s.probe_scratch = Some(probe_scratch);
        let tag = encode_binop_tag(found);
        if found.is_some() || self.s.prims.binary_ops[slot].2 <= 1 {
            self.s.prims.binary_ops[slot] = (bin_fn, min_l, tag);
        }
        found
    }

    fn drive<const SYMBOLIC: bool>(&mut self, mut ctrl: Control) -> Option<T> {
        'run: loop {
            if self.fuel == 0 {
                return None;
            }
            self.fuel -= 1;
            if SYMBOLIC {
                if self.s.cells.len() > 2048 || self.big_bytes > 0 {
                    return None;
                }
            } else if self.s.cells.len() >= self.threshold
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
                        ctrl = self.dispatch_const::<SYMBOLIC>(t & ID_MASK)?;
                        continue;
                    }
                    if t == 0 {
                        return None;
                    }
                    match self.s.cells[t as usize] {
                        Cell::Wide(_)
                        | Cell::Big(_)
                        | Cell::Saved(_)
                        | Cell::Shifted(..)
                        | Cell::Power(_)
                        | Cell::Ones(_)
                        | Cell::Inverted(..)
                        | Cell::Data1(..)
                        | Cell::Data2(..)
                        | Cell::Data(..)
                        | Cell::Quot(..)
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
                            let xd = self.deref(x);
                            if (xd & KIND) == 0
                                && xd != 0
                                && matches!(
                                    self.s.cells[xd as usize],
                                    Cell::Data1(..) | Cell::Data2(..) | Cell::Data(..)
                                )
                            {
                                let fv = self.project_data_field(xd, idx)?;
                                ctrl = Control::Atom(fv);
                                continue 'run;
                            }
                            self.push_frame(Need::Project(idx));
                            ctrl = Control::Atom(xd);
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
                            // Binary typeclass wrapper shortcut (`HAdd.hAdd`, `HMul.hMul`, `HMod.hMod`, ...).
                            if !SYMBOLIC && self.s.args.len() == self.base {
                                let lh = self.p.expr(node.a());
                                if lh.tag() == TAG_APP {
                                    let bin_fn = lh.a();
                                    if (self.p.uses[bin_fn as usize]
                                        & (BVAR_MASK | HIGH_USE | OPEN_LEVELS))
                                        == 0
                                        && matches!(self.p.expr(bin_fn).tag(), TAG_APP | TAG_CONST)
                                    {
                                        if let Some(op) = self.lookup_binary(bin_fn) {
                                            let right = self.make_thunk::<false>(node.b(), env)?;
                                            self.s.args.push(right);
                                            self.push_frame(Need::Left(op));
                                            ctrl = Control::Code(lh.b(), env);
                                            continue 'run;
                                        }
                                    }
                                }
                            }
                            let steps = if SYMBOLIC { 1 } else { 8 };
                            for _ in 0..steps {
                                let arg = self.make_thunk::<SYMBOLIC>(node.b(), env)?;
                                self.s.args.push(arg);
                                e = node.a();
                                node = self.p.expr(e);
                                if node.tag() != TAG_APP {
                                    if !SYMBOLIC {
                                        if node.tag() == TAG_CONST {
                                            ctrl = self.dispatch_const::<false>(node.a())?;
                                            continue 'run;
                                        }
                                        if node.tag() == TAG_BVAR {
                                            let mut idx = node.b();
                                            let mut cur = env;
                                            while idx > 0 {
                                                if cur == 0 || (cur & KIND) != 0 {
                                                    return None;
                                                }
                                                let Cell::Slot(_, prev) =
                                                    self.s.cells[cur as usize]
                                                else {
                                                    return None;
                                                };
                                                cur = prev;
                                                idx -= 1;
                                            }
                                            if cur == 0 || (cur & KIND) != 0 {
                                                return None;
                                            }
                                            let Cell::Slot(val, _) = self.s.cells[cur as usize]
                                            else {
                                                return None;
                                            };
                                            ctrl = Control::Atom(val);
                                            continue 'run;
                                        }
                                    }
                                    break;
                                }
                            }
                            ctrl = Control::Code(e, env);
                        }
                        TAG_LAM => {
                            if self.s.args.len() > self.base {
                                let steps = if SYMBOLIC { 1 } else { 8 };
                                for _ in 0..steps {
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
                            } else if SYMBOLIC {
                                return None;
                            } else {
                                let lam_env = if (self.p.uses[node.b() as usize] & BVAR_MASK) < 2 {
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
                                let val_t = self.make_thunk::<SYMBOLIC>(val_e, env)?;
                                self.alloc(Cell::Slot(val_t, env))?
                            };
                            ctrl = Control::Code(node.b(), next_env);
                        }
                        TAG_PROJ => {
                            let (_, idx) = self.p.projs[node.a() as usize];
                            let inner_e = node.b();
                            let inner_node = self.p.expr(inner_e);
                            if inner_node.tag() == TAG_BVAR {
                                let mut bidx = inner_node.b();
                                let mut cur = env;
                                while bidx > 0 {
                                    if cur == 0 || (cur & KIND) != 0 {
                                        return None;
                                    }
                                    let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                                        return None;
                                    };
                                    cur = prev;
                                    bidx -= 1;
                                }
                                if cur == 0 || (cur & KIND) != 0 {
                                    return None;
                                }
                                let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
                                    return None;
                                };
                                let xd = self.deref(val);
                                if (xd & KIND) == 0
                                    && xd != 0
                                    && matches!(
                                        self.s.cells[xd as usize],
                                        Cell::Data1(..) | Cell::Data2(..) | Cell::Data(..)
                                    )
                                {
                                    let fv = self.project_data_field(xd, idx)?;
                                    ctrl = Control::Atom(fv);
                                    continue 'run;
                                }
                                self.push_frame(Need::Project(idx));
                                ctrl = Control::Atom(xd);
                            } else {
                                self.push_frame(Need::Project(idx));
                                ctrl = Control::Code(inner_e, env);
                            }
                        }
                        TAG_NAT => {
                            let v = match node.a() {
                                NAT_INLINE_U32 => self.num(u64::from(node.b()))?,
                                NAT_TABLE_U64 => self.num(self.p.nat64s[node.b() as usize])?,
                                NAT_COLD_BIG if !SYMBOLIC => {
                                    self.bigint(self.p.big[node.b() as usize].clone())?
                                }
                                _ => return None,
                            };
                            ctrl = Control::Atom(v);
                        }
                        TAG_STR if !SYMBOLIC => {
                            let v = self.build_string_literal_cached(e, node.b())?;
                            ctrl = Control::Atom(v);
                        }
                        TAG_SORT | TAG_PI => {
                            if SYMBOLIC {
                                return None;
                            }
                            ctrl = Control::Atom(0);
                        }
                        TAG_CONST => {
                            if SYMBOLIC {
                                let name = node.a();
                                if name > ID_MASK {
                                    return None;
                                }
                                ctrl = Control::Atom(SYM_TAG | name);
                            } else {
                                ctrl = self.dispatch_const::<false>(node.a())?;
                            }
                        }
                        _ => return None,
                    }
                }
            }
        }
    }

    fn dispatch_const<const SYMBOLIC: bool>(&mut self, name: Name) -> Option<Control> {
        let ix = *self.p.by_name.get(name as usize)?;
        if ix >= self.limit {
            return None;
        }
        if SYMBOLIC && ix > self.max_decl_seen {
            self.max_decl_seen = ix;
        }
        let d = self.p.decls[ix as usize];
        let arity = self.s.args.len().checked_sub(self.base)?;

        match d.kind {
            DeclKind::Def { rhs, .. } => {
                if arity >= 2 {
                    if let Some(op) = self.prim.nat_op(name) {
                        if self.has_canonical_nat() {
                            if matches!(op, NatOp::Beq | NatOp::Ble) && !self.has_canonical_bool() {
                                return Some(Control::Code(rhs, 0));
                            }
                            if SYMBOLIC {
                                if arity == 2
                                    && self.s.args == [2, 1]
                                    && self.base == 0
                                    && self.s.frames.is_empty()
                                    && self.update == 0
                                {
                                    self.found_binop = Some(op);
                                }
                                return None;
                            }
                            let raw_a = self.s.args.pop()?;
                            let raw_b = self.s.args.pop()?;
                            let a = self.deref(raw_a);
                            let b = self.deref(raw_b);
                            if self.is_nat_whnf(a) {
                                if self.is_nat_whnf(b) {
                                    let res = self.eval_nat_op(op, a, b)?;
                                    return Some(Control::Atom(res));
                                }
                                self.push_frame(Need::Right(op, a));
                                return Some(Control::Atom(b));
                            }
                            self.s.args.push(b);
                            self.push_frame(Need::Left(op));
                            return Some(Control::Atom(a));
                        }
                    }
                } else if !SYMBOLIC && arity == 0 {
                    let nat_ret = self.is_syntactic_nat_type(d.ty);
                    if nat_ret {
                        if let Some(arc) = self.naturals.get(name) {
                            let idx = u32::try_from(self.s.saved.len()).ok()?;
                            self.s.saved.push(arc);
                            let c = self.alloc(Cell::Saved(idx))?;
                            return Some(Control::Atom(c));
                        }
                    }
                    if (self.p.uses[rhs as usize] & (BVAR_MASK | HIGH_USE | OPEN_LEVELS)) == 0 {
                        if let Some(&cached) = self.s.closed.get(&rhs) {
                            return Some(Control::Atom(cached));
                        }
                        let t = self.alloc(Cell::Thunk(rhs, 0))?;
                        if self.s.closed.len() < MAX_CLOSED_CACHE {
                            self.s.closed.insert(rhs, t);
                        }
                        if nat_ret && !self.short_probe && self.p.lists.get(d.params).is_empty() {
                            self.push_frame(Need::Observe(name));
                        }
                        return Some(Control::Atom(t));
                    }
                }
                Some(Control::Code(rhs, 0))
            }
            DeclKind::Ctor(ci) => {
                if name == self.prim.succ && name != 0 && arity >= 1 && self.has_canonical_nat() {
                    if SYMBOLIC {
                        return None;
                    }
                    let raw_a = self.s.args.pop()?;
                    let a = self.deref(raw_a);
                    if (a & KIND) == NUM_TAG && (a & ID_MASK) < ID_MASK {
                        return Some(Control::Atom(a + 1));
                    }
                    if self.is_nat_whnf(a) {
                        let res = self.eval_nat_op(NatOp::Add, a, NUM_TAG | 1)?;
                        return Some(Control::Atom(res));
                    }
                    self.push_frame(Need::Succ);
                    return Some(Control::Atom(a));
                }
                let ctor = self.p.ctors[ci as usize];
                let need_arity = (ctor.params + ctor.fields) as usize;
                if arity < need_arity {
                    return None;
                }
                let drop_top = self.s.args.len() - ctor.params as usize;
                self.s.args.truncate(drop_top);
                match ctor.fields {
                    0 => {
                        if name > ID_MASK {
                            return None;
                        }
                        Some(Control::Atom(DATA0_TAG | name))
                    }
                    1 => {
                        let f0 = self.s.args.pop()?;
                        let data = self.alloc(Cell::Data1(name, f0))?;
                        Some(Control::Atom(data))
                    }
                    2 => {
                        let f0 = self.s.args.pop()?;
                        let f1 = self.s.args.pop()?;
                        let data = self.alloc(Cell::Data2(name, f0, f1))?;
                        Some(Control::Atom(data))
                    }
                    _ => {
                        let field_start = self.s.args.len() - ctor.fields as usize;
                        let fields =
                            Fields::append(&mut self.s.packed, &self.s.args[field_start..])?;
                        self.s.args.truncate(field_start);
                        let data = self.alloc(Cell::Data(name, fields))?;
                        Some(Control::Atom(data))
                    }
                }
            }
            DeclKind::Rec(ri) => {
                let rec = &self.p.recs[ri as usize];
                let pos = rec.major();
                if arity <= pos {
                    return None;
                }
                let major_idx = self.s.args.len() - 1 - pos;
                if !SYMBOLIC
                    && rec.k
                    && rec.rules.len() == 1
                    && rec.rules[0].ctor == self.prim.eq_refl
                    && self.prim.eq_refl != 0
                    && rec.params == 2
                    && rec.motives == 1
                    && rec.minors == 1
                    && rec.indices == 1
                {
                    let top = self.s.args.len();
                    let a = self.deref(self.s.args[top - 2]);
                    let minor = self.s.args[top - 4];
                    let b = self.deref(self.s.args[top - 5]);
                    self.s.args.truncate(top - 6);
                    if a == b && ((a & KIND) == NUM_TAG || (a & KIND) == DATA0_TAG) {
                        return Some(Control::Atom(minor));
                    }
                    self.s.args.push(minor);
                    self.s.args.push(b);
                    self.push_frame(Need::KLeft);
                    return Some(Control::Atom(a));
                }
                let major = self.deref(self.s.args[major_idx]);
                if self.is_rec_major_whnf(major) {
                    return self.reduce_rec(ri, major);
                }
                self.push_frame(Need::Rec(ri));
                Some(Control::Atom(major))
            }
            DeclKind::Quot(QuotKind::Ctor) => {
                if SYMBOLIC || arity < 3 {
                    return None;
                }
                let top = self.s.args.len();
                let val = self.s.args[top - 3];
                self.s.args.truncate(top - 3);
                let data = self.alloc(Cell::Quot(name, val))?;
                Some(Control::Atom(data))
            }
            DeclKind::Quot(qk @ (QuotKind::Lift | QuotKind::Ind)) => {
                if SYMBOLIC {
                    return None;
                }
                let pos = if qk == QuotKind::Lift { 5 } else { 4 };
                if arity <= pos {
                    return None;
                }
                let top = self.s.args.len();
                let f = self.s.args[top - 4];
                let q = self.deref(self.s.args[top - 1 - pos]);
                self.s.args.truncate(top - 1 - pos);
                if (q & KIND) == 0 && q != 0 {
                    if let Cell::Quot(_, inner) = self.s.cells[q as usize] {
                        self.s.args.push(inner);
                        return Some(Control::Atom(f));
                    }
                }
                self.s.args.push(f);
                self.push_frame(Need::Quot);
                Some(Control::Atom(q))
            }
            DeclKind::Ind(_) => {
                if SYMBOLIC {
                    return None;
                }
                if arity == 1 && self.p.lists.get(d.params).is_empty() {
                    let th = self.p.expr(d.ty);
                    if th.tag() == TAG_PI {
                        let dh = self.p.expr(th.a());
                        let ch = self.p.expr(th.b());
                        if dh.tag() == TAG_CONST
                            && dh.a() == self.prim.nat
                            && self.p.lists.get(dh.b()).is_empty()
                            && ch.tag() == TAG_SORT
                            && self.has_canonical_nat()
                        {
                            let arg = self.s.args.pop()?;
                            let fam = self.alloc(Cell::Family(name, arg))?;
                            return Some(Control::Atom(fam));
                        }
                    }
                }
                if arity == 0 && self.p.lists.get(d.params).is_empty() {
                    let tc = self.alloc(Cell::TypeConst(name))?;
                    return Some(Control::Atom(tc));
                }
                None
            }
            DeclKind::Thm(rhs) => {
                if SYMBOLIC {
                    return None;
                }
                Some(Control::Code(rhs, 0))
            }
            DeclKind::Axiom | DeclKind::Opaque(_) | DeclKind::Quot(QuotKind::Type) => None,
        }
    }

    #[inline(always)]
    fn make_thunk<const SYMBOLIC: bool>(&mut self, e: E, env: T) -> Option<T> {
        let node = self.p.expr(e);
        match node.tag() {
            TAG_NAT => match node.a() {
                NAT_INLINE_U32 => self.num(u64::from(node.b())),
                NAT_TABLE_U64 => self.num(self.p.nat64s[node.b() as usize]),
                NAT_COLD_BIG if !SYMBOLIC => self.bigint(self.p.big[node.b() as usize].clone()),
                _ => None,
            },
            TAG_STR if !SYMBOLIC => self.build_string_literal_cached(e, node.b()),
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
                if !SYMBOLIC && self.is_erased_const_expr(e, name) {
                    return Some(0);
                }
                if name > ID_MASK {
                    return None;
                }
                Some(SYM_TAG | name)
            }
            _ => {
                if !SYMBOLIC && node.tag() == TAG_APP && self.is_erased_src_expr(e) {
                    return Some(0);
                }
                let uses = self.p.uses[e as usize] & (BVAR_MASK | HIGH_USE);
                if uses == 0 {
                    if !SYMBOLIC && (self.p.uses[e as usize] & OPEN_LEVELS) == 0 {
                        if let Some(&cached) = self.s.closed.get(&e) {
                            return Some(cached);
                        }
                        let t = self.alloc(Cell::Thunk(e, 0))?;
                        if self.s.closed.len() < MAX_CLOSED_CACHE {
                            self.s.closed.insert(e, t);
                        }
                        return Some(t);
                    }
                    return self.alloc(Cell::Thunk(e, 0));
                }
                if !SYMBOLIC {
                    if self.cap_cooldown == 0 {
                        if (self.p.uses[e as usize] & (HIGH_USE | OPEN_LEVELS)) == 0
                            && uses.is_power_of_two()
                        {
                            return self.make_captured_thunk(e, env, uses);
                        }
                    } else {
                        self.cap_cooldown -= 1;
                    }
                }
                self.alloc(Cell::Thunk(e, env))
            }
        }
    }

    #[inline(always)]
    fn finish_cap_probe(&mut self) {
        if self.cap_probes >= self.cap_window {
            // Require >= 3.125% hit rate (`hits * 32 >= probes`) to remain active.
            if self.cap_hits.saturating_mul(32) < self.cap_probes {
                self.s.captured.clear();
                self.cap_cooldown = self.cap_backoff;
                self.cap_backoff = self.cap_backoff.saturating_mul(2).min(CAP_MAX_BACKOFF);
                self.cap_window = CAP_REPROBE_WINDOW;
            } else {
                self.cap_backoff = CAP_INITIAL_BACKOFF;
                self.cap_window = CAP_PROBE_WINDOW;
            }
            self.cap_probes = 0;
            self.cap_hits = 0;
        }
    }

    /// Out-of-line single-free-variable call-by-need thunk lookup/insertion with adaptive
    /// hit-rate gating so `drive()` stays L1 I-Cache tight and low-hit streaming workloads
    /// (e.g. BFS queues or scalar numeric loops) automatically gate off caching after a brief probe window.
    #[inline(never)]
    fn make_captured_thunk(&mut self, e: E, env: T, uses: u16) -> Option<T> {
        self.cap_probes += 1;
        let mut idx = uses.trailing_zeros();
        let mut cur = env;
        while idx > 0 {
            if cur == 0 || (cur & KIND) != 0 {
                self.finish_cap_probe();
                return self.alloc(Cell::Thunk(e, env));
            }
            let Cell::Slot(_, prev) = self.s.cells[cur as usize] else {
                self.finish_cap_probe();
                return self.alloc(Cell::Thunk(e, env));
            };
            cur = prev;
            idx -= 1;
        }
        if cur == 0 || (cur & KIND) != 0 {
            self.finish_cap_probe();
            return self.alloc(Cell::Thunk(e, env));
        }
        let Cell::Slot(val, _) = self.s.cells[cur as usize] else {
            self.finish_cap_probe();
            return self.alloc(Cell::Thunk(e, env));
        };
        let key = self.deref(val);
        if key == 0
            || (key & KIND) != 0
            || !matches!(
                self.s.cells[key as usize],
                Cell::Data1(..)
                    | Cell::Data2(..)
                    | Cell::Data(..)
                    | Cell::Quot(..)
                    | Cell::Lam(..)
                    | Cell::Big(..)
                    | Cell::Saved(..)
                    | Cell::Wide(..)
            )
        {
            self.finish_cap_probe();
            return self.alloc(Cell::Thunk(e, env));
        }

        if let Some(&cached) = self.s.captured.get(&(e, key)) {
            self.cap_hits += 1;
            if self.cap_probes >= self.cap_window {
                self.cap_probes = 0;
                self.cap_hits = 0;
                self.cap_backoff = CAP_INITIAL_BACKOFF;
                self.cap_window = CAP_PROBE_WINDOW;
            }
            return Some(cached);
        }

        let t = self.alloc(Cell::Thunk(e, env))?;
        if self.s.captured.len() < MAX_CAPTURED_CACHE {
            self.s.captured.insert((e, key), t);
        }
        self.finish_cap_probe();
        Some(t)
    }

    /// Copying garbage collector with uses-mask lexical environment trimming:
    /// evacuates only live cells reachable from `ctrl`, `args`, `frames`, `extra_roots`,
    /// `update`, and (on non-bigint GC) `closed`.
    #[cold]
    fn gc(&mut self, ctrl: Control) -> Option<Control> {
        self.sparse_factors.invalidate();
        let big_gc = self.big_bytes >= self.byte_target;
        let mut old_cells = std::mem::take(&mut self.s.cells);
        let old_packed = std::mem::take(&mut self.s.packed);
        let mut old_bigs = std::mem::take(&mut self.s.bigs);

        let mut new_cells = std::mem::take(&mut self.s.alt_cells);
        new_cells.clear();
        let cell_reserve = self
            .prev_live_cells
            .saturating_mul(2)
            .max(4_096)
            .min(self.threshold);
        if new_cells.capacity() < cell_reserve {
            new_cells.reserve(cell_reserve);
        }
        new_cells.push(Cell::Empty);
        let mut new_packed = std::mem::take(&mut self.s.alt_packed);
        new_packed.clear();
        let packed_cap_max = old_packed.len().max(1_024);
        let packed_reserve = self
            .prev_live_packed
            .saturating_mul(2)
            .max(1_024)
            .min(packed_cap_max);
        if new_packed.capacity() < packed_reserve {
            new_packed.reserve(packed_reserve);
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
            Control::Atom(t) => Control::Atom(gc.evacuate(t)?),
            Control::Code(e, env) => {
                let mask = refined_mask(self.p, &mut self.s.mask_cache, e, 16);
                let nenv = gc.copy_env(env, mask)?;
                Control::Code(e, nenv)
            }
        };
        for a in &mut self.s.args {
            *a = gc.evacuate(*a)?;
        }
        for r in &mut self.s.extra_roots {
            *r = gc.evacuate(*r)?;
        }
        self.update = gc.evacuate(self.update)?;
        for f in &mut self.s.frames {
            f.update = gc.evacuate(f.update)?;
            match &mut f.need {
                Need::Right(_, lhs) | Need::FieldLeft(lhs) | Need::KRight(lhs) => {
                    *lhs = gc.evacuate(*lhs)?;
                }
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
            self.s.captured.clear();
        } else {
            for t in self.s.closed.values_mut() {
                *t = gc.evacuate(*t)?;
            }
        }

        let mut scan = 1usize;
        gc.scan_from(&mut scan, self.p, &mut self.s.mask_cache)?;

        if !big_gc && !self.s.captured.is_empty() {
            let mut next_cap = std::mem::take(&mut self.s.alt_captured);
            next_cap.clear();
            for ((ce, ck), ct) in self.s.captured.drain() {
                let mut rk = ck;
                while (rk & KIND) == 0 && rk != 0 {
                    if let Cell::Alias(next) = gc.old_cells[rk as usize] {
                        rk = next;
                    } else {
                        break;
                    }
                }
                if rk == 0 || (rk & KIND) != 0 {
                    continue;
                }
                let Cell::Moved(nk) = gc.old_cells[rk as usize] else {
                    continue;
                };
                let nv = gc.evacuate(ct)?;
                next_cap.insert((ce, nk), nv);
            }
            std::mem::swap(&mut self.s.captured, &mut next_cap);
            self.s.alt_captured = next_cap;
            gc.scan_from(&mut scan, self.p, &mut self.s.mask_cache)?;
        }

        let live_cells = gc.new_cells.len();
        let live_packed = gc.new_packed.len();
        self.s.cells = gc.new_cells;
        self.s.packed = gc.new_packed;
        self.s.bigs = gc.new_bigs;
        self.big_bytes = gc.new_big_bytes;
        self.prev_live_cells = live_cells;
        self.prev_live_packed = live_packed;

        let max_alt_cells = live_cells.saturating_mul(4).clamp(65_536, 1 << 20);
        old_cells.clear();
        self.s.alt_cells = if old_cells.capacity() <= max_alt_cells {
            old_cells
        } else {
            Vec::new()
        };
        let max_alt_packed = live_packed.saturating_mul(4).clamp(16_384, 512_000);
        let mut old_packed = old_packed;
        old_packed.clear();
        self.s.alt_packed = if old_packed.capacity() <= max_alt_packed {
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
        let ramped = self.threshold.saturating_mul(2).min(RAMP_CELL_THRESHOLD);
        self.threshold = (used + used.min(MAX_GC_GROWTH_STEP)).max(ramped);
        self.byte_target = (self.big_bytes * 2).max(64 << 20);
        Some(new_ctrl)
    }

    fn extract_scalar(&self, t: T) -> Option<Scalar> {
        let t = self.deref(t);
        if let Some(k) = self.as_u64(t) {
            return Some(Scalar::Small(k));
        }
        let kind = t & KIND;
        if kind == DATA0_TAG {
            let n = t & ID_MASK;
            if n == 0 {
                return None;
            }
            if n == self.prim.yes && self.has_canonical_bool() {
                return Some(Scalar::Bool(true));
            }
            if n == self.prim.no && self.has_canonical_bool() {
                return Some(Scalar::Bool(false));
            }
            return None;
        }
        let b = self.operand(t)?.into_owned();
        if let Some(k) = b.to_u64() {
            Some(Scalar::Small(k))
        } else {
            Some(Scalar::Big(b))
        }
    }

    /// Structural disjointness probe inside one shared GC'd machine.
    ///
    /// Returns `DisjointStatus::Disjoint` ONLY when both terms reduce to provably unequal
    /// concrete `Nat`s, `Bool`s, or distinct constructors of a syntactically non-`Prop`
    /// inductive (`returns_type(fam.ty) == true`). Never claims disjointness on `0`/erased
    /// proofs, `Prop` inductives, `Quot.mk`, or lambdas.
    fn disjoint(&mut self, ta: T, tb: T, max_pairs: usize) -> DisjointStatus {
        self.s.extra_roots.clear();
        self.s.extra_roots.push(ta);
        self.s.extra_roots.push(tb);
        let mut saw_unknown = false;
        let mut pairs = 0usize;

        while self.s.extra_roots.len() >= 2 {
            if pairs >= max_pairs {
                return DisjointStatus::Unknown;
            }
            pairs += 1;
            let y = self.s.extra_roots.pop().unwrap();
            let x = self.s.extra_roots.pop().unwrap();
            let x = self.deref(x);
            let y = self.deref(y);
            if x == y {
                continue;
            }

            // Keep `y` GC-rooted across `drive(x)`.
            self.s.extra_roots.push(y);
            self.base = self.s.args.len();
            self.update = 0;
            let Some(vx) = self.drive::<false>(Control::Atom(x)) else {
                self.s.extra_roots.clear();
                return DisjointStatus::Unknown;
            };
            let y = self.s.extra_roots.pop().unwrap();

            // Keep `vx` GC-rooted across `drive(y)`.
            self.s.extra_roots.push(vx);
            self.base = self.s.args.len();
            self.update = 0;
            let Some(vy) = self.drive::<false>(Control::Atom(y)) else {
                self.s.extra_roots.clear();
                return DisjointStatus::Unknown;
            };
            let vx = self.s.extra_roots.pop().unwrap();

            let vx = self.deref(vx);
            let vy = self.deref(vy);
            if vx == vy {
                continue;
            }
            if vx == 0 || vy == 0 {
                saw_unknown = true;
                continue;
            }

            // 1. Concrete / symbolic `Nat` comparison.
            if let Some(eq) = self.nat_eq_opt(vx, vy) {
                if !eq {
                    self.s.extra_roots.clear();
                    return DisjointStatus::Disjoint;
                }
                continue;
            }

            // 2. Concrete `Bool` comparison (only when `Bool : Type 0` is canonical).
            if self.has_canonical_bool() {
                let bt = DATA0_TAG | self.prim.yes;
                let bf = DATA0_TAG | self.prim.no;
                if (vx == bt || vx == bf) && (vy == bt || vy == bf) {
                    if vx != vy {
                        self.s.extra_roots.clear();
                        return DisjointStatus::Disjoint;
                    }
                    continue;
                }
            }

            // 3. Constructor comparison on syntactically non-`Prop` inductives (`returns_type`).
            if let (Some((n1, f1)), Some((n2, f2))) = (self.ctor_head(vx), self.ctor_head(vy)) {
                if let (Some(c1), Some(c2)) = (self.p.ctor(n1), self.p.ctor(n2)) {
                    if c1.induct == c2.induct
                        && self
                            .p
                            .get(c1.induct)
                            .is_some_and(|fam| self.p.returns_type(fam.ty))
                    {
                        if n1 != n2 {
                            self.s.extra_roots.clear();
                            return DisjointStatus::Disjoint;
                        }
                        match (f1, f2) {
                            (RecFields::Empty, RecFields::Empty) => continue,
                            (RecFields::One(a0), RecFields::One(b0)) => {
                                if a0 != b0 {
                                    self.s.extra_roots.push(a0);
                                    self.s.extra_roots.push(b0);
                                }
                                continue;
                            }
                            (RecFields::Two(a0, a1), RecFields::Two(b0, b1)) => {
                                // Push field 1 first so field 0 (`head`) stays on top and is checked first.
                                if a1 != b1 {
                                    self.s.extra_roots.push(a1);
                                    self.s.extra_roots.push(b1);
                                }
                                if a0 != b0 {
                                    self.s.extra_roots.push(a0);
                                    self.s.extra_roots.push(b0);
                                }
                                continue;
                            }
                            (RecFields::Packed(f1), RecFields::Packed(f2)) if f1.len == f2.len => {
                                // `Fields` are stored in reversed stack order (`f[len-1]` is field 0).
                                // Pushing `i = 0..len` leaves field 0 on top of `extra_roots` so it is
                                // checked first (e.g., `List.cons.head` before `List.cons.tail`).
                                let len = f1.len as usize;
                                let s1 = f1.start as usize;
                                let s2 = f2.start as usize;
                                for i in 0..len {
                                    let a_i = self.s.packed[s1 + i];
                                    let b_i = self.s.packed[s2 + i];
                                    if a_i != b_i {
                                        self.s.extra_roots.push(a_i);
                                        self.s.extra_roots.push(b_i);
                                    }
                                }
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
            }

            saw_unknown = true;
        }

        self.s.extra_roots.clear();
        if saw_unknown {
            DisjointStatus::Unknown
        } else {
            DisjointStatus::Equal
        }
    }
}

#[inline]
fn is_registered(p: &ProgramView<'_>, limit: u32, name: Name) -> Option<u32> {
    if name == 0 {
        return None;
    }
    let &ix = p.by_name.get(name as usize)?;
    (ix < limit).then_some(ix)
}

// ============================================================================
// Check Entry Points (`compute` & `separated`)
// ============================================================================

impl Check<'_> {
    #[inline]
    fn has_canonical_string_for_compute(&mut self) -> bool {
        if self.limit > self.string_expand_valid_after {
            return true;
        }
        let s = self.prim.string;
        let of_list = self.prim.string_of_list;
        if s == 0 || of_list == 0 {
            return false;
        }
        let Some(&ix) = self.p.by_name.get(s as usize) else {
            return false;
        };
        let Some(&of_list_ix) = self.p.by_name.get(of_list as usize) else {
            return false;
        };
        if ix >= self.limit || of_list_ix >= self.limit {
            return false;
        }
        self.validate_string_expansion().is_ok()
    }

    /// Attempt to evaluate a closed (or short-probed numeric) `Val` to a concrete
    /// scalar (`Nat` literal or `Bool` constructor). Returns `Ok(None)` if stuck or unsupported.
    pub(crate) fn compute(&mut self, root: V) -> R<Option<V>> {
        if self.transparency != crate::TransparencyMode::All {
            return Ok(None);
        }
        let short_probe = self.top(root) != 0;
        let string_canonical = self.has_canonical_string_for_compute();
        let mut scratch = self.compute.take().unwrap_or_default();
        let scalar_opt = {
            let mut machine = Machine::new(
                self.p,
                &self.prim,
                self.naturals,
                self.limit,
                &mut scratch,
                short_probe,
            );
            machine.string_canonical = string_canonical;
            // Only full, closed scalar evaluation needs long constructor chains.
            // Short probes and disjointness keep their original depth bound.
            let depth_limit = if short_probe {
                256
            } else {
                super::MAX_SEMANTIC_DEPTH as usize
            };
            machine
                .translate_bounded(self, root, None, depth_limit)
                .and_then(|entry| machine.drive::<false>(Control::Atom(entry)))
                .and_then(|final_t| machine.extract_scalar(final_t))
        };
        scratch.reset_and_shrink();
        self.compute = Some(scratch);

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

    /// Collect all distinct `Val::Local`s reachable anywhere in `(a, b)`.
    /// Returns `Some(locals)` (`(local_v, is_bool)`) ONLY if EVERY reachable `Val::Local`
    /// has closed registered type `Nat` or `Bool` (zero dependent hypotheses, <= 8 locals,
    /// <= 4096 DAG nodes). Otherwise returns `None`.
    fn collect_closed_scalar_locals(&self, a: V, b: V) -> Option<Vec<(V, bool)>> {
        let nat_ok = self.prim.nat_canonical
            && is_registered(self.p, self.limit, self.prim.nat).is_some()
            && is_registered(self.p, self.limit, self.prim.zero).is_some()
            && is_registered(self.p, self.limit, self.prim.succ).is_some();
        let bool_ok = self.prim.bool_canonical
            && is_registered(self.p, self.limit, self.prim.bool_ty).is_some()
            && is_registered(self.p, self.limit, self.prim.yes).is_some()
            && is_registered(self.p, self.limit, self.prim.no).is_some();

        let mut seen: Set<V> = Set::default();
        let mut todo: Vec<V> = vec![a, b];
        let mut locals: Vec<(V, bool)> = Vec::new();

        while let Some(v) = todo.pop() {
            if !seen.insert(v) {
                continue;
            }
            if seen.len() > 4_096 {
                return None;
            }
            match self.node(v) {
                Val::Local(_, ty) => {
                    let is_bool = match self.node(ty) {
                        Val::Const(n, 0) if nat_ok && n == self.prim.nat => false,
                        Val::Const(n, 0) if bool_ok && n == self.prim.bool_ty => true,
                        Val::Sort(_)
                        | Val::Local(..)
                        | Val::Const(..)
                        | Val::App(..)
                        | Val::Pi(..)
                        | Val::Lam(..)
                        | Val::Let(..)
                        | Val::Proj(..)
                        | Val::Small(_)
                        | Val::Big(_)
                        | Val::Str(_) => return None,
                    };
                    if !locals.iter().any(|&(lv, _)| lv == v) {
                        if locals.len() >= 8 {
                            return None;
                        }
                        locals.push((v, is_bool));
                    }
                }
                Val::App(f, ..) => {
                    todo.push(f);
                    todo.extend_from_slice(self.slice(v));
                }
                Val::Proj(_, _, x) => todo.push(x),
                Val::Let(d, x, body) => {
                    todo.push(d);
                    todo.push(x);
                    todo.push(body);
                }
                Val::Lam(d, s) | Val::Pi(d, s) => {
                    if (s.0 & ABS) != 0 {
                        return None;
                    }
                    todo.push(d);
                    let mut env = s.1;
                    while self.h.env[env as usize].slot != 0 {
                        let row = self.h.env[env as usize];
                        if row.slot != 1 {
                            todo.push(row.slot);
                        }
                        env = row.parent();
                    }
                }
                Val::Str(_) | Val::Sort(_) | Val::Const(..) | Val::Small(_) | Val::Big(_) => {}
            }
        }
        Some(locals)
    }

    /// Sound structural & scalar-substitution separator in one shared GC'd machine.
    ///
    /// Returns `true` ONLY when `a` and `b` are mathematically guaranteed NOT definitionally
    /// equal in Lean 4:
    /// - For closed terms (`top(a) == 0 && top(b) == 0`): evaluates both in one shared machine
    ///   (sharing all closed subterms/definitions) and recursively compares `Nat`, `Bool`, and
    ///   non-`Prop` (`returns_type == true`) constructors until finding a witness mismatch.
    /// - For open terms whose EVERY free `Val::Local` has closed type `Nat` or `Bool`:
    ///   tests up to 2 concrete closed substitutions (small distinct values, then high-bit
    ///   symbolic `Power(65536 + i)` if Probe 1 evaluates equal), sound by CIC substitution
    ///   congruence.
    pub(crate) fn separated(&mut self, a: V, b: V) -> bool {
        if self.transparency != crate::TransparencyMode::All {
            return false;
        }
        let is_closed = self.top(a) == 0 && self.top(b) == 0;
        let string_canonical = self.has_canonical_string_for_compute();
        let mut scratch = self.compute.take().unwrap_or_default();
        let separated = if is_closed {
            let mut m = Machine::new(
                self.p,
                &self.prim,
                self.naturals,
                self.limit,
                &mut scratch,
                false,
            );
            m.string_canonical = string_canonical;
            m.fuel = 12_000_000;
            if let (Some(ta), Some(tb)) = (
                m.translate_val(self, a, None),
                m.translate_val(self, b, None),
            ) {
                m.disjoint(ta, tb, 8_192) == DisjointStatus::Disjoint
            } else {
                false
            }
        } else if let Some(locals) = self.collect_closed_scalar_locals(a, b) {
            if locals.is_empty() {
                false
            } else {
                // Probe 1: small distinct closed values (`Nat`: 0, 1, 2, ...; `Bool`: false, true, ...).
                let status1 = {
                    let mut m = Machine::new(
                        self.p,
                        &self.prim,
                        self.naturals,
                        self.limit,
                        &mut scratch,
                        false,
                    );
                    m.string_canonical = string_canonical;
                    m.fuel = 30_000_000;
                    let mut subst: Vec<(V, T)> = Vec::with_capacity(locals.len());
                    let mut nat_idx = 0u64;
                    let mut bool_idx = 0usize;
                    let mut ok = true;
                    for &(lv, is_bool) in &locals {
                        let tv = if is_bool {
                            let val = (bool_idx & 1) != 0;
                            bool_idx += 1;
                            m.boolean(val)
                        } else {
                            let val = nat_idx;
                            nat_idx += 1;
                            m.num(val)
                        };
                        if let Some(t) = tv {
                            subst.push((lv, t));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        if let (Some(ta), Some(tb)) = (
                            m.translate_val(self, a, Some(&subst)),
                            m.translate_val(self, b, Some(&subst)),
                        ) {
                            m.disjoint(ta, tb, 4_096)
                        } else {
                            DisjointStatus::Unknown
                        }
                    } else {
                        DisjointStatus::Unknown
                    }
                };
                if status1 == DisjointStatus::Disjoint {
                    true
                } else if status1 == DisjointStatus::Equal
                    && locals.iter().any(|&(_, is_bool)| !is_bool)
                {
                    // Probe 2: high-bit symbolic `Power(65536 + i)` (O(1) arithmetic, zero BigUint
                    // allocation, O(1) bailout on `Nat.rec`) to refute finite bit-width truncations.
                    let n_nat = locals.iter().filter(|&&(_, is_bool)| !is_bool).count();
                    let mut m = Machine::new(
                        self.p,
                        &self.prim,
                        self.naturals,
                        self.limit,
                        &mut scratch,
                        false,
                    );
                    m.string_canonical = string_canonical;
                    m.fuel = 30_000_000;
                    let mut subst: Vec<(V, T)> = Vec::with_capacity(locals.len());
                    let mut nat_idx = 0u32;
                    let mut bool_idx = 0usize;
                    let mut ok = true;
                    for &(lv, is_bool) in &locals {
                        let tv = if is_bool {
                            let val = (bool_idx & 1) == 0;
                            bool_idx += 1;
                            m.boolean(val)
                        } else {
                            let tv = if n_nat >= 2 && nat_idx == 0 {
                                m.num(0)
                            } else {
                                m.alloc(Cell::Power(65_536 + nat_idx))
                            };
                            nat_idx += 1;
                            tv
                        };
                        if let Some(t) = tv {
                            subst.push((lv, t));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        if let (Some(ta), Some(tb)) = (
                            m.translate_val(self, a, Some(&subst)),
                            m.translate_val(self, b, Some(&subst)),
                        ) {
                            m.disjoint(ta, tb, 4_096) == DisjointStatus::Disjoint
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        } else {
            false
        };
        scratch.reset_and_shrink();
        self.compute = Some(scratch);
        separated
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

    #[test]
    fn op_bits_power_ones_and_shr_semantics() {
        use crate::types::{
            ConstructorInfo, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo, RecursorRule,
        };
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nbool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let ntrue = a.intern_name_str(nbool, "true");
        let nfalse = a.intern_name_str(nbool, "false");
        let nbrec = a.intern_name_str(nbool, "rec");
        let bty = a.intern_const(nbool, &[]);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nbool,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nbool]),
                ctors: Box::new([nfalse, ntrue]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nfalse,
                    level_params: Box::new([]),
                    ty: bty,
                    indep_ind: nbool,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: ntrue,
                    level_params: Box::new([]),
                    ty: bty,
                    indep_ind: nbool,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nbrec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([nbool]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([
                    RecursorRule {
                        ctor: nfalse,
                        nfields: 0,
                        rhs: bty,
                    },
                    RecursorRule {
                        ctor: ntrue,
                        nfields: 0,
                        rhs: bty,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );

        let p65536 = m.alloc(Cell::Power(65_536)).unwrap();
        let ten = m.num(10).unwrap();
        let mask1023 = m.num(1023).unwrap();
        let zero = m.num(0).unwrap();

        let shifted = m.eval_nat_op(NatOp::Shr, p65536, ten).unwrap();
        assert!(matches!(m.s.cells[shifted as usize], Cell::Power(65_526)));
        let low = m.eval_nat_op(NatOp::And, shifted, mask1023).unwrap();
        assert_eq!(m.as_u64(low), Some(0));
        let eq0 = m.eval_nat_op(NatOp::Beq, zero, p65536).unwrap();
        assert_eq!(eq0, DATA0_TAG | prim.no);
        let le0 = m.eval_nat_op(NatOp::Ble, zero, p65536).unwrap();
        assert_eq!(le0, DATA0_TAG | prim.yes);
        let p100 = m.alloc(Cell::Power(100)).unwrap();
        let one = m.num(1).unwrap();
        let ones100 = m.eval_nat_op(NatOp::Sub, p100, one).unwrap();
        assert!(matches!(m.s.cells[ones100 as usize], Cell::Ones(100)));
    }

    #[test]
    fn disjoint_never_separates_prop_inductive_ctors_and_separates_type_ctors() {
        use crate::types::{
            ConstructorInfo, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo, RecursorRule,
        };
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);

        // 1. A `Prop`-valued 2-constructor inductive (proof-irrelevant: c1 == c2 in Lean 4!).
        let np = a.intern_name_str(NameId::ANONYMOUS, "MyPropOr");
        let np1 = a.intern_name_str(np, "inl");
        let np2 = a.intern_name_str(np, "inr");
        let nprec = a.intern_name_str(np, "rec");
        let pty = a.intern_const(np, &[]);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: np,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([np]),
                ctors: Box::new([np1, np2]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: np1,
                    level_params: Box::new([]),
                    ty: pty,
                    indep_ind: np,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: np2,
                    level_params: Box::new([]),
                    ty: pty,
                    indep_ind: np,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nprec,
                level_params: Box::new([]),
                ty: prop,
                all: Box::new([np]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([
                    RecursorRule {
                        ctor: np1,
                        nfields: 0,
                        rhs: pty,
                    },
                    RecursorRule {
                        ctor: np2,
                        nfields: 0,
                        rhs: pty,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 2. A `Type`-valued 2-constructor inductive (`returns_type == true`: c1 != c2!).
        let nt = a.intern_name_str(NameId::ANONYMOUS, "MyTypeSum");
        let nt1 = a.intern_name_str(nt, "left");
        let nt2 = a.intern_name_str(nt, "right");
        let ntrec = a.intern_name_str(nt, "rec");
        let tty = a.intern_const(nt, &[]);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nt,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nt]),
                ctors: Box::new([nt1, nt2]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nt1,
                    level_params: Box::new([]),
                    ty: tty,
                    indep_ind: nt,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: nt2,
                    level_params: Box::new([]),
                    ty: tty,
                    indep_ind: nt,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: ntrec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([nt]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([
                    RecursorRule {
                        ctor: nt1,
                        nfields: 0,
                        rhs: tty,
                    },
                    RecursorRule {
                        ctor: nt2,
                        nfields: 0,
                        rhs: tty,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        let p1 = c.v(Val::Const(np1.0, 0));
        let p2 = c.v(Val::Const(np2.0, 0));
        assert!(
            !c.separated(p1, p2),
            "Prop-valued inductive constructors must NEVER be declared disjoint (proof irrelevance!)"
        );

        let t1 = c.v(Val::Const(nt1.0, 0));
        let t2 = c.v(Val::Const(nt2.0, 0));
        assert!(
            c.separated(t1, t2),
            "Distinct constructors of a Type-valued inductive must be separated"
        );
        assert!(!c.separated(t1, t1));
    }

    #[test]
    fn forged_ite_follows_definition_without_shortcut() {
        use crate::types::{
            BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
            NameId, RecursorInfo, RecursorRule, ReducibilityHints,
        };
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);

        let nbool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let nfalse = a.intern_name_str(nbool, "false");
        let ntrue = a.intern_name_str(nbool, "true");
        let nbrec = a.intern_name_str(nbool, "rec");
        let bty = a.intern_const(nbool, &[]);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nbool,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nbool]),
                ctors: Box::new([nfalse, ntrue]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nfalse,
                    level_params: Box::new([]),
                    ty: bty,
                    indep_ind: nbool,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: ntrue,
                    level_params: Box::new([]),
                    ty: bty,
                    indep_ind: nbool,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nbrec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([nbool]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([
                    RecursorRule {
                        ctor: nfalse,
                        nfields: 0,
                        rhs: bty,
                    },
                    RecursorRule {
                        ctor: ntrue,
                        nfields: 0,
                        rhs: bty,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        let ndec = a.intern_name_str(NameId::ANONYMOUS, "Decidable");
        let ndec_intro = a.intern_name_str(ndec, "intro");
        let ndec_rec = a.intern_name_str(ndec, "rec");
        let dec_ty = a.intern_forall(nx, prop, type0, BinderInfo::Default);
        let dec_c = a.intern_const(ndec, &[]);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: ndec,
                level_params: Box::new([]),
                ty: dec_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([ndec]),
                ctors: Box::new([ndec_intro]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ndec_intro,
                level_params: Box::new([]),
                ty: dec_ty,
                indep_ind: ndec,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ndec_rec,
                level_params: Box::new([]),
                ty: dec_ty,
                all: Box::new([ndec]),
                num_params: 1,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([RecursorRule {
                    ctor: ndec_intro,
                    nfields: 2,
                    rhs: dec_c,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // Forged `ite` that ALWAYS returns the `else` branch `#0` regardless of condition!
        let nite = a.intern_name_str(NameId::ANONYMOUS, "ite");
        let mut forged = b0;
        for _ in 0..5 {
            forged = a.intern_lam(nx, type0, forged, BinderInfo::Default);
        }
        a.push_decl(Decl::Definition {
            name: nite,
            level_params: Box::new([]),
            ty: type0,
            val: forged,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nite]),
        });
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        let dec_fields = Fields::append(&mut m.s.packed, &[0, DATA0_TAG | ntrue.0]).unwrap();
        let dec_val = m.alloc(Cell::Data(ndec_intro.0, dec_fields)).unwrap();
        // `ite α c (Decidable.intro Bool.true _) Bool.true Bool.false` must follow the forged
        // definition (`#0` = `Bool.false`), never shortcut to `Bool.true`.
        let mut app = m.alloc(Cell::App(SYM_TAG | nite.0, 0)).unwrap();
        app = m.alloc(Cell::App(app, 0)).unwrap();
        app = m.alloc(Cell::App(app, dec_val)).unwrap();
        app = m.alloc(Cell::App(app, DATA0_TAG | ntrue.0)).unwrap();
        app = m.alloc(Cell::App(app, DATA0_TAG | nfalse.0)).unwrap();
        let res = m
            .drive::<false>(Control::Atom(app))
            .and_then(|v| m.extract_scalar(v));
        assert!(
            matches!(res, Some(Scalar::Bool(false))),
            "forged ite definition must evaluate to else branch without shortcut"
        );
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
            m.drive::<false>(Control::Atom(app))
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
        assert!(
            quot_erased.is_none(),
            "Quot.mk with erased payload 0 must never K-reduce"
        );

        // 4. Monomorphic 0-arg Ind: Nat == Nat succeeds; Nat == Bool & polymorphic Phantom MUST abort.
        let nat_eq_nat = run_eq_rec(&|_| (SYM_TAG | nat_n.0, SYM_TAG | nat_n.0), false);
        assert!(matches!(nat_eq_nat, Some(Scalar::Bool(true))));

        let nat_eq_bool = run_eq_rec(&|_| (SYM_TAG | nat_n.0, SYM_TAG | bool_n.0), false);
        assert!(
            nat_eq_bool.is_none(),
            "Nat and Bool must never equate in compute"
        );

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
    fn deep_translation_preserves_app_order_sharing_and_probe_limit() {
        let arena = GlobalArena::new();
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut c = Check::new(&view, prim.clone(), &nats);
        let f = c.v(Val::Small(17));
        let x = c.v(Val::Small(3));
        let mut root = x;
        for _ in 0..4096 {
            root = c.apps(f, &[x, root]);
        }
        let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
        assert!(m.translate_val(&c, root, None).is_none());
        assert!(!m.s.val_memo.contains_key(&root));
        let mut t = m.translate_bounded(&c, root, None, 8192).unwrap();
        let cells = m.s.cells.len();
        assert_eq!(m.translate_bounded(&c, root, None, 8192), Some(t));
        assert_eq!(cells, m.s.cells.len());
        for _ in 0..4096 {
            let Cell::App(left, tail) = m.s.cells[t as usize] else {
                panic!()
            };
            let Cell::App(head, arg) = m.s.cells[left as usize] else {
                panic!()
            };
            assert_eq!((head, arg), (NUM_TAG | 17, NUM_TAG | 3));
            t = tail;
        }
        assert_eq!(t, NUM_TAG | 3);
    }

    #[test]
    fn translate_nested_closures_keeps_padding_and_environment_order() {
        let arena = GlobalArena::new();
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut c = Check::new(&view, prim.clone(), &nats);
        let x = c.v(Val::Small(9));
        let env = c.push(0, x);
        let inner = c.v(Val::Lam(1, crate::Scope(0, env)));
        let padded = c.push(env, 1);
        let outer = c.push(padded, inner);
        let root = c.v(Val::Lam(1, crate::Scope(0, outer)));
        let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
        let t = m.translate_val(&c, root, None).unwrap();
        let Cell::Lam(_, a) = m.s.cells[t as usize] else {
            panic!()
        };
        let Cell::Slot(child, b) = m.s.cells[a as usize] else {
            panic!()
        };
        let Cell::Slot(0, d) = m.s.cells[b as usize] else {
            panic!()
        };
        let Cell::Lam(_, e) = m.s.cells[child as usize] else {
            panic!()
        };
        for i in [d, e] {
            assert!(matches!(m.s.cells[i as usize], Cell::Slot(v, 0) if v == NUM_TAG | 9));
        }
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
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        let mut lhs = m.num(1).unwrap();
        let mut rhs = m.num(1).unwrap();
        for _ in 0..6000 {
            lhs = m.alloc(Cell::Quot(quot_mk_n.0, lhs)).unwrap();
            rhs = m.alloc(Cell::Quot(quot_mk_n.0, rhs)).unwrap();
        }
        assert!(
            !m.same_endpoint(lhs, rhs),
            "exceeding MAX_PAIRS must cleanly return false without overflowing OS stack"
        );
    }

    #[test]
    fn captured_cache_num_and_data0_probes_trigger_cooldown() {
        let mut a = GlobalArena::new();
        let b0 = a.intern_bvar(0);
        let e = a.intern_app(b0, b0);
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);

        for i in 0..CAP_PROBE_WINDOW {
            let num_t = m.num(u64::from(i)).unwrap();
            let env = m.alloc(Cell::Slot(num_t, 0)).unwrap();
            let _ = m.make_thunk::<false>(e.0, env).unwrap();
        }
        assert_eq!(
            m.cap_cooldown, CAP_INITIAL_BACKOFF,
            "non-cacheable NUM_TAG single-var thunks must count toward probe window and enter cooldown"
        );
    }

    #[test]
    fn inline_data1_data2_quot_survive_gc_project_rec_and_disjoint() {
        let fx = build_k_compute_arena();
        let a = fx.arena;
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );

        let n1 = m.num(11).unwrap();
        let n2 = m.num(22).unwrap();
        let d2 = m.alloc(Cell::Data2(fx.fin_mk.0, n1, n2)).unwrap();
        let q = m.alloc(Cell::Quot(fx.quot_mk.0, d2)).unwrap();
        assert_eq!(m.project_data_field(d2, 0), Some(n1));
        assert_eq!(m.project_data_field(d2, 1), Some(n2));
        assert_eq!(m.project_data_field(d2, 2), None);
        assert!(
            m.s.packed.is_empty(),
            "Data2 and Quot must not allocate in packed"
        );

        // Run GC with `q` as sole root and verify fields are evacuated accurately.
        let Control::Atom(q_gc) = m.gc(Control::Atom(q)).unwrap() else {
            panic!("expected Atom after GC");
        };
        let Cell::Quot(qn, d2_gc) = m.s.cells[q_gc as usize] else {
            panic!("expected Cell::Quot after GC");
        };
        assert_eq!(qn, fx.quot_mk.0);
        assert_eq!(m.project_data_field(d2_gc, 0), Some(n1));
        assert_eq!(m.project_data_field(d2_gc, 1), Some(n2));

        // Quot.mk must NEVER be treated as disjoint by `disjoint()` (quotient soundness).
        let q_a = m.alloc(Cell::Quot(fx.quot_mk.0, n1)).unwrap();
        let q_b = m.alloc(Cell::Quot(fx.quot_mk.0, n2)).unwrap();
        assert_eq!(
            m.disjoint(q_a, q_b, 64),
            DisjointStatus::Unknown,
            "Cell::Quot must never claim disjointness"
        );
    }

    #[test]
    fn resolve_binary_does_not_poison_after_many_non_def_heads() {
        let fx = build_k_compute_arena();
        let mut a = fx.arena;
        let nat_e = a.intern_const(fx.nat, &[]);
        let add_e = a.intern_const(fx.nat_add, &[]);
        // Build a simple `Def` wrapper `myAdd := fun x y => Nat.add x y` and 600 non-Def
        // `App(Fin.mk, k)` heads that would previously poison the 512-entry HashMap.
        let my_add_n = a.intern_name_str(crate::types::NameId::ANONYMOUS, "myAdd");
        let b1 = a.intern_bvar(1);
        let b0 = a.intern_bvar(0);
        let body_app1 = a.intern_app(add_e, b1);
        let body_app2 = a.intern_app(body_app1, b0);
        let lam_y = a.intern_lam(
            crate::types::NameId::ANONYMOUS,
            nat_e,
            body_app2,
            crate::types::BinderInfo::Default,
        );
        let lam_x = a.intern_lam(
            crate::types::NameId::ANONYMOUS,
            nat_e,
            lam_y,
            crate::types::BinderInfo::Default,
        );
        let ty1 = a.intern_forall(
            crate::types::NameId::ANONYMOUS,
            nat_e,
            nat_e,
            crate::types::BinderInfo::Default,
        );
        let ty2 = a.intern_forall(
            crate::types::NameId::ANONYMOUS,
            nat_e,
            ty1,
            crate::types::BinderInfo::Default,
        );
        a.push_decl(crate::types::Decl::Definition {
            name: my_add_n,
            level_params: Box::new([]),
            ty: ty2,
            val: lam_x,
            hints: crate::types::ReducibilityHints::Regular(1),
            safety: crate::types::DefinitionSafety::Safe,
            all: Box::new([my_add_n]),
        });
        let fin_mk_e = a.intern_const(fx.fin_mk, &[]);
        let mut dummy_heads = Vec::new();
        for k in 0..600u64 {
            let lit = a.intern_nat_u64(k);
            dummy_heads.push(a.intern_app(fin_mk_e, lit));
        }
        let my_add_e = a.intern_const(my_add_n, &[]);
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );

        for &h in &dummy_heads {
            assert_eq!(m.lookup_binary(h.0), None);
        }
        assert_eq!(
            m.lookup_binary(my_add_e.0),
            Some(NatOp::Add),
            "600+ non-Def heads must not poison resolve_binary for subsequent Def wrappers"
        );
        // Re-probing all 600 non-Def heads must also not evict the positive `myAdd` entry.
        for &h in &dummy_heads {
            assert_eq!(m.lookup_binary(h.0), None);
        }
        let slot = (my_add_e.0.wrapping_mul(0x9e37_79b1) >> 22) as usize;
        assert_eq!(
            decode_binop_tag(m.s.prims.binary_ops[slot].2),
            Some(Some(NatOp::Add)),
            "negative entries must never evict a positive NatOp slot"
        );
    }

    #[test]
    fn primitives_nat_op_bloom_inline_and_overflow() {
        let fx = build_k_compute_arena();
        let a = fx.arena;
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let mut prim = Primitives::new(&view);
        assert_eq!(prim.nat_op(fx.nat_add.0), Some(NatOp::Add));
        assert_eq!(prim.nat_op(fx.fin_mk.0), None);

        prim.clear_ops();
        assert_eq!(prim.nat_op(fx.nat_add.0), None);
        for i in 1..=20u32 {
            prim.insert_op(100 + i, if i % 2 == 0 { NatOp::Mul } else { NatOp::Add });
        }
        for i in 1..=20u32 {
            assert_eq!(
                prim.nat_op(100 + i),
                Some(if i % 2 == 0 { NatOp::Mul } else { NatOp::Add })
            );
        }
        assert_eq!(prim.nat_op(99), None);
        assert_eq!(prim.nat_op(121), None);
    }

    #[test]
    fn reduce_rec_simple_minor_fast_path_handles_data2_and_over_application() {
        let fx = build_k_compute_arena();
        let mut a = fx.arena;
        // Build `Pair : Type -> Type -> Type` with 2-field ctor `Pair.mk` and recursor `Pair.rec`
        // whose single rule is `simple_minor`: `λ α β motive minor f0 f1 => minor f0 f1`.
        let l1 = a.intern_level(crate::types::LevelNode::Succ(crate::types::LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let pair_n = a.intern_name_str(crate::types::NameId::ANONYMOUS, "Pair");
        let pair_mk_n = a.intern_name_str(pair_n, "mk");
        let pair_rec_n = a.intern_name_str(pair_n, "rec");
        let pair_ty_inner = a.intern_forall(
            crate::types::NameId::ANONYMOUS,
            type0,
            type0,
            crate::types::BinderInfo::Default,
        );
        let pair_ty = a.intern_forall(
            crate::types::NameId::ANONYMOUS,
            type0,
            pair_ty_inner,
            crate::types::BinderInfo::Default,
        );
        let pair_e = a.intern_const(pair_n, &[]);
        let pair_a = a.intern_app(pair_e, b3);
        let pair_ab = a.intern_app(pair_a, b2);
        let mk_ty_3 = a.intern_forall(
            crate::types::NameId::ANONYMOUS,
            b1,
            pair_ab,
            crate::types::BinderInfo::Default,
        );
        let mk_ty_2 = a.intern_forall(
            crate::types::NameId::ANONYMOUS,
            b1,
            mk_ty_3,
            crate::types::BinderInfo::Default,
        );
        let mk_ty_1 = a.intern_forall(
            crate::types::NameId::ANONYMOUS,
            type0,
            mk_ty_2,
            crate::types::BinderInfo::Default,
        );
        let mk_ty = a.intern_forall(
            crate::types::NameId::ANONYMOUS,
            type0,
            mk_ty_1,
            crate::types::BinderInfo::Default,
        );
        // `rhs = λ α β motive minor f0 f1 => minor f0 f1` (4 prefix lams + 2 field lams -> bvar(2) bvar(1) bvar(0))
        let rhs_app1 = a.intern_app(b2, b1);
        let mut rhs = a.intern_app(rhs_app1, b0);
        for _ in 0..6 {
            rhs = a.intern_lam(
                crate::types::NameId::ANONYMOUS,
                type0,
                rhs,
                crate::types::BinderInfo::Default,
            );
        }
        let _ = b4;
        a.push_inductive_block(
            vec![crate::types::InductiveInfo {
                name: pair_n,
                level_params: Box::new([]),
                ty: pair_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([pair_n]),
                ctors: Box::new([pair_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![crate::types::ConstructorInfo {
                name: pair_mk_n,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: pair_n,
                cidx: 0,
                num_params: 2,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![crate::types::RecursorInfo {
                name: pair_rec_n,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([pair_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([crate::types::RecursorRule {
                    ctor: pair_mk_n,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );

        // Verify `simple_minor` was detected (`m = 3` for `minor` after α, β, motive).
        let rec_ix = view.by_name[pair_rec_n.0 as usize];
        let DeclKind::Rec(ri) = view.decls[rec_ix as usize].kind else {
            panic!("expected Rec");
        };
        assert_eq!(view.recs[ri as usize].rules[0].simple_minor, 3);

        // Evaluate `Pair.rec Nat Nat _ Nat.add (Pair.mk Nat Nat 17 25)` -> `42` without touching `packed`.
        let nat_sym = SYM_TAG | fx.nat.0;
        let n17 = m.num(17).unwrap();
        let n25 = m.num(25).unwrap();
        let mut major = m.alloc(Cell::App(SYM_TAG | pair_mk_n.0, nat_sym)).unwrap();
        major = m.alloc(Cell::App(major, nat_sym)).unwrap();
        major = m.alloc(Cell::App(major, n17)).unwrap();
        major = m.alloc(Cell::App(major, n25)).unwrap();

        let mut app = m.alloc(Cell::App(SYM_TAG | pair_rec_n.0, nat_sym)).unwrap();
        app = m.alloc(Cell::App(app, nat_sym)).unwrap();
        app = m.alloc(Cell::App(app, 0)).unwrap();
        app = m.alloc(Cell::App(app, SYM_TAG | fx.nat_add.0)).unwrap();
        app = m.alloc(Cell::App(app, major)).unwrap();

        let res = m
            .drive::<false>(Control::Atom(app))
            .and_then(|v| m.extract_scalar(v));
        assert!(matches!(res, Some(Scalar::Small(42))));
        assert!(
            m.s.packed.is_empty(),
            "Pair.mk (2 fields) + Pair.rec simple_minor must allocate zero packed slots"
        );
    }

    #[test]
    fn captured_single_var_cache_shares_thunk_and_weakly_retains_across_gc() {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(crate::types::LevelNode::Succ(crate::types::LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let b0 = a.intern_bvar(0);
        // Single-free-var expression `e = App(b0, b0)` (`uses == 1`, no `OPEN_LEVELS`).
        let e = a.intern_app(b0, b0);
        let lam_id = a.intern_lam(
            crate::types::NameId::ANONYMOUS,
            type0,
            b0,
            crate::types::BinderInfo::Default,
        );
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);

        let live_key = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
        let dead_key = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
        let env_live_1 = m.alloc(Cell::Slot(live_key, 0)).unwrap();
        let env_live_2 = m.alloc(Cell::Slot(live_key, 0)).unwrap();
        let env_dead = m.alloc(Cell::Slot(dead_key, 0)).unwrap();

        let t1 = m.make_thunk::<false>(e.0, env_live_1).unwrap();
        let t2 = m.make_thunk::<false>(e.0, env_live_2).unwrap();
        assert_eq!(
            t1, t2,
            "single-free-var make_thunk must reuse cached thunk for identical WHNF heap key"
        );
        let t_dead = m.make_thunk::<false>(e.0, env_dead).unwrap();
        assert_ne!(t_dead, t1);
        assert_eq!(m.s.captured.len(), 2);

        // Run copying GC keeping only `live_key` rooted: `live_key` entry survives and is
        // relocated, while `dead_key` entry is weakly evicted.
        let Control::Atom(new_live_key) = m.gc(Control::Atom(live_key)).unwrap() else {
            panic!("expected Atom after GC");
        };
        assert_eq!(
            m.s.captured.len(),
            1,
            "dead captured key must be weakly evicted on GC"
        );
        let env_after_gc = m.alloc(Cell::Slot(new_live_key, 0)).unwrap();
        let t3 = m.make_thunk::<false>(e.0, env_after_gc).unwrap();
        assert_eq!(
            m.s.captured.get(&(e.0, new_live_key)).copied(),
            Some(t3),
            "live captured key must remain cached and relocated after GC"
        );
    }

    #[test]
    fn captured_cache_adaptive_gate_disables_on_low_hit_and_reprobes() {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(crate::types::LevelNode::Succ(crate::types::LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let b0 = a.intern_bvar(0);
        let e = a.intern_app(b0, b0);
        let lam_id = a.intern_lam(
            crate::types::NameId::ANONYMOUS,
            type0,
            b0,
            crate::types::BinderInfo::Default,
        );
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);

        // Feed `CAP_PROBE_WINDOW` distinct keys (0% hit rate) -> cache must auto-clear and enter cooldown.
        for _ in 0..CAP_PROBE_WINDOW {
            let k = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
            let env = m.alloc(Cell::Slot(k, 0)).unwrap();
            let _ = m.make_thunk::<false>(e.0, env).unwrap();
        }
        assert!(
            m.s.captured.is_empty(),
            "adaptive gate must clear captured table after 0%-hit window"
        );
        assert_eq!(m.cap_cooldown, CAP_INITIAL_BACKOFF);

        // While in cooldown, repeated keys must bypass captured table completely.
        let hot_key = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
        let hot_env = m.alloc(Cell::Slot(hot_key, 0)).unwrap();
        let _ = m.make_thunk::<false>(e.0, hot_env).unwrap();
        assert!(m.s.captured.is_empty());
        assert_eq!(m.cap_cooldown, CAP_INITIAL_BACKOFF - 1);

        // Expire cooldown and verify re-probing resumes caching and resets backoff on high hits.
        m.cap_cooldown = 0;
        let t1 = m.make_thunk::<false>(e.0, hot_env).unwrap();
        let t2 = m.make_thunk::<false>(e.0, hot_env).unwrap();
        assert_eq!(t1, t2, "re-probe after cooldown must resume thunk sharing");
        for _ in 2..CAP_REPROBE_WINDOW {
            let t = m.make_thunk::<false>(e.0, hot_env).unwrap();
            assert_eq!(t, t1);
        }
        assert_eq!(m.cap_cooldown, 0);
        assert_eq!(m.cap_backoff, CAP_INITIAL_BACKOFF);
    }
}

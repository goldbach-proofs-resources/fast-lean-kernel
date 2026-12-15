//! Lazy NbE Evaluator & Explicit-Stack WHNF (zero OS stack overflow).
//! OWNER: Role 2 (`nbe-defeq`).

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::FxHashMap;

use crate::arena::intern::NativeNatBinOp;
use crate::arena::scratch::{hash_key, GenMap, Prehashed, NbeArena, SMALL_NAT_COUNT};
use crate::kernel::expr_pool::{ExprPool, SCRATCH_EXPR_BIT};
use crate::kernel::nat_fast::{
    big_rem_u64, big_shr_to_u128, big_shr_to_u64, big_to_u128, gcd_big_ref, gcd_u64,
    mul_big_small_ref, pow_big_u32_ref, rem_big_ref, shift_left_big_u32_checked, NatVal, SparseFactors,
};
use crate::kernel::{defeq, infer, ExprStore, KernelEnv, ReentryGuard, TcState};
use crate::sched::ClosedExprId;
use crate::types::{
    expr_flags, BinderInfo, ColdBinder, Decl, DefinitionSafety, EnvId, ExprId, ExprTag, FVarId,
    KernelError, LevelId, LevelNode, NameId, RecursorInfo, ReducibilityHints, SpineId, ValId,
};

#[path = "nbe_gc.rs"]
mod gc;
pub(crate) use gc::{Collector as NbeCollector, Root as NbeGcRoot};

pub(crate) const EMPTY_ENV: EnvId = EnvId(u32::MAX);
pub(crate) const EMPTY_SPINE: SpineId = SpineId(u32::MAX);
pub(crate) const EMPTY_LEVEL_SLICE: LevelSliceId = LevelSliceId(0);
pub(crate) const EMPTY_LEVEL_SUBST: LevelSubstId = LevelSubstId(0);
const EMPTY_VAL_SLICE: ValSliceRef = ValSliceRef { start: 0, len: 0 };

const LEVEL_SLICE_INLINE1_BIT: u32 = 0x4000_0000;
const LEVEL_SLICE_INLINE2_BIT: u32 = 0x8000_0000;
const LEVEL_SLICE_INLINE1_MAX: u32 = 0x3FFF_FFFF;
const LEVEL_SLICE_INLINE2_MAX: u32 = 0x7FFF;

/// Reference to a slice of `LevelId`s stored in `ScratchArena::level_buf`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub struct LevelSliceRef {
    pub start: u32,
    pub len: u32,
}

/// Compact 4-byte handle for a universe level slice (or packed `NameId` param slice).
/// - `0`: empty `&[]`
/// - `0x4000_0000 | l0`: inline 1-element slice (`l0 < 2^30`)
/// - `0x8000_0000 | (l0 << 15) | l1`: inline 2-element slice (`l0, l1 < 2^15`)
/// - `1..0x4000_0000`: deduplicated table index `raw - 1` into `NbeLevelStore::overflow_slices`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub struct LevelSliceId(pub(crate) u32);

impl LevelSliceId {
    #[inline(always)]
    pub(crate) fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub(crate) fn len(self, store: &NbeLevelStore) -> usize {
        if self.0 == 0 {
            0
        } else if (self.0 & LEVEL_SLICE_INLINE2_BIT) != 0 {
            2
        } else if (self.0 & LEVEL_SLICE_INLINE1_BIT) != 0 {
            1
        } else {
            store.overflow_slices[(self.0 - 1) as usize].1 as usize
        }
    }
}

/// Compact 4-byte interned handle for a `(level_params, level_args)` pair.
/// `LevelSubstId(0)` is always empty (`(EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub struct LevelSubstId(pub(crate) u32);

impl LevelSubstId {
    #[inline(always)]
    pub(crate) fn is_empty(self) -> bool {
        self.0 == 0
    }
}

pub(crate) enum LevelSliceView<'a> {
    Inline([LevelId; 2], u8),
    Slice(&'a [LevelId]),
}

impl<'a> LevelSliceView<'a> {
    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[LevelId] {
        match self {
            Self::Inline(arr, len) => &arr[..*len as usize],
            Self::Slice(s) => s,
        }
    }
}

/// Compact inline + deduplicated store for NbE universe level slices and substitutions.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct NbeLevelMark {
    overflow_buf_len: usize,
    overflow_slices_len: usize,
    substs_len: usize,
}

#[inline]
fn hash_level_slice(levels: &[LevelId]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ (levels.len() as u64);
    for &lvl in levels {
        h = (h.rotate_left(5) ^ (lvl.0 as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

/// Compact O(1) table for NbE universe level slices and parameter->argument substitutions.
/// Zero allocations for 0-, 1-, and 2-level slices (99.9%+ of Lean constants).
#[derive(Debug)]
pub(crate) struct NbeLevelStore {
    overflow_buf: Vec<LevelId>,
    overflow_slices: Vec<(u32, u32)>,
    overflow_hash_slots: Vec<u32>,
    substs: Vec<(LevelSliceId, LevelSliceId)>,
    subst_intern: GenMap<(LevelSliceId, LevelSliceId), LevelSubstId>,
}

impl NbeLevelStore {
    pub(crate) fn new() -> Self {
        Self {
            overflow_buf: Vec::new(),
            overflow_slices: Vec::new(),
            overflow_hash_slots: Vec::new(),
            substs: Vec::new(),
            subst_intern: GenMap::with_growable_pow2(64, 1 << 16),
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.overflow_buf.clear();
        self.overflow_slices.clear();
        self.overflow_hash_slots.clear();
        self.substs.clear();
        self.subst_intern.clear_o1();
    }

    #[inline]
    pub(crate) fn mark(&self) -> NbeLevelMark {
        NbeLevelMark {
            overflow_buf_len: self.overflow_buf.len(),
            overflow_slices_len: self.overflow_slices.len(),
            substs_len: self.substs.len(),
        }
    }

    pub(crate) fn rollback(&mut self, mark: NbeLevelMark) {
        if self.overflow_slices.len() > mark.overflow_slices_len {
            self.overflow_buf.truncate(mark.overflow_buf_len);
            self.overflow_slices.truncate(mark.overflow_slices_len);
            if mark.overflow_slices_len <= 16 {
                self.overflow_hash_slots.clear();
            } else if !self.overflow_hash_slots.is_empty() {
                self.rebuild_overflow_hash();
            }
        }
        if self.substs.len() > mark.substs_len {
            self.substs.truncate(mark.substs_len);
            if mark.substs_len == 0 {
                // Empty substitutions are never interned. Top-level calls can discard
                // every entry without scanning a table sized by a previous proof.
                self.subst_intern.clear_o1();
            } else {
                let limit = mark.substs_len as u32;
                self.subst_intern.retain_current(|_, id| id.0 <= limit);
            }
        }
    }

    pub(crate) fn shrink_if_bloated(&mut self) {
        let bloated = self.overflow_buf.capacity() > 16_384
            || self.overflow_slices.capacity() > 4_096
            || self.overflow_hash_slots.capacity() > 8_192
            || self.substs.capacity() > 4_096
            || self.subst_intern.capacity() > (1 << 12);
        if !bloated {
            return;
        }
        // Clear all coupled tables together before shrinking any buffer so `overflow_slices`,
        // `overflow_hash_slots`, `substs`, and `subst_intern` never retain dangling indices.
        self.clear();
        if self.overflow_buf.capacity() > 16_384 {
            self.overflow_buf.shrink_to(1_024);
        }
        if self.overflow_slices.capacity() > 4_096 {
            self.overflow_slices.shrink_to(256);
        }
        if self.overflow_hash_slots.capacity() > 8_192 {
            self.overflow_hash_slots.shrink_to(256);
        }
        if self.substs.capacity() > 4_096 {
            self.substs.shrink_to(256);
        }
        self.subst_intern.shrink_to_if_gt(1 << 12, 64);
    }

    #[inline(always)]
    pub(crate) fn intern_levels(&mut self, levels: &[LevelId]) -> LevelSliceId {
        match levels.len() {
            0 => EMPTY_LEVEL_SLICE,
            1 if levels[0].0 <= LEVEL_SLICE_INLINE1_MAX => {
                LevelSliceId(LEVEL_SLICE_INLINE1_BIT | levels[0].0)
            }
            2 if levels[0].0 <= LEVEL_SLICE_INLINE2_MAX
                && levels[1].0 <= LEVEL_SLICE_INLINE2_MAX =>
            {
                LevelSliceId(LEVEL_SLICE_INLINE2_BIT | (levels[0].0 << 15) | levels[1].0)
            }
            _ => self.intern_levels_overflow(levels),
        }
    }

    #[inline(always)]
    pub(crate) fn intern_names_as_levels(&mut self, names: &[NameId]) -> LevelSliceId {
        match names.len() {
            0 => EMPTY_LEVEL_SLICE,
            1 if names[0].0 <= LEVEL_SLICE_INLINE1_MAX => {
                LevelSliceId(LEVEL_SLICE_INLINE1_BIT | names[0].0)
            }
            2 if names[0].0 <= LEVEL_SLICE_INLINE2_MAX && names[1].0 <= LEVEL_SLICE_INLINE2_MAX => {
                LevelSliceId(LEVEL_SLICE_INLINE2_BIT | (names[0].0 << 15) | names[1].0)
            }
            _ => {
                let start = u32::try_from(self.overflow_buf.len())
                    .expect("NbeLevelStore::overflow_buf overflow");
                let len =
                    u32::try_from(names.len()).expect("NbeLevelStore level slice len overflow");
                for &n in names {
                    self.overflow_buf.push(LevelId(n.0));
                }
                self.dedup_or_commit_overflow(start, len)
            }
        }
    }

    fn find_overflow_slice(&self, levels: &[LevelId]) -> Option<LevelSliceId> {
        if self.overflow_hash_slots.is_empty() {
            for (idx, &(s, l)) in self.overflow_slices.iter().enumerate() {
                if l as usize == levels.len()
                    && &self.overflow_buf[s as usize..s as usize + l as usize] == levels
                {
                    return Some(LevelSliceId((idx as u32) + 1));
                }
            }
            return None;
        }
        let mask = self.overflow_hash_slots.len() - 1;
        let mut pos = (hash_level_slice(levels) as usize) & mask;
        loop {
            let slot = self.overflow_hash_slots[pos];
            if slot == 0 {
                return None;
            }
            let (s, l) = self.overflow_slices[(slot - 1) as usize];
            if l as usize == levels.len()
                && &self.overflow_buf[s as usize..s as usize + l as usize] == levels
            {
                return Some(LevelSliceId(slot));
            }
            pos = (pos + 1) & mask;
        }
    }

    #[cold]
    fn rebuild_overflow_hash(&mut self) {
        let needed = (self.overflow_slices.len().saturating_mul(2) + 1)
            .next_power_of_two()
            .max(64);
        self.overflow_hash_slots.clear();
        self.overflow_hash_slots.resize(needed, 0);
        let mask = needed - 1;
        for (idx, &(s, l)) in self.overflow_slices.iter().enumerate() {
            let slice = &self.overflow_buf[s as usize..s as usize + l as usize];
            let mut pos = (hash_level_slice(slice) as usize) & mask;
            while self.overflow_hash_slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.overflow_hash_slots[pos] = (idx as u32) + 1;
        }
    }

    #[cold]
    fn push_overflow_slice(&mut self, start: u32, len: u32) -> LevelSliceId {
        let idx = u32::try_from(self.overflow_slices.len())
            .expect("NbeLevelStore::overflow_slices overflow");
        assert!(
            idx + 1 < LEVEL_SLICE_INLINE1_BIT,
            "NbeLevelStore::overflow_slices exceeded inline tag boundary"
        );
        self.overflow_slices.push((start, len));
        let slot = idx + 1;
        if self.overflow_hash_slots.is_empty() {
            if self.overflow_slices.len() > 16 {
                self.rebuild_overflow_hash();
            }
        } else if self.overflow_slices.len() * 2 >= self.overflow_hash_slots.len() {
            self.rebuild_overflow_hash();
        } else {
            let mask = self.overflow_hash_slots.len() - 1;
            let slice = &self.overflow_buf[start as usize..start as usize + len as usize];
            let mut pos = (hash_level_slice(slice) as usize) & mask;
            while self.overflow_hash_slots[pos] != 0 {
                pos = (pos + 1) & mask;
            }
            self.overflow_hash_slots[pos] = slot;
        }
        LevelSliceId(slot)
    }

    #[cold]
    fn intern_levels_overflow(&mut self, levels: &[LevelId]) -> LevelSliceId {
        if let Some(existing) = self.find_overflow_slice(levels) {
            return existing;
        }
        let start =
            u32::try_from(self.overflow_buf.len()).expect("NbeLevelStore::overflow_buf overflow");
        let len = u32::try_from(levels.len()).expect("NbeLevelStore level slice len overflow");
        self.overflow_buf.extend_from_slice(levels);
        self.push_overflow_slice(start, len)
    }

    #[cold]
    fn dedup_or_commit_overflow(&mut self, start: u32, len: u32) -> LevelSliceId {
        let slice_start = start as usize;
        let slice_end = slice_start + len as usize;
        // Temporarily inspect the staged slice without aliasing &self across find_overflow_slice.
        if self.overflow_hash_slots.is_empty() {
            for (idx, &(s, l)) in self.overflow_slices.iter().enumerate() {
                if l == len
                    && self.overflow_buf[s as usize..s as usize + l as usize]
                        == self.overflow_buf[slice_start..slice_end]
                {
                    self.overflow_buf.truncate(slice_start);
                    return LevelSliceId((idx as u32) + 1);
                }
            }
        } else {
            let target = &self.overflow_buf[slice_start..slice_end];
            let mask = self.overflow_hash_slots.len() - 1;
            let mut pos = (hash_level_slice(target) as usize) & mask;
            loop {
                let slot = self.overflow_hash_slots[pos];
                if slot == 0 {
                    break;
                }
                let (s, l) = self.overflow_slices[(slot - 1) as usize];
                if l == len && self.overflow_buf[s as usize..s as usize + l as usize] == *target {
                    self.overflow_buf.truncate(slice_start);
                    return LevelSliceId(slot);
                }
                pos = (pos + 1) & mask;
            }
        }
        self.push_overflow_slice(start, len)
    }

    #[inline(always)]
    pub(crate) fn get_levels(&self, id: LevelSliceId) -> LevelSliceView<'_> {
        let raw = id.0;
        if raw == 0 {
            LevelSliceView::Slice(&[])
        } else if (raw & LEVEL_SLICE_INLINE2_BIT) != 0 {
            LevelSliceView::Inline(
                [
                    LevelId((raw >> 15) & LEVEL_SLICE_INLINE2_MAX),
                    LevelId(raw & LEVEL_SLICE_INLINE2_MAX),
                ],
                2,
            )
        } else if (raw & LEVEL_SLICE_INLINE1_BIT) != 0 {
            LevelSliceView::Inline([LevelId(raw & LEVEL_SLICE_INLINE1_MAX), LevelId::ZERO], 1)
        } else {
            let (s, l) = self.overflow_slices[(raw - 1) as usize];
            LevelSliceView::Slice(&self.overflow_buf[s as usize..s as usize + l as usize])
        }
    }

    #[inline(always)]
    pub(crate) fn intern_subst(&mut self, lp: LevelSliceId, la: LevelSliceId) -> LevelSubstId {
        if lp.is_empty() || la.is_empty() {
            return EMPTY_LEVEL_SUBST;
        }
        if let Some(&id) = self.subst_intern.get(&(lp, la)) {
            return id;
        }
        let id = LevelSubstId(
            u32::try_from(self.substs.len() + 1).expect("NbeLevelStore::substs overflow"),
        );
        self.substs.push((lp, la));
        self.subst_intern.insert((lp, la), id);
        id
    }

    #[inline(always)]
    pub(crate) fn get_subst(&self, id: LevelSubstId) -> (LevelSliceId, LevelSliceId) {
        if id.0 == 0 {
            (EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)
        } else {
            self.substs[(id.0 - 1) as usize]
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum FastDecl {
    /// Pure structure projection of a parameter: `fun a_0 ... a_{k-1} => Proj(S, field, a_{arg_idx})`.
    Proj {
        arity: u16,
        arg_idx: u16,
        struct_name: NameId,
        field_idx: u32,
    },
    /// Pure argument forwarding/selection: `fun a_0 ... a_{k-1} => a_{head} a_{i_0} ... a_{i_{m-1}}`.
    ForwardArg {
        arity: u8,
        head_arg_idx: u8,
        num_out_args: u8,
        arg_indices: [u8; 16],
    },
    /// Pure constant forwarding (e.g. `*.casesOn` -> `*.rec`):
    /// `fun a_0 ... a_{k-1} => target.{ls} a_{i_0} ... a_{i_{m-1}}`.
    ForwardConst {
        arity: u8,
        num_out_args: u8,
        same_levels_as_decl: bool,
        target_has_lparam: bool,
        target: NameId,
        target_const_expr: ExprId,
        arg_indices: [u8; 16],
    },
    /// Pre-peeled definition body after `arity` leading lambdas.
    PeeledBody {
        arity: u16,
        body: ExprId,
        used_args: u64,
        body_has_lparam: bool,
        /// True when `1 <= arity <= 4` and the body targets a recursive inductive's recursor
        /// (e.g. `List.brecOn`, `List.brecOn.go`, `List.get?Internal`, `Nat.brecOn.go`), enabling
        /// canonical value-level application memoization during `DeltaMode::Full`.
        memoize: bool,
        /// Syntax-only candidate. The actual recursor is checked at the active cutoff.
        nat_cases: Option<NameId>,
    },
    /// No leading lambdas (arity 0).
    ZeroArity {
        body: ExprId,
        body_has_lparam: bool,
    },
}

#[derive(Copy, Clone, Debug)]
struct MinorLamInfo {
    body: ExprId,
    ih_used: bool,
    used_fields: u64,
}

/// Keep the full literal without imposing u64 alignment on every leaf
/// in a closure key. Hash it exactly like the original integer.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
struct MemoNat([u8; 8]);

impl std::hash::Hash for MemoNat {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        h.write_u64(u64::from_ne_bytes(self.0));
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
enum SmallValLeaf {
    Val(ValId),
    Nat(MemoNat),
    Sort(LevelId),
    Const0(NameId, LevelSliceId),
    ClosedThunk(ExprId, LevelSubstId),
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
enum SmallValKey {
    Unused,
    Leaf(SmallValLeaf),
    /// Closure (`0 = Lam, 1 = Pi, 2 = Thunk`) whose exact used free-variable mask is empty.
    Closure0(u8, ExprId, LevelSubstId),
    /// Closure with 1 live free variable (e.g. `List.get?Internal`'s motive & `F_1`).
    Closure1(u8, ExprId, LevelSubstId, SmallValLeaf),
    /// Closure with 2 live free variables.
    Closure2(u8, ExprId, LevelSubstId, SmallValLeaf, SmallValLeaf),
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub(crate) struct ValAppMemoKey {
    name: NameId,
    levels: LevelSliceId,
    arity: u8,
    args: [SmallValKey; 4],
}

pub(crate) type AppMemo = crate::arena::scratch::DenseMemo<ValAppMemoKey, ValId>;

impl ValAppMemoKey {
    #[inline]
    pub(super) fn for_each_val(&self, mut f: impl FnMut(ValId)) {
        for arg in &self.args[..(self.arity as usize).min(4)] {
            match *arg {
                SmallValKey::Unused | SmallValKey::Closure0(..) => {}
                SmallValKey::Leaf(l) | SmallValKey::Closure1(_, _, _, l) => {
                    if let SmallValLeaf::Val(v) = l {
                        f(v);
                    }
                }
                SmallValKey::Closure2(_, _, _, l0, l1) => {
                    if let SmallValLeaf::Val(v) = l0 {
                        f(v);
                    }
                    if let SmallValLeaf::Val(v) = l1 {
                        f(v);
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn all_vals_live(&self, is_live: impl Fn(ValId) -> bool) -> bool {
        for arg in &self.args[..(self.arity as usize).min(4)] {
            match *arg {
                SmallValKey::Unused | SmallValKey::Closure0(..) => {}
                SmallValKey::Leaf(l) | SmallValKey::Closure1(_, _, _, l) => {
                    if let SmallValLeaf::Val(v) = l {
                        if !is_live(v) {
                            return false;
                        }
                    }
                }
                SmallValKey::Closure2(_, _, _, l0, l1) => {
                    if let SmallValLeaf::Val(v) = l0 {
                        if !is_live(v) {
                            return false;
                        }
                    }
                    if let SmallValLeaf::Val(v) = l1 {
                        if !is_live(v) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

#[derive(Copy, Clone, Debug)]
enum FastRecRule {
    /// Non-recursive direct minor call: `fun params motives minors fields => minor fields`.
    DirectMinor {
        minor_arg_idx: u16,
        field_count: u16,
    },
    /// Single-recursive minor call (e.g., `Nat.rec` succ, `List.rec` cons):
    /// `fun params motives minors fields => minor fields (rec params motives minors fields[rec_field_idx])`.
    SingleRecMinor {
        minor_arg_idx: u16,
        field_count: u16,
        rec_field_idx: u16,
    },
    /// General recursor rule with pre-peeled `total_lams` lambda body.
    GeneralPeeled {
        total_lams: u16,
        body: ExprId,
        body_has_lparam: bool,
    },
    /// Unpeeled fallback.
    Plain {
        rhs: ExprId,
        has_lparam: bool,
    },
}

/// Pre-analyzed Prop / non-Prop classification of a declaration's result type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeclPropInfo {
    Uncomputed,
    Unknown,
    /// For any `spine_len <= max_arity`, the application has type in `Sort(nonzero)` (non-Prop).
    AlwaysNonProp { max_arity: u16 },
    /// For any `spine_len <= max_arity`, the application has type in `Sort(inst(level_expr))`
    /// where `level_expr` may reference the declaration's `level_params`.
    NonPropIfLevelNonZero {
        max_arity: u16,
        level_expr: LevelId,
    },
    /// For any `spine_len <= max_arity`, the application has type in `Prop` (`Sort 0`),
    /// ending in a fully-applied `Prop` inductive (`Eq`, `And`, `Or`, `Exists`, etc.).
    AlwaysPropInd { max_arity: u16 },
}

/// Worker-local pre-analyzed fast-dispatch cache keyed by `arena_id` and dense `DeclId`.
#[derive(Debug)]
pub(crate) struct NbeFastCache {
    arena_id: u64,
    mutation_epoch: u64,
    /// Zero means unseen. Only the small index spans all declaration IDs.
    /// Each worker stores full analysis only for definitions it unfolds.
    decl_index: Vec<u32>,
    decls: Vec<FastDecl>,
    /// Indexed by `DeclId`: pre-analyzed Prop / non-Prop return classification.
    decl_prop_info: Vec<DeclPropInfo>,
    /// Indexed by `DeclId`: `(start, len)` into `rec_rules`, or `(u32::MAX, 0)` if unanalyzed.
    rec_spans: Vec<(u32, u32)>,
    rec_rules: Vec<FastRecRule>,
    /// Cached exact free-`BVar` bitmask (`0..64`) for immutable arena `ExprId`s.
    expr_used_bvars: FxHashMap<ExprId, Option<u64>>,
    /// Cached peeled minor-lambda info `(minor_expr, field_count)` for `SingleRecMinor`.
    minor_lam_info: FxHashMap<(ExprId, u16), Option<MinorLamInfo>>,
}

impl NbeFastCache {
    pub(crate) fn new() -> Self {
        Self {
            arena_id: u64::MAX,
            mutation_epoch: u64::MAX,
            decl_index: Vec::new(),
            decls: Vec::new(),
            decl_prop_info: Vec::new(),
            rec_spans: Vec::new(),
            rec_rules: Vec::new(),
            expr_used_bvars: FxHashMap::default(),
            minor_lam_info: FxHashMap::default(),
        }
    }

    #[inline]
    fn ensure_arena(&mut self, arena_id: u64, mutation_epoch: u64) {
        if self.arena_id != arena_id || self.mutation_epoch != mutation_epoch {
            self.arena_id = arena_id;
            self.mutation_epoch = mutation_epoch;
            self.decl_index.clear();
            self.decls.clear();
            self.decl_prop_info.clear();
            self.rec_spans.clear();
            self.rec_rules.clear();
            self.expr_used_bvars.clear();
            self.minor_lam_info.clear();
        }
    }

    pub(crate) fn shrink_if_bloated(&mut self) {
        if self.expr_used_bvars.capacity() > 32_768 {
            self.expr_used_bvars = FxHashMap::default();
        }
        if self.minor_lam_info.capacity() > 16_384 {
            self.minor_lam_info = FxHashMap::default();
        }
    }
}

/// Generation-stamped membership for consecutive blocks of 32 handles.
/// A stale block is logically empty. Its first write must replace *all*
/// old bits, as handles may already have been recycled by rollback or GC.
#[derive(Debug, Default)]
struct InternMarks {
    blocks: Vec<(u32, u32)>,
}

impl InternMarks {
    #[inline]
    fn contains(&self, id: u32, generation: u32) -> bool {
        self.blocks
            .get((id >> 5) as usize)
            .is_some_and(|&(stamp, bits)| stamp == generation && bits & (1 << (id & 31)) != 0)
    }

    #[inline]
    fn mark(&mut self, id: u32, generation: u32) {
        let index = (id >> 5) as usize;
        if index >= self.blocks.len() {
            self.blocks.resize(index + 1, (0, 0));
        }
        let block = &mut self.blocks[index];
        let bits = if block.0 == generation { block.1 } else { 0 };
        *block = (generation, bits | (1 << (id & 31)));
    }

    fn shrink_if_bloated(&mut self) {
        // Keep the same bound in handles as the unpacked mark arrays.
        if self.blocks.capacity() > (1 << 14) / 32 {
            self.blocks = Vec::new();
        }
    }
}

/// Index immutable NbE nodes by handle. The low 16 hash bits suffice to
/// relocate every entry on growth, since no table exceeds 2^16 buckets.
/// They are only a filter: even an exact tag match must check the arena.
/// GC and session rollback invalidate these indices before handle reuse.
#[derive(Clone, Copy, Debug, Default)]
struct InternSlot<I> {
    id: I,
    hash: u16,
    generation: u16,
}

#[derive(Debug)]
struct ArenaIndex<I> {
    slots: Vec<InternSlot<I>>,
    len: usize,
    max: usize,
    generation: u16,
}

impl<I: Copy + Default> ArenaIndex<I> {
    fn new(cap: usize, max: usize) -> Self {
        assert!(cap.is_power_of_two() && cap <= max);
        assert!(max.is_power_of_two() && (128..=65536).contains(&max));
        Self { slots: vec![InternSlot::default(); cap], len: 0, max, generation: 1 }
    }

    #[inline]
    fn clear_o1(&mut self) {
        self.len = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.slots.fill(InternSlot::default());
            self.generation = 1;
        }
    }

    fn shrink_to_if_gt(&mut self, limit: usize, cap: usize) {
        if self.slots.len() > limit {
            *self = Self::new(cap, self.max);
        }
    }

    #[cold]
    fn grow(&mut self) {
        let cap = self.slots.len() * 2;
        let mut slots = vec![InternSlot::default(); cap];
        for &slot in &self.slots {
            if slot.generation == self.generation {
                let mut i = slot.hash as usize & (cap - 1);
                while slots[i].generation == self.generation {
                    i = (i + 1) & (cap - 1);
                }
                slots[i] = slot;
            }
        }
        self.slots = slots;
    }

    /// Return the canonical handle and whether we allocated it. As with
    /// GenMap, a hit at the load threshold must not grow or clear the table.
    #[inline]
    fn intern<A>(
        &mut self,
        arena: &mut A,
        hash: u16,
        matches: impl Fn(&A, I) -> bool,
        alloc: impl FnOnce(&mut A) -> I,
    ) -> (I, bool) {
        let cap = self.slots.len();
        let mut i = hash as usize & (cap - 1);
        // At most 3/4 full, so the probe always reaches a vacancy.
        loop {
            let slot = self.slots[i];
            if slot.generation != self.generation {
                break;
            }
            if slot.hash == hash && matches(arena, slot.id) {
                return (slot.id, false);
            }
            i = (i + 1) & (cap - 1);
        }
        if self.len * 2 >= cap {
            if cap < self.max {
                self.grow();
                let mask = self.slots.len() - 1;
                i = hash as usize & mask;
                while self.slots[i].generation == self.generation {
                    i = (i + 1) & mask;
                }
            } else if self.len * 4 >= cap * 3 {
                self.clear_o1();
                i = hash as usize & (cap - 1);
            }
        }
        let id = alloc(arena);
        self.slots[i] = InternSlot { id, hash, generation: self.generation };
        self.len += 1;
        (id, true)
    }
}

/// Local structural hash-consing tables for NbE `NbeVal`, `NbeEnvFrame`, `NbeSpine`, and `Thunk`.
/// Active during value-level `is_def_eq_val` (cleared in O(1) on GC or session rollback).
#[derive(Debug)]
pub(crate) struct NbeInternTables {
    reintern: Option<Box<ReinternScratch>>,
    pub(crate) enabled: bool,
    env_intern: ArenaIndex<EnvId>,
    spine_intern: ArenaIndex<SpineId>,
    thunk_intern: GenMap<(ExprId, EnvId, LevelSubstId), ValId>,
    lam_intern: ArenaIndex<ValId>,
    pi_intern: ArenaIndex<ValId>,
    const_intern: ArenaIndex<ValId>,
    sort_intern: ArenaIndex<ValId>,
    nat_small_intern: ArenaIndex<ValId>,
    fvar_intern: ArenaIndex<ValId>,
    bvar_intern: ArenaIndex<ValId>,
    proj_intern: GenMap<(NameId, u32, ValId, SpineId), ValId>,
    val_marks: InternMarks,
    env_marks: InternMarks,
    spine_marks: InternMarks,
    intern_gen: u32,
    // Positive entries describe an immutable path ending at a neutral head.
    // A negative entry is only a hint to run the general evaluator.
    stuck_chains: GenMap<ValId, bool>,
}

impl NbeInternTables {
    pub(crate) fn new() -> Self {
        Self {
            reintern: None,
            enabled: true,
            env_intern: ArenaIndex::new(64, 1 << 16),
            spine_intern: ArenaIndex::new(64, 1 << 16),
            thunk_intern: GenMap::with_growable_pow2(64, 1 << 16),
            lam_intern: ArenaIndex::new(64, 1 << 15),
            pi_intern: ArenaIndex::new(64, 1 << 15),
            const_intern: ArenaIndex::new(64, 1 << 16),
            sort_intern: ArenaIndex::new(32, 1 << 12),
            nat_small_intern: ArenaIndex::new(64, 1 << 15),
            fvar_intern: ArenaIndex::new(64, 1 << 15),
            bvar_intern: ArenaIndex::new(32, 1 << 12),
            proj_intern: GenMap::with_growable_pow2(32, 1 << 14),
            val_marks: InternMarks::default(),
            env_marks: InternMarks::default(),
            spine_marks: InternMarks::default(),
            intern_gen: 1,
            stuck_chains: GenMap::with_growable_pow2(32, 1 << 14),
        }
    }

    #[inline(always)]
    pub(crate) fn is_val_interned(&self, id: ValId) -> bool {
        self.val_marks.contains(id.0, self.intern_gen)
    }

    #[inline(always)]
    pub(crate) fn mark_val_interned(&mut self, id: ValId) {
        self.val_marks.mark(id.0, self.intern_gen);
    }

    #[inline(always)]
    pub(crate) fn is_env_interned(&self, id: EnvId) -> bool {
        id == EMPTY_ENV || self.env_marks.contains(id.0, self.intern_gen)
    }

    #[inline(always)]
    pub(crate) fn mark_env_interned(&mut self, id: EnvId) {
        if id == EMPTY_ENV {
            return;
        }
        self.env_marks.mark(id.0, self.intern_gen);
    }

    #[inline(always)]
    pub(crate) fn is_spine_interned(&self, id: SpineId) -> bool {
        id == EMPTY_SPINE || self.spine_marks.contains(id.0, self.intern_gen)
    }

    #[inline(always)]
    pub(crate) fn mark_spine_interned(&mut self, id: SpineId) {
        if id == EMPTY_SPINE {
            return;
        }
        self.spine_marks.mark(id.0, self.intern_gen);
    }

    #[inline]
    pub(crate) fn clear_o1(&mut self) {
        // GC, declaration changes and session rollback can recycle handles.
        if let Some(work) = self.reintern.as_mut() {
            work.valid = false;
        }
        self.stuck_chains.clear_o1();
        self.env_intern.clear_o1();
        self.spine_intern.clear_o1();
        self.thunk_intern.clear_o1();
        self.lam_intern.clear_o1();
        self.pi_intern.clear_o1();
        self.const_intern.clear_o1();
        self.sort_intern.clear_o1();
        self.nat_small_intern.clear_o1();
        self.fvar_intern.clear_o1();
        self.bvar_intern.clear_o1();
        self.proj_intern.clear_o1();
        self.intern_gen = self.intern_gen.wrapping_add(1);
        if self.intern_gen == 0 {
            self.val_marks.blocks.fill((0, 0));
            self.env_marks.blocks.fill((0, 0));
            self.spine_marks.blocks.fill((0, 0));
            self.intern_gen = 1;
        }
    }

    #[inline]
    pub(crate) fn before_thunk_write(&mut self, source: ValId) {
        // A mapped thunk can be reachable through any number of cached
        // environments, spines and parents. Invalidate all three together.
        // Newly allocated, unrelated thunks don't affect those mappings.
        if let Some(work) = self.reintern.as_mut() {
            if work.valid && work.vals.get(source.0).is_some() {
                work.valid = false;
            }
        }
    }

    pub(crate) fn shrink_if_bloated(&mut self) {
        if let Some(work) = self.reintern.as_mut() {
            work.shrink();
        }
        self.stuck_chains.shrink_to_if_gt(1 << 12, 32);
        self.env_intern.shrink_to_if_gt(1 << 13, 64);
        self.spine_intern.shrink_to_if_gt(1 << 13, 64);
        self.thunk_intern.shrink_to_if_gt(1 << 13, 64);
        self.lam_intern.shrink_to_if_gt(1 << 12, 64);
        self.pi_intern.shrink_to_if_gt(1 << 12, 64);
        self.const_intern.shrink_to_if_gt(1 << 13, 64);
        self.sort_intern.shrink_to_if_gt(1 << 10, 32);
        self.nat_small_intern.shrink_to_if_gt(1 << 12, 64);
        self.fvar_intern.shrink_to_if_gt(1 << 12, 64);
        self.bvar_intern.shrink_to_if_gt(1 << 10, 32);
        self.proj_intern.shrink_to_if_gt(1 << 11, 32);
        self.val_marks.shrink_if_bloated();
        self.env_marks.shrink_if_bloated();
        self.spine_marks.shrink_if_bloated();
    }
}

/// Reference to a slice of `ValId`s stored in `ScratchArena::val_buf`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub(crate) struct ValSliceRef {
    pub start: u32,
    pub len: u32,
}

// A byte tag followed by the byte-sized delta mode leaves room for three
// full-width handles. Keep alloc_delta first on both lazy variants.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum NbeVal {
    Sort(LevelId),
    Lam {
        expr: ExprId,
        env: EnvId,
        lsubst: LevelSubstId,
    },
    Pi {
        expr: ExprId,
        env: EnvId,
        lsubst: LevelSubstId,
    },
    ConstLazy {
        name: NameId,
        levels: LevelSliceId,
        spine: SpineId,
    },
    /// Call-by-need lazy constant application (used by `SingleRecMinor` so unused recursive calls
    /// never execute while multi-use recursive calls like `List.brecOn` share their WHNF in-place).
    MemoConst {
        alloc_delta: DeltaMode,
        name: NameId,
        levels: LevelSliceId,
        spine: SpineId,
    },
    NeutralFVar {
        fvar: FVarId,
        spine: SpineId,
    },
    /// Loose BVar relative to NbE closure env (`idx >= env.len()`), needed when `oracle.whnf`
    /// reduces open constructor field types inside `check_arg_positivity`.
    NeutralBVar {
        idx: u32,
        spine: SpineId,
    },
    NeutralProj {
        // A nonempty spine whose head is the projected object. Its tail
        // contains only arguments applied to the projection result.
        pair: SpineId,
        struct_name: NameId,
        field_idx: u32,
    },
    LitNatSmall(u64),
    /// Index into `ScratchArena::big_nats` (canonically strictly `> u64::MAX`).
    LitNatBig(u32),
    LitStr(ExprId),
    Thunk {
        alloc_delta: DeltaMode,
        expr: ExprId,
        env: EnvId,
        lsubst: LevelSubstId,
    },
}

#[inline]
pub(crate) fn lam_body(pool: &ExprPool<'_>, expr: ExprId) -> Option<ExprId> {
    let hot = pool.get_expr(expr)?;
    (hot.tag == ExprTag::Lam).then_some(ExprId(hot.b))
}

#[inline]
pub(crate) fn alloc_projection(
    tc: &mut TcState<'_>,
    struct_name: NameId,
    field_idx: u32,
    struct_val: ValId,
    spine: SpineId,
    intern: bool,
) -> ValId {
    let pair = if intern {
        intern_spine(tc, struct_val, spine)
    } else {
        tc.nbe.alloc_spine(NbeSpine { arg: struct_val, prev: spine })
    };
    let val = NbeVal::NeutralProj { struct_name, field_idx, pair };
    if intern {
        intern_val(tc, val)
    } else {
        tc.nbe.alloc_val(val)
    }
}

#[inline]
fn alloc_projection_mode<const INTERN: bool>(
    tc: &mut TcState<'_>,
    struct_name: NameId,
    field_idx: u32,
    struct_val: ValId,
    spine: SpineId,
) -> ValId {
    let intern = INTERN && tc.scratch.nbe_intern.enabled;
    alloc_projection(tc, struct_name, field_idx, struct_val, spine, intern)
}

#[derive(Copy, Clone, Debug, Default)]
pub struct NbeEnvFrame {
    pub val: ValId,
    pub prev: EnvId,
    pub len: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct NbeSpine {
    pub arg: ValId,
    pub prev: SpineId,
}

const _: () = assert!(std::mem::size_of::<NbeVal>() == 16);
const _: () = assert!(std::mem::size_of::<NbeEnvFrame>() == 12);
const _: () = assert!(std::mem::size_of::<NbeSpine>() == 8);

#[inline]
fn eval_and_readback_with_rollback<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    mode: DeltaMode,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    eval_and_readback_with_rollback_impl(env, tc, mode, e, false)
}

#[inline(never)]
fn eval_and_readback_with_rollback_impl<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    mode: DeltaMode,
    e: ExprId,
    force_root_proj: bool,
) -> Result<ExprId, KernelError> {
    let nbe_mark = tc.nbe.mark();
    let nbe_level_mark = tc.scratch.nbe_levels.mark();
    let big_nat_mark = tc.scratch.big_nats.len();
    let val_mark = tc.scratch.val_buf.len();
    let previous = tc.nbe.begin_reuse_scope();
    let previous_big = std::mem::take(&mut tc.scratch.big_nat_free);
    let mut collector = gc::Collector::new(tc);
    let mut ws = tc.scratch.take_whnf_eval_scratch();
    let initial_state = EvalState::EvalExpr {
        expr: e,
        env: EMPTY_ENV,
        env_len: 0,
        lsubst: EMPTY_LEVEL_SUBST,
        spine: EMPTY_SPINE,
        spine_len: 0,
    };
    let res = match eval_state_to_val::<false>(
        env,
        tc,
        mode,
        initial_state,
        force_root_proj,
        Some(&mut collector),
        &mut ws,
        None,
    ) {
        Ok(val_id) => {
            if mode == DeltaMode::Full
                && ws.closed_memo.len() >= 16
                && ws.closed_memo.len().saturating_mul(16) >= ws.closed_memo.capacity()
                && !is_trivial_readback_atom(tc.nbe.get_val(val_id))
            {
                readback_val_with_closed_harvest(tc, val_id, &ws.closed_memo)
            } else {
                readback_val(env, tc, val_id)
            }
        }
        Err(err) => Err(err),
    };
    tc.scratch.return_whnf_eval_scratch(ws);
    tc.nbe.end_reuse_scope(previous);
    tc.scratch.big_nat_free = previous_big;
    tc.scratch.val_buf.truncate(val_mark);
    tc.scratch.nbe_intern.stuck_chains.clear_o1();
    tc.nbe.rollback(nbe_mark);
    tc.scratch.nbe_levels.rollback(nbe_level_mark);
    tc.scratch.big_nats.truncate(big_nat_mark);
    tc.scratch
        .big_nat_free
        .retain(|&id| (id as usize) < big_nat_mark);
    res
}

/// Zero-allocation fast-path check: returns `Some(strip_mdata(e))` ONLY when `e` is
/// guaranteed to be returned unchanged by `eval_to_val` + `readback_val` under `mode`.
#[inline]
fn is_already_whnf_fast<'a>(
    env: &KernelEnv<'a>,
    tc: &TcState<'a>,
    mode: DeltaMode,
    e: ExprId,
) -> Option<ExprId> {
    let clean = tc.pool.strip_mdata(e);
    let mut cur = clean;
    let mut spine_len: u32 = 0;
    let max_steps = tc.pool.arena().expr_hot.len() + tc.pool.scratch_len() + 4;
    for _ in 0..max_steps {
        let hot = tc.pool.get_expr(cur)?;
        match hot.tag {
            ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LitStr => {
                return if spine_len == 0 { Some(clean) } else { None };
            }
            ExprTag::LitNat => {
                if spine_len == 0 && (hot.c == 0 || tc.pool.get_bignat(cur).is_some()) {
                    return Some(clean);
                }
                return None;
            }
            ExprTag::BVar => return Some(clean),
            ExprTag::FVar => {
                return if tc
                    .local_ctx
                    .get(FVarId(hot.a))
                    .is_none_or(|d| d.val.is_none())
                {
                    Some(clean)
                } else {
                    None
                };
            }
            ExprTag::App => {
                cur = ExprId(hot.a);
                spine_len += 1;
            }
            ExprTag::Const => {
                tc.pool.get_const_levels(cur)?;
                let name = NameId(hot.a);
                if hot.c == 0
                    && Some(name) == env.well_known.nat_succ
                    && spine_len >= 1
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    return None;
                }
                if hot.c == 0
                    && env.well_known.nat_bin_op(name).is_some()
                    && spine_len >= 2
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    return None;
                }
                if env.quot_ctor(tc.decl_cutoff).is_some()
                    && ((env.quot_lift(tc.decl_cutoff) == Some(name) && spine_len >= 6)
                        || (env.quot_ind(tc.decl_cutoff) == Some(name) && spine_len >= 5))
                {
                    return None;
                }
                if let Some(rec) = env.get_rec(tc.decl_cutoff, name) {
                    let major_idx = (rec.num_params as usize)
                        + (rec.num_motives as usize)
                        + (rec.num_minors as usize)
                        + (rec.num_indices as usize);
                    if (spine_len as usize) > major_idx {
                        return None;
                    }
                }
                if mode != DeltaMode::Off {
                    if let Some(decl_id) = env.get_registered(tc.decl_cutoff, name) {
                        match env.arena.get_decl(decl_id) {
                            Decl::Definition {
                                hints,
                                safety: DefinitionSafety::Safe,
                                ..
                            } if mode == DeltaMode::Full
                                || matches!(hints, ReducibilityHints::Abbrev) =>
                            {
                                return None;
                            }
                            Decl::Theorem { .. } if mode == DeltaMode::Full => {
                                return None;
                            }
                            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
                        }
                    }
                }
                return Some(clean);
            }
            ExprTag::LetE | ExprTag::Proj | ExprTag::MData => return None,
        }
    }
    None
}

/// Fast direct head-beta / zeta reduction when the peeled body head is already in WHNF under `mode`,
/// avoiding `NbeVal` closure, `readback_val`, `FxHashMap`, and `subst_levels` allocations for common
/// `(fun _ => PProd ... ) arg` / `(fun _ => Sort _) arg` redexes.
fn try_fast_beta_whnf<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    mode: DeltaMode,
    mut cur: ExprId,
) -> Option<ExprId> {
    let expr_mark = tc.scratch.expr_buf.len();
    let res = try_fast_beta_whnf_inner(env, tc, mode, &mut cur, expr_mark);
    tc.scratch.expr_buf.truncate(expr_mark);
    res
}

fn try_fast_beta_whnf_inner<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    mode: DeltaMode,
    cur: &mut ExprId,
    expr_mark: usize,
) -> Option<ExprId> {
    let mut did_step = false;
    for _ in 0..8 {
        let clean = tc.pool.strip_mdata(*cur);
        let hot = tc.pool.get_expr(clean)?;
        if hot.tag == ExprTag::App {
            tc.scratch.expr_buf.truncate(expr_mark);
            let Ok(head) = unwrap_app_spine_into(&tc.pool, clean, &mut tc.scratch.expr_buf) else {
                return None;
            };
            let args_len = tc.scratch.expr_buf.len() - expr_mark;
            let hhot = tc.pool.get_expr(head)?;
            if hhot.tag != ExprTag::Lam {
                return if did_step {
                    is_already_whnf_fast(env, tc, mode, *cur)
                } else {
                    None
                };
            }
            let mut body = head;
            let mut peeled = 0usize;
            while peeled < args_len {
                let bh = tc.pool.get_expr(tc.pool.strip_mdata(body))?;
                if bh.tag == ExprTag::Lam {
                    body = ExprId(bh.b);
                    peeled += 1;
                } else {
                    break;
                }
            }
            let rem_len = args_len - peeled;
            if tc.pool.get_expr(body).is_none()
                || tc.scratch.expr_buf[expr_mark..expr_mark + args_len]
                    .iter()
                    .any(|&arg| tc.pool.get_expr(arg).is_none())
            {
                return None;
            }
            if !is_body_head_guaranteed_whnf(env, tc, mode, body, rem_len) {
                return if did_step {
                    is_already_whnf_fast(env, tc, mode, *cur)
                } else {
                    None
                };
            }
            let inst = if peeled == 1 {
                let a0 = tc.scratch.expr_buf[expr_mark];
                tc.pool.try_instantiate_bvar0(body, a0)?
            } else if peeled <= 16 {
                let mut rev = [ExprId::INVALID; 16];
                for (dst, &src) in rev[..peeled]
                    .iter_mut()
                    .zip(tc.scratch.expr_buf[expr_mark..expr_mark + peeled].iter().rev())
                {
                    *dst = src;
                }
                tc.pool.try_instantiate_bvars(body, &rev[..peeled])?
            } else {
                let rev_mark = tc.scratch.expr_buf.len();
                for i in (expr_mark..expr_mark + peeled).rev() {
                    let v = tc.scratch.expr_buf[i];
                    tc.scratch.expr_buf.push(v);
                }
                let inst_res = tc
                    .pool
                    .try_instantiate_bvars(body, &tc.scratch.expr_buf[rev_mark..]);
                tc.scratch.expr_buf.truncate(rev_mark);
                inst_res?
            };
            let mut next = inst;
            for &a in &tc.scratch.expr_buf[expr_mark + peeled..expr_mark + args_len] {
                next = tc.pool.mk_app(next, a);
            }
            *cur = next;
            did_step = true;
        } else if hot.tag == ExprTag::LetE {
            let val = ExprId(hot.b);
            let body = ExprId(hot.c);
            if tc.pool.get_expr(val).is_none() || tc.pool.get_expr(body).is_none() {
                return None;
            }
            if !is_body_head_guaranteed_whnf(env, tc, mode, body, 0) {
                return if did_step {
                    is_already_whnf_fast(env, tc, mode, *cur)
                } else {
                    None
                };
            }
            *cur = tc.pool.try_instantiate_bvar0(body, val)?;
            did_step = true;
        } else {
            return if did_step {
                is_already_whnf_fast(env, tc, mode, *cur)
            } else {
                None
            };
        }
    }
    if did_step {
        is_already_whnf_fast(env, tc, mode, *cur)
    } else {
        None
    }
}

/// Checks if `e` applied to `extra_spine_len` trailing arguments is guaranteed in WHNF WITHOUT
/// ever forcing a substituted `BVar` at its spine head (so NbE sharing via `MemoThunk` is preserved).
#[inline]
fn is_body_head_guaranteed_whnf(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    mode: DeltaMode,
    e: ExprId,
    extra_spine_len: usize,
) -> bool {
    let mut cur = tc.pool.strip_mdata(e);
    let mut spine_len = extra_spine_len;
    let max_steps = 64usize;
    for _ in 0..max_steps {
        let Some(hot) = tc.pool.get_expr(cur) else {
            return false;
        };
        match hot.tag {
            ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LitStr => {
                return spine_len == 0;
            }
            ExprTag::LitNat => {
                return spine_len == 0 && (hot.c == 0 || tc.pool.get_bignat(cur).is_some());
            }
            ExprTag::BVar | ExprTag::LetE | ExprTag::Proj | ExprTag::MData => return false,
            ExprTag::FVar => {
                return tc
                    .local_ctx
                    .get(FVarId(hot.a))
                    .is_none_or(|d| d.val.is_none());
            }
            ExprTag::App => {
                cur = tc.pool.strip_mdata(ExprId(hot.a));
                spine_len += 1;
            }
            ExprTag::Const => {
                if tc.pool.get_const_levels(cur).is_none() {
                    return false;
                }
                let name = NameId(hot.a);
                if hot.c == 0
                    && Some(name) == env.well_known.nat_succ
                    && spine_len >= 1
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    return false;
                }
                if hot.c == 0
                    && env.well_known.nat_bin_op(name).is_some()
                    && spine_len >= 2
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    return false;
                }
                if env.quot_ctor(tc.decl_cutoff).is_some()
                    && ((env.quot_lift(tc.decl_cutoff) == Some(name) && spine_len >= 6)
                        || (env.quot_ind(tc.decl_cutoff) == Some(name) && spine_len >= 5))
                {
                    return false;
                }
                if let Some(rec) = env.get_rec(tc.decl_cutoff, name) {
                    let major_idx = (rec.num_params as usize)
                        + (rec.num_motives as usize)
                        + (rec.num_minors as usize)
                        + (rec.num_indices as usize);
                    if spine_len > major_idx {
                        return false;
                    }
                }
                if mode != DeltaMode::Off {
                    if let Some(decl_id) = env.get_registered(tc.decl_cutoff, name) {
                        match env.arena.get_decl(decl_id) {
                            Decl::Definition {
                                hints,
                                safety: DefinitionSafety::Safe,
                                ..
                            } if mode == DeltaMode::Full
                                || matches!(hints, ReducibilityHints::Abbrev) =>
                            {
                                return false;
                            }
                            Decl::Theorem { .. } if mode == DeltaMode::Full => {
                                return false;
                            }
                            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
                        }
                    }
                }
                return true;
            }
        }
    }
    false
}

/// Full Weak Head Normal Form reduction:
/// beta, zeta (including let-`FVar`s), delta (safe `Definition` and `Theorem`, never `Opaque`,
/// matching official Lean 4 `constant_info::has_value(false)`),
/// iota (including K-like), `Quot`, `Proj` (including `LitStr`), 1+14 native `Nat`, `Nat.succ(LitNat)`.
///
/// Results are memoized in `tc.scratch.whnf_cache` (which MUST ONLY hold full `whnf` results).
pub fn whnf<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::Full, e) {
        return Ok(fast);
    }
    if let Some(&cached) = tc.scratch.whnf_cache.get(&e.0) {
        return Ok(ExprId(cached));
    }
    let session_key = env.session_cache.filter(|_| tc.temp_inds.is_empty()).and_then(|sc| {
        let ce = ClosedExprId::try_from_arena(env.arena, e)?;
        let hot = env.arena.get_expr(e);
        if (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 && hot.tag != ExprTag::LitStr {
            Some((sc, ce))
        } else {
            None
        }
    });
    if let Some((sc, ce)) = session_key {
        if let Some(hit) = sc.get_whnf(ce, tc.current_decl_id) {
            let hit_id = hit.expr_id();
            tc.scratch.whnf_cache.insert(e.0, hit_id.0);
            return Ok(hit_id);
        }
    }
    if let Some(beta_fast) = try_fast_beta_whnf(env, &mut tc, DeltaMode::Full, e) {
        tc.scratch.whnf_cache.insert(e.0, beta_fast.0);
        return Ok(beta_fast);
    }
    let res = eval_and_readback_with_rollback(env, &mut tc, DeltaMode::Full, e)?;
    tc.scratch.whnf_cache.insert(e.0, res.0);
    if tc.temp_inds.is_empty() {
        if let Some((sc, ce)) = session_key {
            if res != e {
                if let Some(cres) = ClosedExprId::try_from_arena(env.arena, res) {
                    sc.insert_whnf(ce, cres, tc.current_decl_id);
                }
            }
        }
    }
    Ok(res)
}

/// Core Weak Head Normal Form reduction (NO head delta unfolding of `Definition`):
/// performs beta, zeta (including let-`FVar`s), iota (including K-like), `Quot`, `Proj`,
/// 1+14 native `Nat`, and `Nat.succ(LitNat)`.
///
/// NEVER reads or writes `tc.scratch.whnf_cache`.
pub fn whnf_core<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf_core")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::Off, e) {
        return Ok(fast);
    }
    if let Some(beta_fast) = try_fast_beta_whnf(env, &mut tc, DeltaMode::Off, e) {
        return Ok(beta_fast);
    }
    eval_and_readback_with_rollback(env, &mut tc, DeltaMode::Off, e)
}

/// Abbrev-only Weak Head Normal Form reduction:
/// unfolds ONLY `ReducibilityHints::Abbrev` definitions (plus beta/zeta/iota/Quot/Proj/Nat),
/// keeping `Regular`/`Opaque` definitions and `Theorem`s un-unfolded.
///
/// NEVER reads or writes `tc.scratch.whnf_cache`.
pub fn whnf_abbrev<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf_abbrev")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::AbbrevStrict, e) {
        return Ok(fast);
    }
    eval_and_readback_with_rollback(env, &mut tc, DeltaMode::AbbrevStrict, e)
}

/// Reduce a root `Proj` head one projection step: evaluates the projected struct
/// expression under `DeltaMode::Full` so `Proj` extracts its field, then resumes
/// in `DeltaMode::Off` so the extracted field (e.g. `Nat.add`) is NOT unfolded.
#[cfg(test)]
pub(crate) fn whnf_proj_one_step<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf_proj_one_step")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::Off, e) {
        return Ok(fast);
    }
    eval_and_readback_with_rollback_impl(env, &mut tc, DeltaMode::Off, e, true)
}

/// Single delta-unfolding step for safe `Decl::Definition` and `Decl::Theorem` heads.
/// Never unfolds `Decl::Opaque`, `Decl::Axiom`, `Constructor`, `Inductive`,
/// `Recursor`, or `Quot` (matching official Lean 4 `constant_info::has_value(false)`).
/// Uses `DeclMeta::used_args` / `lam_arity` to peel leading lambdas and skip dead arguments.
pub fn unfold_definition_step<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<Option<ExprId>, KernelError> {
    let expr_mark = tc.scratch.expr_buf.len();
    let lvl_mark = tc.scratch.level_buf.len();
    let res = unfold_definition_step_inner(env, tc, e, expr_mark);
    tc.scratch.expr_buf.truncate(expr_mark);
    tc.scratch.level_buf.truncate(lvl_mark);
    res
}

fn unfold_definition_step_inner<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
    expr_mark: usize,
) -> Result<Option<ExprId>, KernelError> {
    let head = unwrap_app_spine_into(&tc.pool, e, &mut tc.scratch.expr_buf)?;
    let args_end = tc.scratch.expr_buf.len();
    let args_len = args_end - expr_mark;
    let Some(hot) = tc.pool.get_expr(head) else {
        return Err(KernelError::new(
            "INVALID_EXPR",
            format!("ExprId({}) out of bounds", head.0),
        ));
    };
    if hot.tag != ExprTag::Const {
        return Ok(None);
    }

    let name = NameId(hot.a);
    let Some(decl_id) = env.get_registered(tc.decl_cutoff, name) else {
        return Ok(None);
    };

    let (level_params, val) = match env.arena.get_decl(decl_id) {
        Decl::Definition {
            level_params,
            val,
            safety: DefinitionSafety::Safe,
            ..
        }
        | Decl::Theorem {
            level_params, val, ..
        } => (level_params.as_ref(), *val),
        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => return Ok(None),
    };

    let ls_id = {
        let ls = tc
            .pool
            .get_const_levels(head)
            .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid Const level slice"))?;
        if ls.len() != level_params.len() {
            return Err(KernelError::new(
                "CONST_LEVEL_ARITY",
                format!(
                    "constant {} expects {} universe args, got {}",
                    env.arena.format_name(name),
                    level_params.len(),
                    ls.len()
                ),
            ));
        }
        tc.scratch.nbe_levels.intern_levels(ls)
    };

    if args_len == 0 {
        let view = tc.scratch.nbe_levels.get_levels(ls_id);
        return Ok(Some(tc.pool.subst_levels(val, level_params, view.as_slice())));
    }

    let meta = env.arena.get_decl_meta(decl_id);
    let tracked = (meta.lam_arity as usize).min(64);

    if tracked > 0 && args_len >= tracked {
        let mut body = tc.pool.strip_mdata(val);
        let mut peeled = 0usize;
        while peeled < tracked {
            let bhot = tc.pool.get_expr(body).ok_or_else(|| {
                KernelError::new("INVALID_EXPR", "invalid ExprId in definition body")
            })?;
            if bhot.tag == ExprTag::Lam {
                body = tc.pool.strip_mdata(ExprId(bhot.b));
                peeled += 1;
            } else {
                break;
            }
        }
        if peeled == tracked {
            let view = tc.scratch.nbe_levels.get_levels(ls_id);
            let inst_body = tc.pool.subst_levels(body, level_params, view.as_slice());
            // `#0` corresponds to `args[tracked - 1]`, `#(tracked - 1)` to `args[0]`.
            let dummy_unused = tc.pool.mk_sort(LevelId::ZERO);
            let rev_mark = tc.scratch.expr_buf.len();
            for i in (0..tracked).rev() {
                let v = if ((meta.used_args >> i) & 1) == 0 {
                    dummy_unused
                } else {
                    tc.scratch.expr_buf[expr_mark + i]
                };
                tc.scratch.expr_buf.push(v);
            }
            let mut res = tc
                .pool
                .instantiate_bvars(inst_body, &tc.scratch.expr_buf[rev_mark..]);
            for &extra in &tc.scratch.expr_buf[expr_mark + tracked..args_end] {
                res = tc.pool.mk_app(res, extra);
            }
            return Ok(Some(res));
        }
    }

    let view = tc.scratch.nbe_levels.get_levels(ls_id);
    let mut res = tc.pool.subst_levels(val, level_params, view.as_slice());
    for &arg in &tc.scratch.expr_buf[expr_mark..args_end] {
        res = tc.pool.mk_app(res, arg);
    }
    Ok(Some(res))
}

// ============================================================================
// Level Slice & Substitution Helpers on `NbeLevelStore`
// ============================================================================

#[inline]
pub(crate) fn with_name_slice_from_levels<R>(
    store: &NbeLevelStore,
    lp: LevelSliceId,
    f: impl FnOnce(&[NameId]) -> R,
) -> R {
    let view = store.get_levels(lp);
    let p_slice = view.as_slice();
    let n = p_slice.len();
    if n <= 16 {
        let mut arr = [NameId::ANONYMOUS; 16];
        for (dst, &l) in arr[..n].iter_mut().zip(p_slice.iter()) {
            *dst = NameId(l.0);
        }
        f(&arr[..n])
    } else {
        let vec: Vec<NameId> = p_slice.iter().map(|l| NameId(l.0)).collect();
        f(&vec)
    }
}

#[inline]
pub(crate) fn subst_level_with_id(
    pool: &mut ExprPool<'_>,
    store: &NbeLevelStore,
    lvl: LevelId,
    lsubst: LevelSubstId,
) -> LevelId {
    if lsubst.is_empty() {
        return lvl;
    }
    let (lp, la) = store.get_subst(lsubst);
    let a_view = store.get_levels(la);
    let a_slice = a_view.as_slice();
    with_name_slice_from_levels(store, lp, |params| {
        pool.levels.instantiate_level_params(lvl, params, a_slice)
    })
}

#[inline]
fn inst_single_level_fast(
    pool: &mut ExprPool<'_>,
    l: LevelId,
    p_arr: &[NameId],
    a_arr: &[LevelId],
) -> LevelId {
    if l == LevelId::ZERO {
        return LevelId::ZERO;
    }
    match pool.levels.get(l) {
        LevelNode::Zero => LevelId::ZERO,
        LevelNode::Param(p) => {
            for i in 0..p_arr.len() {
                if p_arr[i] == p {
                    return a_arr[i];
                }
            }
            l
        }
        LevelNode::Succ(_) | LevelNode::Max(..) | LevelNode::IMax(..) => pool.levels.instantiate_level_params(l, p_arr, a_arr),
    }
}

fn inst_const_levels_id(
    pool: &mut ExprPool<'_>,
    store: &mut NbeLevelStore,
    expr: ExprId,
    lsubst: LevelSubstId,
) -> Result<LevelSliceId, KernelError> {
    let raw_ls = pool
        .get_const_levels(expr)
        .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid Const level slice"))?;
    let rn = raw_ls.len();
    if rn == 0 {
        return Ok(EMPTY_LEVEL_SLICE);
    }
    if lsubst.is_empty() {
        return Ok(store.intern_levels(raw_ls));
    }
    let (lp, la) = store.get_subst(lsubst);
    let p_view = store.get_levels(lp);
    let a_view = store.get_levels(la);
    let p_slice = p_view.as_slice();
    let a_slice = a_view.as_slice();
    let pn = p_slice.len().min(a_slice.len());
    if pn == 0 {
        return Ok(store.intern_levels(raw_ls));
    }
    // Ultra-hot 1-level / 1-param fast path (zero array copies, zero buffer writes).
    if rn == 1 && pn == 1 {
        let l0 = raw_ls[0];
        let p0 = NameId(p_slice[0].0);
        let a0 = a_slice[0];
        let out0 = inst_single_level_fast(pool, l0, &[p0], &[a0]);
        return Ok(store.intern_levels(&[out0]));
    }
    if rn <= 16 && pn <= 16 {
        let mut raw_arr = [LevelId::ZERO; 16];
        raw_arr[..rn].copy_from_slice(raw_ls);
        let mut p_arr = [NameId::ANONYMOUS; 16];
        for (dst, &l) in p_arr[..pn].iter_mut().zip(p_slice[..pn].iter()) {
            *dst = NameId(l.0);
        }
        let mut a_arr = [LevelId::ZERO; 16];
        a_arr[..pn].copy_from_slice(&a_slice[..pn]);
        let mut out_arr = [LevelId::ZERO; 16];
        for i in 0..rn {
            out_arr[i] = inst_single_level_fast(pool, raw_arr[i], &p_arr[..pn], &a_arr[..pn]);
        }
        Ok(store.intern_levels(&out_arr[..rn]))
    } else {
        let raw_vec = raw_ls.to_vec();
        let p_vec: Vec<NameId> = p_slice[..pn].iter().map(|l| NameId(l.0)).collect();
        let a_vec = a_slice[..pn].to_vec();
        let mut out_vec = Vec::with_capacity(rn);
        for l in raw_vec {
            out_vec.push(pool.levels.instantiate_level_params(l, &p_vec, &a_vec));
        }
        Ok(store.intern_levels(&out_vec))
    }
}

fn inst_const_levels_from_params(
    pool: &mut ExprPool<'_>,
    store: &mut NbeLevelStore,
    expr: ExprId,
    level_params: &[NameId],
    const_ls: LevelSliceId,
) -> Result<LevelSliceId, KernelError> {
    let raw_ls = pool
        .get_const_levels(expr)
        .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid Const level slice"))?;
    let rn = raw_ls.len();
    if rn == 0 {
        return Ok(EMPTY_LEVEL_SLICE);
    }
    if level_params.is_empty() || const_ls.is_empty() {
        return Ok(store.intern_levels(raw_ls));
    }
    let a_view = store.get_levels(const_ls);
    let a_slice = a_view.as_slice();
    let pn = level_params.len().min(a_slice.len());
    if pn == 0 {
        return Ok(store.intern_levels(raw_ls));
    }
    if rn <= 16 && pn <= 16 {
        let mut raw_arr = [LevelId::ZERO; 16];
        raw_arr[..rn].copy_from_slice(raw_ls);
        let mut a_arr = [LevelId::ZERO; 16];
        a_arr[..pn].copy_from_slice(&a_slice[..pn]);
        let mut out_arr = [LevelId::ZERO; 16];
        for i in 0..rn {
            out_arr[i] = inst_single_level_fast(pool, raw_arr[i], &level_params[..pn], &a_arr[..pn]);
        }
        Ok(store.intern_levels(&out_arr[..rn]))
    } else {
        let raw_vec = raw_ls.to_vec();
        let a_vec = a_slice[..pn].to_vec();
        let mut out_vec = Vec::with_capacity(rn);
        for l in raw_vec {
            out_vec.push(pool.levels.instantiate_level_params(l, &level_params[..pn], &a_vec));
        }
        Ok(store.intern_levels(&out_vec))
    }
}


mod fast_decl;
mod eval;
mod recursor;
mod readback;
pub(crate) use fast_decl::level_is_always_nonzero;
pub(crate) use fast_decl::get_or_analyze_decl_prop_info;
pub(crate) use fast_decl::level_slices_equiv;
pub(crate) use fast_decl::def_body_reaches_recursive_rec;
pub(crate) use fast_decl::rec_val_is_non_recursive;
pub(crate) use fast_decl::rec_expr_is_non_recursive;
pub(crate) use fast_decl::get_expr_used_bvars;
use fast_decl::*;
pub(crate) use eval::eval_val_to_whnf;
pub(crate) use eval::unfold_val_one_step_whnf_core;
pub(crate) use eval::step_proj_val_once_whnf_core;
use eval::*;
use recursor::*;
pub(crate) use readback::compute_env_len;
pub(crate) use readback::{try_canonical_readback_pair, CANONICAL_READBACK_MEMO_CAP};
pub(crate) use readback::ReadbackScratch;
pub(crate) use readback::unwrap_app_spine_into;
pub(crate) use readback::expand_lit_str;
use readback::*;


#[inline(always)]
fn alloc_val_mode<const INTERN: bool>(tc: &mut TcState<'_>, v: NbeVal) -> ValId {
    if let NbeVal::LitNatSmall(n) = v {
        if n < SMALL_NAT_COUNT as u64 {
            return tc.nbe.alloc_small_nat(n);
        }
    }
    if !INTERN || !tc.scratch.nbe_intern.enabled {
        return tc.nbe.alloc_val(v);
    }
    intern_val(tc, v)
}

#[inline]
pub(crate) fn intern_val(tc: &mut TcState<'_>, v: NbeVal) -> ValId {
    let tables = &mut tc.scratch.nbe_intern;
    let (table, hash) = match v {
        NbeVal::Sort(lvl) => (&mut tables.sort_intern, hash_key(&lvl)),
        NbeVal::LitNatSmall(n) => {
            if n < SMALL_NAT_COUNT as u64 {
                return tc.nbe.alloc_small_nat(n);
            }
            (&mut tables.nat_small_intern, hash_key(&n))
        }
        NbeVal::ConstLazy { name, levels, spine } => {
            (&mut tables.const_intern, hash_key(&(name, levels, spine)))
        }
        NbeVal::Lam { expr, env, lsubst } => {
            (&mut tables.lam_intern, hash_key(&(expr, env, lsubst)))
        }
        NbeVal::Pi { expr, env, lsubst } => {
            (&mut tables.pi_intern, hash_key(&(expr, env, lsubst)))
        }
        NbeVal::NeutralFVar { fvar, spine } => (&mut tables.fvar_intern, hash_key(&(fvar, spine))),
        NbeVal::NeutralBVar { idx, spine } => (&mut tables.bvar_intern, hash_key(&(idx, spine))),
        // Forcing can overwrite a thunk in place. Keep its original key.
        NbeVal::Thunk { expr, env, lsubst, alloc_delta } => {
            if alloc_delta != DeltaMode::Off {
                return tc.nbe.alloc_val(v);
            }
            let key = (expr, env, lsubst);
            let (id, fresh) = tables.thunk_intern.get_or_insert_with(key, || tc.nbe.alloc_val(v));
            if fresh {
                tables.mark_val_interned(id);
            }
            return id;
        }
        // Compare the projected object and tail even for distinct pair handles.
        NbeVal::NeutralProj { struct_name, field_idx, pair } => {
            let NbeSpine { arg: struct_val, prev: spine } = *tc.nbe.get_spine(pair);
            let key = (struct_name, field_idx, struct_val, spine);
            let (id, fresh) = tables.proj_intern.get_or_insert_with(key, || tc.nbe.alloc_val(v));
            if fresh {
                tables.mark_val_interned(id);
            }
            return id;
        }
        NbeVal::MemoConst { .. } | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => {
            return tc.nbe.alloc_val(v);
        }
    };
    let (id, fresh) = table.intern(
        &mut tc.nbe,
        hash as u16,
        |arena, id| *arena.get_val(id) == v,
        |arena| arena.alloc_val(v),
    );
    if fresh {
        tables.mark_val_interned(id);
    }
    id
}

#[inline(always)]
fn alloc_env_mode<const INTERN: bool>(tc: &mut TcState<'_>, frame: NbeEnvFrame) -> EnvId {
    if !INTERN || !tc.scratch.nbe_intern.enabled {
        return tc.nbe.alloc_env(frame);
    }
    intern_env(tc, frame.val, frame.prev, frame.len)
}

#[inline]
pub(crate) fn intern_env(tc: &mut TcState<'_>, val: ValId, prev: EnvId, len: u32) -> EnvId {
    let tables = &mut tc.scratch.nbe_intern;
    let (id, fresh) = tables.env_intern.intern(
        &mut tc.nbe,
        hash_key(&(val, prev)) as u16,
        |arena, id| {
            let node = arena.get_env(id);
            node.val == val && node.prev == prev
        },
        |arena| arena.alloc_env(NbeEnvFrame { val, prev, len }),
    );
    if fresh {
        tables.mark_env_interned(id);
    }
    id
}

#[inline(always)]
fn alloc_spine_mode<const INTERN: bool>(tc: &mut TcState<'_>, sp: NbeSpine) -> SpineId {
    if !INTERN || !tc.scratch.nbe_intern.enabled {
        return tc.nbe.alloc_spine(sp);
    }
    intern_spine(tc, sp.arg, sp.prev)
}

#[inline]
pub(crate) fn intern_spine(tc: &mut TcState<'_>, arg: ValId, prev: SpineId) -> SpineId {
    let tables = &mut tc.scratch.nbe_intern;
    let (id, fresh) = tables.spine_intern.intern(
        &mut tc.nbe,
        hash_key(&(arg, prev)) as u16,
        |arena, id| {
            let node = arena.get_spine(id);
            node.arg == arg && node.prev == prev
        },
        |arena| arena.alloc_spine(NbeSpine { arg, prev }),
    );
    if fresh {
        tables.mark_spine_interned(id);
    }
    id
}

/// Re-interns a stuck `NbeVal` DAG produced during a `DeltaMode::Full` sub-reduction
/// (where `nbe_intern.enabled` was `false`) into `tc.scratch.nbe_intern` upon returning
/// to `DeltaMode::Off` inside `is_def_eq_val_loop`.
///
/// Restores DAG sharing across repeated reductions of identical symbolic terms (e.g.,
/// `BitVec.msb` / `Nat.shiftRight _ 63` in `Init.Data.SInt.Bitwise`), turning exponential
/// tree comparisons into O(1) `ValId` equality hits. Uses generation-stamped interned
/// marks so already-interned sub-DAGs are skipped in O(1).
pub(super) fn reintern_val_dag(tc: &mut TcState<'_>, root: ValId) -> ValId {
    if !tc.scratch.nbe_intern.enabled || tc.scratch.nbe_intern.is_val_interned(root) {
        return root;
    }
    match *tc.nbe.get_val(root) {
        NbeVal::Sort(_)
        | NbeVal::LitNatSmall(_)
        | NbeVal::ConstLazy {
            spine: EMPTY_SPINE, ..
        }
        | NbeVal::NeutralFVar {
            spine: EMPTY_SPINE, ..
        }
        | NbeVal::NeutralBVar {
            spine: EMPTY_SPINE, ..
        } => return intern_val(tc, *tc.nbe.get_val(root)),
        NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => {
            tc.scratch.nbe_intern.mark_val_interned(root);
            return root;
        }
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::Thunk { .. } => {}
    }

    let mut work = tc.scratch.nbe_intern.reintern.take().unwrap_or_default();
    if tc.nbe.reintern_dirty() || !work.valid {
        work.clear();
    }
    let result = work.walk(tc, root, 262_144);
    work.finish();
    tc.nbe.mark_reintern_clean();
    tc.scratch.nbe_intern.reintern = Some(work);
    result
}

/// One entry per local handle within a stable interning generation.
/// Never discard a child mapping until its parents have been processed.
/// An unusually high handle goes into the sparse table instead of forcing
/// a vector proportional to the size of the entire worker arena.
#[derive(Debug)]
struct ReinternMemo<T> {
    dense: Vec<(u32, T)>,
    sparse: FxHashMap<u32, T>,
    stamp: u32,
}

impl<T: Copy + Default> Default for ReinternMemo<T> {
    fn default() -> Self {
        Self {
            dense: Vec::new(),
            sparse: FxHashMap::default(),
            stamp: 1,
        }
    }
}

impl<T: Copy + Default> ReinternMemo<T> {
    // At most 4 MiB of indexed entries for each of the three handle types.
    const LIMIT: usize = 1 << 19;

    #[inline(always)]
    fn get(&self, key: u32) -> Option<T> {
        if (key as usize) >= Self::LIMIT {
            return self.sparse.get(&key).copied();
        }
        self.dense
            .get(key as usize)
            .and_then(|&(stamp, v)| (stamp == self.stamp).then_some(v))
    }

    #[inline(always)]
    fn insert(&mut self, key: u32, value: T) {
        if (key as usize) >= Self::LIMIT {
            self.sparse.insert(key, value);
            return;
        }
        let idx = key as usize;
        if idx >= self.dense.len() {
            self.dense
                .resize((idx + 1).next_power_of_two(), (0, T::default()));
        }
        self.dense[idx] = (self.stamp, value);
    }

    fn shrink(&mut self) {
        if self.dense.capacity() > 16384 {
            self.dense = Vec::new();
        }
        if self.sparse.capacity() > 1024 {
            self.sparse = FxHashMap::default();
        }
    }

    fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.dense.clear();
            self.stamp = 1;
        }
        self.sparse.clear();
    }
}

#[derive(Debug, Default)]
struct ReinternScratch {
    valid: bool,
    vals: ReinternMemo<ValId>,
    envs: ReinternMemo<EnvId>,
    spines: ReinternMemo<SpineId>,
    stack: Vec<ReinternFrame>,
    projected: Vec<ValId>,
}

#[derive(Debug)]
enum ReinternFrame {
    Closure(ValId),
    ClosureProj {
        id: ValId,
        mask: u64,
        needed: u32,
        start: u32,
        done: u32,
    },
    Head(ValId),
    Projection(ValId, ValId),
    Project(ValId, SpineId),
    EnvTail(EnvId, ValId),
    EnvValue(EnvId, EnvId),
    SpineTail(SpineId, ValId),
    SpineArg(SpineId, SpineId),
}

impl ReinternScratch {
    fn clear(&mut self) {
        self.valid = false;
        self.vals.clear();
        self.envs.clear();
        self.spines.clear();
        self.stack.clear();
        self.projected.clear();
    }

    fn shrink(&mut self) {
        self.valid = false;
        self.vals.shrink();
        self.envs.shrink();
        self.spines.shrink();
        if self.stack.capacity() > 512 {
            self.stack = Vec::new();
        }
        if self.projected.capacity() > 512 {
            self.projected = Vec::new();
        }
    }

    // Successive stuck reductions can return overlapping DAGs. Reuse exact
    // postorder translations until a mapped thunk write, rollback, or GC.
    // On budget exit, keep already-completed subgraphs and clear only pending stacks.
    fn finish(&mut self) {
        self.valid = true;
        self.stack.clear();
        if self.stack.capacity() > 512 {
            self.stack = Vec::new();
        }
        self.projected.clear();
        if self.projected.capacity() > 512 {
            self.projected = Vec::new();
        }
    }

    #[inline]
    fn intern_closure(tc: &mut TcState<'_>, id: ValId, env: EnvId) -> ValId {
        let val = match *tc.nbe.get_val(id) {
            NbeVal::Lam { expr, lsubst, .. } => NbeVal::Lam { expr, lsubst, env },
            NbeVal::Pi { expr, lsubst, .. } => NbeVal::Pi { expr, lsubst, env },
            NbeVal::Thunk { expr, lsubst, .. } => NbeVal::Thunk {
                expr,
                lsubst,
                env,
                alloc_delta: DeltaMode::Off,
            },
            NbeVal::Sort(_)
            | NbeVal::LitNatSmall(_)
            | NbeVal::LitNatBig(_)
            | NbeVal::LitStr(_)
            | NbeVal::ConstLazy { .. }
            | NbeVal::MemoConst { .. }
            | NbeVal::NeutralFVar { .. }
            | NbeVal::NeutralBVar { .. }
            | NbeVal::NeutralProj { .. } => unreachable!("closure frame"),
        };
        intern_val(tc, val)
    }

    // Descend in the original order (tail before argument). A parent takes
    // the returned handle directly, so only repeated visits need the memo.
    fn walk(&mut self, tc: &mut TcState<'_>, root: ValId, mut remaining: usize) -> ValId {
        use ReinternFrame::*;
        enum Node {
            Val(ValId),
            Env(EnvId),
            Spine(SpineId),
        }
        // Projections of different closures may reference the same env. Bound
        // their total cost separately, then fall back to the shared env walk.
        let mut projection_left = remaining;
        let mut next = Node::Val(root);
        'visit: loop {
            let mut result = match next {
                Node::Val(id) if tc.scratch.nbe_intern.is_val_interned(id) => Node::Val(id),
                Node::Env(id) if tc.scratch.nbe_intern.is_env_interned(id) => Node::Env(id),
                Node::Spine(id) if tc.scratch.nbe_intern.is_spine_interned(id) => Node::Spine(id),
                Node::Val(id) => {
                    if let Some(v) = self.vals.get(id.0) {
                        Node::Val(v)
                    } else {
                        if remaining == 0 {
                            return root;
                        }
                        remaining -= 1;
                        let val = *tc.nbe.get_val(id);
                        match val {
                            NbeVal::Sort(_) | NbeVal::LitNatSmall(_) => {
                                let v = intern_val(tc, val);
                                self.vals.insert(id.0, v);
                                Node::Val(v)
                            }
                            NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => {
                                tc.scratch.nbe_intern.mark_val_interned(id);
                                Node::Val(id)
                            }
                            NbeVal::ConstLazy { spine, .. }
                            | NbeVal::MemoConst { spine, .. }
                            | NbeVal::NeutralFVar { spine, .. }
                            | NbeVal::NeutralBVar { spine, .. } => {
                                self.stack.push(Head(id));
                                next = Node::Spine(spine);
                                continue;
                            }
                            NbeVal::Lam { expr, env, .. }
                            | NbeVal::Pi { expr, env, .. }
                            | NbeVal::Thunk { expr, env, .. } => {
                                // A few referenced variables can retain an entire recursion tree.
                                // Only project environments with an exact mask and no unbound
                                // indices, since changing their length shifts loose variables.
                                if env != EMPTY_ENV {
                                    let len = tc.nbe.get_env(env).len;
                                    if let Some(mask) = get_expr_used_bvars(tc, expr) {
                                        let needed = 64 - mask.leading_zeros();
                                        if needed <= len
                                            && mask.count_ones() < len
                                            && needed as usize <= projection_left
                                        {
                                            projection_left -= needed as usize;
                                            if needed == 0 {
                                                let v = Self::intern_closure(tc, id, EMPTY_ENV);
                                                self.vals.insert(id.0, v);
                                                // Fall through to continuation loop with Node::Val(v).
                                                Node::Val(v)
                                            } else {
                                                let start = self.projected.len() as u32;
                                                let mut cur = env;
                                                for i in 0..needed {
                                                    let frame = *tc.nbe.get_env(cur);
                                                    if mask & (1u64 << i) != 0 {
                                                        self.projected.push(frame.val);
                                                    }
                                                    cur = frame.prev;
                                                }
                                                let first = self.projected[start as usize];
                                                self.stack.push(ClosureProj {
                                                    id,
                                                    mask,
                                                    needed,
                                                    start,
                                                    done: 0,
                                                });
                                                next = Node::Val(first);
                                                continue;
                                            }
                                        } else {
                                            self.stack.push(Closure(id));
                                            next = Node::Env(env);
                                            continue;
                                        }
                                    } else {
                                        self.stack.push(Closure(id));
                                        next = Node::Env(env);
                                        continue;
                                    }
                                } else {
                                    self.stack.push(Closure(id));
                                    next = Node::Env(env);
                                    continue;
                                }
                            }
                            NbeVal::NeutralProj { pair, .. } => {
                                let sp = *tc.nbe.get_spine(pair);
                                self.stack.push(Projection(id, sp.arg));
                                next = Node::Spine(sp.prev);
                                continue;
                            }
                        }
                    }
                }
                Node::Env(id) => {
                    if let Some(e) = self.envs.get(id.0) {
                        Node::Env(e)
                    } else {
                        if remaining == 0 {
                            return root;
                        }
                        remaining -= 1;
                        let fr = *tc.nbe.get_env(id);
                        self.stack.push(EnvTail(id, fr.val));
                        next = Node::Env(fr.prev);
                        continue;
                    }
                }
                Node::Spine(id) => {
                    if let Some(s) = self.spines.get(id.0) {
                        Node::Spine(s)
                    } else {
                        if remaining == 0 {
                            return root;
                        }
                        remaining -= 1;
                        let sp = *tc.nbe.get_spine(id);
                        self.stack.push(SpineTail(id, sp.arg));
                        next = Node::Spine(sp.prev);
                        continue;
                    }
                }
            };
            loop {
                result = match (self.stack.pop(), result) {
                    (None, Node::Val(v)) => return v,
                    (Some(EnvTail(id, arg)), Node::Env(prev)) => {
                        self.stack.push(EnvValue(id, prev));
                        next = Node::Val(arg);
                        continue 'visit;
                    }
                    (Some(EnvValue(id, prev)), Node::Val(v)) => {
                        let len = tc.nbe.get_env(id).len;
                        let e = intern_env(tc, v, prev, len);
                        self.envs.insert(id.0, e);
                        Node::Env(e)
                    }
                    (Some(SpineTail(id, arg)), Node::Spine(prev)) => {
                        self.stack.push(SpineArg(id, prev));
                        next = Node::Val(arg);
                        continue 'visit;
                    }
                    (Some(SpineArg(id, prev)), Node::Val(v)) => {
                        let s = intern_spine(tc, v, prev);
                        self.spines.insert(id.0, s);
                        Node::Spine(s)
                    }
                    (Some(Projection(id, obj)), Node::Spine(spine)) => {
                        self.stack.push(Project(id, spine));
                        next = Node::Val(obj);
                        continue 'visit;
                    }
                    (Some(Project(id, spine)), Node::Val(obj)) => {
                        let NbeVal::NeutralProj { struct_name, field_idx, .. } = *tc.nbe.get_val(id)
                        else {
                            unreachable!("projection frame");
                        };
                        let v = alloc_projection(tc, struct_name, field_idx, obj, spine, true);
                        self.vals.insert(id.0, v);
                        Node::Val(v)
                    }
                    (Some(Head(id)), Node::Spine(spine)) => {
                        let val = match *tc.nbe.get_val(id) {
                            NbeVal::ConstLazy { name, levels, .. }
                            | NbeVal::MemoConst { name, levels, .. } => {
                                NbeVal::ConstLazy { name, levels, spine }
                            }
                            NbeVal::NeutralFVar { fvar, .. } => NbeVal::NeutralFVar { fvar, spine },
                            NbeVal::NeutralBVar { idx, .. } => NbeVal::NeutralBVar { idx, spine },
                            NbeVal::Sort(_)
                            | NbeVal::LitNatSmall(_)
                            | NbeVal::LitNatBig(_)
                            | NbeVal::LitStr(_)
                            | NbeVal::Lam { .. }
                            | NbeVal::Pi { .. }
                            | NbeVal::Thunk { .. }
                            | NbeVal::NeutralProj { .. } => unreachable!("application frame"),
                        };
                        let v = intern_val(tc, val);
                        self.vals.insert(id.0, v);
                        Node::Val(v)
                    }
                    (Some(Closure(id)), Node::Env(env)) => {
                        let v = Self::intern_closure(tc, id, env);
                        self.vals.insert(id.0, v);
                        Node::Val(v)
                    }
                    (
                        Some(ClosureProj {
                            id,
                            mask,
                            needed,
                            start,
                            done,
                        }),
                        Node::Val(mapped),
                    ) => {
                        self.projected[(start + done) as usize] = mapped;
                        let next_done = done + 1;
                        if ((start + next_done) as usize) < self.projected.len() {
                            let next_val = self.projected[(start + next_done) as usize];
                            self.stack.push(ClosureProj {
                                id,
                                mask,
                                needed,
                                start,
                                done: next_done,
                            });
                            next = Node::Val(next_val);
                            continue 'visit;
                        }
                        let mut e = EMPTY_ENV;
                        for i in (0..needed).rev() {
                            let val = if mask & (1u64 << i) != 0 {
                                self.projected.pop().expect("projected live slot")
                            } else {
                                // Keep the de Bruijn indices of live slots. The highest
                                // bit is live, so a hole always has a preceding frame.
                                tc.nbe.get_env(e).val
                            };
                            e = intern_env(tc, val, e, needed - i);
                        }
                        debug_assert_eq!(self.projected.len(), start as usize);
                        let v = Self::intern_closure(tc, id, e);
                        self.vals.insert(id.0, v);
                        Node::Val(v)
                    }
                    _ => unreachable!("mismatched reintern continuation"),
                };
            }
        }
    }
}

#[inline]
pub(crate) fn intern_expr_to_val(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    expr: ExprId,
) -> Result<ValId, KernelError> {
    let clean = tc.pool.strip_mdata(expr);
    alloc_lazy_arg::<true>(
        env,
        tc,
        clean,
        EMPTY_ENV,
        0,
        EMPTY_LEVEL_SUBST,
        DeltaMode::Off,
    )
}

#[inline]
pub(crate) fn intern_thunk_with_env(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    expr: ExprId,
    env_id: EnvId,
    env_len: u32,
    lsubst: LevelSubstId,
) -> Result<ValId, KernelError> {
    let clean = tc.pool.strip_mdata(expr);
    alloc_lazy_arg::<true>(env, tc, clean, env_id, env_len, lsubst, DeltaMode::Off)
}

#[inline]
pub(crate) fn apply_val_to_arg_intern(
    tc: &mut TcState<'_>,
    fun_val: ValId,
    arg_val: ValId,
) -> Option<ValId> {
    let arg_sp = intern_spine(tc, arg_val, EMPTY_SPINE);
    match *tc.nbe.get_val(fun_val) {
        NbeVal::ConstLazy {
            name,
            levels,
            spine,
        }
        | NbeVal::MemoConst {
            name,
            levels,
            spine,
            ..
        } => {
            let (combined, _) = concat_spines_mode::<true>(tc, spine, arg_sp, 1);
            Some(intern_val(
                tc,
                NbeVal::ConstLazy {
                    name,
                    levels,
                    spine: combined,
                },
            ))
        }
        NbeVal::NeutralFVar { fvar, spine } => {
            let (combined, _) = concat_spines_mode::<true>(tc, spine, arg_sp, 1);
            Some(intern_val(
                tc,
                NbeVal::NeutralFVar {
                    fvar,
                    spine: combined,
                },
            ))
        }
        NbeVal::NeutralBVar { idx, spine } => {
            let (combined, _) = concat_spines_mode::<true>(tc, spine, arg_sp, 1);
            Some(intern_val(
                tc,
                NbeVal::NeutralBVar {
                    idx,
                    spine: combined,
                },
            ))
        }
        NbeVal::NeutralProj { struct_name, field_idx, pair } => {
            let NbeSpine { arg: struct_val, prev: spine } = *tc.nbe.get_spine(pair);
            let (combined, _) = concat_spines_mode::<true>(tc, spine, arg_sp, 1);
            Some(alloc_projection(tc, struct_name, field_idx, struct_val, combined, true))
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => None,
    }
}

#[inline]
pub(crate) fn readback_val_public<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    root_val: ValId,
) -> Result<ExprId, KernelError> {
    readback_val(env, tc, root_val)
}

#[inline]
fn get_val_slice(buf: &[ValId], slice: ValSliceRef) -> &[ValId] {
    if slice.len == 0 {
        return &[];
    }
    let s = slice.start as usize;
    &buf[s..s + slice.len as usize]
}

#[inline]
pub(crate) fn compute_spine_len(tc: &TcState<'_>, mut spine: SpineId) -> u32 {
    let mut len = 0u32;
    while spine != EMPTY_SPINE {
        spine = tc.nbe.get_spine(spine).prev;
        len += 1;
    }
    len
}

#[inline]
pub(crate) fn push_spine_to_val_buf(tc: &mut TcState<'_>, mut spine: SpineId) -> ValSliceRef {
    if spine == EMPTY_SPINE {
        return EMPTY_VAL_SLICE;
    }
    let start = u32::try_from(tc.scratch.val_buf.len()).expect("ScratchArena::val_buf overflow");
    while spine != EMPTY_SPINE {
        let node = *tc.nbe.get_spine(spine);
        tc.scratch.val_buf.push(node.arg);
        spine = node.prev;
    }
    let len = u32::try_from(tc.scratch.val_buf.len() - start as usize)
        .expect("ValSliceRef length overflow");
    ValSliceRef { start, len }
}

#[inline]
fn push_spine_from_val_slice(
    nbe: &mut NbeArena,
    mut base: SpineId,
    slice: &[ValId],
) -> SpineId {
    for &v in slice.iter().rev() {
        base = nbe.alloc_spine(NbeSpine { arg: v, prev: base });
    }
    base
}

#[inline]
fn push_spine_from_val_slice_mode<const INTERN: bool>(
    tc: &mut TcState<'_>,
    mut base: SpineId,
    start: usize,
    end: usize,
) -> SpineId {
    if !INTERN || !tc.scratch.nbe_intern.enabled {
        return push_spine_from_val_slice(&mut tc.nbe, base, &tc.scratch.val_buf[start..end]);
    }
    for i in (start..end).rev() {
        let arg = tc.scratch.val_buf[i];
        base = intern_spine(tc, arg, base);
    }
    base
}

#[inline]
fn pop_val_slice(val_buf: &mut Vec<ValId>, slice: ValSliceRef) {
    if slice.len > 0 {
        debug_assert!(slice.start as usize <= val_buf.len());
        val_buf.truncate(slice.start as usize);
    }
}

// ============================================================================
// Iterative Explicit-Stack NbE Evaluator
// ============================================================================

#[derive(Copy, Clone)]
enum QuotRedKind {
    Lift,
    Ind,
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
pub enum DeltaMode {
    Off = 0,
    AbbrevNat = 1,
    AbbrevStrict = 2,
    Full = 3,
}

#[derive(Copy, Clone, Debug)]
enum NatArg {
    Small(u64),
    Big(u32),
}

// A suspended evaluator owns a suffix of val_buf. Nested calls restore
// their marks before returning, so only the suffix length has to travel
// with a frame. Recover the slice before pushing any new arguments.
#[derive(Copy, Clone, Debug)]
struct FrameArgs(u32);

impl FrameArgs {
    #[inline]
    fn save(slice: ValSliceRef, buf: &[ValId]) -> Self {
        debug_assert!(slice.len == 0 || slice.start as usize + slice.len as usize == buf.len());
        Self(slice.len)
    }

    #[inline]
    fn restore(self, buf: &[ValId]) -> ValSliceRef {
        if self.0 == 0 {
            return EMPTY_VAL_SLICE;
        }
        let start = u32::try_from(buf.len() - self.0 as usize).expect("ScratchArena::val_buf overflow");
        ValSliceRef { start, len: self.0 }
    }
}

const _: () = assert!(std::mem::size_of::<WhnfFrame>() <= 20);

#[derive(Copy, Clone, Debug)]
enum WhnfFrame {
    MemoThunk {
        thunk_val: ValId,
        spine: SpineId,
        spine_len: u32,
        prev_delta: DeltaMode,
    },
    MemoFVar {
        fvar: FVarId,
        delta_used: DeltaMode,
        spine: SpineId,
        spine_len: u32,
    },
    MemoClosedExpr {
        expr: ExprId,
        delta_used: DeltaMode,
        spine: SpineId,
        spine_len: u32,
    },
    MemoApp {
        gen: u32,
        spine: SpineId,
        spine_len: u32,
    },
    MemoLamNat {
        lam_val: ValId,
        // Keep all 64 bits without imposing eight-byte alignment on every frame.
        arg_nat: [u8; 8],
        prev_expr: ExprId,
    },
    ReduceProj {
        struct_name: NameId,
        field_idx: u32,
        spine: SpineId,
        spine_len: u32,
        prev_delta: DeltaMode,
    },
    NatSucc {
        const_ls: LevelSliceId,
        trailing: ValSliceRef,
        prev_delta: DeltaMode,
    },
    NatBinOp1 {
        op: NativeNatBinOp,
        name: NameId,
        const_ls: LevelSliceId,
        other_arg: ValId,
        arg1_first: bool,
        trailing: FrameArgs,
        prev_delta: DeltaMode,
    },
    NatBinOp2 {
        op: NativeNatBinOp,
        name: NameId,
        const_ls: LevelSliceId,
        // A forced Nat is immutable. Root its value and recover the
        // arithmetic operand only when the other argument is ready.
        first_val: ValId,
        arg1_first: bool,
        trailing: FrameArgs,
        prev_delta: DeltaMode,
    },
    QuotReduce {
        kind: QuotRedKind,
        name: NameId,
        const_ls: LevelSliceId,
        args: ValSliceRef,
        prev_delta: DeltaMode,
    },
    RecursorMajor {
        name: NameId,
        const_ls: LevelSliceId,
        args: FrameArgs,
        major_idx: u32,
        prev_delta: DeltaMode,
    },
    StringExpandRec {
        rec_name: NameId,
        const_ls: LevelSliceId,
        args: FrameArgs,
        major_idx: u32,
        prev_delta: DeltaMode,
    },
    StringExpandProj {
        struct_name: NameId,
        field_idx: u32,
        spine: SpineId,
        spine_len: u32,
        prev_delta: DeltaMode,
    },
}

impl std::fmt::Debug for QuotRedKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuotRedKind::Lift => f.write_str("Lift"),
            QuotRedKind::Ind => f.write_str("Ind"),
        }
    }
}

#[derive(Debug)]
pub(crate) struct WhnfEvalScratch {
    stack: Vec<WhnfFrame>,
    closed_memo: GenMap<DeltaKey, ValId>,
    fvar_memo: GenMap<DeltaKey, ValId>,
    /// Protects outer shared `ValId` thunks from in-place mutation during `DeltaMode::Full`
    /// sub-evaluations inside `is_def_eq_val`, while preserving O(1) sharing across the sub-eval.
    thunk_delta_memo: GenMap<DeltaKey, ValId>,
    /// Canonical value-level memoization for recursive `FastDecl::PeeledBody` applications
    /// (`DeltaMode::Full` only, e.g. `List.brecOn`, `List.brecOn.go`, `List.get?Internal`).
    val_app_memo: AppMemo,
    /// Side-stack holding `ValAppMemoKey` payloads for active `WhnfFrame::MemoApp` frames so
    /// `WhnfFrame` stays compact.
    memo_app_keys: Vec<Prehashed<ValAppMemoKey>>,
    /// Session-local memoization for `SingleRecMinor` `MemoConst` induction hypotheses,
    /// cleared in O(1) before GC so recursive chains never stall ephemeron fixpoint rounds.
    rec_ih_memo: AppMemo,
    /// Ephemeron-GC'd memoization for outermost single-argument `(NbeVal::Lam, LitNatSmall)`
    /// applications (`DeltaMode::Full` only), avoiding redundant walks over shared `brecOn` towers.
    lam_nat_memo: GenMap<(ValId, u64), ValId>,
    /// `ExprId` of the currently active `WhnfFrame::MemoLamNat` closure (or `u32::MAX` if none),
    /// suppressing inner self-recursive cache pollution (e.g. `V_2(k-1), V_3(k-2), ...`).
    active_memo_lam_expr: ExprId,
    /// Set to `true` when a root-level `ReduceProj` / `StringExpandProj` frame successfully
    /// extracted a constructor field.
    root_proj_extracted: bool,
    /// Conservative admission budget for direct big-literal results in `closed_memo` so a few
    /// huge literals cannot pin gigabytes across collections.
    closed_big_budget_left: u64,
}

const CLOSED_BIG_MEMO_BUDGET: u64 = 4 * 1024 * 1024;

impl WhnfEvalScratch {
    pub(crate) fn new() -> Self {
        Self {
            stack: Vec::with_capacity(64),
            closed_memo: GenMap::with_growable_pow2(1 << 8, 1 << 20),
            fvar_memo: GenMap::with_growable_pow2(1 << 6, 1 << 18),
            thunk_delta_memo: GenMap::with_growable_pow2(1 << 5, 1 << 16),
            val_app_memo: AppMemo::new(1 << 6, 1 << 13),
            memo_app_keys: Vec::with_capacity(16),
            rec_ih_memo: AppMemo::new(1 << 5, 1 << 14),
            lam_nat_memo: GenMap::with_growable_pow2(1 << 6, 1 << 13),
            active_memo_lam_expr: ExprId(u32::MAX),
            root_proj_extracted: false,
            closed_big_budget_left: CLOSED_BIG_MEMO_BUDGET,
        }
    }

    #[inline]
    pub(crate) fn clear_o1(&mut self) {
        self.stack.clear();
        self.closed_memo.clear_o1();
        self.fvar_memo.clear_o1();
        self.thunk_delta_memo.clear_o1();
        self.val_app_memo.clear_o1();
        self.memo_app_keys.clear();
        self.rec_ih_memo.clear_o1();
        self.lam_nat_memo.clear_o1();
        self.active_memo_lam_expr = ExprId(u32::MAX);
        self.root_proj_extracted = false;
        self.closed_big_budget_left = CLOSED_BIG_MEMO_BUDGET;
    }

    pub(crate) fn shrink_if_bloated(&mut self) {
        if self.stack.capacity() > 16_384 {
            self.stack.clear();
            self.stack.shrink_to(4_096);
        }
        if self.memo_app_keys.capacity() > 1_024 {
            self.memo_app_keys.clear();
            self.memo_app_keys.shrink_to(64);
        }
        self.closed_memo.shrink_to_if_gt(1 << 15, 1 << 8);
        self.fvar_memo.shrink_to_if_gt(1 << 13, 1 << 6);
        self.thunk_delta_memo.shrink_to_if_gt(1 << 12, 1 << 5);
        self.val_app_memo.shrink_to_if_gt(1 << 12, 1 << 6);
        self.rec_ih_memo.shrink_to_if_gt(1 << 12, 1 << 5);
        self.lam_nat_memo.shrink_to_if_gt(1 << 12, 1 << 6);
    }
}

/// Keep the entire handle, including the scratch bit. The mode has
/// unused discriminants, so an optional (generation, key, value) slot
/// fits in 16 bytes on x86-64 without a separate presence flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeltaKey {
    id: u32,
    mode: DeltaMode,
}

impl std::hash::Hash for DeltaKey {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        // Preserve the existing hash and probe order, including on growth.
        h.write_u64((u64::from(self.id) << 2) | self.mode as u64);
    }
}

#[inline(always)]
fn closed_memo_key(expr: ExprId, mode: DeltaMode) -> DeltaKey {
    DeltaKey { id: expr.0, mode }
}

#[inline(always)]
fn fvar_memo_key(fvar: FVarId, mode: DeltaMode) -> DeltaKey {
    DeltaKey { id: fvar.0, mode }
}

#[inline(always)]
fn thunk_delta_key(val: ValId, mode: DeltaMode) -> DeltaKey {
    DeltaKey { id: val.0, mode }
}

enum EvalState {
    EvalExpr {
        expr: ExprId,
        env: EnvId,
        env_len: u32,
        lsubst: LevelSubstId,
        spine: SpineId,
        spine_len: u32,
    },
    ApplySpine {
        val: ValId,
        spine: SpineId,
        spine_len: u32,
    },
    ApplyConst {
        name: NameId,
        const_ls: LevelSliceId,
        spine: SpineId,
        spine_len: u32,
    },
    DeltaUnfold {
        name: NameId,
        const_ls: LevelSliceId,
        spine: SpineId,
        spine_len: u32,
    },
    ReturnVal(ValId),
}

#[inline]
pub(crate) fn env_lookup(tc: &TcState<'_>, env: EnvId, idx: u32) -> ValId {
    tc.nbe.envs.lookup(env, idx)
}

#[inline]
fn concat_spines_mode<const INTERN: bool>(
    tc: &mut TcState<'_>,
    first: SpineId,
    second: SpineId,
    second_len: u32,
) -> (SpineId, u32) {
    if first == EMPTY_SPINE {
        return (second, second_len);
    }
    if second == EMPTY_SPINE {
        // Appending no arguments preserves this immutable chain without duplicating nodes.
        let mut len = 0u32;
        let mut cur = first;
        while cur != EMPTY_SPINE {
            len += 1;
            cur = tc.nbe.get_spine(cur).prev;
        }
        return (first, len);
    }
    let n1 = *tc.nbe.get_spine(first);
    if n1.prev == EMPTY_SPINE {
        let sp = alloc_spine_mode::<INTERN>(
            tc,
            NbeSpine {
                arg: n1.arg,
                prev: second,
            },
        );
        return (sp, second_len + 1);
    }
    let n2 = *tc.nbe.get_spine(n1.prev);
    if n2.prev == EMPTY_SPINE {
        let sp2 = alloc_spine_mode::<INTERN>(
            tc,
            NbeSpine {
                arg: n2.arg,
                prev: second,
            },
        );
        let sp1 = alloc_spine_mode::<INTERN>(
            tc,
            NbeSpine {
                arg: n1.arg,
                prev: sp2,
            },
        );
        return (sp1, second_len + 2);
    }
    let mark = tc.scratch.val_buf.len();
    let mut cur = first;
    while cur != EMPTY_SPINE {
        let node = *tc.nbe.get_spine(cur);
        tc.scratch.val_buf.push(node.arg);
        cur = node.prev;
    }
    let end = tc.scratch.val_buf.len();
    let count = (end - mark) as u32;
    let sp = push_spine_from_val_slice_mode::<INTERN>(tc, second, mark, end);
    tc.scratch.val_buf.truncate(mark);
    (sp, second_len + count)
}

#[cfg(test)]
#[inline]
fn concat_spines(
    tc: &mut TcState<'_>,
    first: SpineId,
    second: SpineId,
    second_len: u32,
) -> (SpineId, u32) {
    concat_spines_mode::<false>(tc, first, second, second_len)
}

#[inline]
fn alloc_big_nat_val_mode<const INTERN: bool>(tc: &mut TcState<'_>, b: BigUint) -> ValId {
    if let Some(small) = b.to_u64() {
        return alloc_val_mode::<INTERN>(tc, NbeVal::LitNatSmall(small));
    }
    let idx = tc.scratch.alloc_big_nat(b);
    tc.nbe.alloc_val(NbeVal::LitNatBig(idx))
}

#[inline]
fn alloc_big_nat_val(tc: &mut TcState<'_>, b: BigUint) -> ValId {
    alloc_big_nat_val_mode::<false>(tc, b)
}

#[inline]
fn alloc_nat_val(tc: &mut TcState<'_>, val: NatVal) -> ValId {
    match val {
        NatVal::Small(n) => tc.nbe.alloc_small_nat(n),
        NatVal::Big(b) => alloc_big_nat_val(tc, b),
    }
}

#[inline]
fn canonicalize_nat_result<const INTERN: bool>(tc: &mut TcState<'_>, val: ValId) -> ValId {
    if INTERN && tc.scratch.nbe_intern.enabled {
        let v = *tc.nbe.get_val(val);
        match v {
            NbeVal::LitNatSmall(_) | NbeVal::ConstLazy { .. } => intern_val(tc, v),
            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => val,
        }
    } else {
        val
    }
}

#[inline]
fn val_as_nat_arg(tc: &TcState<'_>, env: &KernelEnv<'_>, val: ValId) -> Option<NatArg> {
    match *tc.nbe.get_val(val) {
        NbeVal::LitNatSmall(n) => Some(NatArg::Small(n)),
        NbeVal::LitNatBig(idx) => Some(NatArg::Big(idx)),
        NbeVal::ConstLazy { name, levels, spine }
            if levels.is_empty()
                && spine == EMPTY_SPINE
                && Some(name) == env.well_known.nat_zero
                && env.is_registered(tc.decl_cutoff, name) =>
        {
            Some(NatArg::Small(0))
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => None,
    }
}

#[inline]
fn eval_nat_succ_arg<const INTERN: bool>(tc: &mut TcState<'_>, arg: NatArg) -> ValId {
    match arg {
        NatArg::Small(n) => match n.checked_add(1) {
            Some(s) => alloc_val_mode::<INTERN>(tc, NbeVal::LitNatSmall(s)),
            None => alloc_big_nat_val_mode::<INTERN>(tc, BigUint::from(u64::MAX as u128 + 1)),
        },
        NatArg::Big(idx) => {
            let res = &tc.scratch.big_nats[idx as usize] + 1u64;
            alloc_big_nat_val_mode::<INTERN>(tc, res)
        }
    }
}

#[inline]
fn is_manifestly_stuck_fvar(tc: &TcState<'_>, val: ValId) -> bool {
    match *tc.nbe.get_val(val) {
        NbeVal::NeutralFVar { .. } => true,
        NbeVal::Thunk { expr, .. } => {
            let clean = tc.pool.strip_mdata(expr);
            matches!(
                tc.pool.get_expr(clean),
                Some(h) if h.tag == ExprTag::FVar
                    && tc.local_ctx.get(FVarId(h.a)).is_none_or(|d| d.val.is_none())
            )
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => false,
    }
}

#[inline]
fn exceeds_subtraction_spine(n: NatArg) -> bool {
    !matches!(n, NatArg::Small(k) if u32::try_from(k).is_ok())
}

#[inline]
fn pending_spine_args(stack: &[WhnfFrame]) -> u32 {
    let mut total: u32 = 0;
    for frame in stack.iter().rev() {
        match *frame {
            WhnfFrame::MemoThunk { spine_len, .. }
            | WhnfFrame::MemoFVar { spine_len, .. }
            | WhnfFrame::MemoClosedExpr { spine_len, .. }
            | WhnfFrame::MemoApp { spine_len, .. } => {
                total = total.saturating_add(spine_len);
                if total >= 2 {
                    return total;
                }
            }
            WhnfFrame::MemoLamNat { .. } => {}
            WhnfFrame::ReduceProj { .. } | WhnfFrame::NatSucc { .. } | WhnfFrame::NatBinOp1 { .. } | WhnfFrame::NatBinOp2 { .. } | WhnfFrame::QuotReduce { .. } | WhnfFrame::RecursorMajor { .. } | WhnfFrame::StringExpandRec { .. } | WhnfFrame::StringExpandProj { .. } => break,
        }
    }
    total
}

#[inline(always)]
fn is_partial_nat_binop(env: &KernelEnv<'_>, tc: &TcState<'_>, val: ValId) -> bool {
    if let NbeVal::ConstLazy { name, spine, .. } = *tc.nbe.get_val(val) {
        if spine == EMPTY_SPINE || tc.nbe.get_spine(spine).prev == EMPTY_SPINE {
            return env.well_known.nat_bin_op(name).is_some();
        }
    }
    false
}

#[inline]
fn is_k_like_shape(rec: &RecursorInfo) -> bool {
    rec.k && rec.rules.len() == 1 && rec.rules[0].nfields == 0 && rec.all.len() == 1
}

#[inline]
fn is_manifest_ctor_thunk(tc: &TcState<'_>, val: ValId, rec: &RecursorInfo) -> bool {
    if !is_k_like_shape(rec) {
        return false;
    }
    let ctor_name = rec.rules[0].ctor;
    let expected_args = rec.num_params;
    let NbeVal::Thunk { expr, .. } = *tc.nbe.get_val(val) else {
        return false;
    };
    let mut cur = tc.pool.strip_mdata(expr);
    let mut n = 0u32;
    for _ in 0..=expected_args {
        let Some(hot) = tc.pool.get_expr(cur) else {
            return false;
        };
        match hot.tag {
            ExprTag::App => {
                n += 1;
                cur = tc.pool.strip_mdata(ExprId(hot.a));
            }
            ExprTag::Const => {
                return NameId(hot.a) == ctor_name && n == expected_args;
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => return false,
        }
    }
    false
}

#[inline]
fn is_already_lit_nat(tc: &TcState<'_>, val: ValId) -> bool {
    match *tc.nbe.get_val(val) {
        NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) => true,
        NbeVal::Thunk { expr, .. } => {
            let clean = tc.pool.strip_mdata(expr);
            matches!(tc.pool.get_expr(clean), Some(h) if h.tag == ExprTag::LitNat)
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) => false,
    }
}

pub(crate) struct DefEqGcRoots<'a> {
    pub(crate) ds: &'a mut defeq::DefEqValScratch,
    pub(crate) cur_v1: ValId,
    pub(crate) cur_v2: ValId,
}

#[inline(always)]
fn alloc_lazy_arg<const INTERN: bool>(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    arg_id: ExprId,
    env_id: EnvId,
    env_len: u32,
    lsubst: LevelSubstId,
    alloc_delta: DeltaMode,
) -> Result<ValId, KernelError> {
    alloc_arg_with::<INTERN>(env, tc, arg_id, env_id, env_len, lsubst, alloc_delta, env_lookup)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn alloc_arg_with<const INTERN: bool>(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    arg_id: ExprId,
    env_id: EnvId,
    env_len: u32,
    lsubst: LevelSubstId,
    alloc_delta: DeltaMode,
    lookup: impl FnOnce(&TcState<'_>, EnvId, u32) -> ValId,
) -> Result<ValId, KernelError> {
    let Some(ah) = tc.pool.get_expr(arg_id) else {
        return Err(KernelError::new(
            "INVALID_EXPR",
            format!("ExprId({}) out of bounds", arg_id.0),
        ));
    };
    let val = match ah.tag {
        ExprTag::BVar if ah.a < env_len => lookup(tc, env_id, ah.a),
        ExprTag::LitNat if ah.c == 0 => {
            let n = ((ah.b as u64) << 32) | (ah.a as u64);
            alloc_val_mode::<INTERN>(tc, NbeVal::LitNatSmall(n))
        }
        ExprTag::LitStr => alloc_val_mode::<INTERN>(tc, NbeVal::LitStr(arg_id)),
        ExprTag::Sort if (ah.flags & expr_flags::HAS_LEVEL_PARAM) == 0 => {
            alloc_val_mode::<INTERN>(tc, NbeVal::Sort(LevelId(ah.a)))
        }
        ExprTag::Lam => {
            let arg_env = if ah.loose_bvar_range == 0 {
                EMPTY_ENV
            } else {
                env_id
            };
            let arg_lsubst = if (ah.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                EMPTY_LEVEL_SUBST
            } else {
                lsubst
            };
            alloc_val_mode::<INTERN>(
                tc,
                NbeVal::Lam {
                    expr: arg_id,
                    env: arg_env,
                    lsubst: arg_lsubst,
                },
            )
        }
        ExprTag::ForallE => {
            let arg_env = if ah.loose_bvar_range == 0 {
                EMPTY_ENV
            } else {
                env_id
            };
            let arg_lsubst = if (ah.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                EMPTY_LEVEL_SUBST
            } else {
                lsubst
            };
            alloc_val_mode::<INTERN>(
                tc,
                NbeVal::Pi {
                    expr: arg_id,
                    env: arg_env,
                    lsubst: arg_lsubst,
                },
            )
        }
        ExprTag::FVar
            if tc
                .local_ctx
                .get(FVarId(ah.a))
                .is_none_or(|d| d.val.is_none()) =>
        {
            alloc_val_mode::<INTERN>(
                tc,
                NbeVal::NeutralFVar {
                    fvar: FVarId(ah.a),
                    spine: EMPTY_SPINE,
                },
            )
        }
        ExprTag::Const
            if (ah.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                && env.get_ctor(tc.decl_cutoff, NameId(ah.a)).is_some() =>
        {
            let ls = if ah.c == 0 {
                EMPTY_LEVEL_SLICE
            } else if let Some(raw_ls) = tc.pool.get_const_levels(arg_id) {
                tc.scratch.nbe_levels.intern_levels(raw_ls)
            } else {
                return Ok(alloc_val_mode::<INTERN>(
                    tc,
                    NbeVal::Thunk {
                        expr: arg_id,
                        env: EMPTY_ENV,
                        lsubst: EMPTY_LEVEL_SUBST,
                        alloc_delta,
                    },
                ));
            };
            alloc_val_mode::<INTERN>(
                tc,
                NbeVal::ConstLazy {
                    name: NameId(ah.a),
                    levels: ls,
                    spine: EMPTY_SPINE,
                },
            )
        }
        ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::LetE | ExprTag::LitNat | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => {
            let arg_env = if ah.loose_bvar_range == 0 {
                EMPTY_ENV
            } else {
                env_id
            };
            let arg_lsubst = if (ah.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                EMPTY_LEVEL_SUBST
            } else {
                lsubst
            };
            alloc_val_mode::<INTERN>(
                tc,
                NbeVal::Thunk {
                    expr: arg_id,
                    env: arg_env,
                    lsubst: arg_lsubst,
                    alloc_delta,
                },
            )
        }
    };
    Ok(val)
}

#[cfg(test)]
fn eval_to_val<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    initial_delta: DeltaMode,
    root_expr: ExprId,
    force_root_proj: bool,
) -> Result<ValId, KernelError> {
    let val_mark = tc.scratch.val_buf.len();
    let previous = tc.nbe.begin_reuse_scope();
    let previous_big = std::mem::take(&mut tc.scratch.big_nat_free);
    let mut collector = gc::Collector::new(tc);
    let mut ws = tc.scratch.take_whnf_eval_scratch();
    let initial_state = EvalState::EvalExpr {
        expr: root_expr,
        env: EMPTY_ENV,
        env_len: 0,
        lsubst: EMPTY_LEVEL_SUBST,
        spine: EMPTY_SPINE,
        spine_len: 0,
    };
    let res = eval_state_to_val::<false>(
        env,
        tc,
        initial_delta,
        initial_state,
        force_root_proj,
        Some(&mut collector),
        &mut ws,
        None,
    );
    tc.scratch.return_whnf_eval_scratch(ws);
    tc.nbe.end_reuse_scope(previous);
    tc.scratch.big_nat_free = previous_big;
    tc.scratch.val_buf.truncate(val_mark);
    res
}

#[inline]
fn is_proj_struct_irreducible(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    struct_name: NameId,
    struct_val: ValId,
) -> bool {
    match *tc.nbe.get_val(struct_val) {
        NbeVal::Sort(_)
        | NbeVal::Lam { .. }
        | NbeVal::Pi { .. }
        | NbeVal::LitNatSmall(_)
        | NbeVal::LitNatBig(_)
        | NbeVal::NeutralFVar { .. }
        | NbeVal::NeutralBVar { .. } => true,
        NbeVal::LitStr(_) => env.well_known.string != Some(struct_name),
        NbeVal::ConstLazy { name, .. } => {
            if let Some(ctor) = env.get_ctor(tc.decl_cutoff, name) {
                return ctor.indep_ind != struct_name;
            }
            if Some(name) == env.well_known.nat_succ
                || env.well_known.nat_bin_op(name).is_some()
                || env.quot_lift(tc.decl_cutoff) == Some(name)
                || env.quot_ind(tc.decl_cutoff) == Some(name)
                || env.get_rec(tc.decl_cutoff, name).is_some()
            {
                return false;
            }
            if let Some(did) = env.get_registered(tc.decl_cutoff, name) {
                return matches!(
                    env.arena.get_decl(did),
                    Decl::Axiom { .. }
                        | Decl::Opaque { .. }
                        | Decl::Inductive(_)
                        | Decl::Quot { .. }
                );
            }
            true
        }
        NbeVal::Thunk { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralProj { .. } => false,
    }
}


#[cfg(test)]
mod tests;

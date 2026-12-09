//! Tier-2 Thread-Local Scratch Expression Pool & `ExprStore` Trait.
//!
//! Bridges the immutable `GlobalArena` (bit 31 = 0) and thread-local scratch
//! expressions (bit 31 = `SCRATCH_EXPR_BIT = 0x8000_0000`), embedding `LevelPool<'a>`.
//! All traversals and substitutions are strictly iterative (explicit heap stacks)
//! and DAG-memoized with O(1) `loose_bvar_range` / `flags` pruning.

use std::hash::{Hash, Hasher};

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::{FxHashMap, FxHasher};

use crate::arena::intern::GlobalArena;
use crate::kernel::level::LevelPool;
use crate::kernel::nat_fast::NatVal;
use crate::types::{
    expr_flags, BinderInfo, ColdBinder, ExprHot, ExprId, ExprTag, FVarId, LevelId, LevelNode,
    NameId,
};

/// Bit 31 of `ExprId.0` distinguishing thread-local scratch IDs from `GlobalArena` IDs.
pub const SCRATCH_EXPR_BIT: u32 = 0x8000_0000;

const MAX_SCRATCH_EXPR_IDX: usize = (!SCRATCH_EXPR_BIT) as usize;
const PROP_FLAGS: u8 = expr_flags::HAS_FVAR | expr_flags::HAS_LEVEL_PARAM;

/// Read-only abstraction over `GlobalArena` and `ExprPool<'a>` keyed by `ExprId` / `LevelId`.
pub trait ExprStore {
    fn get_expr(&self, id: ExprId) -> Option<ExprHot>;
    fn get_const_levels(&self, id: ExprId) -> Option<&[LevelId]>;
    fn get_level(&self, id: LevelId) -> Option<LevelNode>;
    fn get_bignat(&self, id: ExprId) -> Option<&BigUint>;
    fn get_str(&self, id: ExprId) -> Option<&str>;
    fn get_binder(&self, id: ExprId) -> Option<ColdBinder>;
}

impl ExprStore for GlobalArena {
    #[inline]
    fn get_expr(&self, id: ExprId) -> Option<ExprHot> {
        if (id.0 & SCRATCH_EXPR_BIT) != 0 {
            return None;
        }
        self.expr_hot.get(id.0 as usize).copied()
    }

    #[inline]
    fn get_const_levels(&self, id: ExprId) -> Option<&[LevelId]> {
        let hot = <Self as ExprStore>::get_expr(self, id)?;
        if hot.tag != ExprTag::Const {
            return None;
        }
        let start = hot.b as usize;
        let end = start.checked_add(hot.c as usize)?;
        self.cold_levels.get(start..end)
    }

    #[inline]
    fn get_level(&self, id: LevelId) -> Option<LevelNode> {
        self.levels.get(id.0 as usize).copied()
    }

    #[inline]
    fn get_bignat(&self, id: ExprId) -> Option<&BigUint> {
        let hot = <Self as ExprStore>::get_expr(self, id)?;
        if hot.tag == ExprTag::LitNat && hot.c != 0 {
            self.cold_bignats.get((hot.c - 1) as usize)
        } else {
            None
        }
    }

    #[inline]
    fn get_str(&self, id: ExprId) -> Option<&str> {
        let hot = <Self as ExprStore>::get_expr(self, id)?;
        if hot.tag == ExprTag::LitStr {
            self.cold_strings.get(hot.a as usize).map(|s| s.as_ref())
        } else {
            None
        }
    }

    #[inline]
    fn get_binder(&self, id: ExprId) -> Option<ColdBinder> {
        let hot = <Self as ExprStore>::get_expr(self, id)?;
        if matches!(hot.tag, ExprTag::Lam | ExprTag::ForallE) {
            self.cold_binders.get(hot.c as usize).copied()
        } else {
            None
        }
    }
}

/// O(1)-clearable open-addressing hash-consing table for scratch expressions.
/// Stores `(generation, scratch_expr_index)`.
#[derive(Clone, Debug)]
struct ScratchInternTable {
    slots: Vec<(u32, u32)>,
    gen: u32,
    len: usize,
}

impl Default for ScratchInternTable {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            gen: 1,
            len: 0,
        }
    }
}

impl ScratchInternTable {
    #[inline]
    fn clear_o1(&mut self) {
        self.len = 0;
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.gen = 1;
            self.slots.fill((0, 0));
        }
    }

    #[inline]
    fn find(&self, hash: u64, mut eq: impl FnMut(u32) -> bool) -> Option<u32> {
        let cap = self.slots.len();
        if cap == 0 || self.len == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let (g, slot_id) = self.slots[idx];
            if g != self.gen {
                return None;
            }
            if eq(slot_id) {
                return Some(slot_id);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn insert_unique(&mut self, hash: u64, id: u32, rehash_fn: impl Fn(u32) -> u64) {
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            let new_cap = (self.slots.len() * 2).max(64);
            self.grow(new_cap, rehash_fn);
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].0 == self.gen {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (self.gen, id);
        self.len += 1;
    }

    #[cold]
    fn grow(&mut self, new_cap: usize, rehash_fn: impl Fn(u32) -> u64) {
        debug_assert!(new_cap.is_power_of_two());
        let mut new_slots = vec![(0u32, 0u32); new_cap];
        let mask = new_cap - 1;
        let cur_gen = self.gen;
        for &(g, slot_id) in &self.slots {
            if g == cur_gen {
                let h = rehash_fn(slot_id);
                let mut idx = (h as usize) & mask;
                while new_slots[idx].0 == cur_gen {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = (cur_gen, slot_id);
            }
        }
        self.slots = new_slots;
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn dec_loose(r: u16) -> u16 {
    if r == u16::MAX {
        u16::MAX
    } else {
        r.saturating_sub(1)
    }
}

#[inline]
fn hash_expr_u32_1(tag: ExprTag, a: u32) -> u64 {
    mix64(((tag as u64) << 32) | (a as u64))
}

#[inline]
fn hash_expr_u32_2(tag: ExprTag, a: u32, b: u32) -> u64 {
    let lo = ((a as u64) << 32) | (b as u64);
    mix64(lo ^ (tag as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline]
fn hash_expr_u32_3(tag: ExprTag, a: u32, b: u32, c: u32) -> u64 {
    let ab = ((a as u64) << 32) | (b as u64);
    let tc = ((tag as u64) << 32) | (c as u64);
    mix64(ab ^ mix64(tc))
}

#[inline]
fn hash_expr_const(name: NameId, levels: &[LevelId]) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::Const as u8).hash(&mut h);
    name.0.hash(&mut h);
    levels.len().hash(&mut h);
    for &l in levels {
        l.0.hash(&mut h);
    }
    mix64(h.finish())
}

#[inline]
fn hash_expr_let(ty: ExprId, value: ExprId, body: ExprId, non_dep: bool) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LetE as u8).hash(&mut h);
    ty.0.hash(&mut h);
    value.0.hash(&mut h);
    body.0.hash(&mut h);
    (non_dep as u8).hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_expr_nat_u64(v: u64) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitNat as u8).hash(&mut h);
    0u8.hash(&mut h);
    v.hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_expr_nat_big(v: &BigUint) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitNat as u8).hash(&mut h);
    1u8.hash(&mut h);
    v.hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_expr_str(s: &str) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitStr as u8).hash(&mut h);
    s.as_bytes().hash(&mut h);
    mix64(h.finish())
}

/// Two-tier thread-local scratch expression pool over an immutable `GlobalArena`.
#[derive(Debug)]
pub struct ExprPool<'a> {
    arena: &'a GlobalArena,
    pub levels: LevelPool<'a>,
    scratch_exprs: Vec<ExprHot>,
    scratch_cold_levels: Vec<LevelId>,
    scratch_cold_bignats: Vec<BigUint>,
    scratch_cold_strings: Vec<Box<str>>,
    scratch_cold_binders: Vec<ColdBinder>,
    scratch_table: ScratchInternTable,
    // Cache only immutable global results, so entries survive scratch resets.
    // Full child IDs are checked on every hit; direct-map collisions evict only.
    global_app_cache: [(u64, ExprId); 256],
    // Reuse allocation capacity, never substitution results. A nested shift
    // borrows a separate workspace while its caller's memo is still live.
    depth_workspaces: Vec<DepthWorkspace>,
    level_workspace: LevelWorkspace,
}

impl<'a> ExprStore for ExprPool<'a> {
    #[inline]
    fn get_expr(&self, id: ExprId) -> Option<ExprHot> {
        if (id.0 & SCRATCH_EXPR_BIT) == 0 {
            self.arena.expr_hot.get(id.0 as usize).copied()
        } else {
            let idx = (id.0 & !SCRATCH_EXPR_BIT) as usize;
            self.scratch_exprs.get(idx).copied()
        }
    }

    #[inline]
    fn get_const_levels(&self, id: ExprId) -> Option<&[LevelId]> {
        let hot = self.get_expr(id)?;
        if hot.tag != ExprTag::Const {
            return None;
        }
        let start = hot.b as usize;
        let end = start.checked_add(hot.c as usize)?;
        if (id.0 & SCRATCH_EXPR_BIT) == 0 {
            self.arena.cold_levels.get(start..end)
        } else {
            self.scratch_cold_levels.get(start..end)
        }
    }

    #[inline]
    fn get_level(&self, id: LevelId) -> Option<LevelNode> {
        if (id.0 as usize) < self.levels.len() {
            Some(self.levels.get(id))
        } else {
            None
        }
    }

    #[inline]
    fn get_bignat(&self, id: ExprId) -> Option<&BigUint> {
        let hot = self.get_expr(id)?;
        if hot.tag != ExprTag::LitNat || hot.c == 0 {
            return None;
        }
        let idx = (hot.c - 1) as usize;
        if (id.0 & SCRATCH_EXPR_BIT) == 0 {
            self.arena.cold_bignats.get(idx)
        } else {
            self.scratch_cold_bignats.get(idx)
        }
    }

    #[inline]
    fn get_str(&self, id: ExprId) -> Option<&str> {
        let hot = self.get_expr(id)?;
        if hot.tag != ExprTag::LitStr {
            return None;
        }
        let idx = hot.a as usize;
        if (id.0 & SCRATCH_EXPR_BIT) == 0 {
            self.arena.cold_strings.get(idx).map(|s| s.as_ref())
        } else {
            self.scratch_cold_strings.get(idx).map(|s| s.as_ref())
        }
    }

    #[inline]
    fn get_binder(&self, id: ExprId) -> Option<ColdBinder> {
        let hot = self.get_expr(id)?;
        if !matches!(hot.tag, ExprTag::Lam | ExprTag::ForallE) {
            return None;
        }
        let idx = hot.c as usize;
        if (id.0 & SCRATCH_EXPR_BIT) == 0 {
            self.arena.cold_binders.get(idx).copied()
        } else {
            self.scratch_cold_binders.get(idx).copied()
        }
    }
}

impl<'a> ExprPool<'a> {
    /// The immutable arena this pool and its level pool are bound to.
    /// Construct a new pool to use a different arena; numeric IDs and caches
    /// are meaningful only in the arena that assigned them.
    ///
    /// ```compile_fail
    /// use fast_lean_kernel::{arena::intern::GlobalArena, kernel::expr_pool::ExprPool};
    /// let a = GlobalArena::new();
    /// let b = GlobalArena::new();
    /// let mut pool = ExprPool::new(&a);
    /// pool.arena = &b;
    /// ```
    #[inline]
    pub fn arena(&self) -> &'a GlobalArena {
        self.arena
    }

    /// Create a new scratch pool borrowing `arena` and `arena.levels`.
    pub fn new(arena: &'a GlobalArena) -> Self {
        Self::with_levels(arena, LevelPool::from_arena(arena))
    }

    /// Create a scratch pool with an explicitly seeded `LevelPool`.
    pub fn with_levels(arena: &'a GlobalArena, levels: LevelPool<'a>) -> Self {
        Self {
            arena,
            levels,
            scratch_exprs: Vec::new(),
            scratch_cold_levels: Vec::new(),
            scratch_cold_bignats: Vec::new(),
            scratch_cold_strings: Vec::new(),
            scratch_cold_binders: Vec::new(),
            scratch_table: ScratchInternTable::default(),
            global_app_cache: [(0, ExprId::INVALID); 256],
            depth_workspaces: Vec::new(),
            level_workspace: LevelWorkspace::default(),
        }
    }

    /// Number of scratch expressions currently allocated.
    #[inline]
    pub fn scratch_len(&self) -> usize {
        self.scratch_exprs.len()
    }

    /// Clear all scratch expression and level allocations in O(1) (keeping Vec capacities).
    ///
    /// **INVARIANT**: Callers rolling back or clearing scratch expressions MUST also clear
    /// `ScratchArena` caches (`defeq_cache`, `whnf_cache`, `infer_cache`).
    pub fn clear_scratch(&mut self) {
        self.scratch_exprs.clear();
        self.scratch_cold_levels.clear();
        self.scratch_cold_bignats.clear();
        self.scratch_cold_strings.clear();
        self.scratch_cold_binders.clear();
        self.scratch_table.clear_o1();
        self.levels.clear_scratch();
    }

    /// Release excess capacity if a single extreme declaration bloated scratch tables/vectors.
    /// Whenever any scratch table or the embedded `LevelPool` shrinks, all coupled scratch
    /// expression and level tables are cleared together so no dangling cold/level/table index survives.
    pub fn shrink_if_bloated(&mut self) {
        let any_bloated = self.scratch_exprs.capacity() > 65_536
            || self.scratch_cold_levels.capacity() > 65_536
            || self.scratch_cold_bignats.capacity() > 4_096
            || self.scratch_cold_strings.capacity() > 4_096
            || self.scratch_cold_binders.capacity() > 65_536
            || self.scratch_table.slots.capacity() > 131_072
            || self.levels.is_any_table_bloated();
        if !any_bloated {
            return;
        }
        self.clear_scratch();
        if self.scratch_exprs.capacity() > 65_536 {
            self.scratch_exprs.shrink_to(16_384);
        }
        if self.scratch_cold_levels.capacity() > 65_536 {
            self.scratch_cold_levels.shrink_to(16_384);
        }
        if self.scratch_cold_bignats.capacity() > 4_096 {
            self.scratch_cold_bignats.shrink_to(1_024);
        }
        if self.scratch_cold_strings.capacity() > 4_096 {
            self.scratch_cold_strings.shrink_to(1_024);
        }
        if self.scratch_cold_binders.capacity() > 65_536 {
            self.scratch_cold_binders.shrink_to(16_384);
        }
        if self.scratch_table.slots.capacity() > 131_072 {
            self.scratch_table.slots.clear();
            self.scratch_table.slots.shrink_to(0);
            self.scratch_table.gen = 1;
            self.scratch_table.len = 0;
        }
        self.levels.shrink_if_bloated();
    }

    /// Replay `persistent_levels[arena.levels.len()..]` into `self.levels` after `clear_scratch`,
    /// keeping `LevelId`s 1-to-1 aligned with `KernelEnv::persistent_levels` without borrowing `env`.
    pub fn sync_persistent_levels(&mut self, persistent_levels: &[LevelNode]) {
        self.levels.clear_scratch();
        let base_len = self.arena.levels.len();
        if persistent_levels.len() <= base_len {
            return;
        }
        for &node in &persistent_levels[base_len..] {
            match node {
                LevelNode::Zero => {
                    unreachable!("persistent_levels suffix must not contain LevelNode::Zero")
                }
                LevelNode::Param(p) => {
                    self.levels.mk_param(p);
                }
                LevelNode::Succ(a) => {
                    self.levels.mk_succ(a);
                }
                LevelNode::Max(a, b) => {
                    self.levels.mk_max_raw(a, b);
                }
                LevelNode::IMax(a, b) => {
                    self.levels.mk_imax_raw(a, b);
                }
            }
        }
        assert_eq!(
            self.levels.len(),
            persistent_levels.len(),
            "ExprPool::sync_persistent_levels: level table length mismatch"
        );
    }

    #[inline]
    fn get_expr_hot(&self, id: ExprId) -> ExprHot {
        self.get_expr(id)
            .expect("ExprPool: ExprId out of bounds")
    }

    #[inline]
    fn level_has_param(&self, id: LevelId) -> bool {
        let idx = id.0 as usize;
        if idx < self.arena.level_has_param.len() {
            self.arena.level_has_param[idx]
        } else {
            self.levels.has_param(id)
        }
    }

    #[inline]
    fn rehash_scratch_slot(
        scratch_exprs: &[ExprHot],
        scratch_cold_levels: &[LevelId],
        scratch_cold_bignats: &[BigUint],
        scratch_cold_strings: &[Box<str>],
        slot: u32,
    ) -> u64 {
        let hot = scratch_exprs[slot as usize];
        match hot.tag {
            ExprTag::BVar => hash_expr_u32_1(ExprTag::BVar, hot.a),
            ExprTag::Sort => hash_expr_u32_1(ExprTag::Sort, hot.a),
            ExprTag::Const => {
                let start = hot.b as usize;
                let end = start + (hot.c as usize);
                hash_expr_const(NameId(hot.a), &scratch_cold_levels[start..end])
            }
            ExprTag::App => hash_expr_u32_2(ExprTag::App, hot.a, hot.b),
            ExprTag::Lam => hash_expr_u32_2(ExprTag::Lam, hot.a, hot.b),
            ExprTag::ForallE => hash_expr_u32_2(ExprTag::ForallE, hot.a, hot.b),
            ExprTag::LetE => hash_expr_let(
                ExprId(hot.a),
                ExprId(hot.b),
                ExprId(hot.c),
                (hot.flags & expr_flags::NON_DEP_LET) != 0,
            ),
            ExprTag::LitNat => {
                if hot.c == 0 {
                    let v = ((hot.b as u64) << 32) | (hot.a as u64);
                    hash_expr_nat_u64(v)
                } else {
                    hash_expr_nat_big(&scratch_cold_bignats[(hot.c - 1) as usize])
                }
            }
            ExprTag::LitStr => hash_expr_str(&scratch_cold_strings[hot.a as usize]),
            ExprTag::Proj => hash_expr_u32_3(ExprTag::Proj, hot.a, hot.b, hot.c),
            ExprTag::MData => hash_expr_u32_1(ExprTag::MData, hot.a),
            ExprTag::FVar => hash_expr_u32_1(ExprTag::FVar, hot.a),
        }
    }

    #[inline]
    fn push_scratch(&mut self, hash: u64, hot: ExprHot) -> ExprId {
        assert!(
            self.scratch_exprs.len() < MAX_SCRATCH_EXPR_IDX,
            "ExprPool scratch ExprId space exhausted"
        );
        let slot = self.scratch_exprs.len() as u32;
        self.scratch_exprs.push(hot);
        let scratch_exprs = &self.scratch_exprs;
        let scratch_cold_levels = &self.scratch_cold_levels;
        let scratch_cold_bignats = &self.scratch_cold_bignats;
        let scratch_cold_strings = &self.scratch_cold_strings;
        self.scratch_table.insert_unique(hash, slot, |s| {
            Self::rehash_scratch_slot(
                scratch_exprs,
                scratch_cold_levels,
                scratch_cold_bignats,
                scratch_cold_strings,
                s,
            )
        });
        ExprId(slot | SCRATCH_EXPR_BIT)
    }

    // -------------------------------------------------------------------------
    // Scratch Hash-Consed Constructors
    // -------------------------------------------------------------------------

    pub fn mk_bvar(&mut self, idx: u32) -> ExprId {
        if let Some(id) = self.arena.lookup_bvar(idx) {
            return id;
        }
        let h = hash_expr_u32_1(ExprTag::BVar, idx);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::BVar && e.a == idx
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let loose = idx.saturating_add(1).min(u16::MAX as u32) as u16;
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::BVar,
                flags: 0,
                loose_bvar_range: loose,
                a: idx,
                b: 0,
                c: 0,
            },
        )
    }

    pub fn mk_sort(&mut self, level: LevelId) -> ExprId {
        if (level.0 as usize) < self.arena.levels.len() {
            if let Some(id) = self.arena.lookup_sort(level) {
                return id;
            }
        }
        let h = hash_expr_u32_1(ExprTag::Sort, level.0);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::Sort && e.a == level.0
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let flags = if self.level_has_param(level) {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::Sort,
                flags,
                loose_bvar_range: 0,
                a: level.0,
                b: 0,
                c: 0,
            },
        )
    }

    pub fn mk_const(&mut self, name: NameId, levels: &[LevelId]) -> ExprId {
        if (name.0 as usize) < self.arena.names.len()
            && levels.iter().all(|l| (l.0 as usize) < self.arena.levels.len())
        {
            if let Some(id) = self.arena.lookup_const(name, levels) {
                return id;
            }
        }
        let h = hash_expr_const(name, levels);
        let exprs = &self.scratch_exprs;
        let cold_levels = &self.scratch_cold_levels;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            if e.tag != ExprTag::Const || e.a != name.0 || (e.c as usize) != levels.len() {
                return false;
            }
            let start = e.b as usize;
            &cold_levels[start..start + levels.len()] == levels
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }

        let mut flags = 0u8;
        for &l in levels {
            if self.level_has_param(l) {
                flags |= expr_flags::HAS_LEVEL_PARAM;
                break;
            }
        }
        let start = self.scratch_cold_levels.len() as u32;
        let len = u32::try_from(levels.len()).expect("const level list exceeds u32::MAX");
        self.scratch_cold_levels.extend_from_slice(levels);
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::Const,
                flags,
                loose_bvar_range: 0,
                a: name.0,
                b: start,
                c: len,
            },
        )
    }

    pub fn mk_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> ExprId {
        let h = hash_expr_u32_2(ExprTag::App, fn_id.0, arg_id.0);
        if ((fn_id.0 | arg_id.0) & SCRATCH_EXPR_BIT) == 0 {
            let key = ((fn_id.0 as u64) << 32) | arg_id.0 as u64;
            let slot = h as usize & (self.global_app_cache.len() - 1);
            let (cached_key, result) = self.global_app_cache[slot];
            if result != ExprId::INVALID && cached_key == key {
                return result;
            }
            if let Some(id) = self.arena.lookup_app(fn_id, arg_id) {
                self.global_app_cache[slot] = (key, id);
                return id;
            }
        }
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::App && e.a == fn_id.0 && e.b == arg_id.0
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let f = self.get_expr_hot(fn_id);
        let a = self.get_expr_hot(arg_id);
        let flags = (f.flags | a.flags) & PROP_FLAGS;
        let loose = f.loose_bvar_range.max(a.loose_bvar_range);
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::App,
                flags,
                loose_bvar_range: loose,
                a: fn_id.0,
                b: arg_id.0,
                c: 0,
            },
        )
    }

    /// Construct a lambda expression. Scratch hash-consing ignores `binder_name` and `binder_info`.
    pub fn mk_lam(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    ) -> ExprId {
        if ((domain_ty.0 | body.0) & SCRATCH_EXPR_BIT) == 0 {
            if let Some(id) = self.arena.lookup_lam(domain_ty, body) {
                return id;
            }
        }
        let h = hash_expr_u32_2(ExprTag::Lam, domain_ty.0, body.0);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::Lam && e.a == domain_ty.0 && e.b == body.0
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let dom = self.get_expr_hot(domain_ty);
        let bod = self.get_expr_hot(body);
        let flags = (dom.flags | bod.flags) & PROP_FLAGS;
        let loose = dom.loose_bvar_range.max(dec_loose(bod.loose_bvar_range));
        let cold_idx = self.scratch_cold_binders.len() as u32;
        self.scratch_cold_binders.push(ColdBinder {
            name: binder_name,
            info: binder_info,
        });
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::Lam,
                flags,
                loose_bvar_range: loose,
                a: domain_ty.0,
                b: body.0,
                c: cold_idx,
            },
        )
    }

    /// Construct a Pi (`ForallE`) expression. Scratch hash-consing ignores `binder_name` and `binder_info`.
    pub fn mk_forall(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    ) -> ExprId {
        if ((domain_ty.0 | body.0) & SCRATCH_EXPR_BIT) == 0 {
            if let Some(id) = self.arena.lookup_forall(domain_ty, body) {
                return id;
            }
        }
        let h = hash_expr_u32_2(ExprTag::ForallE, domain_ty.0, body.0);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::ForallE && e.a == domain_ty.0 && e.b == body.0
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let dom = self.get_expr_hot(domain_ty);
        let bod = self.get_expr_hot(body);
        let flags = (dom.flags | bod.flags) & PROP_FLAGS;
        let loose = dom.loose_bvar_range.max(dec_loose(bod.loose_bvar_range));
        let cold_idx = self.scratch_cold_binders.len() as u32;
        self.scratch_cold_binders.push(ColdBinder {
            name: binder_name,
            info: binder_info,
        });
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::ForallE,
                flags,
                loose_bvar_range: loose,
                a: domain_ty.0,
                b: body.0,
                c: cold_idx,
            },
        )
    }

    pub fn mk_let(
        &mut self,
        _binder_name: NameId,
        ty: ExprId,
        value: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> ExprId {
        if ((ty.0 | value.0 | body.0) & SCRATCH_EXPR_BIT) == 0 {
            if let Some(id) = self.arena.lookup_let(ty, value, body, non_dep) {
                return id;
            }
        }
        let h = hash_expr_let(ty, value, body, non_dep);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::LetE
                && e.a == ty.0
                && e.b == value.0
                && e.c == body.0
                && ((e.flags & expr_flags::NON_DEP_LET) != 0) == non_dep
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let t = self.get_expr_hot(ty);
        let v = self.get_expr_hot(value);
        let b = self.get_expr_hot(body);
        let mut flags = (t.flags | v.flags | b.flags) & PROP_FLAGS;
        if non_dep {
            flags |= expr_flags::NON_DEP_LET;
        }
        let loose = t
            .loose_bvar_range
            .max(v.loose_bvar_range)
            .max(dec_loose(b.loose_bvar_range));
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::LetE,
                flags,
                loose_bvar_range: loose,
                a: ty.0,
                b: value.0,
                c: body.0,
            },
        )
    }

    pub fn mk_nat(&mut self, val: NatVal) -> ExprId {
        match val {
            NatVal::Small(v) => self.mk_nat_u64(v),
            NatVal::Big(b) => self.mk_nat_big(&b),
        }
    }

    pub fn mk_nat_u64(&mut self, v: u64) -> ExprId {
        if let Some(id) = self.arena.lookup_nat_u64(v) {
            return id;
        }
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        let h = hash_expr_nat_u64(v);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::LitNat && e.c == 0 && e.a == lo && e.b == hi
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::LitNat,
                flags: 0,
                loose_bvar_range: 0,
                a: lo,
                b: hi,
                c: 0,
            },
        )
    }

    pub fn mk_nat_big(&mut self, v: &BigUint) -> ExprId {
        if let Some(small) = v.to_u64() {
            return self.mk_nat_u64(small);
        }
        if let Some(id) = self.arena.lookup_nat_big(v) {
            return id;
        }
        let h = hash_expr_nat_big(v);
        let exprs = &self.scratch_exprs;
        let bignats = &self.scratch_cold_bignats;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::LitNat && e.c != 0 && &bignats[(e.c - 1) as usize] == v
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let idx = self.scratch_cold_bignats.len() as u32;
        self.scratch_cold_bignats.push(v.clone());
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::LitNat,
                flags: 0,
                loose_bvar_range: 0,
                a: 0,
                b: 0,
                c: idx + 1,
            },
        )
    }

    pub fn mk_str(&mut self, s: &str) -> ExprId {
        if let Some(id) = self.arena.lookup_str(s) {
            return id;
        }
        let h = hash_expr_str(s);
        let exprs = &self.scratch_exprs;
        let strings = &self.scratch_cold_strings;
        if let Some(slot) = self.scratch_table.find(h, |slot_idx| {
            let e = exprs[slot_idx as usize];
            e.tag == ExprTag::LitStr && strings[e.a as usize].as_ref() == s
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let idx = self.scratch_cold_strings.len() as u32;
        self.scratch_cold_strings.push(s.into());
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::LitStr,
                flags: 0,
                loose_bvar_range: 0,
                a: idx,
                b: 0,
                c: 0,
            },
        )
    }

    pub fn mk_proj(&mut self, struct_name: NameId, field_idx: u32, struct_expr: ExprId) -> ExprId {
        if (struct_name.0 as usize) < self.arena.names.len()
            && (struct_expr.0 & SCRATCH_EXPR_BIT) == 0
        {
            if let Some(id) = self.arena.lookup_proj(struct_name, field_idx, struct_expr) {
                return id;
            }
        }
        let h = hash_expr_u32_3(ExprTag::Proj, struct_name.0, field_idx, struct_expr.0);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::Proj
                && e.a == struct_name.0
                && e.b == field_idx
                && e.c == struct_expr.0
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let s = self.get_expr_hot(struct_expr);
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::Proj,
                flags: s.flags & PROP_FLAGS,
                loose_bvar_range: s.loose_bvar_range,
                a: struct_name.0,
                b: field_idx,
                c: struct_expr.0,
            },
        )
    }

    pub fn mk_fvar(&mut self, fvar: FVarId) -> ExprId {
        let h = hash_expr_u32_1(ExprTag::FVar, fvar.0);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::FVar && e.a == fvar.0
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::FVar,
                flags: expr_flags::HAS_FVAR,
                loose_bvar_range: 0,
                a: fvar.0,
                b: 0,
                c: 0,
            },
        )
    }

    pub fn mk_mdata(&mut self, inner: ExprId) -> ExprId {
        if (inner.0 & SCRATCH_EXPR_BIT) == 0 {
            if let Some(id) = self.arena.lookup_mdata(inner) {
                return id;
            }
        }
        let h = hash_expr_u32_1(ExprTag::MData, inner.0);
        let exprs = &self.scratch_exprs;
        if let Some(slot) = self.scratch_table.find(h, |s| {
            let e = exprs[s as usize];
            e.tag == ExprTag::MData && e.a == inner.0
        }) {
            return ExprId(slot | SCRATCH_EXPR_BIT);
        }
        let e = self.get_expr_hot(inner);
        self.push_scratch(
            h,
            ExprHot {
                tag: ExprTag::MData,
                flags: e.flags & PROP_FLAGS,
                loose_bvar_range: e.loose_bvar_range,
                a: inner.0,
                b: 0,
                c: 0,
            },
        )
    }

    // -------------------------------------------------------------------------
    // Queries & Iterative, DAG-Memoized Term Operations
    // -------------------------------------------------------------------------

    /// Uniformly decode a `LitNat` across `GlobalArena` and scratch storage.
    #[inline]
    pub fn get_nat_val(&self, id: ExprId) -> Option<NatVal> {
        let hot = self.get_expr(id)?;
        if hot.tag != ExprTag::LitNat {
            return None;
        }
        if hot.c == 0 {
            Some(NatVal::Small(((hot.b as u64) << 32) | (hot.a as u64)))
        } else {
            self.get_bignat(id)
                .map(|b| NatVal::from_biguint(b.clone()))
        }
    }

    /// Iteratively strip outer `MData` wrappers.
    #[inline]
    pub fn strip_mdata(&self, mut expr: ExprId) -> ExprId {
        while let Some(hot) = self.get_expr(expr) {
            if hot.tag == ExprTag::MData {
                expr = ExprId(hot.a);
            } else {
                break;
            }
        }
        expr
    }

    /// Reconstruct a compound expression only if at least one child changed.
    #[inline]
    fn rebuild_compound(
        &mut self,
        orig: ExprId,
        hot: ExprHot,
        c0: ExprId,
        c1: ExprId,
        c2: ExprId,
    ) -> ExprId {
        match hot.tag {
            ExprTag::App => {
                if c0.0 == hot.a && c1.0 == hot.b {
                    orig
                } else {
                    self.mk_app(c0, c1)
                }
            }
            ExprTag::Lam => {
                if c0.0 == hot.a && c1.0 == hot.b {
                    orig
                } else {
                    let cb = self.get_binder(orig).unwrap_or(ColdBinder {
                        name: NameId::ANONYMOUS,
                        info: BinderInfo::Default,
                    });
                    self.mk_lam(cb.name, c0, c1, cb.info)
                }
            }
            ExprTag::ForallE => {
                if c0.0 == hot.a && c1.0 == hot.b {
                    orig
                } else {
                    let cb = self.get_binder(orig).unwrap_or(ColdBinder {
                        name: NameId::ANONYMOUS,
                        info: BinderInfo::Default,
                    });
                    self.mk_forall(cb.name, c0, c1, cb.info)
                }
            }
            ExprTag::LetE => {
                if c0.0 == hot.a && c1.0 == hot.b && c2.0 == hot.c {
                    orig
                } else {
                    let non_dep = (hot.flags & expr_flags::NON_DEP_LET) != 0;
                    self.mk_let(NameId::ANONYMOUS, c0, c1, c2, non_dep)
                }
            }
            ExprTag::Proj => {
                if c0.0 == hot.c {
                    orig
                } else {
                    self.mk_proj(NameId(hot.a), hot.b, c0)
                }
            }
            ExprTag::MData => {
                if c0.0 == hot.a {
                    orig
                } else {
                    self.mk_mdata(c0)
                }
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => orig,
        }
    }

    /// Checked variant of [`Self::shift_bvars`] that returns `None` instead of panicking
    /// if any visited `ExprId` is out of bounds.
    pub fn try_shift_bvars(&mut self, expr: ExprId, delta: i32, cutoff: u32) -> Option<ExprId> {
        let root_hot = self.get_expr(expr)?;
        if delta == 0 {
            return Some(expr);
        }
        if root_hot.loose_bvar_range != u16::MAX && (root_hot.loose_bvar_range as u32) <= cutoff {
            return Some(expr);
        }
        if root_hot.tag == ExprTag::BVar {
            if root_hot.a >= cutoff {
                let shifted = u32::try_from((root_hot.a as i64) + (delta as i64)).ok()?;
                return Some(self.mk_bvar(shifted));
            }
            return Some(expr);
        }

        let DepthWorkspace { mut memo, mut stack } = self.depth_workspaces.pop().unwrap_or_default();
        stack.push(DepthTask::Enter(expr, 0));

        while let Some(task) = stack.pop() {
            match task {
                DepthTask::Enter(id, depth) => {
                    if memo.contains_key(&(id, depth)) {
                        continue;
                    }
                    let Some(hot) = self.get_expr(id) else {
                        self.recycle_depth_workspace(memo, stack);
                        return None;
                    };
                    let eff_cutoff = (cutoff as u64) + (depth as u64);
                    if hot.loose_bvar_range != u16::MAX
                        && (hot.loose_bvar_range as u64) <= eff_cutoff
                    {
                        memo.insert((id, depth), id);
                        continue;
                    }
                    match hot.tag {
                        ExprTag::BVar => {
                            let res = if (hot.a as u64) >= eff_cutoff {
                                let Some(shifted) =
                                    u32::try_from((hot.a as i64) + (delta as i64)).ok()
                                else {
                                    self.recycle_depth_workspace(memo, stack);
                                    return None;
                                };
                                self.mk_bvar(shifted)
                            } else {
                                id
                            };
                            memo.insert((id, depth), res);
                        }
                        ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::FVar => {
                            memo.insert((id, depth), id);
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE
                        | ExprTag::Proj | ExprTag::MData => {
                            push_children_depth(hot, id, depth, &memo, &mut stack);
                        }
                    }
                }
                DepthTask::Finish { orig, depth, hot } => {
                    let res = finish_depth_task(self, orig, depth, hot, &memo);
                    memo.insert((orig, depth), res);
                }
            }
        }

        let result = memo[&(expr, 0)];
        self.recycle_depth_workspace(memo, stack);
        Some(result)
    }

    /// Shift all loose `BVar(idx)` with `idx >= cutoff + depth` by `delta`.
    /// Iterative, DAG-memoized, with O(1) `loose_bvar_range` pruning.
    pub fn shift_bvars(&mut self, expr: ExprId, delta: i32, cutoff: u32) -> ExprId {
        if delta == 0 {
            return expr;
        }
        let root_hot = self.get_expr_hot(expr);
        if root_hot.loose_bvar_range != u16::MAX && (root_hot.loose_bvar_range as u32) <= cutoff {
            return expr;
        }
        if root_hot.tag == ExprTag::BVar {
            if root_hot.a >= cutoff {
                let shifted = u32::try_from((root_hot.a as i64) + (delta as i64))
                    .expect("shift_bvars: shifted index out of u32 bounds");
                return self.mk_bvar(shifted);
            }
            return expr;
        }

        let DepthWorkspace { mut memo, mut stack } = self.depth_workspaces.pop().unwrap_or_default();
        stack.push(DepthTask::Enter(expr, 0));

        while let Some(task) = stack.pop() {
            match task {
                DepthTask::Enter(id, depth) => {
                    if memo.contains_key(&(id, depth)) {
                        continue;
                    }
                    let hot = self.get_expr_hot(id);
                    let eff_cutoff = (cutoff as u64) + (depth as u64);
                    if hot.loose_bvar_range != u16::MAX
                        && (hot.loose_bvar_range as u64) <= eff_cutoff
                    {
                        memo.insert((id, depth), id);
                        continue;
                    }
                    match hot.tag {
                        ExprTag::BVar => {
                            let res = if (hot.a as u64) >= eff_cutoff {
                                let shifted = u32::try_from((hot.a as i64) + (delta as i64))
                                    .expect("shift_bvars: shifted index out of u32 bounds");
                                self.mk_bvar(shifted)
                            } else {
                                id
                            };
                            memo.insert((id, depth), res);
                        }
                        ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::FVar => {
                            memo.insert((id, depth), id);
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE
                        | ExprTag::Proj | ExprTag::MData => {
                            push_children_depth(hot, id, depth, &memo, &mut stack);
                        }
                    }
                }
                DepthTask::Finish { orig, depth, hot } => {
                    let res = finish_depth_task(self, orig, depth, hot, &memo);
                    memo.insert((orig, depth), res);
                }
            }
        }

        let result = memo[&(expr, 0)];
        self.recycle_depth_workspace(memo, stack);
        result
    }

    /// Lower all loose `BVar(k)` with `k >= 1` by `1` (`shift_bvars(expr, -1, 1)`).
    #[inline]
    pub fn lower_bvar0(&mut self, expr: ExprId) -> ExprId {
        self.shift_bvars(expr, -1, 1)
    }

    /// Checked variant of [`Self::instantiate_bvar0`] returning `None` if `body`, `subst`,
    /// or any traversed descendant `ExprId` is out of bounds.
    pub fn try_instantiate_bvar0(&mut self, body: ExprId, subst: ExprId) -> Option<ExprId> {
        let root_hot = self.get_expr(body)?;
        let subst_hot = self.get_expr(subst)?;
        if root_hot.loose_bvar_range == 0 {
            return Some(body);
        }
        if root_hot.tag == ExprTag::BVar {
            return Some(if root_hot.a == 0 {
                subst
            } else {
                self.mk_bvar(root_hot.a - 1)
            });
        }

        let subst_closed = subst_hot.loose_bvar_range == 0;
        let mut shifted_subst_cache: FxHashMap<u32, ExprId> = FxHashMap::default();
        let DepthWorkspace { mut memo, mut stack } = self.depth_workspaces.pop().unwrap_or_default();
        stack.push(DepthTask::Enter(body, 0));

        while let Some(task) = stack.pop() {
            match task {
                DepthTask::Enter(id, depth) => {
                    if memo.contains_key(&(id, depth)) {
                        continue;
                    }
                    let Some(hot) = self.get_expr(id) else {
                        self.recycle_depth_workspace(memo, stack);
                        return None;
                    };
                    if hot.loose_bvar_range != u16::MAX
                        && (hot.loose_bvar_range as u32) <= depth
                    {
                        memo.insert((id, depth), id);
                        continue;
                    }
                    match hot.tag {
                        ExprTag::BVar => {
                            let res = if hot.a < depth {
                                id
                            } else if hot.a == depth {
                                if subst_closed || depth == 0 {
                                    subst
                                } else if let Some(&cached) = shifted_subst_cache.get(&depth) {
                                    cached
                                } else {
                                    let Some(s) = self.try_shift_bvars(subst, depth as i32, 0)
                                    else {
                                        self.recycle_depth_workspace(memo, stack);
                                        return None;
                                    };
                                    shifted_subst_cache.insert(depth, s);
                                    s
                                }
                            } else {
                                self.mk_bvar(hot.a - 1)
                            };
                            memo.insert((id, depth), res);
                        }
                        ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::FVar => {
                            memo.insert((id, depth), id);
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE
                        | ExprTag::Proj | ExprTag::MData => {
                            push_children_depth(hot, id, depth, &memo, &mut stack);
                        }
                    }
                }
                DepthTask::Finish { orig, depth, hot } => {
                    let res = finish_depth_task(self, orig, depth, hot, &memo);
                    memo.insert((orig, depth), res);
                }
            }
        }

        let result = memo[&(body, 0)];
        self.recycle_depth_workspace(memo, stack);
        Some(result)
    }

    /// Checked variant of [`Self::instantiate_bvars`] returning `None` if `body`, any `args[i]`,
    /// or any traversed descendant `ExprId` is out of bounds.
    pub fn try_instantiate_bvars(&mut self, body: ExprId, args: &[ExprId]) -> Option<ExprId> {
        if args.is_empty() {
            self.get_expr(body)?;
            return Some(body);
        }
        if args.len() == 1 {
            return self.try_instantiate_bvar0(body, args[0]);
        }
        let n_args = u32::try_from(args.len()).ok()?;
        let root_hot = self.get_expr(body)?;
        for &arg in args {
            self.get_expr(arg)?;
        }
        if root_hot.loose_bvar_range == 0 {
            return Some(body);
        }
        if root_hot.tag == ExprTag::BVar {
            let idx = root_hot.a as usize;
            return Some(if idx < args.len() {
                args[idx]
            } else {
                self.mk_bvar(root_hot.a - n_args)
            });
        }

        let mut shifted_arg_cache: FxHashMap<(usize, u32), ExprId> = FxHashMap::default();
        let DepthWorkspace { mut memo, mut stack } = self.depth_workspaces.pop().unwrap_or_default();
        stack.push(DepthTask::Enter(body, 0));

        while let Some(task) = stack.pop() {
            match task {
                DepthTask::Enter(id, depth) => {
                    if memo.contains_key(&(id, depth)) {
                        continue;
                    }
                    let Some(hot) = self.get_expr(id) else {
                        self.recycle_depth_workspace(memo, stack);
                        return None;
                    };
                    if hot.loose_bvar_range != u16::MAX
                        && (hot.loose_bvar_range as u32) <= depth
                    {
                        memo.insert((id, depth), id);
                        continue;
                    }
                    match hot.tag {
                        ExprTag::BVar => {
                            let res = if hot.a < depth {
                                id
                            } else {
                                let rel = (hot.a - depth) as usize;
                                if rel < args.len() {
                                    let arg = args[rel];
                                    let Some(arg_hot) = self.get_expr(arg) else {
                                        self.recycle_depth_workspace(memo, stack);
                                        return None;
                                    };
                                    if depth == 0 || arg_hot.loose_bvar_range == 0 {
                                        arg
                                    } else if let Some(&cached) =
                                        shifted_arg_cache.get(&(rel, depth))
                                    {
                                        cached
                                    } else {
                                        let Some(s) = self.try_shift_bvars(arg, depth as i32, 0)
                                        else {
                                            self.recycle_depth_workspace(memo, stack);
                                            return None;
                                        };
                                        shifted_arg_cache.insert((rel, depth), s);
                                        s
                                    }
                                } else {
                                    self.mk_bvar(hot.a - n_args)
                                }
                            };
                            memo.insert((id, depth), res);
                        }
                        ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::FVar => {
                            memo.insert((id, depth), id);
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE
                        | ExprTag::Proj | ExprTag::MData => {
                            push_children_depth(hot, id, depth, &memo, &mut stack);
                        }
                    }
                }
                DepthTask::Finish { orig, depth, hot } => {
                    let res = finish_depth_task(self, orig, depth, hot, &memo);
                    memo.insert((orig, depth), res);
                }
            }
        }

        let result = memo[&(body, 0)];
        self.recycle_depth_workspace(memo, stack);
        Some(result)
    }

    /// Substitute `BVar(0)` with `subst` and lower all higher loose `BVar`s by 1.
    /// Iterative, DAG-memoized, with O(1) `loose_bvar_range` pruning.
    pub fn instantiate_bvar0(&mut self, body: ExprId, subst: ExprId) -> ExprId {
        let root_hot = self.get_expr_hot(body);
        if root_hot.loose_bvar_range == 0 {
            return body;
        }
        if root_hot.tag == ExprTag::BVar {
            return if root_hot.a == 0 {
                subst
            } else {
                self.mk_bvar(root_hot.a - 1)
            };
        }

        let subst_closed = self.get_expr_hot(subst).loose_bvar_range == 0;
        let mut shifted_subst_cache: FxHashMap<u32, ExprId> = FxHashMap::default();
        let DepthWorkspace { mut memo, mut stack } = self.depth_workspaces.pop().unwrap_or_default();
        stack.push(DepthTask::Enter(body, 0));

        while let Some(task) = stack.pop() {
            match task {
                DepthTask::Enter(id, depth) => {
                    if memo.contains_key(&(id, depth)) {
                        continue;
                    }
                    let hot = self.get_expr_hot(id);
                    if hot.loose_bvar_range != u16::MAX
                        && (hot.loose_bvar_range as u32) <= depth
                    {
                        memo.insert((id, depth), id);
                        continue;
                    }
                    match hot.tag {
                        ExprTag::BVar => {
                            let res = if hot.a < depth {
                                id
                            } else if hot.a == depth {
                                if subst_closed || depth == 0 {
                                    subst
                                } else if let Some(&cached) = shifted_subst_cache.get(&depth) {
                                    cached
                                } else {
                                    let s = self.shift_bvars(subst, depth as i32, 0);
                                    shifted_subst_cache.insert(depth, s);
                                    s
                                }
                            } else {
                                self.mk_bvar(hot.a - 1)
                            };
                            memo.insert((id, depth), res);
                        }
                        ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::FVar => {
                            memo.insert((id, depth), id);
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE
                        | ExprTag::Proj | ExprTag::MData => {
                            push_children_depth(hot, id, depth, &memo, &mut stack);
                        }
                    }
                }
                DepthTask::Finish { orig, depth, hot } => {
                    let res = finish_depth_task(self, orig, depth, hot, &memo);
                    memo.insert((orig, depth), res);
                }
            }
        }

        let result = memo[&(body, 0)];
        self.recycle_depth_workspace(memo, stack);
        result
    }

    /// Batch substitution for `#0 .. #(args.len() - 1)` (`#i -> args[i]`, `#m -> #(m - args.len())` for `m >= args.len()`).
    /// Iterative, DAG-memoized, with O(1) `loose_bvar_range` pruning.
    pub fn instantiate_bvars(&mut self, body: ExprId, args: &[ExprId]) -> ExprId {
        if args.is_empty() {
            return body;
        }
        if args.len() == 1 {
            return self.instantiate_bvar0(body, args[0]);
        }
        let n_args = u32::try_from(args.len()).expect("instantiate_bvars: args exceeds u32::MAX");
        let root_hot = self.get_expr_hot(body);
        if root_hot.loose_bvar_range == 0 {
            return body;
        }
        if root_hot.tag == ExprTag::BVar {
            let idx = root_hot.a as usize;
            return if idx < args.len() {
                args[idx]
            } else {
                self.mk_bvar(root_hot.a - n_args)
            };
        }

        let mut shifted_arg_cache: FxHashMap<(usize, u32), ExprId> = FxHashMap::default();
        let DepthWorkspace { mut memo, mut stack } = self.depth_workspaces.pop().unwrap_or_default();
        stack.push(DepthTask::Enter(body, 0));

        while let Some(task) = stack.pop() {
            match task {
                DepthTask::Enter(id, depth) => {
                    if memo.contains_key(&(id, depth)) {
                        continue;
                    }
                    let hot = self.get_expr_hot(id);
                    if hot.loose_bvar_range != u16::MAX
                        && (hot.loose_bvar_range as u32) <= depth
                    {
                        memo.insert((id, depth), id);
                        continue;
                    }
                    match hot.tag {
                        ExprTag::BVar => {
                            let res = if hot.a < depth {
                                id
                            } else {
                                let rel = (hot.a - depth) as usize;
                                if rel < args.len() {
                                    let arg = args[rel];
                                    if depth == 0 || self.get_expr_hot(arg).loose_bvar_range == 0 {
                                        arg
                                    } else if let Some(&cached) =
                                        shifted_arg_cache.get(&(rel, depth))
                                    {
                                        cached
                                    } else {
                                        let s = self.shift_bvars(arg, depth as i32, 0);
                                        shifted_arg_cache.insert((rel, depth), s);
                                        s
                                    }
                                } else {
                                    self.mk_bvar(hot.a - n_args)
                                }
                            };
                            memo.insert((id, depth), res);
                        }
                        ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::FVar => {
                            memo.insert((id, depth), id);
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE
                        | ExprTag::Proj | ExprTag::MData => {
                            push_children_depth(hot, id, depth, &memo, &mut stack);
                        }
                    }
                }
                DepthTask::Finish { orig, depth, hot } => {
                    let res = finish_depth_task(self, orig, depth, hot, &memo);
                    memo.insert((orig, depth), res);
                }
            }
        }

        let result = memo[&(body, 0)];
        self.recycle_depth_workspace(memo, stack);
        result
    }

    /// Abstract free variable `fvar` to `BVar(depth)`.
    /// Iterative, DAG-memoized, with O(1) `HAS_FVAR` pruning.
    pub fn abstract_fvar(&mut self, expr: ExprId, fvar: FVarId) -> ExprId {
        let root_hot = self.get_expr_hot(expr);
        if (root_hot.flags & expr_flags::HAS_FVAR) == 0 {
            return expr;
        }
        if root_hot.tag == ExprTag::FVar {
            return if root_hot.a == fvar.0 {
                self.mk_bvar(0)
            } else {
                expr
            };
        }

        let DepthWorkspace { mut memo, mut stack } = self.depth_workspaces.pop().unwrap_or_default();
        stack.push(DepthTask::Enter(expr, 0));

        while let Some(task) = stack.pop() {
            match task {
                DepthTask::Enter(id, depth) => {
                    if memo.contains_key(&(id, depth)) {
                        continue;
                    }
                    let hot = self.get_expr_hot(id);
                    if (hot.flags & expr_flags::HAS_FVAR) == 0 {
                        memo.insert((id, depth), id);
                        continue;
                    }
                    match hot.tag {
                        ExprTag::FVar => {
                            let res = if hot.a == fvar.0 {
                                self.mk_bvar(depth)
                            } else {
                                id
                            };
                            memo.insert((id, depth), res);
                        }
                        ExprTag::BVar
                        | ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::LitNat
                        | ExprTag::LitStr => {
                            memo.insert((id, depth), id);
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE
                        | ExprTag::Proj | ExprTag::MData => {
                            push_children_depth(hot, id, depth, &memo, &mut stack);
                        }
                    }
                }
                DepthTask::Finish { orig, depth, hot } => {
                    let res = finish_depth_task(self, orig, depth, hot, &memo);
                    memo.insert((orig, depth), res);
                }
            }
        }

        let result = memo[&(expr, 0)];
        self.recycle_depth_workspace(memo, stack);
        result
    }

    /// Substitute universe parameters `params[i] -> args[i]` across `expr`.
    /// Iterative, DAG-memoized, with O(1) `HAS_LEVEL_PARAM` pruning.
    pub fn subst_levels(
        &mut self,
        expr: ExprId,
        params: &[NameId],
        args: &[LevelId],
    ) -> ExprId {
        if params.is_empty() || args.is_empty() {
            return expr;
        }
        let root_hot = self.get_expr_hot(expr);
        if (root_hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
            return expr;
        }
        match root_hot.tag {
            ExprTag::Sort => {
                let l = LevelId(root_hot.a);
                let nl = self.levels.instantiate_level_params(l, params, args);
                return if nl == l { expr } else { self.mk_sort(nl) };
            }
            ExprTag::Const => {
                return self.subst_const_levels(expr, NameId(root_hot.a), params, args);
            }
            ExprTag::BVar | ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => {}
        }

        let LevelWorkspace { mut memo, mut stack } = std::mem::take(&mut self.level_workspace);
        stack.push(LevelTask::Enter(expr));

        while let Some(task) = stack.pop() {
            match task {
                LevelTask::Enter(id) => {
                    if memo.contains_key(&id) {
                        continue;
                    }
                    let hot = self.get_expr_hot(id);
                    if (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                        memo.insert(id, id);
                        continue;
                    }
                    match hot.tag {
                        ExprTag::Sort => {
                            let l = LevelId(hot.a);
                            let nl = self.levels.instantiate_level_params(l, params, args);
                            let res = if nl == l { id } else { self.mk_sort(nl) };
                            memo.insert(id, res);
                        }
                        ExprTag::Const => {
                            let res =
                                self.subst_const_levels(id, NameId(hot.a), params, args);
                            memo.insert(id, res);
                        }
                        ExprTag::BVar | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {
                            memo.insert(id, id);
                        }
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                            let c0 = ExprId(hot.a);
                            let c1 = ExprId(hot.b);
                            stack.push(LevelTask::Finish { orig: id, hot });
                            if !memo.contains_key(&c1) {
                                stack.push(LevelTask::Enter(c1));
                            }
                            if c0 != c1 && !memo.contains_key(&c0) {
                                stack.push(LevelTask::Enter(c0));
                            }
                        }
                        ExprTag::LetE => {
                            let c0 = ExprId(hot.a);
                            let c1 = ExprId(hot.b);
                            let c2 = ExprId(hot.c);
                            stack.push(LevelTask::Finish { orig: id, hot });
                            if !memo.contains_key(&c2) {
                                stack.push(LevelTask::Enter(c2));
                            }
                            if c1 != c2 && !memo.contains_key(&c1) {
                                stack.push(LevelTask::Enter(c1));
                            }
                            if c0 != c1 && c0 != c2 && !memo.contains_key(&c0) {
                                stack.push(LevelTask::Enter(c0));
                            }
                        }
                        ExprTag::Proj => {
                            let c0 = ExprId(hot.c);
                            stack.push(LevelTask::Finish { orig: id, hot });
                            if !memo.contains_key(&c0) {
                                stack.push(LevelTask::Enter(c0));
                            }
                        }
                        ExprTag::MData => {
                            let c0 = ExprId(hot.a);
                            stack.push(LevelTask::Finish { orig: id, hot });
                            if !memo.contains_key(&c0) {
                                stack.push(LevelTask::Enter(c0));
                            }
                        }
                    }
                }
                LevelTask::Finish { orig, hot } => {
                    let res = match hot.tag {
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                            let c0 = memo[&ExprId(hot.a)];
                            let c1 = memo[&ExprId(hot.b)];
                            self.rebuild_compound(orig, hot, c0, c1, ExprId::INVALID)
                        }
                        ExprTag::LetE => {
                            let c0 = memo[&ExprId(hot.a)];
                            let c1 = memo[&ExprId(hot.b)];
                            let c2 = memo[&ExprId(hot.c)];
                            self.rebuild_compound(orig, hot, c0, c1, c2)
                        }
                        ExprTag::Proj => {
                            let c0 = memo[&ExprId(hot.c)];
                            self.rebuild_compound(orig, hot, c0, ExprId::INVALID, ExprId::INVALID)
                        }
                        ExprTag::MData => {
                            let c0 = memo[&ExprId(hot.a)];
                            self.rebuild_compound(orig, hot, c0, ExprId::INVALID, ExprId::INVALID)
                        }
                        ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => orig,
                    };
                    memo.insert(orig, res);
                }
            }
        }

        let result = memo[&expr];
        retain_transform_buffers(&mut memo, &mut stack);
        self.level_workspace = LevelWorkspace { memo, stack };
        result
    }

    fn recycle_depth_workspace(
        &mut self,
        mut memo: FxHashMap<(ExprId, u32), ExprId>,
        mut stack: Vec<DepthTask>,
    ) {
        // instantiate -> shift is the only nesting. Bound retained memory even
        // if a large declaration needed unusually deep or wide traversals.
        if self.depth_workspaces.len() < 2 {
            retain_transform_buffers(&mut memo, &mut stack);
            self.depth_workspaces.push(DepthWorkspace { memo, stack });
        }
    }

    fn subst_const_levels(
        &mut self,
        orig: ExprId,
        name: NameId,
        params: &[NameId],
        args: &[LevelId],
    ) -> ExprId {
        let hot = self.get_expr_hot(orig);
        debug_assert_eq!(hot.tag, ExprTag::Const);
        let start = hot.b as usize;
        let len = hot.c as usize;
        // Borrow the cold level slice independently of the mutable LevelPool.
        // Most constants have very few universes: avoid both copying the old
        // list onto the heap and allocating a second Vec for its replacement.
        let old_levels = if (orig.0 & SCRATCH_EXPR_BIT) == 0 {
            &self.arena.cold_levels[start..start + len]
        } else {
            &self.scratch_cold_levels[start..start + len]
        };
        let mut inline = [LevelId::ZERO; 8];
        let mut heap = Vec::new();
        let new_levels = if len <= inline.len() {
            &mut inline[..len]
        } else {
            heap.resize(len, LevelId::ZERO);
            &mut heap[..]
        };
        let mut changed = false;
        for (&l, out) in old_levels.iter().zip(new_levels.iter_mut()) {
            let nl = self.levels.instantiate_level_params(l, params, args);
            if nl != l {
                changed = true;
            }
            *out = nl;
        }
        if !changed {
            orig
        } else {
            self.mk_const(name, new_levels)
        }
    }
}

#[derive(Debug, Default)]
struct DepthWorkspace {
    memo: FxHashMap<(ExprId, u32), ExprId>,
    stack: Vec<DepthTask>,
}

#[derive(Debug, Default)]
struct LevelWorkspace {
    memo: FxHashMap<ExprId, ExprId>,
    stack: Vec<LevelTask>,
}

fn retain_transform_buffers<K, T>(memo: &mut FxHashMap<K, ExprId>, stack: &mut Vec<T>)
where
    K: Eq + Hash,
{
    if memo.capacity() > 4096 {
        *memo = FxHashMap::default();
    } else {
        memo.clear();
    }
    if stack.capacity() > 1024 {
        *stack = Vec::new();
    } else {
        stack.clear();
    }
}

#[derive(Debug)]
enum LevelTask {
    Enter(ExprId),
    Finish { orig: ExprId, hot: ExprHot },
}

#[derive(Debug)]
enum DepthTask {
    Enter(ExprId, u32),
    Finish {
        orig: ExprId,
        depth: u32,
        hot: ExprHot,
    },
}

#[inline]
fn push_children_depth(
    hot: ExprHot,
    id: ExprId,
    depth: u32,
    memo: &FxHashMap<(ExprId, u32), ExprId>,
    stack: &mut Vec<DepthTask>,
) {
    stack.push(DepthTask::Finish {
        orig: id,
        depth,
        hot,
    });
    match hot.tag {
        ExprTag::App => {
            let c0 = ExprId(hot.a);
            let c1 = ExprId(hot.b);
            if !memo.contains_key(&(c1, depth)) {
                stack.push(DepthTask::Enter(c1, depth));
            }
            if c0 != c1 && !memo.contains_key(&(c0, depth)) {
                stack.push(DepthTask::Enter(c0, depth));
            }
        }
        ExprTag::Lam | ExprTag::ForallE => {
            let c0 = ExprId(hot.a);
            let c1 = ExprId(hot.b);
            let next_d = depth.checked_add(1).expect("binder depth overflow");
            if !memo.contains_key(&(c1, next_d)) {
                stack.push(DepthTask::Enter(c1, next_d));
            }
            if !memo.contains_key(&(c0, depth)) {
                stack.push(DepthTask::Enter(c0, depth));
            }
        }
        ExprTag::LetE => {
            let c0 = ExprId(hot.a);
            let c1 = ExprId(hot.b);
            let c2 = ExprId(hot.c);
            let next_d = depth.checked_add(1).expect("binder depth overflow");
            if !memo.contains_key(&(c2, next_d)) {
                stack.push(DepthTask::Enter(c2, next_d));
            }
            if !memo.contains_key(&(c1, depth)) {
                stack.push(DepthTask::Enter(c1, depth));
            }
            if c0 != c1 && !memo.contains_key(&(c0, depth)) {
                stack.push(DepthTask::Enter(c0, depth));
            }
        }
        ExprTag::Proj => {
            let c0 = ExprId(hot.c);
            if !memo.contains_key(&(c0, depth)) {
                stack.push(DepthTask::Enter(c0, depth));
            }
        }
        ExprTag::MData => {
            let c0 = ExprId(hot.a);
            if !memo.contains_key(&(c0, depth)) {
                stack.push(DepthTask::Enter(c0, depth));
            }
        }
        ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
    }
}

#[inline]
fn finish_depth_task(
    pool: &mut ExprPool<'_>,
    orig: ExprId,
    depth: u32,
    hot: ExprHot,
    memo: &FxHashMap<(ExprId, u32), ExprId>,
) -> ExprId {
    match hot.tag {
        ExprTag::App => {
            let c0 = memo[&(ExprId(hot.a), depth)];
            let c1 = memo[&(ExprId(hot.b), depth)];
            pool.rebuild_compound(orig, hot, c0, c1, ExprId::INVALID)
        }
        ExprTag::Lam | ExprTag::ForallE => {
            let c0 = memo[&(ExprId(hot.a), depth)];
            let c1 = memo[&(ExprId(hot.b), depth + 1)];
            pool.rebuild_compound(orig, hot, c0, c1, ExprId::INVALID)
        }
        ExprTag::LetE => {
            let c0 = memo[&(ExprId(hot.a), depth)];
            let c1 = memo[&(ExprId(hot.b), depth)];
            let c2 = memo[&(ExprId(hot.c), depth + 1)];
            pool.rebuild_compound(orig, hot, c0, c1, c2)
        }
        ExprTag::Proj => {
            let c0 = memo[&(ExprId(hot.c), depth)];
            pool.rebuild_compound(orig, hot, c0, ExprId::INVALID, ExprId::INVALID)
        }
        ExprTag::MData => {
            let c0 = memo[&(ExprId(hot.a), depth)];
            pool.rebuild_compound(orig, hot, c0, ExprId::INVALID, ExprId::INVALID)
        }
        ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => orig,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{KernelEnv, TcState};
    use crate::types::{Decl, DefinitionSafety, ReducibilityHints};

    #[test]
    fn application_cache_is_bound_to_its_original_arena() {
        let mut a = GlobalArena::new();
        let mut b = GlobalArena::new();
        let af = a.intern_bvar(0);
        let aa = a.intern_bvar(1);
        let bf = b.intern_bvar(0);
        let ba = b.intern_bvar(1);
        assert_eq!((af, aa), (bf, ba));
        b.intern_bvar(2);
        let ax = a.intern_app(af, aa);
        let bx = b.intern_app(bf, ba);
        assert_ne!(ax, bx);
        let mut ap = ExprPool::new(&a);
        let mut bp = ExprPool::new(&b);
        for _ in 0..3 {
            assert!(std::ptr::eq(ap.arena(), &a));
            assert!(std::ptr::eq(bp.arena(), &b));
            assert_eq!(ap.mk_app(af, aa), ax);
            assert_eq!(bp.mk_app(bf, ba), bx);
            ap.clear_scratch();
            bp.clear_scratch();
        }
    }

    #[test]
    fn global_app_cache_checks_full_keys_and_survives_scratch_reset() {
        let mut arena = GlobalArena::new();
        let f = arena.intern_bvar(0);
        let apps: Vec<_> = (0..1024).map(|i| {
            let arg = arena.intern_nat_u64(i);
            (arg, arena.intern_app(f, arg))
        }).collect();
        let mut pool = ExprPool::new(&arena);
        // More keys than slots guarantees collisions. Repeated mixed-order
        // queries must return exact global IDs, including after scratch resets.
        for round in 0..3 {
            for i in 0..apps.len() {
                let (arg, expected) = apps[(i * 173 + round) % apps.len()];
                assert_eq!(pool.mk_app(f, arg), expected);
                assert_eq!(pool.mk_app(f, arg), expected);
            }
            pool.clear_scratch();
        }
        assert_eq!(pool.scratch_len(), 0);
    }

    #[test]
    fn expr_store_dispatch_global_and_scratch() {
        let mut arena = GlobalArena::new();
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let nf = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let g_const = arena.intern_const(nf, &[lu]);
        let huge = BigUint::parse_bytes(b"9999999999999999999999999999", 10).unwrap();
        let g_big = arena.intern_nat_big(&huge);
        let g_str = arena.intern_str("global_s");
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let g_lam = arena.intern_lam(nu, prop, b0, BinderInfo::Implicit);

        assert!(ExprStore::get_expr(&arena, g_const).is_some());
        assert_eq!(ExprStore::get_const_levels(&arena, g_const), Some(&[lu][..]));
        assert_eq!(ExprStore::get_bignat(&arena, g_big), Some(&huge));
        assert_eq!(ExprStore::get_str(&arena, g_str), Some("global_s"));
        assert_eq!(
            ExprStore::get_binder(&arena, g_lam),
            Some(ColdBinder {
                name: nu,
                info: BinderInfo::Implicit
            })
        );

        let mut pool = ExprPool::new(&arena);
        let nv = arena.lookup_name_str(NameId::ANONYMOUS, "u").unwrap();
        let l_succ = pool.levels.mk_succ(lu);
        let s_const = pool.mk_const(nf, &[l_succ]);
        assert_ne!(s_const.0 & SCRATCH_EXPR_BIT, 0);
        assert_eq!(pool.get_const_levels(s_const), Some(&[l_succ][..]));
        assert_eq!(pool.get_const_levels(g_const), Some(&[lu][..]));
        assert_eq!(pool.get_level(l_succ), Some(LevelNode::Succ(lu)));
        // GlobalArena cannot see scratch IDs
        assert_eq!(ExprStore::get_expr(&arena, s_const), None);

        let huge2 = BigUint::parse_bytes(b"123456789012345678901234567890", 10).unwrap();
        let s_big = pool.mk_nat(NatVal::Big(huge2.clone()));
        assert_eq!(pool.get_bignat(s_big), Some(&huge2));
        assert_eq!(pool.get_nat_val(s_big), Some(NatVal::Big(huge2)));
        assert_eq!(pool.get_nat_val(g_big), Some(NatVal::Big(huge)));

        let s_small = pool.mk_nat(NatVal::Big(BigUint::from(42u64)));
        assert_eq!(pool.get_nat_val(s_small), Some(NatVal::Small(42)));
        assert_eq!(pool.get_bignat(s_small), None);

        let s_str = pool.mk_str("scratch_s");
        assert_eq!(pool.get_str(s_str), Some("scratch_s"));
        assert_eq!(pool.get_str(g_str), Some("global_s"));

        assert_eq!(pool.mk_lam(nv, prop, b0, BinderInfo::StrictImplicit), g_lam);

        let b1 = pool.mk_bvar(1);
        let s_lam = pool.mk_lam(nv, prop, b1, BinderInfo::StrictImplicit);
        assert_eq!(
            pool.get_binder(s_lam),
            Some(ColdBinder {
                name: nv,
                info: BinderInfo::StrictImplicit
            })
        );
        // Hash-consing in scratch ignores binder name & info.
        let s_lam2 = pool.mk_lam(NameId::ANONYMOUS, prop, b1, BinderInfo::Default);
        assert_eq!(s_lam, s_lam2);
    }

    #[test]
    fn transform_workspaces_isolate_nested_shifts_and_reused_scratch_ids() {
        let mut arena = GlobalArena::new();
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u));
        let sort_u = arena.intern_sort(lu);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let body = arena.intern_lam(NameId::ANONYMOUS, sort_u, b1, BinderInfo::Default);
        let mut pool = ExprPool::new(&arena);
        for round in 0..4 {
            pool.clear_scratch();
            let fv = pool.mk_fvar(FVarId(round));
            let arg = pool.mk_app(fv, b0);
            // The outer substitution must keep its memo while shifting an open
            // compound argument under the lambda in a second workspace.
            let result = pool.instantiate_bvar0(body, arg);
            let shifted = pool.mk_app(fv, b1);
            assert_eq!(result, pool.mk_lam(NameId::ANONYMOUS, sort_u, shifted, BinderInfo::Default));
            let batch = pool.instantiate_bvars(body, &[arg, b0]);
            assert_eq!(batch, result);
            let level = pool.levels.mk_const(round + 1);
            let specialized = pool.subst_levels(result, &[u], &[level]);
            let sort = pool.mk_sort(level);
            assert_eq!(specialized, pool.mk_lam(NameId::ANONYMOUS, sort, shifted, BinderInfo::Default));
            let abstracted = pool.abstract_fvar(shifted, FVarId(round));
            assert_eq!(abstracted, pool.mk_app(b0, b1));
            assert!(pool.depth_workspaces.iter().all(|w| w.memo.is_empty() && w.stack.is_empty()));
            assert!(pool.level_workspace.memo.is_empty() && pool.level_workspace.stack.is_empty());
        }
    }

    #[test]
    fn instantiate_abstract_shift_subst_levels_and_mdata() {
        let mut arena = GlobalArena::new();
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort0 = arena.intern_sort(LevelId::ZERO);
        let sort_u = arena.intern_sort(lu);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let const8 = arena.intern_const(nx, &[lu; 8]);
        let const9 = arena.intern_const(nx, &[lu; 9]);

        let mut pool = ExprPool::new(&arena);
        let fv1 = FVarId(1);
        let fv2 = FVarId(2);
        let f1_expr = pool.mk_fvar(fv1);
        let f2_expr = pool.mk_fvar(fv2);

        // `fun (_ : Sort 0) => fvar(1) #1` -> abstract fv1 => `fun (_ : Sort 0) => #1 #1`
        let body = pool.mk_app(f1_expr, b1);
        let lam = pool.mk_lam(nx, sort0, body, BinderInfo::Default);
        let abs = pool.abstract_fvar(lam, fv1);
        let abs_hot = pool.get_expr(abs).unwrap();
        assert_eq!(abs_hot.tag, ExprTag::Lam);
        assert_eq!(abs_hot.flags & expr_flags::HAS_FVAR, 0);
        assert_eq!(abs_hot.loose_bvar_range, 1);

        // Instantiate #0 with f2_expr on `abs` body (first peel lambda):
        let inner_abs = ExprId(abs_hot.b); // `#1 #1`
        let inst1 = pool.instantiate_bvar0(inner_abs, f2_expr);
        // `#1` lowers to `#0`
        let sb0 = pool.mk_bvar(0);
        let expected_app = pool.mk_app(sb0, sb0);
        assert_eq!(inst1, expected_app);

        // Batch instantiate `#0 -> f1_expr, #1 -> f2_expr` on `(#0 #1) #2`
        let t01 = pool.mk_app(b0, b1);
        let t012 = pool.mk_app(t01, b2);
        let batch = pool.instantiate_bvars(t012, &[f1_expr, f2_expr]);
        let f12 = pool.mk_app(f1_expr, f2_expr);
        let expected_batch = pool.mk_app(f12, sb0);
        assert_eq!(batch, expected_batch);

        // `lower_bvar0` on `fun _ => #2` (inside 1 binder, `#2` is root `#1`, lowers to `#1`)
        let lam_b2 = pool.mk_lam(nx, sort0, b2, BinderInfo::Default);
        let lowered = pool.lower_bvar0(lam_b2);
        let sb1 = pool.mk_bvar(1);
        let expected_lowered = pool.mk_lam(nx, sort0, sb1, BinderInfo::Default);
        assert_eq!(lowered, expected_lowered);

        // `shift_bvars` on open term under binder
        let shifted = pool.shift_bvars(lam_b2, 3, 1);
        let b5 = pool.mk_bvar(5);
        let expected_shifted = pool.mk_lam(nx, sort0, b5, BinderInfo::Default);
        assert_eq!(shifted, expected_shifted);

        // `subst_levels`: `Sort u -> Sort (succ 0)`
        let l1 = pool.levels.mk_const(1);
        let lam_u = pool.mk_lam(nx, sort_u, b0, BinderInfo::Default);
        let lam_1 = pool.subst_levels(lam_u, &[nu], &[l1]);
        let sort1 = pool.mk_sort(l1);
        assert_eq!(lam_1, pool.mk_lam(nx, sort1, b0, BinderInfo::Default));
        assert_eq!(
            pool.get_expr(lam_1).unwrap().flags & expr_flags::HAS_LEVEL_PARAM,
            0
        );

        // Both sides of the inline-buffer boundary, with global and scratch
        // cold level lists. Unused parameters must leave the original ID alone.
        for (global, len) in [(const8, 8), (const9, 9)] {
            assert_eq!(pool.subst_levels(global, &[nx], &[l1]), global);
            let result = pool.subst_levels(global, &[nu], &[l1]);
            assert_eq!(pool.get_const_levels(result).unwrap(), vec![l1; len]);
            let scratch_level = pool.levels.mk_succ(lu);
            let scratch = pool.mk_const(nx, &vec![scratch_level; len]);
            let result = pool.subst_levels(scratch, &[nu], &[l1]);
            let expected_level = pool.levels.mk_succ(l1);
            assert_eq!(pool.get_const_levels(result).unwrap(), vec![expected_level; len]);
        }

        // `strip_mdata`
        let md1 = pool.mk_mdata(sort_u);
        let md2 = pool.mk_mdata(md1);
        assert_eq!(pool.strip_mdata(md2), sort_u);
    }

    #[test]
    fn deep_chain_no_stack_overflow_and_reset_invariants() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);

        let mut pool = ExprPool::new(&arena);
        let mut cur = pool.mk_fvar(FVarId(7));
        for _ in 0..12_000 {
            cur = pool.mk_lam(NameId::ANONYMOUS, sort_u, cur, BinderInfo::Default);
        }
        let abs = pool.abstract_fvar(cur, FVarId(7));
        assert_eq!(pool.get_expr(abs).unwrap().loose_bvar_range, 1);
        let closed = pool.mk_lam(NameId::ANONYMOUS, sort_u, abs, BinderInfo::Default);
        assert_eq!(pool.get_expr(closed).unwrap().loose_bvar_range, 0);
        let l1 = pool.levels.mk_const(1);
        let sub = pool.subst_levels(closed, &[nu], &[l1]);
        assert_eq!(
            pool.get_expr(sub).unwrap().flags & expr_flags::HAS_LEVEL_PARAM,
            0
        );

        // Verify LocalCtx monotonic FVarIds and KernelEnv persistent levels across reset_for_decl.
        let mut env = KernelEnv::new(&arena);
        let mut tc = TcState::new(&arena);
        tc.reset_for_decl(&env, &[nu]);
        let fv_a = tc.local_ctx.push_local(prop, BinderInfo::Default);
        let fv_b = tc.local_ctx.push_let(prop, prop, BinderInfo::Default);
        assert_ne!(fv_a, fv_b);
        tc.local_ctx.pop_to(1);
        let fv_c = tc.local_ctx.push_local(prop, BinderInfo::Default);
        assert_ne!(fv_c, fv_b);
        assert!(tc.local_ctx.get(fv_b).is_none());
        assert_eq!(tc.local_ctx.get(fv_c).unwrap().id, fv_c);

        let scratch_lvl = tc.pool.levels.mk_succ(lu);
        let persisted_lvl = env.persist_level(&tc.pool.levels, scratch_lvl);
        assert_eq!(env.persistent_levels[persisted_lvl.0 as usize], LevelNode::Succ(lu));

        tc.reset_for_decl(&env, &[]);
        assert_eq!(tc.pool.scratch_len(), 0);
        // `reset_for_decl` skips eager level sync; verify lazy `resolve_persisted_level` works
        // even after unrelated scratch levels have already been allocated in `tc.pool.levels`.
        let other_scratch = tc.pool.levels.mk_succ(LevelId::ZERO);
        let resolved = env.resolve_persisted_level(&mut tc.pool.levels, persisted_lvl);
        assert_eq!(tc.pool.get_level(resolved), Some(LevelNode::Succ(lu)));
        assert_eq!(
            tc.pool.get_level(other_scratch),
            Some(LevelNode::Succ(LevelId::ZERO))
        );
        env.sync_levels_into(&mut tc.pool);
        assert_eq!(tc.pool.get_level(persisted_lvl), Some(LevelNode::Succ(lu)));
        let fv_d = tc.local_ctx.alloc_fvar();
        assert!(fv_d.0 > fv_c.0);

        // Keep Decl import exercised
        let _ = Decl::Axiom {
            name: nu,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        };
        let _ = (DefinitionSafety::Safe, ReducibilityHints::Abbrev);
    }

    #[test]
    fn u16_max_saturation_let_proj_and_diamond_dag() {
        let mut arena = GlobalArena::new();
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let ns = arena.intern_name_str(NameId::ANONYMOUS, "S");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort0 = arena.intern_sort(LevelId::ZERO);
        let sort_u = arena.intern_sort(lu);

        let mut pool = ExprPool::new(&arena);
        // u16::MAX saturation
        let b_huge = pool.mk_bvar(70_000);
        assert_eq!(pool.get_expr(b_huge).unwrap().loose_bvar_range, u16::MAX);
        let lam_huge = pool.mk_lam(NameId::ANONYMOUS, sort0, b_huge, BinderInfo::Default);
        assert_eq!(pool.get_expr(lam_huge).unwrap().loose_bvar_range, u16::MAX);
        let shifted = pool.shift_bvars(lam_huge, -1, 1);
        assert_eq!(pool.get_expr(shifted).unwrap().loose_bvar_range, u16::MAX);

        // LetE non_dep preservation + Proj + MData
        let fv = FVarId(99);
        let fv_e = pool.mk_fvar(fv);
        let b0 = pool.mk_bvar(0);
        let let_nd = pool.mk_let(NameId::ANONYMOUS, sort_u, fv_e, b0, true);
        let proj = pool.mk_proj(ns, 2, let_nd);
        let md = pool.mk_mdata(proj);
        assert_ne!(pool.get_expr(let_nd).unwrap().flags & expr_flags::NON_DEP_LET, 0);
        assert_eq!(pool.get_expr(proj).unwrap().flags & expr_flags::NON_DEP_LET, 0);

        let abs = pool.abstract_fvar(md, fv);
        let l0 = LevelId::ZERO;
        let sub = pool.subst_levels(abs, &[nu], &[l0]);
        let unwrapped = pool.strip_mdata(sub);
        let p_hot = pool.get_expr(unwrapped).unwrap();
        assert_eq!(p_hot.tag, ExprTag::Proj);
        let l_hot = pool.get_expr(ExprId(p_hot.c)).unwrap();
        assert_eq!(l_hot.tag, ExprTag::LetE);
        assert_ne!(l_hot.flags & expr_flags::NON_DEP_LET, 0);
        assert_eq!(l_hot.flags & expr_flags::HAS_FVAR, 0);
        assert_eq!(l_hot.flags & expr_flags::HAS_LEVEL_PARAM, 0);

        // Diamond DAG of depth 60 (2^60 AST leaves if unmemoized!)
        let mut dag = pool.mk_fvar(FVarId(5));
        for _ in 0..60 {
            dag = pool.mk_app(dag, dag);
        }
        let dag_abs = pool.abstract_fvar(dag, FVarId(5));
        let dag_inst = pool.instantiate_bvar0(dag_abs, sort0);
        let mut expected = sort0;
        for _ in 0..60 {
            expected = pool.mk_app(expected, expected);
        }
        assert_eq!(dag_inst, expected);
    }

    #[test]
    fn mk_preserves_global_expr_ids_when_all_children_global() {
        let mut arena = GlobalArena::new();
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let nf = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let ns = arena.intern_name_str(NameId::ANONYMOUS, "S");
        let lu = arena.intern_level(LevelNode::Param(nu));

        let g_b0 = arena.intern_bvar(0);
        let g_sort0 = arena.intern_sort(LevelId::ZERO);
        let g_const = arena.intern_const(nf, &[lu]);
        let g_app = arena.intern_app(g_const, g_sort0);
        let g_lam = arena.intern_lam(nx, g_sort0, g_b0, BinderInfo::Implicit);
        let g_pi = arena.intern_forall(nx, g_sort0, g_b0, BinderInfo::Default);
        let g_let_dep = arena.intern_let(nx, g_sort0, g_sort0, g_b0, false);
        let g_let_nondep = arena.intern_let(nx, g_sort0, g_sort0, g_b0, true);
        let g_proj = arena.intern_proj(ns, 1, g_const);
        let g_mdata = arena.intern_mdata(g_app);
        let g_nat_u64 = arena.intern_nat_u64(77);
        let huge = BigUint::parse_bytes(b"99999999999999999999999999999", 10).unwrap();
        let g_nat_big = arena.intern_nat_big(&huge);
        let g_str = arena.intern_str("global_lit");

        let mut pool = ExprPool::new(&arena);
        assert_eq!(pool.mk_bvar(0), g_b0);
        assert_eq!(pool.mk_sort(LevelId::ZERO), g_sort0);
        assert_eq!(pool.mk_const(nf, &[lu]), g_const);
        assert_eq!(pool.mk_app(g_const, g_sort0), g_app);
        // Alpha-eq preserves global id even with different binder name/info
        assert_eq!(
            pool.mk_lam(NameId::ANONYMOUS, g_sort0, g_b0, BinderInfo::Default),
            g_lam
        );
        assert_eq!(
            pool.mk_forall(NameId::ANONYMOUS, g_sort0, g_b0, BinderInfo::Implicit),
            g_pi
        );
        assert_eq!(
            pool.mk_let(NameId::ANONYMOUS, g_sort0, g_sort0, g_b0, false),
            g_let_dep
        );
        assert_eq!(
            pool.mk_let(NameId::ANONYMOUS, g_sort0, g_sort0, g_b0, true),
            g_let_nondep
        );
        assert_eq!(pool.mk_proj(ns, 1, g_const), g_proj);
        assert_eq!(pool.mk_mdata(g_app), g_mdata);
        assert_eq!(pool.mk_nat_u64(77), g_nat_u64);
        assert_eq!(pool.mk_nat_big(&BigUint::from(77u64)), g_nat_u64);
        assert_eq!(pool.mk_nat_big(&huge), g_nat_big);
        assert_eq!(pool.mk_str("global_lit"), g_str);
        // Zero scratch nodes should have been allocated!
        assert_eq!(pool.scratch_len(), 0);

        // Scratch level or scratch child must NOT hit global and allocates in scratch.
        let l_scratch = pool.levels.mk_succ(lu);
        let s_sort = pool.mk_sort(l_scratch);
        assert_ne!(s_sort.0 & SCRATCH_EXPR_BIT, 0);
        let s_const = pool.mk_const(nf, &[l_scratch]);
        assert_ne!(s_const.0 & SCRATCH_EXPR_BIT, 0);
        let s_app = pool.mk_app(g_const, s_sort);
        assert_ne!(s_app.0 & SCRATCH_EXPR_BIT, 0);
    }

    #[test]
    fn issue270_expr_pool_shrink_if_bloated_no_dangling_indices() {
        let arena = GlobalArena::new();
        let mut pool = ExprPool::new(&arena);

        // Case 1: Bloat `scratch_cold_bignats` past 4,096 while `scratch_exprs` stays small (< 65,536).
        // Calling `shrink_if_bloated` directly without `clear_scratch` must not leave dangling
        // `scratch_exprs` / `scratch_table` indices pointing into cleared `scratch_cold_bignats`.
        let base = BigUint::from(1u64) << 70usize;
        for i in 0..4_200u64 {
            let v = &base + i;
            let _ = pool.mk_nat_big(&v);
        }
        assert!(pool.scratch_cold_bignats.capacity() > 4_096);
        assert!(pool.scratch_exprs.capacity() <= 65_536);

        pool.shrink_if_bloated();
        assert_eq!(pool.scratch_len(), 0);
        // Re-inserting bignats (and forcing table lookups/rehash) must work cleanly with zero panic.
        for i in 0..128u64 {
            let v = &base + i;
            let id = pool.mk_nat_big(&v);
            assert_eq!(pool.get_bignat(id), Some(&v));
        }

        // Case 2: Bloat `levels.scratch` past 16,384 while `scratch_exprs` holds scratch Sort nodes.
        pool.clear_scratch();
        let mut l = LevelId::ZERO;
        for _ in 0..17_000 {
            l = pool.levels.mk_succ(l);
        }
        let s_expr = pool.mk_sort(l);
        assert!(pool.get_expr(s_expr).is_some());
        pool.shrink_if_bloated();
        assert_eq!(pool.scratch_len(), 0);
        let l1 = pool.levels.mk_succ(LevelId::ZERO);
        let s1 = pool.mk_sort(l1);
        assert_eq!(pool.get_expr(s1).unwrap().a, l1.0);
    }
}

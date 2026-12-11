//! Tier-1 Global Immutable Arena (Role 1 Exclusive Territory).
//!
//! Provides 16-byte cache-aligned hot expression storage with full structural Hash-Consing
//! for `Name`, `Level`, and `Expr`. Expression Hash-Consing strictly ignores `BinderName`
//! and `BinderInfo` so alpha-equivalent expressions share the exact same `ExprId`.

use crate::types::*;
use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_arena_id() -> u64 {
    let id = NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed);
    assert!(id != 0 && id != u64::MAX, "GlobalArena identity counter exhausted");
    id
}

// Re-verify frozen 16-byte cache-line layout invariant.
const _: () = assert!(std::mem::size_of::<ExprHot>() == 16);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<NameNode>() == 16);

const EMPTY_SLOT: u32 = u32::MAX;
// Reserve the all-ones index so a packed entry can never equal EMPTY_SLOT.
const PACKED_ID_MASK: u32 = 0x00ff_ffff;
const MAX_GLOBAL_EXPR_ID: usize = 0x8000_0000;
const PROP_FLAGS: u8 = expr_flags::HAS_FVAR | expr_flags::HAS_LEVEL_PARAM;

/// Four bytes per slot: initially a 24-bit index and an 8-bit hash fingerprint.
/// Growing IDs progressively take fingerprint bits, up to a full 32-bit index.
/// Fingerprints only reject candidates;
/// every possible match still uses exact structural equality in the arena.
#[derive(Clone, Debug)]
struct InternTable {
    slots: Vec<u32>,
    len: usize,
    id_mask: u32,
}

impl Default for InternTable {
    fn default() -> Self {
        Self { slots: Vec::new(), len: 0, id_mask: PACKED_ID_MASK }
    }
}

impl InternTable {
    fn with_capacity(expected_items: usize) -> Self {
        if expected_items == 0 {
            return Self::default();
        }
        // Maintain <= 70% load factor.
        let min_slots = (expected_items.saturating_mul(10) / 7)
            .saturating_add(1)
            .max(64);
        let cap = min_slots
            .checked_next_power_of_two()
            .expect("InternTable capacity overflow");
        Self {
            slots: vec![EMPTY_SLOT; cap],
            len: 0,
            id_mask: PACKED_ID_MASK,
        }
    }

    #[inline]
    fn find(&self, hash: u64, eq: impl FnMut(u32) -> bool) -> Option<u32> {
        self.find_or_slot(hash, eq).ok()
    }

    /// Probe once, returning `Ok(id)` on hit or `Err(empty_slot_idx)` on miss
    /// (`Err(usize::MAX)` when the table is still empty).
    #[inline]
    fn find_or_slot(&self, hash: u64, mut eq: impl FnMut(u32) -> bool) -> Result<u32, usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return Err(usize::MAX);
        }
        let mask = cap - 1;
        let fingerprint_mask = !self.id_mask;
        let fingerprint = ((hash >> 32) as u32) & fingerprint_mask;
        let mut idx = (hash as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot == EMPTY_SLOT {
                return Err(idx);
            }
            if slot & fingerprint_mask == fingerprint && eq(slot & self.id_mask) {
                return Ok(slot & self.id_mask);
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Insert `id` directly into the `empty_idx` returned by `find_or_slot`, avoiding a second
    /// linear probe on the common path when neither `widen_ids` nor `grow` is required.
    #[inline]
    fn insert_at_or_grow(
        &mut self,
        empty_idx: usize,
        hash: u64,
        id: u32,
        rehash_fn: impl Fn(u32) -> u64,
    ) {
        if id < self.id_mask
            && empty_idx < self.slots.len()
            && (self.len + 1) * 10 < self.slots.len() * 7
        {
            debug_assert_eq!(self.slots[empty_idx], EMPTY_SLOT);
            self.slots[empty_idx] = id | (((hash >> 32) as u32) & !self.id_mask);
            self.len += 1;
            return;
        }
        self.insert_unique(hash, id, rehash_fn);
    }

    #[inline]
    fn drop_storage(&mut self) {
        self.slots = Vec::new();
        self.len = 0;
        self.id_mask = PACKED_ID_MASK;
    }

    #[inline]
    fn insert_unique(&mut self, hash: u64, id: u32, rehash_fn: impl Fn(u32) -> u64) {
        if id >= self.id_mask {
            self.widen_ids(id);
        }
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            let new_cap = (self.slots.len() * 2).max(64);
            self.grow(new_cap, rehash_fn);
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            if self.slots[idx] == EMPTY_SLOT {
                self.slots[idx] = id | (((hash >> 32) as u32) & !self.id_mask);
                self.len += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    fn widen_ids(&mut self, id: u32) {
        // Include an extra index value so an all-ones packed ID can never
        // collide with EMPTY_SLOT, even if its fingerprint is also all ones.
        let new_mask = u32::MAX >> id.saturating_add(1).leading_zeros();
        debug_assert!(new_mask > self.id_mask);
        if self.len != 0 {
            // Keep the original ID and the remaining high fingerprint bits.
            // No arena-node reads or rehashing are needed for this conversion.
            let keep = self.id_mask | !new_mask;
            for slot in &mut self.slots {
                if *slot != EMPTY_SLOT { *slot &= keep; }
            }
        }
        self.id_mask = new_mask;
    }

    #[cold]
    fn grow(&mut self, new_cap: usize, rehash_fn: impl Fn(u32) -> u64) {
        debug_assert!(new_cap.is_power_of_two());
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        let mask = new_cap - 1;
        for &slot in &self.slots {
            if slot != EMPTY_SLOT {
                let id = slot & self.id_mask;
                let h = rehash_fn(id);
                let mut idx = (h as usize) & mask;
                while new_slots[idx] != EMPTY_SLOT {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = id | (((h >> 32) as u32) & !self.id_mask);
            }
        }
        self.slots = new_slots;
    }

    #[inline]
    fn clear_slots(&mut self) {
        self.slots.fill(EMPTY_SLOT);
        self.len = 0;
        self.id_mask = PACKED_ID_MASK;
    }

    /// Remove `id` (hashed at `hash`) using backward-shift deletion so open-addressing
    /// probe chains remain intact with zero tombstones.
    fn remove(&mut self, hash: u64, id: u32, rehash_fn: impl Fn(u32) -> u64) -> bool {
        let cap = self.slots.len();
        if cap == 0 {
            return false;
        }
        let mask = cap - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == EMPTY_SLOT {
                return false;
            }
            if slot & self.id_mask == id {
                break;
            }
            pos = (pos + 1) & mask;
        }

        let mut gap = pos;
        let mut cur = (gap + 1) & mask;
        loop {
            let s = self.slots[cur];
            if s == EMPTY_SLOT {
                self.slots[gap] = EMPTY_SLOT;
                break;
            }
            let home = (rehash_fn(s & self.id_mask) as usize) & mask;
            if ((gap.wrapping_sub(home)) & mask) < ((cur.wrapping_sub(home)) & mask) {
                self.slots[gap] = s;
                gap = cur;
            }
            cur = (cur + 1) & mask;
        }
        self.len -= 1;
        true
    }

    #[cold]
    fn maybe_shrink_after_rollback(&mut self, rehash_fn: impl Fn(u32) -> u64) {
        if self.slots.len() > 65_536 && self.len.saturating_mul(8) < self.slots.len() {
            let target_cap = if self.len == 0 {
                64
            } else {
                ((self.len * 10) / 7 + 1).max(64).next_power_of_two()
            };
            if target_cap < self.slots.len() {
                self.grow(target_cap, rehash_fn);
            }
        }
    }

    fn rollback_range(
        &mut self,
        start_base: usize,
        ckpt_len: usize,
        old_len: usize,
        rehash_fn: impl Fn(u32) -> u64,
    ) {
        if old_len <= ckpt_len || self.len == 0 {
            return;
        }
        if ckpt_len <= start_base {
            self.clear_slots();
        } else {
            let delta = old_len - ckpt_len;
            if delta.saturating_mul(2) >= self.len {
                self.clear_slots();
                for id in start_base..ckpt_len {
                    let h = rehash_fn(id as u32);
                    self.insert_unique(h, id as u32, &rehash_fn);
                }
            } else {
                for id in ckpt_len..old_len {
                    let h = rehash_fn(id as u32);
                    self.remove(h, id as u32, &rehash_fn);
                }
            }
        }
        self.maybe_shrink_after_rollback(rehash_fn);
    }
}

/// SplitMix64 finalizer ensuring uniform entropy in low bits for power-of-2 masking.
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
fn hash_name_str(parent: NameId, s: &str) -> u64 {
    hash_name_str_component(parent, NameString::hash_text(s))
}

#[inline]
fn hash_name_str_component(parent: NameId, component_hash: u64) -> u64 {
    mix64(component_hash.rotate_left(27) ^ parent.0 as u64 ^ 0x9e37_79b9_7f4a_7c15)
}

#[inline]
fn hash_name_num(parent: NameId, n: u64) -> u64 {
    let mut h = FxHasher::default();
    2u8.hash(&mut h);
    parent.0.hash(&mut h);
    n.hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_name_node(node: &NameNode) -> u64 {
    match node {
        NameNode::Anonymous => 0,
        NameNode::Str { parent, s } => hash_name_str_component(*parent, s.cached_hash()),
        NameNode::Num { parent, n } => hash_name_num(*parent, *n),
    }
}

#[inline]
fn hash_level_node(node: LevelNode) -> u64 {
    let mut h = FxHasher::default();
    node.hash(&mut h);
    mix64(h.finish())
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
    match levels {
        [] => hash_expr_u32_1(ExprTag::Const, name.0),
        [l0] => hash_expr_u32_2(ExprTag::Const, name.0, l0.0),
        [l0, l1] => hash_expr_u32_3(ExprTag::Const, name.0, l0.0, l1.0),
        _ => {
            let mut h = FxHasher::default();
            (ExprTag::Const as u8).hash(&mut h);
            name.0.hash(&mut h);
            levels.len().hash(&mut h);
            for &l in levels {
                l.0.hash(&mut h);
            }
            mix64(h.finish())
        }
    }
}

#[inline]
fn hash_expr_let(ty: ExprId, value: ExprId, body: ExprId, non_dep: bool) -> u64 {
    let ab = ((ty.0 as u64) << 32) | (value.0 as u64);
    let tc = (((ExprTag::LetE as u64) << 33) | ((non_dep as u64) << 32)) | (body.0 as u64);
    mix64(ab ^ mix64(tc))
}

#[inline]
fn hash_expr_nat_u64(v: u64) -> u64 {
    mix64(v ^ (ExprTag::LitNat as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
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

/// Precomputed per-declaration metadata for fast Lazy NbE evaluation.
#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
pub struct DeclMeta {
    /// Number of leading `Lam` binders in the declaration's value (0 if none).
    pub lam_arity: u16,
    /// Bit `i` (`0 <= i < lam_arity.min(64)`) is 1 iff outer lambda parameter `i` may occur
    /// free in the inner body after peeling `lam_arity.min(64)` leading `Lam`s.
    /// A `0` bit guarantees the argument is dead when applied to `>= lam_arity.min(64)` args.
    pub used_args: u64,
    /// Head constant name of the declaration's body after peeling all leading `Lam`/`MData`
    /// and stripping `MData`/`App` spines, or `NameId::ANONYMOUS` if the head is not `Const`.
    pub body_head: NameId,
}

/// Exact slice bounds in `GlobalArena::decls` corresponding to one atomic NDJSON `inductive` block.
/// Enables Role 3 to validate mutual/nested inductive blocks, forged `all` lists, and orphan recursors.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct InductiveBlockSpan {
    pub types_start: u32,
    pub types_end: u32,
    pub ctors_start: u32,
    pub ctors_end: u32,
    pub recs_start: u32,
    pub recs_end: u32,
}

/// Zero-copy input descriptor for `GlobalArena::intern_expr`.
#[derive(Clone, Debug)]
pub enum ExprInput<'a> {
    BVar(u32),
    Sort(LevelId),
    Const {
        name: NameId,
        levels: &'a [LevelId],
    },
    App {
        fn_id: ExprId,
        arg_id: ExprId,
    },
    Lam {
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    },
    ForallE {
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    },
    LetE {
        binder_name: NameId,
        ty: ExprId,
        value: ExprId,
        body: ExprId,
        non_dep: bool,
    },
    LitNatU64(u64),
    LitNatBig(&'a BigUint),
    LitStr(&'a str),
    Proj {
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    },
    MData {
        inner: ExprId,
    },
    FVar(FVarId),
}

/// Exact Lean 4 kernel native binary `Nat` reduction operations (14 ops; strictly excludes `Nat.log2`/`Nat.pred`).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum NativeNatBinOp {
    Add,
    Sub,
    Mul,
    Pow,
    Gcd,
    Mod,
    Div,
    Beq,
    Ble,
    Land,
    Lor,
    Xor,
    ShiftLeft,
    ShiftRight,
}

/// Pre-resolved `NameId` table for Lean 4 kernel well-known constants (O(1) lookup, zero arena mutation).
#[derive(Copy, Clone, Debug, Default)]
pub struct WellKnownNames {
    pub nat: Option<NameId>,
    pub nat_zero: Option<NameId>,
    pub nat_succ: Option<NameId>,
    pub nat_add: Option<NameId>,
    pub nat_sub: Option<NameId>,
    pub nat_mul: Option<NameId>,
    pub nat_pow: Option<NameId>,
    pub nat_gcd: Option<NameId>,
    pub nat_mod: Option<NameId>,
    pub nat_div: Option<NameId>,
    pub nat_beq: Option<NameId>,
    pub nat_ble: Option<NameId>,
    pub nat_land: Option<NameId>,
    pub nat_lor: Option<NameId>,
    pub nat_xor: Option<NameId>,
    pub nat_shift_left: Option<NameId>,
    pub nat_shift_right: Option<NameId>,

    pub bool_: Option<NameId>,
    pub bool_true: Option<NameId>,
    pub bool_false: Option<NameId>,

    pub string: Option<NameId>,
    pub string_of_list: Option<NameId>,
    pub string_mk: Option<NameId>,
    pub list: Option<NameId>,
    pub list_nil: Option<NameId>,
    pub list_cons: Option<NameId>,
    pub char_: Option<NameId>,
    pub char_of_nat: Option<NameId>,
    pub uint32: Option<NameId>,

    pub quot: Option<NameId>,
    pub quot_mk: Option<NameId>,
    pub quot_lift: Option<NameId>,
    pub quot_ind: Option<NameId>,
    pub eq: Option<NameId>,
    pub eq_refl: Option<NameId>,

    pub lean_of_reduce_bool: Option<NameId>,
    pub lean_of_reduce_nat: Option<NameId>,
    pub lean_trust_compiler: Option<NameId>,
}

impl WellKnownNames {
    /// Resolve all well-known names against `arena` using read-only O(1) hash lookups.
    pub fn from_arena(arena: &GlobalArena) -> Self {
        Self {
            nat: arena.lookup_name_path(&["Nat"]),
            nat_zero: arena.lookup_name_path(&["Nat", "zero"]),
            nat_succ: arena.lookup_name_path(&["Nat", "succ"]),
            nat_add: arena.lookup_name_path(&["Nat", "add"]),
            nat_sub: arena.lookup_name_path(&["Nat", "sub"]),
            nat_mul: arena.lookup_name_path(&["Nat", "mul"]),
            nat_pow: arena.lookup_name_path(&["Nat", "pow"]),
            nat_gcd: arena.lookup_name_path(&["Nat", "gcd"]),
            nat_mod: arena.lookup_name_path(&["Nat", "mod"]),
            nat_div: arena.lookup_name_path(&["Nat", "div"]),
            nat_beq: arena.lookup_name_path(&["Nat", "beq"]),
            nat_ble: arena.lookup_name_path(&["Nat", "ble"]),
            nat_land: arena.lookup_name_path(&["Nat", "land"]),
            nat_lor: arena.lookup_name_path(&["Nat", "lor"]),
            nat_xor: arena.lookup_name_path(&["Nat", "xor"]),
            nat_shift_left: arena.lookup_name_path(&["Nat", "shiftLeft"]),
            nat_shift_right: arena.lookup_name_path(&["Nat", "shiftRight"]),

            bool_: arena.lookup_name_path(&["Bool"]),
            bool_true: arena.lookup_name_path(&["Bool", "true"]),
            bool_false: arena.lookup_name_path(&["Bool", "false"]),

            string: arena.lookup_name_path(&["String"]),
            string_of_list: arena.lookup_name_path(&["String", "ofList"]),
            string_mk: arena.lookup_name_path(&["String", "mk"]),
            list: arena.lookup_name_path(&["List"]),
            list_nil: arena.lookup_name_path(&["List", "nil"]),
            list_cons: arena.lookup_name_path(&["List", "cons"]),
            char_: arena.lookup_name_path(&["Char"]),
            char_of_nat: arena.lookup_name_path(&["Char", "ofNat"]),
            uint32: arena.lookup_name_path(&["UInt32"]),

            quot: arena.lookup_name_path(&["Quot"]),
            quot_mk: arena.lookup_name_path(&["Quot", "mk"]),
            quot_lift: arena.lookup_name_path(&["Quot", "lift"]),
            quot_ind: arena.lookup_name_path(&["Quot", "ind"]),
            eq: arena.lookup_name_path(&["Eq"]),
            eq_refl: arena.lookup_name_path(&["Eq", "refl"]),

            lean_of_reduce_bool: arena.lookup_name_path(&["Lean", "ofReduceBool"]),
            lean_of_reduce_nat: arena.lookup_name_path(&["Lean", "ofReduceNat"]),
            lean_trust_compiler: arena.lookup_name_path(&["Lean", "trustCompiler"]),
        }
    }

    #[inline]
    pub fn nat_bin_op(&self, name: NameId) -> Option<NativeNatBinOp> {
        let n = Some(name);
        if n == self.nat_add {
            Some(NativeNatBinOp::Add)
        } else if n == self.nat_sub {
            Some(NativeNatBinOp::Sub)
        } else if n == self.nat_mul {
            Some(NativeNatBinOp::Mul)
        } else if n == self.nat_pow {
            Some(NativeNatBinOp::Pow)
        } else if n == self.nat_gcd {
            Some(NativeNatBinOp::Gcd)
        } else if n == self.nat_mod {
            Some(NativeNatBinOp::Mod)
        } else if n == self.nat_div {
            Some(NativeNatBinOp::Div)
        } else if n == self.nat_beq {
            Some(NativeNatBinOp::Beq)
        } else if n == self.nat_ble {
            Some(NativeNatBinOp::Ble)
        } else if n == self.nat_land {
            Some(NativeNatBinOp::Land)
        } else if n == self.nat_lor {
            Some(NativeNatBinOp::Lor)
        } else if n == self.nat_xor {
            Some(NativeNatBinOp::Xor)
        } else if n == self.nat_shift_left {
            Some(NativeNatBinOp::ShiftLeft)
        } else if n == self.nat_shift_right {
            Some(NativeNatBinOp::ShiftRight)
        } else {
            None
        }
    }

    #[inline]
    pub fn is_decline_axiom(&self, name: NameId) -> bool {
        let n = Some(name);
        n == self.lean_of_reduce_bool
            || n == self.lean_of_reduce_nat
            || n == self.lean_trust_compiler
    }
}

/// Exact watermarks for `GlobalArena::checkpoint` / `GlobalArena::rollback`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArenaCheckpoint {
    pub names_len: usize,
    pub levels_len: usize,
    pub exprs_len: usize,
    pub cold_binders_len: usize,
    pub cold_levels_len: usize,
    pub cold_bignats_len: usize,
    pub cold_strings_len: usize,
    pub decls_len: usize,
    pub inductive_blocks_len: usize,
    pub extra_theorems_len: usize,
}

/// Global immutable environment tables populated by `EnvSource` (NDJSON or `.olean`).
#[derive(Debug)]
pub struct GlobalArena {
    pub names: Vec<NameNode>,
    pub levels: Vec<LevelNode>,
    pub expr_hot: Vec<ExprHot>,
    pub cold_binders: Vec<ColdBinder>,
    pub cold_levels: Vec<LevelId>,
    pub cold_bignats: Vec<BigUint>,
    pub cold_strings: Vec<Box<str>>,
    pub decls: Vec<Decl>,
    pub decl_by_name: FxHashMap<NameId, DeclId>,
    /// Per-level flag: true iff the `LevelNode` transitively contains any `LevelNode::Param`.
    pub level_has_param: Vec<bool>,
    /// Per-declaration precomputed metadata (parallel to `decls`).
    pub decl_meta: Vec<DeclMeta>,
    /// Block grouping spans for atomic `inductive` declarations (parallel to NDJSON inductive lines).
    pub inductive_blocks: Vec<InductiveBlockSpan>,
    /// Re-exported `Decl::Theorem` copies with identical signature to a primary declaration in
    /// `decls` but a distinct proof body (`val`) that must still be type-checked and axiom-audited.
    pub extra_theorems: Vec<Decl>,
    /// Optional export format version from `"meta"."format"."version"`.
    pub format_version: Option<Box<str>>,

    // Compact 4-byte-per-slot open-addressing hash-cons tables.
    name_table: InternTable,
    // Non-owning component dictionary. Sparse representative NameIds are
    // recorded in creation order so rollback removes exactly new components
    // without retaining any Arc or scanning every surviving name.
    name_components: InternTable,
    component_names: Vec<NameId>,
    level_table: InternTable,
    expr_table: InternTable,
    /// Monotonically assigned, non-reusable identity for cross-arena cache isolation.
    arena_id: u64,
    /// Monotonically incremented on rollback/replacement so cross-call caches invalidate stale IDs.
    mutation_epoch: u64,
}

impl Default for GlobalArena {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalArena {
    pub fn new() -> Self {
        Self::with_capacity(0, 0, 0, 0)
    }

    pub fn with_capacity(
        names_cap: usize,
        levels_cap: usize,
        exprs_cap: usize,
        decls_cap: usize,
    ) -> Self {
        let mut names = Vec::with_capacity(names_cap.max(1));
        names.push(NameNode::Anonymous);

        let mut levels = Vec::with_capacity(levels_cap.max(1));
        levels.push(LevelNode::Zero);

        let mut level_has_param = Vec::with_capacity(levels_cap.max(1));
        level_has_param.push(false);

        Self {
            names,
            levels,
            expr_hot: Vec::with_capacity(exprs_cap),
            cold_binders: Vec::with_capacity(exprs_cap / 4),
            cold_levels: Vec::with_capacity(exprs_cap / 8),
            cold_bignats: Vec::new(),
            cold_strings: Vec::new(),
            decls: Vec::with_capacity(decls_cap),
            decl_by_name: FxHashMap::with_capacity_and_hasher(decls_cap, Default::default()),
            level_has_param,
            decl_meta: Vec::with_capacity(decls_cap),
            inductive_blocks: Vec::new(),
            extra_theorems: Vec::new(),
            format_version: None,
            name_table: InternTable::with_capacity(names_cap),
            name_components: InternTable::default(),
            component_names: Vec::new(),
            level_table: InternTable::with_capacity(levels_cap),
            expr_table: InternTable::with_capacity(exprs_cap),
            arena_id: alloc_arena_id(),
            mutation_epoch: 0,
        }
    }

    /// Stable, unique identity for this arena instance (preserved across moves and rollbacks).
    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.arena_id
    }

    /// Monotonic mutation epoch (incremented on rollback or staged replacement).
    #[inline]
    pub fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch
    }

    /// Preserve the logical arena identity when replacing an empty staged arena in place.
    #[inline]
    pub(crate) fn copy_arena_id_from(&mut self, other: &GlobalArena) {
        self.arena_id = other.arena_id;
        self.mutation_epoch = other.mutation_epoch.wrapping_add(1);
    }

    // -------------------------------------------------------------------------
    // Name Interning & Queries
    // -------------------------------------------------------------------------

    /// Intern a hierarchical `NameNode` with structural Hash-Consing.
    pub fn intern_name(&mut self, node: NameNode) -> NameId {
        match node {
            NameNode::Anonymous => NameId::ANONYMOUS,
            NameNode::Str { parent, s } => self.intern_name_str_shared(parent, s),
            NameNode::Num { parent, n } => self.intern_name_num(parent, n),
        }
    }

    /// Zero-allocation-on-hit interning for `NameNode::Str`.
    pub fn intern_name_str(&mut self, parent: NameId, s: &str) -> NameId {
        self.intern_name_str_with(parent, s, NameString::hash_text(s), || s.into())
    }

    /// Reuse a decoded component on misses without copying its bytes. Exact
    /// full-name hits still avoid even an Arc clone/drop pair.
    pub(crate) fn intern_shared_name_str(&mut self, parent: NameId, s: &NameString) -> NameId {
        self.intern_name_str_with(parent, s, s.cached_hash(), || s.clone())
    }

    fn intern_name_str_with(
        &mut self, parent: NameId, s: &str, component_hash: u64,
        make_component: impl FnOnce() -> NameString,
    ) -> NameId {
        debug_assert!((parent.0 as usize) < self.names.len());
        let h = hash_name_str_component(parent, component_hash);
        let names = &self.names;
        let empty_idx = match self.name_table.find_or_slot(h, |slot| {
            matches!(
                &names[slot as usize],
                NameNode::Str { parent: p, s: existing } if *p == parent && existing.as_ref() == s
            )
        }) {
            Ok(id) => return NameId(id),
            Err(idx) => idx,
        };
        let id = self.names.len() as u32;
        let component_hash = mix64(component_hash);
        let shared = self.lookup_name_component(component_hash, s);
        let new_component = shared.is_none();
        let component = shared.unwrap_or_else(make_component);
        self.names.push(NameNode::Str {
            parent,
            s: component,
        });
        if new_component { self.insert_name_component(component_hash, NameId(id)); }
        let names = &self.names;
        self.name_table
            .insert_at_or_grow(empty_idx, h, id, |slot| hash_name_node(&names[slot as usize]));
        NameId(id)
    }

    fn intern_name_str_shared(&mut self, parent: NameId, s: NameString) -> NameId {
        debug_assert!((parent.0 as usize) < self.names.len());
        let h = hash_name_str_component(parent, s.cached_hash());
        let names = &self.names;
        let empty_idx = match self.name_table.find_or_slot(h, |slot| {
            matches!(
                &names[slot as usize],
                NameNode::Str { parent: p, s: existing } if *p == parent && *existing == s
            )
        }) {
            Ok(id) => return NameId(id),
            Err(idx) => idx,
        };
        let id = self.names.len() as u32;
        let component_hash = mix64(s.cached_hash());
        let shared = self.lookup_name_component(component_hash, &s);
        let new_component = shared.is_none();
        let s = shared.unwrap_or(s);
        self.names.push(NameNode::Str { parent, s });
        if new_component { self.insert_name_component(component_hash, NameId(id)); }
        let names = &self.names;
        self.name_table
            .insert_at_or_grow(empty_idx, h, id, |slot| hash_name_node(&names[slot as usize]));
        NameId(id)
    }

    #[inline]
    fn lookup_name_component(&self, hash: u64, component: &str) -> Option<NameString> {
        let id = self.name_components.find(hash, |id| {
            matches!(&self.names[id as usize], NameNode::Str { s, .. } if s.as_ref() == component)
        })?;
        let NameNode::Str { s, .. } = &self.names[id as usize] else { unreachable!("string component") };
        Some(s.clone())
    }

    fn insert_name_component(&mut self, hash: u64, id: NameId) {
        let names = &self.names;
        self.name_components.insert_unique(hash, id.0, |slot| {
            let NameNode::Str { s, .. } = &names[slot as usize] else { unreachable!("string component") };
            mix64(s.cached_hash())
        });
        self.component_names.push(id);
    }

    fn rollback_name_components(&mut self, name_cutoff: usize) {
        let keep = self.component_names.partition_point(|id| (id.0 as usize) < name_cutoff);
        if keep == self.component_names.len() { return; }
        let names = &self.names;
        let hash = |slot: u32| {
            let NameNode::Str { s, .. } = &names[slot as usize] else { unreachable!("string component") };
            mix64(s.cached_hash())
        };
        if keep == 0 {
            self.name_components.clear_slots();
        } else if (self.component_names.len() - keep).saturating_mul(2) >= self.name_components.len {
            self.name_components.clear_slots();
            for &id in &self.component_names[..keep] {
                self.name_components.insert_unique(hash(id.0), id.0, hash);
            }
        } else {
            for &id in &self.component_names[keep..] {
                self.name_components.remove(hash(id.0), id.0, hash);
            }
        }
        self.component_names.truncate(keep);
        self.name_components.maybe_shrink_after_rollback(hash);
        if self.component_names.capacity() > 65_536
            && self.component_names.len().saturating_mul(8) < self.component_names.capacity()
        {
            self.component_names.shrink_to(keep.max(64));
        }
    }

    /// Intern `NameNode::Num`.
    pub fn intern_name_num(&mut self, parent: NameId, n: u64) -> NameId {
        debug_assert!((parent.0 as usize) < self.names.len());
        let h = hash_name_num(parent, n);
        let names = &self.names;
        let empty_idx = match self.name_table.find_or_slot(h, |slot| {
            matches!(
                names[slot as usize],
                NameNode::Num { parent: p, n: existing } if p == parent && existing == n
            )
        }) {
            Ok(id) => return NameId(id),
            Err(idx) => idx,
        };
        let id = self.names.len() as u32;
        self.names.push(NameNode::Num { parent, n });
        let names = &self.names;
        self.name_table
            .insert_at_or_grow(empty_idx, h, id, |slot| hash_name_node(&names[slot as usize]));
        NameId(id)
    }

    #[inline]
    pub fn get_name(&self, id: NameId) -> &NameNode {
        &self.names[id.0 as usize]
    }

    /// Read-only O(1) lookup for a hierarchical `NameNode::Str` without mutating the arena.
    #[inline]
    pub fn lookup_name_str(&self, parent: NameId, s: &str) -> Option<NameId> {
        let h = hash_name_str(parent, s);
        let names = &self.names;
        self.name_table
            .find(h, |slot| {
                matches!(
                    &names[slot as usize],
                    NameNode::Str { parent: p, s: existing } if *p == parent && existing.as_ref() == s
                )
            })
            .map(NameId)
    }

    /// Read-only hierarchical path lookup (e.g. `&["Nat", "add"]`).
    pub fn lookup_name_path(&self, path: &[&str]) -> Option<NameId> {
        let mut cur = NameId::ANONYMOUS;
        for &seg in path {
            cur = self.lookup_name_str(cur, seg)?;
        }
        Some(cur)
    }

    /// Format a hierarchical `NameId` as a dot-separated string (for diagnostics).
    pub fn format_name(&self, id: NameId) -> String {
        if id == NameId::ANONYMOUS {
            return "[anonymous]".to_string();
        }
        let mut parts: Vec<String> = Vec::new();
        let mut cur = id;
        while cur != NameId::ANONYMOUS {
            match &self.names[cur.0 as usize] {
                NameNode::Anonymous => break,
                NameNode::Str { parent, s } => {
                    parts.push(s.to_string());
                    cur = *parent;
                }
                NameNode::Num { parent, n } => {
                    parts.push(n.to_string());
                    cur = *parent;
                }
            }
        }
        parts.reverse();
        parts.join(".")
    }

    // -------------------------------------------------------------------------
    // Level Interning & Queries
    // -------------------------------------------------------------------------

    /// Intern a universe `LevelNode` with structural Hash-Consing and `has_param` tracking.
    pub fn intern_level(&mut self, node: LevelNode) -> LevelId {
        if node == LevelNode::Zero {
            return LevelId::ZERO;
        }
        let h = hash_level_node(node);
        let levels = &self.levels;
        let empty_idx = match self
            .level_table
            .find_or_slot(h, |slot| levels[slot as usize] == node)
        {
            Ok(id) => return LevelId(id),
            Err(idx) => idx,
        };

        let has_param = match node {
            LevelNode::Zero => false,
            LevelNode::Succ(u) => self.level_has_param[u.0 as usize],
            LevelNode::Max(u, v) | LevelNode::IMax(u, v) => {
                self.level_has_param[u.0 as usize] || self.level_has_param[v.0 as usize]
            }
            LevelNode::Param(_) => true,
        };

        let id = self.levels.len() as u32;
        self.levels.push(node);
        self.level_has_param.push(has_param);
        let levels = &self.levels;
        self.level_table
            .insert_at_or_grow(empty_idx, h, id, |slot| hash_level_node(levels[slot as usize]));
        LevelId(id)
    }

    #[inline]
    pub fn get_level(&self, id: LevelId) -> LevelNode {
        self.levels[id.0 as usize]
    }

    #[inline]
    pub fn level_has_param(&self, id: LevelId) -> bool {
        self.level_has_param[id.0 as usize]
    }

    // -------------------------------------------------------------------------
    // Expression Interning & Queries (Alpha-Equivalence Hash-Consing!)
    // -------------------------------------------------------------------------

    /// Rehash an already-interned `ExprHot` using the exact alpha-equivalence hash key.
    #[inline]
    fn rehash_expr_slot(
        expr_hot: &[ExprHot],
        cold_levels: &[LevelId],
        cold_bignats: &[BigUint],
        cold_strings: &[Box<str>],
        slot: u32,
    ) -> u64 {
        let hot = expr_hot[slot as usize];
        match hot.tag {
            ExprTag::BVar => hash_expr_u32_1(ExprTag::BVar, hot.a),
            ExprTag::Sort => hash_expr_u32_1(ExprTag::Sort, hot.a),
            ExprTag::Const => {
                let start = hot.b as usize;
                let end = start + (hot.c as usize);
                hash_expr_const(NameId(hot.a), &cold_levels[start..end])
            }
            ExprTag::App => hash_expr_u32_2(ExprTag::App, hot.a, hot.b),
            // BinderName & BinderInfo (hot.c) are strictly ignored!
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
                    hash_expr_nat_big(&cold_bignats[(hot.c - 1) as usize])
                }
            }
            ExprTag::LitStr => hash_expr_str(&cold_strings[hot.a as usize]),
            ExprTag::Proj => hash_expr_u32_3(ExprTag::Proj, hot.a, hot.b, hot.c),
            ExprTag::MData => hash_expr_u32_1(ExprTag::MData, hot.a),
            ExprTag::FVar => hash_expr_u32_1(ExprTag::FVar, hot.a),
        }
    }

    #[inline]
    fn push_new_expr_at(&mut self, empty_idx: usize, hash: u64, hot: ExprHot) -> ExprId {
        assert!(
            self.expr_hot.len() < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^31)"
        );
        let id = self.expr_hot.len() as u32;
        self.expr_hot.push(hot);
        let expr_hot = &self.expr_hot;
        let cold_levels = &self.cold_levels;
        let cold_bignats = &self.cold_bignats;
        let cold_strings = &self.cold_strings;
        self.expr_table.insert_at_or_grow(empty_idx, hash, id, |slot| {
            Self::rehash_expr_slot(expr_hot, cold_levels, cold_bignats, cold_strings, slot)
        });
        ExprId(id)
    }

    /// Reclaim excessive geometric-growth tail capacity on primary arena vectors without
    /// altering logical contents or interning tables.
    pub fn shrink_excess_capacity(&mut self) {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>) {
            let slack = (v.len() / 8).max(1024);
            if v.capacity() > v.len().saturating_add(slack) {
                v.shrink_to_fit();
            }
        }
        shrink_vec(&mut self.expr_hot);
        shrink_vec(&mut self.cold_binders);
        shrink_vec(&mut self.cold_levels);
        shrink_vec(&mut self.names);
        shrink_vec(&mut self.levels);
        shrink_vec(&mut self.level_has_param);
        shrink_vec(&mut self.decls);
        shrink_vec(&mut self.decl_meta);
    }

    /// Finalize a one-shot read-only arena before typechecking: reclaim geometric-growth
    /// vector slack and drop `level_table` (which is never queried after parsing).
    pub fn finalize_readonly(&mut self) {
        self.shrink_excess_capacity();
        self.level_table.drop_storage();
    }

    /// Unified entry point for interning any expression node.
    pub fn intern_expr(&mut self, input: ExprInput<'_>) -> ExprId {
        match input {
            ExprInput::BVar(idx) => self.intern_bvar(idx),
            ExprInput::Sort(lvl) => self.intern_sort(lvl),
            ExprInput::Const { name, levels } => self.intern_const(name, levels),
            ExprInput::App { fn_id, arg_id } => self.intern_app(fn_id, arg_id),
            ExprInput::Lam {
                binder_name,
                domain_ty,
                body,
                binder_info,
            } => self.intern_lam(binder_name, domain_ty, body, binder_info),
            ExprInput::ForallE {
                binder_name,
                domain_ty,
                body,
                binder_info,
            } => self.intern_forall(binder_name, domain_ty, body, binder_info),
            ExprInput::LetE {
                binder_name,
                ty,
                value,
                body,
                non_dep,
            } => self.intern_let(binder_name, ty, value, body, non_dep),
            ExprInput::LitNatU64(v) => self.intern_nat_u64(v),
            ExprInput::LitNatBig(v) => self.intern_nat_big(v),
            ExprInput::LitStr(s) => self.intern_str(s),
            ExprInput::Proj {
                struct_name,
                field_idx,
                struct_expr,
            } => self.intern_proj(struct_name, field_idx, struct_expr),
            ExprInput::MData { inner } => self.intern_mdata(inner),
            ExprInput::FVar(fvar) => self.intern_fvar(fvar),
        }
    }

    pub fn intern_bvar(&mut self, idx: u32) -> ExprId {
        let h = hash_expr_u32_1(ExprTag::BVar, idx);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::BVar && e.a == idx
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let loose = idx.saturating_add(1).min(u16::MAX as u32) as u16;
        self.push_new_expr_at(
            empty_idx,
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

    pub fn intern_sort(&mut self, level: LevelId) -> ExprId {
        debug_assert!((level.0 as usize) < self.levels.len());
        let h = hash_expr_u32_1(ExprTag::Sort, level.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::Sort && e.a == level.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let flags = if self.level_has_param[level.0 as usize] {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        self.push_new_expr_at(
            empty_idx,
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

    pub fn intern_const(&mut self, name: NameId, levels: &[LevelId]) -> ExprId {
        debug_assert!((name.0 as usize) < self.names.len());
        let h = hash_expr_const(name, levels);
        let expr_hot = &self.expr_hot;
        let cold_levels = &self.cold_levels;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            if e.tag != ExprTag::Const || e.a != name.0 || (e.c as usize) != levels.len() {
                return false;
            }
            let start = e.b as usize;
            &cold_levels[start..start + levels.len()] == levels
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };

        let mut flags = 0u8;
        for &l in levels {
            if self.level_has_param[l.0 as usize] {
                flags |= expr_flags::HAS_LEVEL_PARAM;
                break;
            }
        }
        let end = self
            .cold_levels
            .len()
            .checked_add(levels.len())
            .expect("GlobalArena cold_levels length overflow");
        assert!(
            end <= u32::MAX as usize,
            "GlobalArena cold_levels exceeds u32::MAX ({end})"
        );
        let start = self.cold_levels.len() as u32;
        let len = levels.len() as u32;
        self.cold_levels.extend_from_slice(levels);
        self.push_new_expr_at(
            empty_idx,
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

    pub fn intern_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> ExprId {
        let h = hash_expr_u32_2(ExprTag::App, fn_id.0, arg_id.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::App && e.a == fn_id.0 && e.b == arg_id.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let f = self.expr_hot[fn_id.0 as usize];
        let a = self.expr_hot[arg_id.0 as usize];
        let flags = (f.flags | a.flags) & PROP_FLAGS;
        let loose = f.loose_bvar_range.max(a.loose_bvar_range);
        self.push_new_expr_at(
            empty_idx,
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

    /// Intern `Lam`. Hash-Consing strictly ignores `binder_name` and `binder_info`!
    pub fn intern_lam(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    ) -> ExprId {
        let h = hash_expr_u32_2(ExprTag::Lam, domain_ty.0, body.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::Lam && e.a == domain_ty.0 && e.b == body.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let dom = self.expr_hot[domain_ty.0 as usize];
        let bod = self.expr_hot[body.0 as usize];
        let flags = (dom.flags | bod.flags) & PROP_FLAGS;
        let loose = dom.loose_bvar_range.max(dec_loose(bod.loose_bvar_range));
        let cold_idx = self.cold_binders.len() as u32;
        self.cold_binders.push(ColdBinder {
            name: binder_name,
            info: binder_info,
        });
        self.push_new_expr_at(
            empty_idx,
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

    /// Intern `ForallE`. Hash-Consing strictly ignores `binder_name` and `binder_info`!
    pub fn intern_forall(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    ) -> ExprId {
        let h = hash_expr_u32_2(ExprTag::ForallE, domain_ty.0, body.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::ForallE && e.a == domain_ty.0 && e.b == body.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let dom = self.expr_hot[domain_ty.0 as usize];
        let bod = self.expr_hot[body.0 as usize];
        let flags = (dom.flags | bod.flags) & PROP_FLAGS;
        let loose = dom.loose_bvar_range.max(dec_loose(bod.loose_bvar_range));
        let cold_idx = self.cold_binders.len() as u32;
        self.cold_binders.push(ColdBinder {
            name: binder_name,
            info: binder_info,
        });
        self.push_new_expr_at(
            empty_idx,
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

    /// Intern `LetE`. Hash-Consing strictly ignores `binder_name`; preserves `non_dep` flag.
    pub fn intern_let(
        &mut self,
        _binder_name: NameId,
        ty: ExprId,
        value: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> ExprId {
        let h = hash_expr_let(ty, value, body, non_dep);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LetE
                && e.a == ty.0
                && e.b == value.0
                && e.c == body.0
                && ((e.flags & expr_flags::NON_DEP_LET) != 0) == non_dep
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let t = self.expr_hot[ty.0 as usize];
        let v = self.expr_hot[value.0 as usize];
        let b = self.expr_hot[body.0 as usize];
        let mut flags = (t.flags | v.flags | b.flags) & PROP_FLAGS;
        if non_dep {
            flags |= expr_flags::NON_DEP_LET;
        }
        let loose = t
            .loose_bvar_range
            .max(v.loose_bvar_range)
            .max(dec_loose(b.loose_bvar_range));
        self.push_new_expr_at(
            empty_idx,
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

    /// Intern an inline `u64` natural number literal (`c == 0`).
    pub fn intern_nat_u64(&mut self, v: u64) -> ExprId {
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        let h = hash_expr_nat_u64(v);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LitNat && e.c == 0 && e.a == lo && e.b == hi
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        self.push_new_expr_at(
            empty_idx,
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

    /// Intern an arbitrary-precision `BigUint` natural literal.
    /// Automatically canonicalizes values `<= u64::MAX` to the inline `u64` representation.
    pub fn intern_nat_big(&mut self, v: &BigUint) -> ExprId {
        if let Some(small) = v.to_u64() {
            return self.intern_nat_u64(small);
        }
        let h = hash_expr_nat_big(v);
        let expr_hot = &self.expr_hot;
        let cold_bignats = &self.cold_bignats;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LitNat && e.c != 0 && &cold_bignats[(e.c - 1) as usize] == v
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_bignats.len() as u32;
        self.cold_bignats.push(v.clone());
        self.push_new_expr_at(
            empty_idx,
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

    /// Zero-allocation-on-hit interning for string literal expressions.
    pub fn intern_str(&mut self, s: &str) -> ExprId {
        let h = hash_expr_str(s);
        let expr_hot = &self.expr_hot;
        let cold_strings = &self.cold_strings;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LitStr && cold_strings[e.a as usize].as_ref() == s
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_strings.len() as u32;
        self.cold_strings.push(s.into());
        self.push_new_expr_at(
            empty_idx,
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

    pub fn intern_proj(&mut self, struct_name: NameId, field_idx: u32, struct_expr: ExprId) -> ExprId {
        let h = hash_expr_u32_3(ExprTag::Proj, struct_name.0, field_idx, struct_expr.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::Proj && e.a == struct_name.0 && e.b == field_idx && e.c == struct_expr.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let s = self.expr_hot[struct_expr.0 as usize];
        self.push_new_expr_at(
            empty_idx,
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

    pub fn intern_mdata(&mut self, inner: ExprId) -> ExprId {
        let h = hash_expr_u32_1(ExprTag::MData, inner.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::MData && e.a == inner.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let e = self.expr_hot[inner.0 as usize];
        self.push_new_expr_at(
            empty_idx,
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

    /// Intern a kernel-internal local free variable (`FVarId`).
    pub fn intern_fvar(&mut self, fvar: FVarId) -> ExprId {
        let h = hash_expr_u32_1(ExprTag::FVar, fvar.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::FVar && e.a == fvar.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        self.push_new_expr_at(
            empty_idx,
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

    // -------------------------------------------------------------------------
    // Read-Only Global Expression Lookup Methods (Zero Mutation)
    // -------------------------------------------------------------------------

    #[inline]
    pub fn lookup_bvar(&self, idx: u32) -> Option<ExprId> {
        let h = hash_expr_u32_1(ExprTag::BVar, idx);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::BVar && e.a == idx
            })
            .map(ExprId)
    }

    #[inline]
    pub fn lookup_sort(&self, level: LevelId) -> Option<ExprId> {
        if (level.0 as usize) >= self.levels.len() {
            return None;
        }
        let h = hash_expr_u32_1(ExprTag::Sort, level.0);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::Sort && e.a == level.0
            })
            .map(ExprId)
    }

    #[inline]
    pub fn lookup_const(&self, name: NameId, levels: &[LevelId]) -> Option<ExprId> {
        if (name.0 as usize) >= self.names.len()
            || levels.iter().any(|l| (l.0 as usize) >= self.levels.len())
        {
            return None;
        }
        let h = hash_expr_const(name, levels);
        let expr_hot = &self.expr_hot;
        let cold_levels = &self.cold_levels;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                if e.tag != ExprTag::Const || e.a != name.0 || (e.c as usize) != levels.len() {
                    return false;
                }
                let start = e.b as usize;
                &cold_levels[start..start + levels.len()] == levels
            })
            .map(ExprId)
    }

    #[inline]
    pub fn lookup_app(&self, fn_id: ExprId, arg_id: ExprId) -> Option<ExprId> {
        if (fn_id.0 as usize) >= self.expr_hot.len()
            || (arg_id.0 as usize) >= self.expr_hot.len()
        {
            return None;
        }
        let h = hash_expr_u32_2(ExprTag::App, fn_id.0, arg_id.0);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::App && e.a == fn_id.0 && e.b == arg_id.0
            })
            .map(ExprId)
    }

    /// Read-only structural alpha-equivalence lookup for `Lam` (strictly ignores `binder_name` and `binder_info`).
    #[inline]
    pub fn lookup_lam(&self, domain_ty: ExprId, body: ExprId) -> Option<ExprId> {
        if (domain_ty.0 as usize) >= self.expr_hot.len()
            || (body.0 as usize) >= self.expr_hot.len()
        {
            return None;
        }
        let h = hash_expr_u32_2(ExprTag::Lam, domain_ty.0, body.0);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::Lam && e.a == domain_ty.0 && e.b == body.0
            })
            .map(ExprId)
    }

    /// Read-only structural alpha-equivalence lookup for `ForallE` (strictly ignores `binder_name` and `binder_info`).
    #[inline]
    pub fn lookup_forall(&self, domain_ty: ExprId, body: ExprId) -> Option<ExprId> {
        if (domain_ty.0 as usize) >= self.expr_hot.len()
            || (body.0 as usize) >= self.expr_hot.len()
        {
            return None;
        }
        let h = hash_expr_u32_2(ExprTag::ForallE, domain_ty.0, body.0);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::ForallE && e.a == domain_ty.0 && e.b == body.0
            })
            .map(ExprId)
    }

    /// Read-only lookup for `LetE` (ignores `binder_name`; preserves `non_dep`).
    #[inline]
    pub fn lookup_let(
        &self,
        ty: ExprId,
        value: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> Option<ExprId> {
        if (ty.0 as usize) >= self.expr_hot.len()
            || (value.0 as usize) >= self.expr_hot.len()
            || (body.0 as usize) >= self.expr_hot.len()
        {
            return None;
        }
        let h = hash_expr_let(ty, value, body, non_dep);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::LetE
                    && e.a == ty.0
                    && e.b == value.0
                    && e.c == body.0
                    && ((e.flags & expr_flags::NON_DEP_LET) != 0) == non_dep
            })
            .map(ExprId)
    }

    #[inline]
    pub fn lookup_proj(
        &self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Option<ExprId> {
        if (struct_name.0 as usize) >= self.names.len()
            || (struct_expr.0 as usize) >= self.expr_hot.len()
        {
            return None;
        }
        let h = hash_expr_u32_3(ExprTag::Proj, struct_name.0, field_idx, struct_expr.0);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::Proj
                    && e.a == struct_name.0
                    && e.b == field_idx
                    && e.c == struct_expr.0
            })
            .map(ExprId)
    }

    #[inline]
    pub fn lookup_mdata(&self, inner: ExprId) -> Option<ExprId> {
        if (inner.0 as usize) >= self.expr_hot.len() {
            return None;
        }
        let h = hash_expr_u32_1(ExprTag::MData, inner.0);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::MData && e.a == inner.0
            })
            .map(ExprId)
    }

    #[inline]
    pub fn lookup_nat_u64(&self, v: u64) -> Option<ExprId> {
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        let h = hash_expr_nat_u64(v);
        let expr_hot = &self.expr_hot;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::LitNat && e.c == 0 && e.a == lo && e.b == hi
            })
            .map(ExprId)
    }

    #[inline]
    pub fn lookup_nat_big(&self, v: &BigUint) -> Option<ExprId> {
        if let Some(small) = v.to_u64() {
            return self.lookup_nat_u64(small);
        }
        let h = hash_expr_nat_big(v);
        let expr_hot = &self.expr_hot;
        let cold_bignats = &self.cold_bignats;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::LitNat && e.c != 0 && &cold_bignats[(e.c - 1) as usize] == v
            })
            .map(ExprId)
    }

    #[inline]
    pub fn lookup_str(&self, s: &str) -> Option<ExprId> {
        let h = hash_expr_str(s);
        let expr_hot = &self.expr_hot;
        let cold_strings = &self.cold_strings;
        self.expr_table
            .find(h, |slot| {
                let e = expr_hot[slot as usize];
                e.tag == ExprTag::LitStr && cold_strings[e.a as usize].as_ref() == s
            })
            .map(ExprId)
    }

    // -------------------------------------------------------------------------
    // Fast Hot/Cold Expression Query Methods
    // -------------------------------------------------------------------------

    #[inline]
    pub fn get_expr(&self, id: ExprId) -> ExprHot {
        self.expr_hot[id.0 as usize]
    }

    #[inline]
    pub fn get_expr_ref(&self, id: ExprId) -> &ExprHot {
        &self.expr_hot[id.0 as usize]
    }

    #[inline]
    pub fn get_const_levels(&self, id: ExprId) -> &[LevelId] {
        let hot = self.expr_hot[id.0 as usize];
        self.get_const_levels_from_hot(hot)
    }

    #[inline]
    pub fn get_const_levels_from_hot(&self, hot: ExprHot) -> &[LevelId] {
        debug_assert_eq!(hot.tag, ExprTag::Const);
        let start = hot.b as usize;
        let len = hot.c as usize;
        &self.cold_levels[start..start + len]
    }

    #[inline]
    pub fn get_binder(&self, cold_idx: u32) -> ColdBinder {
        self.cold_binders[cold_idx as usize]
    }

    #[inline]
    pub fn get_expr_binder(&self, id: ExprId) -> Option<ColdBinder> {
        let hot = self.expr_hot[id.0 as usize];
        match hot.tag {
            ExprTag::Lam | ExprTag::ForallE => Some(self.cold_binders[hot.c as usize]),
            ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => None,
        }
    }

    #[inline]
    pub fn get_lit_nat_u64(&self, id: ExprId) -> Option<u64> {
        let hot = self.expr_hot[id.0 as usize];
        if hot.tag == ExprTag::LitNat && hot.c == 0 {
            Some(((hot.b as u64) << 32) | (hot.a as u64))
        } else {
            None
        }
    }

    #[inline]
    pub fn get_lit_bignat(&self, id: ExprId) -> Option<&BigUint> {
        let hot = self.expr_hot[id.0 as usize];
        if hot.tag == ExprTag::LitNat && hot.c != 0 {
            Some(&self.cold_bignats[(hot.c - 1) as usize])
        } else {
            None
        }
    }

    #[inline]
    pub fn get_lit_str(&self, id: ExprId) -> &str {
        let hot = self.expr_hot[id.0 as usize];
        debug_assert_eq!(hot.tag, ExprTag::LitStr);
        &self.cold_strings[hot.a as usize]
    }

    #[inline]
    pub fn expr_has_level_param(&self, id: ExprId) -> bool {
        (self.expr_hot[id.0 as usize].flags & expr_flags::HAS_LEVEL_PARAM) != 0
    }

    #[inline]
    pub fn expr_is_closed(&self, id: ExprId) -> bool {
        self.expr_hot[id.0 as usize].loose_bvar_range == 0
    }

    #[inline]
    pub fn loose_bvar_range(&self, id: ExprId) -> u16 {
        self.expr_hot[id.0 as usize].loose_bvar_range
    }

    // -------------------------------------------------------------------------
    // Declarations & Precomputed `used_args`
    // -------------------------------------------------------------------------

    /// Append a declaration, compute its `DeclMeta` (for `Definition`), and index its first occurrence in `decl_by_name`.
    pub fn push_decl(&mut self, decl: Decl) -> DeclId {
        let meta = match &decl {
            Decl::Definition { val, .. } => self.compute_decl_meta(*val),
            Decl::Axiom { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => DeclMeta::default(),
        };
        let id = DeclId(self.decls.len() as u32);
        let name = decl.name();
        self.decls.push(decl);
        self.decl_meta.push(meta);
        // Keep the first occurrence so Role 3 (`decl.rs`) can detect duplicate decl names cleanly.
        self.decl_by_name.entry(name).or_insert(id);
        id
    }

    /// Append an atomic `inductive` declaration block (`types`, `ctors`, `recs`) and record its span.
    pub fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) -> InductiveBlockSpan {
        let types_start = self.decls.len() as u32;
        for t in types {
            self.push_decl(Decl::Inductive(t));
        }
        let types_end = self.decls.len() as u32;

        let ctors_start = types_end;
        for c in ctors {
            self.push_decl(Decl::Constructor(c));
        }
        let ctors_end = self.decls.len() as u32;

        let recs_start = ctors_end;
        for r in recs {
            self.push_decl(Decl::Recursor(r));
        }
        let recs_end = self.decls.len() as u32;

        let span = InductiveBlockSpan {
            types_start,
            types_end,
            ctors_start,
            ctors_end,
            recs_start,
            recs_end,
        };
        self.inductive_blocks.push(span);
        span
    }

    /// Compute leading lambda arity, `body_head`, and conservative `used_args` bitmask (iterative, DAG-safe).
    fn compute_decl_meta(&self, mut expr: ExprId) -> DeclMeta {
        let mut arity: u16 = 0;
        let mut body_after_64 = expr;
        let mut peel_steps: usize = 0;
        let max_peel_steps = self.expr_hot.len().saturating_add(1);
        loop {
            if peel_steps >= max_peel_steps {
                break;
            }
            let Some(&hot) = self.expr_hot.get(expr.0 as usize) else {
                break;
            };
            peel_steps += 1;
            match hot.tag {
                ExprTag::Lam => {
                    if arity == u16::MAX {
                        break;
                    }
                    arity += 1;
                    expr = ExprId(hot.b);
                    if arity <= 64 {
                        body_after_64 = expr;
                    }
                }
                ExprTag::MData => {
                    expr = ExprId(hot.a);
                    if arity < 64 {
                        body_after_64 = expr;
                    }
                }
                ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => break,
            }
        }

        // After peeling all leading Lam / MData nodes, strip MData and follow App.a to the head.
        let mut head_expr = expr;
        let mut body_head = NameId::ANONYMOUS;
        let mut head_steps: usize = 0;
        while head_steps < max_peel_steps {
            let Some(&hot) = self.expr_hot.get(head_expr.0 as usize) else {
                break;
            };
            head_steps += 1;
            match hot.tag {
                ExprTag::MData | ExprTag::App => {
                    head_expr = ExprId(hot.a);
                }
                ExprTag::Const => {
                    body_head = NameId(hot.a);
                    break;
                }
                ExprTag::BVar | ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => break,
            }
        }

        let tracked = (arity as u32).min(64);
        if tracked == 0 {
            return DeclMeta {
                lam_arity: 0,
                used_args: 0,
                body_head,
            };
        }
        let full_mask: u64 = if tracked == 64 {
            u64::MAX
        } else {
            (1u64 << tracked) - 1
        };

        let mut used: u64 = 0;
        let mut stack: Vec<(ExprId, u32)> = Vec::with_capacity(32);
        stack.push((body_after_64, 0));

        // Lazy visited set & step cap prevent exponential blowup on heavily shared DAGs.
        const VISIT_SET_THRESHOLD: usize = 64;
        const MAX_STEPS: usize = 2048;
        let mut visited: Option<FxHashSet<(u32, u32)>> = None;
        let mut steps: usize = 0;

        while let Some((cur, depth)) = stack.pop() {
            let Some(&hot) = self.expr_hot.get(cur.0 as usize) else {
                continue;
            };
            // O(1) subtree pruning via precomputed `loose_bvar_range`!
            if hot.loose_bvar_range != u16::MAX && (hot.loose_bvar_range as u32) <= depth {
                continue;
            }
            steps += 1;
            if steps > MAX_STEPS {
                // Conservative fallback: mark all tracked args as potentially used.
                return DeclMeta {
                    lam_arity: arity,
                    used_args: full_mask,
                    body_head,
                };
            }
            if steps > VISIT_SET_THRESHOLD {
                let set = visited.get_or_insert_with(FxHashSet::default);
                if !set.insert((cur.0, depth)) {
                    continue;
                }
            }

            match hot.tag {
                ExprTag::BVar => {
                    if hot.a >= depth {
                        let rel = hot.a - depth;
                        if rel < tracked {
                            let arg_idx = (tracked - 1) - rel;
                            used |= 1u64 << arg_idx;
                            if used == full_mask {
                                break;
                            }
                        }
                    }
                }
                ExprTag::App => {
                    stack.push((ExprId(hot.b), depth));
                    stack.push((ExprId(hot.a), depth));
                }
                ExprTag::Lam | ExprTag::ForallE => {
                    stack.push((ExprId(hot.b), depth.saturating_add(1)));
                    stack.push((ExprId(hot.a), depth));
                }
                ExprTag::LetE => {
                    stack.push((ExprId(hot.c), depth.saturating_add(1)));
                    stack.push((ExprId(hot.b), depth));
                    stack.push((ExprId(hot.a), depth));
                }
                ExprTag::Proj => {
                    stack.push((ExprId(hot.c), depth));
                }
                ExprTag::MData => {
                    stack.push((ExprId(hot.a), depth));
                }
                ExprTag::Sort
                | ExprTag::Const
                | ExprTag::LitNat
                | ExprTag::LitStr
                | ExprTag::FVar => {}
            }
        }

        DeclMeta {
            lam_arity: arity,
            used_args: used,
            body_head,
        }
    }

    #[inline]
    pub fn get_decl(&self, id: DeclId) -> &Decl {
        &self.decls[id.0 as usize]
    }

    #[inline]
    pub fn get_decl_id(&self, name: NameId) -> Option<DeclId> {
        self.decl_by_name.get(&name).copied()
    }

    #[inline]
    pub fn get_decl_by_name(&self, name: NameId) -> Option<(DeclId, &Decl)> {
        let id = self.decl_by_name.get(&name).copied()?;
        Some((id, &self.decls[id.0 as usize]))
    }

    #[inline]
    pub fn get_decl_meta(&self, id: DeclId) -> DeclMeta {
        self.decl_meta[id.0 as usize]
    }

    #[inline]
    pub fn num_names(&self) -> usize {
        self.names.len()
    }

    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    #[inline]
    pub fn num_exprs(&self) -> usize {
        self.expr_hot.len()
    }

    #[inline]
    pub fn num_decls(&self) -> usize {
        self.decls.len()
    }

    // -------------------------------------------------------------------------
    // Incremental Checkpoint & Zero-Leak Rollback
    // -------------------------------------------------------------------------

    /// Capture exact watermarks across all primary tables and cold pools.
    #[inline]
    pub fn checkpoint(&self) -> ArenaCheckpoint {
        ArenaCheckpoint {
            names_len: self.names.len(),
            levels_len: self.levels.len(),
            exprs_len: self.expr_hot.len(),
            cold_binders_len: self.cold_binders.len(),
            cold_levels_len: self.cold_levels.len(),
            cold_bignats_len: self.cold_bignats.len(),
            cold_strings_len: self.cold_strings.len(),
            decls_len: self.decls.len(),
            inductive_blocks_len: self.inductive_blocks.len(),
            extra_theorems_len: self.extra_theorems.len(),
        }
    }

    /// Roll back `GlobalArena` to `ckpt`, purging all interned entries `>= ckpt`
    /// without tombstones or dangling references.
    pub fn rollback(&mut self, ckpt: ArenaCheckpoint) {
        assert!(
            ckpt.names_len >= 1 && ckpt.names_len <= self.names.len(),
            "ArenaCheckpoint names_len ({}) out of bounds (1..={})",
            ckpt.names_len,
            self.names.len()
        );
        assert!(
            ckpt.levels_len >= 1
                && ckpt.levels_len <= self.levels.len()
                && ckpt.levels_len <= self.level_has_param.len(),
            "ArenaCheckpoint levels_len ({}) out of bounds (1..={})",
            ckpt.levels_len,
            self.levels.len()
        );
        assert!(
            ckpt.exprs_len <= self.expr_hot.len(),
            "ArenaCheckpoint exprs_len ({}) out of bounds (<= {})",
            ckpt.exprs_len,
            self.expr_hot.len()
        );
        assert!(
            ckpt.cold_binders_len <= self.cold_binders.len(),
            "ArenaCheckpoint cold_binders_len ({}) out of bounds (<= {})",
            ckpt.cold_binders_len,
            self.cold_binders.len()
        );
        assert!(
            ckpt.cold_levels_len <= self.cold_levels.len(),
            "ArenaCheckpoint cold_levels_len ({}) out of bounds (<= {})",
            ckpt.cold_levels_len,
            self.cold_levels.len()
        );
        assert!(
            ckpt.cold_bignats_len <= self.cold_bignats.len(),
            "ArenaCheckpoint cold_bignats_len ({}) out of bounds (<= {})",
            ckpt.cold_bignats_len,
            self.cold_bignats.len()
        );
        assert!(
            ckpt.cold_strings_len <= self.cold_strings.len(),
            "ArenaCheckpoint cold_strings_len ({}) out of bounds (<= {})",
            ckpt.cold_strings_len,
            self.cold_strings.len()
        );
        assert!(
            ckpt.decls_len <= self.decls.len() && ckpt.decls_len <= self.decl_meta.len(),
            "ArenaCheckpoint decls_len ({}) out of bounds (<= {})",
            ckpt.decls_len,
            self.decls.len()
        );
        assert!(
            ckpt.inductive_blocks_len <= self.inductive_blocks.len(),
            "ArenaCheckpoint inductive_blocks_len ({}) out of bounds (<= {})",
            ckpt.inductive_blocks_len,
            self.inductive_blocks.len()
        );
        assert!(
            ckpt.extra_theorems_len <= self.extra_theorems.len(),
            "ArenaCheckpoint extra_theorems_len ({}) out of bounds (<= {})",
            ckpt.extra_theorems_len,
            self.extra_theorems.len()
        );

        let old_names_len = self.names.len();
        let names = &self.names;
        self.name_table
            .rollback_range(1, ckpt.names_len, old_names_len, |slot| {
                hash_name_node(&names[slot as usize])
            });

        let old_levels_len = self.levels.len();
        let levels = &self.levels;
        self.level_table
            .rollback_range(1, ckpt.levels_len, old_levels_len, |slot| {
                hash_level_node(levels[slot as usize])
            });

        let old_exprs_len = self.expr_hot.len();
        let expr_hot = &self.expr_hot;
        let cold_levels = &self.cold_levels;
        let cold_bignats = &self.cold_bignats;
        let cold_strings = &self.cold_strings;
        self.expr_table
            .rollback_range(0, ckpt.exprs_len, old_exprs_len, |slot| {
                Self::rehash_expr_slot(expr_hot, cold_levels, cold_bignats, cold_strings, slot)
            });

        let old_decls_len = self.decls.len();
        if old_decls_len > ckpt.decls_len {
            if ckpt.decls_len == 0 {
                self.decl_by_name.clear();
            } else {
                let delta = old_decls_len - ckpt.decls_len;
                if delta.saturating_mul(2) >= self.decl_by_name.len() {
                    self.decl_by_name
                        .retain(|_, did| (did.0 as usize) < ckpt.decls_len);
                } else {
                    for idx in ckpt.decls_len..old_decls_len {
                        let name = self.decls[idx].name();
                        if let Some(&did) = self.decl_by_name.get(&name) {
                            if (did.0 as usize) >= ckpt.decls_len {
                                self.decl_by_name.remove(&name);
                            }
                        }
                    }
                }
            }
        }

        self.rollback_name_components(ckpt.names_len);
        self.names.truncate(ckpt.names_len);
        self.levels.truncate(ckpt.levels_len);
        self.level_has_param.truncate(ckpt.levels_len);
        self.expr_hot.truncate(ckpt.exprs_len);
        self.cold_binders.truncate(ckpt.cold_binders_len);
        self.cold_levels.truncate(ckpt.cold_levels_len);
        self.cold_bignats.truncate(ckpt.cold_bignats_len);
        self.cold_strings.truncate(ckpt.cold_strings_len);
        self.decls.truncate(ckpt.decls_len);
        self.decl_meta.truncate(ckpt.decls_len);
        self.inductive_blocks.truncate(ckpt.inductive_blocks_len);
        self.extra_theorems.truncate(ckpt.extra_theorems_len);
        #[inline]
        fn maybe_shrink_vec<T>(v: &mut Vec<T>, base_len: usize, slack: usize) {
            let target = base_len.saturating_mul(2).saturating_add(slack);
            if v.capacity() > target {
                v.shrink_to(target);
            }
        }

        maybe_shrink_vec(&mut self.names, ckpt.names_len, 16_384);
        maybe_shrink_vec(&mut self.levels, ckpt.levels_len, 16_384);
        maybe_shrink_vec(&mut self.level_has_param, ckpt.levels_len, 16_384);
        maybe_shrink_vec(&mut self.expr_hot, ckpt.exprs_len, 65_536);
        maybe_shrink_vec(&mut self.cold_binders, ckpt.cold_binders_len, 16_384);
        maybe_shrink_vec(&mut self.cold_levels, ckpt.cold_levels_len, 16_384);
        maybe_shrink_vec(&mut self.cold_bignats, ckpt.cold_bignats_len, 4_096);
        maybe_shrink_vec(&mut self.cold_strings, ckpt.cold_strings_len, 4_096);
        maybe_shrink_vec(&mut self.decls, ckpt.decls_len, 4_096);
        maybe_shrink_vec(&mut self.decl_meta, ckpt.decls_len, 4_096);
        maybe_shrink_vec(&mut self.inductive_blocks, ckpt.inductive_blocks_len, 4_096);
        maybe_shrink_vec(&mut self.extra_theorems, ckpt.extra_theorems_len, 4_096);

        let decl_map_target = ckpt.decls_len.saturating_mul(2).saturating_add(4_096);
        if self.decl_by_name.capacity() > decl_map_target {
            self.decl_by_name.shrink_to(decl_map_target);
        }

        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_components_share_bytes_without_merging_parents_or_hash_collisions() {
        let mut arena = GlobalArena::new();
        let a = arena.intern_name_str(NameId::ANONYMOUS, "A");
        let b = arena.intern_name_str(NameId::ANONYMOUS, "B");
        let c = arena.intern_name_str(NameId::ANONYMOUS, "C");
        let component = "_hygCtx_α_🚀";
        let na = arena.intern_name_str(a, component);
        let nb = arena.intern_name_str(b, component);
        let NameNode::Str { s: sa, .. } = arena.get_name(na) else { panic!("string name") };
        let NameNode::Str { s: sb, .. } = arena.get_name(nb) else { panic!("string name") };
        assert!(sa.ptr_eq(sb), "different parents should share component allocation");
        assert_ne!(na, nb);
        assert_ne!(arena.get_name(na), arena.get_name(nb));
        assert_eq!(arena.lookup_name_str(a, component), Some(na));
        assert_eq!(arena.lookup_name_str(b, component), Some(nb));

        // Remove fingerprints to force exact byte comparisons on a bucket collision.
        arena.name_components.widen_ids(u32::MAX - 1);
        let mask = arena.name_components.slots.len() - 1;
        let slot = mix64(NameString::hash_text(component)) as usize & mask;
        let collision = (0..10_000).map(|n| format!("component_{n}"))
            .find(|s| mix64(NameString::hash_text(s)) as usize & mask == slot).unwrap();
        let other = arena.intern_name(NameNode::Str { parent: b, s: collision.as_str().into() });
        let nc = arena.intern_name_str(c, component);
        assert_eq!(arena.format_name(other), format!("B.{collision}"));
        assert_eq!(arena.format_name(nc), format!("C.{component}"));
        assert_ne!(other, nc);
        assert_eq!(arena.intern_name(NameNode::Str { parent: c, s: component.into() }), nc);
        let decoded: NameString = "unique_decoded_component".into();
        let from_loader = arena.intern_shared_name_str(a, &decoded);
        let NameNode::Str { s, .. } = arena.get_name(from_loader) else { panic!("string name") };
        assert!(s.ptr_eq(&decoded), "decoder-to-arena transfer must not copy bytes");
    }

    #[test]
    fn name_component_dictionary_does_not_retain_rolled_back_strings() {
        let mut arena = GlobalArena::new();
        let parent = arena.intern_name_str(NameId::ANONYMOUS, "base");
        let checkpoint = arena.checkpoint();
        for n in 0..128 {
            let text = format!("unique_request_{n}");
            let name = arena.intern_name_str(parent, &text);
            let NameNode::Str { s, .. } = arena.get_name(name) else { panic!("string name") };
            let weak = s.downgrade();
            arena.rollback(checkpoint);
            assert!(weak.upgrade().is_none(), "component dictionary must not own discarded data");
            assert_eq!(arena.names.len(), checkpoint.names_len);
            assert_eq!(arena.lookup_name_str(parent, &text), None);
            let replacement = arena.intern_name_str(parent, "replacement");
            assert_eq!(replacement, name, "rollback should reuse the same name slot");
            assert_eq!(arena.format_name(replacement), "base.replacement");
            arena.rollback(checkpoint);
        }
    }

    #[test]
    fn sparse_name_components_survive_small_and_bulk_rollbacks() {
        let mut arena = GlobalArena::new();
        let mut representatives = Vec::new();
        for n in 0..500 {
            let parent = arena.intern_name_num(NameId::ANONYMOUS, n);
            let name = arena.intern_name_str(parent, &format!("component_{}", n % 37));
            if n < 37 { representatives.push(name); }
        }
        let checkpoint = arena.checkpoint();
        for added in [4, 500] {
            let mut discarded = Vec::new();
            for n in 0..added {
                let id = arena.intern_name_str(NameId::ANONYMOUS, &format!("temporary_{n}"));
                let NameNode::Str { s, .. } = arena.get_name(id) else { panic!("string name") };
                discarded.push(s.downgrade());
            }
            arena.rollback(checkpoint);
            assert!(discarded.iter().all(|s| s.upgrade().is_none()));
            for (n, &base) in representatives.iter().enumerate() {
                let parent = arena.intern_name_num(NameId::ANONYMOUS, 1000 + n as u64);
                let copy = arena.intern_name_str(parent, &format!("component_{n}"));
                let NameNode::Str { s: first, .. } = arena.get_name(base) else { panic!("string name") };
                let NameNode::Str { s: second, .. } = arena.get_name(copy) else { panic!("string name") };
                assert!(first.ptr_eq(second), "rollback must preserve old sparse representatives");
            }
            arena.rollback(checkpoint);
        }
    }

    #[test]
    fn packed_fingerprints_filter_candidates_but_still_check_exact_ids() {
        // All keys collide in the same probe chain; several have the exact
        // same full hash. Fingerprints must never be treated as equality.
        let hash = |id: u32| ((id as u64 % 4) << 56) | 63;
        let mut table = InternTable::default();
        for id in 0..32 { table.insert_unique(hash(id), id, hash); }
        let mut comparisons = 0;
        assert_eq!(table.find((9u64 << 56) | 63, |_| { comparisons += 1; false }), None);
        assert_eq!(comparisons, 0, "different fingerprints must not read arena nodes");
        for id in 0..32 {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
        }
        assert!(table.remove(hash(16), 16, hash));
        table.grow(256, hash);
        for id in 0..32 {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), (id != 16).then_some(id));
        }
    }

    #[test]
    fn packed_table_widens_without_truncation_and_recompacts_after_rollback() {
        let hash = |id: u32| (0xffu64 << 56) | ((id as u64) << 6) | 63;
        let mut table = InternTable::default();
        let ids = [0, 1, 2, PACKED_ID_MASK - 1, PACKED_ID_MASK, PACKED_ID_MASK + 1,
            0x7fff_fffe, 0x7fff_ffff, 0x8000_0012, u32::MAX - 1];
        for &id in &ids[..4] { table.insert_unique(hash(id), id, hash); }
        assert_eq!(table.id_mask, PACKED_ID_MASK);
        assert!(table.slots.contains(&0xffff_fffe)); // Valid, not the empty sentinel.
        for &id in &ids[4..6] { table.insert_unique(hash(id), id, hash); }
        assert_eq!(table.id_mask, 0x01ff_ffff); // Seven fingerprint bits remain.
        for &id in &ids[..6] {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
        }
        table.insert_unique(hash(ids[6]), ids[6], hash);
        assert_eq!(table.id_mask, 0x7fff_ffff); // One fingerprint bit remains.
        for &id in &ids[7..] { table.insert_unique(hash(id), id, hash); }
        assert_eq!(table.id_mask, u32::MAX);
        table.grow(128, hash);
        for &id in &ids {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
        }
        assert!(table.remove(hash(0x8000_0012), 0x8000_0012, hash));
        assert_eq!(table.find(hash(0x8000_0012), |id| id == 0x8000_0012), None);
        table.rollback_range(0, 3, u32::MAX as usize, hash);
        assert_eq!(table.id_mask, PACKED_ID_MASK);
        assert_eq!(table.len, 3);
        for &id in &ids {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), (id < 3).then_some(id));
        }
    }

    #[test]
    fn expr_hot_is_strictly_16_bytes() {
        assert_eq!(std::mem::size_of::<ExprHot>(), 16);
    }

    #[test]
    fn name_and_level_hash_consing() {
        let mut arena = GlobalArena::new();
        assert_eq!(arena.get_name(NameId::ANONYMOUS), &NameNode::Anonymous);
        assert_eq!(arena.get_level(LevelId::ZERO), LevelNode::Zero);
        assert!(!arena.level_has_param(LevelId::ZERO));

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_nat2 = arena.intern_name(NameNode::Str {
            parent: NameId::ANONYMOUS,
            s: "Nat".into(),
        });
        assert_eq!(n_nat, n_nat2);

        let n_add = arena.intern_name_str(n_nat, "add");
        let n_num = arena.intern_name_num(n_add, 42);
        let n_num2 = arena.intern_name_num(n_add, 42);
        assert_eq!(n_num, n_num2);
        assert_eq!(arena.format_name(n_num), "Nat.add.42");

        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let l1_dup = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        assert_eq!(l1, l1_dup);
        assert!(!arena.level_has_param(l1));

        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(n_u));
        assert!(arena.level_has_param(lu));
        let lmax = arena.intern_level(LevelNode::Max(l1, lu));
        let limax = arena.intern_level(LevelNode::IMax(lu, LevelId::ZERO));
        assert!(arena.level_has_param(lmax));
        assert!(arena.level_has_param(limax));
        assert_eq!(arena.intern_level(LevelNode::Max(l1, lu)), lmax);
    }

    #[test]
    fn expr_alpha_equiv_ignores_binder_name_and_info() {
        let mut arena = GlobalArena::new();
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);

        let lam_x = arena.intern_lam(nx, prop, b0, BinderInfo::Default);
        let lam_y = arena.intern_lam(ny, prop, b0, BinderInfo::Implicit);
        let lam_z = arena.intern_expr(ExprInput::Lam {
            binder_name: NameId::ANONYMOUS,
            domain_ty: prop,
            body: b0,
            binder_info: BinderInfo::InstImplicit,
        });
        assert_eq!(lam_x, lam_y);
        assert_eq!(lam_x, lam_z);
        // Only one cold binder should have been allocated for all 3 alpha-eq lambdas.
        assert_eq!(arena.cold_binders.len(), 1);

        let pi_x = arena.intern_forall(nx, prop, b0, BinderInfo::StrictImplicit);
        let pi_y = arena.intern_forall(ny, prop, b0, BinderInfo::Default);
        assert_eq!(pi_x, pi_y);
        assert_ne!(lam_x, pi_x);

        let let_x = arena.intern_let(nx, prop, prop, b0, false);
        let let_y = arena.intern_let(ny, prop, prop, b0, false);
        assert_eq!(let_x, let_y);
        let let_nondep = arena.intern_let(nx, prop, prop, b0, true);
        assert_ne!(let_x, let_nondep);
        assert_ne!(
            arena.get_expr(let_nondep).flags & expr_flags::NON_DEP_LET,
            0
        );
    }

    #[test]
    fn loose_bvar_range_and_has_level_param_flags() {
        let mut arena = GlobalArena::new();
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);
        let sort_0 = arena.intern_sort(LevelId::ZERO);

        assert!(arena.expr_has_level_param(sort_u));
        assert!(!arena.expr_has_level_param(sort_0));
        assert!(arena.expr_is_closed(sort_u));

        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        assert_eq!(arena.loose_bvar_range(b0), 1);
        assert_eq!(arena.loose_bvar_range(b1), 2);

        // `fun (_ : Sort u) => #1` has loose_bvar_range = max(0, 2 - 1) = 1 and HAS_LEVEL_PARAM.
        let lam1 = arena.intern_lam(NameId::ANONYMOUS, sort_u, b1, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(lam1), 1);
        assert!(arena.expr_has_level_param(lam1));
        assert!(!arena.expr_is_closed(lam1));

        // Wrap in another lambda -> now closed!
        let lam2 = arena.intern_lam(NameId::ANONYMOUS, sort_0, lam1, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(lam2), 0);
        assert!(arena.expr_is_closed(lam2));
        assert!(arena.expr_has_level_param(lam2));

        // Sticky u16::MAX saturation check.
        let b_huge = arena.intern_bvar(70_000);
        assert_eq!(arena.loose_bvar_range(b_huge), u16::MAX);
        let lam_huge = arena.intern_lam(NameId::ANONYMOUS, sort_0, b_huge, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(lam_huge), u16::MAX);

        // NON_DEP_LET must NOT propagate upward to enclosing App.
        let let_nd = arena.intern_let(NameId::ANONYMOUS, sort_0, sort_0, b0, true);
        let app_nd = arena.intern_app(let_nd, sort_0);
        assert_eq!(arena.get_expr(app_nd).flags & expr_flags::NON_DEP_LET, 0);

        // Const level params propagation & slice query.
        let nf = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let c1 = arena.intern_const(nf, &[LevelId::ZERO, lu]);
        let c2 = arena.intern_const(nf, &[LevelId::ZERO, lu]);
        assert_eq!(c1, c2);
        assert!(arena.expr_has_level_param(c1));
        assert_eq!(arena.get_const_levels(c1), &[LevelId::ZERO, lu]);
    }

    #[test]
    fn literals_bignat_canonicalization_and_used_args() {
        let mut arena = GlobalArena::new();
        let n_small = arena.intern_nat_u64(42);
        let n_big_small = arena.intern_nat_big(&BigUint::from(42u32));
        assert_eq!(n_small, n_big_small);
        assert_eq!(arena.get_lit_nat_u64(n_small), Some(42));
        assert_eq!(arena.get_lit_bignat(n_small), None);

        let huge = BigUint::parse_bytes(b"18446744073709551616", 10).unwrap();
        let n_huge = arena.intern_nat_big(&huge);
        let n_huge2 = arena.intern_nat_big(&huge);
        assert_eq!(n_huge, n_huge2);
        assert_eq!(arena.get_lit_nat_u64(n_huge), None);
        assert_eq!(arena.get_lit_bignat(n_huge), Some(&huge));

        let s1 = arena.intern_str("hello");
        let s2 = arena.intern_str("hello");
        assert_eq!(s1, s2);
        assert_eq!(arena.get_lit_str(s1), "hello");

        // Test `used_args`: `fun (a : Prop) (b : a) (c : Prop) => a`
        // arg 0 = a (bvar 2), arg 1 = b (bvar 1, unused), arg 2 = c (bvar 0, unused).
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let b2 = arena.intern_bvar(2);
        let l2 = arena.intern_lam(NameId::ANONYMOUS, prop, b2, BinderInfo::Default);
        let l1 = arena.intern_lam(NameId::ANONYMOUS, b0, l2, BinderInfo::Default);
        let l0 = arena.intern_lam(NameId::ANONYMOUS, prop, l1, BinderInfo::Default);

        let nf = arena.intern_name_str(NameId::ANONYMOUS, "const_fn");
        let did = arena.push_decl(Decl::Definition {
            name: nf,
            level_params: Box::new([]),
            ty: prop,
            val: l0,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([nf]),
        });
        let meta = arena.get_decl_meta(did);
        assert_eq!(meta.lam_arity, 3);
        assert_eq!(meta.used_args, 0b001);
        assert_eq!(arena.get_decl_id(nf), Some(did));
        assert_eq!(arena.get_decl(did).name(), nf);
    }

    #[test]
    fn rehash_stress_many_exprs() {
        let mut arena = GlobalArena::new();
        let mut ids = Vec::new();
        for i in 0..500u32 {
            ids.push(arena.intern_bvar(i));
        }
        for i in 0..500u32 {
            assert_eq!(arena.intern_bvar(i), ids[i as usize]);
        }
    }

    #[test]
    fn lookup_methods_match_all_interned_kinds_and_miss_cleanly() {
        let mut arena = GlobalArena::new();
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let nf = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let ns = arena.intern_name_str(NameId::ANONYMOUS, "S");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));

        assert_eq!(arena.lookup_bvar(0), None);
        let b0 = arena.intern_bvar(0);
        assert_eq!(arena.lookup_bvar(0), Some(b0));
        assert_eq!(arena.lookup_bvar(1), None);

        assert_eq!(arena.lookup_sort(LevelId::ZERO), None);
        let prop = arena.intern_sort(LevelId::ZERO);
        assert_eq!(arena.lookup_sort(LevelId::ZERO), Some(prop));
        assert_eq!(arena.lookup_sort(l1), None);
        assert_eq!(arena.lookup_sort(LevelId(999)), None);

        let c_f = arena.intern_const(nf, &[LevelId::ZERO, lu]);
        assert_eq!(arena.lookup_const(nf, &[LevelId::ZERO, lu]), Some(c_f));
        assert_eq!(arena.lookup_const(nf, &[lu]), None);
        assert_eq!(arena.lookup_const(ns, &[LevelId::ZERO, lu]), None);
        assert_eq!(arena.lookup_const(NameId(999), &[]), None);

        let app = arena.intern_app(c_f, prop);
        assert_eq!(arena.lookup_app(c_f, prop), Some(app));
        assert_eq!(arena.lookup_app(prop, c_f), None);

        let lam = arena.intern_lam(nu, prop, b0, BinderInfo::Implicit);
        assert_eq!(arena.lookup_lam(prop, b0), Some(lam));
        assert_eq!(arena.lookup_lam(b0, prop), None);

        let pi = arena.intern_forall(nu, prop, b0, BinderInfo::StrictImplicit);
        assert_eq!(arena.lookup_forall(prop, b0), Some(pi));
        assert_eq!(arena.lookup_forall(b0, prop), None);

        let let_dep = arena.intern_let(nu, prop, prop, b0, false);
        assert_eq!(arena.lookup_let(prop, prop, b0, false), Some(let_dep));
        assert_eq!(arena.lookup_let(prop, prop, b0, true), None);

        let proj = arena.intern_proj(ns, 2, c_f);
        assert_eq!(arena.lookup_proj(ns, 2, c_f), Some(proj));
        assert_eq!(arena.lookup_proj(ns, 1, c_f), None);

        let md = arena.intern_mdata(app);
        assert_eq!(arena.lookup_mdata(app), Some(md));
        assert_eq!(arena.lookup_mdata(c_f), None);

        let n42 = arena.intern_nat_u64(42);
        assert_eq!(arena.lookup_nat_u64(42), Some(n42));
        assert_eq!(arena.lookup_nat_u64(43), None);
        assert_eq!(arena.lookup_nat_big(&BigUint::from(42u64)), Some(n42));
        assert_eq!(arena.lookup_nat_big(&BigUint::from(43u64)), None);

        let huge = BigUint::parse_bytes(b"1844674407370955161600", 10).unwrap();
        let huge_other = BigUint::parse_bytes(b"1844674407370955161601", 10).unwrap();
        let n_huge = arena.intern_nat_big(&huge);
        assert_eq!(arena.lookup_nat_big(&huge), Some(n_huge));
        assert_eq!(arena.lookup_nat_big(&huge_other), None);

        let s = arena.intern_str("abc");
        assert_eq!(arena.lookup_str("abc"), Some(s));
        assert_eq!(arena.lookup_str("def"), None);
    }

    #[test]
    fn decl_meta_body_head_handles_lams_mdata_apps_and_non_const_heads() {
        let mut arena = GlobalArena::new();
        let n_rec = arena.intern_name_str(NameId::ANONYMOUS, "Bool.rec");
        let n_d1 = arena.intern_name_str(NameId::ANONYMOUS, "d1");
        let n_d2 = arena.intern_name_str(NameId::ANONYMOUS, "d2");
        let n_d3 = arena.intern_name_str(NameId::ANONYMOUS, "d3");
        let n_d4 = arena.intern_name_str(NameId::ANONYMOUS, "d4");
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let c_rec = arena.intern_const(n_rec, &[]);

        // Case 1: 0 leading lambdas, MData + App spine -> Const head
        let md_rec = arena.intern_mdata(c_rec);
        let app1 = arena.intern_app(md_rec, prop);
        let app2 = arena.intern_app(app1, prop);
        let md_app2 = arena.intern_mdata(app2);
        let d1 = arena.push_decl(Decl::Definition {
            name: n_d1,
            level_params: Box::new([]),
            ty: prop,
            val: md_app2,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_d1]),
        });
        let m1 = arena.get_decl_meta(d1);
        assert_eq!(m1.lam_arity, 0);
        assert_eq!(m1.body_head, n_rec);

        // Case 2: leading MData + Lam + MData + Lam + App(MData(Const), #0) -> Const head
        let app_b0 = arena.intern_app(md_rec, b0);
        let inner_md = arena.intern_mdata(app_b0);
        let lam_inner = arena.intern_lam(NameId::ANONYMOUS, prop, inner_md, BinderInfo::Default);
        let mid_md = arena.intern_mdata(lam_inner);
        let lam_outer = arena.intern_lam(NameId::ANONYMOUS, prop, mid_md, BinderInfo::Default);
        let outer_md = arena.intern_mdata(lam_outer);
        let d2 = arena.push_decl(Decl::Definition {
            name: n_d2,
            level_params: Box::new([]),
            ty: prop,
            val: outer_md,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_d2]),
        });
        let m2 = arena.get_decl_meta(d2);
        assert_eq!(m2.lam_arity, 2);
        assert_eq!(m2.used_args, 0b10);
        assert_eq!(m2.body_head, n_rec);

        // Case 3: non-Const head (`fun x => x prop`) -> NameId::ANONYMOUS
        let bvar_app = arena.intern_app(b0, prop);
        let lam_bvar = arena.intern_lam(NameId::ANONYMOUS, prop, bvar_app, BinderInfo::Default);
        let d3 = arena.push_decl(Decl::Definition {
            name: n_d3,
            level_params: Box::new([]),
            ty: prop,
            val: lam_bvar,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_d3]),
        });
        let m3 = arena.get_decl_meta(d3);
        assert_eq!(m3.lam_arity, 1);
        assert_eq!(m3.body_head, NameId::ANONYMOUS);

        // Case 4: Non-Definition decl gets DeclMeta::default() with body_head == ANONYMOUS
        let d4 = arena.push_decl(Decl::Axiom {
            name: n_d4,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        assert_eq!(arena.get_decl_meta(d4), DeclMeta::default());
        assert_eq!(DeclMeta::default().body_head, NameId::ANONYMOUS);
    }

    #[test]
    fn checkpoint_and_rollback_five_rounds_zero_leak_and_id_reproducibility() {
        let mut arena = GlobalArena::new();
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_base_42 = arena.intern_name_num(n_nat, 42);
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let lmax = arena.intern_level(LevelNode::Max(l1, lu));

        let b0 = arena.intern_bvar(0);
        let sort_0 = arena.intern_sort(LevelId::ZERO);
        let c_nat = arena.intern_const(n_nat, &[l1]);
        let app_base = arena.intern_app(c_nat, sort_0);
        let lam_base = arena.intern_lam(n_u, sort_0, b0, BinderInfo::Default);
        let pi_base = arena.intern_forall(n_u, sort_0, b0, BinderInfo::Implicit);
        let let_base = arena.intern_let(n_u, sort_0, sort_0, b0, true);
        let nat_u64_base = arena.intern_nat_u64(77);
        let big_base_val = BigUint::parse_bytes(b"99999999999999999999999999", 10).unwrap();
        let nat_big_base = arena.intern_nat_big(&big_base_val);
        let str_base = arena.intern_str("base_str");
        let proj_base = arena.intern_proj(n_nat, 0, c_nat);
        let mdata_base = arena.intern_mdata(app_base);
        let fvar_base = arena.intern_fvar(FVarId(3));

        let base_decl_id = arena.push_decl(Decl::Definition {
            name: n_add,
            level_params: Box::new([]),
            ty: sort_0,
            val: lam_base,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_add]),
        });
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort_0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![],
        );

        let ckpt = arena.checkpoint();
        let base_wk = WellKnownNames::from_arena(&arena);
        let base_decl_by_name_len = arena.decl_by_name.len();
        assert_eq!(arena.name_table.len, ckpt.names_len - 1);
        assert_eq!(arena.level_table.len, ckpt.levels_len - 1);
        assert_eq!(arena.expr_table.len, ckpt.exprs_len);
        assert_eq!(base_wk.nat, Some(n_nat));
        assert_eq!(base_wk.nat_add, Some(n_add));
        assert_eq!(base_wk.lean_trust_compiler, None);

        type RollbackRoundIds = (
            NameId,
            NameId,
            LevelId,
            ExprId,
            ExprId,
            ExprId,
            ExprId,
            DeclId,
        );
        let big_new_val = BigUint::parse_bytes(b"123456789012345678901234567890", 10).unwrap();
        let mut first_round_ids: Option<RollbackRoundIds> = None;

        for round in 0..5u32 {
            // Intern fresh names, including a well-known name and numeric segments.
            let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
            let n_trust = arena.intern_name_str(n_lean, "trustCompiler");
            let n_tmp = arena.intern_name_str(NameId::ANONYMOUS, "TmpLemma");
            let n_tmp_num = arena.intern_name_num(n_tmp, 99);
            let l2 = arena.intern_level(LevelNode::Succ(l1));
            let l_tmp = arena.intern_level(LevelNode::IMax(l2, lmax));

            let e_const = arena.intern_const(n_tmp_num, &[l_tmp, l2]);
            let e_lam = arena.intern_lam(n_tmp, sort_0, e_const, BinderInfo::Default);
            let e_big = arena.intern_nat_big(&big_new_val);
            let e_str = arena.intern_str("ephemeral_kproof_str");
            let e_app = arena.intern_app(e_lam, e_str);

            // Duplicate base decl name must NOT overwrite base `decl_by_name` entry.
            let _dup_did = arena.push_decl(Decl::Axiom {
                name: n_add,
                level_params: Box::new([]),
                ty: sort_0,
                is_unsafe: false,
            });
            let d_tmp = arena.push_decl(Decl::Definition {
                name: n_tmp_num,
                level_params: Box::new([]),
                ty: sort_0,
                val: e_app,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_tmp_num]),
            });
            arena.push_inductive_block(
                vec![InductiveInfo {
                    name: n_tmp,
                    level_params: Box::new([]),
                    ty: sort_0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([n_tmp]),
                    ctors: Box::new([]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![],
                vec![],
            );

            // Also intern extra round-specific symbol on odd rounds to exercise varied probe chains.
            if round % 2 == 1 {
                let extra = format!("Extra_{round}");
                let n_extra = arena.intern_name_str(NameId::ANONYMOUS, &extra);
                let _ = arena.intern_str(&extra);
                let _ = arena.intern_const(n_extra, &[l_tmp]);
            }

            let wk_during = WellKnownNames::from_arena(&arena);
            assert_eq!(wk_during.lean_trust_compiler, Some(n_trust));
            assert_eq!(arena.get_decl_id(n_tmp_num), Some(d_tmp));
            assert_eq!(arena.get_decl_id(n_add), Some(base_decl_id));

            let tuple = (n_trust, n_tmp_num, l_tmp, e_const, e_lam, e_big, e_str, d_tmp);
            if let Some(expected) = first_round_ids {
                assert_eq!(tuple, expected, "round {round} must reproduce exact IDs");
            } else {
                first_round_ids = Some(tuple);
            }

            arena.rollback(ckpt);

            // Verify exact watermarks and zero stale table entries.
            assert_eq!(arena.checkpoint(), ckpt);
            assert_eq!(arena.names.len(), ckpt.names_len);
            assert_eq!(arena.levels.len(), ckpt.levels_len);
            assert_eq!(arena.level_has_param.len(), ckpt.levels_len);
            assert_eq!(arena.expr_hot.len(), ckpt.exprs_len);
            assert_eq!(arena.cold_binders.len(), ckpt.cold_binders_len);
            assert_eq!(arena.cold_levels.len(), ckpt.cold_levels_len);
            assert_eq!(arena.cold_bignats.len(), ckpt.cold_bignats_len);
            assert_eq!(arena.cold_strings.len(), ckpt.cold_strings_len);
            assert_eq!(arena.decls.len(), ckpt.decls_len);
            assert_eq!(arena.decl_meta.len(), ckpt.decls_len);
            assert_eq!(arena.inductive_blocks.len(), ckpt.inductive_blocks_len);
            assert_eq!(arena.name_table.len, ckpt.names_len - 1);
            assert_eq!(arena.level_table.len, ckpt.levels_len - 1);
            assert_eq!(arena.expr_table.len, ckpt.exprs_len);
            assert_eq!(arena.decl_by_name.len(), base_decl_by_name_len);

            // Rolled-back names/exprs/decls must be invisible (no dangling slots).
            assert_eq!(arena.lookup_name_path(&["Lean", "trustCompiler"]), None);
            assert_eq!(arena.lookup_name_str(NameId::ANONYMOUS, "TmpLemma"), None);
            assert_eq!(arena.lookup_str("ephemeral_kproof_str"), None);
            assert_eq!(arena.lookup_nat_big(&big_new_val), None);
            assert_eq!(arena.lookup_const(n_tmp_num, &[l_tmp, l2]), None);
            assert_eq!(arena.get_decl_id(n_tmp_num), None);
            assert_eq!(arena.get_decl_id(n_add), Some(base_decl_id));
            let wk_after = WellKnownNames::from_arena(&arena);
            assert_eq!(wk_after.lean_trust_compiler, None);
            assert_eq!(wk_after.nat, base_wk.nat);
            assert_eq!(wk_after.nat_add, base_wk.nat_add);

            // All base entries must remain intact and resolve to their original IDs.
            assert_eq!(arena.lookup_name_path(&["Nat", "add"]), Some(n_add));
            assert_eq!(arena.intern_name_num(n_nat, 42), n_base_42);
            assert_eq!(arena.intern_level(LevelNode::Max(l1, lu)), lmax);
            assert_eq!(arena.lookup_const(n_nat, &[l1]), Some(c_nat));
            assert_eq!(arena.lookup_app(c_nat, sort_0), Some(app_base));
            assert_eq!(arena.lookup_lam(sort_0, b0), Some(lam_base));
            assert_eq!(arena.lookup_forall(sort_0, b0), Some(pi_base));
            assert_eq!(arena.lookup_let(sort_0, sort_0, b0, true), Some(let_base));
            assert_eq!(arena.lookup_nat_u64(77), Some(nat_u64_base));
            assert_eq!(arena.lookup_nat_big(&big_base_val), Some(nat_big_base));
            assert_eq!(arena.lookup_str("base_str"), Some(str_base));
            assert_eq!(arena.lookup_proj(n_nat, 0, c_nat), Some(proj_base));
            assert_eq!(arena.lookup_mdata(app_base), Some(mdata_base));
            assert_eq!(arena.get_expr(fvar_base).tag, ExprTag::FVar);
        }

        // Idempotent rollback when already at checkpoint.
        arena.rollback(ckpt);
        assert_eq!(arena.checkpoint(), ckpt);
    }

    #[test]
    fn checkpoint_rollback_empty_bulk_shrink_and_probe_chain_integrity() {
        // 1. Empty checkpoint -> bulk intern (triggers grow + shrink) -> rollback to empty.
        let mut empty_arena = GlobalArena::new();
        let empty_ckpt = empty_arena.checkpoint();
        for i in 0..50_000u32 {
            let n = empty_arena.intern_name_str(NameId::ANONYMOUS, &format!("bulk_{i}"));
            let _ = empty_arena.intern_bvar(i);
            let _ = empty_arena.intern_level(LevelNode::Param(n));
        }
        empty_arena.rollback(empty_ckpt);
        assert_eq!(empty_arena.checkpoint(), empty_ckpt);
        assert_eq!(empty_arena.name_table.len, 0);
        assert_eq!(empty_arena.level_table.len, 0);
        assert_eq!(empty_arena.expr_table.len, 0);
        assert_eq!(empty_arena.lookup_bvar(0), None);
        assert_eq!(empty_arena.lookup_name_str(NameId::ANONYMOUS, "bulk_0"), None);

        // 2. Dense base + interleaved probes -> partial O(delta) backward-shift rollback.
        let mut arena = GlobalArena::new();
        let mut base_names = Vec::new();
        let mut base_exprs = Vec::new();
        for i in 0..300u32 {
            let n = arena.intern_name_str(NameId::ANONYMOUS, &format!("keep_{i}"));
            let e = arena.intern_nat_u64(i as u64);
            base_names.push(n);
            base_exprs.push(e);
        }
        let ckpt = arena.checkpoint();
        for i in 300..360u32 {
            let _ = arena.intern_name_str(NameId::ANONYMOUS, &format!("drop_{i}"));
            let _ = arena.intern_nat_u64(i as u64);
        }
        arena.rollback(ckpt);
        assert_eq!(arena.name_table.len, 300);
        assert_eq!(arena.expr_table.len, 300);
        for (i, (&n, &e)) in base_names.iter().zip(&base_exprs).enumerate() {
            assert_eq!(
                arena.lookup_name_str(NameId::ANONYMOUS, &format!("keep_{i}")),
                Some(n)
            );
            assert_eq!(arena.lookup_nat_u64(i as u64), Some(e));
        }
        for i in 300..360u32 {
            assert_eq!(
                arena.lookup_name_str(NameId::ANONYMOUS, &format!("drop_{i}")),
                None
            );
            assert_eq!(arena.lookup_nat_u64(i as u64), None);
        }
    }
}

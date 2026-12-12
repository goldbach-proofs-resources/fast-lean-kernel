pub mod builtins_pin;
pub mod expr_pool;
pub mod level;
pub mod nat_fast;
pub mod whnf;
pub mod defeq;
pub mod infer;
pub mod inductive;
pub mod quot;
pub mod decl;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{OnceLock, RwLock};

use rustc_hash::FxHashMap;

use crate::arena::intern::{GlobalArena, WellKnownNames};
use crate::arena::scratch::{ScratchArena, TypedBumpArena};
use crate::kernel::expr_pool::ExprPool;
use crate::kernel::inductive::{ExternalInductiveView, InductiveMetadata};
use crate::kernel::level::LevelPool;
use crate::kernel::quot::QuotEnvState;
use crate::kernel::whnf::{NbeEnvFrame, NbeSpine, NbeVal};
use crate::sched::MonotonicSessionCache;
use crate::types::{
    BinderInfo, ConstructorInfo, Decl, DeclId, DefinitionSafety, ExprId, ExprTag, FVarId,
    InductiveInfo, LevelId, LevelNode, NameId, NameNode, RecursorInfo,
};

pub use expr_pool::{ExprStore, SCRATCH_EXPR_BIT};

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

#[derive(Debug)]
struct PersistentLevelTable {
    levels: Vec<LevelNode>,
    intern: FxHashMap<LevelNode, LevelId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum TypeAnnotationKind {
    Out = 0,
    SemiOut = 1,
    Opt = 2,
    Auto = 3,
}

impl TypeAnnotationKind {
    #[inline]
    pub(crate) fn extra_args(self) -> usize {
        match self {
            Self::Out | Self::SemiOut => 0,
            Self::Opt | Self::Auto => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TypeAnnotationNames {
    pub out_param: Option<NameId>,
    pub semi_out_param: Option<NameId>,
    pub opt_param: Option<NameId>,
    pub auto_param: Option<NameId>,
}

impl TypeAnnotationNames {
    pub(crate) fn from_arena(arena: &GlobalArena) -> Self {
        Self {
            out_param: arena.lookup_name_path(&["outParam"]),
            semi_out_param: arena.lookup_name_path(&["semiOutParam"]),
            opt_param: arena.lookup_name_path(&["optParam"]),
            auto_param: arena.lookup_name_path(&["autoParam"]),
        }
    }

    #[inline]
    pub(crate) fn name_of(self, kind: TypeAnnotationKind) -> Option<NameId> {
        match kind {
            TypeAnnotationKind::Out => self.out_param,
            TypeAnnotationKind::SemiOut => self.semi_out_param,
            TypeAnnotationKind::Opt => self.opt_param,
            TypeAnnotationKind::Auto => self.auto_param,
        }
    }
}

/// Watermarks for rolling `ParallelEnv` back to a verified base checkpoint.
#[derive(Clone, Copy, Debug)]
pub struct ParallelEnvCheckpoint {
    first_decl_by_name_len: usize,
    decls_len: usize,
    ind_slots_len: usize,
    type_ann_names: TypeAnnotationNames,
    verified_type_ann_present: [bool; 4],
    persistent_levels_len: usize,
}

/// Lock-free / minimal-lock shared environment backing for parallel DAG verification.
///
/// Every visibility check enforces `dep_decl_id.0 < tc.decl_cutoff`, guaranteeing exact
/// sequential prefix visibility (zero self-reference, zero forward reference) across all
/// worker threads.
#[derive(Debug)]
pub struct ParallelEnv {
    first_decl_by_name: Vec<u32>,
    ind_slot_of_decl: Vec<u32>,
    ind_slots: Vec<OnceLock<(InductiveMetadata, ExternalInductiveView)>>,
    quot_eq: OnceLock<(NameId, DeclId)>,
    quot_type: OnceLock<(NameId, DeclId)>,
    quot_ctor: OnceLock<(NameId, DeclId)>,
    quot_lift: OnceLock<(NameId, DeclId)>,
    quot_ind: OnceLock<(NameId, DeclId)>,
    type_ann_names: TypeAnnotationNames,
    verified_type_anns: [OnceLock<(DeclId, bool)>; 4],
    base_levels_len: usize,
    persistent_len: AtomicUsize,
    persistent_levels: RwLock<PersistentLevelTable>,
    checkpoint_base_names_len: usize,
    delta_first_decl_overrides: Vec<(usize, u32)>,
}

fn is_decl_unsafe(decl: &Decl) -> bool {
    match decl {
        Decl::Axiom { is_unsafe, .. } | Decl::Opaque { is_unsafe, .. } => *is_unsafe,
        Decl::Definition { safety, .. } => *safety == DefinitionSafety::Unsafe,
        Decl::Theorem { .. } | Decl::Quot { .. } => false,
        Decl::Inductive(i) => i.is_unsafe,
        Decl::Constructor(c) => c.is_unsafe,
        Decl::Recursor(r) => r.is_unsafe,
    }
}

fn expr_mentions_const(arena: &GlobalArena, root: ExprId, target: NameId) -> bool {
    let mut stack = vec![root];
    let mut seen = rustc_hash::FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(e) = arena.expr_hot.get(id.0 as usize) else {
            continue;
        };
        match e.tag {
            ExprTag::Const => {
                if NameId(e.a) == target {
                    return true;
                }
            }
            ExprTag::Proj => stack.push(ExprId(e.c)),
            ExprTag::MData => stack.push(ExprId(e.a)),
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.extend([ExprId(e.a), ExprId(e.b)]);
            }
            ExprTag::LetE => {
                stack.extend([ExprId(e.a), ExprId(e.b), ExprId(e.c)]);
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
        }
    }
    false
}

fn is_compiler_partial(arena: &GlobalArena, decl: &Decl) -> bool {
    matches!(
        decl,
        Decl::Definition {
            name,
            val,
            safety: DefinitionSafety::Partial,
            ..
        } if matches!(
            arena.names.get(name.0 as usize),
            Some(NameNode::Str { s, .. }) if s.as_ref() == "_unsafe_rec"
        ) || expr_mentions_const(arena, *val, *name)
    )
}

impl ParallelEnv {
    pub fn new(arena: &GlobalArena) -> Self {
        assert!(
            arena.decls.len() < u32::MAX as usize,
            "arena decl count exceeds u32::MAX sentinel range"
        );
        let mut first_decl_by_name = vec![u32::MAX; arena.num_names()];
        let mut ind_slot_of_decl = vec![u32::MAX; arena.decls.len()];
        let mut num_inds = 0u32;

        // Unsafe declarations (and any inductive block containing an unsafe decl) remain
        // invisible to safe declarations in OleanLibrary mode.
        let mut skip_unsafe = vec![false; arena.decls.len()];
        for (idx, decl) in arena.decls.iter().enumerate() {
            if is_decl_unsafe(decl) {
                skip_unsafe[idx] = true;
            }
        }
        for span in &arena.inductive_blocks {
            let start = span.types_start as usize;
            let end = (span.recs_end as usize).min(arena.decls.len());
            if start < end && skip_unsafe[start..end].iter().any(|&u| u) {
                skip_unsafe[start..end].fill(true);
            }
        }

        for (idx, decl) in arena.decls.iter().enumerate() {
            let did = DeclId(idx as u32);
            if !skip_unsafe[idx] && !is_compiler_partial(arena, decl) {
                let name_idx = decl.name().0 as usize;
                if name_idx >= first_decl_by_name.len() {
                    let new_len = name_idx.checked_add(1).expect("NameId index overflow");
                    first_decl_by_name.resize(new_len, u32::MAX);
                }
                if first_decl_by_name[name_idx] == u32::MAX {
                    first_decl_by_name[name_idx] = did.0;
                }
            }
            if matches!(decl, Decl::Inductive(_)) {
                ind_slot_of_decl[idx] = num_inds;
                num_inds += 1;
            }
        }

        let mut ind_slots = Vec::with_capacity(num_inds as usize);
        ind_slots.resize_with(num_inds as usize, OnceLock::new);

        let base_levels_len = arena.levels.len();
        Self {
            first_decl_by_name,
            ind_slot_of_decl,
            ind_slots,
            quot_eq: OnceLock::new(),
            quot_type: OnceLock::new(),
            quot_ctor: OnceLock::new(),
            quot_lift: OnceLock::new(),
            quot_ind: OnceLock::new(),
            type_ann_names: TypeAnnotationNames::from_arena(arena),
            verified_type_anns: std::array::from_fn(|_| OnceLock::new()),
            base_levels_len,
            persistent_len: AtomicUsize::new(base_levels_len),
            persistent_levels: RwLock::new(PersistentLevelTable {
                levels: arena.levels.clone(),
                intern: FxHashMap::default(),
            }),
            checkpoint_base_names_len: 0,
            delta_first_decl_overrides: Vec::new(),
        }
    }

    /// Snapshot the verified base environment so subsequent delta extensions can be rolled back
    /// in O(delta) time without re-verifying the base library.
    pub fn checkpoint(&mut self) -> ParallelEnvCheckpoint {
        let persistent_levels_len = self.persistent_len.load(Ordering::Acquire);
        self.checkpoint_base_names_len = self.first_decl_by_name.len();
        self.delta_first_decl_overrides.clear();
        ParallelEnvCheckpoint {
            first_decl_by_name_len: self.first_decl_by_name.len(),
            decls_len: self.ind_slot_of_decl.len(),
            ind_slots_len: self.ind_slots.len(),
            type_ann_names: self.type_ann_names,
            verified_type_ann_present: std::array::from_fn(|i| {
                self.verified_type_anns[i].get().is_some()
            }),
            persistent_levels_len,
        }
    }

    /// Extend `ParallelEnv` for delta declarations appended at `base_decl_len..arena.decls.len()`.
    pub fn extend_for_delta(&mut self, arena: &GlobalArena, base_decl_len: usize) {
        assert!(
            arena.decls.len() < u32::MAX as usize,
            "arena decl count exceeds u32::MAX sentinel range"
        );
        assert_eq!(
            self.ind_slot_of_decl.len(),
            base_decl_len,
            "ParallelEnv must be at base checkpoint before extend_for_delta"
        );
        let new_total = arena.decls.len();
        let delta_len = new_total.saturating_sub(base_decl_len);
        if arena.num_names() > self.first_decl_by_name.len() {
            self.first_decl_by_name.resize(arena.num_names(), u32::MAX);
        }
        self.type_ann_names = TypeAnnotationNames::from_arena(arena);
        if delta_len == 0 {
            return;
        }

        let mut skip_unsafe = vec![false; delta_len];
        for (off, decl) in arena.decls[base_decl_len..].iter().enumerate() {
            if is_decl_unsafe(decl) {
                skip_unsafe[off] = true;
            }
        }
        let first_span = arena
            .inductive_blocks
            .partition_point(|s| (s.types_start as usize) < base_decl_len);
        for span in &arena.inductive_blocks[first_span..] {
            let start = (span.types_start as usize).saturating_sub(base_decl_len);
            let end = (span.recs_end as usize)
                .min(new_total)
                .saturating_sub(base_decl_len);
            if start < end && skip_unsafe[start..end].iter().any(|&u| u) {
                skip_unsafe[start..end].fill(true);
            }
        }

        let mut next_ind_slot = self.ind_slots.len() as u32;
        self.ind_slot_of_decl.reserve(delta_len);
        for (off, decl) in arena.decls[base_decl_len..].iter().enumerate() {
            let idx = base_decl_len + off;
            let did = DeclId(idx as u32);
            if !skip_unsafe[off] && !is_compiler_partial(arena, decl) {
                let name_idx = decl.name().0 as usize;
                if name_idx >= self.first_decl_by_name.len() {
                    let new_len = name_idx.checked_add(1).expect("NameId index overflow");
                    self.first_decl_by_name.resize(new_len, u32::MAX);
                }
                if self.first_decl_by_name[name_idx] == u32::MAX {
                    if name_idx < self.checkpoint_base_names_len {
                        self.delta_first_decl_overrides.push((name_idx, u32::MAX));
                    }
                    self.first_decl_by_name[name_idx] = did.0;
                }
            }
            if matches!(decl, Decl::Inductive(_)) {
                self.ind_slot_of_decl.push(next_ind_slot);
                next_ind_slot += 1;
            } else {
                self.ind_slot_of_decl.push(u32::MAX);
            }
        }
        self.ind_slots
            .resize_with(next_ind_slot as usize, OnceLock::new);
    }

    /// Roll `ParallelEnv` back to `ckpt`, purging all delta visibility, inductive metadata,
    /// quotient registrations, type annotations, and persisted delta levels.
    pub fn rollback(&mut self, ckpt: &ParallelEnvCheckpoint) {
        for (name_idx, prev) in self.delta_first_decl_overrides.drain(..).rev() {
            if name_idx < self.first_decl_by_name.len() {
                self.first_decl_by_name[name_idx] = prev;
            }
        }
        if self.delta_first_decl_overrides.capacity() > 4_096 {
            self.delta_first_decl_overrides.shrink_to(1_024);
        }
        self.first_decl_by_name.truncate(ckpt.first_decl_by_name_len);
        if self.first_decl_by_name.capacity()
            > ckpt
                .first_decl_by_name_len
                .saturating_mul(2)
                .saturating_add(65_536)
        {
            self.first_decl_by_name
                .shrink_to(ckpt.first_decl_by_name_len);
        }
        self.ind_slot_of_decl.truncate(ckpt.decls_len);
        if self.ind_slot_of_decl.capacity()
            > ckpt.decls_len.saturating_mul(2).saturating_add(65_536)
        {
            self.ind_slot_of_decl.shrink_to(ckpt.decls_len);
        }
        self.ind_slots.truncate(ckpt.ind_slots_len);
        if self.ind_slots.capacity() > ckpt.ind_slots_len.saturating_mul(2).saturating_add(4_096) {
            self.ind_slots.shrink_to(ckpt.ind_slots_len);
        }

        let reset_if_delta = |slot: &mut OnceLock<(NameId, DeclId)>| {
            if slot
                .get()
                .is_some_and(|&(_, did)| (did.0 as usize) >= ckpt.decls_len)
            {
                *slot = OnceLock::new();
            }
        };
        reset_if_delta(&mut self.quot_eq);
        reset_if_delta(&mut self.quot_type);
        reset_if_delta(&mut self.quot_ctor);
        reset_if_delta(&mut self.quot_lift);
        reset_if_delta(&mut self.quot_ind);

        self.type_ann_names = ckpt.type_ann_names;
        for i in 0..4 {
            if !ckpt.verified_type_ann_present[i]
                || self.verified_type_anns[i]
                    .get()
                    .is_some_and(|&(did, _)| (did.0 as usize) >= ckpt.decls_len)
            {
                self.verified_type_anns[i] = OnceLock::new();
            }
        }

        if self.persistent_len.load(Ordering::Acquire) > ckpt.persistent_levels_len {
            let mut table = self
                .persistent_levels
                .write()
                .expect("ParallelEnv persistent_levels rollback lock");
            table.levels.truncate(ckpt.persistent_levels_len);
            if table.levels.capacity()
                > ckpt
                    .persistent_levels_len
                    .saturating_mul(2)
                    .saturating_add(4_096)
            {
                table.levels.shrink_to(ckpt.persistent_levels_len);
            }
            table
                .intern
                .retain(|_, id| (id.0 as usize) < ckpt.persistent_levels_len);
            let intern_len = table.intern.len();
            if table.intern.capacity() > intern_len.saturating_mul(2).saturating_add(4_096) {
                table.intern.shrink_to(intern_len);
            }
            self.persistent_len
                .store(ckpt.persistent_levels_len, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn insert_compiler_partial(&mut self, name: NameId, did: DeclId) -> u32 {
        let name_idx = name.0 as usize;
        if name_idx >= self.first_decl_by_name.len() {
            let new_len = name_idx.checked_add(1).expect("NameId index overflow");
            self.first_decl_by_name.resize(new_len, u32::MAX);
        }
        let prev = self.first_decl_by_name[name_idx];
        self.first_decl_by_name[name_idx] = did.0;
        prev
    }

    #[inline]
    pub(crate) fn restore_compiler_partial(&mut self, name: NameId, prev: u32) {
        let name_idx = name.0 as usize;
        if name_idx < self.first_decl_by_name.len() {
            self.first_decl_by_name[name_idx] = prev;
        }
    }

    #[inline]
    fn get_first_decl(&self, cutoff: u32, name: NameId) -> Option<DeclId> {
        let raw = *self.first_decl_by_name.get(name.0 as usize)?;
        // Unregistered slots hold `u32::MAX`, which is never `< cutoff` for any `cutoff: u32`.
        if raw < cutoff {
            Some(DeclId(raw))
        } else {
            None
        }
    }

    #[inline]
    fn get_ind_entry(
        &self,
        cutoff: u32,
        name: NameId,
    ) -> Option<&(InductiveMetadata, ExternalInductiveView)> {
        let did = self.get_first_decl(cutoff, name)?;
        let slot_idx = *self.ind_slot_of_decl.get(did.0 as usize)?;
        if slot_idx == u32::MAX {
            return None;
        }
        self.ind_slots.get(slot_idx as usize)?.get()
    }

    pub fn publish_inductive(
        &self,
        decl_id: DeclId,
        meta: InductiveMetadata,
        ext_view: ExternalInductiveView,
    ) {
        let slot_idx = self.ind_slot_of_decl[decl_id.0 as usize];
        debug_assert_ne!(slot_idx, u32::MAX);
        let _ = self.ind_slots[slot_idx as usize].set((meta, ext_view));
    }

    pub fn publish_eq(&self, name: NameId, decl_id: DeclId) -> bool {
        self.quot_eq.set((name, decl_id)).is_ok()
    }

    pub fn publish_quot(&self, kind: crate::types::QuotKind, name: NameId, decl_id: DeclId) -> bool {
        let slot = match kind {
            crate::types::QuotKind::Type => &self.quot_type,
            crate::types::QuotKind::Ctor => &self.quot_ctor,
            crate::types::QuotKind::Lift => &self.quot_lift,
            crate::types::QuotKind::Ind => &self.quot_ind,
        };
        slot.set((name, decl_id)).is_ok()
    }

    pub fn persist_level(&self, pool: &LevelPool<'_>, id: LevelId) -> LevelId {
        if (id.0 as usize) < self.base_levels_len {
            return id;
        }
        let mut guard = self
            .persistent_levels
            .write()
            .expect("ParallelEnv persistent_levels write lock");
        let table = &mut *guard;
        let persisted = persist_level_into(
            self.base_levels_len,
            &mut table.levels,
            &mut table.intern,
            pool,
            id,
        );
        self.persistent_len
            .store(table.levels.len(), Ordering::Release);
        persisted
    }
}

#[inline]
fn intern_persistent_level_in(
    levels: &mut Vec<LevelNode>,
    intern: &mut FxHashMap<LevelNode, LevelId>,
    node: LevelNode,
) -> LevelId {
    if node == LevelNode::Zero {
        return LevelId::ZERO;
    }
    if let Some(&id) = intern.get(&node) {
        return id;
    }
    let id = LevelId(u32::try_from(levels.len()).expect("persistent_levels exceeds u32::MAX"));
    levels.push(node);
    intern.insert(node, id);
    id
}

fn translate_level_dag(
    base_len: usize,
    id: LevelId,
    mut get_node: impl FnMut(LevelId) -> LevelNode,
    mut intern_node: impl FnMut(LevelNode) -> LevelId,
) -> LevelId {
    if (id.0 as usize) < base_len {
        return id;
    }

    let mut memo: FxHashMap<LevelId, LevelId> = FxHashMap::default();
    let mut stack: Vec<(LevelId, bool)> = vec![(id, false)];

    while let Some((cur, ready)) = stack.pop() {
        if memo.contains_key(&cur) {
            continue;
        }
        if cur == LevelId::ZERO || (cur.0 as usize) < base_len {
            memo.insert(cur, cur);
            continue;
        }
        match get_node(cur) {
            LevelNode::Zero => {
                memo.insert(cur, LevelId::ZERO);
            }
            LevelNode::Param(p) => {
                let res = intern_node(LevelNode::Param(p));
                memo.insert(cur, res);
            }
            LevelNode::Succ(a) => {
                if !ready {
                    stack.push((cur, true));
                    if !memo.contains_key(&a) {
                        stack.push((a, false));
                    }
                } else {
                    let na = memo[&a];
                    let res = intern_node(LevelNode::Succ(na));
                    memo.insert(cur, res);
                }
            }
            LevelNode::Max(a, b) => {
                if !ready {
                    stack.push((cur, true));
                    if !memo.contains_key(&b) {
                        stack.push((b, false));
                    }
                    if a != b && !memo.contains_key(&a) {
                        stack.push((a, false));
                    }
                } else {
                    let na = memo[&a];
                    let nb = memo[&b];
                    let res = intern_node(LevelNode::Max(na, nb));
                    memo.insert(cur, res);
                }
            }
            LevelNode::IMax(a, b) => {
                if !ready {
                    stack.push((cur, true));
                    if !memo.contains_key(&b) {
                        stack.push((b, false));
                    }
                    if a != b && !memo.contains_key(&a) {
                        stack.push((a, false));
                    }
                } else {
                    let na = memo[&a];
                    let nb = memo[&b];
                    let res = intern_node(LevelNode::IMax(na, nb));
                    memo.insert(cur, res);
                }
            }
        }
    }

    memo[&id]
}

fn persist_level_into(
    base_len: usize,
    levels: &mut Vec<LevelNode>,
    intern: &mut FxHashMap<LevelNode, LevelId>,
    pool: &LevelPool<'_>,
    id: LevelId,
) -> LevelId {
    translate_level_dag(
        base_len,
        id,
        |cur| pool.get(cur),
        |node| intern_persistent_level_in(levels, intern, node),
    )
}

fn import_level_into(
    base_len: usize,
    levels: &[LevelNode],
    pool: &mut LevelPool<'_>,
    id: LevelId,
) -> LevelId {
    translate_level_dag(
        base_len,
        id,
        |cur| levels[cur.0 as usize],
        |node| match node {
            LevelNode::Zero => LevelId::ZERO,
            LevelNode::Param(p) => pool.mk_param(p),
            LevelNode::Succ(a) => pool.mk_succ(a),
            LevelNode::Max(a, b) => pool.mk_max_raw(a, b),
            LevelNode::IMax(a, b) => pool.mk_imax_raw(a, b),
        },
    )
}

/// Local declaration entry (`Lam`/`ForallE` binder or `LetE` binding) in `LocalCtx`.
#[derive(Clone, Debug)]
pub struct LocalDecl {
    pub id: FVarId,
    pub ty: ExprId,
    pub val: Option<ExprId>,
    pub binder_info: BinderInfo,
}

/// Monotonic session-scoped local context.
///
/// `next_fvar_id` increases strictly monotonically across checks and across `pop_to` /
/// `clear_scope`, ensuring `FVarId`s are never reused and open-term caches never collide.
#[derive(Clone, Debug, Default)]
pub struct LocalCtx {
    decls: Vec<LocalDecl>,
    index_by_fvar: FxHashMap<FVarId, usize>,
    next_fvar_id: u32,
}

impl LocalCtx {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate a fresh, strictly monotonic `FVarId` without pushing a `LocalDecl`.
    #[inline]
    pub fn alloc_fvar(&mut self) -> FVarId {
        let id = FVarId(self.next_fvar_id);
        self.next_fvar_id = self
            .next_fvar_id
            .checked_add(1)
            .expect("LocalCtx FVarId space exhausted");
        id
    }

    /// Push a non-let local binder (`val = None`) and return its fresh `FVarId`.
    #[inline]
    pub fn push_local(&mut self, ty: ExprId, binder_info: BinderInfo) -> FVarId {
        let id = self.alloc_fvar();
        let idx = self.decls.len();
        self.decls.push(LocalDecl {
            id,
            ty,
            val: None,
            binder_info,
        });
        self.index_by_fvar.insert(id, idx);
        id
    }

    /// Push a let-binding (`val = Some(val)`) and return its fresh `FVarId`.
    #[inline]
    pub fn push_let(&mut self, ty: ExprId, val: ExprId, binder_info: BinderInfo) -> FVarId {
        let id = self.alloc_fvar();
        let idx = self.decls.len();
        self.decls.push(LocalDecl {
            id,
            ty,
            val: Some(val),
            binder_info,
        });
        self.index_by_fvar.insert(id, idx);
        id
    }

    /// Pop active declarations back to `len`, preserving `next_fvar_id` monotonicity.
    #[inline]
    pub fn pop_to(&mut self, len: usize) {
        while self.decls.len() > len {
            if let Some(decl) = self.decls.pop() {
                self.index_by_fvar.remove(&decl.id);
            }
        }
    }

    /// Clear all active local declarations while keeping `next_fvar_id` strictly monotonic.
    #[inline]
    pub fn clear_scope(&mut self) {
        self.decls.clear();
        self.index_by_fvar.clear();
    }

    pub fn shrink_if_bloated(&mut self) {
        if self.decls.capacity() > 16_384 || self.index_by_fvar.capacity() > 16_384 {
            self.clear_scope();
            if self.decls.capacity() > 16_384 {
                self.decls.shrink_to(4_096);
            }
            if self.index_by_fvar.capacity() > 16_384 {
                self.index_by_fvar.shrink_to(4_096);
            }
        }
    }

    #[inline]
    pub fn get(&self, id: FVarId) -> Option<&LocalDecl> {
        self.index_by_fvar
            .get(&id)
            .map(|&idx| &self.decls[idx])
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
    pub fn next_fvar_id(&self) -> u32 {
        self.next_fvar_id
    }
}

/// Flat dense-`NameId` array storing `DeclId` directly (`DeclId(u32::MAX)` = unregistered).
#[derive(Clone, Debug, Default)]
pub struct DenseNameDeclMap {
    slots: Vec<DeclId>,
    len: usize,
}

pub enum DenseNameDeclEntry<'a> {
    Occupied(&'a mut DeclId),
    Vacant {
        slot: &'a mut DeclId,
        len: &'a mut usize,
    },
}

impl<'a> DenseNameDeclEntry<'a> {
    #[inline]
    pub fn or_insert(self, default: DeclId) -> &'a mut DeclId {
        assert_ne!(
            default.0,
            u32::MAX,
            "DeclId(u32::MAX) is reserved as empty sentinel"
        );
        match self {
            Self::Occupied(slot) => slot,
            Self::Vacant { slot, len } => {
                *slot = default;
                *len += 1;
                slot
            }
        }
    }

    #[inline]
    pub fn or_insert_with(self, default: impl FnOnce() -> DeclId) -> &'a mut DeclId {
        match self {
            Self::Occupied(slot) => slot,
            Self::Vacant { slot, len } => {
                let did = default();
                assert_ne!(
                    did.0,
                    u32::MAX,
                    "DeclId(u32::MAX) is reserved as empty sentinel"
                );
                *slot = did;
                *len += 1;
                slot
            }
        }
    }
}

impl DenseNameDeclMap {
    pub fn with_num_names(num_names: usize) -> Self {
        Self {
            slots: vec![DeclId(u32::MAX); num_names],
            len: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.slots.fill(DeclId(u32::MAX));
        self.len = 0;
    }

    #[inline]
    pub fn get(&self, name: &NameId) -> Option<&DeclId> {
        let slot = self.slots.get(name.0 as usize)?;
        if slot.0 != u32::MAX {
            Some(slot)
        } else {
            None
        }
    }

    #[inline]
    pub fn get_decl_id(&self, name: NameId) -> Option<DeclId> {
        let slot = *self.slots.get(name.0 as usize)?;
        if slot.0 != u32::MAX {
            Some(slot)
        } else {
            None
        }
    }

    #[inline]
    pub fn contains_key(&self, name: &NameId) -> bool {
        self.get(name).is_some()
    }

    #[inline]
    pub fn insert(&mut self, name: NameId, decl_id: DeclId) -> Option<DeclId> {
        assert_ne!(
            decl_id.0,
            u32::MAX,
            "DeclId(u32::MAX) is reserved as empty sentinel"
        );
        let idx = name.0 as usize;
        if idx >= self.slots.len() {
            let new_len = idx.checked_add(1).expect("NameId index overflow");
            self.slots.resize(new_len, DeclId(u32::MAX));
        }
        let slot = &mut self.slots[idx];
        if slot.0 == u32::MAX {
            *slot = decl_id;
            self.len += 1;
            None
        } else {
            let prev = *slot;
            *slot = decl_id;
            Some(prev)
        }
    }

    #[inline]
    pub fn entry(&mut self, name: NameId) -> DenseNameDeclEntry<'_> {
        let idx = name.0 as usize;
        if idx >= self.slots.len() {
            let new_len = idx.checked_add(1).expect("NameId index overflow");
            self.slots.resize(new_len, DeclId(u32::MAX));
        }
        let slot = &mut self.slots[idx];
        if slot.0 == u32::MAX {
            DenseNameDeclEntry::Vacant {
                slot,
                len: &mut self.len,
            }
        } else {
            DenseNameDeclEntry::Occupied(slot)
        }
    }
}

impl std::ops::Index<&NameId> for DenseNameDeclMap {
    type Output = DeclId;

    #[inline]
    fn index(&self, name: &NameId) -> &Self::Output {
        self.get(name).expect("no entry found for NameId")
    }
}

/// Flat dense-`NameId` index table (`u32::MAX` = empty) backed by compact contiguous `Vec<V>`.
#[derive(Clone, Debug)]
pub struct DenseNameMap<V> {
    slots: Vec<u32>,
    values: Vec<V>,
}

impl<V> Default for DenseNameMap<V> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            values: Vec::new(),
        }
    }
}

pub enum DenseNameEntry<'a, V> {
    Occupied(&'a mut V),
    Vacant {
        slots: &'a mut Vec<u32>,
        idx: usize,
        values: &'a mut Vec<V>,
    },
}

impl<'a, V> DenseNameEntry<'a, V> {
    #[inline]
    pub fn or_insert(self, default: V) -> &'a mut V {
        self.or_insert_with(|| default)
    }

    #[inline]
    pub fn or_insert_with(self, default: impl FnOnce() -> V) -> &'a mut V {
        match self {
            Self::Occupied(val) => val,
            Self::Vacant { slots, idx, values } => {
                let val_idx = u32::try_from(values.len())
                    .expect("DenseNameMap value count exceeds u32::MAX");
                assert_ne!(
                    val_idx,
                    u32::MAX,
                    "DenseNameMap value index reached u32::MAX sentinel"
                );
                values.push(default());
                slots[idx] = val_idx;
                &mut values[val_idx as usize]
            }
        }
    }
}

impl<V> DenseNameMap<V> {
    pub fn with_num_names(num_names: usize) -> Self {
        Self {
            slots: vec![u32::MAX; num_names],
            values: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.slots.fill(u32::MAX);
        self.values.clear();
    }

    #[inline]
    pub fn get(&self, name: &NameId) -> Option<&V> {
        let slot = *self.slots.get(name.0 as usize)?;
        self.values.get(slot as usize)
    }

    #[inline]
    pub fn get_mut(&mut self, name: &NameId) -> Option<&mut V> {
        let slot = *self.slots.get(name.0 as usize)?;
        self.values.get_mut(slot as usize)
    }

    #[inline]
    pub fn contains_key(&self, name: &NameId) -> bool {
        self.get(name).is_some()
    }

    #[inline]
    pub fn insert(&mut self, name: NameId, value: V) -> Option<V> {
        let idx = name.0 as usize;
        if idx >= self.slots.len() {
            let new_len = idx.checked_add(1).expect("NameId index overflow");
            self.slots.resize(new_len, u32::MAX);
        }
        let slot = self.slots[idx];
        if slot == u32::MAX {
            let val_idx = u32::try_from(self.values.len())
                .expect("DenseNameMap value count exceeds u32::MAX");
            assert_ne!(
                val_idx,
                u32::MAX,
                "DenseNameMap value index reached u32::MAX sentinel"
            );
            self.values.push(value);
            self.slots[idx] = val_idx;
            None
        } else {
            Some(std::mem::replace(&mut self.values[slot as usize], value))
        }
    }

    #[inline]
    pub fn entry(&mut self, name: NameId) -> DenseNameEntry<'_, V> {
        let idx = name.0 as usize;
        if idx >= self.slots.len() {
            let new_len = idx.checked_add(1).expect("NameId index overflow");
            self.slots.resize(new_len, u32::MAX);
        }
        let slot = self.slots[idx];
        if slot == u32::MAX {
            DenseNameEntry::Vacant {
                slots: &mut self.slots,
                idx,
                values: &mut self.values,
            }
        } else {
            DenseNameEntry::Occupied(&mut self.values[slot as usize])
        }
    }
}

impl<V> std::ops::Index<&NameId> for DenseNameMap<V> {
    type Output = V;

    #[inline]
    fn index(&self, name: &NameId) -> &Self::Output {
        self.get(name).expect("no entry found for NameId")
    }
}

/// Validated environment state shared immutably during `whnf` / `infer` / `defeq`.
pub struct KernelEnv<'a> {
    pub arena: &'a GlobalArena,
    pub well_known: WellKnownNames,
    /// Only declarations that have passed kernel verification and are safe (sequential mode).
    pub registered: DenseNameDeclMap,
    pub ind_metas: DenseNameMap<InductiveMetadata>,
    pub external_views: DenseNameMap<ExternalInductiveView>,
    pub ctors: DenseNameMap<ConstructorInfo>,
    pub recs: DenseNameMap<RecursorInfo>,
    pub quot_state: QuotEnvState,
    /// Persistent `LevelNode` table (seeded from `arena.levels`) so `InductiveMetadata.result_level`
    /// can be resolved on demand across `TcState::reset_for_decl` scratch clears (sequential mode).
    pub persistent_levels: Vec<LevelNode>,
    persistent_level_intern: FxHashMap<LevelNode, LevelId>,
    pub(crate) type_ann_names: TypeAnnotationNames,
    verified_type_anns: [OnceLock<(DeclId, bool)>; 4],
    /// Optional lock-free parallel backing (when `Some`, overrides sequential maps using `tc.decl_cutoff`).
    pub parallel: Option<&'a ParallelEnv>,
    /// Optional cross-thread monotonic positive result cache for closed global expressions.
    pub session_cache: Option<&'a MonotonicSessionCache>,
    /// Policy for `unsafe`/`partial` declarations and compiler-trust axioms.
    pub policy: CheckPolicy,
}

impl std::fmt::Debug for KernelEnv<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KernelEnv")
            .field("registered_len", &self.registered.len())
            .field("parallel", &self.parallel.is_some())
            .field("session_cache", &self.session_cache.is_some())
            .field("policy", &self.policy)
            .finish()
    }
}

impl<'a> KernelEnv<'a> {
    pub fn new(arena: &'a GlobalArena) -> Self {
        let num_names = arena.num_names();
        Self {
            arena,
            well_known: WellKnownNames::from_arena(arena),
            registered: DenseNameDeclMap::with_num_names(num_names),
            ind_metas: DenseNameMap::with_num_names(num_names),
            external_views: DenseNameMap::with_num_names(num_names),
            ctors: DenseNameMap::with_num_names(num_names),
            recs: DenseNameMap::with_num_names(num_names),
            quot_state: QuotEnvState::new(),
            persistent_levels: arena.levels.clone(),
            persistent_level_intern: FxHashMap::default(),
            type_ann_names: TypeAnnotationNames::from_arena(arena),
            verified_type_anns: std::array::from_fn(|_| OnceLock::new()),
            parallel: None,
            session_cache: None,
            policy: CheckPolicy::StrictArena,
        }
    }

    pub fn new_parallel(
        arena: &'a GlobalArena,
        parallel: &'a ParallelEnv,
        session_cache: Option<&'a MonotonicSessionCache>,
        policy: CheckPolicy,
    ) -> Self {
        if let Some(sc) = session_cache {
            if let Some(cache_policy) = sc.policy() {
                assert_eq!(
                    cache_policy, policy,
                    "MonotonicSessionCache policy mismatch: cache={cache_policy:?}, env={policy:?}"
                );
            }
        }
        Self {
            arena,
            well_known: WellKnownNames::from_arena(arena),
            registered: DenseNameDeclMap::default(),
            ind_metas: DenseNameMap::default(),
            external_views: DenseNameMap::default(),
            ctors: DenseNameMap::default(),
            recs: DenseNameMap::default(),
            quot_state: QuotEnvState::new(),
            persistent_levels: Vec::new(),
            persistent_level_intern: FxHashMap::default(),
            type_ann_names: parallel.type_ann_names,
            verified_type_anns: std::array::from_fn(|_| OnceLock::new()),
            parallel: Some(parallel),
            session_cache,
            policy,
        }
    }

    #[inline]
    pub fn get_registered(&self, cutoff: u32, name: NameId) -> Option<DeclId> {
        if let Some(p) = self.parallel {
            p.get_first_decl(cutoff, name)
        } else {
            self.registered.get_decl_id(name)
        }
    }

    #[inline]
    pub fn is_registered(&self, cutoff: u32, name: NameId) -> bool {
        self.get_registered(cutoff, name).is_some()
    }

    #[inline]
    pub fn get_ctor(&self, cutoff: u32, name: NameId) -> Option<&ConstructorInfo> {
        if let Some(p) = self.parallel {
            let did = p.get_first_decl(cutoff, name)?;
            match self.arena.get_decl(did) {
                Decl::Constructor(c) => Some(c),
                Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Recursor(_) => None,
            }
        } else {
            self.ctors.get(&name)
        }
    }

    #[inline]
    pub fn has_ctor(&self, cutoff: u32, name: NameId) -> bool {
        self.get_ctor(cutoff, name).is_some()
    }

    #[inline]
    pub fn get_rec(&self, cutoff: u32, name: NameId) -> Option<&RecursorInfo> {
        if let Some(p) = self.parallel {
            let did = p.get_first_decl(cutoff, name)?;
            match self.arena.get_decl(did) {
                Decl::Recursor(r) => Some(r),
                Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) => None,
            }
        } else {
            self.recs.get(&name)
        }
    }

    #[inline]
    pub fn get_ind_meta(&self, cutoff: u32, name: NameId) -> Option<&InductiveMetadata> {
        if let Some(p) = self.parallel {
            p.get_ind_entry(cutoff, name).map(|(m, _)| m)
        } else {
            self.ind_metas.get(&name)
        }
    }

    #[inline]
    pub fn get_external_view(&self, cutoff: u32, name: NameId) -> Option<&ExternalInductiveView> {
        if let Some(p) = self.parallel {
            p.get_ind_entry(cutoff, name).map(|(_, v)| v)
        } else {
            self.external_views.get(&name)
        }
    }

    #[inline]
    pub fn quot_ctor(&self, cutoff: u32) -> Option<NameId> {
        if let Some(p) = self.parallel {
            p.quot_ctor
                .get()
                .filter(|&&(_, did)| did.0 < cutoff)
                .map(|&(n, _)| n)
        } else {
            self.quot_state.quot_ctor
        }
    }

    #[inline]
    pub fn quot_lift(&self, cutoff: u32) -> Option<NameId> {
        if let Some(p) = self.parallel {
            p.quot_lift
                .get()
                .filter(|&&(_, did)| did.0 < cutoff)
                .map(|&(n, _)| n)
        } else {
            self.quot_state.quot_lift
        }
    }

    #[inline]
    pub fn quot_ind(&self, cutoff: u32) -> Option<NameId> {
        if let Some(p) = self.parallel {
            p.quot_ind
                .get()
                .filter(|&&(_, did)| did.0 < cutoff)
                .map(|&(n, _)| n)
        } else {
            self.quot_state.quot_ind
        }
    }

    #[inline]
    pub fn quot_state_at(&self, cutoff: u32) -> QuotEnvState {
        if let Some(p) = self.parallel {
            let get = |slot: &OnceLock<(NameId, DeclId)>| {
                slot.get()
                    .filter(|&&(_, did)| did.0 < cutoff)
                    .map(|&(n, _)| n)
            };
            QuotEnvState {
                eq_name: get(&p.quot_eq),
                quot_type: get(&p.quot_type),
                quot_ctor: get(&p.quot_ctor),
                quot_lift: get(&p.quot_lift),
                quot_ind: get(&p.quot_ind),
            }
        } else {
            self.quot_state.clone()
        }
    }

    #[inline]
    pub(crate) fn type_annotation_slot(
        &self,
        kind: TypeAnnotationKind,
    ) -> &OnceLock<(DeclId, bool)> {
        if let Some(p) = self.parallel {
            &p.verified_type_anns[kind as usize]
        } else {
            &self.verified_type_anns[kind as usize]
        }
    }

    /// Resolve a persisted `LevelId` (from `InductiveMetadata.result_level`) into `pool` on demand
    /// without clearing `pool`'s scratch levels or locking when `id` is already in `arena.levels`.
    #[inline]
    pub fn resolve_persisted_level(&self, pool: &mut LevelPool<'_>, id: LevelId) -> LevelId {
        let base_len = if let Some(p) = self.parallel {
            p.base_levels_len
        } else {
            self.arena.levels.len()
        };
        if (id.0 as usize) < base_len {
            return id;
        }
        self.resolve_persisted_level_slow(base_len, pool, id)
    }

    fn resolve_persisted_level_slow(
        &self,
        base_len: usize,
        pool: &mut LevelPool<'_>,
        id: LevelId,
    ) -> LevelId {
        if let Some(p) = self.parallel {
            let table = p
                .persistent_levels
                .read()
                .expect("ParallelEnv persistent_levels read lock");
            import_level_into(base_len, &table.levels, pool, id)
        } else {
            import_level_into(base_len, &self.persistent_levels, pool, id)
        }
    }

    pub fn sync_levels_into(&self, pool: &mut ExprPool<'a>) {
        if let Some(p) = self.parallel {
            if p.persistent_len.load(Ordering::Acquire) <= p.base_levels_len {
                pool.levels.clear_scratch();
                return;
            }
            let table = p
                .persistent_levels
                .read()
                .expect("ParallelEnv persistent_levels read lock");
            pool.sync_persistent_levels(&table.levels);
        } else {
            pool.sync_persistent_levels(&self.persistent_levels);
        }
    }

    /// Persist a `LevelId` (possibly allocated in a scratch `LevelPool`) into
    /// `self.persistent_levels` iteratively so it survives `TcState::reset_for_decl`.
    pub fn persist_level(&mut self, pool: &LevelPool<'_>, id: LevelId) -> LevelId {
        if let Some(p) = self.parallel {
            return p.persist_level(pool, id);
        }
        persist_level_into(
            self.arena.levels.len(),
            &mut self.persistent_levels,
            &mut self.persistent_level_intern,
            pool,
            id,
        )
    }
}

/// Maximum allowed cross-module `whnf <-> defeq <-> infer` reentry nesting depth.
/// Prevents OS stack overflow on adversarial mutually nested K-like / Eta / DefEq chains
/// while leaving ample headroom for deep legitimate Lean 4 proofs.
pub const MAX_REENTRY_DEPTH: u32 = 64;

/// RAII guard incrementing `TcState::reentry_depth` on entry and restoring it on exit/unwind.
pub(crate) struct ReentryGuard<'r, 'a> {
    tc: &'r mut TcState<'a>,
}

impl<'r, 'a> ReentryGuard<'r, 'a> {
    #[inline]
    pub(crate) fn enter(
        tc: &'r mut TcState<'a>,
        site: &'static str,
    ) -> Result<Self, crate::types::KernelError> {
        if tc.reentry_depth >= MAX_REENTRY_DEPTH {
            return Err(crate::types::KernelError::new(
                "REENTRY_LIMIT",
                format!(
                    "kernel reentry depth limit ({MAX_REENTRY_DEPTH}) exceeded in {site}"
                ),
            ));
        }
        tc.reentry_depth += 1;
        Ok(Self { tc })
    }
}

impl<'a> std::ops::Deref for ReentryGuard<'_, 'a> {
    type Target = TcState<'a>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.tc
    }
}

impl std::ops::DerefMut for ReentryGuard<'_, '_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.tc
    }
}

impl Drop for ReentryGuard<'_, '_> {
    #[inline]
    fn drop(&mut self) {
        debug_assert!(self.tc.reentry_depth > 0);
        self.tc.reentry_depth = self.tc.reentry_depth.saturating_sub(1);
    }
}

/// Mutable per-check workspace separated from `&KernelEnv<'a>`.
#[derive(Debug)]
pub struct TcState<'a> {
    pub pool: ExprPool<'a>,
    pub local_ctx: LocalCtx,
    pub scratch: ScratchArena,
    pub nbe: TypedBumpArena<NbeVal, NbeEnvFrame, NbeSpine>,
    /// Allowed universe params for the declaration currently being checked.
    pub allowed_level_params: Vec<NameId>,
    /// Temporary inductive types visible only within the current inductive block check
    /// (e.g., `block.types` registered prior to constructor checks).
    pub temp_inds: FxHashMap<NameId, InductiveInfo>,
    /// Strict prefix visibility cutoff in parallel mode (`dep_decl_id.0 < decl_cutoff`).
    /// `u32::MAX` in sequential mode.
    pub decl_cutoff: u32,
    /// Current declaration/block start ID used as monotonic timestamp for `MonotonicSessionCache`.
    pub current_decl_id: DeclId,
    /// Cross-module `whnf <-> defeq <-> infer` reentry nesting depth (guarded by `ReentryGuard`).
    pub(crate) reentry_depth: u32,
}

impl<'a> TcState<'a> {
    pub fn new(arena: &'a GlobalArena) -> Self {
        let mut state = Self {
            pool: ExprPool::new(arena),
            local_ctx: LocalCtx::new(),
            scratch: ScratchArena::new(),
            nbe: TypedBumpArena::new(),
            allowed_level_params: Vec::new(),
            temp_inds: FxHashMap::default(),
            decl_cutoff: u32::MAX,
            current_decl_id: DeclId(0),
            reentry_depth: 0,
        };
        state.nbe.init_small_nat_prefix();
        state
    }

    /// Configure prefix visibility cutoff and session-cache timestamp for a declaration/block.
    #[inline]
    pub fn set_decl_context(&mut self, cutoff: u32, current_decl_id: DeclId) {
        self.decl_cutoff = cutoff;
        self.current_decl_id = current_decl_id;
    }

    /// Reset all per-declaration scratch state while preserving `local_ctx` FVar monotonicity,
    /// `decl_cutoff`, and `current_decl_id`. Persisted metadata levels are resolved lazily on demand
    /// via `KernelEnv::resolve_persisted_level` to avoid acquiring `persistent_levels` per decl.
    pub fn reset_for_decl(&mut self, _env: &KernelEnv<'a>, allowed_level_params: &[NameId]) {
        self.pool.clear_scratch();
        self.pool.shrink_if_bloated();
        self.local_ctx.clear_scope();
        self.local_ctx.shrink_if_bloated();
        self.scratch.reset_o1();
        self.scratch.shrink_if_bloated();
        self.nbe.reset_small_nat_arena();
        self.temp_inds.clear();
        self.allowed_level_params.clear();
        self.allowed_level_params
            .extend_from_slice(allowed_level_params);
        self.reentry_depth = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::inductive::StructureEtaInfo;

    fn dummy_ind_meta(name: NameId) -> InductiveMetadata {
        InductiveMetadata {
            name,
            level_params: Box::new([]),
            all: Box::new([name]),
            ctors: Box::new([]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: LevelId::ZERO,
            is_rec: false,
            is_reflexive: false,
            is_prop: true,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        }
    }

    fn dummy_ext_view(name: NameId) -> ExternalInductiveView {
        ExternalInductiveView {
            name,
            level_params: Box::new([]),
            num_params: 0,
            num_indices: 0,
            is_unsafe: false,
            positive_params: None,
        }
    }

    #[test]
    fn sequential_dense_kernel_env_handles_oob_resize_and_duplicates() {
        let mut arena = GlobalArena::new();
        let n_a = arena.intern_name_str(NameId::ANONYMOUS, "A");
        let n_b = arena.intern_name_str(NameId::ANONYMOUS, "B");
        let n_ctor = arena.intern_name_str(n_a, "mk");
        let n_rec = arena.intern_name_str(n_a, "rec");
        let prop = arena.intern_sort(LevelId::ZERO);

        let mut env = KernelEnv::new(&arena);
        assert!(!env.is_registered(u32::MAX, n_a));
        assert_eq!(env.get_registered(u32::MAX, NameId(u32::MAX)), None);
        assert_eq!(env.get_registered(u32::MAX, NameId(999_999)), None);
        assert!(!env.has_ctor(u32::MAX, NameId(u32::MAX)));
        assert!(env.get_rec(u32::MAX, NameId(u32::MAX)).is_none());
        assert!(env.get_ind_meta(u32::MAX, NameId(u32::MAX)).is_none());
        assert!(env.get_external_view(u32::MAX, NameId(u32::MAX)).is_none());

        // Dynamic registration past `arena.num_names()` must resize cleanly with `u32::MAX` sentinel gaps.
        let n_far = NameId(arena.num_names() as u32 + 37);
        let n_gap = NameId(arena.num_names() as u32 + 12);
        assert_eq!(env.registered.insert(n_a, DeclId(0)), None);
        assert_eq!(env.registered.insert(n_far, DeclId(9)), None);
        assert_eq!(env.registered.len(), 2);
        assert_eq!(env.get_registered(u32::MAX, n_a), Some(DeclId(0)));
        assert_eq!(env.get_registered(u32::MAX, n_far), Some(DeclId(9)));
        assert_eq!(env.get_registered(u32::MAX, n_gap), None);
        assert_eq!(env.get_registered(u32::MAX, n_b), None);

        // `entry().or_insert()` keeps first value; `insert()` overwrites without inflating `len`.
        assert_eq!(*env.registered.entry(n_a).or_insert(DeclId(42)), DeclId(0));
        assert_eq!(*env.registered.entry(n_b).or_insert(DeclId(1)), DeclId(1));
        assert_eq!(env.registered.len(), 3);
        assert_eq!(env.registered.insert(n_b, DeclId(2)), Some(DeclId(1)));
        assert_eq!(env.registered.len(), 3);
        assert_eq!(env.get_registered(u32::MAX, n_b), Some(DeclId(2)));

        let ctor_info = ConstructorInfo {
            name: n_ctor,
            level_params: Box::new([]),
            ty: prop,
            indep_ind: n_a,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let rec_info = RecursorInfo {
            name: n_rec,
            level_params: Box::new([]),
            ty: prop,
            all: Box::new([n_a]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        };
        env.ctors.insert(n_ctor, ctor_info);
        env.recs.insert(n_rec, rec_info);
        env.ind_metas.insert(n_far, dummy_ind_meta(n_far));
        env.external_views.insert(n_far, dummy_ext_view(n_far));

        assert!(env.has_ctor(u32::MAX, n_ctor));
        assert!(env.get_rec(u32::MAX, n_rec).is_some());
        assert_eq!(env.get_ind_meta(u32::MAX, n_far).unwrap().name, n_far);
        assert_eq!(env.get_external_view(u32::MAX, n_far).unwrap().name, n_far);
        assert!(env.get_ind_meta(u32::MAX, n_gap).is_none());
        assert!(env.get_external_view(u32::MAX, NameId(u32::MAX)).is_none());
    }

    #[test]
    fn parallel_env_dense_index_cutoff_unsafe_skip_dup_and_oob() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_shadowed = arena.intern_name_str(NameId::ANONYMOUS, "Shadowed");
        let n_dup = arena.intern_name_str(NameId::ANONYMOUS, "DupSafe");
        let n_unsafe_ind = arena.intern_name_str(NameId::ANONYMOUS, "UnsafeInd");
        let n_unsafe_ctor = arena.intern_name_str(n_unsafe_ind, "mk");
        let n_safe_ind = arena.intern_name_str(NameId::ANONYMOUS, "SafeInd");
        let n_safe_ctor = arena.intern_name_str(n_safe_ind, "mk");
        let n_safe_rec = arena.intern_name_str(n_safe_ind, "rec");
        let n_unregistered = arena.intern_name_str(NameId::ANONYMOUS, "NeverDeclared");

        // Decl 0: unsafe axiom with name `Shadowed` -> skipped by `ParallelEnv`.
        let _d0_unsafe = arena.push_decl(Decl::Axiom {
            name: n_shadowed,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: true,
        });
        // Decl 1: safe axiom with name `Shadowed` -> must NOT be blocked by unsafe decl 0!
        let d1_safe = arena.push_decl(Decl::Axiom {
            name: n_shadowed,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        // Decls 2..5: safe inductive type containing an unsafe constructor -> entire block skipped!
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: n_unsafe_ind,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_unsafe_ind]),
                ctors: Box::new([n_unsafe_ctor]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_unsafe_ctor,
                level_params: Box::new([]),
                ty: prop,
                indep_ind: n_unsafe_ind,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: true,
            }],
            vec![],
        );
        // Decls 4, 5: two safe declarations with the same name -> first occurrence wins (`DeclId(4)`).
        let d_dup_first = arena.push_decl(Decl::Axiom {
            name: n_dup,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let _d_dup_second = arena.push_decl(Decl::Axiom {
            name: n_dup,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        // Decls 6, 7, 8: safe inductive block (`SafeInd`, `SafeInd.mk`, `SafeInd.rec`).
        let safe_span = arena.push_inductive_block(
            vec![InductiveInfo {
                name: n_safe_ind,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_safe_ind]),
                ctors: Box::new([n_safe_ctor]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_safe_ctor,
                level_params: Box::new([]),
                ty: prop,
                indep_ind: n_safe_ind,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_safe_rec,
                level_params: Box::new([]),
                ty: prop,
                all: Box::new([n_safe_ind]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        // Synthetic decl whose `NameId` exceeds `arena.num_names()` -> must resize cleanly.
        let n_beyond = NameId(arena.num_names() as u32 + 17);
        let d_beyond = arena.push_decl(Decl::Axiom {
            name: n_beyond,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        let parallel_env = ParallelEnv::new(&arena);
        let safe_ind_did = DeclId(safe_span.types_start);
        parallel_env.publish_inductive(
            safe_ind_did,
            dummy_ind_meta(n_safe_ind),
            dummy_ext_view(n_safe_ind),
        );

        let env = KernelEnv::new_parallel(&arena, &parallel_env, None, CheckPolicy::OleanLibrary);

        // `OleanLibrary` skip_unsafe + first_decl_by_name semantics.
        assert_eq!(env.get_registered(0, n_shadowed), None);
        assert_eq!(env.get_registered(d1_safe.0, n_shadowed), None);
        assert_eq!(env.get_registered(d1_safe.0 + 1, n_shadowed), Some(d1_safe));
        assert_eq!(env.get_registered(u32::MAX, n_shadowed), Some(d1_safe));

        assert_eq!(env.get_registered(u32::MAX, n_unsafe_ind), None);
        assert_eq!(env.get_registered(u32::MAX, n_unsafe_ctor), None);

        assert_eq!(env.get_registered(d_dup_first.0, n_dup), None);
        assert_eq!(env.get_registered(d_dup_first.0 + 1, n_dup), Some(d_dup_first));
        assert_eq!(env.get_registered(u32::MAX, n_dup), Some(d_dup_first));

        // Cutoff boundaries on ctor/rec/inductive metadata.
        let ctor_did = DeclId(safe_span.ctors_start);
        let rec_did = DeclId(safe_span.recs_start);
        assert!(!env.has_ctor(ctor_did.0, n_safe_ctor));
        assert!(env.has_ctor(ctor_did.0 + 1, n_safe_ctor));
        assert!(env.get_rec(rec_did.0, n_safe_rec).is_none());
        assert!(env.get_rec(rec_did.0 + 1, n_safe_rec).is_some());
        assert!(env.get_ind_meta(safe_ind_did.0, n_safe_ind).is_none());
        assert_eq!(
            env.get_ind_meta(safe_ind_did.0 + 1, n_safe_ind).unwrap().name,
            n_safe_ind
        );
        assert_eq!(
            env.get_external_view(safe_ind_did.0 + 1, n_safe_ind)
                .unwrap()
                .name,
            n_safe_ind
        );

        // Beyond-arena `NameId` and `u32::MAX` bounds checks (even at `cutoff == u32::MAX`).
        assert_eq!(env.get_registered(u32::MAX, n_beyond), Some(d_beyond));
        assert_eq!(env.get_registered(u32::MAX, n_unregistered), None);
        assert_eq!(env.get_registered(u32::MAX, NameId(u32::MAX)), None);
        assert_eq!(env.get_registered(u32::MAX, NameId(u32::MAX - 1)), None);
        assert!(env.get_ctor(u32::MAX, NameId(u32::MAX)).is_none());
        assert!(env.get_rec(u32::MAX, NameId(u32::MAX)).is_none());
        assert!(env.get_ind_meta(u32::MAX, NameId(u32::MAX)).is_none());
        assert!(env.get_external_view(u32::MAX, NameId(u32::MAX)).is_none());
    }

    #[test]
    fn parallel_env_rollback_shrinks_peak_spike_capacities_including_persistent_levels() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let base_n = arena.intern_name_str(NameId::ANONYMOUS, "BaseAx");
        arena.push_decl(Decl::Axiom {
            name: base_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        let mut penv = ParallelEnv::new(&arena);
        let base_ckpt = penv.checkpoint();
        let arena_ckpt = arena.checkpoint();

        // Simulate an abnormally large delta spike (> 65_536 decls/names and > 4_096 persisted levels).
        let spike_decls = 70_000usize;
        for i in 0..spike_decls {
            let n = arena.intern_name_num(NameId::ANONYMOUS, i as u64);
            arena.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
        penv.extend_for_delta(&arena, arena_ckpt.decls_len);
        assert!(penv.first_decl_by_name.capacity() >= spike_decls);
        assert!(penv.ind_slot_of_decl.capacity() >= spike_decls);

        let mut lpool = LevelPool::from_arena(&arena);
        let mut cur_lvl = LevelId::ZERO;
        for _ in 0..5_000 {
            cur_lvl = lpool.mk_succ(cur_lvl);
            let _ = penv.persist_level(&lpool, cur_lvl);
        }
        {
            let tbl = penv.persistent_levels.read().unwrap();
            assert!(tbl.levels.capacity() >= 5_000);
            assert!(tbl.intern.capacity() >= 4_096);
        }

        // Roll back and confirm all spike capacities shrink back down.
        penv.rollback(&base_ckpt);
        arena.rollback(arena_ckpt);
        assert!(penv.first_decl_by_name.capacity() < 4_096);
        assert!(penv.ind_slot_of_decl.capacity() < 4_096);
        let tbl = penv.persistent_levels.read().unwrap();
        assert_eq!(tbl.levels.len(), base_ckpt.persistent_levels_len);
        assert!(tbl.levels.capacity() < 4_096);
        assert_eq!(tbl.intern.len(), 0);
        assert!(tbl.intern.capacity() < 4_096);
    }

    #[test]
    fn issue270_parallel_env_new_invalid_partial_val_no_panic() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let p_name = arena.intern_name_str(NameId::ANONYMOUS, "BadPartial");
        arena.push_decl(Decl::Definition {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            val: ExprId(999_999),
            hints: crate::types::ReducibilityHints::Opaque,
            safety: DefinitionSafety::Partial,
            all: Box::new([p_name]),
        });
        // Must not panic when scanning out-of-bounds ExprId in `expr_mentions_const`.
        let penv = ParallelEnv::new(&arena);
        assert_eq!(penv.get_first_decl(u32::MAX, p_name), Some(DeclId(0)));
    }
}

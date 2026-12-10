//! Definitional Equality Engine (`is_def_eq`):
//! Value-Level NbE (`is_def_eq_val`) with Local Structural Hash-Consing, Proof Irrelevance,
//! Cheap-First Spine, Lazy Delta, Lam-Eta, Structure-Eta, and Native Nat & Str Literals.
//! 100% iterative explicit-stack engine (zero `is_def_eq` OS stack recursion).
//! OWNER: Role 2 (`nbe-defeq`).

use crate::arena::scratch::GenMap;
use crate::kernel::expr_pool::ExprPool;
use crate::kernel::whnf::{
    self, unwrap_app_spine_into, DeltaMode, LevelSliceId, LevelSubstId, NbeVal, EMPTY_ENV,
    EMPTY_LEVEL_SUBST, EMPTY_SPINE,
};
use crate::kernel::{infer, ExprStore, KernelEnv, LocalCtx, ReentryGuard, TcState};
use crate::sched::ClosedExprId;
use crate::types::{
    expr_flags, BinderInfo, ColdBinder, Decl, DefinitionSafety, EnvId, ExprId, ExprTag, FVarId,
    KernelError, LevelId, LevelNode, NameId, QuotKind, ReducibilityHints, SpineId, ValId,
};
use num_bigint::BigUint;
use num_traits::ToPrimitive;

pub fn is_def_eq_with_levels<'a>(
    _env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    l1: LevelId,
    l2: LevelId,
) -> bool {
    tc.pool.levels.is_equiv(l1, l2)
}

#[derive(Copy, Clone, Eq, PartialEq, Debug, Default)]
pub(crate) struct PairSliceRef {
    pub(crate) start: u32,
    pub(crate) len: u32,
}

const EMPTY_PAIR_SLICE: PairSliceRef = PairSliceRef { start: 0, len: 0 };

#[derive(Debug)]
pub(crate) struct DefEqValScratch {
    stack: Vec<DefEqValFrame>,
    /// Exact order-independent `(min(v1, v2), max(v1, v2)) -> bool` cache.
    /// Defense #1: NEVER use transitive Union-Find!
    val_defeq_cache: GenMap<(u32, u32), bool>,
    /// Value-level `whnf_core` (`DeltaMode::Off`) cache within this `is_def_eq` call.
    whnf_core_val_cache: GenMap<ValId, ValId>,
    /// Value-level Proof Irrelevance cache: `None` = non-Prop, `Some(ty_val)` = Prop with type `ty_val`.
    val_prop_cache: GenMap<ValId, Option<ValId>>,
    /// Value-level `val_type_is_prop` cache within this `is_def_eq` call.
    val_type_prop_cache: GenMap<ValId, bool>,
    /// Open-expression `is_prop` fallback cache.
    expr_prop_cache: GenMap<ExprId, bool>,
    /// Session-scoped NbE memos swapped into `WhnfEvalScratch` across `is_def_eq_val` reductions.
    pub(crate) thunk_delta_memo: GenMap<u64, ValId>,
    pub(crate) val_app_memo: GenMap<super::whnf::ValAppMemoKey, ValId>,
    pub(crate) rec_ih_memo: GenMap<super::whnf::ValAppMemoKey, ValId>,
    pub(crate) lam_nat_memo: GenMap<(ValId, u64), ValId>,
    /// Monotonic counter bumped on Cheney GC so stale `CacheResult` frames skip insertion.
    pub(crate) gc_epoch: u32,
}

impl DefEqValScratch {
    pub(crate) fn new() -> Self {
        Self {
            stack: Vec::with_capacity(64),
            val_defeq_cache: GenMap::with_growable_pow2(1 << 8, 1 << 18),
            whnf_core_val_cache: GenMap::with_growable_pow2(1 << 8, 1 << 18),
            val_prop_cache: GenMap::with_growable_pow2(1 << 6, 1 << 16),
            val_type_prop_cache: GenMap::with_growable_pow2(1 << 5, 1 << 16),
            expr_prop_cache: GenMap::with_growable_pow2(1 << 6, 1 << 16),
            thunk_delta_memo: GenMap::with_growable_pow2(1 << 5, 1 << 16),
            val_app_memo: GenMap::with_growable_pow2(1 << 6, 1 << 13),
            rec_ih_memo: GenMap::with_growable_pow2(1 << 5, 1 << 14),
            lam_nat_memo: GenMap::with_growable_pow2(1 << 6, 1 << 13),
            gc_epoch: 0,
        }
    }

    #[inline]
    pub(crate) fn clear_o1(&mut self) {
        self.stack.clear();
        self.val_defeq_cache.clear_o1();
        self.whnf_core_val_cache.clear_o1();
        self.val_prop_cache.clear_o1();
        self.val_type_prop_cache.clear_o1();
        self.expr_prop_cache.clear_o1();
        self.thunk_delta_memo.clear_o1();
        self.val_app_memo.clear_o1();
        self.rec_ih_memo.clear_o1();
        self.lam_nat_memo.clear_o1();
        self.gc_epoch = 0;
    }

    #[inline]
    pub(crate) fn invalidate_after_gc(&mut self) {
        self.val_defeq_cache.clear_o1();
        self.whnf_core_val_cache.clear_o1();
        self.val_prop_cache.clear_o1();
        self.val_type_prop_cache.clear_o1();
        self.expr_prop_cache.clear_o1();
        self.thunk_delta_memo.clear_o1();
        self.val_app_memo.clear_o1();
        self.rec_ih_memo.clear_o1();
        self.lam_nat_memo.clear_o1();
        self.gc_epoch = self.gc_epoch.wrapping_add(1);
    }

    pub(crate) fn for_each_stack_root(&self, mut visit: impl FnMut(whnf::NbeGcRoot)) {
        for frame in &self.stack {
            match *frame {
                DefEqValFrame::CacheResult { .. }
                | DefEqValFrame::RestoreCtx { .. }
                | DefEqValFrame::AndList { .. }
                | DefEqValFrame::StructEtaType { .. }
                | DefEqValFrame::ProjArgsThen { .. } => {}
                DefEqValFrame::DefShortcutArgs { cur1, cur2, .. }
                | DefEqValFrame::ProjShortcutArgs { cur1, cur2, .. }
                | DefEqValFrame::FVarShortcutArgs { cur1, cur2, .. }
                | DefEqValFrame::ClosureEnvShortcut { cur1, cur2, .. } => {
                    visit(whnf::NbeGcRoot::Val(cur1));
                    visit(whnf::NbeGcRoot::Val(cur2));
                }
                DefEqValFrame::RecShortcutArgs { t1, t2, .. } => {
                    visit(whnf::NbeGcRoot::Val(t1));
                    visit(whnf::NbeGcRoot::Val(t2));
                }
                DefEqValFrame::ForallDomVal {
                    env1,
                    env2,
                    dom1_val,
                    ..
                }
                | DefEqValFrame::LamDomVal {
                    env1,
                    env2,
                    dom1_val,
                    ..
                } => {
                    visit(whnf::NbeGcRoot::Env(env1));
                    visit(whnf::NbeGcRoot::Env(env2));
                    visit(whnf::NbeGcRoot::Val(dom1_val));
                }
                DefEqValFrame::LamEtaDomVal {
                    dom1_val,
                    env1,
                    other_val,
                    ..
                } => {
                    visit(whnf::NbeGcRoot::Val(dom1_val));
                    visit(whnf::NbeGcRoot::Env(env1));
                    visit(whnf::NbeGcRoot::Val(other_val));
                }
            }
        }
    }

    pub(crate) fn shrink_if_bloated(&mut self) {
        if self.stack.capacity() > 16_384 {
            self.stack.clear();
            self.stack.shrink_to(1_024);
        }
        self.val_defeq_cache.shrink_to_if_gt(1 << 14, 1 << 8);
        self.whnf_core_val_cache.shrink_to_if_gt(1 << 14, 1 << 8);
        self.val_prop_cache.shrink_to_if_gt(1 << 12, 1 << 6);
        self.val_type_prop_cache.shrink_to_if_gt(1 << 12, 1 << 6);
        self.expr_prop_cache.shrink_to_if_gt(1 << 12, 1 << 6);
        self.thunk_delta_memo.shrink_to_if_gt(1 << 12, 1 << 5);
        self.val_app_memo.shrink_to_if_gt(1 << 12, 1 << 6);
        self.rec_ih_memo.shrink_to_if_gt(1 << 12, 1 << 5);
        self.lam_nat_memo.shrink_to_if_gt(1 << 12, 1 << 6);
    }
}

/// Definitional equality check following the exact 8-step order from `SPEC.md §2.4`
/// in the NbE value domain (`ValId`, zero `eval ↔ readback` ping-pong):
/// 1. Strip `MData`, syntactic / hash-consed `==`
/// 2. Order-independent exact pair cache `(min(a,b), max(a,b))` (Defense #1: NO Union-Find!)
/// 3. Value-level `whnf_core` (`DeltaMode::Off`) on both sides
/// 4. Structural fast-paths (`==`, `Sort`, `LitNat`, `LitStr`, `Pi` telescope)
/// 5. Proof Irrelevance BEFORE comparing `Prop` ctor args or `Lam` bodies (Defense #2)
/// 6. Lazy Delta + Same-Head Spine loop (`Lam`, cheap-first `Constructor`, positive-only `Definition`)
/// 7. Post-delta normal-form checks (`LitNat`, `LitStr`, `Lam`-Eta, Structure-Eta, stuck neutrals)
#[inline]
fn closed_no_level_param(
    arena: &crate::arena::intern::GlobalArena,
    id: ExprId,
) -> Option<ClosedExprId<'_>> {
    let ce = ClosedExprId::try_from_arena(arena, id)?;
    if (arena.get_expr(id).flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
        Some(ce)
    } else {
        None
    }
}

/// 8. Store final `bool` in `tc.scratch.defeq_cache` (+ `SessionCache` when closed & true)
pub fn is_def_eq<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    t1: ExprId,
    t2: ExprId,
) -> Result<bool, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "is_def_eq")?;
    let t1 = tc.pool.strip_mdata(t1);
    let t2 = tc.pool.strip_mdata(t2);
    if t1 == t2 {
        return Ok(true);
    }
    let cache_key = if t1.0 <= t2.0 {
        (t1.0, t2.0)
    } else {
        (t2.0, t1.0)
    };
    if let Some(&cached) = tc.scratch.defeq_cache.get(&cache_key) {
        return Ok(cached);
    }
    if tc.temp_inds.is_empty() {
        if let Some(sc) = env.session_cache {
            if let (Some(c1), Some(c2)) = (
                closed_no_level_param(env.arena, t1),
                closed_no_level_param(env.arena, t2),
            ) {
                if sc.get_defeq_true(c1, c2, tc.current_decl_id) {
                    tc.scratch.defeq_cache.insert(cache_key, true);
                    return Ok(true);
                }
            }
        }
    }

    let entry_ctx_len = tc.local_ctx.len();
    let nbe_mark = tc.nbe.mark();
    let nbe_level_mark = tc.scratch.nbe_levels.mark();
    let big_nat_mark = tc.scratch.big_nats.len();
    let pair_mark = tc.scratch.defeq_val_pair_buf.len();
    let val_mark = tc.scratch.val_buf.len();
    let expr_mark = tc.scratch.expr_buf.len();
    let prev_reuse = tc.nbe.begin_reuse_scope();
    let prev_big_free = std::mem::take(&mut tc.scratch.big_nat_free);
    let mut collector = whnf::NbeCollector::new(&tc);
    let prev_intern_enabled = tc.scratch.nbe_intern.enabled;
    tc.scratch.nbe_intern.clear_o1();
    tc.scratch.nbe_intern.enabled = true;

    let res = match whnf::intern_expr_to_val(env, &mut tc, t1) {
        Ok(v1) => match whnf::intern_expr_to_val(env, &mut tc, t2) {
            Ok(v2) => {
                let mut ds = tc.scratch.take_defeq_val_scratch();
                let r = is_def_eq_val_loop(env, &mut tc, v1, v2, &mut collector, &mut ds);
                tc.scratch.return_defeq_val_scratch(ds);
                r
            }
            Err(e) => Err(e),
        },
        Err(e) => Err(e),
    };

    if res.is_err() {
        tc.local_ctx.pop_to(entry_ctx_len);
    }
    tc.scratch.defeq_val_pair_buf.truncate(pair_mark);
    tc.scratch.val_buf.truncate(val_mark);
    tc.scratch.expr_buf.truncate(expr_mark);
    tc.nbe.end_reuse_scope(prev_reuse);
    tc.scratch.big_nat_free = prev_big_free;
    tc.nbe.rollback(nbe_mark);
    tc.scratch.nbe_levels.rollback(nbe_level_mark);
    tc.scratch.big_nats.truncate(big_nat_mark);
    tc.scratch
        .big_nat_free
        .retain(|&id| (id as usize) < big_nat_mark);
    tc.scratch.nbe_intern.clear_o1();
    tc.scratch.nbe_intern.enabled = prev_intern_enabled;

    if let Ok(eq) = res {
        tc.scratch.defeq_cache.insert(cache_key, eq);
        if eq && tc.temp_inds.is_empty() {
            if let Some(sc) = env.session_cache {
                if let (Some(c1), Some(c2)) = (
                    closed_no_level_param(env.arena, t1),
                    closed_no_level_param(env.arena, t2),
                ) {
                    sc.insert_defeq_true(c1, c2, tc.current_decl_id);
                }
            }
        }
    }
    res
}

#[derive(Debug)]
enum DefEqValFrame {
    CacheResult {
        cache_key: (u32, u32),
        expr_key: Option<(u32, u32)>,
        epoch: u32,
    },
    RestoreCtx {
        saved_len: usize,
    },
    AndList {
        pairs: PairSliceRef,
        idx: usize,
    },
    DefShortcutArgs {
        cur1: ValId,
        cur2: ValId,
        pairs: PairSliceRef,
        idx: usize,
    },
    ProjShortcutArgs {
        cur1: ValId,
        cur2: ValId,
        pairs: PairSliceRef,
        idx: usize,
    },
    FVarShortcutArgs {
        cur1: ValId,
        cur2: ValId,
        pairs: PairSliceRef,
        idx: usize,
    },
    RecShortcutArgs {
        t1: ValId,
        t2: ValId,
        pairs: PairSliceRef,
        idx: usize,
    },
    ClosureEnvShortcut {
        cur1: ValId,
        cur2: ValId,
        pairs: PairSliceRef,
        idx: usize,
    },
    ForallDomVal {
        b1: ExprId,
        env1: EnvId,
        env1_len: u32,
        ls1: LevelSubstId,
        b2: ExprId,
        env2: EnvId,
        env2_len: u32,
        ls2: LevelSubstId,
        info: BinderInfo,
        dom1_raw: ExprId,
        dom1_val: ValId,
        saved_len: usize,
    },
    LamDomVal {
        b1: ExprId,
        env1: EnvId,
        env1_len: u32,
        ls1: LevelSubstId,
        b2: ExprId,
        env2: EnvId,
        env2_len: u32,
        ls2: LevelSubstId,
        info: BinderInfo,
        dom1_raw: ExprId,
        dom1_val: ValId,
        saved_len: usize,
    },
    LamEtaDomVal {
        dom1_raw: ExprId,
        dom1_val: ValId,
        body1: ExprId,
        env1: EnvId,
        env1_len: u32,
        ls1: LevelSubstId,
        info1: BinderInfo,
        other_val: ValId,
    },
    StructEtaType {
        pairs: PairSliceRef,
    },
    ProjArgsThen {
        pairs: PairSliceRef,
    },
}

enum DefEqValState {
    CheckPair {
        v1: ValId,
        v2: ValId,
    },
    CheckPairWhnfCore {
        v1: ValId,
        v2: ValId,
    },
    Step6Loop {
        cur1: ValId,
        cur2: ValId,
        first_iter: bool,
    },
    ContinueLazyDelta {
        cur1: ValId,
        cur2: ValId,
    },
    ForallValLoop {
        e1: ExprId,
        env1: EnvId,
        env1_len: u32,
        ls1: LevelSubstId,
        e2: ExprId,
        env2: EnvId,
        env2_len: u32,
        ls2: LevelSubstId,
        saved_len: usize,
    },
    LamValLoop {
        e1: ExprId,
        env1: EnvId,
        env1_len: u32,
        ls1: LevelSubstId,
        e2: ExprId,
        env2: EnvId,
        env2_len: u32,
        ls2: LevelSubstId,
        saved_len: usize,
    },
    PostDelta {
        cur1: ValId,
        cur2: ValId,
    },
    Return(bool),
}

#[inline]
fn pop_val_pair_slice(pair_buf: &mut Vec<(ValId, ValId)>, pairs: PairSliceRef) {
    if pairs.len > 0 {
        debug_assert!(pairs.start as usize <= pair_buf.len());
        pair_buf.truncate(pairs.start as usize);
    }
}

#[inline]
fn enter_val_and_list_buf(
    pairs: PairSliceRef,
    pair_buf: &mut Vec<(ValId, ValId)>,
    stack: &mut Vec<DefEqValFrame>,
) -> DefEqValState {
    if pairs.len == 0 {
        return DefEqValState::Return(true);
    }
    let first = pair_buf[pairs.start as usize];
    if pairs.len == 1 {
        pop_val_pair_slice(pair_buf, pairs);
        return DefEqValState::CheckPair {
            v1: first.0,
            v2: first.1,
        };
    }
    stack.push(DefEqValFrame::AndList { pairs, idx: 1 });
    DefEqValState::CheckPair {
        v1: first.0,
        v2: first.1,
    }
}

#[inline]
fn eval_val_with_roots<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    other: ValId,
    mode: DeltaMode,
    collector: &mut whnf::NbeCollector,
    ds: &mut DefEqValScratch,
) -> Result<ValId, KernelError> {
    let mut roots = whnf::DefEqGcRoots {
        ds,
        cur_v1: val,
        cur_v2: other,
    };
    whnf::eval_val_to_whnf(env, tc, val, mode, Some(collector), Some(&mut roots))
}

#[inline]
fn whnf_core_val_cached<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    other: ValId,
    collector: &mut whnf::NbeCollector,
    ds: &mut DefEqValScratch,
) -> Result<ValId, KernelError> {
    match *tc.nbe.get_val(val) {
        whnf::NbeVal::Sort(_)
        | whnf::NbeVal::Lam { .. }
        | whnf::NbeVal::Pi { .. }
        | whnf::NbeVal::LitNatSmall(_)
        | whnf::NbeVal::LitNatBig(_)
        | whnf::NbeVal::LitStr(_)
        | whnf::NbeVal::NeutralFVar { .. }
        | whnf::NbeVal::NeutralBVar { .. } => return Ok(val),
        whnf::NbeVal::ConstLazy { .. } | whnf::NbeVal::MemoConst { .. } | whnf::NbeVal::NeutralProj { .. } | whnf::NbeVal::Thunk { .. } => {}
    }
    if let Some(&cached) = ds.whnf_core_val_cache.get(&val) {
        return Ok(cached);
    }
    let res = eval_val_with_roots(env, tc, val, other, DeltaMode::Off, collector, ds)?;
    ds.whnf_core_val_cache.insert(val, res);
    Ok(res)
}

#[inline]
fn unfold_val_with_roots<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    other: ValId,
    collector: &mut whnf::NbeCollector,
    ds: &mut DefEqValScratch,
) -> Result<Option<ValId>, KernelError> {
    let mut roots = whnf::DefEqGcRoots {
        ds,
        cur_v1: val,
        cur_v2: other,
    };
    whnf::unfold_val_one_step_whnf_core(env, tc, val, collector, Some(&mut roots))
}

#[inline]
fn step_proj_val_with_roots<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    other: ValId,
    collector: &mut whnf::NbeCollector,
    ds: &mut DefEqValScratch,
) -> Result<Option<ValId>, KernelError> {
    let mut roots = whnf::DefEqGcRoots {
        ds,
        cur_v1: val,
        cur_v2: other,
    };
    whnf::step_proj_val_once_whnf_core(env, tc, val, collector, Some(&mut roots))
}

#[inline]
fn materialize_dom_expr<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    dom_raw: ExprId,
    env_id: EnvId,
    ls_id: LevelSubstId,
    dom_val: ValId,
) -> Result<ExprId, KernelError> {
    if let Some(hot) = tc.pool.get_expr(dom_raw) {
        if (hot.loose_bvar_range == 0 || env_id == EMPTY_ENV)
            && ((hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 || ls_id.is_empty())
        {
            return Ok(dom_raw);
        }
    }
    whnf::readback_val_public(env, tc, dom_val)
}

#[inline]
fn unwrap_val_spine_into(tc: &mut TcState<'_>, mut spine: SpineId) -> usize {
    let start = tc.scratch.val_buf.len();
    while spine != EMPTY_SPINE {
        let node = *tc.nbe.get_spine(spine);
        tc.scratch.val_buf.push(node.arg);
        spine = node.prev;
    }
    tc.scratch.val_buf.len() - start
}

fn is_def_eq_val_loop<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    root1: ValId,
    root2: ValId,
    collector: &mut whnf::NbeCollector,
    ds: &mut DefEqValScratch,
) -> Result<bool, KernelError> {
    let mut state = DefEqValState::CheckPair {
        v1: root1,
        v2: root2,
    };

    loop {
        match state {
            DefEqValState::CheckPair { v1, v2 } => {
                // Step 1: Structural hash-consed pointer equality fast-path.
                if v1 == v2 {
                    state = DefEqValState::Return(true);
                    continue;
                }

                // Step 1.5: Same-syntax closure fast-path (`Lam`/`Pi`/`Thunk` with identical
                // `ExprId` and equivalent `lsubst` whose live `0..loose_bvar_range` env entries
                // are already pointer-equal or cached `true` in `val_defeq_cache`).
                if same_expr_closure_envs_already_eq(tc, v1, v2, ds) {
                    state = DefEqValState::Return(true);
                    continue;
                }

                // Step 2: Order-independent exact pair cache (Defense #1: ZERO Union-Find).
                let cache_key = if v1.0 <= v2.0 {
                    (v1.0, v2.0)
                } else {
                    (v2.0, v1.0)
                };
                if let Some(&cached) = ds.val_defeq_cache.get(&cache_key) {
                    state = DefEqValState::Return(cached);
                    continue;
                }
                // Cross-call cache hit for closed thunks (reuses `defeq_cache` / `session_cache`).
                let expr_key = if let (
                    NbeVal::Thunk {
                        expr: e1,
                        env: EMPTY_ENV,
                        lsubst: EMPTY_LEVEL_SUBST,
                        ..
                    },
                    NbeVal::Thunk {
                        expr: e2,
                        env: EMPTY_ENV,
                        lsubst: EMPTY_LEVEL_SUBST,
                        ..
                    },
                ) = (*tc.nbe.get_val(v1), *tc.nbe.get_val(v2))
                {
                    let ekey = if e1.0 <= e2.0 {
                        (e1.0, e2.0)
                    } else {
                        (e2.0, e1.0)
                    };
                    if let Some(&cached) = tc.scratch.defeq_cache.get(&ekey) {
                        ds.val_defeq_cache.insert(cache_key, cached);
                        state = DefEqValState::Return(cached);
                        continue;
                    }
                    if tc.temp_inds.is_empty() {
                        if let Some(sc) = env.session_cache {
                            if let (Some(c1), Some(c2)) = (
                                closed_no_level_param(env.arena, e1),
                                closed_no_level_param(env.arena, e2),
                            ) {
                                if sc.get_defeq_true(c1, c2, tc.current_decl_id) {
                                    tc.scratch.defeq_cache.insert(ekey, true);
                                    ds.val_defeq_cache.insert(cache_key, true);
                                    state = DefEqValState::Return(true);
                                    continue;
                                }
                            }
                        }
                    }
                    Some(ekey)
                } else {
                    None
                };

                ds.stack.push(DefEqValFrame::CacheResult {
                    cache_key,
                    expr_key,
                    epoch: ds.gc_epoch,
                });

                // Step 2.5: Positive-only pre-`whnf_core` structural congruence for same-head
                // `Nat.rec` applications on large numeric majors (`LitNat >= 16`).
                if let Some(pairs) = try_rec_shortcut_val(env, tc, v1, v2, ds)? {
                    if pairs.len == 0 {
                        state = DefEqValState::Return(true);
                    } else {
                        let first = tc.scratch.defeq_val_pair_buf[pairs.start as usize];
                        ds.stack.push(DefEqValFrame::RecShortcutArgs {
                            t1: v1,
                            t2: v2,
                            pairs,
                            idx: 1,
                        });
                        state = DefEqValState::CheckPair {
                            v1: first.0,
                            v2: first.1,
                        };
                    }
                    continue;
                }

                // Step 2.6: Positive-only pre-`whnf_core` environment congruence for same-`ExprId`
                // `Lam`/`Pi`/`Thunk` closures differing only in a handful of live env bindings.
                if let Some(pairs) = try_same_expr_closure_env_shortcut(env, tc, v1, v2, ds) {
                    if pairs.len == 0 {
                        state = DefEqValState::Return(true);
                    } else {
                        let first = tc.scratch.defeq_val_pair_buf[pairs.start as usize];
                        ds.stack.push(DefEqValFrame::RecShortcutArgs {
                            t1: v1,
                            t2: v2,
                            pairs,
                            idx: 1,
                        });
                        state = DefEqValState::CheckPair {
                            v1: first.0,
                            v2: first.1,
                        };
                    }
                    continue;
                }

                state = DefEqValState::CheckPairWhnfCore { v1, v2 };
            }

            DefEqValState::CheckPairWhnfCore { v1, v2 } => {
                let orig_e1 = match *tc.nbe.get_val(v1) {
                    NbeVal::Thunk {
                        expr,
                        env: EMPTY_ENV,
                        lsubst: EMPTY_LEVEL_SUBST,
                        ..
                    }
                    | NbeVal::Lam {
                        expr,
                        env: EMPTY_ENV,
                        lsubst: EMPTY_LEVEL_SUBST,
                        ..
                    } => Some(expr),
                    NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => None,
                };
                let orig_e2 = match *tc.nbe.get_val(v2) {
                    NbeVal::Thunk {
                        expr,
                        env: EMPTY_ENV,
                        lsubst: EMPTY_LEVEL_SUBST,
                        ..
                    }
                    | NbeVal::Lam {
                        expr,
                        env: EMPTY_ENV,
                        lsubst: EMPTY_LEVEL_SUBST,
                        ..
                    } => Some(expr),
                    NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => None,
                };

                // Step 3: Value-level `whnf_core` (`DeltaMode::Off`) on both sides.
                let w1 = whnf_core_val_cached(env, tc, v1, v2, collector, ds)?;
                let w2 = whnf_core_val_cached(env, tc, v2, w1, collector, ds)?;

                // Step 4: Safe structural fast-paths (before `infer_type`).
                if let Some(next_state) = try_structural_fast_paths_val(env, tc, w1, w2, ds)? {
                    state = next_state;
                    continue;
                }

                // Step 5: Proof Irrelevance (Defense #2 — BEFORE comparing `Prop` ctor args or
                // `Lam` bodies!). O(1) non-Prop fast bypass ONLY for guaranteed well-typed
                // non-Prop heads; all other values fall back to `infer_cache` / `readback_val`
                // + `infer_type` + strict `ensure_sort` (`#14807`).
                let p1 = check_val_is_prop(env, tc, w1, orig_e1, ds)?;
                let p2 = if p1.is_some() {
                    check_val_is_prop(env, tc, w2, orig_e2, ds)?
                } else {
                    None
                };
                if let (Some(ty1_val), Some(ty2_val)) = (p1, p2) {
                    state = DefEqValState::CheckPair {
                        v1: ty1_val,
                        v2: ty2_val,
                    };
                    continue;
                }

                // Step 6: Lazy Delta + Same-Head Spine Loop directly in `NbeVal`.
                state = DefEqValState::Step6Loop {
                    cur1: w1,
                    cur2: w2,
                    first_iter: true,
                };
            }

            DefEqValState::Step6Loop {
                cur1,
                cur2,
                first_iter,
            } => {
                if !first_iter {
                    if let Some(next_state) =
                        try_structural_fast_paths_val(env, tc, cur1, cur2, ds)?
                    {
                        state = next_state;
                        continue;
                    }
                }

                match (*tc.nbe.get_val(cur1), *tc.nbe.get_val(cur2)) {
                    // `Lam` vs `Lam` telescope in O(1) environment extension (no `instantiate_bvars`).
                    (
                        NbeVal::Lam {
                            expr: e1,
                            env: env1,
                            lsubst: ls1,
                            ..
                        },
                        NbeVal::Lam {
                            expr: e2,
                            env: env2,
                            lsubst: ls2,
                            ..
                        },
                    ) => {
                        if e1 == e2 {
                            if let Some(pairs) =
                                try_same_expr_closure_env_shortcut(env, tc, cur1, cur2, ds)
                            {
                                if pairs.len == 0 {
                                    state = DefEqValState::Return(true);
                                } else {
                                    let first = tc.scratch.defeq_val_pair_buf[pairs.start as usize];
                                    ds.stack.push(DefEqValFrame::ClosureEnvShortcut {
                                        cur1,
                                        cur2,
                                        pairs,
                                        idx: 1,
                                    });
                                    state = DefEqValState::CheckPair {
                                        v1: first.0,
                                        v2: first.1,
                                    };
                                }
                                continue;
                            }
                        }
                        let env1_len = whnf::compute_env_len(tc, env1);
                        let env2_len = whnf::compute_env_len(tc, env2);
                        state = DefEqValState::LamValLoop {
                            e1,
                            env1,
                            env1_len,
                            ls1,
                            e2,
                            env2,
                            env2_len,
                            ls2,
                            saved_len: tc.local_ctx.len(),
                        };
                        continue;
                    }

                    // Positive-only same-head `NeutralFVar` shortcut: fast-accepts identical neutral
                    // spines without running Structure-η type inference, and falls back to
                    // Structure-η when spine lengths or arguments differ (e.g. `f 0 =?= f 7 : PUnit.{u + 1}`).
                    (
                        NbeVal::NeutralFVar {
                            fvar: f1,
                            spine: sp1,
                        },
                        NbeVal::NeutralFVar {
                            fvar: f2,
                            spine: sp2,
                        },
                    ) if f1 == f2 => {
                        let v_mark = tc.scratch.val_buf.len();
                        let a1_len = unwrap_val_spine_into(tc, sp1);
                        let a1_end = tc.scratch.val_buf.len();
                        let a2_len = unwrap_val_spine_into(tc, sp2);
                        let a2_end = tc.scratch.val_buf.len();
                        if a1_len == a2_len {
                            let pairs = build_val_pairs_with_prefix_cheap_first_into(
                                tc, env, None, v_mark, a1_end, a1_end, a2_end,
                            );
                            tc.scratch.val_buf.truncate(v_mark);
                            if pairs.len == 0 {
                                state = DefEqValState::Return(true);
                                continue;
                            }
                            let first = tc.scratch.defeq_val_pair_buf[pairs.start as usize];
                            ds.stack.push(DefEqValFrame::FVarShortcutArgs {
                                cur1,
                                cur2,
                                pairs,
                                idx: 1,
                            });
                            state = DefEqValState::CheckPair {
                                v1: first.0,
                                v2: first.1,
                            };
                            continue;
                        }
                        tc.scratch.val_buf.truncate(v_mark);
                    }

                    // Same-head `NeutralProj` shortcut.
                    (
                        NbeVal::NeutralProj {
                            struct_name: s1,
                            field_idx: f1,
                            struct_val: sv1,
                            spine: sp1,
                        },
                        NbeVal::NeutralProj {
                            struct_name: s2,
                            field_idx: f2,
                            struct_val: sv2,
                            spine: sp2,
                        },
                    ) if s1 == s2 && f1 == f2 => {
                        let v_mark = tc.scratch.val_buf.len();
                        let a1_len = unwrap_val_spine_into(tc, sp1);
                        let a1_end = tc.scratch.val_buf.len();
                        let a2_len = unwrap_val_spine_into(tc, sp2);
                        let a2_end = tc.scratch.val_buf.len();
                        if a1_len == a2_len {
                            let skip_shortcut =
                                proj_val_may_reduce_to_struct_ctor(env, tc, s1, sv1)
                                    || (sv2 != sv1
                                        && proj_val_may_reduce_to_struct_ctor(env, tc, s1, sv2));
                            if !skip_shortcut {
                                let prefix = (sv1 != sv2).then_some((sv1, sv2));
                                let pairs = build_val_pairs_with_prefix_cheap_first_into(
                                    tc, env, prefix, v_mark, a1_end, a1_end, a2_end,
                                );
                                tc.scratch.val_buf.truncate(v_mark);
                                if pairs.len == 0 {
                                    state = DefEqValState::Return(true);
                                    continue;
                                }
                                let first = tc.scratch.defeq_val_pair_buf[pairs.start as usize];
                                ds.stack.push(DefEqValFrame::ProjShortcutArgs {
                                    cur1,
                                    cur2,
                                    pairs,
                                    idx: 1,
                                });
                                state = DefEqValState::CheckPair {
                                    v1: first.0,
                                    v2: first.1,
                                };
                                continue;
                            }
                        }
                        tc.scratch.val_buf.truncate(v_mark);
                    }

                    // Same-head `ConstLazy` (Constructor injective check OR positive-only Def shortcut).
                    (
                        NbeVal::ConstLazy {
                            name: n1,
                            levels: ls1,
                            spine: sp1,
                        },
                        NbeVal::ConstLazy {
                            name: n2,
                            levels: ls2,
                            spine: sp2,
                        },
                    ) if n1 == n2 => {
                        let v_mark = tc.scratch.val_buf.len();
                        let a1_len = unwrap_val_spine_into(tc, sp1);
                        let a1_end = tc.scratch.val_buf.len();
                        let a2_len = unwrap_val_spine_into(tc, sp2);
                        let a2_end = tc.scratch.val_buf.len();
                        if a1_len == a2_len {
                            if env.has_ctor(tc.decl_cutoff, n1) {
                                if !whnf::level_slices_equiv(
                                    &mut tc.pool,
                                    &tc.scratch.nbe_levels,
                                    ls1,
                                    ls2,
                                ) {
                                    tc.scratch.val_buf.truncate(v_mark);
                                    state = DefEqValState::Return(false);
                                    continue;
                                }
                                let pairs = build_val_pairs_with_prefix_cheap_first_into(
                                    tc, env, None, v_mark, a1_end, a1_end, a2_end,
                                );
                                tc.scratch.val_buf.truncate(v_mark);
                                state = enter_val_and_list_buf(
                                    pairs,
                                    &mut tc.scratch.defeq_val_pair_buf,
                                    &mut ds.stack,
                                );
                                continue;
                            }

                            if is_unfoldable_def(env, tc.decl_cutoff, n1)
                                && whnf::level_slices_equiv(
                                    &mut tc.pool,
                                    &tc.scratch.nbe_levels,
                                    ls1,
                                    ls2,
                                )
                            {
                                let did = env
                                    .get_registered(tc.decl_cutoff, n1)
                                    .expect("unfoldable def must be registered");
                                let meta = env.arena.get_decl_meta(did);
                                let tracked = (meta.lam_arity as usize).min(64);
                                let use_used_mask = tracked > 0 && a1_len >= tracked;

                                let mut all_quick_eq = true;
                                let is_ordinary_regular = matches!(
                                    delta_priority_for_const(env, tc.decl_cutoff, n1, a1_len),
                                    Some((2, _, _))
                                );
                                let mut all_truly_cheap = !is_ordinary_regular;
                                let mut differing_args = 0u64;
                                let mut untracked_difference = false;
                                let mut any_nat_rec_diff = false;
                                let is_abbrev = is_abbrev_def(env, tc.decl_cutoff, n1);
                                let diff_mark = a2_end;

                                for i in 0..a1_len {
                                    if use_used_mask
                                        && i < tracked
                                        && ((meta.used_args >> i) & 1) == 0
                                    {
                                        continue;
                                    }
                                    let a1 = tc.scratch.val_buf[v_mark + i];
                                    let a2 = tc.scratch.val_buf[a1_end + i];
                                    if a1 == a2 {
                                        continue;
                                    }
                                    let key = if a1.0 <= a2.0 {
                                        (a1.0, a2.0)
                                    } else {
                                        (a2.0, a1.0)
                                    };
                                    if ds.val_defeq_cache.get(&key) == Some(&true) {
                                        continue;
                                    }
                                    all_quick_eq = false;
                                    if i < 64 {
                                        differing_args |= 1u64 << i;
                                    } else {
                                        untracked_difference = true;
                                    }
                                    tc.scratch.val_buf.push(a1);
                                    tc.scratch.val_buf.push(a2);
                                    if all_truly_cheap {
                                        let c1 = is_val_cheap_or_ctor_proj(env, tc, a1);
                                        let c2 = c1 && is_val_cheap_or_ctor_proj(env, tc, a2);
                                        if !c2 {
                                            all_truly_cheap = false;
                                        }
                                    }
                                    if is_abbrev
                                        && !any_nat_rec_diff
                                        && is_val_nat_rec_app(env, tc, a1)
                                        && is_val_nat_rec_app(env, tc, a2)
                                    {
                                        any_nat_rec_diff = true;
                                    }
                                }

                                if all_quick_eq {
                                    tc.scratch.val_buf.truncate(v_mark);
                                    state = DefEqValState::Return(true);
                                    continue;
                                }
                                let allow_shortcut = is_ordinary_regular
                                    || all_truly_cheap
                                    || should_try_args_before_unfold(env, tc.decl_cutoff, n1)
                                    || env.well_known.nat_bin_op(n1).is_some()
                                    || any_nat_rec_diff
                                    || (!untracked_difference
                                        && matches!(
                                            env.arena.get_decl(did),
                                            Decl::Definition {
                                                hints: ReducibilityHints::Regular(_),
                                                ..
                                            }
                                        )
                                        && differing_args
                                            & !elim_wrapper_used_mask_val(
                                                env,
                                                tc,
                                                did,
                                                &tc.scratch.val_buf[v_mark..a1_end],
                                            )
                                            == 0);
                                let diff_end = tc.scratch.val_buf.len();
                                if allow_shortcut && diff_end > diff_mark {
                                    let pairs = build_val_interleaved_pairs_cheap_first_into(
                                        tc, env, None, diff_mark, diff_end,
                                    );
                                    tc.scratch.val_buf.truncate(v_mark);
                                    let first = tc.scratch.defeq_val_pair_buf[pairs.start as usize];
                                    ds.stack.push(DefEqValFrame::DefShortcutArgs {
                                        cur1,
                                        cur2,
                                        pairs,
                                        idx: 1,
                                    });
                                    state = DefEqValState::CheckPair {
                                        v1: first.0,
                                        v2: first.1,
                                    };
                                    continue;
                                }
                            }
                        }
                        tc.scratch.val_buf.truncate(v_mark);
                    }

                    _ => {}
                }

                state = DefEqValState::ContinueLazyDelta { cur1, cur2 };
            }

            DefEqValState::ContinueLazyDelta { mut cur1, mut cur2 } => {
                let p1 = delta_priority_val(env, tc, cur1);
                let p2 = delta_priority_val(env, tc, cur2);
                match (p1, p2) {
                    (None, None) => {
                        let mut changed = false;

                        if matches!(*tc.nbe.get_val(cur1), NbeVal::NeutralProj { .. }) {
                            if let Some(n1) =
                                step_proj_val_with_roots(env, tc, cur1, cur2, collector, ds)?
                            {
                                cur1 = n1;
                                changed = true;
                            }
                        }

                        if matches!(*tc.nbe.get_val(cur2), NbeVal::NeutralProj { .. }) {
                            if let Some(n2) =
                                step_proj_val_with_roots(env, tc, cur2, cur1, collector, ds)?
                            {
                                cur2 = n2;
                                changed = true;
                            }
                        }

                        if changed {
                            state = DefEqValState::Step6Loop {
                                cur1,
                                cur2,
                                first_iter: false,
                            };
                        } else {
                            state = DefEqValState::PostDelta { cur1, cur2 };
                        }
                    }
                    (Some(_), None) => {
                        if is_val_ground_value(env, tc, cur2) {
                            let w1 = eval_val_with_roots(
                                env,
                                tc,
                                cur1,
                                cur2,
                                DeltaMode::Full,
                                collector,
                                ds,
                            )?;
                            if w1 == cur1 {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                            } else {
                                state = DefEqValState::Step6Loop {
                                    cur1: w1,
                                    cur2,
                                    first_iter: false,
                                };
                            }
                        } else if proj_val_head_should_reduce_before_delta(env, tc, cur2, cur1) {
                            if let Some(next2) =
                                step_proj_val_with_roots(env, tc, cur2, cur1, collector, ds)?
                            {
                                state = DefEqValState::Step6Loop {
                                    cur1,
                                    cur2: next2,
                                    first_iter: false,
                                };
                                continue;
                            }
                            let Some(next1) =
                                step_delta_or_native_nat_val(env, tc, cur1, cur2, collector, ds)?
                            else {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqValState::Step6Loop {
                                cur1: next1,
                                cur2,
                                first_iter: false,
                            };
                        } else {
                            let Some(next1) =
                                step_delta_or_native_nat_val(env, tc, cur1, cur2, collector, ds)?
                            else {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqValState::Step6Loop {
                                cur1: next1,
                                cur2,
                                first_iter: false,
                            };
                        }
                    }
                    (None, Some(_)) => {
                        if is_val_ground_value(env, tc, cur1) {
                            let w2 = eval_val_with_roots(
                                env,
                                tc,
                                cur2,
                                cur1,
                                DeltaMode::Full,
                                collector,
                                ds,
                            )?;
                            if w2 == cur2 {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                            } else {
                                state = DefEqValState::Step6Loop {
                                    cur1,
                                    cur2: w2,
                                    first_iter: false,
                                };
                            }
                        } else if proj_val_head_should_reduce_before_delta(env, tc, cur1, cur2) {
                            if let Some(next1) =
                                step_proj_val_with_roots(env, tc, cur1, cur2, collector, ds)?
                            {
                                state = DefEqValState::Step6Loop {
                                    cur1: next1,
                                    cur2,
                                    first_iter: false,
                                };
                                continue;
                            }
                            let Some(next2) =
                                step_delta_or_native_nat_val(env, tc, cur2, cur1, collector, ds)?
                            else {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqValState::Step6Loop {
                                cur1,
                                cur2: next2,
                                first_iter: false,
                            };
                        } else {
                            let Some(next2) =
                                step_delta_or_native_nat_val(env, tc, cur2, cur1, collector, ds)?
                            else {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqValState::Step6Loop {
                                cur1,
                                cur2: next2,
                                first_iter: false,
                            };
                        }
                    }
                    (Some(prio1), Some(prio2)) => {
                        if prio1 > prio2 {
                            let Some(next1) =
                                step_delta_or_native_nat_val(env, tc, cur1, cur2, collector, ds)?
                            else {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqValState::Step6Loop {
                                cur1: next1,
                                cur2,
                                first_iter: false,
                            };
                        } else if prio2 > prio1 {
                            let Some(next2) =
                                step_delta_or_native_nat_val(env, tc, cur2, cur1, collector, ds)?
                            else {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqValState::Step6Loop {
                                cur1,
                                cur2: next2,
                                first_iter: false,
                            };
                        } else {
                            let same_const = matches!(
                                (*tc.nbe.get_val(cur1), *tc.nbe.get_val(cur2)),
                                (
                                    NbeVal::ConstLazy { name: n1, .. },
                                    NbeVal::ConstLazy { name: n2, .. }
                                ) if n1 == n2
                            );
                            if let Some(w1) = try_eval_native_nat_val_before_unfold(
                                env, tc, cur1, cur2, collector, ds,
                            )? {
                                let next_cur2 = if same_const {
                                    try_eval_native_nat_val_before_unfold(
                                        env, tc, cur2, w1, collector, ds,
                                    )?
                                    .unwrap_or(cur2)
                                } else {
                                    cur2
                                };
                                state = DefEqValState::Step6Loop {
                                    cur1: w1,
                                    cur2: next_cur2,
                                    first_iter: false,
                                };
                                continue;
                            }
                            let Some(next1) =
                                unfold_val_with_roots(env, tc, cur1, cur2, collector, ds)?
                            else {
                                state = DefEqValState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            let mut next_cur2 = cur2;
                            if same_const {
                                if let Some(next2) = step_delta_or_native_nat_val(
                                    env, tc, cur2, next1, collector, ds,
                                )? {
                                    next_cur2 = next2;
                                } else {
                                    next_cur2 = cur2;
                                }
                            }
                            state = DefEqValState::Step6Loop {
                                cur1: next1,
                                cur2: next_cur2,
                                first_iter: false,
                            };
                        }
                    }
                }
            }

            DefEqValState::ForallValLoop {
                mut e1,
                mut env1,
                mut env1_len,
                ls1,
                mut e2,
                mut env2,
                mut env2_len,
                ls2,
                saved_len,
            } => loop {
                e1 = tc.pool.strip_mdata(e1);
                e2 = tc.pool.strip_mdata(e2);
                if e1 == e2 && envs_agree_on_loose_bvars(tc, e1, env1, ls1, env2, ls2, ds) {
                    tc.local_ctx.pop_to(saved_len);
                    state = DefEqValState::Return(true);
                    break;
                }
                let (Some(h1), Some(h2)) = (tc.pool.get_expr(e1), tc.pool.get_expr(e2)) else {
                    return Err(KernelError::new("INVALID_EXPR", "ForallE out of bounds"));
                };
                if h1.tag != ExprTag::ForallE || h2.tag != ExprTag::ForallE {
                    let v1 = whnf::intern_thunk_with_env(env, tc, e1, env1, env1_len, ls1)?;
                    let v2 = whnf::intern_thunk_with_env(env, tc, e2, env2, env2_len, ls2)?;
                    ds.stack.push(DefEqValFrame::RestoreCtx { saved_len });
                    state = DefEqValState::CheckPair { v1, v2 };
                    break;
                }
                let dom1_raw = ExprId(h1.a);
                let dom2_raw = ExprId(h2.a);
                let d1_val = whnf::intern_thunk_with_env(env, tc, dom1_raw, env1, env1_len, ls1)?;
                let d2_val = whnf::intern_thunk_with_env(env, tc, dom2_raw, env2, env2_len, ls2)?;
                let info = tc
                    .pool
                    .get_binder(e1)
                    .unwrap_or(ColdBinder {
                        name: NameId::ANONYMOUS,
                        info: BinderInfo::Default,
                    })
                    .info;
                if d1_val == d2_val || same_expr_closure_envs_already_eq(tc, d1_val, d2_val, ds) {
                    let d1_expr = materialize_dom_expr(env, tc, dom1_raw, env1, ls1, d1_val)?;
                    let fv = tc.local_ctx.push_local(d1_expr, info);
                    let fv_val = whnf::intern_val(
                        tc,
                        NbeVal::NeutralFVar {
                            fvar: fv,
                            spine: EMPTY_SPINE,
                        },
                    );
                    env1_len += 1;
                    env1 = whnf::intern_env(tc, fv_val, env1, env1_len);
                    env2_len += 1;
                    env2 = whnf::intern_env(tc, fv_val, env2, env2_len);
                    e1 = ExprId(h1.b);
                    e2 = ExprId(h2.b);
                } else {
                    ds.stack.push(DefEqValFrame::ForallDomVal {
                        b1: ExprId(h1.b),
                        env1,
                        env1_len,
                        ls1,
                        b2: ExprId(h2.b),
                        env2,
                        env2_len,
                        ls2,
                        info,
                        dom1_raw,
                        dom1_val: d1_val,
                        saved_len,
                    });
                    state = DefEqValState::CheckPair {
                        v1: d1_val,
                        v2: d2_val,
                    };
                    break;
                }
            },

            DefEqValState::LamValLoop {
                mut e1,
                mut env1,
                mut env1_len,
                ls1,
                mut e2,
                mut env2,
                mut env2_len,
                ls2,
                saved_len,
            } => loop {
                e1 = tc.pool.strip_mdata(e1);
                e2 = tc.pool.strip_mdata(e2);
                if e1 == e2 && envs_agree_on_loose_bvars(tc, e1, env1, ls1, env2, ls2, ds) {
                    tc.local_ctx.pop_to(saved_len);
                    state = DefEqValState::Return(true);
                    break;
                }
                let (Some(h1), Some(h2)) = (tc.pool.get_expr(e1), tc.pool.get_expr(e2)) else {
                    return Err(KernelError::new("INVALID_EXPR", "Lam out of bounds"));
                };
                if h1.tag != ExprTag::Lam || h2.tag != ExprTag::Lam {
                    let v1 = whnf::intern_thunk_with_env(env, tc, e1, env1, env1_len, ls1)?;
                    let v2 = whnf::intern_thunk_with_env(env, tc, e2, env2, env2_len, ls2)?;
                    ds.stack.push(DefEqValFrame::RestoreCtx { saved_len });
                    state = DefEqValState::CheckPair { v1, v2 };
                    break;
                }
                let dom1_raw = ExprId(h1.a);
                let dom2_raw = ExprId(h2.a);
                let d1_val = whnf::intern_thunk_with_env(env, tc, dom1_raw, env1, env1_len, ls1)?;
                let d2_val = whnf::intern_thunk_with_env(env, tc, dom2_raw, env2, env2_len, ls2)?;
                let info = tc
                    .pool
                    .get_binder(e1)
                    .unwrap_or(ColdBinder {
                        name: NameId::ANONYMOUS,
                        info: BinderInfo::Default,
                    })
                    .info;
                if d1_val == d2_val || same_expr_closure_envs_already_eq(tc, d1_val, d2_val, ds) {
                    let d1_expr = materialize_dom_expr(env, tc, dom1_raw, env1, ls1, d1_val)?;
                    let fv = tc.local_ctx.push_local(d1_expr, info);
                    let fv_val = whnf::intern_val(
                        tc,
                        NbeVal::NeutralFVar {
                            fvar: fv,
                            spine: EMPTY_SPINE,
                        },
                    );
                    env1_len += 1;
                    env1 = whnf::intern_env(tc, fv_val, env1, env1_len);
                    env2_len += 1;
                    env2 = whnf::intern_env(tc, fv_val, env2, env2_len);
                    e1 = ExprId(h1.b);
                    e2 = ExprId(h2.b);
                } else {
                    ds.stack.push(DefEqValFrame::LamDomVal {
                        b1: ExprId(h1.b),
                        env1,
                        env1_len,
                        ls1,
                        b2: ExprId(h2.b),
                        env2,
                        env2_len,
                        ls2,
                        info,
                        dom1_raw,
                        dom1_val: d1_val,
                        saved_len,
                    });
                    state = DefEqValState::CheckPair {
                        v1: d1_val,
                        v2: d2_val,
                    };
                    break;
                }
            },

            DefEqValState::PostDelta { cur1, cur2 } => {
                if let Some(next_state) = try_structural_fast_paths_val(env, tc, cur1, cur2, ds)? {
                    state = next_state;
                    continue;
                }

                let v1_copy = *tc.nbe.get_val(cur1);
                let v2_copy = *tc.nbe.get_val(cur2);

                if let (
                    NbeVal::Lam {
                        expr: e1,
                        env: env1,
                        lsubst: ls1,
                        ..
                    },
                    NbeVal::Lam {
                        expr: e2,
                        env: env2,
                        lsubst: ls2,
                        ..
                    },
                ) = (v1_copy, v2_copy)
                {
                    let env1_len = whnf::compute_env_len(tc, env1);
                    let env2_len = whnf::compute_env_len(tc, env2);
                    state = DefEqValState::LamValLoop {
                        e1,
                        env1,
                        env1_len,
                        ls1,
                        e2,
                        env2,
                        env2_len,
                        ls2,
                        saved_len: tc.local_ctx.len(),
                    };
                    continue;
                }

                // `LitNat` vs `Nat.zero` / `Nat.succ _`.
                let is_nat1 = matches!(v1_copy, NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_));
                let is_nat2 = matches!(v2_copy, NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_));
                if is_nat1 && !is_nat2 {
                    if let Some(next_state) = try_lit_nat_val_vs_val(env, tc, v1_copy, cur2) {
                        state = next_state;
                        continue;
                    }
                } else if is_nat2 && !is_nat1 {
                    if let Some(next_state) = try_lit_nat_val_vs_val(env, tc, v2_copy, cur1) {
                        state = next_state;
                        continue;
                    }
                }

                // `LitStr` vs non-`LitStr`.
                if let (NbeVal::LitStr(s1), _) = (v1_copy, v2_copy) {
                    if !matches!(v2_copy, NbeVal::LitStr(_)) {
                        if let Some(exp1) = whnf::expand_lit_str(env, tc, s1) {
                            let exp1_val = whnf::intern_expr_to_val(env, tc, exp1)?;
                            state = DefEqValState::CheckPair {
                                v1: exp1_val,
                                v2: cur2,
                            };
                            continue;
                        }
                    }
                } else if let NbeVal::LitStr(s2) = v2_copy {
                    if let Some(exp2) = whnf::expand_lit_str(env, tc, s2) {
                        let exp2_val = whnf::intern_expr_to_val(env, tc, exp2)?;
                        state = DefEqValState::CheckPair {
                            v1: cur1,
                            v2: exp2_val,
                        };
                        continue;
                    }
                }

                // `Lam`-Eta (always `whnf(infer_type(other)?)` before Eta!).
                if matches!(v1_copy, NbeVal::Lam { .. }) && !matches!(v2_copy, NbeVal::Lam { .. }) {
                    state = enter_lam_eta_val(env, tc, v1_copy, cur2, &mut ds.stack)?;
                    continue;
                }
                if matches!(v2_copy, NbeVal::Lam { .. }) && !matches!(v1_copy, NbeVal::Lam { .. }) {
                    state = enter_lam_eta_val(env, tc, v2_copy, cur1, &mut ds.stack)?;
                    continue;
                }

                // Structure-Eta (gated on `ind_meta.structure_eta.can_apply_at_runtime(is_prop(whnf_ty)?)`).
                if let Some(next_state) =
                    enter_structure_eta_val(env, tc, cur1, cur2, &mut ds.stack)?
                {
                    state = next_state;
                    continue;
                }

                // Stuck neutral heads (`NeutralFVar`, `NeutralBVar`, `NeutralProj`, `ConstLazy`).
                match (v1_copy, v2_copy) {
                    (
                        NbeVal::NeutralFVar {
                            fvar: f1,
                            spine: sp1,
                        },
                        NbeVal::NeutralFVar {
                            fvar: f2,
                            spine: sp2,
                        },
                    ) if f1 == f2 => {
                        let v_mark = tc.scratch.val_buf.len();
                        let a1_len = unwrap_val_spine_into(tc, sp1);
                        let a1_end = tc.scratch.val_buf.len();
                        let a2_len = unwrap_val_spine_into(tc, sp2);
                        let a2_end = tc.scratch.val_buf.len();
                        if a1_len != a2_len {
                            tc.scratch.val_buf.truncate(v_mark);
                            state = DefEqValState::Return(false);
                        } else {
                            let pairs = build_val_pairs_with_prefix_cheap_first_into(
                                tc, env, None, v_mark, a1_end, a1_end, a2_end,
                            );
                            tc.scratch.val_buf.truncate(v_mark);
                            state = enter_val_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_val_pair_buf,
                                &mut ds.stack,
                            );
                        }
                    }
                    (
                        NbeVal::NeutralBVar {
                            idx: i1,
                            spine: sp1,
                        },
                        NbeVal::NeutralBVar {
                            idx: i2,
                            spine: sp2,
                        },
                    ) if i1 == i2 => {
                        let v_mark = tc.scratch.val_buf.len();
                        let a1_len = unwrap_val_spine_into(tc, sp1);
                        let a1_end = tc.scratch.val_buf.len();
                        let a2_len = unwrap_val_spine_into(tc, sp2);
                        let a2_end = tc.scratch.val_buf.len();
                        if a1_len != a2_len {
                            tc.scratch.val_buf.truncate(v_mark);
                            state = DefEqValState::Return(false);
                        } else {
                            let pairs = build_val_pairs_with_prefix_cheap_first_into(
                                tc, env, None, v_mark, a1_end, a1_end, a2_end,
                            );
                            tc.scratch.val_buf.truncate(v_mark);
                            state = enter_val_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_val_pair_buf,
                                &mut ds.stack,
                            );
                        }
                    }
                    (
                        NbeVal::NeutralProj {
                            struct_name: s1,
                            field_idx: f1,
                            struct_val: sv1,
                            spine: sp1,
                        },
                        NbeVal::NeutralProj {
                            struct_name: s2,
                            field_idx: f2,
                            struct_val: sv2,
                            spine: sp2,
                        },
                    ) if s1 == s2 && f1 == f2 => {
                        let v_mark = tc.scratch.val_buf.len();
                        let a1_len = unwrap_val_spine_into(tc, sp1);
                        let a1_end = tc.scratch.val_buf.len();
                        let a2_len = unwrap_val_spine_into(tc, sp2);
                        let a2_end = tc.scratch.val_buf.len();
                        if a1_len != a2_len {
                            tc.scratch.val_buf.truncate(v_mark);
                            state = DefEqValState::Return(false);
                        } else {
                            let pairs = build_val_pairs_with_prefix_cheap_first_into(
                                tc, env, None, v_mark, a1_end, a1_end, a2_end,
                            );
                            tc.scratch.val_buf.truncate(v_mark);
                            if sv1 == sv2 {
                                state = enter_val_and_list_buf(
                                    pairs,
                                    &mut tc.scratch.defeq_val_pair_buf,
                                    &mut ds.stack,
                                );
                            } else if pairs.len == 0 {
                                state = DefEqValState::CheckPair { v1: sv1, v2: sv2 };
                            } else {
                                ds.stack.push(DefEqValFrame::ProjArgsThen { pairs });
                                state = DefEqValState::CheckPair { v1: sv1, v2: sv2 };
                            }
                        }
                    }
                    (
                        NbeVal::ConstLazy {
                            name: n1,
                            levels: ls1,
                            spine: sp1,
                        },
                        NbeVal::ConstLazy {
                            name: n2,
                            levels: ls2,
                            spine: sp2,
                        },
                    ) if n1 == n2 => {
                        let v_mark = tc.scratch.val_buf.len();
                        let a1_len = unwrap_val_spine_into(tc, sp1);
                        let a1_end = tc.scratch.val_buf.len();
                        let a2_len = unwrap_val_spine_into(tc, sp2);
                        let a2_end = tc.scratch.val_buf.len();
                        if a1_len != a2_len
                            || !whnf::level_slices_equiv(
                                &mut tc.pool,
                                &tc.scratch.nbe_levels,
                                ls1,
                                ls2,
                            )
                        {
                            tc.scratch.val_buf.truncate(v_mark);
                            state = DefEqValState::Return(false);
                        } else {
                            let pairs = build_val_pairs_with_prefix_cheap_first_into(
                                tc, env, None, v_mark, a1_end, a1_end, a2_end,
                            );
                            tc.scratch.val_buf.truncate(v_mark);
                            state = enter_val_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_val_pair_buf,
                                &mut ds.stack,
                            );
                        }
                    }
                    _ => {
                        state = DefEqValState::Return(false);
                    }
                }
            }

            DefEqValState::Return(res) => {
                let Some(frame) = ds.stack.pop() else {
                    return Ok(res);
                };
                match frame {
                    DefEqValFrame::CacheResult {
                        cache_key,
                        expr_key,
                        epoch,
                    } => {
                        if epoch == ds.gc_epoch {
                            ds.val_defeq_cache.insert(cache_key, res);
                        }
                        if let Some(ekey) = expr_key {
                            tc.scratch.defeq_cache.insert(ekey, res);
                            if res && tc.temp_inds.is_empty() {
                                if let Some(sc) = env.session_cache {
                                    if let (Some(c1), Some(c2)) = (
                                        closed_no_level_param(env.arena, ExprId(ekey.0)),
                                        closed_no_level_param(env.arena, ExprId(ekey.1)),
                                    ) {
                                        sc.insert_defeq_true(c1, c2, tc.current_decl_id);
                                    }
                                }
                            }
                        }
                        state = DefEqValState::Return(res);
                    }
                    DefEqValFrame::RestoreCtx { saved_len } => {
                        tc.local_ctx.pop_to(saved_len);
                        state = DefEqValState::Return(res);
                    }
                    DefEqValFrame::AndList { pairs, idx } => {
                        if !res {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::Return(false);
                        } else if idx + 1 >= pairs.len as usize {
                            let last = tc.scratch.defeq_val_pair_buf[pairs.start as usize + idx];
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::CheckPair {
                                v1: last.0,
                                v2: last.1,
                            };
                        } else {
                            let next = tc.scratch.defeq_val_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqValFrame::AndList {
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqValState::CheckPair {
                                v1: next.0,
                                v2: next.1,
                            };
                        }
                    }
                    DefEqValFrame::DefShortcutArgs {
                        cur1,
                        cur2,
                        pairs,
                        idx,
                    } => {
                        if !res {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::ContinueLazyDelta { cur1, cur2 };
                        } else if idx >= pairs.len as usize {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::Return(true);
                        } else {
                            let next = tc.scratch.defeq_val_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqValFrame::DefShortcutArgs {
                                cur1,
                                cur2,
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqValState::CheckPair {
                                v1: next.0,
                                v2: next.1,
                            };
                        }
                    }
                    DefEqValFrame::ProjShortcutArgs {
                        cur1,
                        cur2,
                        pairs,
                        idx,
                    } => {
                        if !res {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::ContinueLazyDelta { cur1, cur2 };
                        } else if idx >= pairs.len as usize {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::Return(true);
                        } else {
                            let next = tc.scratch.defeq_val_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqValFrame::ProjShortcutArgs {
                                cur1,
                                cur2,
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqValState::CheckPair {
                                v1: next.0,
                                v2: next.1,
                            };
                        }
                    }
                    DefEqValFrame::FVarShortcutArgs {
                        cur1,
                        cur2,
                        pairs,
                        idx,
                    } => {
                        if !res {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            if let Some(next_state) =
                                enter_structure_eta_val(env, tc, cur1, cur2, &mut ds.stack)?
                            {
                                state = next_state;
                            } else {
                                state = DefEqValState::Return(false);
                            }
                        } else if idx >= pairs.len as usize {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::Return(true);
                        } else {
                            let next = tc.scratch.defeq_val_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqValFrame::FVarShortcutArgs {
                                cur1,
                                cur2,
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqValState::CheckPair {
                                v1: next.0,
                                v2: next.1,
                            };
                        }
                    }
                    DefEqValFrame::RecShortcutArgs { t1, t2, pairs, idx } => {
                        if !res {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::CheckPairWhnfCore { v1: t1, v2: t2 };
                        } else if idx >= pairs.len as usize {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::Return(true);
                        } else {
                            let next = tc.scratch.defeq_val_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqValFrame::RecShortcutArgs {
                                t1,
                                t2,
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqValState::CheckPair {
                                v1: next.0,
                                v2: next.1,
                            };
                        }
                    }
                    DefEqValFrame::ClosureEnvShortcut {
                        cur1,
                        cur2,
                        pairs,
                        idx,
                    } => {
                        if !res {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = match (*tc.nbe.get_val(cur1), *tc.nbe.get_val(cur2)) {
                                (
                                    NbeVal::Lam {
                                        expr: e1,
                                        env: env1,
                                        lsubst: ls1,
                                        ..
                                    },
                                    NbeVal::Lam {
                                        expr: e2,
                                        env: env2,
                                        lsubst: ls2,
                                        ..
                                    },
                                ) => {
                                    let env1_len = whnf::compute_env_len(tc, env1);
                                    let env2_len = whnf::compute_env_len(tc, env2);
                                    DefEqValState::LamValLoop {
                                        e1,
                                        env1,
                                        env1_len,
                                        ls1,
                                        e2,
                                        env2,
                                        env2_len,
                                        ls2,
                                        saved_len: tc.local_ctx.len(),
                                    }
                                }
                                (
                                    NbeVal::Pi {
                                        expr: e1,
                                        env: env1,
                                        lsubst: ls1,
                                    },
                                    NbeVal::Pi {
                                        expr: e2,
                                        env: env2,
                                        lsubst: ls2,
                                    },
                                ) => {
                                    let env1_len = whnf::compute_env_len(tc, env1);
                                    let env2_len = whnf::compute_env_len(tc, env2);
                                    DefEqValState::ForallValLoop {
                                        e1,
                                        env1,
                                        env1_len,
                                        ls1,
                                        e2,
                                        env2,
                                        env2_len,
                                        ls2,
                                        saved_len: tc.local_ctx.len(),
                                    }
                                }
                                _ => DefEqValState::Return(false),
                            };
                        } else if idx >= pairs.len as usize {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::Return(true);
                        } else {
                            let next = tc.scratch.defeq_val_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqValFrame::ClosureEnvShortcut {
                                cur1,
                                cur2,
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqValState::CheckPair {
                                v1: next.0,
                                v2: next.1,
                            };
                        }
                    }
                    DefEqValFrame::ForallDomVal {
                        b1,
                        env1,
                        env1_len,
                        ls1,
                        b2,
                        env2,
                        env2_len,
                        ls2,
                        info,
                        dom1_raw,
                        dom1_val,
                        saved_len,
                    } => {
                        if !res {
                            tc.local_ctx.pop_to(saved_len);
                            state = DefEqValState::Return(false);
                        } else {
                            let d1_expr =
                                materialize_dom_expr(env, tc, dom1_raw, env1, ls1, dom1_val)?;
                            let fv = tc.local_ctx.push_local(d1_expr, info);
                            let fv_val = whnf::intern_val(
                                tc,
                                NbeVal::NeutralFVar {
                                    fvar: fv,
                                    spine: EMPTY_SPINE,
                                },
                            );
                            let next_env1 = whnf::intern_env(tc, fv_val, env1, env1_len + 1);
                            let next_env2 = whnf::intern_env(tc, fv_val, env2, env2_len + 1);
                            state = DefEqValState::ForallValLoop {
                                e1: b1,
                                env1: next_env1,
                                env1_len: env1_len + 1,
                                ls1,
                                e2: b2,
                                env2: next_env2,
                                env2_len: env2_len + 1,
                                ls2,
                                saved_len,
                            };
                        }
                    }
                    DefEqValFrame::LamDomVal {
                        b1,
                        env1,
                        env1_len,
                        ls1,
                        b2,
                        env2,
                        env2_len,
                        ls2,
                        info,
                        dom1_raw,
                        dom1_val,
                        saved_len,
                    } => {
                        if !res {
                            tc.local_ctx.pop_to(saved_len);
                            state = DefEqValState::Return(false);
                        } else {
                            let d1_expr =
                                materialize_dom_expr(env, tc, dom1_raw, env1, ls1, dom1_val)?;
                            let fv = tc.local_ctx.push_local(d1_expr, info);
                            let fv_val = whnf::intern_val(
                                tc,
                                NbeVal::NeutralFVar {
                                    fvar: fv,
                                    spine: EMPTY_SPINE,
                                },
                            );
                            let next_env1 = whnf::intern_env(tc, fv_val, env1, env1_len + 1);
                            let next_env2 = whnf::intern_env(tc, fv_val, env2, env2_len + 1);
                            state = DefEqValState::LamValLoop {
                                e1: b1,
                                env1: next_env1,
                                env1_len: env1_len + 1,
                                ls1,
                                e2: b2,
                                env2: next_env2,
                                env2_len: env2_len + 1,
                                ls2,
                                saved_len,
                            };
                        }
                    }
                    DefEqValFrame::LamEtaDomVal {
                        dom1_raw,
                        dom1_val,
                        body1,
                        env1,
                        env1_len,
                        ls1,
                        info1,
                        other_val,
                    } => {
                        if !res {
                            state = DefEqValState::Return(false);
                        } else {
                            let d1_expr =
                                materialize_dom_expr(env, tc, dom1_raw, env1, ls1, dom1_val)?;
                            let saved_len = tc.local_ctx.len();
                            let fv = tc.local_ctx.push_local(d1_expr, info1);
                            let fv_val = whnf::intern_val(
                                tc,
                                NbeVal::NeutralFVar {
                                    fvar: fv,
                                    spine: EMPTY_SPINE,
                                },
                            );
                            let next_env = whnf::intern_env(tc, fv_val, env1, env1_len + 1);
                            let lhs = match whnf::intern_thunk_with_env(
                                env,
                                tc,
                                body1,
                                next_env,
                                env1_len + 1,
                                ls1,
                            ) {
                                Ok(v) => v,
                                Err(e) => {
                                    tc.local_ctx.pop_to(saved_len);
                                    return Err(e);
                                }
                            };
                            let rhs = match whnf::apply_val_to_arg_intern(tc, other_val, fv_val) {
                                Some(v) => v,
                                None => {
                                    let other_e =
                                        match whnf::readback_val_public(env, tc, other_val) {
                                            Ok(e) => e,
                                            Err(e) => {
                                                tc.local_ctx.pop_to(saved_len);
                                                return Err(e);
                                            }
                                        };
                                    let fv_e = tc.pool.mk_fvar(fv);
                                    let app = tc.pool.mk_app(other_e, fv_e);
                                    match whnf::intern_expr_to_val(env, tc, app) {
                                        Ok(v) => v,
                                        Err(e) => {
                                            tc.local_ctx.pop_to(saved_len);
                                            return Err(e);
                                        }
                                    }
                                }
                            };
                            ds.stack.push(DefEqValFrame::RestoreCtx { saved_len });
                            state = DefEqValState::CheckPair { v1: lhs, v2: rhs };
                        }
                    }
                    DefEqValFrame::StructEtaType { pairs } => {
                        if !res {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::Return(false);
                        } else {
                            state = enter_val_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_val_pair_buf,
                                &mut ds.stack,
                            );
                        }
                    }
                    DefEqValFrame::ProjArgsThen { pairs } => {
                        if !res {
                            pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, pairs);
                            state = DefEqValState::Return(false);
                        } else {
                            state = enter_val_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_val_pair_buf,
                                &mut ds.stack,
                            );
                        }
                    }
                }
            }
        }
    }
}

const MAX_CLOSURE_ENV_SHORTCUT_PAIRS: usize = 16;

#[inline]
fn level_substs_equiv(
    pool: &mut ExprPool<'_>,
    store: &whnf::NbeLevelStore,
    ls1: LevelSubstId,
    ls2: LevelSubstId,
) -> bool {
    if ls1 == ls2 {
        return true;
    }
    let (lp1, la1) = store.get_subst(ls1);
    let (lp2, la2) = store.get_subst(ls2);
    if lp1 != lp2 {
        let p1 = store.get_levels(lp1);
        let p2 = store.get_levels(lp2);
        if p1.as_slice() != p2.as_slice() {
            return false;
        }
    }
    whnf::level_slices_equiv(pool, store, la1, la2)
}

#[inline]
fn envs_agree_on_loose_bvars(
    tc: &TcState<'_>,
    expr: ExprId,
    env1: EnvId,
    ls1: LevelSubstId,
    env2: EnvId,
    ls2: LevelSubstId,
    ds: &DefEqValScratch,
) -> bool {
    let Some(hot) = tc.pool.get_expr(expr) else {
        return false;
    };
    if ls1 != ls2 && (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0 {
        return false;
    }
    if env1 == env2 {
        return true;
    }
    let lbr = hot.loose_bvar_range;
    if lbr == u16::MAX {
        return false;
    }
    let mut cur1 = env1;
    let mut cur2 = env2;
    for _ in 0..lbr {
        if cur1 == cur2 {
            return true;
        }
        if cur1 == EMPTY_ENV || cur2 == EMPTY_ENV {
            return false;
        }
        let f1 = *tc.nbe.get_env(cur1);
        let f2 = *tc.nbe.get_env(cur2);
        if f1.val != f2.val {
            let key = if f1.val.0 <= f2.val.0 {
                (f1.val.0, f2.val.0)
            } else {
                (f2.val.0, f1.val.0)
            };
            if ds.val_defeq_cache.get(&key) != Some(&true) {
                return false;
            }
        }
        cur1 = f1.prev;
        cur2 = f2.prev;
    }
    true
}

#[inline]
fn same_expr_closure_envs_already_eq(
    tc: &TcState<'_>,
    v1: ValId,
    v2: ValId,
    ds: &DefEqValScratch,
) -> bool {
    match (*tc.nbe.get_val(v1), *tc.nbe.get_val(v2)) {
        (
            NbeVal::Lam {
                expr: e1,
                env: env1,
                lsubst: ls1,
                ..
            },
            NbeVal::Lam {
                expr: e2,
                env: env2,
                lsubst: ls2,
                ..
            },
        )
        | (
            NbeVal::Pi {
                expr: e1,
                env: env1,
                lsubst: ls1,
            },
            NbeVal::Pi {
                expr: e2,
                env: env2,
                lsubst: ls2,
            },
        )
        | (
            NbeVal::Thunk {
                expr: e1,
                env: env1,
                lsubst: ls1,
                ..
            },
            NbeVal::Thunk {
                expr: e2,
                env: env2,
                lsubst: ls2,
                ..
            },
        ) if e1 == e2 => envs_agree_on_loose_bvars(tc, e1, env1, ls1, env2, ls2, ds),
        _ => false,
    }
}

fn try_same_expr_closure_env_shortcut(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    v1: ValId,
    v2: ValId,
    ds: &DefEqValScratch,
) -> Option<PairSliceRef> {
    let (expr, env1, ls1, env2, ls2) = match (*tc.nbe.get_val(v1), *tc.nbe.get_val(v2)) {
        (
            NbeVal::Lam {
                expr: e1,
                env: env1,
                lsubst: ls1,
                ..
            },
            NbeVal::Lam {
                expr: e2,
                env: env2,
                lsubst: ls2,
                ..
            },
        )
        | (
            NbeVal::Pi {
                expr: e1,
                env: env1,
                lsubst: ls1,
            },
            NbeVal::Pi {
                expr: e2,
                env: env2,
                lsubst: ls2,
            },
        )
        | (
            NbeVal::Thunk {
                expr: e1,
                env: env1,
                lsubst: ls1,
                ..
            },
            NbeVal::Thunk {
                expr: e2,
                env: env2,
                lsubst: ls2,
                ..
            },
        ) if e1 == e2 => (e1, env1, ls1, env2, ls2),
        _ => return None,
    };
    let hot = tc.pool.get_expr(expr)?;
    let lbr = hot.loose_bvar_range;
    let has_lparam = (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0;
    if ls1 != ls2
        && has_lparam
        && !level_substs_equiv(&mut tc.pool, &tc.scratch.nbe_levels, ls1, ls2)
    {
        return None;
    }
    if env1 == env2 || lbr == 0 {
        return Some(EMPTY_PAIR_SLICE);
    }
    if lbr == u16::MAX {
        return None;
    }
    let used_mask = whnf::get_expr_used_bvars(tc, expr)?;
    if used_mask == 0 {
        return Some(EMPTY_PAIR_SLICE);
    }
    let v_mark = tc.scratch.val_buf.len();
    let mut cur1 = env1;
    let mut cur2 = env2;
    let mut pair_count = 0usize;
    let mut remaining_mask = used_mask;
    for idx in 0..lbr {
        if cur1 == cur2 || remaining_mask == 0 {
            break;
        }
        if cur1 == EMPTY_ENV || cur2 == EMPTY_ENV {
            tc.scratch.val_buf.truncate(v_mark);
            return None;
        }
        let f1 = *tc.nbe.get_env(cur1);
        let f2 = *tc.nbe.get_env(cur2);
        let is_used = (remaining_mask & 1) != 0;
        remaining_mask >>= 1;
        let _ = idx;
        if is_used && f1.val != f2.val {
            if (f1.val == v1 && f2.val == v2) || (f1.val == v2 && f2.val == v1) {
                tc.scratch.val_buf.truncate(v_mark);
                return None;
            }
            let key = if f1.val.0 <= f2.val.0 {
                (f1.val.0, f2.val.0)
            } else {
                (f2.val.0, f1.val.0)
            };
            match ds.val_defeq_cache.get(&key) {
                Some(&true) => {}
                Some(&false) => {
                    tc.scratch.val_buf.truncate(v_mark);
                    return None;
                }
                None => {
                    let mut dup = false;
                    let mut k = v_mark;
                    while k < tc.scratch.val_buf.len() {
                        let p0 = tc.scratch.val_buf[k];
                        let p1 = tc.scratch.val_buf[k + 1];
                        if (p0 == f1.val && p1 == f2.val) || (p0 == f2.val && p1 == f1.val) {
                            dup = true;
                            break;
                        }
                        k += 2;
                    }
                    if !dup {
                        if pair_count >= MAX_CLOSURE_ENV_SHORTCUT_PAIRS {
                            tc.scratch.val_buf.truncate(v_mark);
                            return None;
                        }
                        tc.scratch.val_buf.push(f1.val);
                        tc.scratch.val_buf.push(f2.val);
                        pair_count += 1;
                    }
                }
            }
        }
        cur1 = f1.prev;
        cur2 = f2.prev;
    }
    let v_end = tc.scratch.val_buf.len();
    let pairs = build_val_interleaved_pairs_cheap_first_into(tc, env, None, v_mark, v_end);
    tc.scratch.val_buf.truncate(v_mark);
    Some(pairs)
}

/// Step 4 structural fast-paths directly on `NbeVal` (`==`, `Sort`, `LitNat`, `LitStr`, `Pi`).
fn try_structural_fast_paths_val(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    v1: ValId,
    v2: ValId,
    ds: &mut DefEqValScratch,
) -> Result<Option<DefEqValState>, KernelError> {
    if v1 == v2 || same_expr_closure_envs_already_eq(tc, v1, v2, ds) {
        return Ok(Some(DefEqValState::Return(true)));
    }
    match (*tc.nbe.get_val(v1), *tc.nbe.get_val(v2)) {
        (NbeVal::Sort(l1), NbeVal::Sort(l2)) => {
            Ok(Some(DefEqValState::Return(tc.pool.levels.is_equiv(l1, l2))))
        }
        (NbeVal::LitNatSmall(a), NbeVal::LitNatSmall(b)) => Ok(Some(DefEqValState::Return(a == b))),
        (NbeVal::LitNatSmall(_), NbeVal::LitNatBig(_))
        | (NbeVal::LitNatBig(_), NbeVal::LitNatSmall(_)) => Ok(Some(DefEqValState::Return(false))),
        (NbeVal::LitNatBig(i1), NbeVal::LitNatBig(i2)) => Ok(Some(DefEqValState::Return(
            i1 == i2 || tc.scratch.big_nats[i1 as usize] == tc.scratch.big_nats[i2 as usize],
        ))),
        (NbeVal::LitStr(e1), NbeVal::LitStr(e2)) => Ok(Some(DefEqValState::Return(
            e1 == e2 || tc.pool.get_str(e1) == tc.pool.get_str(e2),
        ))),
        (
            NbeVal::Pi {
                expr: e1,
                env: env1,
                lsubst: ls1,
            },
            NbeVal::Pi {
                expr: e2,
                env: env2,
                lsubst: ls2,
            },
        ) => {
            if e1 == e2 {
                if let Some(pairs) = try_same_expr_closure_env_shortcut(env, tc, v1, v2, ds) {
                    if pairs.len == 0 {
                        return Ok(Some(DefEqValState::Return(true)));
                    }
                    let first = tc.scratch.defeq_val_pair_buf[pairs.start as usize];
                    ds.stack.push(DefEqValFrame::ClosureEnvShortcut {
                        cur1: v1,
                        cur2: v2,
                        pairs,
                        idx: 1,
                    });
                    return Ok(Some(DefEqValState::CheckPair {
                        v1: first.0,
                        v2: first.1,
                    }));
                }
            }
            let env1_len = whnf::compute_env_len(tc, env1);
            let env2_len = whnf::compute_env_len(tc, env2);
            Ok(Some(DefEqValState::ForallValLoop {
                e1,
                env1,
                env1_len,
                ls1,
                e2,
                env2,
                env2_len,
                ls2,
                saved_len: tc.local_ctx.len(),
            }))
        }
        _ => Ok(None),
    }
}

mod eta;
mod heuristics;
mod prop_fast;
use eta::*;
use heuristics::*;
use prop_fast::*;

#[cfg(test)]
mod tests;

//! Definitional Equality Engine (`is_def_eq`):
//! Proof Irrelevance / Cheap-First Spine / Lazy Delta / Lam-Eta / Structure-Eta / Nat & Str Literals.
//! 100% iterative explicit-stack engine (zero `is_def_eq` OS stack recursion).
//! OWNER: Role 2 (`nbe-defeq`).

use crate::arena::scratch::GenMap;
use crate::kernel::expr_pool::ExprPool;
use crate::kernel::whnf::{self, two_consts_levels_equiv, unwrap_app_spine_into};
use crate::kernel::{infer, ExprStore, KernelEnv, LocalCtx, ReentryGuard, TcState};
use crate::sched::ClosedExprId;
use crate::types::{
    expr_flags, BinderInfo, ColdBinder, Decl, DefinitionSafety, ExprId, ExprTag, FVarId,
    KernelError, LevelId, NameId, QuotKind, ReducibilityHints,
};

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
pub(crate) struct DefEqScratch {
    stack: Vec<DefEqFrame>,
    whnf_core_cache: GenMap<ExprId, ExprId>,
    prop_cache: GenMap<ExprId, bool>,
}

impl DefEqScratch {
    pub(crate) fn new() -> Self {
        Self {
            stack: Vec::with_capacity(64),
            whnf_core_cache: GenMap::with_growable_pow2(1 << 8, 1 << 18),
            prop_cache: GenMap::with_growable_pow2(1 << 6, 1 << 16),
        }
    }

    #[inline]
    pub(crate) fn clear_o1(&mut self) {
        self.stack.clear();
        self.whnf_core_cache.clear_o1();
        self.prop_cache.clear_o1();
    }

    pub(crate) fn shrink_if_bloated(&mut self) {
        if self.stack.capacity() > 16_384 {
            self.stack.clear();
            self.stack.shrink_to(1_024);
        }
        self.whnf_core_cache.shrink_to_if_gt(1 << 14, 1 << 8);
        self.prop_cache.shrink_to_if_gt(1 << 12, 1 << 6);
    }
}

/// Definitional equality check following the exact 8-step order from `SPEC.md §2.4`:
/// 1. Strip `MData`, syntactic `==`
/// 2. Order-independent exact pair cache `(min(a,b), max(a,b))` (Defense #1: NO Union-Find!)
/// 3. `whnf_core` on both sides
/// 4. Structural fast-paths (`==`, `Sort`, `LitNat`, `LitStr`, `ForallE` telescope)
/// 5. Proof Irrelevance BEFORE comparing `Prop` ctor args or `Lam` bodies (Defense #2)
/// 6. Lazy Delta + Same-Head Spine loop (`Lam`, cheap-first `Constructor`, positive-only `Definition`)
/// 7. Post-delta normal-form checks (`LitNat`, `LitStr`, `Lam`-Eta, Structure-Eta, stuck neutrals)
/// 8. Store final `bool` in `tc.scratch.defeq_cache`
pub fn is_def_eq<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    t1: ExprId,
    t2: ExprId,
) -> Result<bool, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "is_def_eq")?;
    let entry_ctx_len = tc.local_ctx.len();
    let res = is_def_eq_iter(env, &mut tc, t1, t2);
    if res.is_err() {
        tc.local_ctx.pop_to(entry_ctx_len);
    }
    res
}

#[derive(Debug)]
enum DefEqFrame {
    CacheResult {
        cache_key: (u32, u32),
    },
    RestoreCtx {
        saved_len: usize,
    },
    AndList {
        pairs: PairSliceRef,
        idx: usize,
    },
    DefShortcutArgs {
        cur1: ExprId,
        cur2: ExprId,
        h1: ExprId,
        h2: ExprId,
        pairs: PairSliceRef,
        idx: usize,
    },
    ProjShortcutArgs {
        cur1: ExprId,
        cur2: ExprId,
        h1: ExprId,
        h2: ExprId,
        pairs: PairSliceRef,
        idx: usize,
    },
    RecShortcutArgs {
        t1: ExprId,
        t2: ExprId,
        pairs: PairSliceRef,
        idx: usize,
    },
    ForallDom {
        b1: ExprId,
        b2: ExprId,
        info: BinderInfo,
        inst_d1: ExprId,
        fvars_fwd: Vec<ExprId>,
        saved_len: usize,
    },
    LamDom {
        b1: ExprId,
        b2: ExprId,
        info: BinderInfo,
        inst_d1: ExprId,
        fvars_fwd: Vec<ExprId>,
        saved_len: usize,
    },
    LamEtaDom {
        dom1: ExprId,
        body1: ExprId,
        info1: BinderInfo,
        other: ExprId,
    },
    StructEtaType {
        pairs: PairSliceRef,
    },
    ProjArgsThen {
        pairs: PairSliceRef,
    },
}

enum DefEqState {
    CheckPair {
        t1: ExprId,
        t2: ExprId,
    },
    CheckPairWhnfCore {
        t1: ExprId,
        t2: ExprId,
    },
    Step6Loop {
        cur1: ExprId,
        cur2: ExprId,
        first_iter: bool,
    },
    ContinueLazyDelta {
        cur1: ExprId,
        cur2: ExprId,
        h1: ExprId,
        h2: ExprId,
    },
    ForallLoop {
        e1: ExprId,
        e2: ExprId,
        fvars_fwd: Vec<ExprId>,
        saved_len: usize,
    },
    LamLoop {
        e1: ExprId,
        e2: ExprId,
        fvars_fwd: Vec<ExprId>,
        saved_len: usize,
    },
    PostDelta {
        cur1: ExprId,
        cur2: ExprId,
    },
    Return(bool),
}

#[inline]
fn pop_pair_slice(pair_buf: &mut Vec<(ExprId, ExprId)>, pairs: PairSliceRef) {
    if pairs.len > 0 {
        debug_assert!(pairs.start as usize <= pair_buf.len());
        pair_buf.truncate(pairs.start as usize);
    }
}

#[inline]
fn enter_and_list_buf(
    pairs: PairSliceRef,
    pair_buf: &mut Vec<(ExprId, ExprId)>,
    stack: &mut Vec<DefEqFrame>,
) -> DefEqState {
    if pairs.len == 0 {
        return DefEqState::Return(true);
    }
    let first = pair_buf[pairs.start as usize];
    if pairs.len == 1 {
        pop_pair_slice(pair_buf, pairs);
        return DefEqState::CheckPair {
            t1: first.0,
            t2: first.1,
        };
    }
    stack.push(DefEqFrame::AndList { pairs, idx: 1 });
    DefEqState::CheckPair {
        t1: first.0,
        t2: first.1,
    }
}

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

fn is_def_eq_iter<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    root1: ExprId,
    root2: ExprId,
) -> Result<bool, KernelError> {
    let t1 = tc.pool.strip_mdata(root1);
    let t2 = tc.pool.strip_mdata(root2);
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

    let pair_mark = tc.scratch.defeq_pair_buf.len();
    let expr_mark = tc.scratch.expr_buf.len();
    let mut ds = tc.scratch.take_defeq_scratch();
    let res = is_def_eq_loop(env, tc, t1, t2, &mut ds);
    for frame in ds.stack.drain(..) {
        match frame {
            DefEqFrame::ForallDom { fvars_fwd, .. } | DefEqFrame::LamDom { fvars_fwd, .. } => {
                tc.scratch.return_expr_vec(fvars_fwd);
            }
            DefEqFrame::CacheResult { .. } | DefEqFrame::RestoreCtx { .. } | DefEqFrame::AndList { .. } | DefEqFrame::DefShortcutArgs { .. } | DefEqFrame::ProjShortcutArgs { .. } | DefEqFrame::RecShortcutArgs { .. } | DefEqFrame::LamEtaDom { .. } | DefEqFrame::StructEtaType { .. } | DefEqFrame::ProjArgsThen { .. } => {}
        }
    }
    tc.scratch.return_defeq_scratch(ds);
    tc.scratch.defeq_pair_buf.truncate(pair_mark);
    tc.scratch.expr_buf.truncate(expr_mark);
    res
}

fn is_def_eq_loop<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    root1: ExprId,
    root2: ExprId,
    ds: &mut DefEqScratch,
) -> Result<bool, KernelError> {
    let mut state = DefEqState::CheckPair {
        t1: root1,
        t2: root2,
    };

    loop {
        match state {
            DefEqState::CheckPair { t1, t2 } => {
                // Step 1: Strip MData, syntactic equality fast-path.
                let t1 = tc.pool.strip_mdata(t1);
                let t2 = tc.pool.strip_mdata(t2);
                if t1 == t2 {
                    state = DefEqState::Return(true);
                    continue;
                }

                // Step 2: Order-independent exact pair cache (Defense #1: ZERO Union-Find).
                let cache_key = if t1.0 <= t2.0 {
                    (t1.0, t2.0)
                } else {
                    (t2.0, t1.0)
                };
                if let Some(&cached) = tc.scratch.defeq_cache.get(&cache_key) {
                    state = DefEqState::Return(cached);
                    continue;
                }
                if let Some(sc) = env.session_cache {
                    if let (Some(c1), Some(c2)) = (
                        closed_no_level_param(env.arena, t1),
                        closed_no_level_param(env.arena, t2),
                    ) {
                        if sc.get_defeq_true(c1, c2, tc.current_decl_id) {
                            tc.scratch.defeq_cache.insert(cache_key, true);
                            state = DefEqState::Return(true);
                            continue;
                        }
                    }
                }
                ds.stack.push(DefEqFrame::CacheResult { cache_key });

                // Step 2.5: Positive-only pre-`whnf_core` structural congruence for same-head `Recursor`
                // applications (`Nat.rec` on huge `LitNat` / symbolic `major` avoids `O(2^K)` unrolling).
                if let Some(pairs) = try_rec_shortcut(env, tc, t1, t2)? {
                    if pairs.len == 0 {
                        state = DefEqState::Return(true);
                    } else {
                        let first = tc.scratch.defeq_pair_buf[pairs.start as usize];
                        ds.stack.push(DefEqFrame::RecShortcutArgs {
                            t1,
                            t2,
                            pairs,
                            idx: 1,
                        });
                        state = DefEqState::CheckPair {
                            t1: first.0,
                            t2: first.1,
                        };
                    }
                    continue;
                }

                state = DefEqState::CheckPairWhnfCore { t1, t2 };
            }

            DefEqState::CheckPairWhnfCore { t1, t2 } => {
                // Step 3: `whnf_core` on both sides (NO head delta).
                let w1_raw = whnf::whnf_core_cached(env, tc, t1, &mut ds.whnf_core_cache)?;
                let w1 = tc.pool.strip_mdata(w1_raw);
                let w2_raw = whnf::whnf_core_cached(env, tc, t2, &mut ds.whnf_core_cache)?;
                let w2 = tc.pool.strip_mdata(w2_raw);

                // Step 4: Safe structural fast-paths (before `infer_type`).
                if let Some(next_state) = try_structural_fast_paths(tc, w1, w2)? {
                    state = next_state;
                    continue;
                }

                // Step 5: Proof Irrelevance (Defense #2 — BEFORE comparing `Prop` ctor args or `Lam` bodies!).
                // Short-circuit `!p1` BEFORE inferring `ty2` or checking `p2`, while strictly preserving
                // Defense #2 `ensure_sort` validation inside `is_prop_cached`!
                let ty1 = if let Some(&c) = tc.scratch.infer_cache.get(&t1.0) {
                    ExprId(c)
                } else if w1 != t1 {
                    if let Some(&c) = tc.scratch.infer_cache.get(&w1.0) {
                        ExprId(c)
                    } else {
                        infer::infer_type(env, tc, w1)?
                    }
                } else {
                    infer::infer_type(env, tc, w1)?
                };
                if is_prop_cached(env, tc, ty1, &mut ds.prop_cache)? {
                    let ty2 = if let Some(&c) = tc.scratch.infer_cache.get(&t2.0) {
                        ExprId(c)
                    } else if w2 != t2 {
                        if let Some(&c) = tc.scratch.infer_cache.get(&w2.0) {
                            ExprId(c)
                        } else {
                            infer::infer_type(env, tc, w2)?
                        }
                    } else {
                        infer::infer_type(env, tc, w2)?
                    };
                    if is_prop_cached(env, tc, ty2, &mut ds.prop_cache)? {
                        state = DefEqState::CheckPair { t1: ty1, t2: ty2 };
                        continue;
                    }
                }

                // Step 6: Lazy Delta + Same-Head Spine Loop.
                state = DefEqState::Step6Loop {
                    cur1: w1,
                    cur2: w2,
                    first_iter: true,
                };
            }

            DefEqState::Step6Loop {
                cur1,
                cur2,
                first_iter,
            } => {
                let cur1 = tc.pool.strip_mdata(cur1);
                let cur2 = tc.pool.strip_mdata(cur2);

                if !first_iter {
                    if let Some(next_state) = try_structural_fast_paths(tc, cur1, cur2)? {
                        state = next_state;
                        continue;
                    }
                }

                // `Lam` vs `Lam` telescope.
                if let (Some(h1), Some(h2)) = (tc.pool.get_expr(cur1), tc.pool.get_expr(cur2)) {
                    if h1.tag == ExprTag::Lam && h2.tag == ExprTag::Lam {
                        state = DefEqState::LamLoop {
                            e1: cur1,
                            e2: cur2,
                            fvars_fwd: tc.scratch.take_expr_vec(),
                            saved_len: tc.local_ctx.len(),
                        };
                        continue;
                    }
                }

                // Same-head spine check using reusable `tc.scratch.expr_buf`.
                let expr_mark = tc.scratch.expr_buf.len();
                let h1 = unwrap_app_spine_into(&tc.pool, cur1, &mut tc.scratch.expr_buf)?;
                let a1_end = tc.scratch.expr_buf.len();
                let h2 = unwrap_app_spine_into(&tc.pool, cur2, &mut tc.scratch.expr_buf)?;
                let a2_end = tc.scratch.expr_buf.len();
                let a1_len = a1_end - expr_mark;
                let a2_len = a2_end - a1_end;

                if let (Some(hot1), Some(hot2)) = (tc.pool.get_expr(h1), tc.pool.get_expr(h2)) {
                    if hot1.tag == ExprTag::Proj
                        && hot2.tag == ExprTag::Proj
                        && hot1.a == hot2.a
                        && hot1.b == hot2.b
                        && a1_len == a2_len
                    {
                        let struct_name = NameId(hot1.a);
                        let se1 = tc.pool.strip_mdata(ExprId(hot1.c));
                        let se2 = tc.pool.strip_mdata(ExprId(hot2.c));
                        let skip_shortcut = proj_se_may_reduce_to_struct_ctor(
                            env,
                            &tc.pool,
                            tc.decl_cutoff,
                            struct_name,
                            se1,
                            &mut tc.scratch.expr_buf,
                        ) || (se2 != se1
                            && proj_se_may_reduce_to_struct_ctor(
                                env,
                                &tc.pool,
                                tc.decl_cutoff,
                                struct_name,
                                se2,
                                &mut tc.scratch.expr_buf,
                            ));
                        if !skip_shortcut {
                            let pairs = if se1 != se2 {
                                build_pairs_with_prefix_cheap_first_into(
                                    &tc.pool,
                                    env,
                                    tc.decl_cutoff,
                                    Some((ExprId(hot1.c), ExprId(hot2.c))),
                                    &tc.scratch.expr_buf[expr_mark..a1_end],
                                    &tc.scratch.expr_buf[a1_end..a2_end],
                                    &mut tc.scratch.defeq_pair_buf,
                                )
                            } else {
                                build_pairs_cheap_first_into(
                                    &tc.pool,
                                    env,
                                    tc.decl_cutoff,
                                    &tc.scratch.expr_buf[expr_mark..a1_end],
                                    &tc.scratch.expr_buf[a1_end..a2_end],
                                    &mut tc.scratch.defeq_pair_buf,
                                )
                            };
                            tc.scratch.expr_buf.truncate(expr_mark);
                            if pairs.len == 0 {
                                state = DefEqState::Return(true);
                                continue;
                            }
                            let first = tc.scratch.defeq_pair_buf[pairs.start as usize];
                            ds.stack.push(DefEqFrame::ProjShortcutArgs {
                                cur1,
                                cur2,
                                h1,
                                h2,
                                pairs,
                                idx: 1,
                            });
                            state = DefEqState::CheckPair {
                                t1: first.0,
                                t2: first.1,
                            };
                            continue;
                        }
                    }

                    if hot1.tag == ExprTag::Const
                        && hot2.tag == ExprTag::Const
                        && NameId(hot1.a) == NameId(hot2.a)
                        && a1_len == a2_len
                    {
                        let cname = NameId(hot1.a);
                        if env.has_ctor(tc.decl_cutoff, cname) {
                            // Constructor: injective, strictly cheap-first comparison (Defense #5).
                            if !two_consts_levels_equiv(&mut tc.pool, h1, h2)? {
                                tc.scratch.expr_buf.truncate(expr_mark);
                                state = DefEqState::Return(false);
                                continue;
                            }
                            let pairs = build_pairs_cheap_first_into(
                                &tc.pool,
                                env,
                                tc.decl_cutoff,
                                &tc.scratch.expr_buf[expr_mark..a1_end],
                                &tc.scratch.expr_buf[a1_end..a2_end],
                                &mut tc.scratch.defeq_pair_buf,
                            );
                            tc.scratch.expr_buf.truncate(expr_mark);
                            state = enter_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_pair_buf,
                                &mut ds.stack,
                            );
                            continue;
                        }

                        if is_unfoldable_def(env, tc.decl_cutoff, cname)
                            && two_consts_levels_equiv(&mut tc.pool, h1, h2)?
                        {
                            let did = env
                                .get_registered(tc.decl_cutoff, cname)
                                .expect("unfoldable def must be registered");
                            let meta = env.arena.get_decl_meta(did);
                            let tracked = (meta.lam_arity as usize).min(64);
                            let use_used_mask = tracked > 0 && a1_len >= tracked;

                            let mut all_quick_eq = true;
                            let is_ordinary_regular = matches!(
                                delta_priority(env, &tc.pool, tc.decl_cutoff, cur1),
                                Some((2, _, _))
                            );
                            let mut all_truly_cheap = !is_ordinary_regular;
                            let mut differing_args = 0u64;
                            let mut untracked_difference = false;
                            let mut any_nat_rec_diff = false;
                            let is_abbrev = is_abbrev_def(env, tc.decl_cutoff, cname);
                            let diff_mark = a2_end;

                            for i in 0..a1_len {
                                if use_used_mask
                                    && i < tracked
                                    && ((meta.used_args >> i) & 1) == 0
                                {
                                    continue;
                                }
                                let a1 = tc.scratch.expr_buf[expr_mark + i];
                                let a2 = tc.scratch.expr_buf[a1_end + i];
                                let s1 = tc.pool.strip_mdata(a1);
                                let s2 = tc.pool.strip_mdata(a2);
                                if s1 == s2 {
                                    continue;
                                }
                                let key = if s1.0 <= s2.0 {
                                    (s1.0, s2.0)
                                } else {
                                    (s2.0, s1.0)
                                };
                                if tc.scratch.defeq_cache.get(&key) == Some(&true) {
                                    continue;
                                }
                                all_quick_eq = false;
                                if i < 64 {
                                    differing_args |= 1u64 << i;
                                } else {
                                    untracked_difference = true;
                                }
                                tc.scratch.expr_buf.push(a1);
                                tc.scratch.expr_buf.push(a2);
                                if all_truly_cheap {
                                    let c1 = is_cheap_or_ctor_proj(
                                        env,
                                        &tc.pool,
                                        tc.decl_cutoff,
                                        s1,
                                        &mut tc.scratch.expr_buf,
                                    );
                                    let c2 = c1
                                        && is_cheap_or_ctor_proj(
                                            env,
                                            &tc.pool,
                                            tc.decl_cutoff,
                                            s2,
                                            &mut tc.scratch.expr_buf,
                                        );
                                    if !c2 {
                                        all_truly_cheap = false;
                                    }
                                }
                                if is_abbrev
                                    && !any_nat_rec_diff
                                    && is_nat_rec_app(&tc.pool, env, tc.decl_cutoff, a1)
                                    && is_nat_rec_app(&tc.pool, env, tc.decl_cutoff, a2)
                                {
                                    any_nat_rec_diff = true;
                                }
                            }

                            if all_quick_eq {
                                tc.scratch.expr_buf.truncate(expr_mark);
                                state = DefEqState::Return(true);
                                continue;
                            }
                            let allow_shortcut = is_ordinary_regular
                                || all_truly_cheap
                                || should_try_args_before_unfold(env, tc.decl_cutoff, cname)
                                || env.well_known.nat_bin_op(cname).is_some()
                                || any_nat_rec_diff
                                || (!untracked_difference
                                    && matches!(env.arena.get_decl(did),
                                        Decl::Definition { hints: ReducibilityHints::Regular(_), .. })
                                    && differing_args & !elim_wrapper_used_mask(
                                        env, &tc.pool, tc.decl_cutoff, did,
                                        &tc.scratch.expr_buf[expr_mark..a1_end],
                                    ) == 0);
                            let diff_end = tc.scratch.expr_buf.len();
                            if allow_shortcut && diff_end > diff_mark {
                                let pairs = build_interleaved_pairs_cheap_first_into(
                                    &tc.pool,
                                    env,
                                    tc.decl_cutoff,
                                    &tc.scratch.expr_buf[diff_mark..diff_end],
                                    &mut tc.scratch.defeq_pair_buf,
                                );
                                tc.scratch.expr_buf.truncate(expr_mark);
                                let first = tc.scratch.defeq_pair_buf[pairs.start as usize];
                                ds.stack.push(DefEqFrame::DefShortcutArgs {
                                    cur1,
                                    cur2,
                                    h1,
                                    h2,
                                    pairs,
                                    idx: 1,
                                });
                                state = DefEqState::CheckPair {
                                    t1: first.0,
                                    t2: first.1,
                                };
                                continue;
                            }
                        }
                    }
                }

                tc.scratch.expr_buf.truncate(expr_mark);
                state = DefEqState::ContinueLazyDelta { cur1, cur2, h1, h2 };
            }

            DefEqState::ContinueLazyDelta { cur1, cur2, h1, h2 } => {
                let p1 = delta_priority(env, &tc.pool, tc.decl_cutoff, cur1);
                let p2 = delta_priority(env, &tc.pool, tc.decl_cutoff, cur2);
                match (p1, p2) {
                    (None, None) => {
                        let mut next_cur1 = cur1;
                        let mut next_cur2 = cur2;
                        let mut changed = false;

                        if tc.pool.get_expr(h1).is_some_and(|h| h.tag == ExprTag::Proj) {
                            if let Some(n1) =
                                step_proj_once(env, tc, cur1, &mut ds.whnf_core_cache)?
                            {
                                next_cur1 = n1;
                                changed = true;
                            }
                        }

                        if tc.pool.get_expr(h2).is_some_and(|h| h.tag == ExprTag::Proj) {
                            if let Some(n2) =
                                step_proj_once(env, tc, cur2, &mut ds.whnf_core_cache)?
                            {
                                next_cur2 = n2;
                                changed = true;
                            }
                        }

                        if changed {
                            state = DefEqState::Step6Loop {
                                cur1: next_cur1,
                                cur2: next_cur2,
                                first_iter: false,
                            };
                        } else {
                            state = DefEqState::PostDelta { cur1, cur2 };
                        }
                    }
                    (Some(_), None) => {
                        if is_ground_value(env, &tc.pool, &tc.local_ctx, tc.decl_cutoff, cur2) {
                            let w1_raw = whnf::whnf(env, tc, cur1)?;
                            let w1 = tc.pool.strip_mdata(w1_raw);
                            if w1 == cur1 {
                                state = DefEqState::PostDelta { cur1, cur2 };
                            } else {
                                state = DefEqState::Step6Loop {
                                    cur1: w1,
                                    cur2,
                                    first_iter: false,
                                };
                            }
                        } else if proj_head_should_reduce_before_delta(
                            env,
                            &tc.pool,
                            tc.decl_cutoff,
                            h2,
                            cur1,
                            &mut tc.scratch.expr_buf,
                        ) {
                            if let Some(next2) =
                                step_proj_once(env, tc, cur2, &mut ds.whnf_core_cache)?
                            {
                                state = DefEqState::Step6Loop {
                                    cur1,
                                    cur2: next2,
                                    first_iter: false,
                                };
                                continue;
                            }
                            let Some(next1) =
                                step_delta_or_native_nat(env, tc, cur1, &mut ds.whnf_core_cache)?
                            else {
                                state = DefEqState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqState::Step6Loop {
                                cur1: next1,
                                cur2,
                                first_iter: false,
                            };
                        } else {
                            let Some(next1) =
                                step_delta_or_native_nat(env, tc, cur1, &mut ds.whnf_core_cache)?
                            else {
                                state = DefEqState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqState::Step6Loop {
                                cur1: next1,
                                cur2,
                                first_iter: false,
                            };
                        }
                    }
                    (None, Some(_)) => {
                        if is_ground_value(env, &tc.pool, &tc.local_ctx, tc.decl_cutoff, cur1) {
                            let w2_raw = whnf::whnf(env, tc, cur2)?;
                            let w2 = tc.pool.strip_mdata(w2_raw);
                            if w2 == cur2 {
                                state = DefEqState::PostDelta { cur1, cur2 };
                            } else {
                                state = DefEqState::Step6Loop {
                                    cur1,
                                    cur2: w2,
                                    first_iter: false,
                                };
                            }
                        } else if proj_head_should_reduce_before_delta(
                            env,
                            &tc.pool,
                            tc.decl_cutoff,
                            h1,
                            cur2,
                            &mut tc.scratch.expr_buf,
                        ) {
                            if let Some(next1) =
                                step_proj_once(env, tc, cur1, &mut ds.whnf_core_cache)?
                            {
                                state = DefEqState::Step6Loop {
                                    cur1: next1,
                                    cur2,
                                    first_iter: false,
                                };
                                continue;
                            }
                            let Some(next2) =
                                step_delta_or_native_nat(env, tc, cur2, &mut ds.whnf_core_cache)?
                            else {
                                state = DefEqState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqState::Step6Loop {
                                cur1,
                                cur2: next2,
                                first_iter: false,
                            };
                        } else {
                            let Some(next2) =
                                step_delta_or_native_nat(env, tc, cur2, &mut ds.whnf_core_cache)?
                            else {
                                state = DefEqState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqState::Step6Loop {
                                cur1,
                                cur2: next2,
                                first_iter: false,
                            };
                        }
                    }
                    (Some(prio1), Some(prio2)) => {
                        if prio1 > prio2 {
                            let Some(next1) =
                                step_delta_or_native_nat(env, tc, cur1, &mut ds.whnf_core_cache)?
                            else {
                                state = DefEqState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqState::Step6Loop {
                                cur1: next1,
                                cur2,
                                first_iter: false,
                            };
                        } else if prio2 > prio1 {
                            let Some(next2) =
                                step_delta_or_native_nat(env, tc, cur2, &mut ds.whnf_core_cache)?
                            else {
                                state = DefEqState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            state = DefEqState::Step6Loop {
                                cur1,
                                cur2: next2,
                                first_iter: false,
                            };
                        } else {
                            let same_const = matches!(
                                (tc.pool.get_expr(h1), tc.pool.get_expr(h2)),
                                (Some(a), Some(b))
                                    if a.tag == ExprTag::Const
                                        && b.tag == ExprTag::Const
                                        && a.a == b.a
                            );
                            if let Some(w1) = try_eval_native_nat_before_unfold(env, tc, cur1)? {
                                let next_cur2 = if same_const {
                                    try_eval_native_nat_before_unfold(env, tc, cur2)?
                                        .unwrap_or(cur2)
                                } else {
                                    cur2
                                };
                                state = DefEqState::Step6Loop {
                                    cur1: w1,
                                    cur2: next_cur2,
                                    first_iter: false,
                                };
                                continue;
                            }
                            let Some(next1) = whnf::unfold_definition_step(env, tc, cur1)? else {
                                state = DefEqState::PostDelta { cur1, cur2 };
                                continue;
                            };
                            let n1_w =
                                whnf::whnf_core_cached(env, tc, next1, &mut ds.whnf_core_cache)?;
                            let mut next_cur2 = cur2;
                            if same_const {
                                if let Some(next2) = step_delta_or_native_nat(
                                    env,
                                    tc,
                                    cur2,
                                    &mut ds.whnf_core_cache,
                                )? {
                                    next_cur2 = next2;
                                }
                            }
                            state = DefEqState::Step6Loop {
                                cur1: tc.pool.strip_mdata(n1_w),
                                cur2: next_cur2,
                                first_iter: false,
                            };
                        }
                    }
                }
            }

            DefEqState::ForallLoop {
                mut e1,
                mut e2,
                mut fvars_fwd,
                saved_len,
            } => loop {
                e1 = tc.pool.strip_mdata(e1);
                e2 = tc.pool.strip_mdata(e2);
                if e1 == e2 {
                    tc.scratch.return_expr_vec(fvars_fwd);
                    tc.local_ctx.pop_to(saved_len);
                    state = DefEqState::Return(true);
                    break;
                }
                let (Some(h1), Some(h2)) = (tc.pool.get_expr(e1), tc.pool.get_expr(e2)) else {
                    tc.scratch.return_expr_vec(fvars_fwd);
                    return Err(KernelError::new("INVALID_EXPR", "ForallE out of bounds"));
                };
                if h1.tag != ExprTag::ForallE || h2.tag != ExprTag::ForallE {
                    let b1 = instantiate_with_fwd_fvars(
                        &mut tc.pool,
                        &mut tc.scratch.expr_buf,
                        e1,
                        &fvars_fwd,
                    );
                    let b2 = instantiate_with_fwd_fvars(
                        &mut tc.pool,
                        &mut tc.scratch.expr_buf,
                        e2,
                        &fvars_fwd,
                    );
                    tc.scratch.return_expr_vec(fvars_fwd);
                    ds.stack.push(DefEqFrame::RestoreCtx { saved_len });
                    state = DefEqState::CheckPair { t1: b1, t2: b2 };
                    break;
                }
                let d1 = instantiate_with_fwd_fvars(
                    &mut tc.pool,
                    &mut tc.scratch.expr_buf,
                    ExprId(h1.a),
                    &fvars_fwd,
                );
                let d2 = instantiate_with_fwd_fvars(
                    &mut tc.pool,
                    &mut tc.scratch.expr_buf,
                    ExprId(h2.a),
                    &fvars_fwd,
                );
                let info = tc
                    .pool
                    .get_binder(e1)
                    .unwrap_or(ColdBinder {
                        name: NameId::ANONYMOUS,
                        info: BinderInfo::Default,
                    })
                    .info;
                if d1 == d2 {
                    let fv = tc.local_ctx.push_local(d1, info);
                    fvars_fwd.push(tc.pool.mk_fvar(fv));
                    e1 = ExprId(h1.b);
                    e2 = ExprId(h2.b);
                } else {
                    ds.stack.push(DefEqFrame::ForallDom {
                        b1: ExprId(h1.b),
                        b2: ExprId(h2.b),
                        info,
                        inst_d1: d1,
                        fvars_fwd,
                        saved_len,
                    });
                    state = DefEqState::CheckPair { t1: d1, t2: d2 };
                    break;
                }
            },

            DefEqState::LamLoop {
                mut e1,
                mut e2,
                mut fvars_fwd,
                saved_len,
            } => loop {
                e1 = tc.pool.strip_mdata(e1);
                e2 = tc.pool.strip_mdata(e2);
                if e1 == e2 {
                    tc.scratch.return_expr_vec(fvars_fwd);
                    tc.local_ctx.pop_to(saved_len);
                    state = DefEqState::Return(true);
                    break;
                }
                let (Some(h1), Some(h2)) = (tc.pool.get_expr(e1), tc.pool.get_expr(e2)) else {
                    tc.scratch.return_expr_vec(fvars_fwd);
                    return Err(KernelError::new("INVALID_EXPR", "Lam out of bounds"));
                };
                if h1.tag != ExprTag::Lam || h2.tag != ExprTag::Lam {
                    let b1 = instantiate_with_fwd_fvars(
                        &mut tc.pool,
                        &mut tc.scratch.expr_buf,
                        e1,
                        &fvars_fwd,
                    );
                    let b2 = instantiate_with_fwd_fvars(
                        &mut tc.pool,
                        &mut tc.scratch.expr_buf,
                        e2,
                        &fvars_fwd,
                    );
                    tc.scratch.return_expr_vec(fvars_fwd);
                    ds.stack.push(DefEqFrame::RestoreCtx { saved_len });
                    state = DefEqState::CheckPair { t1: b1, t2: b2 };
                    break;
                }
                let d1 = instantiate_with_fwd_fvars(
                    &mut tc.pool,
                    &mut tc.scratch.expr_buf,
                    ExprId(h1.a),
                    &fvars_fwd,
                );
                let d2 = instantiate_with_fwd_fvars(
                    &mut tc.pool,
                    &mut tc.scratch.expr_buf,
                    ExprId(h2.a),
                    &fvars_fwd,
                );
                let info = tc
                    .pool
                    .get_binder(e1)
                    .unwrap_or(ColdBinder {
                        name: NameId::ANONYMOUS,
                        info: BinderInfo::Default,
                    })
                    .info;
                if d1 == d2 {
                    let fv = tc.local_ctx.push_local(d1, info);
                    fvars_fwd.push(tc.pool.mk_fvar(fv));
                    e1 = ExprId(h1.b);
                    e2 = ExprId(h2.b);
                } else {
                    ds.stack.push(DefEqFrame::LamDom {
                        b1: ExprId(h1.b),
                        b2: ExprId(h2.b),
                        info,
                        inst_d1: d1,
                        fvars_fwd,
                        saved_len,
                    });
                    state = DefEqState::CheckPair { t1: d1, t2: d2 };
                    break;
                }
            },

            DefEqState::PostDelta { cur1, cur2 } => {
                let cur1 = tc.pool.strip_mdata(cur1);
                let cur2 = tc.pool.strip_mdata(cur2);

                if let Some(next_state) = try_structural_fast_paths(tc, cur1, cur2)? {
                    state = next_state;
                    continue;
                }

                let (Some(h1), Some(h2)) = (tc.pool.get_expr(cur1), tc.pool.get_expr(cur2)) else {
                    return Err(KernelError::new("INVALID_EXPR", "ExprId out of bounds"));
                };

                if h1.tag == ExprTag::Lam && h2.tag == ExprTag::Lam {
                    state = DefEqState::LamLoop {
                        e1: cur1,
                        e2: cur2,
                        fvars_fwd: tc.scratch.take_expr_vec(),
                        saved_len: tc.local_ctx.len(),
                    };
                    continue;
                }

                // `LitNat` vs `Nat.zero` / `Nat.succ _`.
                if h1.tag == ExprTag::LitNat && h2.tag != ExprTag::LitNat {
                    if let Some(next_state) = try_lit_nat_vs_expr(env, tc, cur1, cur2)? {
                        state = next_state;
                        continue;
                    }
                } else if h2.tag == ExprTag::LitNat && h1.tag != ExprTag::LitNat {
                    if let Some(next_state) = try_lit_nat_vs_expr(env, tc, cur2, cur1)? {
                        state = next_state;
                        continue;
                    }
                }

                // `LitStr` vs non-`LitStr`.
                if h1.tag == ExprTag::LitStr && h2.tag != ExprTag::LitStr {
                    if let Some(exp1) = whnf::expand_lit_str(env, tc, cur1) {
                        state = DefEqState::CheckPair { t1: exp1, t2: cur2 };
                        continue;
                    }
                } else if h2.tag == ExprTag::LitStr && h1.tag != ExprTag::LitStr {
                    if let Some(exp2) = whnf::expand_lit_str(env, tc, cur2) {
                        state = DefEqState::CheckPair { t1: cur1, t2: exp2 };
                        continue;
                    }
                }

                // `Lam`-Eta (always `whnf(infer_type(other)?)` before Eta!).
                if h1.tag == ExprTag::Lam && h2.tag != ExprTag::Lam {
                    state = enter_lam_eta(env, tc, cur1, cur2, &mut ds.stack)?;
                    continue;
                }
                if h2.tag == ExprTag::Lam && h1.tag != ExprTag::Lam {
                    state = enter_lam_eta(env, tc, cur2, cur1, &mut ds.stack)?;
                    continue;
                }

                // Structure-Eta (gated on `ind_meta.structure_eta.can_apply_at_runtime(is_prop(whnf_ty)?)`).
                if let Some(next_state) = enter_structure_eta(env, tc, cur1, cur2, &mut ds.stack)? {
                    state = next_state;
                    continue;
                }

                // Stuck neutral heads (`FVar`, `BVar`, `Proj`, `Const`).
                let expr_mark = tc.scratch.expr_buf.len();
                let head1 = unwrap_app_spine_into(&tc.pool, cur1, &mut tc.scratch.expr_buf)?;
                let a1_end = tc.scratch.expr_buf.len();
                let head2 = unwrap_app_spine_into(&tc.pool, cur2, &mut tc.scratch.expr_buf)?;
                let a2_end = tc.scratch.expr_buf.len();
                if (a1_end - expr_mark) != (a2_end - a1_end) {
                    tc.scratch.expr_buf.truncate(expr_mark);
                    state = DefEqState::Return(false);
                    continue;
                }

                let (Some(nh1), Some(nh2)) = (tc.pool.get_expr(head1), tc.pool.get_expr(head2))
                else {
                    tc.scratch.expr_buf.truncate(expr_mark);
                    state = DefEqState::Return(false);
                    continue;
                };

                match (nh1.tag, nh2.tag) {
                    (ExprTag::FVar, ExprTag::FVar) | (ExprTag::BVar, ExprTag::BVar)
                        if nh1.a == nh2.a =>
                    {
                        let pairs = build_pairs_cheap_first_into(
                            &tc.pool,
                            env,
                            tc.decl_cutoff,
                            &tc.scratch.expr_buf[expr_mark..a1_end],
                            &tc.scratch.expr_buf[a1_end..a2_end],
                            &mut tc.scratch.defeq_pair_buf,
                        );
                        tc.scratch.expr_buf.truncate(expr_mark);
                        state = enter_and_list_buf(
                            pairs,
                            &mut tc.scratch.defeq_pair_buf,
                            &mut ds.stack,
                        );
                    }
                    (ExprTag::Proj, ExprTag::Proj) if nh1.a == nh2.a && nh1.b == nh2.b => {
                        let e1 = ExprId(nh1.c);
                        let e2 = ExprId(nh2.c);
                        let pairs = build_pairs_cheap_first_into(
                            &tc.pool,
                            env,
                            tc.decl_cutoff,
                            &tc.scratch.expr_buf[expr_mark..a1_end],
                            &tc.scratch.expr_buf[a1_end..a2_end],
                            &mut tc.scratch.defeq_pair_buf,
                        );
                        tc.scratch.expr_buf.truncate(expr_mark);
                        if e1 == e2 {
                            state = enter_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_pair_buf,
                                &mut ds.stack,
                            );
                        } else if pairs.len == 0 {
                            state = DefEqState::CheckPair { t1: e1, t2: e2 };
                        } else {
                            ds.stack.push(DefEqFrame::ProjArgsThen { pairs });
                            state = DefEqState::CheckPair { t1: e1, t2: e2 };
                        }
                    }
                    (ExprTag::Const, ExprTag::Const) if nh1.a == nh2.a => {
                        if !two_consts_levels_equiv(&mut tc.pool, head1, head2)? {
                            tc.scratch.expr_buf.truncate(expr_mark);
                            state = DefEqState::Return(false);
                        } else {
                            let pairs = build_pairs_cheap_first_into(
                                &tc.pool,
                                env,
                                tc.decl_cutoff,
                                &tc.scratch.expr_buf[expr_mark..a1_end],
                                &tc.scratch.expr_buf[a1_end..a2_end],
                                &mut tc.scratch.defeq_pair_buf,
                            );
                            tc.scratch.expr_buf.truncate(expr_mark);
                            state = enter_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_pair_buf,
                                &mut ds.stack,
                            );
                        }
                    }
                    _ => {
                        tc.scratch.expr_buf.truncate(expr_mark);
                        state = DefEqState::Return(false);
                    }
                }
            }

            DefEqState::Return(res) => {
                let Some(frame) = ds.stack.pop() else {
                    return Ok(res);
                };
                match frame {
                    DefEqFrame::CacheResult { cache_key } => {
                        tc.scratch.defeq_cache.insert(cache_key, res);
                        if res && tc.temp_inds.is_empty() {
                            if let Some(sc) = env.session_cache {
                                if let (Some(c1), Some(c2)) = (
                                    closed_no_level_param(env.arena, ExprId(cache_key.0)),
                                    closed_no_level_param(env.arena, ExprId(cache_key.1)),
                                ) {
                                    sc.insert_defeq_true(c1, c2, tc.current_decl_id);
                                }
                            }
                        }
                        state = DefEqState::Return(res);
                    }
                    DefEqFrame::RestoreCtx { saved_len } => {
                        tc.local_ctx.pop_to(saved_len);
                        state = DefEqState::Return(res);
                    }
                    DefEqFrame::AndList { pairs, idx } => {
                        if !res {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::Return(false);
                        } else if idx + 1 >= pairs.len as usize {
                            let last = tc.scratch.defeq_pair_buf[pairs.start as usize + idx];
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::CheckPair {
                                t1: last.0,
                                t2: last.1,
                            };
                        } else {
                            let next = tc.scratch.defeq_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqFrame::AndList {
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqState::CheckPair {
                                t1: next.0,
                                t2: next.1,
                            };
                        }
                    }
                    DefEqFrame::DefShortcutArgs {
                        cur1,
                        cur2,
                        h1,
                        h2,
                        pairs,
                        idx,
                    } => {
                        if !res {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::ContinueLazyDelta { cur1, cur2, h1, h2 };
                        } else if idx >= pairs.len as usize {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::Return(true);
                        } else {
                            let next = tc.scratch.defeq_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqFrame::DefShortcutArgs {
                                cur1,
                                cur2,
                                h1,
                                h2,
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqState::CheckPair {
                                t1: next.0,
                                t2: next.1,
                            };
                        }
                    }
                    DefEqFrame::ProjShortcutArgs {
                        cur1,
                        cur2,
                        h1,
                        h2,
                        pairs,
                        idx,
                    } => {
                        if !res {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::ContinueLazyDelta { cur1, cur2, h1, h2 };
                        } else if idx >= pairs.len as usize {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::Return(true);
                        } else {
                            let next = tc.scratch.defeq_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqFrame::ProjShortcutArgs {
                                cur1,
                                cur2,
                                h1,
                                h2,
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqState::CheckPair {
                                t1: next.0,
                                t2: next.1,
                            };
                        }
                    }
                    DefEqFrame::RecShortcutArgs {
                        t1,
                        t2,
                        pairs,
                        idx,
                    } => {
                        if !res {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::CheckPairWhnfCore { t1, t2 };
                        } else if idx >= pairs.len as usize {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::Return(true);
                        } else {
                            let next = tc.scratch.defeq_pair_buf[pairs.start as usize + idx];
                            ds.stack.push(DefEqFrame::RecShortcutArgs {
                                t1,
                                t2,
                                pairs,
                                idx: idx + 1,
                            });
                            state = DefEqState::CheckPair {
                                t1: next.0,
                                t2: next.1,
                            };
                        }
                    }
                    DefEqFrame::ForallDom {
                        b1,
                        b2,
                        info,
                        inst_d1,
                        mut fvars_fwd,
                        saved_len,
                    } => {
                        if !res {
                            tc.scratch.return_expr_vec(fvars_fwd);
                            tc.local_ctx.pop_to(saved_len);
                            state = DefEqState::Return(false);
                        } else {
                            let fv = tc.local_ctx.push_local(inst_d1, info);
                            fvars_fwd.push(tc.pool.mk_fvar(fv));
                            state = DefEqState::ForallLoop {
                                e1: b1,
                                e2: b2,
                                fvars_fwd,
                                saved_len,
                            };
                        }
                    }
                    DefEqFrame::LamDom {
                        b1,
                        b2,
                        info,
                        inst_d1,
                        mut fvars_fwd,
                        saved_len,
                    } => {
                        if !res {
                            tc.scratch.return_expr_vec(fvars_fwd);
                            tc.local_ctx.pop_to(saved_len);
                            state = DefEqState::Return(false);
                        } else {
                            let fv = tc.local_ctx.push_local(inst_d1, info);
                            fvars_fwd.push(tc.pool.mk_fvar(fv));
                            state = DefEqState::LamLoop {
                                e1: b1,
                                e2: b2,
                                fvars_fwd,
                                saved_len,
                            };
                        }
                    }
                    DefEqFrame::LamEtaDom {
                        dom1,
                        body1,
                        info1,
                        other,
                    } => {
                        if !res {
                            state = DefEqState::Return(false);
                        } else {
                            let saved_len = tc.local_ctx.len();
                            let fv = tc.local_ctx.push_local(dom1, info1);
                            let fv_e = tc.pool.mk_fvar(fv);
                            let lhs = tc.pool.instantiate_bvar0(body1, fv_e);
                            let rhs = tc.pool.mk_app(other, fv_e);
                            ds.stack.push(DefEqFrame::RestoreCtx { saved_len });
                            state = DefEqState::CheckPair { t1: lhs, t2: rhs };
                        }
                    }
                    DefEqFrame::StructEtaType { pairs } => {
                        if !res {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::Return(false);
                        } else {
                            state = enter_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_pair_buf,
                                &mut ds.stack,
                            );
                        }
                    }
                    DefEqFrame::ProjArgsThen { pairs } => {
                        if !res {
                            pop_pair_slice(&mut tc.scratch.defeq_pair_buf, pairs);
                            state = DefEqState::Return(false);
                        } else {
                            state = enter_and_list_buf(
                                pairs,
                                &mut tc.scratch.defeq_pair_buf,
                                &mut ds.stack,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Step 4 structural fast-paths (`==`, `Sort`, `LitNat`, `LitStr`, `ForallE` telescope).
fn try_structural_fast_paths<'a>(
    tc: &mut TcState<'a>,
    e1: ExprId,
    e2: ExprId,
) -> Result<Option<DefEqState>, KernelError> {
    if e1 == e2 {
        return Ok(Some(DefEqState::Return(true)));
    }
    let (Some(h1), Some(h2)) = (tc.pool.get_expr(e1), tc.pool.get_expr(e2)) else {
        return Err(KernelError::new(
            "INVALID_EXPR",
            "ExprId out of bounds in is_def_eq",
        ));
    };
    match (h1.tag, h2.tag) {
        (ExprTag::Sort, ExprTag::Sort) => Ok(Some(DefEqState::Return(
            tc.pool.levels.is_equiv(LevelId(h1.a), LevelId(h2.a)),
        ))),
        (ExprTag::LitNat, ExprTag::LitNat) => Ok(Some(DefEqState::Return(
            tc.pool.get_nat_val(e1) == tc.pool.get_nat_val(e2),
        ))),
        (ExprTag::LitStr, ExprTag::LitStr) => Ok(Some(DefEqState::Return(
            tc.pool.get_str(e1) == tc.pool.get_str(e2),
        ))),
        (ExprTag::ForallE, ExprTag::ForallE) => Ok(Some(DefEqState::ForallLoop {
            e1,
            e2,
            fvars_fwd: tc.scratch.take_expr_vec(),
            saved_len: tc.local_ctx.len(),
        })),
        _ => Ok(None),
    }
}

#[inline]
fn is_prop_cached<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    ty: ExprId,
    open_prop_cache: &mut GenMap<ExprId, bool>,
) -> Result<bool, KernelError> {
    let clean = tc.pool.strip_mdata(ty);
    if let Some(hot) = tc.pool.get_expr(clean) {
        if hot.tag == ExprTag::Sort {
            return Ok(false);
        }
        if (hot.flags & expr_flags::HAS_FVAR) == 0 {
            if let Some(&cached) = tc
                .scratch
                .prop_cache
                .get(&ty.0)
                .or_else(|| (clean != ty).then(|| tc.scratch.prop_cache.get(&clean.0)).flatten())
            {
                return Ok(cached);
            }
            let res = infer::is_prop(env, tc, ty)?;
            tc.scratch.prop_cache.insert(ty.0, res);
            if clean != ty {
                tc.scratch.prop_cache.insert(clean.0, res);
            }
            return Ok(res);
        }
    }
    if let Some(&cached) = open_prop_cache.get(&ty) {
        return Ok(cached);
    }
    let res = infer::is_prop(env, tc, ty)?;
    open_prop_cache.insert(ty, res);
    Ok(res)
}

#[inline]
fn instantiate_with_fwd_fvars(
    pool: &mut ExprPool<'_>,
    expr_buf: &mut Vec<ExprId>,
    expr: ExprId,
    fvars_fwd: &[ExprId],
) -> ExprId {
    if fvars_fwd.is_empty() {
        return expr;
    }
    let take_n = match pool.get_expr(expr) {
        Some(hot) => {
            if hot.loose_bvar_range == 0 {
                return expr;
            }
            if hot.loose_bvar_range == 1 {
                return pool.instantiate_bvar0(expr, *fvars_fwd.last().unwrap());
            }
            if hot.loose_bvar_range == u16::MAX {
                fvars_fwd.len()
            } else {
                (hot.loose_bvar_range as usize).min(fvars_fwd.len())
            }
        }
        None => fvars_fwd.len(),
    };
    let tail = &fvars_fwd[fvars_fwd.len() - take_n..];
    if take_n <= 16 {
        let mut rev = [ExprId::INVALID; 16];
        for (dst, &src) in rev[..take_n].iter_mut().zip(tail.iter().rev()) {
            *dst = src;
        }
        pool.instantiate_bvars(expr, &rev[..take_n])
    } else {
        let mark = expr_buf.len();
        expr_buf.extend(tail.iter().copied().rev());
        let res = pool.instantiate_bvars(expr, &expr_buf[mark..]);
        expr_buf.truncate(mark);
        res
    }
}

#[inline]
fn is_unfoldable_def(env: &KernelEnv<'_>, cutoff: u32, name: NameId) -> bool {
    let Some(did) = env.get_registered(cutoff, name) else {
        return false;
    };
    matches!(
        env.arena.get_decl(did),
        Decl::Definition {
            safety: DefinitionSafety::Safe,
            ..
        }
    )
}

#[inline]
fn is_large_lit_nat(pool: &ExprPool<'_>, e: ExprId) -> bool {
    let clean = pool.strip_mdata(e);
    pool.get_expr(clean)
        .is_some_and(|hot| hot.tag == ExprTag::LitNat && !(hot.c == 0 && hot.b == 0 && hot.a < 16))
}

/// Positive-only pre-`whnf_core` structural congruence for same-head `Nat.rec` applications
/// on large numeric majors (`LitNat >= 16`), avoiding `O(2^K)` unrolling into `PProd` / `Nat.below`.
fn try_rec_shortcut<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    t1: ExprId,
    t2: ExprId,
) -> Result<Option<PairSliceRef>, KernelError> {
    let Some(h1_hot) = tc.pool.get_expr(t1) else {
        return Ok(None);
    };
    let Some(h2_hot) = tc.pool.get_expr(t2) else {
        return Ok(None);
    };
    if h1_hot.tag != ExprTag::App || h2_hot.tag != ExprTag::App {
        return Ok(None);
    }

    let Some(rname) = unwrap_spine_head_const(&tc.pool, t1) else {
        return Ok(None);
    };
    if unwrap_spine_head_const(&tc.pool, t2) != Some(rname) {
        return Ok(None);
    }
    let Some(rec) = env.get_rec(tc.decl_cutoff, rname) else {
        return Ok(None);
    };
    if rec.k || rec.all.first().copied() != env.well_known.nat {
        return Ok(None);
    }

    let expr_mark = tc.scratch.expr_buf.len();
    let head1 = unwrap_app_spine_into(&tc.pool, t1, &mut tc.scratch.expr_buf)?;
    let a1_end = tc.scratch.expr_buf.len();
    let head2 = unwrap_app_spine_into(&tc.pool, t2, &mut tc.scratch.expr_buf)?;
    let a2_end = tc.scratch.expr_buf.len();
    let a1_len = a1_end - expr_mark;
    let a2_len = a2_end - a1_end;

    if a1_len != a2_len {
        tc.scratch.expr_buf.truncate(expr_mark);
        return Ok(None);
    }
    let major_idx =
        (rec.num_params + rec.num_motives + rec.num_minors + rec.num_indices) as usize;
    if major_idx >= a1_len {
        tc.scratch.expr_buf.truncate(expr_mark);
        return Ok(None);
    }
    if !(is_large_lit_nat(&tc.pool, tc.scratch.expr_buf[expr_mark + major_idx])
        && is_large_lit_nat(&tc.pool, tc.scratch.expr_buf[a1_end + major_idx]))
    {
        tc.scratch.expr_buf.truncate(expr_mark);
        return Ok(None);
    }

    if !two_consts_levels_equiv(&mut tc.pool, head1, head2)? {
        tc.scratch.expr_buf.truncate(expr_mark);
        return Ok(None);
    }

    let mut major_pair: Option<(ExprId, ExprId)> = None;
    let rest_mark = a2_end;
    for i in 0..a1_len {
        let a1 = tc.scratch.expr_buf[expr_mark + i];
        let a2 = tc.scratch.expr_buf[a1_end + i];
        let s1 = tc.pool.strip_mdata(a1);
        let s2 = tc.pool.strip_mdata(a2);
        if s1 == s2 {
            continue;
        }
        let key = if s1.0 <= s2.0 {
            (s1.0, s2.0)
        } else {
            (s2.0, s1.0)
        };
        if tc.scratch.defeq_cache.get(&key) == Some(&true) {
            continue;
        }
        if i == major_idx {
            major_pair = Some((a1, a2));
        } else {
            tc.scratch.expr_buf.push(a1);
            tc.scratch.expr_buf.push(a2);
        }
    }

    let rest_end = tc.scratch.expr_buf.len();
    let pairs = build_pairs_with_prefix_cheap_first_interleaved_into(
        &tc.pool,
        env,
        tc.decl_cutoff,
        major_pair,
        &tc.scratch.expr_buf[rest_mark..rest_end],
        &mut tc.scratch.defeq_pair_buf,
    );
    tc.scratch.expr_buf.truncate(expr_mark);
    Ok(Some(pairs))
}

#[inline]
fn should_try_args_before_unfold(env: &KernelEnv<'_>, cutoff: u32, name: NameId) -> bool {
    let Some(did) = env.get_registered(cutoff, name) else {
        return false;
    };
    matches!(
        env.arena.get_decl(did),
        Decl::Definition {
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            ..
        }
    )
}

#[inline]
fn is_abbrev_def(env: &KernelEnv<'_>, cutoff: u32, name: NameId) -> bool {
    let Some(did) = env.get_registered(cutoff, name) else {
        return false;
    };
    matches!(
        env.arena.get_decl(did),
        Decl::Definition {
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            ..
        }
    )
}

#[inline]
fn is_nat_rec_app(pool: &ExprPool<'_>, env: &KernelEnv<'_>, cutoff: u32, e: ExprId) -> bool {
    let mut cur = pool.strip_mdata(e);
    let Some(hot) = pool.get_expr(cur) else {
        return false;
    };
    if hot.tag != ExprTag::App {
        return false;
    }
    loop {
        cur = pool.strip_mdata(cur);
        let Some(h) = pool.get_expr(cur) else {
            return false;
        };
        match h.tag {
            ExprTag::App => cur = ExprId(h.a),
            ExprTag::Const => {
                let Some(rec) = env.get_rec(cutoff, NameId(h.a)) else {
                    return false;
                };
                return !rec.k && rec.all.first().copied() == env.well_known.nat;
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => return false,
        }
    }
}

#[inline]
fn unwrap_spine_head_const(pool: &ExprPool<'_>, e: ExprId) -> Option<NameId> {
    let mut cur = pool.strip_mdata(e);
    let max_steps = pool.arena().expr_hot.len() + pool.scratch_len() + 4;
    for _ in 0..max_steps {
        let hot = pool.get_expr(cur)?;
        match hot.tag {
            ExprTag::App => cur = pool.strip_mdata(ExprId(hot.a)),
            ExprTag::Const => return Some(NameId(hot.a)),
            ExprTag::BVar | ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => return None,
        }
    }
    None
}

#[inline]
fn step_proj_once<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    cur: ExprId,
    whnf_core_cache: &mut GenMap<ExprId, ExprId>,
) -> Result<Option<ExprId>, KernelError> {
    let expr_mark = tc.scratch.expr_buf.len();
    let head = unwrap_app_spine_into(&tc.pool, cur, &mut tc.scratch.expr_buf)?;
    let args_end = tc.scratch.expr_buf.len();
    let orig_head = tc.pool.strip_mdata(head);
    let w_raw = whnf::whnf_proj_one_step(env, tc, head)?;
    let reduced_head = tc.pool.strip_mdata(w_raw);
    if reduced_head == orig_head {
        tc.scratch.expr_buf.truncate(expr_mark);
        return Ok(None);
    }
    let mut acc = reduced_head;
    for i in expr_mark..args_end {
        let arg = tc.scratch.expr_buf[i];
        acc = tc.pool.mk_app(acc, arg);
    }
    tc.scratch.expr_buf.truncate(expr_mark);
    let n_w = whnf::whnf_core_cached(env, tc, acc, whnf_core_cache)?;
    Ok(Some(tc.pool.strip_mdata(n_w)))
}

/// Evaluates a pure numeric-literal native `Nat` operator (`Nat.succ` / 14 binary `Nat` ops)
/// with full `whnf` before `LazyDelta` would otherwise unfold it into Peano `Nat.brecOn` / `Nat.div.go`.
/// Excludes general closed recursive calls (`g 19 0`) so lazy `Nat.add` reductions preserve `unfold-before-literal`.
fn try_eval_native_nat_before_unfold<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    cur: ExprId,
) -> Result<Option<ExprId>, KernelError> {
    let mut c = tc.pool.strip_mdata(cur);
    let mut a0 = ExprId::INVALID;
    let mut a1 = ExprId::INVALID;
    let mut n_args = 0usize;
    let max_steps = tc.pool.arena().expr_hot.len() + tc.pool.scratch_len() + 4;
    let head = {
        let mut out = None;
        for _ in 0..max_steps {
            let hot = tc.pool.get_expr(c).ok_or_else(|| {
                KernelError::new("INVALID_EXPR", format!("ExprId({}) out of bounds", c.0))
            })?;
            if hot.tag == ExprTag::App {
                a1 = a0;
                a0 = ExprId(hot.b);
                n_args += 1;
                c = tc.pool.strip_mdata(ExprId(hot.a));
            } else {
                out = Some((c, hot));
                break;
            }
        }
        out
    };
    let Some((_, hot)) = head else {
        return Err(KernelError::new("INVALID_EXPR", "cyclic App spine"));
    };
    if hot.tag != ExprTag::Const {
        return Ok(None);
    }
    let cname = NameId(hot.a);
    let eligible = (Some(cname) == env.well_known.nat_succ
        && n_args >= 1
        && is_pure_nat_lit_expr(env, &tc.pool, tc.decl_cutoff, a0, &mut tc.scratch.expr_buf))
        || (env.well_known.nat_bin_op(cname).is_some()
            && n_args >= 2
            && is_pure_nat_lit_expr(env, &tc.pool, tc.decl_cutoff, a0, &mut tc.scratch.expr_buf)
            && is_pure_nat_lit_expr(env, &tc.pool, tc.decl_cutoff, a1, &mut tc.scratch.expr_buf));
    if !eligible {
        return Ok(None);
    }
    let w_raw = whnf::whnf(env, tc, cur)?;
    let w = tc.pool.strip_mdata(w_raw);
    if w != tc.pool.strip_mdata(cur) {
        Ok(Some(w))
    } else {
        Ok(None)
    }
}

#[inline]
fn step_delta_or_native_nat<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    cur: ExprId,
    whnf_core_cache: &mut GenMap<ExprId, ExprId>,
) -> Result<Option<ExprId>, KernelError> {
    if let Some(w) = try_eval_native_nat_before_unfold(env, tc, cur)? {
        return Ok(Some(w));
    }
    let Some(next) = whnf::unfold_definition_step(env, tc, cur)? else {
        return Ok(None);
    };
    let n_w = whnf::whnf_core_cached(env, tc, next, whnf_core_cache)?;
    Ok(Some(tc.pool.strip_mdata(n_w)))
}

#[inline]
fn unwrap_typeclass_proj_field(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    did: crate::types::DeclId,
    args: &[ExprId],
    expr_buf: &mut Vec<ExprId>,
) -> Option<NameId> {
    let Decl::Definition {
        val,
        safety: DefinitionSafety::Safe,
        ..
    } = env.arena.get_decl(did)
    else {
        return None;
    };
    let mut body = pool.strip_mdata(*val);
    let mut peeled = 0usize;
    while peeled < args.len().min(16) {
        let h = pool.get_expr(body)?;
        if h.tag == ExprTag::Lam {
            body = pool.strip_mdata(ExprId(h.b));
            peeled += 1;
        } else {
            break;
        }
    }
    // Strip outer `App`s from `body` to see `Proj(tc_name, field_idx, BVar(b))`.
    let mut head = body;
    for _ in 0..8 {
        let h = pool.get_expr(head)?;
        if h.tag == ExprTag::App {
            head = pool.strip_mdata(ExprId(h.a));
        } else {
            break;
        }
    }
    let ph = pool.get_expr(head)?;
    if ph.tag != ExprTag::Proj {
        return None;
    }
    let field_idx = ph.b as usize;
    let bh = pool.get_expr(pool.strip_mdata(ExprId(ph.c)))?;
    if bh.tag != ExprTag::BVar || (bh.a as usize) >= peeled {
        return None;
    }
    let mut inst_expr = args[peeled - 1 - (bh.a as usize)];
    for _ in 0..=4 {
        let inst_name = unwrap_spine_head_const(pool, inst_expr)?;
        let inst_did = env.get_registered(cutoff, inst_name)?;
        let Decl::Definition {
            val: inst_val,
            safety: DefinitionSafety::Safe,
            ..
        } = env.arena.get_decl(inst_did)
        else {
            return None;
        };
        let mut iv = pool.strip_mdata(*inst_val);
        while let Some(ih) = pool.get_expr(iv) {
            if ih.tag == ExprTag::Lam {
                iv = pool.strip_mdata(ExprId(ih.b));
            } else {
                break;
            }
        }
        let mark = expr_buf.len();
        let Ok(ctor_h) = unwrap_app_spine_into(pool, iv, expr_buf) else {
            return None;
        };
        let end = expr_buf.len();
        let ch = match pool.get_expr(ctor_h) {
            Some(c) => c,
            None => {
                expr_buf.truncate(mark);
                return None;
            }
        };
        if ch.tag != ExprTag::Const {
            expr_buf.truncate(mark);
            return None;
        }
        let cn = NameId(ch.a);
        if let Some(ctor) = env.get_ctor(cutoff, cn) {
            let f_slot = ctor.num_params as usize + field_idx;
            let ctor_len = end - mark;
            let res = if ctor_len == (ctor.num_params + ctor.num_fields) as usize
                && f_slot < ctor_len
            {
                let mut f_expr = pool.strip_mdata(expr_buf[mark + f_slot]);
                while let Some(fh) = pool.get_expr(f_expr) {
                    if fh.tag == ExprTag::Lam {
                        f_expr = pool.strip_mdata(ExprId(fh.b));
                    } else {
                        break;
                    }
                }
                unwrap_spine_head_const(pool, f_expr)
            } else {
                None
            };
            expr_buf.truncate(mark);
            return res;
        }
        expr_buf.truncate(mark);
        inst_expr = iv;
    }
    None
}

#[inline]
fn proj_se_may_reduce_to_struct_ctor(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    mut struct_name: NameId,
    mut se: ExprId,
    expr_buf: &mut Vec<ExprId>,
) -> bool {
    for _ in 0..4 {
        let clean = pool.strip_mdata(se);
        let Some(hot) = pool.get_expr(clean) else {
            return false;
        };
        if hot.tag == ExprTag::Proj {
            struct_name = NameId(hot.a);
            se = ExprId(hot.c);
        } else {
            break;
        }
    }
    let Some(cname) = unwrap_spine_head_const(pool, se) else {
        return false;
    };
    if env.has_ctor(cutoff, cname) {
        return true;
    }
    let Some(did) = env.get_registered(cutoff, cname) else {
        return false;
    };
    if !matches!(
        env.arena.get_decl(did),
        Decl::Definition {
            safety: DefinitionSafety::Safe,
            ..
        }
    ) {
        return false;
    }

    let mut target = env.arena.get_decl_meta(did).body_head;
    if target == NameId::ANONYMOUS {
        let mark = expr_buf.len();
        if unwrap_app_spine_into(pool, se, expr_buf).is_ok() {
            let end = expr_buf.len();
            if let Some(tc_target) = unwrap_typeclass_proj_fields_from_slice(
                env,
                pool,
                cutoff,
                did,
                expr_buf,
                mark,
                end,
            ) {
                target = tc_target;
            }
        }
        expr_buf.truncate(mark);
    }
    for hop in 0..=4 {
        if target == NameId::ANONYMOUS {
            break;
        }
        if env
            .get_ctor(cutoff, target)
            .is_some_and(|c| c.indep_ind == struct_name)
        {
            return true;
        }
        if hop == 4 {
            break;
        }
        let Some(hop_did) = env.get_registered(cutoff, target) else {
            break;
        };
        if let Decl::Definition {
            hints: ReducibilityHints::Abbrev | ReducibilityHints::Regular(_),
            safety: DefinitionSafety::Safe,
            val,
            ..
        } = env.arena.get_decl(hop_did)
        {
            let next_target = env.arena.get_decl_meta(hop_did).body_head;
            if next_target == NameId::ANONYMOUS {
                let mut iv = pool.strip_mdata(*val);
                while let Some(ih) = pool.get_expr(iv) {
                    if ih.tag == ExprTag::Lam {
                        iv = pool.strip_mdata(ExprId(ih.b));
                    } else {
                        break;
                    }
                }
                let mark = expr_buf.len();
                if let Ok(ih) = unwrap_app_spine_into(pool, iv, expr_buf) {
                    let end = expr_buf.len();
                    if let Some(ihh) = pool.get_expr(ih) {
                        if ihh.tag == ExprTag::Const {
                            if let Some(hdid) = env.get_registered(cutoff, NameId(ihh.a)) {
                                if let Some(t) = unwrap_typeclass_proj_fields_from_slice(
                                    env,
                                    pool,
                                    cutoff,
                                    hdid,
                                    expr_buf,
                                    mark,
                                    end,
                                ) {
                                    expr_buf.truncate(mark);
                                    target = t;
                                    continue;
                                }
                            }
                        }
                    }
                }
                expr_buf.truncate(mark);
                break;
            }
            target = next_target;
        } else {
            break;
        }
    }
    false
}

#[inline]
fn unwrap_typeclass_proj_fields_from_slice(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    did: crate::types::DeclId,
    expr_buf: &mut Vec<ExprId>,
    start: usize,
    end: usize,
) -> Option<NameId> {
    let args_len = end - start;
    if args_len == 0 {
        return unwrap_typeclass_proj_field(env, pool, cutoff, did, &[], expr_buf);
    }
    if args_len <= 16 {
        let mut arr = [ExprId::INVALID; 16];
        arr[..args_len].copy_from_slice(&expr_buf[start..end]);
        unwrap_typeclass_proj_field(env, pool, cutoff, did, &arr[..args_len], expr_buf)
    } else {
        let tmp = expr_buf[start..end].to_vec();
        unwrap_typeclass_proj_field(env, pool, cutoff, did, &tmp, expr_buf)
    }
}

#[inline]
fn proj_head_should_reduce_before_delta(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    head: ExprId,
    other_term: ExprId,
    expr_buf: &mut Vec<ExprId>,
) -> bool {
    let Some(hot) = pool.get_expr(head) else {
        return false;
    };
    if hot.tag != ExprTag::Proj {
        return false;
    }
    if let Some(other_head) = unwrap_spine_head_const(pool, other_term) {
        if Some(other_head) == env.well_known.nat_succ
            || env.well_known.nat_bin_op(other_head).is_some()
        {
            return true;
        }
    }
    let struct_name = NameId(hot.a);
    let se = ExprId(hot.c);
    proj_se_may_reduce_to_struct_ctor(env, pool, cutoff, struct_name, se, expr_buf)
}

#[inline]
fn is_irreducible_const(env: &KernelEnv<'_>, cutoff: u32, cname: NameId) -> bool {
    if env.has_ctor(cutoff, cname) {
        return true;
    }
    let Some(did) = env.get_registered(cutoff, cname) else {
        return false;
    };
    matches!(
        env.arena.get_decl(did),
        Decl::Axiom { .. }
            | Decl::Opaque { .. }
            | Decl::Theorem { .. }
            | Decl::Inductive(_)
            | Decl::Quot { .. }
    )
}

#[inline]
fn is_irreducible_app_head_const(env: &KernelEnv<'_>, cutoff: u32, cname: NameId) -> bool {
    if let Some(ctor) = env.get_ctor(cutoff, cname) {
        return env
            .get_ind_meta(cutoff, ctor.indep_ind)
            .is_some_and(|m| !m.structure_eta.eligible);
    }
    let Some(did) = env.get_registered(cutoff, cname) else {
        return false;
    };
    matches!(
        env.arena.get_decl(did),
        Decl::Axiom { .. } | Decl::Opaque { .. } | Decl::Theorem { .. } | Decl::Inductive(_)
    )
}

#[inline]
fn is_ground_value(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    local_ctx: &LocalCtx,
    cutoff: u32,
    e: ExprId,
) -> bool {
    let clean = pool.strip_mdata(e);
    let Some(hot) = pool.get_expr(clean) else {
        return false;
    };
    match hot.tag {
        ExprTag::Sort | ExprTag::LitNat | ExprTag::LitStr => true,
        ExprTag::Const => env.has_ctor(cutoff, NameId(hot.a)),
        ExprTag::App => {
            let mut stack = [ExprId::INVALID; 64];
            let mut sp = 0usize;
            let mut cur = ExprId(hot.a);
            stack[sp] = ExprId(hot.b);
            sp += 1;
            let mut budget = 64usize;
            loop {
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                cur = pool.strip_mdata(cur);
                let Some(h) = pool.get_expr(cur) else {
                    return false;
                };
                match h.tag {
                    ExprTag::App => {
                        if sp >= budget || sp >= stack.len() {
                            return false;
                        }
                        stack[sp] = ExprId(h.b);
                        sp += 1;
                        cur = ExprId(h.a);
                    }
                    ExprTag::Const => {
                        let Some(ctor) = env.get_ctor(cutoff, NameId(h.a)) else {
                            return false;
                        };
                        if !env
                            .get_ind_meta(cutoff, ctor.indep_ind)
                            .is_some_and(|m| !m.structure_eta.eligible)
                        {
                            return false;
                        }
                        break;
                    }
                    ExprTag::BVar | ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => return false,
                }
            }

            while sp > 0 {
                sp -= 1;
                let node = stack[sp];
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                let c = pool.strip_mdata(node);
                let Some(nh) = pool.get_expr(c) else {
                    return false;
                };
                match nh.tag {
                    ExprTag::Sort | ExprTag::LitNat | ExprTag::LitStr => {}
                    ExprTag::FVar => {
                        if !local_ctx.get(FVarId(nh.a)).is_none_or(|d| d.val.is_none()) {
                            return false;
                        }
                    }
                    ExprTag::Const => {
                        if !is_irreducible_const(env, cutoff, NameId(nh.a)) {
                            return false;
                        }
                    }
                    ExprTag::App => {
                        if sp >= budget || sp >= stack.len() {
                            return false;
                        }
                        stack[sp] = ExprId(nh.b);
                        sp += 1;
                        let mut spine_cur = ExprId(nh.a);
                        loop {
                            if budget == 0 {
                                return false;
                            }
                            budget -= 1;
                            spine_cur = pool.strip_mdata(spine_cur);
                            let Some(sh) = pool.get_expr(spine_cur) else {
                                return false;
                            };
                            match sh.tag {
                                ExprTag::App => {
                                    if sp >= budget || sp >= stack.len() {
                                        return false;
                                    }
                                    stack[sp] = ExprId(sh.b);
                                    sp += 1;
                                    spine_cur = ExprId(sh.a);
                                }
                                ExprTag::FVar => {
                                    if !local_ctx.get(FVarId(sh.a)).is_none_or(|d| d.val.is_none())
                                    {
                                        return false;
                                    }
                                    break;
                                }
                                ExprTag::Const => {
                                    if !is_irreducible_app_head_const(env, cutoff, NameId(sh.a)) {
                                        return false;
                                    }
                                    break;
                                }
                                ExprTag::BVar | ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData => return false,
                            }
                        }
                    }
                    ExprTag::Lam
                    | ExprTag::ForallE
                    | ExprTag::LetE
                    | ExprTag::Proj
                    | ExprTag::BVar
                    | ExprTag::MData => return false,
                }
            }
            true
        }
        ExprTag::BVar | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => false,
    }
}

/// Strictly cheap expressions for pre-unfold arg shortcuts, OR constructor-reducible struct
/// projection roundtrips (`(Int64.ofBitVec x).toBitVec`) on cheap inner terms.
fn is_cheap_or_ctor_proj(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    root: ExprId,
    expr_buf: &mut Vec<ExprId>,
) -> bool {
    let clean = pool.strip_mdata(root);
    if is_truly_cheap_expr(pool, env, cutoff, clean) {
        return true;
    }
    let Some(hot) = pool.get_expr(clean) else {
        return false;
    };
    if hot.tag == ExprTag::Proj
        && proj_se_may_reduce_to_struct_ctor(
            env,
            pool,
            cutoff,
            NameId(hot.a),
            ExprId(hot.c),
            expr_buf,
        )
    {
        let mut inner = clean;
        for _ in 0..4 {
            inner = pool.strip_mdata(inner);
            let Some(ih) = pool.get_expr(inner) else {
                return false;
            };
            if ih.tag == ExprTag::Proj {
                inner = ExprId(ih.c);
            } else {
                break;
            }
        }
        let mark = expr_buf.len();
        let res = if unwrap_app_spine_into(pool, inner, expr_buf).is_ok() {
            let end = expr_buf.len();
            expr_buf[mark..end]
                .iter()
                .all(|&a| is_truly_cheap_expr(pool, env, cutoff, a))
        } else {
            false
        };
        expr_buf.truncate(mark);
        return res;
    }
    false
}

/// Returns `true` if `cname` resolves within a few hops to a recursive inductive `Recursor`
/// (e.g. `Nat.rec` / `List.rec`), excluding pure numeric/typeclass ops.
fn def_reaches_rec_ind(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    mut name: NameId,
    args_buf: &mut Vec<ExprId>,
    args_start: usize,
    args_end: usize,
) -> bool {
    let mut use_args = args_end > args_start;
    for hop in 0..=4 {
        if Some(name) == env.well_known.nat_succ || env.well_known.nat_bin_op(name).is_some() {
            return false;
        }
        if env.has_ctor(cutoff, name) {
            return false;
        }
        let Some(did) = env.get_registered(cutoff, name) else {
            return false;
        };
        match env.arena.get_decl(did) {
            Decl::Recursor(rec) => {
                return rec
                    .all
                    .iter()
                    .any(|&ind| env.get_ind_meta(cutoff, ind).is_some_and(|m| m.is_rec));
            }
            Decl::Definition {
                safety: DefinitionSafety::Safe,
                ..
            } => {
                if hop == 4 {
                    return false;
                }
                let mut next = env.arena.get_decl_meta(did).body_head;
                if next == NameId::ANONYMOUS {
                    if let Some(tc_target) = if use_args {
                        unwrap_typeclass_proj_fields_from_slice(
                            env,
                            pool,
                            cutoff,
                            did,
                            args_buf,
                            args_start,
                            args_end,
                        )
                    } else {
                        unwrap_typeclass_proj_field(env, pool, cutoff, did, &[], args_buf)
                    } {
                        next = tc_target;
                    } else {
                        return false;
                    }
                }
                name = next;
                use_args = false;
            }
            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) => return false,
        }
    }
    false
}

/// Returns `true` for closed numeric/struct literal expressions (`LitNat`, `OfNat`, `HPow`/`Nat.pow`,
/// `Int32.size`, `Int32.minValue`, `BitVec.toNat`, `1 + 0`, etc.) without free variables or
/// recursive function applications (`g 19 0`), allowing DAG-shared terms and `Theorem` proof fields.
fn is_pure_nat_lit_expr(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    root: ExprId,
    expr_buf: &mut Vec<ExprId>,
) -> bool {
    let clean_root = pool.strip_mdata(root);
    let Some(rhot) = pool.get_expr(clean_root) else {
        return false;
    };
    if matches!(rhot.tag, ExprTag::LitNat | ExprTag::Sort) {
        return true;
    }
    if matches!(
        rhot.tag,
        ExprTag::FVar
            | ExprTag::BVar
            | ExprTag::Lam
            | ExprTag::ForallE
            | ExprTag::LetE
            | ExprTag::LitStr
            | ExprTag::MData
    ) {
        return false;
    }

    let expr_mark = expr_buf.len();
    let res = is_pure_nat_lit_expr_inner(env, pool, cutoff, clean_root, expr_buf);
    expr_buf.truncate(expr_mark);
    res
}

fn is_pure_nat_lit_expr_inner(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    clean_root: ExprId,
    expr_buf: &mut Vec<ExprId>,
) -> bool {
    let mut stack = [ExprId::INVALID; 64];
    let mut sp = 1usize;
    stack[0] = clean_root;
    let mut spill: Option<Vec<ExprId>> = None;
    let mut visited_small = [ExprId::INVALID; 16];
    let mut visited_small_len = 0usize;
    let mut visited_set: Option<rustc_hash::FxHashSet<ExprId>> = None;
    let mut budget = 256usize;
    let mut def_hops = 0usize;

    loop {
        let id = if let Some(ref mut v) = spill {
            match v.pop() {
                Some(x) => x,
                None => break,
            }
        } else if sp > 0 {
            sp -= 1;
            stack[sp]
        } else {
            break;
        };

        let clean = pool.strip_mdata(id);
        if let Some(ref mut vs) = visited_set {
            if !vs.insert(clean) {
                continue;
            }
        } else if visited_small[..visited_small_len].contains(&clean) {
            continue;
        } else if visited_small_len < visited_small.len() {
            visited_small[visited_small_len] = clean;
            visited_small_len += 1;
        } else {
            let mut vs = rustc_hash::FxHashSet::default();
            vs.reserve(32);
            for &prev in &visited_small {
                vs.insert(prev);
            }
            vs.insert(clean);
            visited_set = Some(vs);
        }

        if budget == 0 {
            return false;
        }
        budget -= 1;
        let Some(hot) = pool.get_expr(clean) else {
            return false;
        };
        match hot.tag {
            ExprTag::LitNat | ExprTag::Sort => {}
            ExprTag::Proj => {
                let child = ExprId(hot.c);
                if let Some(ref mut v) = spill {
                    v.push(child);
                } else if sp < stack.len() {
                    stack[sp] = child;
                    sp += 1;
                } else {
                    let mut v = stack.to_vec();
                    v.push(child);
                    spill = Some(v);
                }
            }
            ExprTag::Const => {
                let cname = NameId(hot.a);
                if env.has_ctor(cutoff, cname)
                    || Some(cname) == env.well_known.nat_succ
                    || env.well_known.nat_bin_op(cname).is_some()
                {
                    continue;
                }
                let Some(did) = env.get_registered(cutoff, cname) else {
                    return false;
                };
                match env.arena.get_decl(did) {
                    Decl::Inductive(_)
                    | Decl::Axiom { .. }
                    | Decl::Theorem { .. }
                    | Decl::Opaque { .. } => {}
                    Decl::Definition {
                        val,
                        safety: DefinitionSafety::Safe,
                        ..
                    } => {
                        if def_reaches_rec_ind(env, pool, cutoff, cname, expr_buf, 0, 0) {
                            return false;
                        }
                        if env.arena.get_decl_meta(did).lam_arity == 0 {
                            if def_hops >= 16 {
                                return false;
                            }
                            def_hops += 1;
                            let v = *val;
                            if let Some(ref mut s) = spill {
                                s.push(v);
                            } else if sp < stack.len() {
                                stack[sp] = v;
                                sp += 1;
                            } else {
                                let mut s = stack.to_vec();
                                s.push(v);
                                spill = Some(s);
                            }
                        }
                    }
                    Decl::Definition { .. } | Decl::Quot { .. } | Decl::Constructor(_) | Decl::Recursor(_) => return false,
                }
            }
            ExprTag::App => {
                let mark = expr_buf.len();
                let Ok(head) = unwrap_app_spine_into(pool, clean, expr_buf) else {
                    return false;
                };
                let end = expr_buf.len();
                let Some(hh) = pool.get_expr(head) else {
                    expr_buf.truncate(mark);
                    return false;
                };
                if hh.tag != ExprTag::Const {
                    expr_buf.truncate(mark);
                    return false;
                }
                let cname = NameId(hh.a);
                let is_native_nat = Some(cname) == env.well_known.nat_succ
                    || env.well_known.nat_bin_op(cname).is_some();
                if !is_native_nat && !env.has_ctor(cutoff, cname) {
                    let Some(did) = env.get_registered(cutoff, cname) else {
                        expr_buf.truncate(mark);
                        return false;
                    };
                    match env.arena.get_decl(did) {
                        Decl::Inductive(_) | Decl::Axiom { .. } | Decl::Opaque { .. } => {}
                        Decl::Theorem { .. } => {
                            expr_buf.truncate(mark);
                            continue;
                        }
                        Decl::Definition {
                            safety: DefinitionSafety::Safe,
                            ..
                        } => {
                            if def_reaches_rec_ind(env, pool, cutoff, cname, expr_buf, mark, end) {
                                expr_buf.truncate(mark);
                                return false;
                            }
                        }
                        Decl::Definition { .. } | Decl::Quot { .. } | Decl::Constructor(_) | Decl::Recursor(_) => {
                            expr_buf.truncate(mark);
                            return false;
                        }
                    }
                }
                for i in (mark..end).rev() {
                    let a = expr_buf[i];
                    if let Some(ref mut s) = spill {
                        s.push(a);
                    } else if sp < stack.len() {
                        stack[sp] = a;
                        sp += 1;
                    } else {
                        let mut s = stack.to_vec();
                        s.push(a);
                        spill = Some(s);
                    }
                }
                expr_buf.truncate(mark);
            }
            ExprTag::FVar
            | ExprTag::BVar
            | ExprTag::Lam
            | ExprTag::ForallE
            | ExprTag::LetE
            | ExprTag::LitStr
            | ExprTag::MData => return false,
        }
    }
    true
}

/// Strictly cheap expressions for pre-unfold arg shortcuts:
/// contains NO `Definition` (not even `Abbrev` or native `Nat` ops), NO `Theorem`,
/// NO `Lam`/`ForallE`/`LetE`, and at most 16 AST nodes.
#[inline]
fn is_truly_cheap_expr(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    root: ExprId,
) -> bool {
    let mut stack = [ExprId::INVALID; 32];
    let mut sp = 1usize;
    stack[0] = root;
    let mut budget = 16usize;
    while sp > 0 {
        if budget == 0 {
            return false;
        }
        budget -= 1;
        sp -= 1;
        let id = stack[sp];
        let clean = pool.strip_mdata(id);
        let Some(hot) = pool.get_expr(clean) else {
            return false;
        };
        match hot.tag {
            ExprTag::LitNat | ExprTag::LitStr | ExprTag::Sort | ExprTag::FVar
            | ExprTag::BVar => {}
            ExprTag::Const => {
                if is_unfoldable_def(env, cutoff, NameId(hot.a)) {
                    return false;
                }
            }
            ExprTag::App => {
                if sp + 2 > stack.len() {
                    return false;
                }
                stack[sp] = ExprId(hot.b);
                stack[sp + 1] = ExprId(hot.a);
                sp += 2;
            }
            ExprTag::Proj => {
                if sp >= stack.len() {
                    return false;
                }
                stack[sp] = ExprId(hot.c);
                sp += 1;
            }
            ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::MData => return false,
        }
    }
    true
}

/// Bounded abstract interpretation for congruence ordering only. Track possibly
/// used wrapper parameters and nullary constructors, without evaluating arithmetic.
/// Known enum cases discard dead branches; unknown cases union all branches.
/// Thus `false && expensive` unfolds immediately, while symbolic conditions can
/// still use congruence before expanding costly arithmetic. Unknown syntax/budget
/// exhaustion returns ALL bits. No result of this analysis establishes equality.
fn elim_wrapper_used_mask(
    env: &KernelEnv<'_>, pool: &ExprPool<'_>, cutoff: u32,
    did: crate::types::DeclId, args: &[ExprId],
) -> u64 {
    #[derive(Clone, Copy)]
    struct Value { used: u64, ctor: Option<NameId> }
    const UNKNOWN: Value = Value { used: u64::MAX, ctor: None };
    const LOCAL: Value = Value { used: 0, ctor: None };
    fn definition(
        env: &KernelEnv<'_>, pool: &ExprPool<'_>, cutoff: u32,
        did: crate::types::DeclId, actual: &[Value], budget: &mut usize, depth: usize,
    ) -> Value {
        if depth == 0 { return UNKNOWN; }
        let Decl::Definition { val, safety: DefinitionSafety::Safe, .. } =
            env.arena.get_decl(did) else { return UNKNOWN; };
        let mut expr = *val;
        let mut bindings = [LOCAL; 64];
        let mut len = 0;
        loop {
            if *budget == 0 { return UNKNOWN; }
            *budget -= 1;
            let hot = env.arena.get_expr(expr);
            match hot.tag {
                ExprTag::MData => expr = ExprId(hot.a),
                ExprTag::Lam if len < bindings.len() => {
                    bindings[len] = actual.get(len).copied().unwrap_or(UNKNOWN);
                    len += 1;
                    expr = ExprId(hot.b);
                }
                ExprTag::Lam => return UNKNOWN,
                ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => break,
            }
        }
        evaluate(env, pool, cutoff, expr, &bindings[..len], budget, depth - 1)
    }
    fn evaluate(
        env: &KernelEnv<'_>, pool: &ExprPool<'_>, cutoff: u32, mut expr: ExprId,
        bindings: &[Value], budget: &mut usize, depth: usize,
    ) -> Value {
        if depth == 0 || *budget == 0 { return UNKNOWN; }
        *budget -= 1;
        let Some(hot) = pool.get_expr(expr) else { return UNKNOWN; };
        match hot.tag {
            ExprTag::BVar => bindings.len().checked_sub(hot.a as usize + 1)
                .map_or(UNKNOWN, |i| bindings[i]),
            ExprTag::Const => {
                let name = NameId(hot.a);
                if env.get_ctor(cutoff, name).is_some_and(|c|
                    c.num_params == 0 && c.num_fields == 0) {
                    Value { used: 0, ctor: Some(name) }
                } else { UNKNOWN }
            }
            ExprTag::MData => evaluate(env, pool, cutoff, ExprId(hot.a), bindings, budget, depth - 1),
            ExprTag::Lam => {
                // Minor arguments are functions of constructor fields. Those
                // binders are local, not parameters of the enclosing wrapper.
                let mut extended = [LOCAL; 64];
                extended[..bindings.len()].copy_from_slice(bindings);
                let mut len = bindings.len();
                loop {
                    if *budget == 0 || len == extended.len() { return UNKNOWN; }
                    *budget -= 1;
                    let Some(h) = pool.get_expr(expr) else { return UNKNOWN; };
                    match h.tag {
                        ExprTag::Lam => { len += 1; expr = ExprId(h.b); }
                        ExprTag::MData => expr = ExprId(h.a),
                        ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => break,
                    }
                }
                evaluate(env, pool, cutoff, expr, &extended[..len], budget, depth - 1)
            }
            ExprTag::App => {
                let application = expr;
                let mut args = [ExprId(0); 64];
                let mut len = 0;
                loop {
                    if *budget == 0 { return UNKNOWN; }
                    *budget -= 1;
                    let Some(h) = pool.get_expr(expr) else { return UNKNOWN; };
                    match h.tag {
                        ExprTag::App if len < args.len() => {
                            args[len] = ExprId(h.b); len += 1; expr = ExprId(h.a);
                        }
                        ExprTag::MData => expr = ExprId(h.a),
                        ExprTag::App => return UNKNOWN,
                        ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => break,
                    }
                }
                args[..len].reverse();
                let Some(head) = pool.get_expr(expr) else { return UNKNOWN; };
                if head.tag != ExprTag::Const {
                    return evaluate(env, pool, cutoff, expr, bindings, budget, depth - 1);
                }
                let name = NameId(head.a);
                if let Some(rec) = env.get_rec(cutoff, name) {
                    let minors = (rec.num_params as usize) + (rec.num_motives as usize);
                    let end = minors + rec.num_minors as usize;
                    let major = end + rec.num_indices as usize;
                    if major >= len || rec.all.len() != 1 || rec.num_motives != 1
                        || !env.get_ind_meta(cutoff, rec.all[0]).is_some_and(|m| !m.is_rec) {
                        return UNKNOWN;
                    }
                    let scrut = evaluate(env, pool, cutoff, args[major], bindings, budget, depth - 1);
                    if let Some(ctor) = scrut.ctor.and_then(|n| env.get_ctor(cutoff, n)) {
                        if ctor.indep_ind == rec.all[0] && ctor.cidx < rec.num_minors {
                            let mut selected = evaluate(env, pool, cutoff,
                                args[minors + ctor.cidx as usize], bindings, budget, depth - 1);
                            selected.used |= scrut.used;
                            return selected;
                        }
                    }
                    let mut result = Value { used: scrut.used, ctor: None };
                    for (i, &minor) in args[minors..end].iter().enumerate() {
                        let branch = evaluate(env, pool, cutoff, minor, bindings, budget, depth - 1);
                        result.used |= branch.used;
                        if i == 0 { result.ctor = branch.ctor; }
                        else if result.ctor != branch.ctor { result.ctor = None; }
                    }
                    result
                } else {
                    let Some(did) = env.get_registered(cutoff, name) else { return UNKNOWN; };
                    let expandable = match env.arena.get_decl(did) {
                        Decl::Definition { hints: ReducibilityHints::Abbrev, .. } => true,
                        Decl::Definition { hints: ReducibilityHints::Regular(_), .. } =>
                            matches!(delta_priority(env, pool, cutoff, application), Some((3, _, _))),
                        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => false,
                    };
                    if !expandable {
                        return UNKNOWN;
                    }
                    let mut actual = [LOCAL; 64];
                    for (i, &arg) in args[..len].iter().enumerate() {
                        actual[i] = evaluate(env, pool, cutoff, arg, bindings, budget, depth - 1);
                    }
                    definition(env, pool, cutoff, did, &actual[..len], budget, depth - 1)
                }
            }
            ExprTag::Sort | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => UNKNOWN,
        }
    }
    let mut actual = [LOCAL; 64];
    if args.len() > actual.len() { return u64::MAX; }
    for (i, &arg) in args.iter().enumerate() {
        // Give each constructor probe its own small budget. A large dead
        // argument cannot consume the wrapper analysis' budget or allocate.
        let ctor = evaluate(env, pool, cutoff, arg, &[], &mut 64, 16).ctor;
        actual[i] = Value { used: 1u64 << i, ctor };
    }
    let tracked = if args.len() == 64 { u64::MAX } else { (1u64 << args.len()) - 1 };
    if actual[..args.len()].iter().all(|v| v.ctor.is_none()) {
        return tracked;
    }
    definition(env, pool, cutoff, did, &actual[..args.len()], &mut 512, 24).used & tracked
}

/// Reducibility priority for Lazy Delta:
/// `Abbrev` > saturated non-recursive eliminator-wrapper `Regular` > `Regular(h)` descending `h`
/// > `Definition(Opaque)`. `Theorem` is never delta-unfolded (matches official Lean 4 kernel).
#[inline]
fn delta_priority(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    term: ExprId,
) -> Option<(u8, u32, u8)> {
    let mut cur = pool.strip_mdata(term);
    let mut spine_len = 0usize;
    let max_steps = pool.arena().expr_hot.len() + pool.scratch_len() + 4;
    let mut head_hot = None;
    for _ in 0..max_steps {
        let hot = pool.get_expr(cur)?;
        match hot.tag {
            ExprTag::App => {
                spine_len += 1;
                cur = pool.strip_mdata(ExprId(hot.a));
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => {
                head_hot = Some(hot);
                break;
            }
        }
    }
    let hot = head_hot?;
    if hot.tag != ExprTag::Const {
        return None;
    }
    let name = NameId(hot.a);
    let non_nat_op = if Some(name) == env.well_known.nat_succ
        || env.well_known.nat_bin_op(name).is_some()
    {
        0
    } else {
        1
    };
    let did = env.get_registered(cutoff, name)?;
    match env.arena.get_decl(did) {
        Decl::Definition {
            hints,
            safety: DefinitionSafety::Safe,
            ..
        } => match hints {
            ReducibilityHints::Abbrev => Some((3, u32::MAX, non_nat_op)),
            ReducibilityHints::Regular(h) => {
                let meta = env.arena.get_decl_meta(did);
                if spine_len >= meta.lam_arity as usize {
                    let mut target = meta.body_head;
                    for hop in 0..=4 {
                        if target == NameId::ANONYMOUS {
                            break;
                        }
                        if let Some(rec) = env.get_rec(cutoff, target) {
                            if rec.all.iter().all(|&ind| {
                                env.get_ind_meta(cutoff, ind)
                                    .is_some_and(|m| !m.is_rec)
                            }) {
                                return Some((3, u32::MAX - 1, non_nat_op));
                            }
                            break;
                        }
                        if hop == 4 {
                            break;
                        }
                        let Some(hop_did) = env.get_registered(cutoff, target) else {
                            break;
                        };
                        if let Decl::Definition {
                            hints: ReducibilityHints::Abbrev,
                            safety: DefinitionSafety::Safe,
                            ..
                        } = env.arena.get_decl(hop_did)
                        {
                            target = env.arena.get_decl_meta(hop_did).body_head;
                        } else {
                            break;
                        }
                    }
                }
                Some((2, *h, non_nat_op))
            }
            ReducibilityHints::Opaque => Some((1, 0, non_nat_op)),
        },
        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => None,
    }
}

/// Cheapness weight for comparing `(a1, a2)` pairs in Constructor / Neutral spines (Defense #5).
fn expr_cheapness(pool: &ExprPool<'_>, env: &KernelEnv<'_>, cutoff: u32, e: ExprId) -> u8 {
    let clean = pool.strip_mdata(e);
    let Some(hot) = pool.get_expr(clean) else {
        return 5;
    };
    match hot.tag {
        ExprTag::LitNat | ExprTag::LitStr | ExprTag::Sort | ExprTag::FVar | ExprTag::BVar => 1,
        ExprTag::Const => {
            if is_unfoldable_def(env, cutoff, NameId(hot.a)) {
                5
            } else {
                1
            }
        }
        ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::Proj => 4,
        ExprTag::App => {
            let mut cur = ExprId(hot.a);
            for _ in 0..32 {
                cur = pool.strip_mdata(cur);
                let Some(ch) = pool.get_expr(cur) else {
                    return 5;
                };
                match ch.tag {
                    ExprTag::App => cur = ExprId(ch.a),
                    ExprTag::FVar | ExprTag::BVar => return 3,
                    ExprTag::Const => {
                        let name = NameId(ch.a);
                        if env.has_ctor(cutoff, name) {
                            return 3;
                        }
                        return 5;
                    }
                    ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData => return 4,
                }
            }
            5
        }
        ExprTag::MData => 4,
    }
}

#[inline(always)]
fn pair_cheap_weight(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    s1: ExprId,
    s2: ExprId,
) -> u8 {
    let w1 = expr_cheapness(pool, env, cutoff, s1);
    let w2 = expr_cheapness(pool, env, cutoff, s2);
    if w1 == 1 && w2 == 1 {
        1
    } else if w1 == 1 || w2 == 1 {
        2
    } else {
        w1.max(w2)
    }
}

fn build_pairs_cheap_first_into(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    args1: &[ExprId],
    args2: &[ExprId],
    pair_buf: &mut Vec<(ExprId, ExprId)>,
) -> PairSliceRef {
    build_pairs_with_prefix_cheap_first_into(pool, env, cutoff, None, args1, args2, pair_buf)
}

fn build_pairs_with_prefix_cheap_first_into(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    prefix: Option<(ExprId, ExprId)>,
    args1: &[ExprId],
    args2: &[ExprId],
    pair_buf: &mut Vec<(ExprId, ExprId)>,
) -> PairSliceRef {
    debug_assert_eq!(args1.len(), args2.len());
    let total = args1.len() + usize::from(prefix.is_some());
    if total == 0 {
        return EMPTY_PAIR_SLICE;
    }
    if total == 1 && prefix.is_none() {
        let s1 = pool.strip_mdata(args1[0]);
        let s2 = pool.strip_mdata(args2[0]);
        if s1 == s2 {
            return EMPTY_PAIR_SLICE;
        }
        let start = u32::try_from(pair_buf.len()).expect("defeq_pair_buf overflow");
        pair_buf.push((args1[0], args2[0]));
        return PairSliceRef { start, len: 1 };
    }

    let get_pair = |idx: usize| -> (ExprId, ExprId) {
        if let Some(p) = prefix {
            if idx == 0 {
                p
            } else {
                (args1[idx - 1], args2[idx - 1])
            }
        } else {
            (args1[idx], args2[idx])
        }
    };

    if total <= 64 {
        let mut weighted = [(0u8, 0usize); 64];
        let mut w_len = 0usize;
        for idx in 0..total {
            let (a1, a2) = get_pair(idx);
            let s1 = pool.strip_mdata(a1);
            let s2 = pool.strip_mdata(a2);
            if s1 == s2 {
                continue;
            }
            let w = pair_cheap_weight(pool, env, cutoff, s1, s2);
            weighted[w_len] = (w, idx);
            w_len += 1;
        }
        if w_len == 0 {
            return EMPTY_PAIR_SLICE;
        }
        weighted[..w_len].sort_unstable_by_key(|&(w, i)| (w, i));
        let start = u32::try_from(pair_buf.len()).expect("defeq_pair_buf overflow");
        for &(_, idx) in &weighted[..w_len] {
            pair_buf.push(get_pair(idx));
        }
        PairSliceRef {
            start,
            len: w_len as u32,
        }
    } else {
        let mut weighted = Vec::with_capacity(total);
        for idx in 0..total {
            let (a1, a2) = get_pair(idx);
            let s1 = pool.strip_mdata(a1);
            let s2 = pool.strip_mdata(a2);
            if s1 == s2 {
                continue;
            }
            let w = pair_cheap_weight(pool, env, cutoff, s1, s2);
            weighted.push((w, idx));
        }
        if weighted.is_empty() {
            return EMPTY_PAIR_SLICE;
        }
        weighted.sort_unstable_by_key(|&(w, i)| (w, i));
        let start = u32::try_from(pair_buf.len()).expect("defeq_pair_buf overflow");
        let len = u32::try_from(weighted.len()).expect("PairSliceRef length overflow");
        for (_, idx) in weighted {
            pair_buf.push(get_pair(idx));
        }
        PairSliceRef { start, len }
    }
}

fn build_interleaved_pairs_cheap_first_into(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    interleaved: &[ExprId],
    pair_buf: &mut Vec<(ExprId, ExprId)>,
) -> PairSliceRef {
    build_pairs_with_prefix_cheap_first_interleaved_into(
        pool,
        env,
        cutoff,
        None,
        interleaved,
        pair_buf,
    )
}

fn build_pairs_with_prefix_cheap_first_interleaved_into(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    first_fixed: Option<(ExprId, ExprId)>,
    interleaved: &[ExprId],
    pair_buf: &mut Vec<(ExprId, ExprId)>,
) -> PairSliceRef {
    debug_assert_eq!(interleaved.len() % 2, 0);
    let n_rest = interleaved.len() / 2;
    if first_fixed.is_none() && n_rest == 0 {
        return EMPTY_PAIR_SLICE;
    }
    let start = u32::try_from(pair_buf.len()).expect("defeq_pair_buf overflow");
    if let Some(p) = first_fixed {
        pair_buf.push(p);
    }
    if n_rest == 1 {
        let a1 = interleaved[0];
        let a2 = interleaved[1];
        if pool.strip_mdata(a1) != pool.strip_mdata(a2) {
            pair_buf.push((a1, a2));
        }
    } else if n_rest <= 64 {
        let mut weighted = [(0u8, 0usize); 64];
        let mut w_len = 0usize;
        for idx in 0..n_rest {
            let a1 = interleaved[idx * 2];
            let a2 = interleaved[idx * 2 + 1];
            let s1 = pool.strip_mdata(a1);
            let s2 = pool.strip_mdata(a2);
            if s1 == s2 {
                continue;
            }
            weighted[w_len] = (pair_cheap_weight(pool, env, cutoff, s1, s2), idx);
            w_len += 1;
        }
        weighted[..w_len].sort_unstable_by_key(|&(w, i)| (w, i));
        for &(_, idx) in &weighted[..w_len] {
            pair_buf.push((interleaved[idx * 2], interleaved[idx * 2 + 1]));
        }
    } else {
        let mut weighted = Vec::with_capacity(n_rest);
        for idx in 0..n_rest {
            let a1 = interleaved[idx * 2];
            let a2 = interleaved[idx * 2 + 1];
            let s1 = pool.strip_mdata(a1);
            let s2 = pool.strip_mdata(a2);
            if s1 == s2 {
                continue;
            }
            weighted.push((pair_cheap_weight(pool, env, cutoff, s1, s2), idx));
        }
        weighted.sort_unstable_by_key(|&(w, i)| (w, i));
        for (_, idx) in weighted {
            pair_buf.push((interleaved[idx * 2], interleaved[idx * 2 + 1]));
        }
    }
    let len = u32::try_from(pair_buf.len() - start as usize).expect("PairSliceRef length overflow");
    if len == 0 {
        EMPTY_PAIR_SLICE
    } else {
        PairSliceRef { start, len }
    }
}

fn try_lit_nat_vs_expr<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    lit_expr: ExprId,
    mut other: ExprId,
) -> Result<Option<DefEqState>, KernelError> {
    let Some(mut n) = tc.pool.get_nat_val(lit_expr) else {
        return Ok(None);
    };
    let mut peeled = false;
    loop {
        let c = tc.pool.strip_mdata(other);
        let Some(hot) = tc.pool.get_expr(c) else {
            break;
        };
        if hot.tag == ExprTag::Const {
            let cname = NameId(hot.a);
            if hot.c == 0
                && Some(cname) == env.well_known.nat_zero
                && env.is_registered(tc.decl_cutoff, cname)
            {
                return Ok(Some(DefEqState::Return(n.is_zero())));
            }
            break;
        }
        if hot.tag == ExprTag::App {
            let fn_clean = tc.pool.strip_mdata(ExprId(hot.a));
            if let Some(fh) = tc.pool.get_expr(fn_clean) {
                let cname = NameId(fh.a);
                if fh.tag == ExprTag::Const
                    && fh.c == 0
                    && Some(cname) == env.well_known.nat_succ
                    && env.is_registered(tc.decl_cutoff, cname)
                {
                    if n.is_zero() {
                        return Ok(Some(DefEqState::Return(false)));
                    }
                    n = n.pred();
                    other = ExprId(hot.b);
                    peeled = true;
                    continue;
                }
            }
        }
        break;
    }
    if peeled {
        let pred = tc.pool.mk_nat(n);
        Ok(Some(DefEqState::CheckPair {
            t1: pred,
            t2: other,
        }))
    } else {
        Ok(None)
    }
}

fn enter_lam_eta<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    lam_expr: ExprId,
    other: ExprId,
    stack: &mut Vec<DefEqFrame>,
) -> Result<DefEqState, KernelError> {
    let Some(lhot) = tc.pool.get_expr(lam_expr) else {
        return Ok(DefEqState::Return(false));
    };
    let dom1 = ExprId(lhot.a);
    let body1 = ExprId(lhot.b);
    let info1 = tc
        .pool
        .get_binder(lam_expr)
        .unwrap_or(ColdBinder {
            name: NameId::ANONYMOUS,
            info: BinderInfo::Default,
        })
        .info;

    // Always `whnf(infer_type(other)?)` before Eta (`eta-ctor-alias`!).
    let other_ty = infer::infer_type(env, tc, other)?;
    let other_ty_w = whnf::whnf(env, tc, other_ty)?;
    let other_ty_whnf = tc.pool.strip_mdata(other_ty_w);
    let Some(ohot) = tc.pool.get_expr(other_ty_whnf) else {
        return Ok(DefEqState::Return(false));
    };
    if ohot.tag != ExprTag::ForallE {
        return Ok(DefEqState::Return(false));
    }
    let dom2 = ExprId(ohot.a);

    if tc.pool.strip_mdata(dom1) == tc.pool.strip_mdata(dom2) {
        let saved_len = tc.local_ctx.len();
        let fv = tc.local_ctx.push_local(dom1, info1);
        let fv_e = tc.pool.mk_fvar(fv);
        let lhs = tc.pool.instantiate_bvar0(body1, fv_e);
        let rhs = tc.pool.mk_app(other, fv_e);
        stack.push(DefEqFrame::RestoreCtx { saved_len });
        Ok(DefEqState::CheckPair { t1: lhs, t2: rhs })
    } else {
        stack.push(DefEqFrame::LamEtaDom {
            dom1,
            body1,
            info1,
            other,
        });
        Ok(DefEqState::CheckPair { t1: dom1, t2: dom2 })
    }
}

fn check_struct_ctor_app(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    e: ExprId,
    expr_buf: &mut Vec<ExprId>,
) -> Result<Option<(NameId, usize, usize)>, KernelError> {
    let Some(cname) = unwrap_spine_head_const(pool, e) else {
        return Ok(None);
    };
    let Some(ctor) = env.get_ctor(cutoff, cname) else {
        return Ok(None);
    };
    let Some(ind_meta) = env.get_ind_meta(cutoff, ctor.indep_ind) else {
        return Ok(None);
    };
    if !ind_meta.structure_eta.eligible
        || ind_meta.structure_eta.is_unit_like
        || ind_meta.structure_eta.ctor_name != Some(cname)
    {
        return Ok(None);
    }
    let mark = expr_buf.len();
    let _ = unwrap_app_spine_into(pool, e, expr_buf)?;
    let end = expr_buf.len();
    if (end - mark)
        != (ind_meta.structure_eta.num_params + ind_meta.structure_eta.num_fields) as usize
    {
        expr_buf.truncate(mark);
        return Ok(None);
    }
    Ok(Some((ctor.indep_ind, mark, end)))
}

fn enter_structure_eta<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    cur1: ExprId,
    cur2: ExprId,
    stack: &mut Vec<DefEqFrame>,
) -> Result<Option<DefEqState>, KernelError> {
    let expr_mark = tc.scratch.expr_buf.len();
    let res = enter_structure_eta_inner(env, tc, cur1, cur2, stack, expr_mark);
    tc.scratch.expr_buf.truncate(expr_mark);
    res
}

fn enter_structure_eta_inner<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    cur1: ExprId,
    cur2: ExprId,
    stack: &mut Vec<DefEqFrame>,
    _expr_mark: usize,
) -> Result<Option<DefEqState>, KernelError> {
    // Fast-path: check constructor shape before calling `infer_type` / `whnf` / `is_prop`!
    let c1 = check_struct_ctor_app(
        &tc.pool,
        env,
        tc.decl_cutoff,
        cur1,
        &mut tc.scratch.expr_buf,
    )?;
    let c2 = check_struct_ctor_app(
        &tc.pool,
        env,
        tc.decl_cutoff,
        cur2,
        &mut tc.scratch.expr_buf,
    )?;

    if let Some((ind_name, a_start, _a_end, non_ctor)) = match (c1, c2) {
        (Some((i1, m1, e1)), None) => Some((i1, m1, e1, cur2)),
        (None, Some((i2, m2, e2))) => Some((i2, m2, e2, cur1)),
        (Some(_), Some(_)) => return Ok(None),
        (None, None) => None,
    } {
        let ty1 = infer::infer_type(env, tc, cur1)?;
        let ty1_w = whnf::whnf(env, tc, ty1)?;
        let ty1_whnf = tc.pool.strip_mdata(ty1_w);
        let t_mark = tc.scratch.expr_buf.len();
        let th1 = unwrap_app_spine_into(&tc.pool, ty1_whnf, &mut tc.scratch.expr_buf)?;
        let targs_len = tc.scratch.expr_buf.len() - t_mark;
        tc.scratch.expr_buf.truncate(t_mark);
        let Some(thot1) = tc.pool.get_expr(th1) else {
            return Ok(None);
        };
        if thot1.tag != ExprTag::Const || NameId(thot1.a) != ind_name {
            return Ok(None);
        }
        let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, ind_name) else {
            return Ok(None);
        };
        if targs_len != ind_meta.num_params as usize {
            return Ok(None);
        }
        let inst_is_prop = infer::is_prop(env, tc, ty1_whnf)?;
        if !ind_meta.structure_eta.can_apply_at_runtime(inst_is_prop) {
            return Ok(None);
        }

        let np = ind_meta.structure_eta.num_params as usize;
        let nf = ind_meta.structure_eta.num_fields as usize;
        let rhs_mark = tc.scratch.expr_buf.len();
        for i in 0..nf {
            let p = tc.pool.mk_proj(ind_name, i as u32, non_ctor);
            tc.scratch.expr_buf.push(p);
        }
        let pairs = build_pairs_cheap_first_into(
            &tc.pool,
            env,
            tc.decl_cutoff,
            &tc.scratch.expr_buf[a_start + np..a_start + np + nf],
            &tc.scratch.expr_buf[rhs_mark..rhs_mark + nf],
            &mut tc.scratch.defeq_pair_buf,
        );

        let ty2 = infer::infer_type(env, tc, cur2)?;
        let ty2_w = whnf::whnf(env, tc, ty2)?;
        let ty2_whnf = tc.pool.strip_mdata(ty2_w);
        if ty1_whnf == ty2_whnf {
            return Ok(Some(enter_and_list_buf(
                pairs,
                &mut tc.scratch.defeq_pair_buf,
                stack,
            )));
        } else {
            stack.push(DefEqFrame::StructEtaType { pairs });
            return Ok(Some(DefEqState::CheckPair {
                t1: ty1_whnf,
                t2: ty2_whnf,
            }));
        }
    }

    // Unit-like (`is_unit_like == true`) 0-field structures:
    // Skip `infer_type` immediately for `Sort`/`Lam`/`ForallE`/`LitNat`/`LitStr`.
    if let Some(h1) = tc.pool.get_expr(cur1) {
        if matches!(
            h1.tag,
            ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LitNat | ExprTag::LitStr
        ) {
            return Ok(None);
        }
    }
    let ty1 = infer::infer_type(env, tc, cur1)?;
    let ty1_clean = tc.pool.strip_mdata(ty1);
    let r_mark = tc.scratch.expr_buf.len();
    let raw_th = unwrap_app_spine_into(&tc.pool, ty1_clean, &mut tc.scratch.expr_buf)?;
    tc.scratch.expr_buf.truncate(r_mark);
    if let Some(rhot) = tc.pool.get_expr(raw_th) {
        match rhot.tag {
            ExprTag::Sort | ExprTag::ForallE => return Ok(None),
            ExprTag::Const => {
                let n = NameId(rhot.a);
                if let Some(m) = env.get_ind_meta(tc.decl_cutoff, n) {
                    if !m.structure_eta.is_unit_like {
                        return Ok(None);
                    }
                } else {
                    let Some(did) = env.get_registered(tc.decl_cutoff, n) else {
                        return Ok(None);
                    };
                    match env.arena.get_decl(did) {
                        Decl::Axiom { .. }
                        | Decl::Opaque { .. }
                        | Decl::Inductive(_)
                        | Decl::Constructor(_)
                        | Decl::Quot {
                            kind: QuotKind::Type | QuotKind::Ctor,
                            ..
                        } => return Ok(None),
                        Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Quot { .. } | Decl::Recursor(_) => {}
                    }
                }
            }
            ExprTag::BVar | ExprTag::App | ExprTag::Lam | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => {}
        }
    }

    let ty1_w = whnf::whnf(env, tc, ty1)?;
    let ty1_whnf = tc.pool.strip_mdata(ty1_w);
    let t_mark = tc.scratch.expr_buf.len();
    let th1 = unwrap_app_spine_into(&tc.pool, ty1_whnf, &mut tc.scratch.expr_buf)?;
    let targs_len = tc.scratch.expr_buf.len() - t_mark;
    tc.scratch.expr_buf.truncate(t_mark);
    let Some(thot1) = tc.pool.get_expr(th1) else {
        return Ok(None);
    };
    if thot1.tag != ExprTag::Const {
        return Ok(None);
    }
    let ind_name = NameId(thot1.a);
    let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, ind_name) else {
        return Ok(None);
    };
    if !ind_meta.structure_eta.is_unit_like
        || !ind_meta.structure_eta.eligible
        || targs_len != ind_meta.num_params as usize
    {
        return Ok(None);
    }
    let inst_is_prop = infer::is_prop(env, tc, ty1_whnf)?;
    if !ind_meta.structure_eta.can_apply_at_runtime(inst_is_prop) {
        return Ok(None);
    }
    let ty2 = infer::infer_type(env, tc, cur2)?;
    let ty2_w = whnf::whnf(env, tc, ty2)?;
    let ty2_whnf = tc.pool.strip_mdata(ty2_w);
    Ok(Some(DefEqState::CheckPair {
        t1: ty1_whnf,
        t2: ty2_whnf,
    }))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::kernel::inductive::{InductiveMetadata, StructureEtaInfo};
    use crate::types::{ConstructorInfo, InductiveInfo, LevelNode, RecursorInfo, RecursorRule};

    fn finalize_arena(mut arena: GlobalArena, decls: Vec<Decl>) -> GlobalArena {
        for d in decls {
            arena.push_decl(d);
        }
        arena
    }

    fn setup_env<'a>(arena: &'a GlobalArena) -> (KernelEnv<'a>, TcState<'a>) {
        let mut env = KernelEnv::new(arena);
        for (i, d) in arena.decls.iter().enumerate() {
            env.registered
                .insert(d.name(), crate::types::DeclId(i as u32));
            match d {
                Decl::Constructor(c) => {
                    env.ctors.insert(c.name, c.clone());
                }
                Decl::Recursor(r) => {
                    env.recs.insert(r.name, r.clone());
                }
                _ => {}
            }
        }
        let tc = TcState::new(arena);
        (env, tc)
    }

    #[test]
    fn defeq_no_union_find_and_proof_irrelevance_prop_only() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);

        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_h1 = arena.intern_name_str(NameId::ANONYMOUS, "h1");
        let n_h2 = arena.intern_name_str(NameId::ANONYMOUS, "h2");
        let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let n_x1 = arena.intern_name_str(NameId::ANONYMOUS, "x1");
        let n_x2 = arena.intern_name_str(NameId::ANONYMOUS, "x2");

        let p_c = arena.intern_const(n_p, &[]);
        let t_c = arena.intern_const(n_t, &[]);

        let arena = finalize_arena(
            arena,
            vec![
                Decl::Axiom { name: n_p, level_params: Box::new([]), ty: prop, is_unsafe: false },
                Decl::Axiom { name: n_h1, level_params: Box::new([]), ty: p_c, is_unsafe: false },
                Decl::Axiom { name: n_h2, level_params: Box::new([]), ty: p_c, is_unsafe: false },
                Decl::Axiom { name: n_t, level_params: Box::new([]), ty: sort1, is_unsafe: false },
                Decl::Axiom { name: n_x1, level_params: Box::new([]), ty: t_c, is_unsafe: false },
                Decl::Axiom { name: n_x2, level_params: Box::new([]), ty: t_c, is_unsafe: false },
            ],
        );
        let (env, mut tc) = setup_env(&arena);

        let h1 = tc.pool.mk_const(n_h1, &[]);
        let h2 = tc.pool.mk_const(n_h2, &[]);
        let x1 = tc.pool.mk_const(n_x1, &[]);
        let x2 = tc.pool.mk_const(n_x2, &[]);

        // `P : Prop` => `h1 ≡ h2` (proof irrelevance)
        assert!(is_def_eq(&env, &mut tc, h1, h2).unwrap());
        // Order-independent exact pair cache hit for `(h2, h1)`
        assert!(is_def_eq(&env, &mut tc, h2, h1).unwrap());

        // `T : Type 0` (`105_proofIrrelevanceBad`) => `x1 ≢ x2`
        assert!(!is_def_eq(&env, &mut tc, x1, x2).unwrap());
    }

    #[test]
    fn defeq_cheap_first_ctor_refutes_without_evaluating_expensive_arg() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_true = arena.intern_name_str(n_bool, "true");
        let n_false = arena.intern_name_str(n_bool, "false");
        let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "Pair");
        let n_pair_mk = arena.intern_name_str(n_pair, "mk");
        let n_slow = arena.intern_name_str(NameId::ANONYMOUS, "slowFn");
        let n_a = arena.intern_name_str(NameId::ANONYMOUS, "a");
        let n_b = arena.intern_name_str(NameId::ANONYMOUS, "b");

        let bool_c = arena.intern_const(n_bool, &[]);
        let pair_c = arena.intern_const(n_pair, &[]);
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let pair_mk_inner = arena.intern_forall(nx, bool_c, pair_c, BinderInfo::Default);
        let pair_mk_ty = arena.intern_forall(nx, bool_c, pair_mk_inner, BinderInfo::Default);
        let slow_ty = arena.intern_forall(nx, bool_c, bool_c, BinderInfo::Default);
        let b0 = arena.intern_bvar(0);
        let slow_val = arena.intern_lam(nx, bool_c, b0, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_bool, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_true,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_false,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_pair, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_pair_mk,
                level_params: Box::new([]),
                ty: pair_mk_ty,
                indep_ind: n_pair,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_slow,
                level_params: Box::new([]),
                ty: slow_ty,
                val: slow_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_slow]),
            },
            Decl::Axiom { name: n_a, level_params: Box::new([]), ty: bool_c, is_unsafe: false },
            Decl::Axiom { name: n_b, level_params: Box::new([]), ty: bool_c, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let pair_mk = tc.pool.mk_const(n_pair_mk, &[]);
        let t_c = tc.pool.mk_const(n_true, &[]);
        let f_c = tc.pool.mk_const(n_false, &[]);
        let slow_c = tc.pool.mk_const(n_slow, &[]);
        let a_c = tc.pool.mk_const(n_a, &[]);
        let b_c = tc.pool.mk_const(n_b, &[]);

        let slow_a = tc.pool.mk_app(slow_c, a_c);
        let slow_b = tc.pool.mk_app(slow_c, b_c);

        // Expensive arg `slow_a` vs `slow_b` is FIRST, cheap arg `false` vs `true` is LAST!
        let p1_a = tc.pool.mk_app(pair_mk, slow_a);
        let p1 = tc.pool.mk_app(p1_a, f_c);
        let p2_b = tc.pool.mk_app(pair_mk, slow_b);
        let p2 = tc.pool.mk_app(p2_b, t_c);
        assert!(!is_def_eq(&env, &mut tc, p1, p2).unwrap());

        // Verify `(slow_a, slow_b)` was NEVER even checked or cached in `defeq_cache`!
        let slow_key = if slow_a.0 <= slow_b.0 {
            (slow_a.0, slow_b.0)
        } else {
            (slow_b.0, slow_a.0)
        };
        assert!(tc.scratch.defeq_cache.get(&slow_key).is_none());
    }

    #[test]
    fn defeq_k_like_checks_indices_strictly_defense_5() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);

        let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_true = arena.intern_name_str(n_bool, "true");
        let n_false = arena.intern_name_str(n_bool, "false");
        let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
        let n_refl = arena.intern_name_str(n_eq, "refl");
        let n_rec = arena.intern_name_str(n_eq, "rec");
        let n_h_bad = arena.intern_name_str(NameId::ANONYMOUS, "hBad");
        let n_h_good = arena.intern_name_str(NameId::ANONYMOUS, "hGood");

        let bool_c = arena.intern_const(n_bool, &[]);
        let true_c = arena.intern_const(n_true, &[]);
        let false_c = arena.intern_const(n_false, &[]);
        let eq_c = arena.intern_const(n_eq, &[]);

        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let eq_ty_inner = arena.intern_forall(nx, bool_c, prop, BinderInfo::Default);
        let eq_ty = arena.intern_forall(nx, bool_c, eq_ty_inner, BinderInfo::Default);
        let b0 = arena.intern_bvar(0);
        let eq_a_tmp = arena.intern_app(eq_c, b0);
        let eq_a_a = arena.intern_app(eq_a_tmp, b0);
        let refl_ty = arena.intern_forall(nx, bool_c, eq_a_a, BinderInfo::Default);

        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);
        let b1 = arena.intern_bvar(1);
        let b3 = arena.intern_bvar(3);
        let eq_b1 = arena.intern_app(eq_c, b1);
        let eq_a_b = arena.intern_app(eq_b1, b0);
        let motive_inner = arena.intern_forall(nx, eq_a_b, sort_u, BinderInfo::Default);
        let motive_ty = arena.intern_forall(nx, bool_c, motive_inner, BinderInfo::Default);
        let refl_c = arena.intern_const(n_refl, &[]);
        let refl_a = arena.intern_app(refl_c, b1);
        let m_refl_0 = arena.intern_app(b0, b1);
        let m_refl_ty = arena.intern_app(m_refl_0, refl_a);
        let eq_b3 = arena.intern_app(eq_c, b3);
        let eq_a_b3 = arena.intern_app(eq_b3, b0);
        let res_0 = arena.intern_app(b3, b1);
        let res_ty = arena.intern_app(res_0, b0);
        let rec_t4 = arena.intern_forall(nx, eq_a_b3, res_ty, BinderInfo::Default);
        let rec_t3 = arena.intern_forall(nx, bool_c, rec_t4, BinderInfo::Default);
        let rec_t2 = arena.intern_forall(nx, m_refl_ty, rec_t3, BinderInfo::Default);
        let rec_t1 = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);
        let rec_ty = arena.intern_forall(nx, bool_c, rec_t1, BinderInfo::Default);
        let rule_l2 = arena.intern_lam(nx, m_refl_ty, b0, BinderInfo::Default);
        let rule_l1 = arena.intern_lam(nx, motive_ty, rule_l2, BinderInfo::Default);
        let rule_rhs = arena.intern_lam(nx, bool_c, rule_l1, BinderInfo::Default);

        let eq_t = arena.intern_app(eq_c, true_c);
        let eq_t_f = arena.intern_app(eq_t, false_c);
        let eq_t_t = arena.intern_app(eq_t, true_c);

        let decls = vec![
            Decl::Axiom { name: n_bool, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_true,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_false,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_eq, level_params: Box::new([]), ty: eq_ty, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_refl,
                level_params: Box::new([]),
                ty: refl_ty,
                indep_ind: n_eq,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_rec,
                level_params: Box::new([nu]),
                ty: rec_ty,
                all: Box::new([n_eq]),
                num_params: 1,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_refl,
                    nfields: 0,
                    rhs: rule_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_h_bad, level_params: Box::new([]), ty: eq_t_f, is_unsafe: false },
            Decl::Axiom { name: n_h_good, level_params: Box::new([]), ty: eq_t_t, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let rec_c = tc.pool.mk_const(n_rec, &[l1]);
        let eq_tc = tc.pool.mk_app(eq_c, true_c);
        let eq_tc_b0 = tc.pool.mk_app(eq_tc, b0);
        let motive_inner = tc.pool.mk_lam(nx, eq_tc_b0, bool_c, BinderInfo::Default);
        let motive = tc.pool.mk_lam(nx, bool_c, motive_inner, BinderInfo::Default);

        let rb1 = tc.pool.mk_app(rec_c, true_c);
        let rb2 = tc.pool.mk_app(rb1, motive);
        let rb3 = tc.pool.mk_app(rb2, true_c);
        let rb4 = tc.pool.mk_app(rb3, false_c);
        let h_bad_c = tc.pool.mk_const(n_h_bad, &[]);
        let rec_bad = tc.pool.mk_app(rb4, h_bad_c);
        assert!(!is_def_eq(&env, &mut tc, rec_bad, true_c).unwrap());

        let rg4 = tc.pool.mk_app(rb3, true_c);
        let h_good_c = tc.pool.mk_const(n_h_good, &[]);
        let rec_good = tc.pool.mk_app(rg4, h_good_c);
        assert!(is_def_eq(&env, &mut tc, rec_good, true_c).unwrap());
    }

    #[test]
    fn defeq_structure_eta_and_lam_eta_and_positive_only_def_shortcut() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_unit = arena.intern_name_str(NameId::ANONYMOUS, "MyUnit");
        let n_unit_mk = arena.intern_name_str(n_unit, "mk");
        let n_u1 = arena.intern_name_str(NameId::ANONYMOUS, "u1");
        let n_u2 = arena.intern_name_str(NameId::ANONYMOUS, "u2");

        let n_fn = arena.intern_name_str(NameId::ANONYMOUS, "constTrue");
        let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_true = arena.intern_name_str(n_bool, "true");
        let n_false = arena.intern_name_str(n_bool, "false");
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");

        let unit_c = arena.intern_const(n_unit, &[]);
        let bool_c = arena.intern_const(n_bool, &[]);
        let true_c = arena.intern_const(n_true, &[]);
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let bool_to_bool = arena.intern_forall(nx, bool_c, bool_c, BinderInfo::Default);
        let const_true_val = arena.intern_lam(nx, bool_c, true_c, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_unit, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_unit_mk,
                level_params: Box::new([]),
                ty: unit_c,
                indep_ind: n_unit,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_u1, level_params: Box::new([]), ty: unit_c, is_unsafe: false },
            Decl::Axiom { name: n_u2, level_params: Box::new([]), ty: unit_c, is_unsafe: false },
            Decl::Axiom { name: n_bool, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_true, level_params: Box::new([]), ty: bool_c, is_unsafe: false },
            Decl::Axiom { name: n_false, level_params: Box::new([]), ty: bool_c, is_unsafe: false },
            Decl::Definition {
                name: n_fn,
                level_params: Box::new([]),
                ty: bool_to_bool,
                val: const_true_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_fn]),
            },
            Decl::Axiom { name: n_f, level_params: Box::new([]), ty: bool_to_bool, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_unit,
            InductiveMetadata {
                name: n_unit,
                level_params: Box::new([]),
                all: Box::new([n_unit]),
                ctors: Box::new([n_unit_mk]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
                can_elim_to_type: true,
                is_k: false,
                is_unsafe: false,
                structure_eta: StructureEtaInfo {
                    eligible: true,
                    ctor_name: Some(n_unit_mk),
                    num_params: 0,
                    num_fields: 0,
                    is_unit_like: true,
                },
            },
        );

        let u1 = tc.pool.mk_const(n_u1, &[]);
        let u2 = tc.pool.mk_const(n_u2, &[]);
        assert!(is_def_eq(&env, &mut tc, u1, u2).unwrap());

        let f_c = tc.pool.mk_const(n_f, &[]);
        let b0 = tc.pool.mk_bvar(0);
        let f_b0 = tc.pool.mk_app(f_c, b0);
        let eta_f = tc.pool.mk_lam(nx, bool_c, f_b0, BinderInfo::Default);
        assert!(is_def_eq(&env, &mut tc, eta_f, f_c).unwrap());

        let fn_c = tc.pool.mk_const(n_fn, &[]);
        let false_c = tc.pool.mk_const(n_false, &[]);
        let f_true = tc.pool.mk_app(f_c, true_c);
        let f_false = tc.pool.mk_app(f_c, false_c);
        let lhs = tc.pool.mk_app(fn_c, f_true);
        let rhs = tc.pool.mk_app(fn_c, f_false);
        assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());
    }

    #[test]
    fn defeq_deep_church_chain_no_stack_overflow() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idT");

        let t_c = arena.intern_const(n_t, &[]);
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "v");
        let t_to_t = arena.intern_forall(nx, t_c, t_c, BinderInfo::Default);
        let b0 = arena.intern_bvar(0);
        let id_val = arena.intern_lam(nx, t_c, b0, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_t, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_f, level_params: Box::new([]), ty: t_to_t, is_unsafe: false },
            Decl::Axiom { name: n_x, level_params: Box::new([]), ty: t_c, is_unsafe: false },
            Decl::Definition {
                name: n_id,
                level_params: Box::new([]),
                ty: t_to_t,
                val: id_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let f_c = tc.pool.mk_const(n_f, &[]);
        let x_c = tc.pool.mk_const(n_x, &[]);
        let id_c = tc.pool.mk_const(n_id, &[]);

        // Build two 10,000-deep right-nested Church chains differing only at the bottom (`x` vs `idT x`).
        let mut lhs = x_c;
        let mut rhs = tc.pool.mk_app(id_c, x_c);
        for _ in 0..10_000 {
            lhs = tc.pool.mk_app(f_c, lhs);
            rhs = tc.pool.mk_app(f_c, rhs);
        }
        assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());
    }

    #[test]
    fn defeq_type_and_prop_singleton_rec_reduction() {
        // Test both:
        // 1. A `Prop` subsingleton with 1 `Prop` field (`can_elim_to_type = true`, `is_k = false`)
        //    eliminating into `Type` (`Sort 1`) on `Sub.mk p`.
        // 2. A `Type` singleton (`Sort 1`, 1 ctor, 0 fields, `is_k = false`) eliminating into `Type`
        //    on `Unit.mk`.
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);

        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_hp = arena.intern_name_str(NameId::ANONYMOUS, "hp");
        let n_sub = arena.intern_name_str(NameId::ANONYMOUS, "PropSub");
        let n_sub_mk = arena.intern_name_str(n_sub, "mk");
        let n_sub_rec = arena.intern_name_str(n_sub, "rec");
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "a");

        let p_c = arena.intern_const(n_p, &[]);
        let hp_c = arena.intern_const(n_hp, &[]);
        let sub_c = arena.intern_const(n_sub, &[]);
        let sub_mk_c = arena.intern_const(n_sub_mk, &[]);
        let nat_c = arena.intern_const(n_nat, &[]);
        let x_c = arena.intern_const(n_x, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);

        let sub_mk_ty = arena.intern_forall(nx, p_c, sub_c, BinderInfo::Default);
        let motive_ty = arena.intern_forall(nx, sub_c, sort_u, BinderInfo::Default);
        let mk_b0 = arena.intern_app(sub_mk_c, b0);
        let m_mk_b0 = arena.intern_app(b1, mk_b0);
        let minor_ty = arena.intern_forall(nx, p_c, m_mk_b0, BinderInfo::Default);
        let m_b0 = arena.intern_app(b1, b0);
        let rec_t3 = arena.intern_forall(nx, sub_c, m_b0, BinderInfo::Default);
        let rec_t2 = arena.intern_forall(nx, minor_ty, rec_t3, BinderInfo::Default);
        let sub_rec_ty = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);

        // rule_rhs: fun motive minor (h : P) => minor h
        let app_mh = arena.intern_app(b1, b0);
        let r_l3 = arena.intern_lam(nx, p_c, app_mh, BinderInfo::Default);
        let r_l2 = arena.intern_lam(nx, minor_ty, r_l3, BinderInfo::Default);
        let sub_rule_rhs = arena.intern_lam(nx, motive_ty, r_l2, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_p, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Axiom { name: n_hp, level_params: Box::new([]), ty: p_c, is_unsafe: false },
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_x, level_params: Box::new([]), ty: nat_c, is_unsafe: false },
            Decl::Axiom { name: n_sub, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_sub_mk,
                level_params: Box::new([]),
                ty: sub_mk_ty,
                indep_ind: n_sub,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_sub_rec,
                level_params: Box::new([nu]),
                ty: sub_rec_ty,
                all: Box::new([n_sub]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_sub_mk,
                    nfields: 1,
                    rhs: sub_rule_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }),
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let rec_c = tc.pool.mk_const(n_sub_rec, &[l1]);
        let motive = tc.pool.mk_lam(nx, sub_c, nat_c, BinderInfo::Default);
        let minor = tc.pool.mk_lam(nx, p_c, x_c, BinderInfo::Default);
        let major = tc.pool.mk_app(sub_mk_c, hp_c);
        let r1 = tc.pool.mk_app(rec_c, motive);
        let r2 = tc.pool.mk_app(r1, minor);
        let rec_app = tc.pool.mk_app(r2, major);
        assert!(is_def_eq(&env, &mut tc, rec_app, x_c).unwrap());
    }

    #[test]
    fn defeq_rec_shortcut_congruence_and_fallback() {
        // Test:
        // 1. Positive `RecShortcutArgs` on `Nat.rec` with `LitNat(10_000_000)` and defeq args
        //    (`idN 0` vs `0`) succeeds in O(1) without unrolling 10M recursor steps.
        // 2. Fallback to `whnf_core` when `RecShortcutArgs` fails: `Nat.rec motive 0 step 2`
        //    vs `Nat.succ (Nat.succ 0)` when `step = fun _ ih => Nat.succ ih` reduces via fallback.
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_rec = arena.intern_name_str(n_nat, "rec");
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");

        let nat_c = arena.intern_const(n_nat, &[]);
        let zero_c = arena.intern_const(n_zero, &[]);
        let succ_c = arena.intern_const(n_succ, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let b3 = arena.intern_bvar(3);

        let succ_ty = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let motive_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
        let z_ty = arena.intern_app(b0, zero_c);
        let succ_b0 = arena.intern_app(succ_c, b0);
        let m_succ_b0 = arena.intern_app(b2, succ_b0);
        let m_b1 = arena.intern_app(b1, b0);
        let s_inner = arena.intern_forall(ny, m_b1, m_succ_b0, BinderInfo::Default);
        let s_ty = arena.intern_forall(nx, nat_c, s_inner, BinderInfo::Default);
        let m_b0 = arena.intern_app(b2, b0);
        let rec_t4 = arena.intern_forall(nx, nat_c, m_b0, BinderInfo::Default);
        let rec_t3 = arena.intern_forall(nx, s_ty, rec_t4, BinderInfo::Default);
        let rec_t2 = arena.intern_forall(nx, z_ty, rec_t3, BinderInfo::Default);
        let rec_ty = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);

        // zero rhs: fun motive z s => z
        let z_r3 = arena.intern_lam(nx, s_ty, b1, BinderInfo::Default);
        let z_r2 = arena.intern_lam(nx, z_ty, z_r3, BinderInfo::Default);
        let zero_rhs = arena.intern_lam(nx, motive_ty, z_r2, BinderInfo::Default);

        // succ rhs: fun motive z s k => s k (Nat.rec motive z s k)
        let rec_u = arena.intern_const(n_rec, &[lu]);
        let r_a1 = arena.intern_app(rec_u, b3);
        let r_a2 = arena.intern_app(r_a1, b2);
        let r_a3 = arena.intern_app(r_a2, b1);
        let r_a4 = arena.intern_app(r_a3, b0);
        let s_k = arena.intern_app(b1, b0);
        let s_app = arena.intern_app(s_k, r_a4);
        let s_r4 = arena.intern_lam(nx, nat_c, s_app, BinderInfo::Default);
        let s_r3 = arena.intern_lam(nx, s_ty, s_r4, BinderInfo::Default);
        let s_r2 = arena.intern_lam(nx, z_ty, s_r3, BinderInfo::Default);
        let succ_rhs = arena.intern_lam(nx, motive_ty, s_r2, BinderInfo::Default);

        let id_ty = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let id_val = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);

        let decls = vec![
            Decl::Inductive(InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: succ_ty,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_rec,
                level_params: Box::new([nu]),
                ty: rec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_zero,
                        nfields: 0,
                        rhs: zero_rhs,
                    },
                    RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: succ_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_id,
                level_params: Box::new([]),
                ty: id_ty,
                val: id_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let rec_1 = tc.pool.mk_const(n_rec, &[l1]);
        let motive = tc.pool.mk_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let succ_b0_pool = tc.pool.mk_app(succ_c, b0);
        let step_inner = tc.pool.mk_lam(ny, nat_c, succ_b0_pool, BinderInfo::Default);
        let step = tc.pool.mk_lam(nx, nat_c, step_inner, BinderInfo::Default);
        let id_c = tc.pool.mk_const(n_id, &[]);
        let lit_zero = tc.pool.mk_nat_u64(0);
        let id_zero = tc.pool.mk_app(id_c, lit_zero);
        let big_n = tc.pool.mk_nat_u64(10_000_000);

        let lhs1 = tc.pool.mk_app(rec_1, motive);
        let lhs2 = tc.pool.mk_app(lhs1, lit_zero);
        let lhs3 = tc.pool.mk_app(lhs2, step);
        let lhs = tc.pool.mk_app(lhs3, big_n);

        let rhs1 = tc.pool.mk_app(rec_1, motive);
        let rhs2 = tc.pool.mk_app(rhs1, id_zero);
        let rhs3 = tc.pool.mk_app(rhs2, step);
        let rhs = tc.pool.mk_app(rhs3, big_n);

        // Positive `RecShortcutArgs` O(1) congruence on `10_000_000`
        assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());

        // Fallback to `whnf_core` when `RecShortcutArgs` fails: `Nat.rec ... 0 step 2 =?= 2`
        let lit2 = tc.pool.mk_nat_u64(2);
        let f1 = tc.pool.mk_app(rec_1, motive);
        let f2 = tc.pool.mk_app(f1, lit_zero);
        let f3 = tc.pool.mk_app(f2, step);
        let rec_two = tc.pool.mk_app(f3, lit2);
        assert!(is_def_eq(&env, &mut tc, rec_two, lit2).unwrap());
    }

    #[test]
    fn defeq_unit_like_eta_symmetric_under_recursor_type() {
        // Gate 2 regression test:
        // If `x : Bool.rec.{1} (fun _ => Type 0) MyUnit Nat Bool.true` and `y : MyUnit` (or `MyUnit.mk`),
        // `is_def_eq(x, y)` MUST NOT bail out before `whnf(ty1)` on `Decl::Recursor`, and both
        // `is_def_eq(x, MyUnit.mk)` / `is_def_eq(MyUnit.mk, x)` and `is_def_eq(x, y)` / `is_def_eq(y, x)`
        // must return `Ok(true)` symmetrically on the same `TcState` (no cache poisoning).
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let l2 = arena.intern_level(LevelNode::Succ(l1));
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);

        let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_true = arena.intern_name_str(n_bool, "true");
        let n_false = arena.intern_name_str(n_bool, "false");
        let n_brec = arena.intern_name_str(n_bool, "rec");
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_unit = arena.intern_name_str(NameId::ANONYMOUS, "MyUnit");
        let n_unit_mk = arena.intern_name_str(n_unit, "mk");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "b");

        let bool_c = arena.intern_const(n_bool, &[]);
        let true_c = arena.intern_const(n_true, &[]);
        let nat_c = arena.intern_const(n_nat, &[]);
        let unit_c = arena.intern_const(n_unit, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b3 = arena.intern_bvar(3);

        // Build `Bool.rec`
        let motive_ty = arena.intern_forall(nx, bool_c, sort_u, BinderInfo::Default);
        let t_ty = arena.intern_app(b0, true_c);
        let false_c = arena.intern_const(n_false, &[]);
        let f_ty = arena.intern_app(b1, false_c);
        let m_b0 = arena.intern_app(b3, b0);
        let rec_t4 = arena.intern_forall(nx, bool_c, m_b0, BinderInfo::Default);
        let rec_t3 = arena.intern_forall(nx, f_ty, rec_t4, BinderInfo::Default);
        let rec_t2 = arena.intern_forall(nx, t_ty, rec_t3, BinderInfo::Default);
        let brec_ty = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);

        // rhs_true: fun motive t f => t
        let rt_l3 = arena.intern_lam(nx, f_ty, b1, BinderInfo::Default);
        let rt_l2 = arena.intern_lam(nx, t_ty, rt_l3, BinderInfo::Default);
        let rhs_true = arena.intern_lam(nx, motive_ty, rt_l2, BinderInfo::Default);
        // rhs_false: fun motive t f => f
        let rf_l3 = arena.intern_lam(nx, f_ty, b0, BinderInfo::Default);
        let rf_l2 = arena.intern_lam(nx, t_ty, rf_l3, BinderInfo::Default);
        let rhs_false = arena.intern_lam(nx, motive_ty, rf_l2, BinderInfo::Default);

        // `x : Bool.rec.{2} (fun _ => Type 0) MyUnit Nat Bool.true`
        let brec_2 = arena.intern_const(n_brec, &[l2]);
        let rec_motive = arena.intern_lam(nx, bool_c, sort1, BinderInfo::Default);
        let r_a1 = arena.intern_app(brec_2, rec_motive);
        let r_a2 = arena.intern_app(r_a1, unit_c);
        let r_a3 = arena.intern_app(r_a2, nat_c);
        let x_ty = arena.intern_app(r_a3, true_c);

        let decls = vec![
            Decl::Inductive(InductiveInfo {
                name: n_bool,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_bool]),
                ctors: Box::new([n_true, n_false]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_true,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_false,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_brec,
                level_params: Box::new([nu]),
                ty: brec_ty,
                all: Box::new([n_bool]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule { ctor: n_true, nfields: 0, rhs: rhs_true },
                    RecursorRule { ctor: n_false, nfields: 0, rhs: rhs_false },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Inductive(InductiveInfo {
                name: n_unit,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_unit]),
                ctors: Box::new([n_unit_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_unit_mk,
                level_params: Box::new([]),
                ty: unit_c,
                indep_ind: n_unit,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_x, level_params: Box::new([]), ty: x_ty, is_unsafe: false },
            Decl::Axiom { name: n_y, level_params: Box::new([]), ty: unit_c, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_unit,
            InductiveMetadata {
                name: n_unit,
                level_params: Box::new([]),
                all: Box::new([n_unit]),
                ctors: Box::new([n_unit_mk]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
                can_elim_to_type: true,
                is_k: false,
                is_unsafe: false,
                structure_eta: StructureEtaInfo {
                    eligible: true,
                    ctor_name: Some(n_unit_mk),
                    num_params: 0,
                    num_fields: 0,
                    is_unit_like: true,
                },
            },
        );

        let x = tc.pool.mk_const(n_x, &[]);
        let y = tc.pool.mk_const(n_y, &[]);
        let unit_mk = tc.pool.mk_const(n_unit_mk, &[]);

        // Run `x` on the LEFT first so any premature bailout would poison `defeq_cache`!
        assert!(is_def_eq(&env, &mut tc, x, unit_mk).unwrap());
        assert!(is_def_eq(&env, &mut tc, unit_mk, x).unwrap());
        assert!(is_def_eq(&env, &mut tc, x, y).unwrap());
        assert!(is_def_eq(&env, &mut tc, y, x).unwrap());
    }

    #[test]
    fn defeq_p4b_proj_shortcut_positive_and_fallback_to_reduction() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_nat_zero = arena.intern_name_str(n_nat, "zero");
        let n_nat_succ = arena.intern_name_str(n_nat, "succ");
        let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "Pair");
        let n_pair_mk = arena.intern_name_str(n_pair, "mk");
        let n_pair_fn = arena.intern_name_str(NameId::ANONYMOUS, "PairFn");
        let n_pair_fn_mk = arena.intern_name_str(n_pair_fn, "mk");
        let n_id_nat = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
        let n_id_pair = arena.intern_name_str(NameId::ANONYMOUS, "idPair");
        let n_id_pair_fn = arena.intern_name_str(NameId::ANONYMOUS, "idPairFn");
        let n_pair_a = arena.intern_name_str(NameId::ANONYMOUS, "pairA");
        let n_pair_b = arena.intern_name_str(NameId::ANONYMOUS, "pairB");
        let n_pair_fn_a = arena.intern_name_str(NameId::ANONYMOUS, "pairFnA");
        let n_pair_fn_b = arena.intern_name_str(NameId::ANONYMOUS, "pairFnB");
        let n_ax_pair = arena.intern_name_str(NameId::ANONYMOUS, "axPair");
        let n_ax_pair_fn = arena.intern_name_str(NameId::ANONYMOUS, "axPairFn");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let nat_c = arena.intern_const(n_nat, &[]);
        let pair_c = arena.intern_const(n_pair, &[]);
        let pair_mk_c = arena.intern_const(n_pair_mk, &[]);
        let pair_fn_c = arena.intern_const(n_pair_fn, &[]);
        let pair_fn_mk_c = arena.intern_const(n_pair_fn_mk, &[]);
        let b0 = arena.intern_bvar(0);

        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let pair_mk_inner = arena.intern_forall(nx, nat_c, pair_c, BinderInfo::Default);
        let pair_mk_ty = arena.intern_forall(nx, nat_c, pair_mk_inner, BinderInfo::Default);
        let pair_fn_mk_inner = arena.intern_forall(nx, nat_c, pair_fn_c, BinderInfo::Default);
        let pair_fn_mk_ty =
            arena.intern_forall(nx, nat_to_nat, pair_fn_mk_inner, BinderInfo::Default);

        let pair_to_pair = arena.intern_forall(nx, pair_c, pair_c, BinderInfo::Default);
        let pair_fn_to_pair_fn =
            arena.intern_forall(nx, pair_fn_c, pair_fn_c, BinderInfo::Default);
        let id_nat_val = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
        let id_pair_val = arena.intern_lam(nx, pair_c, b0, BinderInfo::Default);
        let id_pair_fn_val = arena.intern_lam(nx, pair_fn_c, b0, BinderInfo::Default);

        let lit7 = arena.intern_nat_u64(7);
        let lit1 = arena.intern_nat_u64(1);
        let lit2 = arena.intern_nat_u64(2);
        let id_nat_c_arena = arena.intern_const(n_id_nat, &[]);
        let id_nat_1 = arena.intern_app(id_nat_c_arena, lit1);
        let id_nat_2 = arena.intern_app(id_nat_c_arena, lit2);

        let pair_7 = arena.intern_app(pair_mk_c, lit7);
        let pair_7_1 = arena.intern_app(pair_7, id_nat_1);
        let pair_7_2 = arena.intern_app(pair_7, id_nat_2);
        let nat_id_lam = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
        let pair_fn_lam = arena.intern_app(pair_fn_mk_c, nat_id_lam);
        let pair_fn_1 = arena.intern_app(pair_fn_lam, lit1);
        let pair_fn_2 = arena.intern_app(pair_fn_lam, lit2);

        let decls = vec![
            Decl::Inductive(InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_nat_zero, n_nat_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_nat_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_nat_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_pair,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_pair]),
                ctors: Box::new([n_pair_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_pair_mk,
                level_params: Box::new([]),
                ty: pair_mk_ty,
                indep_ind: n_pair,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_pair_fn,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_pair_fn]),
                ctors: Box::new([n_pair_fn_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_pair_fn_mk,
                level_params: Box::new([]),
                ty: pair_fn_mk_ty,
                indep_ind: n_pair_fn,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_id_nat,
                level_params: Box::new([]),
                ty: nat_to_nat,
                val: id_nat_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id_nat]),
            },
            Decl::Definition {
                name: n_id_pair,
                level_params: Box::new([]),
                ty: pair_to_pair,
                val: id_pair_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id_pair]),
            },
            Decl::Definition {
                name: n_id_pair_fn,
                level_params: Box::new([]),
                ty: pair_fn_to_pair_fn,
                val: id_pair_fn_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id_pair_fn]),
            },
            Decl::Definition {
                name: n_pair_a,
                level_params: Box::new([]),
                ty: pair_c,
                val: pair_7_1,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_pair_a]),
            },
            Decl::Definition {
                name: n_pair_b,
                level_params: Box::new([]),
                ty: pair_c,
                val: pair_7_2,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_pair_b]),
            },
            Decl::Definition {
                name: n_pair_fn_a,
                level_params: Box::new([]),
                ty: pair_fn_c,
                val: pair_fn_1,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_pair_fn_a]),
            },
            Decl::Definition {
                name: n_pair_fn_b,
                level_params: Box::new([]),
                ty: pair_fn_c,
                val: pair_fn_2,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_pair_fn_b]),
            },
            Decl::Axiom { name: n_ax_pair, level_params: Box::new([]), ty: pair_c, is_unsafe: false },
            Decl::Axiom { name: n_ax_pair_fn, level_params: Box::new([]), ty: pair_fn_c, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_pair,
            InductiveMetadata {
                name: n_pair,
                level_params: Box::new([]),
                all: Box::new([n_pair]),
                ctors: Box::new([n_pair_mk]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
                can_elim_to_type: true,
                is_k: false,
                is_unsafe: false,
                structure_eta: StructureEtaInfo {
                    eligible: true,
                    ctor_name: Some(n_pair_mk),
                    num_params: 0,
                    num_fields: 2,
                    is_unit_like: false,
                },
            },
        );
        env.ind_metas.insert(
            n_pair_fn,
            InductiveMetadata {
                name: n_pair_fn,
                level_params: Box::new([]),
                all: Box::new([n_pair_fn]),
                ctors: Box::new([n_pair_fn_mk]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
                can_elim_to_type: true,
                is_k: false,
                is_unsafe: false,
                structure_eta: StructureEtaInfo {
                    eligible: true,
                    ctor_name: Some(n_pair_fn_mk),
                    num_params: 0,
                    num_fields: 2,
                    is_unit_like: false,
                },
            },
        );

        let id_nat_c = tc.pool.mk_const(n_id_nat, &[]);
        let id_pair_c = tc.pool.mk_const(n_id_pair, &[]);
        let id_pair_fn_c = tc.pool.mk_const(n_id_pair_fn, &[]);
        let pair_a_c = tc.pool.mk_const(n_pair_a, &[]);
        let pair_b_c = tc.pool.mk_const(n_pair_b, &[]);
        let pair_fn_a_c = tc.pool.mk_const(n_pair_fn_a, &[]);
        let pair_fn_b_c = tc.pool.mk_const(n_pair_fn_b, &[]);
        let ax_pair_c = tc.pool.mk_const(n_ax_pair, &[]);
        let ax_pair_fn_c = tc.pool.mk_const(n_ax_pair_fn, &[]);

        // 1. Positive `ProjShortcutArgs` on `(idPair axPair).0 =?= axPair.0`:
        //    proves equality without calling `whnf` on either `Proj`.
        let s1 = tc.pool.mk_app(id_pair_c, ax_pair_c);
        let p1 = tc.pool.mk_proj(n_pair, 0, s1);
        let p2 = tc.pool.mk_proj(n_pair, 0, ax_pair_c);
        assert!(is_def_eq(&env, &mut tc, p1, p2).unwrap());
        let s_key = if s1.0 <= ax_pair_c.0 {
            (s1.0, ax_pair_c.0)
        } else {
            (ax_pair_c.0, s1.0)
        };
        assert_eq!(tc.scratch.defeq_cache.get(&s_key), Some(&true));
        assert!(tc.scratch.whnf_cache.get(&p1.0).is_none());
        assert!(tc.scratch.whnf_cache.get(&p2.0).is_none());

        // 2. Positive `ProjShortcutArgs` with outer `args`:
        //    `((idPairFn axPairFn).0 (idNat 42)) =?= (axPairFn.0 42)`.
        let lit42 = tc.pool.mk_nat_u64(42);
        let id_42 = tc.pool.mk_app(id_nat_c, lit42);
        let id_pair_fn_a = tc.pool.mk_app(id_pair_fn_c, ax_pair_fn_c);
        let pf_head1 = tc.pool.mk_proj(n_pair_fn, 0, id_pair_fn_a);
        let pf_head2 = tc.pool.mk_proj(n_pair_fn, 0, ax_pair_fn_c);
        let pf_app1 = tc.pool.mk_app(pf_head1, id_42);
        let pf_app2 = tc.pool.mk_app(pf_head2, lit42);
        assert!(is_def_eq(&env, &mut tc, pf_app1, pf_app2).unwrap());
        assert!(tc.scratch.whnf_cache.get(&pf_head1.0).is_none());
        assert!(tc.scratch.whnf_cache.get(&pf_head2.0).is_none());

        // 3. Multi-field ctor-head skip (`proj-lazy-struct`): `pairA.0 =?= pairB.0` where
        //    `pairA = Pair.mk 7 (idNat 1)` and `pairB = Pair.mk 7 (idNat 2)` skips `ProjShortcutArgs`,
        //    reduces both `Proj`s to `7` (`true`), and NEVER compares `(idNat 1, idNat 2)`.
        let fb1 = tc.pool.mk_proj(n_pair, 0, pair_a_c);
        let fb2 = tc.pool.mk_proj(n_pair, 0, pair_b_c);
        assert!(is_def_eq(&env, &mut tc, fb1, fb2).unwrap());
        let discarded_key = if id_nat_1.0 <= id_nat_2.0 {
            (id_nat_1.0, id_nat_2.0)
        } else {
            (id_nat_2.0, id_nat_1.0)
        };
        assert!(tc.scratch.defeq_cache.get(&discarded_key).is_none());

        // 4. Multi-field ctor-head skip with outer `args`: `(pairFnA.0 42) =?= (pairFnB.0 42)`.
        let fa1_proj = tc.pool.mk_proj(n_pair_fn, 0, pair_fn_a_c);
        let fa2_proj = tc.pool.mk_proj(n_pair_fn, 0, pair_fn_b_c);
        let fa1 = tc.pool.mk_app(fa1_proj, lit42);
        let fa2 = tc.pool.mk_app(fa2_proj, lit42);
        assert!(is_def_eq(&env, &mut tc, fa1, fa2).unwrap());

        // 5. True `ProjShortcutArgs` false-fallback-to-reduction:
        //    `(idPair pairA).0 =?= (idPair pairB).0`: neither head reduces directly to `Pair.mk`,
        //    so `ProjShortcutArgs` runs, gets `false` on `idPair pairA =?= idPair pairB`,
        //    falls back to `ContinueLazyDelta`, reduces both `Proj`s to `7`, and returns `true`.
        let w1 = tc.pool.mk_app(id_pair_c, pair_a_c);
        let w2 = tc.pool.mk_app(id_pair_c, pair_b_c);
        let wb1 = tc.pool.mk_proj(n_pair, 0, w1);
        let wb2 = tc.pool.mk_proj(n_pair, 0, w2);
        assert!(is_def_eq(&env, &mut tc, wb1, wb2).unwrap());

        // 6. Truly unequal projection fields: `pairA.1 =?= pairB.1` (`1 ≢ 2`) returns `false`.
        let neq1 = tc.pool.mk_proj(n_pair, 1, pair_a_c);
        let neq2 = tc.pool.mk_proj(n_pair, 1, pair_b_c);
        assert!(!is_def_eq(&env, &mut tc, neq1, neq2).unwrap());
    }

    #[test]
    fn defeq_p3b_is_ground_value_non_eta_ctor_app_and_nat_shortcut() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_add_impl = arena.intern_name_str(NameId::ANONYMOUS, "addImpl");
        let n_id_nat = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "MyPair");
        let n_pair_mk = arena.intern_name_str(n_pair, "mk");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "a");

        let nat_c = arena.intern_const(n_nat, &[]);
        let add_impl_c = arena.intern_const(n_add_impl, &[]);
        let pair_c = arena.intern_const(n_pair, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);

        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let pair_mk_inner = arena.intern_forall(nx, nat_c, pair_c, BinderInfo::Default);
        let pair_mk_ty = arena.intern_forall(nx, nat_c, pair_mk_inner, BinderInfo::Default);
        let add_body_0 = arena.intern_app(add_impl_c, b1);
        let add_body = arena.intern_app(add_body_0, b0);
        let add_val_inner = arena.intern_lam(nx, nat_c, add_body, BinderInfo::Default);
        let add_val = arena.intern_lam(nx, nat_c, add_val_inner, BinderInfo::Default);
        let id_val = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);

        let decls = vec![
            Decl::Inductive(InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_add_impl, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Definition {
                name: n_add,
                level_params: Box::new([]),
                ty: nat2_to_nat,
                val: add_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_add]),
            },
            Decl::Definition {
                name: n_id_nat,
                level_params: Box::new([]),
                ty: nat_to_nat,
                val: id_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id_nat]),
            },
            Decl::Axiom { name: n_x, level_params: Box::new([]), ty: nat_c, is_unsafe: false },
            Decl::Inductive(InductiveInfo {
                name: n_pair,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_pair]),
                ctors: Box::new([n_pair_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_pair_mk,
                level_params: Box::new([]),
                ty: pair_mk_ty,
                indep_ind: n_pair,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }),
        ];
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_nat,
            InductiveMetadata {
                name: n_nat,
                level_params: Box::new([]),
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: true,
                is_reflexive: false,
                is_prop: false,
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
            },
        );
        env.ind_metas.insert(
            n_pair,
            InductiveMetadata {
                name: n_pair,
                level_params: Box::new([]),
                all: Box::new([n_pair]),
                ctors: Box::new([n_pair_mk]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
                can_elim_to_type: true,
                is_k: false,
                is_unsafe: false,
                structure_eta: StructureEtaInfo {
                    eligible: true,
                    ctor_name: Some(n_pair_mk),
                    num_params: 0,
                    num_fields: 2,
                    is_unit_like: false,
                },
            },
        );

        let succ_c = tc.pool.mk_const(n_succ, &[]);
        let zero_c = tc.pool.mk_const(n_zero, &[]);
        let x_c = tc.pool.mk_const(n_x, &[]);
        let succ_x = tc.pool.mk_app(succ_c, x_c);
        assert!(is_ground_value(
            &env,
            &tc.pool,
            &tc.local_ctx,
            tc.decl_cutoff,
            zero_c
        ));
        assert!(is_ground_value(
            &env,
            &tc.pool,
            &tc.local_ctx,
            tc.decl_cutoff,
            succ_x
        ));

        // Structure-eta constructor application (`eligible == true`) is NOT a ground value.
        let pair_mk_c = tc.pool.mk_const(n_pair_mk, &[]);
        let pair_app_0 = tc.pool.mk_app(pair_mk_c, zero_c);
        let pair_app = tc.pool.mk_app(pair_app_0, x_c);
        assert!(!is_ground_value(
            &env,
            &tc.pool,
            &tc.local_ctx,
            tc.decl_cutoff,
            pair_app
        ));

        // `allow_shortcut` covers all 14 `nat_bin_op`s (e.g. `Nat.add` with non-cheap `idNat 1`).
        let add_c = tc.pool.mk_const(n_add, &[]);
        let id_nat_c = tc.pool.mk_const(n_id_nat, &[]);
        let lit1 = tc.pool.mk_nat_u64(1);
        let id_1 = tc.pool.mk_app(id_nat_c, lit1);

        // Non-eta constructor application with unfoldable `Definition` argument (`Nat.succ (idNat 1)`)
        // MUST NOT be treated as a ground value.
        let succ_def = tc.pool.mk_app(succ_c, id_1);
        assert!(!is_ground_value(
            &env,
            &tc.pool,
            &tc.local_ctx,
            tc.decl_cutoff,
            succ_def
        ));
        let lhs_0 = tc.pool.mk_app(add_c, id_1);
        let lhs = tc.pool.mk_app(lhs_0, x_c);
        let rhs_0 = tc.pool.mk_app(add_c, lit1);
        let rhs = tc.pool.mk_app(rhs_0, x_c);
        assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());
    }

    #[test]
    fn defeq_p5b_delta_priority_non_rec_elim_wrapper() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);

        let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_true = arena.intern_name_str(n_bool, "true");
        let n_false = arena.intern_name_str(n_bool, "false");
        let n_brec = arena.intern_name_str(n_bool, "rec");
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_nrec = arena.intern_name_str(n_nat, "rec");
        let n_bool_cases_abbrev = arena.intern_name_str(NameId::ANONYMOUS, "boolCasesAbbrev");
        let n_ite_direct = arena.intern_name_str(NameId::ANONYMOUS, "myIteDirect");
        let n_ite_hop = arena.intern_name_str(NameId::ANONYMOUS, "myIteHop");
        let n_nat_wrap = arena.intern_name_str(NameId::ANONYMOUS, "myNatWrap");
        let n_plain_reg = arena.intern_name_str(NameId::ANONYMOUS, "plainReg");
        let n_plain_abbrev = arena.intern_name_str(NameId::ANONYMOUS, "plainAbbrev");
        let n_lazy_and = arena.intern_name_str(NameId::ANONYMOUS, "lazyAnd");
        let n_strict_both = arena.intern_name_str(NameId::ANONYMOUS, "strictBoth");
        let n_nested_strict = arena.intern_name_str(NameId::ANONYMOUS, "nestedStrict");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let bool_c = arena.intern_const(n_bool, &[]);
        let true_c = arena.intern_const(n_true, &[]);
        let nat_c = arena.intern_const(n_nat, &[]);
        let brec_1 = arena.intern_const(n_brec, &[l1]);
        let nrec_1 = arena.intern_const(n_nrec, &[l1]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let b3 = arena.intern_bvar(3);

        let bool_motive_ty = arena.intern_forall(nx, bool_c, sort1, BinderInfo::Default);
        let nat_motive_ty = arena.intern_forall(nx, nat_c, sort1, BinderInfo::Default);

        let mk_4lam = |arena: &mut GlobalArena, motive_ty: ExprId, scrut_ty: ExprId, head: ExprId| {
            let a1 = arena.intern_app(head, b3);
            let a2 = arena.intern_app(a1, b2);
            let a3 = arena.intern_app(a2, b1);
            let app = arena.intern_app(a3, b0);
            let l4 = arena.intern_lam(nx, scrut_ty, app, BinderInfo::Default);
            let l3 = arena.intern_lam(nx, nat_c, l4, BinderInfo::Default);
            let l2 = arena.intern_lam(nx, nat_c, l3, BinderInfo::Default);
            arena.intern_lam(nx, motive_ty, l2, BinderInfo::Default)
        };

        let wrap_t3 = arena.intern_forall(nx, bool_c, nat_c, BinderInfo::Default);
        let wrap_t2 = arena.intern_forall(nx, nat_c, wrap_t3, BinderInfo::Default);
        let wrap_t1 = arena.intern_forall(nx, nat_c, wrap_t2, BinderInfo::Default);
        let wrap_ty = arena.intern_forall(nx, bool_motive_ty, wrap_t1, BinderInfo::Default);

        let nat_wrap_t3 = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat_wrap_t2 = arena.intern_forall(nx, nat_c, nat_wrap_t3, BinderInfo::Default);
        let nat_wrap_t1 = arena.intern_forall(nx, nat_c, nat_wrap_t2, BinderInfo::Default);
        let nat_wrap_ty = arena.intern_forall(nx, nat_motive_ty, nat_wrap_t1, BinderInfo::Default);

        let abbrev_cases_val = mk_4lam(&mut arena, bool_motive_ty, bool_c, brec_1);
        let abbrev_cases_c = arena.intern_const(n_bool_cases_abbrev, &[]);
        let ite_direct_val = mk_4lam(&mut arena, bool_motive_ty, bool_c, brec_1);
        let ite_hop_val = mk_4lam(&mut arena, bool_motive_ty, bool_c, abbrev_cases_c);
        let nat_wrap_val = mk_4lam(&mut arena, nat_motive_ty, nat_c, nrec_1);

        let false_c = arena.intern_const(n_false, &[]);
        let motive = arena.intern_lam(nx, bool_c, bool_c, BinderInfo::Default);
        let mut make_binary = |head, left_branch, right_branch, major| {
            let e = arena.intern_app(head, motive);
            let e = arena.intern_app(e, left_branch);
            let e = arena.intern_app(e, right_branch);
            arena.intern_app(e, major)
        };
        let lazy_body = make_binary(brec_1, false_c, b0, b1);
        let strict_body = make_binary(brec_1, b0, b0, b1);
        let nested_branch = make_binary(brec_1, false_c, true_c, b0);
        let nested_body = make_binary(abbrev_cases_c, nested_branch, nested_branch, b1);
        let binary_ty_1 = arena.intern_forall(nx, bool_c, bool_c, BinderInfo::Default);
        let binary_ty = arena.intern_forall(nx, bool_c, binary_ty_1, BinderInfo::Default);
        let mut binary_defs = Vec::new();
        for (name, body) in [(n_lazy_and, lazy_body), (n_strict_both, strict_body),
                             (n_nested_strict, nested_body)] {
            let inner = arena.intern_lam(nx, bool_c, body, BinderInfo::Default);
            let val = arena.intern_lam(nx, bool_c, inner, BinderInfo::Default);
            binary_defs.push(Decl::Definition { name, level_params: Box::new([]),
                ty: binary_ty, val, hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe, all: Box::new([name]) });
        }

        let mut decls = vec![
            Decl::Inductive(InductiveInfo {
                name: n_bool,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_bool]),
                ctors: Box::new([n_false, n_true]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_true,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_false,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_brec,
                level_params: Box::new([nu]),
                ty: sort_u,
                all: Box::new([n_bool]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_nrec,
                level_params: Box::new([nu]),
                ty: sort_u,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_bool_cases_abbrev,
                level_params: Box::new([]),
                ty: wrap_ty,
                val: abbrev_cases_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_bool_cases_abbrev]),
            },
            Decl::Definition {
                name: n_ite_direct,
                level_params: Box::new([]),
                ty: wrap_ty,
                val: ite_direct_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_ite_direct]),
            },
            Decl::Definition {
                name: n_ite_hop,
                level_params: Box::new([]),
                ty: wrap_ty,
                val: ite_hop_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_ite_hop]),
            },
            Decl::Definition {
                name: n_nat_wrap,
                level_params: Box::new([]),
                ty: nat_wrap_ty,
                val: nat_wrap_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_nat_wrap]),
            },
            Decl::Definition {
                name: n_plain_reg,
                level_params: Box::new([]),
                ty: bool_c,
                val: true_c,
                hints: ReducibilityHints::Regular(100),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_plain_reg]),
            },
            Decl::Definition {
                name: n_plain_abbrev,
                level_params: Box::new([]),
                ty: bool_c,
                val: true_c,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_plain_abbrev]),
            },
        ];
        decls.extend(binary_defs);
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_bool,
            InductiveMetadata {
                name: n_bool,
                level_params: Box::new([]),
                all: Box::new([n_bool]),
                ctors: Box::new([n_false, n_true]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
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
            },
        );
        env.ind_metas.insert(
            n_nat,
            InductiveMetadata {
                name: n_nat,
                level_params: Box::new([]),
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: true,
                is_reflexive: false,
                is_prop: false,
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
            },
        );

        let arg = tc.pool.mk_nat_u64(0);
        let mk_4app = |pool: &mut ExprPool<'_>, name: NameId| {
            let c = pool.mk_const(name, &[]);
            let a1 = pool.mk_app(c, arg);
            let a2 = pool.mk_app(a1, arg);
            let a3 = pool.mk_app(a2, arg);
            pool.mk_app(a3, arg)
        };

        let sat_direct = mk_4app(&mut tc.pool, n_ite_direct);
        let sat_hop = mk_4app(&mut tc.pool, n_ite_hop);
        let ite_direct_c = tc.pool.mk_const(n_ite_direct, &[]);
        let unsat_1 = tc.pool.mk_app(ite_direct_c, arg);
        let unsat_direct = tc.pool.mk_app(unsat_1, arg);
        let sat_nat = mk_4app(&mut tc.pool, n_nat_wrap);
        let plain_reg = tc.pool.mk_const(n_plain_reg, &[]);
        let plain_abbrev = tc.pool.mk_const(n_plain_abbrev, &[]);

        let p_abbrev = delta_priority(&env, &tc.pool, tc.decl_cutoff, plain_abbrev);
        let p_direct = delta_priority(&env, &tc.pool, tc.decl_cutoff, sat_direct);
        let p_hop = delta_priority(&env, &tc.pool, tc.decl_cutoff, sat_hop);
        let p_unsat = delta_priority(&env, &tc.pool, tc.decl_cutoff, unsat_direct);
        let p_nat = delta_priority(&env, &tc.pool, tc.decl_cutoff, sat_nat);
        let p_reg = delta_priority(&env, &tc.pool, tc.decl_cutoff, plain_reg);

        assert_eq!(p_abbrev, Some((3, u32::MAX, 1)));
        assert_eq!(p_direct, Some((3, u32::MAX - 1, 1)));
        assert_eq!(p_hop, Some((3, u32::MAX - 1, 1)));
        assert_eq!(p_unsat, Some((2, 0, 1)));
        assert_eq!(p_nat, Some((2, 0, 1)));
        assert_eq!(p_reg, Some((2, 100, 1)));
        let false_arg = tc.pool.mk_const(n_false, &[]);
        let true_arg = tc.pool.mk_const(n_true, &[]);
        let unknown_arg = tc.pool.mk_fvar(FVarId(777));
        for (name, args, expected) in [
            (n_lazy_and, [false_arg, unknown_arg], 1),
            (n_lazy_and, [true_arg, unknown_arg], 3),
            (n_lazy_and, [unknown_arg, unknown_arg], 3),
            (n_strict_both, [false_arg, unknown_arg], 3),
            (n_nested_strict, [false_arg, unknown_arg], 3),
        ] {
            let did = env.get_registered(tc.decl_cutoff, name).unwrap();
            assert_eq!(elim_wrapper_used_mask(&env, &tc.pool, tc.decl_cutoff, did, &args), expected);
        }
        let and_c = tc.pool.mk_const(n_lazy_and, &[]);
        let nested_0 = tc.pool.mk_app(and_c, false_arg);
        let nested_false = tc.pool.mk_app(nested_0, unknown_arg);
        let did = env.get_registered(tc.decl_cutoff, n_lazy_and).unwrap();
        assert_eq!(elim_wrapper_used_mask(&env, &tc.pool, tc.decl_cutoff, did,
            &[nested_false, unknown_arg]), 1);
        assert!(p_abbrev > p_direct);
        assert!(p_direct > p_reg);
        assert!(p_hop > p_reg);
    }

    #[test]
    fn defeq_proj_hadd_reduces_before_nat_add_delta() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let l2 = arena.intern_level(LevelNode::Succ(l1));
        let sort2 = arena.intern_sort(l2);

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_add_trap = arena.intern_name_str(NameId::ANONYMOUS, "addTrap");
        let n_add_impl = arena.intern_name_str(NameId::ANONYMOUS, "addImpl");
        let n_id_nat = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_cls_add = arena.intern_name_str(NameId::ANONYMOUS, "Add");
        let n_cls_add_mk = arena.intern_name_str(n_cls_add, "mk");
        let n_hadd = arena.intern_name_str(NameId::ANONYMOUS, "HAdd");
        let n_hadd_mk = arena.intern_name_str(n_hadd, "mk");
        let n_inst_add_nat = arena.intern_name_str(NameId::ANONYMOUS, "instAddNat");
        let n_inst_hadd = arena.intern_name_str(NameId::ANONYMOUS, "instHAdd");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "a");

        let nat_c = arena.intern_const(n_nat, &[]);
        let zero_c = arena.intern_const(n_zero, &[]);
        let succ_c = arena.intern_const(n_succ, &[]);
        let add_c = arena.intern_const(n_add, &[]);
        let add_trap_c = arena.intern_const(n_add_trap, &[]);
        let add_impl_c = arena.intern_const(n_add_impl, &[]);
        let cls_add_c = arena.intern_const(n_cls_add, &[]);
        let cls_add_mk_c = arena.intern_const(n_cls_add_mk, &[]);
        let hadd_c = arena.intern_const(n_hadd, &[]);
        let hadd_mk_c = arena.intern_const(n_hadd_mk, &[]);
        let inst_add_nat_c = arena.intern_const(n_inst_add_nat, &[]);

        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let b3 = arena.intern_bvar(3);

        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);

        // `addImpl : Nat -> Nat -> Nat` (Axiom), `addTrap := fun a b => addImpl a b`,
        // `Nat.add := fun a b => addTrap a b` (`Regular(1)`).
        let impl_app0 = arena.intern_app(add_impl_c, b1);
        let impl_app = arena.intern_app(impl_app0, b0);
        let trap_val0 = arena.intern_lam(nx, nat_c, impl_app, BinderInfo::Default);
        let trap_val = arena.intern_lam(nx, nat_c, trap_val0, BinderInfo::Default);

        let trap_app0 = arena.intern_app(add_trap_c, b1);
        let trap_app = arena.intern_app(trap_app0, b0);
        let add_val0 = arena.intern_lam(nx, nat_c, trap_app, BinderInfo::Default);
        let add_val = arena.intern_lam(nx, nat_c, add_val0, BinderInfo::Default);

        let id_val = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
        let x_val = arena.intern_app(succ_c, zero_c);

        // `Add : Type -> Type`, `Add.mk : (α : Type) -> (α -> α -> α) -> Add α`
        let add_cls_ty = arena.intern_forall(nx, sort1, sort1, BinderInfo::Default);
        let b0_to_b0 = arena.intern_forall(nx, b1, b2, BinderInfo::Default);
        let b0_2_to_b0 = arena.intern_forall(nx, b0, b0_to_b0, BinderInfo::Default);
        let add_b1 = arena.intern_app(cls_add_c, b1);
        let cls_add_mk_inner = arena.intern_forall(nx, b0_2_to_b0, add_b1, BinderInfo::Default);
        let cls_add_mk_ty = arena.intern_forall(nx, sort1, cls_add_mk_inner, BinderInfo::Default);

        // `HAdd : Type -> Type -> Type -> Type`
        let hadd_t2 = arena.intern_forall(nx, sort1, sort1, BinderInfo::Default);
        let hadd_t1 = arena.intern_forall(nx, sort1, hadd_t2, BinderInfo::Default);
        let hadd_ty = arena.intern_forall(nx, sort1, hadd_t1, BinderInfo::Default);

        // `HAdd.mk : (α β γ : Type) -> (α -> β -> γ) -> HAdd α β γ`
        let b3_b2_b1 = arena.intern_forall(nx, b2, b2, BinderInfo::Default);
        let hfn_ty = arena.intern_forall(nx, b2, b3_b2_b1, BinderInfo::Default);
        let hadd_a0 = arena.intern_app(hadd_c, b3);
        let hadd_a1 = arena.intern_app(hadd_a0, b2);
        let hadd_a2 = arena.intern_app(hadd_a1, b1);
        let hadd_mk_t3 = arena.intern_forall(nx, hfn_ty, hadd_a2, BinderInfo::Default);
        let hadd_mk_t2 = arena.intern_forall(nx, sort1, hadd_mk_t3, BinderInfo::Default);
        let hadd_mk_t1 = arena.intern_forall(nx, sort1, hadd_mk_t2, BinderInfo::Default);
        let hadd_mk_ty = arena.intern_forall(nx, sort1, hadd_mk_t1, BinderInfo::Default);

        // `instAddNat : Add Nat := Add.mk Nat Nat.add`
        let add_nat_ty = arena.intern_app(cls_add_c, nat_c);
        let inst_add_nat_0 = arena.intern_app(cls_add_mk_c, nat_c);
        let inst_add_nat_val = arena.intern_app(inst_add_nat_0, add_c);

        // `instHAdd : (α : Type) -> Add α -> HAdd α α α := fun α inst => HAdd.mk α α α (Proj(Add, 0, inst))`
        let add_b0 = arena.intern_app(cls_add_c, b0);
        let hadd_b1_0 = arena.intern_app(hadd_c, b1);
        let hadd_b1_1 = arena.intern_app(hadd_b1_0, b1);
        let hadd_b1_2 = arena.intern_app(hadd_b1_1, b1);
        let inst_hadd_inner = arena.intern_forall(nx, add_b0, hadd_b1_2, BinderInfo::Default);
        let inst_hadd_ty = arena.intern_forall(nx, sort1, inst_hadd_inner, BinderInfo::Default);

        let proj_inst = arena.intern_proj(n_cls_add, 0, b0);
        let hm0 = arena.intern_app(hadd_mk_c, b1);
        let hm1 = arena.intern_app(hm0, b1);
        let hm2 = arena.intern_app(hm1, b1);
        let hm3 = arena.intern_app(hm2, proj_inst);
        let inst_hadd_lam0 = arena.intern_lam(nx, add_b0, hm3, BinderInfo::Default);
        let inst_hadd_val = arena.intern_lam(nx, sort1, inst_hadd_lam0, BinderInfo::Default);

        let decls = vec![
            Decl::Inductive(InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_add_impl, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Definition {
                name: n_add_trap,
                level_params: Box::new([]),
                ty: nat2_to_nat,
                val: trap_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_add_trap]),
            },
            Decl::Definition {
                name: n_add,
                level_params: Box::new([]),
                ty: nat2_to_nat,
                val: add_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_add]),
            },
            Decl::Definition {
                name: n_id_nat,
                level_params: Box::new([]),
                ty: nat_to_nat,
                val: id_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id_nat]),
            },
            Decl::Definition {
                name: n_x,
                level_params: Box::new([]),
                ty: nat_c,
                val: x_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_x]),
            },
            Decl::Inductive(InductiveInfo {
                name: n_cls_add,
                level_params: Box::new([]),
                ty: add_cls_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([n_cls_add]),
                ctors: Box::new([n_cls_add_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_cls_add_mk,
                level_params: Box::new([]),
                ty: cls_add_mk_ty,
                indep_ind: n_cls_add,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_hadd,
                level_params: Box::new([]),
                ty: hadd_ty,
                num_params: 3,
                num_indices: 0,
                all: Box::new([n_hadd]),
                ctors: Box::new([n_hadd_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_hadd_mk,
                level_params: Box::new([]),
                ty: hadd_mk_ty,
                indep_ind: n_hadd,
                cidx: 0,
                num_params: 3,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_inst_add_nat,
                level_params: Box::new([]),
                ty: add_nat_ty,
                val: inst_add_nat_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_inst_add_nat]),
            },
            Decl::Definition {
                name: n_inst_hadd,
                level_params: Box::new([]),
                ty: inst_hadd_ty,
                val: inst_hadd_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_inst_hadd]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_cls_add,
            InductiveMetadata {
                name: n_cls_add,
                level_params: Box::new([]),
                all: Box::new([n_cls_add]),
                ctors: Box::new([n_cls_add_mk]),
                num_params: 1,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
                can_elim_to_type: true,
                is_k: false,
                is_unsafe: false,
                structure_eta: StructureEtaInfo {
                    eligible: true,
                    ctor_name: Some(n_cls_add_mk),
                    num_params: 1,
                    num_fields: 1,
                    is_unit_like: false,
                },
            },
        );
        env.ind_metas.insert(
            n_hadd,
            InductiveMetadata {
                name: n_hadd,
                level_params: Box::new([]),
                all: Box::new([n_hadd]),
                ctors: Box::new([n_hadd_mk]),
                num_params: 3,
                num_indices: 0,
                num_nested: 0,
                result_level: l1,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
                can_elim_to_type: true,
                is_k: false,
                is_unsafe: false,
                structure_eta: StructureEtaInfo {
                    eligible: true,
                    ctor_name: Some(n_hadd_mk),
                    num_params: 3,
                    num_fields: 1,
                    is_unit_like: false,
                },
            },
        );
        let _ = sort2;

        let inst_hadd_c = tc.pool.mk_const(n_inst_hadd, &[]);
        let inst_hadd_nat_0 = tc.pool.mk_app(inst_hadd_c, nat_c);
        let inst_hadd_nat = tc.pool.mk_app(inst_hadd_nat_0, inst_add_nat_c);
        let proj_hadd = tc.pool.mk_proj(n_hadd, 0, inst_hadd_nat);
        let x_c = tc.pool.mk_const(n_x, &[]);
        let lit0 = tc.pool.mk_nat_u64(0);
        let id_nat_c = tc.pool.mk_const(n_id_nat, &[]);
        let id_x = tc.pool.mk_app(id_nat_c, x_c);

        // 1. `Proj(HAdd, 0, instHAdd Nat instAddNat) x 0 =?= Nat.add x 0`
        //    reduces `Proj` first -> `Nat.add x 0 == Nat.add x 0` without unfolding `x` or `Nat.add`.
        let lhs0 = tc.pool.mk_app(proj_hadd, x_c);
        let lhs = tc.pool.mk_app(lhs0, lit0);
        let rhs0 = tc.pool.mk_app(add_c, x_c);
        let rhs = tc.pool.mk_app(rhs0, lit0);
        assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());
        assert!(is_def_eq(&env, &mut tc, rhs, lhs).unwrap());
        assert!(tc.scratch.whnf_cache.get(&x_c.0).is_none());

        // 2. With `(idNat x)` on the `Nat.add` side: `Proj` reduces first to `Nat.add`, then
        //    `Nat.add`'s `DefShortcutArgs` proves `x =?= idNat x` WITHOUT unfolding `Nat.add` to `addTrap`/`addImpl`!
        let rhs_id0 = tc.pool.mk_app(add_c, id_x);
        let rhs_id = tc.pool.mk_app(rhs_id0, lit0);
        assert!(is_def_eq(&env, &mut tc, lhs, rhs_id).unwrap());
        assert!(is_def_eq(&env, &mut tc, rhs_id, lhs).unwrap());

        // 3. `Proj(Add, 0, instAddNat) x 0 =?= Nat.add (idNat x) 0` (direct `Regular` field `Nat.add`
        //    extracted via `whnf_proj_one_step` without unfolding `Nat.add` into `addTrap`/`addImpl`).
        let proj_add = tc.pool.mk_proj(n_cls_add, 0, inst_add_nat_c);
        let add_lhs0 = tc.pool.mk_app(proj_add, x_c);
        let add_lhs = tc.pool.mk_app(add_lhs0, lit0);
        assert!(is_def_eq(&env, &mut tc, add_lhs, rhs_id).unwrap());
        assert!(is_def_eq(&env, &mut tc, rhs_id, add_lhs).unwrap());

        let impl_l0 = tc.pool.mk_app(add_impl_c, x_c);
        let impl_l = tc.pool.mk_app(impl_l0, lit0);
        let impl_r0 = tc.pool.mk_app(add_impl_c, id_x);
        let impl_r = tc.pool.mk_app(impl_r0, lit0);
        let impl_key = if impl_l.0 <= impl_r.0 {
            (impl_l.0, impl_r.0)
        } else {
            (impl_r.0, impl_l.0)
        };
        assert!(tc.scratch.defeq_cache.get(&impl_key).is_none());
    }

    #[test]
    fn issue239_defeq_session_cache_guards_has_level_param() {
        use crate::sched::session_cache::{ClosedExprId, MonotonicSessionCache};
        use crate::types::DeclId;

        let mut arena = GlobalArena::new();
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let prop = arena.intern_sort(LevelId::ZERO);
        let sort_u = arena.intern_sort(lu);
        // `let x : Type 0 := Prop; Sort u` is defeq to `Sort u`, both are global closed arena exprs
        // WITH `HAS_LEVEL_PARAM` set.
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let let_sort_u = arena.intern_let(n_x, type0, prop, sort_u, false);

        let cache = MonotonicSessionCache::new(&arena, 1024);
        let mut env = KernelEnv::new(&arena);
        env.session_cache = Some(&cache);
        let mut tc = TcState::new(&arena);
        tc.reset_for_decl(&env, &[n_u]);
        tc.set_decl_context(0, DeclId(0));

        assert!(is_def_eq(&env, &mut tc, sort_u, let_sort_u).unwrap());
        let c1 = ClosedExprId::try_from_arena(&arena, sort_u).unwrap();
        let c2 = ClosedExprId::try_from_arena(&arena, let_sort_u).unwrap();
        assert!(
            !cache.get_defeq_true(c1, c2, DeclId(0)),
            "defeq must NOT publish HAS_LEVEL_PARAM expressions into MonotonicSessionCache"
        );
    }

    #[test]
    fn issue270_defeq_does_not_publish_session_cache_while_temp_inds_non_empty() {
        use crate::sched::session_cache::{ClosedExprId, MonotonicSessionCache};
        use crate::types::{DeclId, InductiveInfo};

        let mut arena = GlobalArena::new();
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_tmp = arena.intern_name_str(NameId::ANONYMOUS, "TempInd");
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let let_prop = arena.intern_let(n_x, type0, prop, prop, false);

        let cache = MonotonicSessionCache::new(&arena, 1024);
        let mut env = KernelEnv::new(&arena);
        env.session_cache = Some(&cache);
        let mut tc = TcState::new(&arena);
        tc.set_decl_context(0, DeclId(0));
        tc.temp_inds.insert(
            n_tmp,
            InductiveInfo {
                name: n_tmp,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_tmp]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            },
        );

        assert!(is_def_eq(&env, &mut tc, prop, let_prop).unwrap());
        let c1 = ClosedExprId::try_from_arena(&arena, prop).unwrap();
        let c2 = ClosedExprId::try_from_arena(&arena, let_prop).unwrap();
        assert!(
            !cache.get_defeq_true(c1, c2, DeclId(0)),
            "defeq must NOT publish into MonotonicSessionCache while temp_inds is non-empty"
        );
    }

    #[test]
    fn issue270_lit_nat_vs_expr_checks_level_arity_and_registration() {
        use crate::types::{ConstructorInfo, InductiveInfo};

        let mut arena = GlobalArena::new();
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let nat_c = arena.intern_const(n_nat, &[]);
        let succ_ty = arena.intern_forall(NameId::ANONYMOUS, nat_c, nat_c, BinderInfo::Default);

        // 1. Register genuine `Inductive Nat` while leaving `Nat.zero` / `Nat.succ` UNREGISTERED.
        //    With #266's `validate_nat_lit_prereq`, `LitNat` rejects unregistered `Nat.zero`/`Nat.succ`
        //    with `INVALID_NAT_DECL` (and never equates them with `LitNat`).
        let d_nat = arena.push_decl(Decl::Inductive(InductiveInfo {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }));
        let mut env_unreg = KernelEnv::new(&arena);
        env_unreg.registered.insert(n_nat, d_nat);
        let mut tc_unreg = TcState::new(&arena);
        let lit0 = tc_unreg.pool.mk_nat_u64(0);
        let lit1 = tc_unreg.pool.mk_nat_u64(1);
        let zero_c = tc_unreg.pool.mk_const(n_zero, &[]);
        let succ_0 = {
            let sc = tc_unreg.pool.mk_const(n_succ, &[]);
            tc_unreg.pool.mk_app(sc, lit0)
        };
        assert_eq!(
            is_def_eq(&env_unreg, &mut tc_unreg, lit0, zero_c).unwrap_err().code,
            "INVALID_NAT_DECL",
            "unregistered Nat.zero must fail Nat literal validation"
        );
        assert_eq!(
            is_def_eq(&env_unreg, &mut tc_unreg, lit1, succ_0).unwrap_err().code,
            "INVALID_NAT_DECL",
            "unregistered Nat.succ 0 must fail Nat literal validation"
        );

        // 2. Registered genuine `Nat.zero` / `Nat.succ`, applied to spurious universe levels (`hot.c != 0`):
        let d_zero = arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            indep_ind: n_nat,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }));
        let d_succ = arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_succ,
            level_params: Box::new([]),
            ty: succ_ty,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }));
        let mut env_reg = KernelEnv::new(&arena);
        env_reg.registered.insert(n_nat, d_nat);
        env_reg.registered.insert(n_zero, d_zero);
        env_reg.registered.insert(n_succ, d_succ);
        let mut tc_reg = TcState::new(&arena);
        tc_reg.reset_for_decl(&env_reg, &[n_u]);
        let lit0_r = tc_reg.pool.mk_nat_u64(0);
        let lit1_r = tc_reg.pool.mk_nat_u64(1);
        let zero_bad_lvl = tc_reg.pool.mk_const(n_zero, &[lu]);
        let succ_bad_lvl_0 = {
            let sc = tc_reg.pool.mk_const(n_succ, &[lu]);
            tc_reg.pool.mk_app(sc, lit0_r)
        };
        assert!(
            !is_def_eq(&env_reg, &mut tc_reg, lit0_r, zero_bad_lvl).unwrap(),
            "Nat.zero.{{u}} (hot.c != 0) must not equate with LitNat(0)"
        );
        assert!(
            !is_def_eq(&env_reg, &mut tc_reg, lit1_r, succ_bad_lvl_0).unwrap(),
            "Nat.succ.{{u}} 0 (hot.c != 0) must not equate with LitNat(1)"
        );
        // Valid 0-level registered `Nat.zero` and `Nat.succ 0` still succeed:
        let zero_ok = tc_reg.pool.mk_const(n_zero, &[]);
        let succ_ok_0 = {
            let sc = tc_reg.pool.mk_const(n_succ, &[]);
            tc_reg.pool.mk_app(sc, lit0_r)
        };
        assert!(is_def_eq(&env_reg, &mut tc_reg, lit0_r, zero_ok).unwrap());
        assert!(is_def_eq(&env_reg, &mut tc_reg, lit1_r, succ_ok_0).unwrap());
    }
}

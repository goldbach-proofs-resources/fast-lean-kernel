use super::*;

#[inline]
fn swap_session_memos(ws: &mut WhnfEvalScratch, defeq_gc: &mut Option<&mut DefEqGcRoots<'_>>) {
    if let Some(dgc) = defeq_gc.as_deref_mut() {
        std::mem::swap(&mut ws.thunk_delta_memo, &mut dgc.ds.thunk_delta_memo);
        std::mem::swap(&mut ws.val_app_memo, &mut dgc.ds.val_app_memo);
        std::mem::swap(&mut ws.rec_ih_memo, &mut dgc.ds.rec_ih_memo);
        std::mem::swap(&mut ws.lam_nat_memo, &mut dgc.ds.lam_nat_memo);
    }
}

/// Value-level WHNF evaluation inside an active `is_def_eq_val` session (zero `readback_val`,
/// zero `rollback`). Uses structural hash-consing for `DeltaMode::Off` and shares the enclosing
/// `NbeCollector` across reductions.
pub(crate) fn eval_val_to_whnf<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    mode: DeltaMode,
    collector: Option<&mut NbeCollector>,
    defeq_gc: Option<&mut DefEqGcRoots<'_>>,
) -> Result<ValId, KernelError> {
    match *tc.nbe.get_val(val) {
        NbeVal::Sort(_)
        | NbeVal::Lam { .. }
        | NbeVal::Pi { .. }
        | NbeVal::LitNatSmall(_)
        | NbeVal::LitNatBig(_)
        | NbeVal::LitStr(_)
        | NbeVal::NeutralFVar { .. }
        | NbeVal::NeutralBVar { .. } => return Ok(val),
        NbeVal::NeutralProj { struct_name, pair, .. } => {
            let struct_val = tc.nbe.get_spine(pair).arg;
            if mode == DeltaMode::Off
                || is_proj_struct_irreducible(env, tc, struct_name, struct_val)
            {
                return Ok(val);
            }
        }
        NbeVal::ConstLazy { name, spine, .. } => {
            if Some(name) != env.well_known.nat_succ
                && env.well_known.nat_bin_op(name).is_none()
                && env.quot_lift(tc.decl_cutoff) != Some(name)
                && env.quot_ind(tc.decl_cutoff) != Some(name)
                && env.get_rec(tc.decl_cutoff, name).is_none()
            {
                if mode == DeltaMode::Off || env.has_ctor(tc.decl_cutoff, name) {
                    return Ok(val);
                }
                if let Some(did) = env.get_registered(tc.decl_cutoff, name) {
                    if matches!(
                        env.arena.get_decl(did),
                        Decl::Axiom { .. }
                            | Decl::Opaque { .. }
                            | Decl::Inductive(_)
                            | Decl::Quot { .. }
                    ) {
                        return Ok(val);
                    }
                }
            }
            if mode == DeltaMode::Off && spine == EMPTY_SPINE {
                return Ok(val);
            }
        }
        NbeVal::Thunk { .. } | NbeVal::MemoConst { .. } => {}
    }

    let mut _reentry_guard = ReentryGuard::enter(tc, "eval_val_to_whnf")?;
    let tc: &mut TcState<'a> = &mut _reentry_guard;
    let val_mark = tc.scratch.val_buf.len();
    let prev_intern = tc.scratch.nbe_intern.enabled;
    // When called without an enclosing collector (e.g., from `defeq` type/prop helpers),
    // open a nested reuse scope with a local `Collector` whose floor protects all outer
    // handles so heavy sub-reductions still stay memory-bounded without ABA or root loss.
    let mut local_scope = if collector.is_none() {
        let prev_reuse = tc.nbe.begin_reuse_scope();
        let prev_big_free = std::mem::take(&mut tc.scratch.big_nat_free);
        let local_col = gc::Collector::new(tc);
        Some((prev_reuse, prev_big_free, local_col))
    } else {
        None
    };
    let mut ws = tc.scratch.take_whnf_eval_scratch();
    let initial_state = EvalState::ApplySpine {
        val,
        spine: EMPTY_SPINE,
        spine_len: 0,
    };
    let (eff_collector, mut eff_defeq_gc) = match (&mut local_scope, collector) {
        (Some((_, _, lc)), _) => (Some(lc), None),
        (None, col) => (col, defeq_gc),
    };
    swap_session_memos(&mut ws, &mut eff_defeq_gc);
    let res = if mode == DeltaMode::Off {
        eval_state_to_val::<true>(
            env,
            tc,
            mode,
            initial_state,
            false,
            eff_collector,
            &mut ws,
            eff_defeq_gc.as_deref_mut(),
        )
    } else {
        eval_state_to_val::<false>(
            env,
            tc,
            mode,
            initial_state,
            false,
            eff_collector,
            &mut ws,
            eff_defeq_gc.as_deref_mut(),
        )
    };
    swap_session_memos(&mut ws, &mut eff_defeq_gc);
    tc.scratch.nbe_intern.enabled = prev_intern;
    let res = res.map(|v| {
        if mode != DeltaMode::Off && prev_intern {
            reintern_val_dag(tc, v)
        } else {
            v
        }
    });
    tc.scratch.return_whnf_eval_scratch(ws);
    if let Some((prev_reuse, prev_big_free, _)) = local_scope {
        tc.nbe.end_reuse_scope(prev_reuse);
        tc.scratch.big_nat_free = prev_big_free;
    }
    tc.scratch.val_buf.truncate(val_mark);
    res
}

/// Unfolds ONE safe `Definition` head of `val` directly in `NbeVal` and immediately
/// reduces the result to `whnf_core` (`DeltaMode::Off`) without `readback_val` or `ExprPool` subst.
pub(crate) fn unfold_val_one_step_whnf_core<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    collector: &mut NbeCollector,
    mut defeq_gc: Option<&mut DefEqGcRoots<'_>>,
) -> Result<Option<ValId>, KernelError> {
    let NbeVal::ConstLazy {
        name,
        levels: const_ls,
        spine,
    } = *tc.nbe.get_val(val)
    else {
        return Ok(None);
    };
    let Some(decl_id) = env.get_registered(tc.decl_cutoff, name) else {
        return Ok(None);
    };
    let (level_params, val_expr) = match env.arena.get_decl(decl_id) {
        Decl::Definition {
            level_params,
            val,
            safety: DefinitionSafety::Safe,
            ..
        } => (level_params.as_ref(), *val),
        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => return Ok(None),
    };
    let const_ls_len = const_ls.len(&tc.scratch.nbe_levels);
    if const_ls_len != level_params.len() {
        return Err(KernelError::new(
            "CONST_LEVEL_ARITY",
            format!(
                "constant {} expects {} universe args, got {}",
                env.arena.format_name(name),
                level_params.len(),
                const_ls_len
            ),
        ));
    }

    let mut _reentry_guard = ReentryGuard::enter(tc, "unfold_val_one_step_whnf_core")?;
    let tc: &mut TcState<'a> = &mut _reentry_guard;
    let spine_len = compute_spine_len(tc, spine);
    let val_mark = tc.scratch.val_buf.len();
    let prev_intern = tc.scratch.nbe_intern.enabled;
    let mut ws = tc.scratch.take_whnf_eval_scratch();
    let fast = get_or_analyze_fast_decl(env, tc, decl_id, level_params, val_expr);
    let initial_state = match fast {
        FastDecl::Proj {
            arity,
            arg_idx,
            struct_name,
            field_idx,
        } if spine_len >= arity as u32 => {
            let mut cur_sp = spine;
            let mut struct_val = ValId(0);
            for i in 0..arity {
                let sp_node = *tc.nbe.get_spine(cur_sp);
                if i == arg_idx {
                    struct_val = sp_node.arg;
                }
                cur_sp = sp_node.prev;
            }
            let rem_spine_len = spine_len - arity as u32;
            let mut direct_field: Option<ValId> = None;
            if let NbeVal::ConstLazy {
                name: c_name,
                spine: c_spine,
                ..
            } = *tc.nbe.get_val(struct_val)
            {
                if let Some(ctor) = env.get_ctor(tc.decl_cutoff, c_name) {
                    if ctor.indep_ind == struct_name
                        && (field_idx as usize) < ctor.num_fields as usize
                    {
                        let total_expected = (ctor.num_params + ctor.num_fields) as usize;
                        let target_idx = ctor.num_params as usize + field_idx as usize;
                        direct_field = spine_exact_len_get(tc, c_spine, total_expected, target_idx);
                    }
                }
            }
            if let Some(field_val) = direct_field {
                EvalState::ApplySpine {
                    val: field_val,
                    spine: cur_sp,
                    spine_len: rem_spine_len,
                }
            } else {
                ws.stack.push(WhnfFrame::ReduceProj {
                    struct_name,
                    field_idx,
                    spine: cur_sp,
                    spine_len: rem_spine_len,
                    prev_delta: DeltaMode::Off,
                });
                EvalState::ApplySpine {
                    val: struct_val,
                    spine: EMPTY_SPINE,
                    spine_len: 0,
                }
            }
        }
        FastDecl::ForwardArg {
            arity,
            head_arg_idx,
            num_out_args,
            arg_indices,
        } if spine_len >= arity as u32 => {
            let mut cur_sp = spine;
            let mut argv = [ValId(0); 16];
            for slot in argv.iter_mut().take(arity as usize) {
                let sp_node = *tc.nbe.get_spine(cur_sp);
                *slot = sp_node.arg;
                cur_sp = sp_node.prev;
            }
            let mut out_sp = cur_sp;
            for &idx in arg_indices[..num_out_args as usize].iter().rev() {
                out_sp = intern_spine(tc, argv[idx as usize], out_sp);
            }
            EvalState::ApplySpine {
                val: argv[head_arg_idx as usize],
                spine: out_sp,
                spine_len: spine_len - arity as u32 + num_out_args as u32,
            }
        }
        FastDecl::ForwardConst {
            arity,
            num_out_args,
            same_levels_as_decl,
            target_has_lparam,
            target,
            target_const_expr,
            arg_indices,
        } if spine_len >= arity as u32 => {
            let mut cur_sp = spine;
            let mut argv = [ValId(0); 16];
            for slot in argv.iter_mut().take(arity as usize) {
                let sp_node = *tc.nbe.get_spine(cur_sp);
                *slot = sp_node.arg;
                cur_sp = sp_node.prev;
            }
            let mut out_sp = cur_sp;
            for &idx in arg_indices[..num_out_args as usize].iter().rev() {
                out_sp = intern_spine(tc, argv[idx as usize], out_sp);
            }
            let target_ls = if same_levels_as_decl {
                const_ls
            } else if !target_has_lparam {
                match tc.pool.get_const_levels(target_const_expr) {
                    Some(raw_ls) => tc.scratch.nbe_levels.intern_levels(raw_ls),
                    None => {
                        tc.scratch.return_whnf_eval_scratch(ws);
                        tc.scratch.val_buf.truncate(val_mark);
                        return Err(KernelError::new(
                            "INVALID_EXPR",
                            "invalid Const level slice",
                        ));
                    }
                }
            } else {
                match inst_const_levels_from_params(
                    &mut tc.pool,
                    &mut tc.scratch.nbe_levels,
                    target_const_expr,
                    level_params,
                    const_ls,
                ) {
                    Ok(ls) => ls,
                    Err(e) => {
                        tc.scratch.return_whnf_eval_scratch(ws);
                        tc.scratch.val_buf.truncate(val_mark);
                        return Err(e);
                    }
                }
            };
            EvalState::ApplyConst {
                name: target,
                const_ls: target_ls,
                spine: out_sp,
                spine_len: spine_len - arity as u32 + num_out_args as u32,
            }
        }
        FastDecl::PeeledBody {
            arity,
            body,
            used_args,
            body_has_lparam,
            ..
        } if spine_len >= arity as u32 => {
            let lsubst = if body_has_lparam {
                let lp = tc.scratch.nbe_levels.intern_names_as_levels(level_params);
                tc.scratch.nbe_levels.intern_subst(lp, const_ls)
            } else {
                EMPTY_LEVEL_SUBST
            };
            let mut cur_spine = spine;
            let mut cur_spine_len = spine_len;
            let mut new_env = EMPTY_ENV;
            let mut dummy_unused: Option<ValId> = None;
            for i in 0..arity as usize {
                let sp_node = *tc.nbe.get_spine(cur_spine);
                cur_spine = sp_node.prev;
                cur_spine_len -= 1;
                let arg_val = if ((used_args >> i) & 1) == 0 {
                    *dummy_unused.get_or_insert_with(|| intern_val(tc, NbeVal::Sort(LevelId::ZERO)))
                } else {
                    sp_node.arg
                };
                new_env = intern_env(tc, arg_val, new_env, (i as u32) + 1);
            }
            EvalState::EvalExpr {
                expr: body,
                env: new_env,
                env_len: arity as u32,
                lsubst,
                spine: cur_spine,
                spine_len: cur_spine_len,
            }
        }
        FastDecl::ZeroArity {
            body,
            body_has_lparam,
        } => {
            let lsubst = if body_has_lparam {
                let lp = tc.scratch.nbe_levels.intern_names_as_levels(level_params);
                tc.scratch.nbe_levels.intern_subst(lp, const_ls)
            } else {
                EMPTY_LEVEL_SUBST
            };
            EvalState::EvalExpr {
                expr: body,
                env: EMPTY_ENV,
                env_len: 0,
                lsubst,
                spine,
                spine_len,
            }
        }
        FastDecl::Proj { .. } | FastDecl::ForwardArg { .. } | FastDecl::ForwardConst { .. } | FastDecl::PeeledBody { .. } => {
            let lsubst = if !level_params.is_empty()
                && tc
                    .pool
                    .get_expr(val_expr)
                    .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0)
            {
                let lp = tc.scratch.nbe_levels.intern_names_as_levels(level_params);
                tc.scratch.nbe_levels.intern_subst(lp, const_ls)
            } else {
                EMPTY_LEVEL_SUBST
            };
            EvalState::EvalExpr {
                expr: val_expr,
                env: EMPTY_ENV,
                env_len: 0,
                lsubst,
                spine,
                spine_len,
            }
        }
    };

    swap_session_memos(&mut ws, &mut defeq_gc);
    let res = eval_state_to_val::<true>(
        env,
        tc,
        DeltaMode::Off,
        initial_state,
        false,
        Some(collector),
        &mut ws,
        defeq_gc.as_deref_mut(),
    );
    swap_session_memos(&mut ws, &mut defeq_gc);
    tc.scratch.nbe_intern.enabled = prev_intern;
    tc.scratch.return_whnf_eval_scratch(ws);
    tc.scratch.val_buf.truncate(val_mark);
    res.map(Some)
}

/// Reduces a root `NbeVal::NeutralProj` by one projection step (full WHNF on its struct operand,
/// then `whnf_core` without unfolding the extracted field) directly in `NbeVal`.
pub(crate) fn step_proj_val_once_whnf_core<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    collector: &mut NbeCollector,
    mut defeq_gc: Option<&mut DefEqGcRoots<'_>>,
) -> Result<Option<ValId>, KernelError> {
    let NbeVal::NeutralProj { struct_name, field_idx, pair } = *tc.nbe.get_val(val)
    else {
        return Ok(None);
    };
    let NbeSpine { arg: struct_val, prev: spine } = *tc.nbe.get_spine(pair);
    let spine_len = compute_spine_len(tc, spine);
    let val_mark = tc.scratch.val_buf.len();
    let prev_intern = tc.scratch.nbe_intern.enabled;
    let mut ws = tc.scratch.take_whnf_eval_scratch();
    ws.stack.push(WhnfFrame::ReduceProj {
        struct_name,
        field_idx,
        spine,
        spine_len,
        prev_delta: DeltaMode::Off,
    });
    let initial_state = EvalState::ApplySpine {
        val: struct_val,
        spine: EMPTY_SPINE,
        spine_len: 0,
    };
    swap_session_memos(&mut ws, &mut defeq_gc);
    let res = eval_state_to_val::<true>(
        env,
        tc,
        DeltaMode::Full,
        initial_state,
        false,
        Some(collector),
        &mut ws,
        defeq_gc.as_deref_mut(),
    );
    swap_session_memos(&mut ws, &mut defeq_gc);
    let extracted = ws.root_proj_extracted;
    tc.scratch.nbe_intern.enabled = prev_intern;
    tc.scratch.return_whnf_eval_scratch(ws);
    tc.scratch.val_buf.truncate(val_mark);
    let next = res?;
    if !extracted {
        Ok(None)
    } else {
        Ok(Some(next))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_state_to_val<'a, const INTERN: bool>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    initial_delta: DeltaMode,
    mut state: EvalState,
    force_root_proj: bool,
    mut collector: Option<&mut gc::Collector>,
    ws: &mut WhnfEvalScratch,
    mut defeq_gc: Option<&mut DefEqGcRoots<'_>>,
) -> Result<ValId, KernelError> {
    let mut delta = initial_delta;
    let mut allow_root_proj = force_root_proj;
    let stack = &mut ws.stack;
    let fvar_memo = &mut ws.fvar_memo;
    let closed_memo = &mut ws.closed_memo;
    let thunk_delta_memo = &mut ws.thunk_delta_memo;
    let val_app_memo = &mut ws.val_app_memo;
    let memo_app_keys = &mut ws.memo_app_keys;
    let rec_ih_memo = &mut ws.rec_ih_memo;
    let lam_nat_memo = &mut ws.lam_nat_memo;
    let active_memo_lam_expr = &mut ws.active_memo_lam_expr;
    let root_proj_extracted = &mut ws.root_proj_extracted;
    let closed_big_budget_left = &mut ws.closed_big_budget_left;

    loop {
        if INTERN {
            tc.scratch.nbe_intern.enabled = delta == DeltaMode::Off;
        }
        if let Some(col) = collector.as_deref_mut() {
            if col.due(tc) {
                rec_ih_memo.clear_o1();
                col.collect_with_roots(
                    tc,
                    &state,
                    stack,
                    fvar_memo,
                    closed_memo,
                    Some(thunk_delta_memo),
                    Some(val_app_memo),
                    memo_app_keys,
                    Some(lam_nat_memo),
                    defeq_gc.as_deref_mut(),
                );
            }
        }

        match state {
            EvalState::EvalExpr {
                mut expr,
                env: mut env_id,
                mut env_len,
                lsubst,
                mut spine,
                mut spine_len,
            } => {
                expr = tc.pool.strip_mdata(expr);
                let mut hot = tc.pool.get_expr(expr).ok_or_else(|| {
                    KernelError::new("INVALID_EXPR", format!("ExprId({}) out of bounds", expr.0))
                })?;

                if delta == DeltaMode::Full
                    && spine_len == 0
                    && hot.loose_bvar_range == 0
                    && (hot.flags & (expr_flags::HAS_LEVEL_PARAM | expr_flags::HAS_FVAR)) == 0
                {
                    if let Some(&w) = tc.scratch.whnf_cache.get(&expr.0) {
                        if w != expr.0 {
                            expr = tc.pool.strip_mdata(ExprId(w));
                            hot = tc.pool.get_expr(expr).ok_or_else(|| {
                                KernelError::new(
                                    "INVALID_EXPR",
                                    format!("ExprId({}) out of bounds", expr.0),
                                )
                            })?;
                        }
                    }
                }

                if hot.loose_bvar_range == 0
                    && (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                    && matches!(
                        hot.tag,
                        ExprTag::App | ExprTag::LetE | ExprTag::Const | ExprTag::Proj
                    )
                {
                    if let Some(&cached_val) = closed_memo.get(&closed_memo_key(expr, delta)) {
                        if spine_len == 0 {
                            state = EvalState::ReturnVal(cached_val);
                        } else {
                            state = EvalState::ApplySpine {
                                val: cached_val,
                                spine,
                                spine_len,
                            };
                        }
                        continue;
                    }
                    if spine_len == 0 {
                        stack.push(WhnfFrame::MemoClosedExpr {
                            expr,
                            delta_used: delta,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        });
                    } else if matches!(hot.tag, ExprTag::LetE | ExprTag::Proj)
                        || (hot.tag == ExprTag::App
                            && tc
                                .pool
                                .get_expr(tc.pool.strip_mdata(ExprId(hot.a)))
                                .is_some_and(|ah| {
                                    matches!(
                                        ah.tag,
                                        ExprTag::App | ExprTag::LetE | ExprTag::Lam | ExprTag::Proj
                                    )
                                }))
                    {
                        stack.push(WhnfFrame::MemoClosedExpr {
                            expr,
                            delta_used: delta,
                            spine,
                            spine_len,
                        });
                        spine = EMPTY_SPINE;
                        spine_len = 0;
                    }
                }

                match hot.tag {
                    ExprTag::MData => unreachable!("strip_mdata stripped MData"),
                    ExprTag::App => {
                        // A nonempty spine bypasses the global WHNF cache. Open or
                        // universe-dependent prefixes also bypass closed_memo, so
                        // keep descending without redispatching an identical state.
                        let mut fn_id;
                        loop {
                            fn_id = ExprId(hot.a);
                            let arg = alloc_lazy_arg::<INTERN>(
                                env, tc, ExprId(hot.b), env_id, env_len, lsubst, delta,
                            )?;
                            spine = alloc_spine_mode::<INTERN>(tc, NbeSpine { arg, prev: spine });
                            spine_len += 1;
                            // Only the outer loop may collect, once the state owns
                            // the entire spine. Stop at the same pressure boundary.
                            if collector.as_deref().is_some_and(|gc| gc.due(tc)) {
                                break;
                            }
                            let Some(next) = tc.pool.get_expr(fn_id) else {
                                break;
                            };
                            if next.tag != ExprTag::App
                                || (next.loose_bvar_range == 0
                                    && next.flags & expr_flags::HAS_LEVEL_PARAM == 0)
                            {
                                break;
                            }
                            hot = next;
                        }
                        state = EvalState::EvalExpr {
                            expr: fn_id,
                            env: env_id,
                            env_len,
                            lsubst,
                            spine,
                            spine_len,
                        };
                    }
                    ExprTag::LetE => {
                        let val_id = ExprId(hot.b);
                        let body_id = ExprId(hot.c);
                        let let_val = alloc_lazy_arg::<INTERN>(
                            env, tc, val_id, env_id, env_len, lsubst, delta,
                        )?;
                        env_id = alloc_env_mode::<INTERN>(
                            tc,
                            NbeEnvFrame {
                                val: let_val,
                                prev: env_id,
                                len: env_len + 1,
                            },
                        );
                        env_len += 1;
                        state = EvalState::EvalExpr {
                            expr: body_id,
                            env: env_id,
                            env_len,
                            lsubst,
                            spine,
                            spine_len,
                        };
                    }
                    ExprTag::BVar => {
                        let idx = hot.a;
                        if idx < env_len {
                            let val = env_lookup(tc, env_id, idx);
                            state = EvalState::ApplySpine {
                                val,
                                spine,
                                spine_len,
                            };
                        } else {
                            let val = alloc_val_mode::<INTERN>(
                                tc,
                                NbeVal::NeutralBVar {
                                    idx: idx - env_len,
                                    spine,
                                },
                            );
                            state = EvalState::ReturnVal(val);
                        }
                    }
                    ExprTag::FVar => {
                        let fvar = FVarId(hot.a);
                        if let Some(decl) = tc.local_ctx.get(fvar) {
                            if let Some(let_expr) = decl.val {
                                // Let-bound FVar zeta-unfolds in BOTH `whnf` and `whnf_core`,
                                // memoized by `(fvar, delta)` to prevent exponential DAG blowup.
                                if let Some(&cached_val) =
                                    fvar_memo.get(&fvar_memo_key(fvar, delta))
                                {
                                    if spine_len == 0 {
                                        state = EvalState::ReturnVal(cached_val);
                                    } else {
                                        state = EvalState::ApplySpine {
                                            val: cached_val,
                                            spine,
                                            spine_len,
                                        };
                                    }
                                    continue;
                                }
                                stack.push(WhnfFrame::MemoFVar {
                                    fvar,
                                    delta_used: delta,
                                    spine,
                                    spine_len,
                                });
                                state = EvalState::EvalExpr {
                                    expr: let_expr,
                                    env: EMPTY_ENV,
                                    env_len: 0,
                                    lsubst: EMPTY_LEVEL_SUBST,
                                    spine: EMPTY_SPINE,
                                    spine_len: 0,
                                };
                                continue;
                            }
                        }
                        let val = alloc_val_mode::<INTERN>(tc, NbeVal::NeutralFVar { fvar, spine });
                        state = EvalState::ReturnVal(val);
                    }
                    ExprTag::Lam => {
                        if spine_len == 0 {
                            let c_env = if hot.loose_bvar_range == 0 {
                                EMPTY_ENV
                            } else {
                                env_id
                            };
                            let c_lsubst = if (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                                EMPTY_LEVEL_SUBST
                            } else {
                                lsubst
                            };
                            let val = alloc_val_mode::<INTERN>(
                                tc,
                                NbeVal::Lam {
                                    expr,
                                    env: c_env,
                                    lsubst: c_lsubst,
                                },
                            );
                            state = EvalState::ReturnVal(val);
                        } else {
                            // Batch spine beta-reduction: peel consecutive Lambdas in a tight loop.
                            let mut cur = expr;
                            let mut cur_hot = hot;
                            while cur_hot.tag == ExprTag::Lam && spine_len > 0 {
                                let sp_node = *tc.nbe.get_spine(spine);
                                spine = sp_node.prev;
                                spine_len -= 1;
                                env_id = alloc_env_mode::<INTERN>(
                                    tc,
                                    NbeEnvFrame {
                                        val: sp_node.arg,
                                        prev: env_id,
                                        len: env_len + 1,
                                    },
                                );
                                env_len += 1;
                                cur = tc.pool.strip_mdata(ExprId(cur_hot.b));
                                cur_hot = tc.pool.get_expr(cur).ok_or_else(|| {
                                    KernelError::new(
                                        "INVALID_EXPR",
                                        format!("ExprId({}) out of bounds", cur.0),
                                    )
                                })?;
                            }
                            state = EvalState::EvalExpr {
                                expr: cur,
                                env: env_id,
                                env_len,
                                lsubst,
                                spine,
                                spine_len,
                            };
                        }
                    }
                    ExprTag::ForallE => {
                        if spine_len > 0 {
                            return Err(KernelError::new(
                                "APP_NON_FUNCTION",
                                "ForallE applied to arguments",
                            ));
                        }
                        let c_env = if hot.loose_bvar_range == 0 {
                            EMPTY_ENV
                        } else {
                            env_id
                        };
                        let c_lsubst = if (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                            EMPTY_LEVEL_SUBST
                        } else {
                            lsubst
                        };
                        let val = alloc_val_mode::<INTERN>(
                            tc,
                            NbeVal::Pi {
                                expr,
                                env: c_env,
                                lsubst: c_lsubst,
                            },
                        );
                        state = EvalState::ReturnVal(val);
                    }
                    ExprTag::Sort => {
                        if spine_len > 0 {
                            return Err(KernelError::new(
                                "APP_NON_FUNCTION",
                                "Sort applied to arguments",
                            ));
                        }
                        let raw_l = LevelId(hot.a);
                        let inst_l = if !lsubst.is_empty()
                            && (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0
                        {
                            subst_level_with_id(&mut tc.pool, &tc.scratch.nbe_levels, raw_l, lsubst)
                        } else {
                            raw_l
                        };
                        let val = alloc_val_mode::<INTERN>(tc, NbeVal::Sort(inst_l));
                        state = EvalState::ReturnVal(val);
                    }
                    ExprTag::LitNat => {
                        if spine_len > 0 {
                            return Err(KernelError::new(
                                "APP_NON_FUNCTION",
                                "LitNat applied to arguments",
                            ));
                        }
                        let val = if hot.c == 0 {
                            let n = ((hot.b as u64) << 32) | (hot.a as u64);
                            alloc_val_mode::<INTERN>(tc, NbeVal::LitNatSmall(n))
                        } else {
                            let b = tc
                                .pool
                                .get_bignat(expr)
                                .ok_or_else(|| {
                                    KernelError::new("INVALID_EXPR", "invalid LitNat node")
                                })?
                                .clone();
                            alloc_big_nat_val(tc, b)
                        };
                        state = EvalState::ReturnVal(val);
                    }
                    ExprTag::LitStr => {
                        if spine_len > 0 {
                            return Err(KernelError::new(
                                "APP_NON_FUNCTION",
                                "LitStr applied to arguments",
                            ));
                        }
                        let val = alloc_val_mode::<INTERN>(tc, NbeVal::LitStr(expr));
                        state = EvalState::ReturnVal(val);
                    }
                    ExprTag::Proj => {
                        let struct_name = NameId(hot.a);
                        let field_idx = hot.b;
                        let struct_expr = ExprId(hot.c);
                        stack.push(WhnfFrame::ReduceProj {
                            struct_name,
                            field_idx,
                            spine,
                            spine_len,
                            prev_delta: delta,
                        });
                        if delta == DeltaMode::Off && allow_root_proj && spine_len == 0 {
                            allow_root_proj = false;
                            delta = DeltaMode::Full;
                        } else {
                            delta = match delta {
                                DeltaMode::Off => DeltaMode::Off,
                                DeltaMode::AbbrevStrict => DeltaMode::AbbrevStrict,
                                DeltaMode::AbbrevNat | DeltaMode::Full => DeltaMode::Full,
                            };
                        }
                        state = EvalState::EvalExpr {
                            expr: struct_expr,
                            env: env_id,
                            env_len,
                            lsubst,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        };
                    }
                    ExprTag::Const => {
                        let name = NameId(hot.a);
                        let const_ls = if hot.c == 0 {
                            EMPTY_LEVEL_SLICE
                        } else if lsubst.is_empty()
                            || (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                        {
                            let raw_ls = tc.pool.get_const_levels(expr).ok_or_else(|| {
                                KernelError::new("INVALID_EXPR", "invalid Const level slice")
                            })?;
                            tc.scratch.nbe_levels.intern_levels(raw_ls)
                        } else {
                            inst_const_levels_id(
                                &mut tc.pool,
                                &mut tc.scratch.nbe_levels,
                                expr,
                                lsubst,
                            )?
                        };
                        state = EvalState::ApplyConst {
                            name,
                            const_ls,
                            spine,
                            spine_len,
                        };
                    }
                }
            }

            EvalState::ApplySpine {
                val,
                spine,
                spine_len,
            } => match *tc.nbe.get_val(val) {
                NbeVal::Thunk {
                    expr,
                    env: t_env,
                    lsubst,
                    alloc_delta,
                } => {
                    if delta != alloc_delta {
                        if let Some(&cached) = thunk_delta_memo.get(&thunk_delta_key(val, delta)) {
                            if spine_len == 0 {
                                state = EvalState::ReturnVal(cached);
                            } else {
                                state = EvalState::ApplySpine {
                                    val: cached,
                                    spine,
                                    spine_len,
                                };
                            }
                            continue;
                        }
                    }
                    let t_env_len = compute_env_len(tc, t_env);
                    stack.push(WhnfFrame::MemoThunk {
                        thunk_val: val,
                        spine,
                        spine_len,
                        prev_delta: delta,
                    });
                    state = EvalState::EvalExpr {
                        expr,
                        env: t_env,
                        env_len: t_env_len,
                        lsubst,
                        spine: EMPTY_SPINE,
                        spine_len: 0,
                    };
                }
                NbeVal::MemoConst {
                    name,
                    levels,
                    spine: mc_spine,
                    alloc_delta,
                } => {
                    if delta != alloc_delta {
                        if let Some(&cached) = thunk_delta_memo.get(&thunk_delta_key(val, delta)) {
                            if spine_len == 0 {
                                state = EvalState::ReturnVal(cached);
                            } else {
                                state = EvalState::ApplySpine {
                                    val: cached,
                                    spine,
                                    spine_len,
                                };
                            }
                            continue;
                        }
                    }
                    let mc_len = compute_spine_len(tc, mc_spine);
                    stack.push(WhnfFrame::MemoThunk {
                        thunk_val: val,
                        spine,
                        spine_len,
                        prev_delta: delta,
                    });
                    state = EvalState::ApplyConst {
                        name,
                        const_ls: levels,
                        spine: mc_spine,
                        spine_len: mc_len,
                    };
                }
                NbeVal::Lam {
                    expr: lam_expr,
                    env: mut c_env,
                    lsubst,
                } => {
                    if spine_len == 0 {
                        state = EvalState::ReturnVal(val);
                    } else {
                        let sp_node = *tc.nbe.get_spine(spine);
                        if spine_len == 1
                            && delta == DeltaMode::Full
                            && !allow_root_proj
                            && lam_expr != *active_memo_lam_expr
                        {
                            if let NbeVal::LitNatSmall(arg_nat) = *tc.nbe.get_val(sp_node.arg) {
                                if arg_nat >= 2 {
                                    if let Some(&cached) = lam_nat_memo.get(&(val, arg_nat)) {
                                        state = EvalState::ReturnVal(cached);
                                        continue;
                                    }
                                    stack.push(WhnfFrame::MemoLamNat {
                                        lam_val: val,
                                        arg_nat,
                                        prev_expr: *active_memo_lam_expr,
                                    });
                                    *active_memo_lam_expr = lam_expr;
                                }
                            }
                        }
                        let mut cur_spine = sp_node.prev;
                        let mut cur_spine_len = spine_len - 1;
                        let mut c_env_len = compute_env_len(tc, c_env) + 1;
                        c_env = alloc_env_mode::<INTERN>(
                            tc,
                            NbeEnvFrame {
                                val: sp_node.arg,
                                prev: c_env,
                                len: c_env_len,
                            },
                        );
                        let body = lam_body(&tc.pool, lam_expr).ok_or_else(|| {
                            KernelError::new("INVALID_EXPR", "invalid lambda closure expression")
                        })?;
                        let mut cur = tc.pool.strip_mdata(body);
                        while cur_spine_len > 0 {
                            let cur_hot = tc.pool.get_expr(cur).ok_or_else(|| {
                                KernelError::new(
                                    "INVALID_EXPR",
                                    format!("ExprId({}) out of bounds", cur.0),
                                )
                            })?;
                            if cur_hot.tag != ExprTag::Lam {
                                break;
                            }
                            let next_sp = *tc.nbe.get_spine(cur_spine);
                            cur_spine = next_sp.prev;
                            cur_spine_len -= 1;
                            c_env_len += 1;
                            c_env = alloc_env_mode::<INTERN>(
                                tc,
                                NbeEnvFrame {
                                    val: next_sp.arg,
                                    prev: c_env,
                                    len: c_env_len,
                                },
                            );
                            cur = tc.pool.strip_mdata(ExprId(cur_hot.b));
                        }
                        state = EvalState::EvalExpr {
                            expr: cur,
                            env: c_env,
                            env_len: c_env_len,
                            lsubst,
                            spine: cur_spine,
                            spine_len: cur_spine_len,
                        };
                    }
                }
                NbeVal::ConstLazy {
                    name,
                    levels,
                    spine: old_spine,
                } => {
                    if spine_len == 0 && old_spine == EMPTY_SPINE {
                        state = EvalState::ApplyConst {
                            name,
                            const_ls: levels,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        };
                    } else {
                        let (combined, comb_len) =
                            concat_spines_mode::<INTERN>(tc, old_spine, spine, spine_len);
                        state = EvalState::ApplyConst {
                            name,
                            const_ls: levels,
                            spine: combined,
                            spine_len: comb_len,
                        };
                    }
                }
                NbeVal::NeutralFVar {
                    fvar,
                    spine: old_spine,
                } => {
                    if spine_len == 0 {
                        state = EvalState::ReturnVal(val);
                    } else {
                        let (combined, _) =
                            concat_spines_mode::<INTERN>(tc, old_spine, spine, spine_len);
                        let nv = alloc_val_mode::<INTERN>(
                            tc,
                            NbeVal::NeutralFVar {
                                fvar,
                                spine: combined,
                            },
                        );
                        state = EvalState::ReturnVal(nv);
                    }
                }
                NbeVal::NeutralBVar {
                    idx,
                    spine: old_spine,
                } => {
                    if spine_len == 0 {
                        state = EvalState::ReturnVal(val);
                    } else {
                        let (combined, _) =
                            concat_spines_mode::<INTERN>(tc, old_spine, spine, spine_len);
                        let nv = alloc_val_mode::<INTERN>(
                            tc,
                            NbeVal::NeutralBVar {
                                idx,
                                spine: combined,
                            },
                        );
                        state = EvalState::ReturnVal(nv);
                    }
                }
                NbeVal::NeutralProj { struct_name, field_idx, pair } => {
                    let NbeSpine { arg: struct_val, prev: old_spine } = *tc.nbe.get_spine(pair);
                    if delta != DeltaMode::Off
                        && !is_proj_struct_irreducible(env, tc, struct_name, struct_val)
                    {
                        let (combined, comb_len) = if spine_len == 0 {
                            (old_spine, compute_spine_len(tc, old_spine))
                        } else {
                            concat_spines_mode::<INTERN>(tc, old_spine, spine, spine_len)
                        };
                        stack.push(WhnfFrame::ReduceProj {
                            struct_name,
                            field_idx,
                            spine: combined,
                            spine_len: comb_len,
                            prev_delta: delta,
                        });
                        delta = match delta {
                            DeltaMode::Off => DeltaMode::Off,
                            DeltaMode::AbbrevStrict => DeltaMode::AbbrevStrict,
                            DeltaMode::AbbrevNat | DeltaMode::Full => DeltaMode::Full,
                        };
                        state = EvalState::ApplySpine {
                            val: struct_val,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        };
                    } else if spine_len == 0 {
                        state = EvalState::ReturnVal(val);
                    } else {
                        let (combined, _) =
                            concat_spines_mode::<INTERN>(tc, old_spine, spine, spine_len);
                        let nv = alloc_projection_mode::<INTERN>(tc, struct_name, field_idx, struct_val, combined);
                        state = EvalState::ReturnVal(nv);
                    }
                }
                NbeVal::Sort(_)
                | NbeVal::Pi { .. }
                | NbeVal::LitNatSmall(_)
                | NbeVal::LitNatBig(_)
                | NbeVal::LitStr(_) => {
                    if spine_len > 0 {
                        return Err(KernelError::new(
                            "APP_NON_FUNCTION",
                            "non-function value applied to arguments",
                        ));
                    }
                    state = EvalState::ReturnVal(val);
                }
            },

            EvalState::ApplyConst {
                name,
                const_ls,
                spine,
                spine_len,
            } => {
                // 1. Native `Nat.succ` + 14 binary `Nat` ops (strictly excluding `Nat.log2`/`Nat.pred`).
                if const_ls.is_empty()
                    && Some(name) == env.well_known.nat_succ
                    && spine_len >= 1
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    let sp0 = *tc.nbe.get_spine(spine);
                    let arg0 = sp0.arg;
                    if let Some(n0) = val_as_nat_arg(tc, env, arg0) {
                        let res = eval_nat_succ_arg::<INTERN>(tc, n0);
                        if spine_len == 1 {
                            state = EvalState::ReturnVal(res);
                        } else {
                            state = EvalState::ApplySpine {
                                val: res,
                                spine: sp0.prev,
                                spine_len: spine_len - 1,
                            };
                        }
                        continue;
                    }
                    let trailing = if spine_len == 1 {
                        EMPTY_VAL_SLICE
                    } else {
                        push_spine_to_val_buf(tc, sp0.prev)
                    };
                    stack.push(WhnfFrame::NatSucc {
                        const_ls,
                        trailing,
                        prev_delta: delta,
                    });
                    delta = match delta {
                        DeltaMode::Full => DeltaMode::Full,
                        DeltaMode::AbbrevStrict => DeltaMode::AbbrevStrict,
                        DeltaMode::Off | DeltaMode::AbbrevNat => DeltaMode::AbbrevNat,
                    };
                    state = EvalState::ApplySpine {
                        val: arg0,
                        spine: EMPTY_SPINE,
                        spine_len: 0,
                    };
                    continue;
                }

                if let Some(op) = env.well_known.nat_bin_op(name) {
                    if const_ls.is_empty() && env.is_registered(tc.decl_cutoff, name) {
                        if spine_len >= 2 {
                            let sp0 = *tc.nbe.get_spine(spine);
                            let arg0 = sp0.arg;
                            let sp1 = *tc.nbe.get_spine(sp0.prev);
                            let arg1 = sp1.arg;
                            if !is_manifestly_stuck_fvar(tc, arg0)
                                && !is_manifestly_stuck_fvar(tc, arg1)
                            {
                                let n0_opt = val_as_nat_arg(tc, env, arg0);
                                let n1_opt = val_as_nat_arg(tc, env, arg1);
                                if let (Some(n0), Some(n1)) = (n0_opt, n1_opt) {
                                    match eval_native_nat_binop_args(
                                        env,
                                        tc,
                                        op,
                                        (n0, arg0),
                                        (n1, arg1),
                                    ) {
                                        NativeNatEval::Reduced(res_raw) => {
                                            let res_val =
                                                canonicalize_nat_result::<INTERN>(tc, res_raw);
                                            if spine_len == 2 {
                                                state = EvalState::ReturnVal(res_val);
                                            } else {
                                                state = EvalState::ApplySpine {
                                                    val: res_val,
                                                    spine: sp1.prev,
                                                    spine_len: spine_len - 2,
                                                };
                                            }
                                            continue;
                                        }
                                        NativeNatEval::CapExceeded => {
                                            let stuck = alloc_val_mode::<INTERN>(
                                                tc,
                                                NbeVal::ConstLazy {
                                                    name,
                                                    levels: const_ls,
                                                    spine,
                                                },
                                            );
                                            state = EvalState::ReturnVal(stuck);
                                            continue;
                                        }
                                        NativeNatEval::CannotEval => {
                                            if delta == DeltaMode::Full {
                                                state = EvalState::DeltaUnfold {
                                                    name,
                                                    const_ls,
                                                    spine,
                                                    spine_len,
                                                };
                                            } else {
                                                let stuck = alloc_val_mode::<INTERN>(
                                                    tc,
                                                    NbeVal::ConstLazy {
                                                        name,
                                                        levels: const_ls,
                                                        spine,
                                                    },
                                                );
                                                state = EvalState::ReturnVal(stuck);
                                            }
                                            continue;
                                        }
                                    }
                                }
                                let trailing = if spine_len == 2 {
                                    EMPTY_VAL_SLICE
                                } else {
                                    push_spine_to_val_buf(tc, sp1.prev)
                                };
                                let arg1_first = matches!(
                                    op,
                                    NativeNatBinOp::Add
                                        | NativeNatBinOp::Sub
                                        | NativeNatBinOp::Mul
                                        | NativeNatBinOp::Pow
                                ) && !is_already_lit_nat(tc, arg0);
                                if arg1_first {
                                    if let Some(first_n) = n1_opt {
                                        stack.push(WhnfFrame::NatBinOp2 {
                                            op,
                                            name,
                                            const_ls,
                                            first_nat: first_n,
                                            first_val: arg1,
                                            arg1_first: true,
                                            trailing,
                                            prev_delta: delta,
                                        });
                                        delta = match delta {
                                            DeltaMode::Full => DeltaMode::Full,
                                            DeltaMode::AbbrevStrict => DeltaMode::AbbrevStrict,
                                            DeltaMode::Off | DeltaMode::AbbrevNat => {
                                                DeltaMode::AbbrevNat
                                            }
                                        };
                                        state = EvalState::ApplySpine {
                                            val: arg0,
                                            spine: EMPTY_SPINE,
                                            spine_len: 0,
                                        };
                                        continue;
                                    }
                                } else if let Some(first_n) = n0_opt {
                                    stack.push(WhnfFrame::NatBinOp2 {
                                        op,
                                        name,
                                        const_ls,
                                        first_nat: first_n,
                                        first_val: arg0,
                                        arg1_first: false,
                                        trailing,
                                        prev_delta: delta,
                                    });
                                    delta = match delta {
                                        DeltaMode::Full => DeltaMode::Full,
                                        DeltaMode::AbbrevStrict => DeltaMode::AbbrevStrict,
                                        DeltaMode::Off | DeltaMode::AbbrevNat => {
                                            DeltaMode::AbbrevNat
                                        }
                                    };
                                    state = EvalState::ApplySpine {
                                        val: arg1,
                                        spine: EMPTY_SPINE,
                                        spine_len: 0,
                                    };
                                    continue;
                                }
                                let (first_arg, other_arg) = if arg1_first {
                                    (arg1, arg0)
                                } else {
                                    (arg0, arg1)
                                };
                                stack.push(WhnfFrame::NatBinOp1 {
                                    op,
                                    name,
                                    const_ls,
                                    other_arg,
                                    arg1_first,
                                    trailing,
                                    prev_delta: delta,
                                });
                                delta = match delta {
                                    DeltaMode::Full => DeltaMode::Full,
                                    DeltaMode::AbbrevStrict => DeltaMode::AbbrevStrict,
                                    DeltaMode::Off | DeltaMode::AbbrevNat => DeltaMode::AbbrevNat,
                                };
                                state = EvalState::ApplySpine {
                                    val: first_arg,
                                    spine: EMPTY_SPINE,
                                    spine_len: 0,
                                };
                                continue;
                            }
                        } else if spine_len + pending_spine_args(stack) >= 2 {
                            // Do not delta-unfold a native `Nat` binary operator while pending
                            // caller arguments (`MemoThunk` / `MemoFVar` / `MemoClosedExpr`) are
                            // still waiting on `stack`; return `ConstLazy` so `ApplySpine` combines
                            // the full spine and hits the native evaluator.
                            let val = alloc_val_mode::<INTERN>(
                                tc,
                                NbeVal::ConstLazy {
                                    name,
                                    levels: const_ls,
                                    spine,
                                },
                            );
                            state = EvalState::ReturnVal(val);
                            continue;
                        }
                    }
                }

                // 2. Quotient reduction (`Quot.lift` / `Quot.ind`, gated on `env.quot_ctor`).
                if env.quot_ctor(tc.decl_cutoff).is_some() {
                    if env.quot_lift(tc.decl_cutoff) == Some(name) && spine_len >= 6 {
                        let args = push_spine_to_val_buf(tc, spine);
                        let major = tc.scratch.val_buf[args.start as usize + 5];
                        stack.push(WhnfFrame::QuotReduce {
                            kind: QuotRedKind::Lift,
                            name,
                            const_ls,
                            args,
                            prev_delta: delta,
                        });
                        delta = if delta == DeltaMode::AbbrevStrict {
                            DeltaMode::AbbrevStrict
                        } else {
                            DeltaMode::Full
                        };
                        state = EvalState::ApplySpine {
                            val: major,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        };
                        continue;
                    }
                    if env.quot_ind(tc.decl_cutoff) == Some(name) && spine_len >= 5 {
                        let args = push_spine_to_val_buf(tc, spine);
                        let major = tc.scratch.val_buf[args.start as usize + 4];
                        stack.push(WhnfFrame::QuotReduce {
                            kind: QuotRedKind::Ind,
                            name,
                            const_ls,
                            args,
                            prev_delta: delta,
                        });
                        delta = if delta == DeltaMode::AbbrevStrict {
                            DeltaMode::AbbrevStrict
                        } else {
                            DeltaMode::Full
                        };
                        state = EvalState::ApplySpine {
                            val: major,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        };
                        continue;
                    }
                }

                // 3. Recursor iota reduction (major-only evaluation!).
                if let Some(rec) = env.get_rec(tc.decl_cutoff, name) {
                    let major_idx =
                        (rec.num_params + rec.num_motives + rec.num_minors + rec.num_indices)
                            as usize;
                    if (spine_len as usize) > major_idx {
                        let const_ls_len = const_ls.len(&tc.scratch.nbe_levels);
                        if const_ls_len != rec.level_params.len() {
                            return Err(KernelError::new(
                                "CONST_LEVEL_ARITY",
                                format!(
                                    "recursor {} expects {} universe args, got {}",
                                    env.arena.format_name(name),
                                    rec.level_params.len(),
                                    const_ls_len
                                ),
                            ));
                        }
                        let args = push_spine_to_val_buf(tc, spine);
                        let major = tc.scratch.val_buf[args.start as usize + major_idx];
                        let immediate_major = match *tc.nbe.get_val(major) {
                            NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) => true,
                            NbeVal::ConstLazy { name: c_name, .. } => {
                                env.get_ctor(tc.decl_cutoff, c_name).is_some()
                            }
                            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => false,
                        };
                        let fast_step = if immediate_major {
                            let allow_infer_eta = delta != DeltaMode::AbbrevStrict;
                            Some(try_reduce_recursor_with_major::<INTERN>(
                                env,
                                tc,
                                rec,
                                const_ls,
                                args,
                                major_idx,
                                major,
                                delta,
                                allow_infer_eta,
                                rec_ih_memo,
                            )?)
                        } else if delta != DeltaMode::AbbrevStrict
                            && is_k_like_shape(rec)
                            && !is_manifest_ctor_thunk(tc, major, rec)
                        {
                            // For K-like recursors (`Eq.rec`, etc.), check type-level K reduction
                            // before forcing `major` so large Prop proofs (`Nat.eq_of_beq_eq_true`
                            // on `10^9`) are not unfolded unnecessarily.
                            try_k_like_rec_step::<INTERN>(
                                env, tc, rec, const_ls, args, major_idx, major, delta,
                            )?
                        } else {
                            None
                        };
                        if let Some(step) = fast_step {
                            match step {
                                RecStep::ApplyVal {
                                    val,
                                    spine: r_spine,
                                    spine_len: r_len,
                                } => {
                                    pop_val_slice(&mut tc.scratch.val_buf, args);
                                    state = EvalState::ApplySpine {
                                        val,
                                        spine: r_spine,
                                        spine_len: r_len,
                                    };
                                    continue;
                                }
                                RecStep::EvalEnv {
                                    expr,
                                    env: r_env,
                                    env_len,
                                    lsubst,
                                    spine: r_spine,
                                    spine_len: r_len,
                                } => {
                                    pop_val_slice(&mut tc.scratch.val_buf, args);
                                    state = EvalState::EvalExpr {
                                        expr,
                                        env: r_env,
                                        env_len,
                                        lsubst,
                                        spine: r_spine,
                                        spine_len: r_len,
                                    };
                                    continue;
                                }
                                RecStep::Reduced {
                                    rule_rhs,
                                    lsubst,
                                    spine: r_spine,
                                    spine_len: r_len,
                                } => {
                                    pop_val_slice(&mut tc.scratch.val_buf, args);
                                    state = EvalState::EvalExpr {
                                        expr: rule_rhs,
                                        env: EMPTY_ENV,
                                        env_len: 0,
                                        lsubst,
                                        spine: r_spine,
                                        spine_len: r_len,
                                    };
                                    continue;
                                }
                                RecStep::ExpandLitStr(_) => {
                                    unreachable!("LitNat/ctor major cannot return ExpandLitStr")
                                }
                                RecStep::Stuck => {
                                    pop_val_slice(&mut tc.scratch.val_buf, args);
                                    let stuck = alloc_val_mode::<INTERN>(
                                        tc,
                                        NbeVal::ConstLazy {
                                            name,
                                            levels: const_ls,
                                            spine,
                                        },
                                    );
                                    state = EvalState::ReturnVal(stuck);
                                    continue;
                                }
                            }
                        }
                        stack.push(WhnfFrame::RecursorMajor {
                            name,
                            const_ls,
                            args,
                            major_idx,
                            prev_delta: delta,
                        });
                        delta = if delta == DeltaMode::AbbrevStrict {
                            DeltaMode::AbbrevStrict
                        } else {
                            DeltaMode::Full
                        };
                        state = EvalState::ApplySpine {
                            val: major,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        };
                        continue;
                    }
                }

                // 4. Delta unfolding (safe `Definition` ONLY when `delta != Off`; never `Theorem`).
                state = EvalState::DeltaUnfold {
                    name,
                    const_ls,
                    spine,
                    spine_len,
                };
            }

            EvalState::DeltaUnfold {
                name,
                const_ls,
                spine,
                spine_len,
            } => {
                if delta != DeltaMode::Off {
                    if let Some(decl_id) = env.get_registered(tc.decl_cutoff, name) {
                        let unfold_info = match env.arena.get_decl(decl_id) {
                            Decl::Definition {
                                level_params,
                                val,
                                hints,
                                safety: DefinitionSafety::Safe,
                                ..
                            } if delta == DeltaMode::Full
                                || matches!(hints, ReducibilityHints::Abbrev) =>
                            {
                                Some((level_params.as_ref(), *val))
                            }
                            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => None,
                        };
                        if let Some((level_params, val_expr)) = unfold_info {
                            let const_ls_len = const_ls.len(&tc.scratch.nbe_levels);
                            if const_ls_len != level_params.len() {
                                return Err(KernelError::new(
                                    "CONST_LEVEL_ARITY",
                                    format!(
                                        "constant {} expects {} universe args, got {}",
                                        env.arena.format_name(name),
                                        level_params.len(),
                                        const_ls_len
                                    ),
                                ));
                            }

                            let fast =
                                get_or_analyze_fast_decl(env, tc, decl_id, level_params, val_expr);
                            match fast {
                                FastDecl::Proj {
                                    arity,
                                    arg_idx,
                                    struct_name,
                                    field_idx,
                                } if spine_len >= arity as u32 => {
                                    let mut cur_sp = spine;
                                    let mut struct_val = ValId(0);
                                    for i in 0..arity {
                                        let sp_node = *tc.nbe.get_spine(cur_sp);
                                        if i == arg_idx {
                                            struct_val = sp_node.arg;
                                        }
                                        cur_sp = sp_node.prev;
                                    }
                                    let rem_spine_len = spine_len - arity as u32;
                                    if let NbeVal::ConstLazy {
                                        name: c_name,
                                        spine: c_spine,
                                        ..
                                    } = *tc.nbe.get_val(struct_val)
                                    {
                                        if let Some(ctor) = env.get_ctor(tc.decl_cutoff, c_name) {
                                            if ctor.indep_ind == struct_name
                                                && (field_idx as usize) < ctor.num_fields as usize
                                            {
                                                let total_expected =
                                                    (ctor.num_params + ctor.num_fields) as usize;
                                                let target_idx =
                                                    ctor.num_params as usize + field_idx as usize;
                                                if let Some(field_val) = spine_exact_len_get(
                                                    tc,
                                                    c_spine,
                                                    total_expected,
                                                    target_idx,
                                                ) {
                                                    state = EvalState::ApplySpine {
                                                        val: field_val,
                                                        spine: cur_sp,
                                                        spine_len: rem_spine_len,
                                                    };
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                    stack.push(WhnfFrame::ReduceProj {
                                        struct_name,
                                        field_idx,
                                        spine: cur_sp,
                                        spine_len: rem_spine_len,
                                        prev_delta: delta,
                                    });
                                    delta = match delta {
                                        DeltaMode::Off => DeltaMode::Off,
                                        DeltaMode::AbbrevStrict => DeltaMode::AbbrevStrict,
                                        DeltaMode::AbbrevNat | DeltaMode::Full => DeltaMode::Full,
                                    };
                                    state = EvalState::ApplySpine {
                                        val: struct_val,
                                        spine: EMPTY_SPINE,
                                        spine_len: 0,
                                    };
                                    continue;
                                }
                                FastDecl::ForwardArg {
                                    arity,
                                    head_arg_idx,
                                    num_out_args,
                                    arg_indices,
                                } if spine_len >= arity as u32 => {
                                    let mut cur_sp = spine;
                                    let mut argv = [ValId(0); 16];
                                    for slot in argv.iter_mut().take(arity as usize) {
                                        let sp_node = *tc.nbe.get_spine(cur_sp);
                                        *slot = sp_node.arg;
                                        cur_sp = sp_node.prev;
                                    }
                                    let mut out_sp = cur_sp;
                                    for &idx in arg_indices[..num_out_args as usize].iter().rev() {
                                        out_sp = alloc_spine_mode::<INTERN>(
                                            tc,
                                            NbeSpine {
                                                arg: argv[idx as usize],
                                                prev: out_sp,
                                            },
                                        );
                                    }
                                    state = EvalState::ApplySpine {
                                        val: argv[head_arg_idx as usize],
                                        spine: out_sp,
                                        spine_len: spine_len - arity as u32 + num_out_args as u32,
                                    };
                                    continue;
                                }
                                FastDecl::ForwardConst {
                                    arity,
                                    num_out_args,
                                    same_levels_as_decl,
                                    target_has_lparam,
                                    target,
                                    target_const_expr,
                                    arg_indices,
                                } if spine_len >= arity as u32 => {
                                    let mut cur_sp = spine;
                                    let mut argv = [ValId(0); 16];
                                    for slot in argv.iter_mut().take(arity as usize) {
                                        let sp_node = *tc.nbe.get_spine(cur_sp);
                                        *slot = sp_node.arg;
                                        cur_sp = sp_node.prev;
                                    }
                                    let mut out_sp = cur_sp;
                                    for &idx in arg_indices[..num_out_args as usize].iter().rev() {
                                        out_sp = alloc_spine_mode::<INTERN>(
                                            tc,
                                            NbeSpine {
                                                arg: argv[idx as usize],
                                                prev: out_sp,
                                            },
                                        );
                                    }
                                    let target_ls = if same_levels_as_decl {
                                        const_ls
                                    } else if !target_has_lparam {
                                        let raw_ls = tc
                                            .pool
                                            .get_const_levels(target_const_expr)
                                            .ok_or_else(|| {
                                                KernelError::new(
                                                    "INVALID_EXPR",
                                                    "invalid Const level slice",
                                                )
                                            })?;
                                        tc.scratch.nbe_levels.intern_levels(raw_ls)
                                    } else {
                                        inst_const_levels_from_params(
                                            &mut tc.pool,
                                            &mut tc.scratch.nbe_levels,
                                            target_const_expr,
                                            level_params,
                                            const_ls,
                                        )?
                                    };
                                    state = EvalState::ApplyConst {
                                        name: target,
                                        const_ls: target_ls,
                                        spine: out_sp,
                                        spine_len: spine_len - arity as u32 + num_out_args as u32,
                                    };
                                    continue;
                                }
                                FastDecl::PeeledBody {
                                    arity,
                                    body,
                                    used_args,
                                    body_has_lparam,
                                    memoize,
                                } if spine_len >= arity as u32 => {
                                    let do_memo = memoize
                                        && delta == DeltaMode::Full
                                        && (1..=4).contains(&arity);
                                    let mut cur_spine = spine;
                                    let mut cur_spine_len = spine_len;
                                    let mut new_env = EMPTY_ENV;
                                    let mut dummy_unused: Option<ValId> = None;
                                    if do_memo {
                                        let mut key_args = [SmallValKey::Unused; 4];
                                        let mut raw_args = [ValId(0); 4];
                                        let mut s = spine;
                                        for i in 0..arity as usize {
                                            let sp_node = *tc.nbe.get_spine(s);
                                            s = sp_node.prev;
                                            if ((used_args >> i) & 1) != 0 {
                                                raw_args[i] = sp_node.arg;
                                                key_args[i] = canonicalize_val_key(tc, sp_node.arg);
                                            }
                                        }
                                        let key = ValAppMemoKey {
                                            name,
                                            levels: const_ls,
                                            arity: arity as u8,
                                            args: key_args,
                                        };
                                        let rem_len = spine_len - arity as u32;
                                        if let Some(&cached) = val_app_memo.get(&key) {
                                            if rem_len == 0 {
                                                state = EvalState::ReturnVal(cached);
                                            } else {
                                                state = EvalState::ApplySpine {
                                                    val: cached,
                                                    spine: s,
                                                    spine_len: rem_len,
                                                };
                                            }
                                            continue;
                                        }
                                        memo_app_keys.push(key);
                                        stack.push(WhnfFrame::MemoApp {
                                            gen: val_app_memo.generation(),
                                            spine: s,
                                            spine_len: rem_len,
                                        });
                                        cur_spine = EMPTY_SPINE;
                                        cur_spine_len = 0;
                                        for (i, raw_arg) in raw_args
                                            .iter()
                                            .copied()
                                            .enumerate()
                                            .take(arity as usize)
                                        {
                                            let arg_val = if ((used_args >> i) & 1) == 0 {
                                                *dummy_unused.get_or_insert_with(|| {
                                                    alloc_val_mode::<INTERN>(
                                                        tc,
                                                        NbeVal::Sort(LevelId::ZERO),
                                                    )
                                                })
                                            } else {
                                                raw_arg
                                            };
                                            new_env = alloc_env_mode::<INTERN>(
                                                tc,
                                                NbeEnvFrame {
                                                    val: arg_val,
                                                    prev: new_env,
                                                    len: (i as u32) + 1,
                                                },
                                            );
                                        }
                                    } else {
                                        for i in 0..arity as usize {
                                            let sp_node = *tc.nbe.get_spine(cur_spine);
                                            cur_spine = sp_node.prev;
                                            cur_spine_len -= 1;
                                            let arg_val = if ((used_args >> i) & 1) == 0 {
                                                *dummy_unused.get_or_insert_with(|| {
                                                    alloc_val_mode::<INTERN>(
                                                        tc,
                                                        NbeVal::Sort(LevelId::ZERO),
                                                    )
                                                })
                                            } else {
                                                sp_node.arg
                                            };
                                            new_env = alloc_env_mode::<INTERN>(
                                                tc,
                                                NbeEnvFrame {
                                                    val: arg_val,
                                                    prev: new_env,
                                                    len: (i as u32) + 1,
                                                },
                                            );
                                        }
                                    }
                                    let lsubst = if body_has_lparam {
                                        let lp = tc
                                            .scratch
                                            .nbe_levels
                                            .intern_names_as_levels(level_params);
                                        tc.scratch.nbe_levels.intern_subst(lp, const_ls)
                                    } else {
                                        EMPTY_LEVEL_SUBST
                                    };
                                    state = EvalState::EvalExpr {
                                        expr: body,
                                        env: new_env,
                                        env_len: arity as u32,
                                        lsubst,
                                        spine: cur_spine,
                                        spine_len: cur_spine_len,
                                    };
                                    continue;
                                }
                                FastDecl::ZeroArity {
                                    body,
                                    body_has_lparam,
                                } => {
                                    let lsubst = if body_has_lparam {
                                        let lp = tc
                                            .scratch
                                            .nbe_levels
                                            .intern_names_as_levels(level_params);
                                        tc.scratch.nbe_levels.intern_subst(lp, const_ls)
                                    } else {
                                        EMPTY_LEVEL_SUBST
                                    };
                                    state = EvalState::EvalExpr {
                                        expr: body,
                                        env: EMPTY_ENV,
                                        env_len: 0,
                                        lsubst,
                                        spine,
                                        spine_len,
                                    };
                                    continue;
                                }
                                FastDecl::Proj { .. } | FastDecl::ForwardArg { .. } | FastDecl::ForwardConst { .. } | FastDecl::PeeledBody { .. } => {
                                    // Partial application (`spine_len < arity`): evaluate unpeeled `val_expr`.
                                    let lsubst = if !level_params.is_empty()
                                        && tc.pool.get_expr(val_expr).is_some_and(|h| {
                                            (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0
                                        }) {
                                        let lp = tc
                                            .scratch
                                            .nbe_levels
                                            .intern_names_as_levels(level_params);
                                        tc.scratch.nbe_levels.intern_subst(lp, const_ls)
                                    } else {
                                        EMPTY_LEVEL_SUBST
                                    };
                                    state = EvalState::EvalExpr {
                                        expr: val_expr,
                                        env: EMPTY_ENV,
                                        env_len: 0,
                                        lsubst,
                                        spine,
                                        spine_len,
                                    };
                                    continue;
                                }
                            }
                        }
                    }
                }

                // Stuck constant / constructor / opaque / axiom / unreduced recursor.
                let val = alloc_val_mode::<INTERN>(
                    tc,
                    NbeVal::ConstLazy {
                        name,
                        levels: const_ls,
                        spine,
                    },
                );
                state = EvalState::ReturnVal(val);
            }

            EvalState::ReturnVal(ret_val) => {
                let Some(frame) = stack.pop() else {
                    return Ok(ret_val);
                };

                match frame {
                    WhnfFrame::MemoFVar {
                        fvar,
                        delta_used,
                        spine,
                        spine_len,
                    } => {
                        let skip_memo = is_partial_nat_binop(env, tc, ret_val)
                            && delta_used == DeltaMode::Full
                            && (spine_len > 0 || pending_spine_args(stack) > 0);
                        if !skip_memo {
                            fvar_memo.insert(fvar_memo_key(fvar, delta_used), ret_val);
                        }
                        if spine_len == 0 {
                            state = EvalState::ReturnVal(ret_val);
                        } else {
                            state = EvalState::ApplySpine {
                                val: ret_val,
                                spine,
                                spine_len,
                            };
                        }
                    }

                    WhnfFrame::MemoClosedExpr {
                        expr,
                        delta_used,
                        spine,
                        spine_len,
                    } => {
                        let skip_memo = is_partial_nat_binop(env, tc, ret_val)
                            && delta_used == DeltaMode::Full
                            && (spine_len > 0 || pending_spine_args(stack) > 0);
                        let admit = match tc.nbe.get_val(ret_val) {
                            NbeVal::LitNatBig(id) => {
                                let bytes = tc.scratch.big_nats[*id as usize]
                                    .bits()
                                    .div_ceil(64)
                                    .saturating_mul(8);
                                if bytes <= *closed_big_budget_left {
                                    *closed_big_budget_left -= bytes;
                                    true
                                } else {
                                    false
                                }
                            }
                            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => true,
                        };
                        if !skip_memo && admit {
                            closed_memo.insert(closed_memo_key(expr, delta_used), ret_val);
                        }
                        if spine_len == 0 {
                            state = EvalState::ReturnVal(ret_val);
                        } else {
                            state = EvalState::ApplySpine {
                                val: ret_val,
                                spine,
                                spine_len,
                            };
                        }
                    }

                    WhnfFrame::MemoApp {
                        gen,
                        spine,
                        spine_len,
                    } => {
                        let key = memo_app_keys.pop().expect("MemoApp key stack underflow");
                        let skip_memo = is_partial_nat_binop(env, tc, ret_val)
                            && delta == DeltaMode::Full
                            && (spine_len > 0 || pending_spine_args(stack) > 0);
                        let admit = match tc.nbe.get_val(ret_val) {
                            NbeVal::LitNatBig(id) => {
                                let bytes = tc.scratch.big_nats[*id as usize]
                                    .bits()
                                    .div_ceil(64)
                                    .saturating_mul(8);
                                if bytes <= *closed_big_budget_left {
                                    *closed_big_budget_left -= bytes;
                                    true
                                } else {
                                    false
                                }
                            }
                            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => true,
                        };
                        if !skip_memo && admit && val_app_memo.generation() == gen {
                            val_app_memo.insert(key, ret_val);
                        }
                        if spine_len == 0 {
                            state = EvalState::ReturnVal(ret_val);
                        } else {
                            state = EvalState::ApplySpine {
                                val: ret_val,
                                spine,
                                spine_len,
                            };
                        }
                    }

                    WhnfFrame::MemoLamNat {
                        lam_val,
                        arg_nat,
                        prev_expr,
                    } => {
                        *active_memo_lam_expr = prev_expr;
                        let skip_memo = is_partial_nat_binop(env, tc, ret_val)
                            && delta == DeltaMode::Full
                            && pending_spine_args(stack) > 0;
                        let admit = match tc.nbe.get_val(ret_val) {
                            NbeVal::LitNatBig(id) => {
                                let bytes = tc.scratch.big_nats[*id as usize]
                                    .bits()
                                    .div_ceil(64)
                                    .saturating_mul(8);
                                if bytes <= *closed_big_budget_left {
                                    *closed_big_budget_left -= bytes;
                                    true
                                } else {
                                    false
                                }
                            }
                            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => true,
                        };
                        if !skip_memo && admit {
                            lam_nat_memo.insert((lam_val, arg_nat), ret_val);
                        }
                        state = EvalState::ReturnVal(ret_val);
                    }

                    WhnfFrame::MemoThunk {
                        thunk_val,
                        spine,
                        spine_len,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        if INTERN {
                            tc.scratch.nbe_intern.enabled = delta == DeltaMode::Off;
                        }
                        let skip_memo = is_partial_nat_binop(env, tc, ret_val)
                            && delta == DeltaMode::Full
                            && (spine_len > 0 || pending_spine_args(stack) > 0);
                        let mut apply_val = ret_val;
                        if ret_val != thunk_val && !skip_memo {
                            if matches!(
                                *tc.nbe.get_val(thunk_val),
                                NbeVal::Thunk { alloc_delta, .. }
                                    | NbeVal::MemoConst { alloc_delta, .. }
                                    if alloc_delta == prev_delta
                            ) {
                                let forced = *tc.nbe.get_val(ret_val);
                                *tc.nbe.get_val_mut(thunk_val) = forced;
                                if prev_delta == DeltaMode::Full {
                                    apply_val = thunk_val;
                                }
                            } else {
                                thunk_delta_memo
                                    .insert(thunk_delta_key(thunk_val, prev_delta), ret_val);
                            }
                        }
                        if spine_len == 0 {
                            state = EvalState::ReturnVal(ret_val);
                        } else {
                            state = EvalState::ApplySpine {
                                val: apply_val,
                                spine,
                                spine_len,
                            };
                        }
                    }

                    WhnfFrame::ReduceProj {
                        struct_name,
                        field_idx,
                        spine,
                        spine_len,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        if INTERN {
                            tc.scratch.nbe_intern.enabled = delta == DeltaMode::Off;
                        }
                        match *tc.nbe.get_val(ret_val) {
                            NbeVal::ConstLazy {
                                name: c_name,
                                spine: c_spine,
                                ..
                            } => {
                                if let Some(ctor) = env.get_ctor(tc.decl_cutoff, c_name) {
                                    if ctor.indep_ind == struct_name
                                        && (field_idx as usize) < ctor.num_fields as usize
                                    {
                                        let total_expected =
                                            (ctor.num_params + ctor.num_fields) as usize;
                                        let target_idx =
                                            ctor.num_params as usize + field_idx as usize;
                                        if let Some(field_val) = spine_exact_len_get(
                                            tc,
                                            c_spine,
                                            total_expected,
                                            target_idx,
                                        ) {
                                            if stack.is_empty() {
                                                *root_proj_extracted = true;
                                            }
                                            state = EvalState::ApplySpine {
                                                val: field_val,
                                                spine,
                                                spine_len,
                                            };
                                            continue;
                                        }
                                    }
                                }
                            }
                            NbeVal::LitStr(str_expr)
                                if env.well_known.string == Some(struct_name) =>
                            {
                                if let Some(expanded) = expand_lit_str(env, tc, str_expr) {
                                    stack.push(WhnfFrame::StringExpandProj {
                                        struct_name,
                                        field_idx,
                                        spine,
                                        spine_len,
                                        prev_delta: delta,
                                    });
                                    delta = DeltaMode::Full;
                                    state = EvalState::EvalExpr {
                                        expr: expanded,
                                        env: EMPTY_ENV,
                                        env_len: 0,
                                        lsubst: EMPTY_LEVEL_SUBST,
                                        spine: EMPTY_SPINE,
                                        spine_len: 0,
                                    };
                                    continue;
                                }
                            }
                            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => {}
                        }
                        let ret_val = if INTERN && delta == DeltaMode::Off {
                            reintern_val_dag(tc, ret_val)
                        } else {
                            ret_val
                        };
                        let stuck = alloc_projection_mode::<INTERN>(tc, struct_name, field_idx, ret_val, spine);
                        state = EvalState::ReturnVal(stuck);
                    }

                    WhnfFrame::StringExpandProj {
                        struct_name,
                        field_idx,
                        spine,
                        spine_len,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        if INTERN {
                            tc.scratch.nbe_intern.enabled = delta == DeltaMode::Off;
                        }
                        if let NbeVal::ConstLazy {
                            name: c_name,
                            spine: c_spine,
                            ..
                        } = *tc.nbe.get_val(ret_val)
                        {
                            if let Some(ctor) = env.get_ctor(tc.decl_cutoff, c_name) {
                                if ctor.indep_ind == struct_name
                                    && (field_idx as usize) < ctor.num_fields as usize
                                {
                                    let total_expected =
                                        (ctor.num_params + ctor.num_fields) as usize;
                                    let target_idx = ctor.num_params as usize + field_idx as usize;
                                    if let Some(field_val) =
                                        spine_exact_len_get(tc, c_spine, total_expected, target_idx)
                                    {
                                        if stack.is_empty() {
                                            *root_proj_extracted = true;
                                        }
                                        state = EvalState::ApplySpine {
                                            val: field_val,
                                            spine,
                                            spine_len,
                                        };
                                        continue;
                                    }
                                }
                            }
                        }
                        let ret_val = if INTERN && delta == DeltaMode::Off {
                            reintern_val_dag(tc, ret_val)
                        } else {
                            ret_val
                        };
                        let stuck = alloc_projection_mode::<INTERN>(tc, struct_name, field_idx, ret_val, spine);
                        state = EvalState::ReturnVal(stuck);
                    }

                    WhnfFrame::NatSucc {
                        const_ls,
                        trailing,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        let ret_val = if INTERN && delta == DeltaMode::Off {
                            tc.scratch.nbe_intern.enabled = true;
                            reintern_val_dag(tc, ret_val)
                        } else {
                            if INTERN {
                                tc.scratch.nbe_intern.enabled = false;
                            }
                            ret_val
                        };
                        if let Some(n) = val_as_nat_arg(tc, env, ret_val) {
                            let res = eval_nat_succ_arg::<INTERN>(tc, n);
                            if trailing.len == 0 {
                                state = EvalState::ReturnVal(res);
                            } else {
                                let t_len = trailing.len;
                                let t_start = trailing.start as usize;
                                let t_end = t_start + t_len as usize;
                                let t_spine = push_spine_from_val_slice_mode::<INTERN>(
                                    tc,
                                    EMPTY_SPINE,
                                    t_start,
                                    t_end,
                                );
                                pop_val_slice(&mut tc.scratch.val_buf, trailing);
                                state = EvalState::ApplySpine {
                                    val: res,
                                    spine: t_spine,
                                    spine_len: t_len,
                                };
                            }
                        } else if let Some(succ_name) = env.well_known.nat_succ {
                            let t_start = trailing.start as usize;
                            let t_end = t_start + trailing.len as usize;
                            let t_spine = push_spine_from_val_slice_mode::<INTERN>(
                                tc,
                                EMPTY_SPINE,
                                t_start,
                                t_end,
                            );
                            pop_val_slice(&mut tc.scratch.val_buf, trailing);
                            let sp = alloc_spine_mode::<INTERN>(
                                tc,
                                NbeSpine {
                                    arg: ret_val,
                                    prev: t_spine,
                                },
                            );
                            let stuck = alloc_val_mode::<INTERN>(
                                tc,
                                NbeVal::ConstLazy {
                                    name: succ_name,
                                    levels: const_ls,
                                    spine: sp,
                                },
                            );
                            state = EvalState::ReturnVal(stuck);
                        } else {
                            pop_val_slice(&mut tc.scratch.val_buf, trailing);
                            return Err(KernelError::new("INTERNAL_ERROR", "missing Nat.succ"));
                        }
                    }

                    WhnfFrame::NatBinOp1 {
                        op,
                        name,
                        const_ls,
                        other_arg,
                        arg1_first,
                        trailing,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        let ret_val = if INTERN && delta == DeltaMode::Off {
                            tc.scratch.nbe_intern.enabled = true;
                            reintern_val_dag(tc, ret_val)
                        } else {
                            if INTERN {
                                tc.scratch.nbe_intern.enabled = false;
                            }
                            ret_val
                        };
                        if let Some(first_nat) = val_as_nat_arg(tc, env, ret_val) {
                            stack.push(WhnfFrame::NatBinOp2 {
                                op,
                                name,
                                const_ls,
                                first_nat,
                                first_val: ret_val,
                                arg1_first,
                                trailing,
                                prev_delta: delta,
                            });
                            delta = match delta {
                                DeltaMode::Full => DeltaMode::Full,
                                DeltaMode::AbbrevStrict => DeltaMode::AbbrevStrict,
                                DeltaMode::Off | DeltaMode::AbbrevNat => DeltaMode::AbbrevNat,
                            };
                            state = EvalState::ApplySpine {
                                val: other_arg,
                                spine: EMPTY_SPINE,
                                spine_len: 0,
                            };
                        } else {
                            let (v0, v1) = if arg1_first {
                                (other_arg, ret_val)
                            } else {
                                (ret_val, other_arg)
                            };
                            let sp_len = 2 + trailing.len;
                            let t_start = trailing.start as usize;
                            let t_end = t_start + trailing.len as usize;
                            let t_spine = push_spine_from_val_slice_mode::<INTERN>(
                                tc,
                                EMPTY_SPINE,
                                t_start,
                                t_end,
                            );
                            pop_val_slice(&mut tc.scratch.val_buf, trailing);
                            let sp1 = alloc_spine_mode::<INTERN>(
                                tc,
                                NbeSpine {
                                    arg: v1,
                                    prev: t_spine,
                                },
                            );
                            let sp =
                                alloc_spine_mode::<INTERN>(tc, NbeSpine { arg: v0, prev: sp1 });
                            if delta == DeltaMode::Full {
                                state = EvalState::DeltaUnfold {
                                    name,
                                    const_ls,
                                    spine: sp,
                                    spine_len: sp_len,
                                };
                            } else {
                                let stuck = alloc_val_mode::<INTERN>(
                                    tc,
                                    NbeVal::ConstLazy {
                                        name,
                                        levels: const_ls,
                                        spine: sp,
                                    },
                                );
                                state = EvalState::ReturnVal(stuck);
                            }
                        }
                    }

                    WhnfFrame::NatBinOp2 {
                        op,
                        name,
                        const_ls,
                        first_nat,
                        first_val,
                        arg1_first,
                        trailing,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        let ret_val = if INTERN && delta == DeltaMode::Off {
                            tc.scratch.nbe_intern.enabled = true;
                            reintern_val_dag(tc, ret_val)
                        } else {
                            if INTERN {
                                tc.scratch.nbe_intern.enabled = false;
                            }
                            ret_val
                        };
                        let second_n_opt = val_as_nat_arg(tc, env, ret_val);
                        let (v0, v1) = if arg1_first {
                            (ret_val, first_val)
                        } else {
                            (first_val, ret_val)
                        };
                        let eval_res = if let Some(second_nat) = second_n_opt {
                            if arg1_first {
                                eval_native_nat_binop_args(
                                    env,
                                    tc,
                                    op,
                                    (second_nat, ret_val),
                                    (first_nat, first_val),
                                )
                            } else {
                                eval_native_nat_binop_args(
                                    env,
                                    tc,
                                    op,
                                    (first_nat, first_val),
                                    (second_nat, ret_val),
                                )
                            }
                        } else {
                            NativeNatEval::CannotEval
                        };
                        match eval_res {
                            NativeNatEval::Reduced(res_raw) => {
                                let res_val = canonicalize_nat_result::<INTERN>(tc, res_raw);
                                if trailing.len == 0 {
                                    state = EvalState::ReturnVal(res_val);
                                } else {
                                    let t_len = trailing.len;
                                    let t_start = trailing.start as usize;
                                    let t_end = t_start + t_len as usize;
                                    let t_spine = push_spine_from_val_slice_mode::<INTERN>(
                                        tc,
                                        EMPTY_SPINE,
                                        t_start,
                                        t_end,
                                    );
                                    pop_val_slice(&mut tc.scratch.val_buf, trailing);
                                    state = EvalState::ApplySpine {
                                        val: res_val,
                                        spine: t_spine,
                                        spine_len: t_len,
                                    };
                                }
                            }
                            NativeNatEval::CapExceeded | NativeNatEval::CannotEval => {
                                let sp_len = 2 + trailing.len;
                                let t_start = trailing.start as usize;
                                let t_end = t_start + trailing.len as usize;
                                let t_spine = push_spine_from_val_slice_mode::<INTERN>(
                                    tc,
                                    EMPTY_SPINE,
                                    t_start,
                                    t_end,
                                );
                                pop_val_slice(&mut tc.scratch.val_buf, trailing);
                                let sp1 = alloc_spine_mode::<INTERN>(
                                    tc,
                                    NbeSpine {
                                        arg: v1,
                                        prev: t_spine,
                                    },
                                );
                                let sp =
                                    alloc_spine_mode::<INTERN>(tc, NbeSpine { arg: v0, prev: sp1 });
                                if delta == DeltaMode::Full
                                    && matches!(eval_res, NativeNatEval::CannotEval)
                                {
                                    state = EvalState::DeltaUnfold {
                                        name,
                                        const_ls,
                                        spine: sp,
                                        spine_len: sp_len,
                                    };
                                } else {
                                    let stuck = alloc_val_mode::<INTERN>(
                                        tc,
                                        NbeVal::ConstLazy {
                                            name,
                                            levels: const_ls,
                                            spine: sp,
                                        },
                                    );
                                    state = EvalState::ReturnVal(stuck);
                                }
                            }
                        }
                    }

                    WhnfFrame::QuotReduce {
                        kind,
                        name,
                        const_ls,
                        args,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        let ret_val = if INTERN && delta == DeltaMode::Off {
                            tc.scratch.nbe_intern.enabled = true;
                            reintern_val_dag(tc, ret_val)
                        } else {
                            if INTERN {
                                tc.scratch.nbe_intern.enabled = false;
                            }
                            ret_val
                        };
                        let major_idx = match kind {
                            QuotRedKind::Lift => 5,
                            QuotRedKind::Ind => 4,
                        };
                        let args_start = args.start as usize;
                        let args_len = args.len as usize;
                        tc.scratch.val_buf[args_start + major_idx] = ret_val;
                        let mut reduced_fn_arg: Option<(ValId, ValId)> = None;
                        if let NbeVal::ConstLazy {
                            name: q_name,
                            spine: q_spine,
                            ..
                        } = *tc.nbe.get_val(ret_val)
                        {
                            if Some(q_name) == env.quot_ctor(tc.decl_cutoff) {
                                if let Some(a_val) = spine_exact_len_get(tc, q_spine, 3, 2) {
                                    // `Quot.lift α r β f h (Quot.mk α' r' a) => f a`
                                    // `Quot.ind α r β mk (Quot.mk α' r' a) => mk a`
                                    reduced_fn_arg =
                                        Some((tc.scratch.val_buf[args_start + 3], a_val));
                                }
                            }
                        }
                        if let Some((fn_val, a_val)) = reduced_fn_arg {
                            let tail_start = args_start + major_idx + 1;
                            let tail_end = args_start + args_len;
                            let tail_spine = push_spine_from_val_slice_mode::<INTERN>(
                                tc,
                                EMPTY_SPINE,
                                tail_start,
                                tail_end,
                            );
                            let sp_len = 1 + (tail_end - tail_start) as u32;
                            pop_val_slice(&mut tc.scratch.val_buf, args);
                            let sp = alloc_spine_mode::<INTERN>(
                                tc,
                                NbeSpine {
                                    arg: a_val,
                                    prev: tail_spine,
                                },
                            );
                            state = EvalState::ApplySpine {
                                val: fn_val,
                                spine: sp,
                                spine_len: sp_len,
                            };
                        } else {
                            let sp = push_spine_from_val_slice_mode::<INTERN>(
                                tc,
                                EMPTY_SPINE,
                                args_start,
                                args_start + args_len,
                            );
                            pop_val_slice(&mut tc.scratch.val_buf, args);
                            let stuck = alloc_val_mode::<INTERN>(
                                tc,
                                NbeVal::ConstLazy {
                                    name,
                                    levels: const_ls,
                                    spine: sp,
                                },
                            );
                            state = EvalState::ReturnVal(stuck);
                        }
                    }

                    WhnfFrame::RecursorMajor {
                        name,
                        const_ls,
                        args,
                        major_idx,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        if INTERN {
                            tc.scratch.nbe_intern.enabled = delta == DeltaMode::Off;
                        }
                        tc.scratch.val_buf[args.start as usize + major_idx] = ret_val;
                        let rec = env
                            .get_rec(tc.decl_cutoff, name)
                            .expect("RecursorInfo must exist");

                        let allow_infer_eta = delta != DeltaMode::AbbrevStrict;
                        match try_reduce_recursor_with_major::<INTERN>(
                            env,
                            tc,
                            rec,
                            const_ls,
                            args,
                            major_idx,
                            ret_val,
                            delta,
                            allow_infer_eta,
                            rec_ih_memo,
                        )? {
                            RecStep::ApplyVal {
                                val,
                                spine: r_spine,
                                spine_len: r_len,
                            } => {
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                state = EvalState::ApplySpine {
                                    val,
                                    spine: r_spine,
                                    spine_len: r_len,
                                };
                            }
                            RecStep::EvalEnv {
                                expr,
                                env: r_env,
                                env_len,
                                lsubst,
                                spine: r_spine,
                                spine_len: r_len,
                            } => {
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                state = EvalState::EvalExpr {
                                    expr,
                                    env: r_env,
                                    env_len,
                                    lsubst,
                                    spine: r_spine,
                                    spine_len: r_len,
                                };
                            }
                            RecStep::Reduced {
                                rule_rhs,
                                lsubst,
                                spine: r_spine,
                                spine_len: r_len,
                            } => {
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                state = EvalState::EvalExpr {
                                    expr: rule_rhs,
                                    env: EMPTY_ENV,
                                    env_len: 0,
                                    lsubst,
                                    spine: r_spine,
                                    spine_len: r_len,
                                };
                            }
                            RecStep::ExpandLitStr(expanded) => {
                                stack.push(WhnfFrame::StringExpandRec {
                                    rec_name: name,
                                    const_ls,
                                    args,
                                    major_idx,
                                    prev_delta: delta,
                                });
                                delta = DeltaMode::Full;
                                state = EvalState::EvalExpr {
                                    expr: expanded,
                                    env: EMPTY_ENV,
                                    env_len: 0,
                                    lsubst: EMPTY_LEVEL_SUBST,
                                    spine: EMPTY_SPINE,
                                    spine_len: 0,
                                };
                            }
                            RecStep::Stuck => {
                                if INTERN && delta == DeltaMode::Off {
                                    let reinterned = reintern_val_dag(tc, ret_val);
                                    tc.scratch.val_buf[args.start as usize + major_idx] =
                                        reinterned;
                                }
                                let a_start = args.start as usize;
                                let a_end = a_start + args.len as usize;
                                let sp = push_spine_from_val_slice_mode::<INTERN>(
                                    tc,
                                    EMPTY_SPINE,
                                    a_start,
                                    a_end,
                                );
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                let stuck = alloc_val_mode::<INTERN>(
                                    tc,
                                    NbeVal::ConstLazy {
                                        name,
                                        levels: const_ls,
                                        spine: sp,
                                    },
                                );
                                state = EvalState::ReturnVal(stuck);
                            }
                        }
                    }

                    WhnfFrame::StringExpandRec {
                        rec_name,
                        const_ls,
                        args,
                        major_idx,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        if INTERN {
                            tc.scratch.nbe_intern.enabled = delta == DeltaMode::Off;
                        }
                        let rec = env
                            .get_rec(tc.decl_cutoff, rec_name)
                            .expect("RecursorInfo must exist");
                        let allow_infer_eta = delta != DeltaMode::AbbrevStrict;
                        match try_reduce_recursor_with_major::<INTERN>(
                            env,
                            tc,
                            rec,
                            const_ls,
                            args,
                            major_idx,
                            ret_val,
                            delta,
                            allow_infer_eta,
                            rec_ih_memo,
                        )? {
                            RecStep::ApplyVal {
                                val,
                                spine: r_spine,
                                spine_len: r_len,
                            } => {
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                state = EvalState::ApplySpine {
                                    val,
                                    spine: r_spine,
                                    spine_len: r_len,
                                };
                            }
                            RecStep::EvalEnv {
                                expr,
                                env: r_env,
                                env_len,
                                lsubst,
                                spine: r_spine,
                                spine_len: r_len,
                            } => {
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                state = EvalState::EvalExpr {
                                    expr,
                                    env: r_env,
                                    env_len,
                                    lsubst,
                                    spine: r_spine,
                                    spine_len: r_len,
                                };
                            }
                            RecStep::Reduced {
                                rule_rhs,
                                lsubst,
                                spine: r_spine,
                                spine_len: r_len,
                            } => {
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                state = EvalState::EvalExpr {
                                    expr: rule_rhs,
                                    env: EMPTY_ENV,
                                    env_len: 0,
                                    lsubst,
                                    spine: r_spine,
                                    spine_len: r_len,
                                };
                            }
                            RecStep::ExpandLitStr(_) | RecStep::Stuck => {
                                let a_start = args.start as usize;
                                let a_end = a_start + args.len as usize;
                                let sp = push_spine_from_val_slice_mode::<INTERN>(
                                    tc,
                                    EMPTY_SPINE,
                                    a_start,
                                    a_end,
                                );
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                let stuck = alloc_val_mode::<INTERN>(
                                    tc,
                                    NbeVal::ConstLazy {
                                        name: rec_name,
                                        levels: const_ls,
                                        spine: sp,
                                    },
                                );
                                state = EvalState::ReturnVal(stuck);
                            }
                        }
                    }
                }
            }
        }
    }
}

use super::*;

#[inline]
pub(crate) fn compute_env_len(tc: &TcState<'_>, env: EnvId) -> u32 {
    if env == EMPTY_ENV {
        0
    } else {
        tc.nbe.get_env(env).len
    }
}

#[inline]
pub(super) fn push_env_capped_to_val_buf(
    tc: &mut TcState<'_>,
    mut env: EnvId,
    cap: usize,
) -> ValSliceRef {
    if env == EMPTY_ENV || cap == 0 {
        return EMPTY_VAL_SLICE;
    }
    let start = u32::try_from(tc.scratch.val_buf.len()).expect("ScratchArena::val_buf overflow");
    let mut pushed = 0usize;
    while env != EMPTY_ENV && pushed < cap {
        let node = *tc.nbe.get_env(env);
        tc.scratch.val_buf.push(node.val);
        env = node.prev;
        pushed += 1;
    }
    let len = u32::try_from(pushed).expect("ValSliceRef length overflow");
    if len == 0 {
        EMPTY_VAL_SLICE
    } else {
        ValSliceRef { start, len }
    }
}

#[inline]
pub(super) fn env_needed_vals(pool: &ExprPool<'_>, domain_ty: ExprId, body: ExprId) -> usize {
    let dom_lbr = pool
        .get_expr(domain_ty)
        .map(|h| h.loose_bvar_range)
        .unwrap_or(u16::MAX);
    let bod_lbr = pool
        .get_expr(body)
        .map(|h| h.loose_bvar_range)
        .unwrap_or(u16::MAX);
    if dom_lbr == 0 && bod_lbr <= 1 {
        0
    } else if dom_lbr != u16::MAX && bod_lbr != u16::MAX {
        (dom_lbr as usize).max((bod_lbr as usize).saturating_sub(1))
    } else {
        usize::MAX
    }
}

// ============================================================================
// Iterative Readback (`NbeVal` -> `ExprId`, zero OS stack recursion)
// ============================================================================

#[derive(Copy, Clone, Debug)]
pub(super) enum RbHead {
    Fixed(ExprId),
    Proj {
        struct_name: NameId,
        field_idx: u32,
        struct_val: ValId,
    },
}

#[derive(Copy, Clone, Debug)]
pub(super) enum RbTask {
    Enter(ValId),
    FinishApp {
        val_id: ValId,
        head: RbHead,
        spine_vals: ValSliceRef,
    },
    FinishLamPi {
        val_id: ValId,
        is_lam: bool,
        expr: ExprId,
        env_vals: ValSliceRef,
        lsubst: LevelSubstId,
    },
    FinishThunk {
        val_id: ValId,
        expr: ExprId,
        env_vals: ValSliceRef,
        lsubst: LevelSubstId,
    },
}

#[derive(Debug)]
pub(crate) struct ReadbackScratch {
    stack: Vec<RbTask>,
    memo: FxHashMap<ValId, ExprId>,
}

impl ReadbackScratch {
    pub(crate) fn new() -> Self {
        Self {
            stack: Vec::with_capacity(64),
            memo: FxHashMap::default(),
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.stack.clear();
        self.memo.clear();
    }

    pub(crate) fn shrink_if_bloated(&mut self) {
        if self.stack.capacity() > 16_384 {
            self.stack.clear();
            self.stack.shrink_to(1_024);
        }
        if self.memo.capacity() > 8_192 {
            self.memo = FxHashMap::default();
        }
    }
}

pub(super) fn readback_val<'a>(
    _env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    root_val: ValId,
) -> Result<ExprId, KernelError> {
    match *tc.nbe.get_val(root_val) {
        NbeVal::Sort(lvl) => return Ok(tc.pool.mk_sort(lvl)),
        NbeVal::LitNatSmall(n) => return Ok(tc.pool.mk_nat_u64(n)),
        NbeVal::LitNatBig(idx) => {
            return Ok(tc.pool.mk_nat_big(&tc.scratch.big_nats[idx as usize]));
        }
        NbeVal::LitStr(expr) => return Ok(expr),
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
        } if spine == EMPTY_SPINE => {
            let ls_view = tc.scratch.nbe_levels.get_levels(levels);
            return Ok(tc.pool.mk_const(name, ls_view.as_slice()));
        }
        NbeVal::NeutralFVar { fvar, spine } if spine == EMPTY_SPINE => {
            return Ok(tc.pool.mk_fvar(fvar));
        }
        NbeVal::NeutralBVar { idx, spine } if spine == EMPTY_SPINE => {
            return Ok(tc.pool.mk_bvar(idx));
        }
        NbeVal::Lam {
            expr, env, lsubst, ..
        }
        | NbeVal::Pi { expr, env, lsubst }
            if env == EMPTY_ENV && lsubst.is_empty() =>
        {
            return Ok(expr);
        }
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::Thunk { .. } => {}
    }

    let val_mark = tc.scratch.val_buf.len();
    let mut rs = tc.scratch.take_rb_scratch();
    let res = readback_val_inner(tc, root_val, &mut rs);
    tc.scratch.return_rb_scratch(rs);
    tc.scratch.val_buf.truncate(val_mark);
    res
}

#[inline]
pub(super) fn is_trivial_readback_atom(val: &NbeVal) -> bool {
    matches!(
        *val,
        NbeVal::Sort(_)
            | NbeVal::LitNatSmall(_)
            | NbeVal::LitNatBig(_)
            | NbeVal::LitStr(_)
            | NbeVal::ConstLazy {
                spine: EMPTY_SPINE,
                ..
            }
            | NbeVal::MemoConst {
                spine: EMPTY_SPINE,
                ..
            }
            | NbeVal::NeutralFVar {
                spine: EMPTY_SPINE,
                ..
            }
            | NbeVal::NeutralBVar {
                spine: EMPTY_SPINE,
                ..
            }
    )
}

#[cold]
#[inline(never)]
pub(super) fn readback_val_with_closed_harvest<'a>(
    tc: &mut TcState<'a>,
    root_val: ValId,
    closed_memo: &GenMap<u64, ValId>,
) -> Result<ExprId, KernelError> {
    let val_mark = tc.scratch.val_buf.len();
    let mut rs = tc.scratch.take_rb_scratch();
    let res = match readback_val_inner(tc, root_val, &mut rs) {
        Ok(res) => {
            let full_tag = DeltaMode::Full as u64;
            let mut harvested = 0usize;
            for (&key, &vid) in closed_memo.entries_current() {
                if (key & 3) != full_tag {
                    continue;
                }
                if !matches!(
                    *tc.nbe.get_val(vid),
                    NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. }
                ) {
                    continue;
                }
                let expr = ExprId((key >> 2) as u32);
                if tc.scratch.whnf_cache.contains_key(&expr.0) {
                    continue;
                }
                let Some(hot) = tc.pool.get_expr(expr) else {
                    continue;
                };
                if hot.tag != ExprTag::App
                    || hot.loose_bvar_range != 0
                    || (hot.flags & (expr_flags::HAS_LEVEL_PARAM | expr_flags::HAS_FVAR)) != 0
                {
                    continue;
                }
                if let Some(res_e) = try_readback_shallow_from_memo(tc, vid, &rs.memo) {
                    if res_e != expr {
                        tc.scratch.whnf_cache.insert(expr.0, res_e.0);
                        harvested += 1;
                        if harvested >= 4_096 {
                            break;
                        }
                    }
                }
            }
            Ok(res)
        }
        Err(err) => Err(err),
    };
    tc.scratch.return_rb_scratch(rs);
    tc.scratch.val_buf.truncate(val_mark);
    res
}

/// Zero-recursion O(1) materialization of `vid` when `vid` itself or all of its immediate
/// `ConstLazy`/`MemoConst` spine arguments are already present in `memo` (or trivial atoms).
pub(super) fn try_readback_shallow_from_memo<'a>(
    tc: &mut TcState<'a>,
    vid: ValId,
    memo: &FxHashMap<ValId, ExprId>,
) -> Option<ExprId> {
    if let Some(&e) = memo.get(&vid) {
        return Some(e);
    }
    match *tc.nbe.get_val(vid) {
        NbeVal::Sort(lvl) => Some(tc.pool.mk_sort(lvl)),
        NbeVal::LitNatSmall(n) => Some(tc.pool.mk_nat_u64(n)),
        NbeVal::LitStr(expr) => Some(expr),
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
            if spine == EMPTY_SPINE {
                let ls_view = tc.scratch.nbe_levels.get_levels(levels);
                return Some(tc.pool.mk_const(name, ls_view.as_slice()));
            }
            let sp_mark = tc.scratch.val_buf.len();
            let mut cur = spine;
            let mut all_ready = true;
            while cur != EMPTY_SPINE {
                let node = *tc.nbe.get_spine(cur);
                let arg = node.arg;
                let ready = memo.contains_key(&arg)
                    || matches!(
                        *tc.nbe.get_val(arg),
                        NbeVal::Sort(_)
                            | NbeVal::LitNatSmall(_)
                            | NbeVal::LitStr(_)
                            | NbeVal::ConstLazy {
                                spine: EMPTY_SPINE,
                                ..
                            }
                            | NbeVal::MemoConst {
                                spine: EMPTY_SPINE,
                                ..
                            }
                            | NbeVal::Thunk {
                                env: EMPTY_ENV,
                                lsubst: EMPTY_LEVEL_SUBST,
                                ..
                            }
                    );
                if !ready {
                    all_ready = false;
                    break;
                }
                tc.scratch.val_buf.push(arg);
                cur = node.prev;
            }
            if !all_ready {
                tc.scratch.val_buf.truncate(sp_mark);
                return None;
            }
            let ls_view = tc.scratch.nbe_levels.get_levels(levels);
            let mut acc = tc.pool.mk_const(name, ls_view.as_slice());
            let sp_end = tc.scratch.val_buf.len();
            for i in sp_mark..sp_end {
                let arg = tc.scratch.val_buf[i];
                let arg_e = if let Some(&e) = memo.get(&arg) {
                    e
                } else {
                    match *tc.nbe.get_val(arg) {
                        NbeVal::Sort(lvl) => tc.pool.mk_sort(lvl),
                        NbeVal::LitNatSmall(n) => tc.pool.mk_nat_u64(n),
                        NbeVal::LitStr(expr) => expr,
                        NbeVal::ConstLazy {
                            name: cn,
                            levels: cl,
                            spine: EMPTY_SPINE,
                        }
                        | NbeVal::MemoConst {
                            name: cn,
                            levels: cl,
                            spine: EMPTY_SPINE,
                            ..
                        } => {
                            let cl_view = tc.scratch.nbe_levels.get_levels(cl);
                            tc.pool.mk_const(cn, cl_view.as_slice())
                        }
                        NbeVal::Thunk {
                            expr,
                            env: EMPTY_ENV,
                            lsubst: EMPTY_LEVEL_SUBST,
                            ..
                        } => expr,
                        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatBig(_) | NbeVal::Thunk { .. } => unreachable!("verified ready above"),
                    }
                };
                acc = tc.pool.mk_app(acc, arg_e);
            }
            tc.scratch.val_buf.truncate(sp_mark);
            Some(acc)
        }
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatBig(_) | NbeVal::Thunk { .. } => None,
    }
}

pub(super) fn readback_val_inner<'a>(
    tc: &mut TcState<'a>,
    root_val: ValId,
    rs: &mut ReadbackScratch,
) -> Result<ExprId, KernelError> {
    let stack = &mut rs.stack;
    let memo = &mut rs.memo;
    stack.push(RbTask::Enter(root_val));

    while let Some(task) = stack.pop() {
        match task {
            RbTask::Enter(vid) => {
                if memo.contains_key(&vid) {
                    continue;
                }
                match *tc.nbe.get_val(vid) {
                    NbeVal::Sort(lvl) => {
                        let e = tc.pool.mk_sort(lvl);
                        memo.insert(vid, e);
                    }
                    NbeVal::LitNatSmall(n) => {
                        let e = tc.pool.mk_nat_u64(n);
                        memo.insert(vid, e);
                    }
                    NbeVal::LitNatBig(idx) => {
                        let e = tc.pool.mk_nat_big(&tc.scratch.big_nats[idx as usize]);
                        memo.insert(vid, e);
                    }
                    NbeVal::LitStr(expr) => {
                        memo.insert(vid, expr);
                    }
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
                        let ls_view = tc.scratch.nbe_levels.get_levels(levels);
                        let head_e = tc.pool.mk_const(name, ls_view.as_slice());
                        if spine == EMPTY_SPINE {
                            memo.insert(vid, head_e);
                        } else {
                            let spine_vals = push_spine_to_val_buf(tc, spine);
                            stack.push(RbTask::FinishApp {
                                val_id: vid,
                                head: RbHead::Fixed(head_e),
                                spine_vals,
                            });
                            for &sv in get_val_slice(&tc.scratch.val_buf, spine_vals).iter().rev() {
                                if !memo.contains_key(&sv) {
                                    stack.push(RbTask::Enter(sv));
                                }
                            }
                        }
                    }
                    NbeVal::NeutralFVar { fvar, spine } => {
                        let head_e = tc.pool.mk_fvar(fvar);
                        if spine == EMPTY_SPINE {
                            memo.insert(vid, head_e);
                        } else {
                            let spine_vals = push_spine_to_val_buf(tc, spine);
                            stack.push(RbTask::FinishApp {
                                val_id: vid,
                                head: RbHead::Fixed(head_e),
                                spine_vals,
                            });
                            for &sv in get_val_slice(&tc.scratch.val_buf, spine_vals).iter().rev() {
                                if !memo.contains_key(&sv) {
                                    stack.push(RbTask::Enter(sv));
                                }
                            }
                        }
                    }
                    NbeVal::NeutralBVar { idx, spine } => {
                        let head_e = tc.pool.mk_bvar(idx);
                        if spine == EMPTY_SPINE {
                            memo.insert(vid, head_e);
                        } else {
                            let spine_vals = push_spine_to_val_buf(tc, spine);
                            stack.push(RbTask::FinishApp {
                                val_id: vid,
                                head: RbHead::Fixed(head_e),
                                spine_vals,
                            });
                            for &sv in get_val_slice(&tc.scratch.val_buf, spine_vals).iter().rev() {
                                if !memo.contains_key(&sv) {
                                    stack.push(RbTask::Enter(sv));
                                }
                            }
                        }
                    }
                    NbeVal::NeutralProj {
                        struct_name,
                        field_idx,
                        struct_val,
                        spine,
                    } => {
                        let spine_vals = push_spine_to_val_buf(tc, spine);
                        stack.push(RbTask::FinishApp {
                            val_id: vid,
                            head: RbHead::Proj {
                                struct_name,
                                field_idx,
                                struct_val,
                            },
                            spine_vals,
                        });
                        for &sv in get_val_slice(&tc.scratch.val_buf, spine_vals).iter().rev() {
                            if !memo.contains_key(&sv) {
                                stack.push(RbTask::Enter(sv));
                            }
                        }
                        if !memo.contains_key(&struct_val) {
                            stack.push(RbTask::Enter(struct_val));
                        }
                    }
                    NbeVal::Lam {
                        expr,
                        env: c_env,
                        lsubst,
                        ..
                    } => {
                        let Some(hot) = tc.pool.get_expr(expr) else {
                            return Err(KernelError::new(
                                "INVALID_EXPR",
                                format!("ExprId({}) out of bounds", expr.0),
                            ));
                        };
                        let domain_ty = ExprId(hot.a);
                        let body = ExprId(hot.b);
                        let needed = if c_env == EMPTY_ENV {
                            0
                        } else {
                            env_needed_vals(&tc.pool, domain_ty, body)
                        };
                        let env_vals = push_env_capped_to_val_buf(tc, c_env, needed);
                        if env_vals.len == 0 {
                            let res = if lsubst.is_empty() {
                                expr
                            } else {
                                finish_lam_pi_readback(
                                    &mut tc.pool,
                                    &tc.scratch.nbe_levels,
                                    true,
                                    expr,
                                    &[],
                                    lsubst,
                                )?
                            };
                            memo.insert(vid, res);
                        } else {
                            stack.push(RbTask::FinishLamPi {
                                val_id: vid,
                                is_lam: true,
                                expr,
                                env_vals,
                                lsubst,
                            });
                            for &ev in get_val_slice(&tc.scratch.val_buf, env_vals).iter().rev() {
                                if !memo.contains_key(&ev) {
                                    stack.push(RbTask::Enter(ev));
                                }
                            }
                        }
                    }
                    NbeVal::Pi {
                        expr,
                        env: c_env,
                        lsubst,
                    } => {
                        let Some(hot) = tc.pool.get_expr(expr) else {
                            return Err(KernelError::new(
                                "INVALID_EXPR",
                                format!("ExprId({}) out of bounds", expr.0),
                            ));
                        };
                        let domain_ty = ExprId(hot.a);
                        let body = ExprId(hot.b);
                        let needed = if c_env == EMPTY_ENV {
                            0
                        } else {
                            env_needed_vals(&tc.pool, domain_ty, body)
                        };
                        let env_vals = push_env_capped_to_val_buf(tc, c_env, needed);
                        if env_vals.len == 0 {
                            let res = if lsubst.is_empty() {
                                expr
                            } else {
                                finish_lam_pi_readback(
                                    &mut tc.pool,
                                    &tc.scratch.nbe_levels,
                                    false,
                                    expr,
                                    &[],
                                    lsubst,
                                )?
                            };
                            memo.insert(vid, res);
                        } else {
                            stack.push(RbTask::FinishLamPi {
                                val_id: vid,
                                is_lam: false,
                                expr,
                                env_vals,
                                lsubst,
                            });
                            for &ev in get_val_slice(&tc.scratch.val_buf, env_vals).iter().rev() {
                                if !memo.contains_key(&ev) {
                                    stack.push(RbTask::Enter(ev));
                                }
                            }
                        }
                    }
                    NbeVal::Thunk {
                        expr,
                        env: t_env,
                        lsubst,
                        ..
                    } => {
                        let needed = if t_env == EMPTY_ENV {
                            0
                        } else {
                            let lbr = tc
                                .pool
                                .get_expr(expr)
                                .map(|h| h.loose_bvar_range)
                                .unwrap_or(u16::MAX);
                            if lbr == u16::MAX {
                                usize::MAX
                            } else {
                                lbr as usize
                            }
                        };
                        let env_vals = push_env_capped_to_val_buf(tc, t_env, needed);
                        if env_vals.len == 0 {
                            if tc.pool.get_expr(expr).is_none() {
                                return Err(KernelError::new(
                                    "INVALID_EXPR",
                                    format!("ExprId({}) out of bounds", expr.0),
                                ));
                            }
                            let e1 = subst_expr_with_id(
                                &mut tc.pool,
                                &tc.scratch.nbe_levels,
                                expr,
                                lsubst,
                            );
                            memo.insert(vid, e1);
                        } else {
                            stack.push(RbTask::FinishThunk {
                                val_id: vid,
                                expr,
                                env_vals,
                                lsubst,
                            });
                            for &ev in get_val_slice(&tc.scratch.val_buf, env_vals).iter().rev() {
                                if !memo.contains_key(&ev) {
                                    stack.push(RbTask::Enter(ev));
                                }
                            }
                        }
                    }
                }
            }

            RbTask::FinishApp {
                val_id,
                head,
                spine_vals,
            } => {
                let mut acc = match head {
                    RbHead::Fixed(e) => e,
                    RbHead::Proj {
                        struct_name,
                        field_idx,
                        struct_val,
                    } => {
                        let se = memo[&struct_val];
                        tc.pool.mk_proj(struct_name, field_idx, se)
                    }
                };
                let s_start = spine_vals.start as usize;
                let s_end = s_start + spine_vals.len as usize;
                for i in s_start..s_end {
                    let sv = tc.scratch.val_buf[i];
                    let ae = memo[&sv];
                    acc = tc.pool.mk_app(acc, ae);
                }
                pop_val_slice(&mut tc.scratch.val_buf, spine_vals);
                memo.insert(val_id, acc);
            }

            RbTask::FinishLamPi {
                val_id,
                is_lam,
                expr,
                env_vals,
                lsubst,
            } => {
                let expr_mark = tc.scratch.expr_buf.len();
                let ev_start = env_vals.start as usize;
                let ev_end = ev_start + env_vals.len as usize;
                for i in ev_start..ev_end {
                    let ev = tc.scratch.val_buf[i];
                    tc.scratch.expr_buf.push(memo[&ev]);
                }
                pop_val_slice(&mut tc.scratch.val_buf, env_vals);
                let res = finish_lam_pi_readback(
                    &mut tc.pool,
                    &tc.scratch.nbe_levels,
                    is_lam,
                    expr,
                    &tc.scratch.expr_buf[expr_mark..],
                    lsubst,
                );
                tc.scratch.expr_buf.truncate(expr_mark);
                memo.insert(val_id, res?);
            }

            RbTask::FinishThunk {
                val_id,
                expr,
                env_vals,
                lsubst,
            } => {
                let expr_mark = tc.scratch.expr_buf.len();
                let ev_start = env_vals.start as usize;
                let ev_end = ev_start + env_vals.len as usize;
                for i in ev_start..ev_end {
                    let ev = tc.scratch.val_buf[i];
                    tc.scratch.expr_buf.push(memo[&ev]);
                }
                pop_val_slice(&mut tc.scratch.val_buf, env_vals);
                if tc.pool.get_expr(expr).is_none() {
                    tc.scratch.expr_buf.truncate(expr_mark);
                    return Err(KernelError::new(
                        "INVALID_EXPR",
                        format!("ExprId({}) out of bounds", expr.0),
                    ));
                }
                let e1 = subst_expr_with_id(&mut tc.pool, &tc.scratch.nbe_levels, expr, lsubst);
                let res = if tc.scratch.expr_buf.len() == expr_mark {
                    Ok(e1)
                } else {
                    tc.pool
                        .try_instantiate_bvars(e1, &tc.scratch.expr_buf[expr_mark..])
                        .ok_or_else(|| {
                            KernelError::new(
                                "INVALID_EXPR",
                                "out-of-bounds ExprId in thunk readback",
                            )
                        })
                };
                tc.scratch.expr_buf.truncate(expr_mark);
                memo.insert(val_id, res?);
            }
        }
    }

    Ok(memo[&root_val])
}

pub(super) fn subst_expr_with_id(
    pool: &mut ExprPool<'_>,
    store: &NbeLevelStore,
    expr: ExprId,
    lsubst: LevelSubstId,
) -> ExprId {
    if lsubst.is_empty() {
        return expr;
    }
    if pool
        .get_expr(expr)
        .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) == 0)
    {
        return expr;
    }
    let (lp, la) = store.get_subst(lsubst);
    let a_view = store.get_levels(la);
    let a_slice = a_view.as_slice();
    with_name_slice_from_levels(store, lp, |params| pool.subst_levels(expr, params, a_slice))
}

pub(super) fn finish_lam_pi_readback(
    pool: &mut ExprPool<'_>,
    store: &NbeLevelStore,
    is_lam: bool,
    expr: ExprId,
    env_exprs: &[ExprId],
    lsubst: LevelSubstId,
) -> Result<ExprId, KernelError> {
    let Some(hot) = pool.get_expr(expr) else {
        return Err(KernelError::new(
            "INVALID_EXPR",
            format!("ExprId({}) out of bounds", expr.0),
        ));
    };
    let dom = ExprId(hot.a);
    let body = ExprId(hot.b);
    if pool.get_expr(dom).is_none() || pool.get_expr(body).is_none() {
        return Err(KernelError::new(
            "INVALID_EXPR",
            "out-of-bounds ExprId in binder readback",
        ));
    }
    let cb = pool.get_binder(expr).unwrap_or(ColdBinder {
        name: NameId::ANONYMOUS,
        info: BinderInfo::Default,
    });
    let dom1 = subst_expr_with_id(pool, store, dom, lsubst);
    let dom2 = if env_exprs.is_empty() {
        dom1
    } else {
        pool.try_instantiate_bvars(dom1, env_exprs).ok_or_else(|| {
            KernelError::new("INVALID_EXPR", "out-of-bounds ExprId in domain readback")
        })?
    };
    let body1 = subst_expr_with_id(pool, store, body, lsubst);
    let body2 = if env_exprs.is_empty() {
        body1
    } else {
        instantiate_bvars_under_binder(pool, body1, env_exprs, 1)
    };
    Ok(if is_lam {
        pool.mk_lam(cb.name, dom2, body2, cb.info)
    } else {
        pool.mk_forall(cb.name, dom2, body2, cb.info)
    })
}

/// Iterative, DAG-memoized substitution of `args[0] .. args[k-1]` starting at binder depth `init_depth`
/// (preserving all `BVar(j)` with `j < init_depth`, substituting `BVar(init_depth + i) -> shift(args[i], init_depth + delta)`,
/// and lowering `BVar(m)` with `m >= init_depth + k` to `BVar(m - k)`).
pub(crate) fn instantiate_bvars_under_binder(
    pool: &mut ExprPool<'_>,
    body: ExprId,
    args: &[ExprId],
    init_depth: u32,
) -> ExprId {
    if args.is_empty() {
        return body;
    }
    if init_depth == 0 {
        return pool.instantiate_bvars(body, args);
    }
    let root_hot = match pool.get_expr(body) {
        Some(h) => h,
        None => return body,
    };
    if root_hot.loose_bvar_range != u16::MAX && (root_hot.loose_bvar_range as u32) <= init_depth {
        return body;
    }
    let n_args = u32::try_from(args.len()).expect("instantiate_bvars_under_binder: args overflow");

    enum Task {
        Enter(ExprId, u32),
        Finish {
            orig: ExprId,
            depth: u32,
            hot: crate::types::ExprHot,
        },
    }

    let mut shifted_arg_cache: FxHashMap<(usize, u32), ExprId> = FxHashMap::default();
    let mut memo: FxHashMap<(ExprId, u32), ExprId> = FxHashMap::default();
    let mut stack = vec![Task::Enter(body, init_depth)];

    while let Some(task) = stack.pop() {
        match task {
            Task::Enter(id, depth) => {
                if memo.contains_key(&(id, depth)) {
                    continue;
                }
                let hot = pool.get_expr(id).expect("ExprId out of bounds");
                if hot.loose_bvar_range != u16::MAX && (hot.loose_bvar_range as u32) <= depth {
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
                                if depth == 0
                                    || pool.get_expr(arg).is_some_and(|h| h.loose_bvar_range == 0)
                                {
                                    arg
                                } else if let Some(&cached) = shifted_arg_cache.get(&(rel, depth)) {
                                    cached
                                } else {
                                    let s = pool.shift_bvars(arg, depth as i32, 0);
                                    shifted_arg_cache.insert((rel, depth), s);
                                    s
                                }
                            } else {
                                pool.mk_bvar(hot.a - n_args)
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
                    ExprTag::App
                    | ExprTag::Lam
                    | ExprTag::ForallE
                    | ExprTag::LetE
                    | ExprTag::Proj
                    | ExprTag::MData => {
                        stack.push(Task::Finish {
                            orig: id,
                            depth,
                            hot,
                        });
                        match hot.tag {
                            ExprTag::App => {
                                let c0 = ExprId(hot.a);
                                let c1 = ExprId(hot.b);
                                if !memo.contains_key(&(c1, depth)) {
                                    stack.push(Task::Enter(c1, depth));
                                }
                                if c0 != c1 && !memo.contains_key(&(c0, depth)) {
                                    stack.push(Task::Enter(c0, depth));
                                }
                            }
                            ExprTag::Lam | ExprTag::ForallE => {
                                let c0 = ExprId(hot.a);
                                let c1 = ExprId(hot.b);
                                let nd = depth + 1;
                                if !memo.contains_key(&(c1, nd)) {
                                    stack.push(Task::Enter(c1, nd));
                                }
                                if !memo.contains_key(&(c0, depth)) {
                                    stack.push(Task::Enter(c0, depth));
                                }
                            }
                            ExprTag::LetE => {
                                let c0 = ExprId(hot.a);
                                let c1 = ExprId(hot.b);
                                let c2 = ExprId(hot.c);
                                let nd = depth + 1;
                                if !memo.contains_key(&(c2, nd)) {
                                    stack.push(Task::Enter(c2, nd));
                                }
                                if !memo.contains_key(&(c1, depth)) {
                                    stack.push(Task::Enter(c1, depth));
                                }
                                if c0 != c1 && !memo.contains_key(&(c0, depth)) {
                                    stack.push(Task::Enter(c0, depth));
                                }
                            }
                            ExprTag::Proj => {
                                let c0 = ExprId(hot.c);
                                if !memo.contains_key(&(c0, depth)) {
                                    stack.push(Task::Enter(c0, depth));
                                }
                            }
                            ExprTag::MData => {
                                let c0 = ExprId(hot.a);
                                if !memo.contains_key(&(c0, depth)) {
                                    stack.push(Task::Enter(c0, depth));
                                }
                            }
                            ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => unreachable!(),
                        }
                    }
                }
            }
            Task::Finish { orig, depth, hot } => {
                let res = match hot.tag {
                    ExprTag::App => {
                        let c0 = memo[&(ExprId(hot.a), depth)];
                        let c1 = memo[&(ExprId(hot.b), depth)];
                        if c0.0 == hot.a && c1.0 == hot.b {
                            orig
                        } else {
                            pool.mk_app(c0, c1)
                        }
                    }
                    ExprTag::Lam => {
                        let c0 = memo[&(ExprId(hot.a), depth)];
                        let c1 = memo[&(ExprId(hot.b), depth + 1)];
                        if c0.0 == hot.a && c1.0 == hot.b {
                            orig
                        } else {
                            let cb = pool.get_binder(orig).unwrap_or(ColdBinder {
                                name: NameId::ANONYMOUS,
                                info: BinderInfo::Default,
                            });
                            pool.mk_lam(cb.name, c0, c1, cb.info)
                        }
                    }
                    ExprTag::ForallE => {
                        let c0 = memo[&(ExprId(hot.a), depth)];
                        let c1 = memo[&(ExprId(hot.b), depth + 1)];
                        if c0.0 == hot.a && c1.0 == hot.b {
                            orig
                        } else {
                            let cb = pool.get_binder(orig).unwrap_or(ColdBinder {
                                name: NameId::ANONYMOUS,
                                info: BinderInfo::Default,
                            });
                            pool.mk_forall(cb.name, c0, c1, cb.info)
                        }
                    }
                    ExprTag::LetE => {
                        let c0 = memo[&(ExprId(hot.a), depth)];
                        let c1 = memo[&(ExprId(hot.b), depth)];
                        let c2 = memo[&(ExprId(hot.c), depth + 1)];
                        if c0.0 == hot.a && c1.0 == hot.b && c2.0 == hot.c {
                            orig
                        } else {
                            let non_dep = (hot.flags & crate::types::expr_flags::NON_DEP_LET) != 0;
                            pool.mk_let(NameId::ANONYMOUS, c0, c1, c2, non_dep)
                        }
                    }
                    ExprTag::Proj => {
                        let c0 = memo[&(ExprId(hot.c), depth)];
                        if c0.0 == hot.c {
                            orig
                        } else {
                            pool.mk_proj(NameId(hot.a), hot.b, c0)
                        }
                    }
                    ExprTag::MData => {
                        let c0 = memo[&(ExprId(hot.a), depth)];
                        if c0.0 == hot.a {
                            orig
                        } else {
                            pool.mk_mdata(c0)
                        }
                    }
                    ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => orig,
                };
                memo.insert((orig, depth), res);
            }
        }
    }

    memo[&(body, init_depth)]
}

// ============================================================================
// Shared Crate-Internal Helpers for `defeq.rs` / `infer.rs`
// ============================================================================

/// Iteratively unwrap an `App` spine (stripping `MData`), appending `[a_0, ..., a_{k-1}]` to `out`
/// and returning `head`. Truncates `out` back to its prior length on error.
pub(crate) fn unwrap_app_spine_into(
    pool: &ExprPool<'_>,
    root: ExprId,
    out: &mut Vec<ExprId>,
) -> Result<ExprId, KernelError> {
    let mark = out.len();
    let mut cur = pool.strip_mdata(root);
    let max_steps = pool.arena().expr_hot.len() + pool.scratch_len() + 4;
    for _ in 0..max_steps {
        let Some(hot) = pool.get_expr(cur) else {
            out.truncate(mark);
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!("ExprId({}) out of bounds", cur.0),
            ));
        };
        if hot.tag == ExprTag::App {
            out.push(ExprId(hot.b));
            cur = pool.strip_mdata(ExprId(hot.a));
        } else {
            out[mark..].reverse();
            return Ok(cur);
        }
    }
    out.truncate(mark);
    Err(KernelError::new("INVALID_EXPR", "cyclic App spine"))
}

/// Expand a `LitStr` expression by Unicode scalar values (`str::chars()`) into:
/// `String.ofList (List.cons.{0} Char (Char.ofNat (LitNat codepoint)) ... (List.nil.{0} Char))`.
///
/// Validates companion declaration types (`Char.ofNat : Nat -> Char`, `String.ofList`/`String.mk : List.{0} Char -> String`,
/// and canonical `List.nil`/`List.cons`/`Char` inductive metadata) before synthesizing the expansion so a forged
/// declaration cannot inject an ill-typed term during WHNF/defeq reduction.
pub(crate) fn expand_lit_str<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    str_expr: ExprId,
) -> Option<ExprId> {
    let s = tc.pool.get_str(str_expr)?;
    let codepoints: Vec<u32> = s.chars().map(|c| c as u32).collect();

    let nat_n = env.well_known.nat?;
    let str_n = env.well_known.string?;
    let list_n = env.well_known.list?;
    let char_n = env.well_known.char_?;
    let char_of_nat_n = env.well_known.char_of_nat?;
    let list_nil_n = env.well_known.list_nil?;
    let list_cons_n = env.well_known.list_cons?;

    let is_const_no_lvls = |pool: &crate::kernel::expr_pool::ExprPool<'_>, e: ExprId, n: NameId| {
        matches!(
            pool.get_expr(pool.strip_mdata(e)),
            Some(h) if h.tag == ExprTag::Const && NameId(h.a) == n && h.c == 0
        )
    };

    // Validate `Char`, `List.nil`, `List.cons`, and `Char.ofNat : Nat -> Char`.
    let char_ok = env
        .get_registered(tc.decl_cutoff, char_n)
        .is_some_and(|d| match env.arena.get_decl(d) {
            Decl::Inductive(ci) => {
                !ci.is_unsafe
                    && ci.level_params.is_empty()
                    && ci.num_params == 0
                    && ci.num_indices == 0
                    && ci.ctors.len() == 1
            }
            Decl::Axiom {
                level_params,
                is_unsafe,
                ..
            } => !*is_unsafe && level_params.is_empty(),
            Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. }
            | Decl::Constructor(_)
            | Decl::Recursor(_) => false,
        });
    let nil_ok = env
        .get_registered(tc.decl_cutoff, list_nil_n)
        .is_some_and(|d| match env.arena.get_decl(d) {
            Decl::Constructor(c) => {
                !c.is_unsafe && c.indep_ind == list_n && c.num_params == 1 && c.num_fields == 0
            }
            Decl::Axiom {
                level_params,
                is_unsafe,
                ..
            } => !*is_unsafe && level_params.len() == 1,
            Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. }
            | Decl::Inductive(_)
            | Decl::Recursor(_) => false,
        });
    let cons_ok = env
        .get_registered(tc.decl_cutoff, list_cons_n)
        .is_some_and(|d| match env.arena.get_decl(d) {
            Decl::Constructor(c) => {
                !c.is_unsafe && c.indep_ind == list_n && c.num_params == 1 && c.num_fields == 2
            }
            Decl::Axiom {
                level_params,
                is_unsafe,
                ..
            } => !*is_unsafe && level_params.len() == 1,
            Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. }
            | Decl::Inductive(_)
            | Decl::Recursor(_) => false,
        });
    let decl_ty = |d: &Decl| -> ExprId {
        match d {
            Decl::Axiom { ty, .. }
            | Decl::Definition { ty, .. }
            | Decl::Theorem { ty, .. }
            | Decl::Opaque { ty, .. }
            | Decl::Quot { ty, .. } => *ty,
            Decl::Inductive(info) => info.ty,
            Decl::Constructor(info) => info.ty,
            Decl::Recursor(info) => info.ty,
        }
    };
    let char_of_nat_ok = env
        .get_registered(tc.decl_cutoff, char_of_nat_n)
        .is_some_and(|d| {
            let ty = tc.pool.strip_mdata(decl_ty(env.arena.get_decl(d)));
            tc.pool
                .get_expr(ty)
                .filter(|h| h.tag == ExprTag::ForallE)
                .is_some_and(|fh| {
                    is_const_no_lvls(&tc.pool, ExprId(fh.a), nat_n)
                        && is_const_no_lvls(&tc.pool, ExprId(fh.b), char_n)
                })
        });
    if !char_ok || !nil_ok || !cons_ok || !char_of_nat_ok {
        return None;
    }

    let check_str_ctor_ty =
        |pool: &mut crate::kernel::expr_pool::ExprPool<'_>, did: crate::types::DeclId| -> bool {
            let ty = pool.strip_mdata(decl_ty(env.arena.get_decl(did)));
        let Some(fh) = pool.get_expr(ty).filter(|h| h.tag == ExprTag::ForallE) else {
            return false;
        };
        if !is_const_no_lvls(pool, ExprId(fh.b), str_n) {
            return false;
        }
        let dom = pool.strip_mdata(ExprId(fh.a));
        let Some(ah) = pool.get_expr(dom).filter(|h| h.tag == ExprTag::App) else {
            return false;
        };
        let lhead = pool.strip_mdata(ExprId(ah.a));
        let list_ok = matches!(
            pool.get_expr(lhead),
            Some(lh) if lh.tag == ExprTag::Const && NameId(lh.a) == list_n && lh.c == 1
        ) && pool
            .get_const_levels(lhead)
            .and_then(|ls| ls.first().copied())
            .is_some_and(|lvl| pool.levels.is_zero(lvl));
        list_ok && is_const_no_lvls(pool, ExprId(ah.b), char_n)
    };

    let str_ctor_fn = match env.well_known.string_of_list {
        Some(n)
            if env
                .get_registered(tc.decl_cutoff, n)
                .is_some_and(|did| check_str_ctor_ty(&mut tc.pool, did)) =>
        {
            n
        }
        _ => match env.well_known.string_mk {
            Some(n)
                if env
                    .get_registered(tc.decl_cutoff, n)
                    .is_some_and(|did| check_str_ctor_ty(&mut tc.pool, did)) =>
            {
                n
            }
            _ => return None,
        },
    };

    let char_ty = tc.pool.mk_const(char_n, &[]);
    let list_nil = tc.pool.mk_const(list_nil_n, &[LevelId::ZERO]);
    let mut list_acc = tc.pool.mk_app(list_nil, char_ty);

    let list_cons = tc.pool.mk_const(list_cons_n, &[LevelId::ZERO]);
    let list_cons_char = tc.pool.mk_app(list_cons, char_ty);
    let char_of_nat = tc.pool.mk_const(char_of_nat_n, &[]);

    for &cp in codepoints.iter().rev() {
        let nat_cp = tc.pool.mk_nat_u64(cp as u64);
        let ch = tc.pool.mk_app(char_of_nat, nat_cp);
        let cons_ch = tc.pool.mk_app(list_cons_char, ch);
        list_acc = tc.pool.mk_app(cons_ch, list_acc);
    }

    let wrap = tc.pool.mk_const(str_ctor_fn, &[]);
    Some(tc.pool.mk_app(wrap, list_acc))
}

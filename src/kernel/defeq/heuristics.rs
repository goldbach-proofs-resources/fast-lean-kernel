use super::*;

#[inline]
pub(super) fn is_unfoldable_def(env: &KernelEnv<'_>, cutoff: u32, name: NameId) -> bool {
    let Some(did) = env.get_registered(cutoff, name) else {
        return false;
    };
    matches!(
        env.arena.get_decl(did),
        Decl::Definition {
            safety: DefinitionSafety::Safe,
            ..
        } | Decl::Theorem { .. }
    )
}

#[inline]
pub(super) fn is_large_lit_nat(pool: &ExprPool<'_>, e: ExprId) -> bool {
    let clean = pool.strip_mdata(e);
    pool.get_expr(clean)
        .is_some_and(|hot| hot.tag == ExprTag::LitNat && !(hot.c == 0 && hot.b == 0 && hot.a < 16))
}

#[inline]
pub(super) fn is_large_lit_nat_val(tc: &TcState<'_>, v: ValId) -> bool {
    match *tc.nbe.get_val(v) {
        NbeVal::LitNatSmall(n) => n >= 16,
        NbeVal::LitNatBig(_) => true,
        NbeVal::Thunk { expr, .. } => is_large_lit_nat(&tc.pool, expr),
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) => false,
    }
}

/// Extracts the head `Nat` recursor name from an unforced `NbeVal` (`ConstLazy`, `MemoConst`, or `Thunk`).
#[inline]
pub(super) fn peek_nat_rec_head(env: &KernelEnv<'_>, tc: &TcState<'_>, v: ValId) -> Option<NameId> {
    let rname = match *tc.nbe.get_val(v) {
        NbeVal::ConstLazy { name, spine, .. } | NbeVal::MemoConst { name, spine, .. }
            if spine != EMPTY_SPINE =>
        {
            name
        }
        NbeVal::Thunk { expr, .. } => {
            let hot = tc.pool.get_expr(expr)?;
            if hot.tag != ExprTag::App {
                return None;
            }
            unwrap_spine_head_const(&tc.pool, expr)?
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => return None,
    };
    let rec = env.get_rec(tc.decl_cutoff, rname)?;
    if rec.k || rec.all.first().copied() != env.well_known.nat {
        return None;
    }
    Some(rname)
}

/// Unwraps a `Nat` recursor `NbeVal` (`ConstLazy`, `MemoConst`, or `Thunk`) into `(const_ls, arg_len)`
/// pushing its argument `ValId`s into `tc.scratch.val_buf`.
pub(super) fn unwrap_nat_rec_val_into<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    v: ValId,
) -> Result<Option<(LevelSliceId, usize)>, KernelError> {
    match *tc.nbe.get_val(v) {
        NbeVal::ConstLazy { levels, spine, .. } | NbeVal::MemoConst { levels, spine, .. } => {
            let len = unwrap_val_spine_into(tc, spine);
            Ok(Some((levels, len)))
        }
        NbeVal::Thunk {
            expr,
            env: t_env,
            lsubst,
            ..
        } => {
            let expr_mark = tc.scratch.expr_buf.len();
            let head = unwrap_app_spine_into(&tc.pool, expr, &mut tc.scratch.expr_buf)?;
            let a_end = tc.scratch.expr_buf.len();
            let a_len = a_end - expr_mark;
            let head_clean = tc.pool.strip_mdata(head);
            let Some(hhot) = tc.pool.get_expr(head_clean) else {
                tc.scratch.expr_buf.truncate(expr_mark);
                return Ok(None);
            };
            let ls_len = hhot.c as usize;
            let const_ls = if ls_len == 0 {
                whnf::EMPTY_LEVEL_SLICE
            } else if lsubst.is_empty() || (hhot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                let Some(raw_ls) = tc.pool.get_const_levels(head_clean) else {
                    tc.scratch.expr_buf.truncate(expr_mark);
                    return Ok(None);
                };
                tc.scratch.nbe_levels.intern_levels(raw_ls)
            } else if ls_len <= 16 {
                let mut raw_arr = [LevelId::ZERO; 16];
                {
                    let Some(raw_ls) = tc.pool.get_const_levels(head_clean) else {
                        tc.scratch.expr_buf.truncate(expr_mark);
                        return Ok(None);
                    };
                    raw_arr[..ls_len].copy_from_slice(raw_ls);
                }
                let mut inst_arr = [LevelId::ZERO; 16];
                for i in 0..ls_len {
                    inst_arr[i] = whnf::subst_level_with_id(
                        &mut tc.pool,
                        &tc.scratch.nbe_levels,
                        raw_arr[i],
                        lsubst,
                    );
                }
                tc.scratch.nbe_levels.intern_levels(&inst_arr[..ls_len])
            } else {
                tc.scratch.expr_buf.truncate(expr_mark);
                return Ok(None);
            };
            let env_len = whnf::compute_env_len(tc, t_env);
            for i in expr_mark..a_end {
                let arg_e = tc.scratch.expr_buf[i];
                let arg_v =
                    match whnf::intern_thunk_with_env(env, tc, arg_e, t_env, env_len, lsubst) {
                        Ok(v) => v,
                        Err(e) => {
                            tc.scratch.expr_buf.truncate(expr_mark);
                            return Err(e);
                        }
                    };
                tc.scratch.val_buf.push(arg_v);
            }
            tc.scratch.expr_buf.truncate(expr_mark);
            Ok(Some((const_ls, a_len)))
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => Ok(None),
    }
}

/// Positive-only pre-`whnf_core` structural congruence for same-head `Nat.rec` applications
/// on large numeric majors (`LitNat >= 16`), avoiding `O(2^K)` unrolling into `PProd` / `Nat.below`.
pub(super) fn try_rec_shortcut_val<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    v1: ValId,
    v2: ValId,
    ds: &DefEqValScratch,
) -> Result<Option<PairSliceRef>, KernelError> {
    let Some(rname) = peek_nat_rec_head(env, tc, v1) else {
        return Ok(None);
    };
    if peek_nat_rec_head(env, tc, v2) != Some(rname) {
        return Ok(None);
    }
    let Some(rec) = env.get_rec(tc.decl_cutoff, rname) else {
        return Ok(None);
    };
    let major_idx = (rec.num_params + rec.num_motives + rec.num_minors + rec.num_indices) as usize;
    let v_mark = tc.scratch.val_buf.len();
    let Some((ls1, a1_len)) = unwrap_nat_rec_val_into(env, tc, v1)? else {
        tc.scratch.val_buf.truncate(v_mark);
        return Ok(None);
    };
    let a1_end = tc.scratch.val_buf.len();
    let Some((ls2, a2_len)) = unwrap_nat_rec_val_into(env, tc, v2)? else {
        tc.scratch.val_buf.truncate(v_mark);
        return Ok(None);
    };
    let a2_end = tc.scratch.val_buf.len();
    if a1_len != a2_len
        || major_idx >= a1_len
        || !(is_large_lit_nat_val(tc, tc.scratch.val_buf[v_mark + major_idx])
            && is_large_lit_nat_val(tc, tc.scratch.val_buf[a1_end + major_idx]))
        || !whnf::level_slices_equiv(&mut tc.pool, &tc.scratch.nbe_levels, ls1, ls2)
    {
        tc.scratch.val_buf.truncate(v_mark);
        return Ok(None);
    }
    let mut major_pair: Option<(ValId, ValId)> = None;
    let rest_mark = a2_end;
    for i in 0..a1_len {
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
        if i == major_idx {
            major_pair = Some((a1, a2));
        } else {
            tc.scratch.val_buf.push(a1);
            tc.scratch.val_buf.push(a2);
        }
    }
    let rest_end = tc.scratch.val_buf.len();
    let pairs =
        build_val_interleaved_pairs_cheap_first_into(tc, env, major_pair, rest_mark, rest_end);
    tc.scratch.val_buf.truncate(v_mark);
    Ok(Some(pairs))
}

#[inline]
pub(super) fn should_try_args_before_unfold(
    env: &KernelEnv<'_>,
    cutoff: u32,
    name: NameId,
) -> bool {
    let Some(did) = env.get_registered(cutoff, name) else {
        return false;
    };
    matches!(
        env.arena.get_decl(did),
        Decl::Definition {
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            ..
        } | Decl::Theorem { .. }
    )
}

#[inline]
pub(super) fn is_abbrev_def(env: &KernelEnv<'_>, cutoff: u32, name: NameId) -> bool {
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
pub(super) fn is_nat_rec_app(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    e: ExprId,
) -> bool {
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
pub(super) fn is_val_nat_rec_app(env: &KernelEnv<'_>, tc: &TcState<'_>, v: ValId) -> bool {
    match *tc.nbe.get_val(v) {
        NbeVal::ConstLazy { name, spine, .. } | NbeVal::MemoConst { name, spine, .. }
            if spine != EMPTY_SPINE =>
        {
            env.get_rec(tc.decl_cutoff, name)
                .is_some_and(|rec| !rec.k && rec.all.first().copied() == env.well_known.nat)
        }
        NbeVal::Thunk { expr, .. } => is_nat_rec_app(&tc.pool, env, tc.decl_cutoff, expr),
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => false,
    }
}

#[inline]
pub(super) fn unwrap_spine_head_const(pool: &ExprPool<'_>, e: ExprId) -> Option<NameId> {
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

/// Evaluates a pure numeric-literal native `Nat` operator (`Nat.succ` / 14 binary `Nat` ops)
/// with full `DeltaMode::Full` directly in `NbeVal` before `LazyDelta` would otherwise unfold
/// it into Peano `Nat.brecOn` / `Nat.div.go`.
pub(super) fn try_eval_native_nat_val_before_unfold<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    cur: ValId,
    other: ValId,
    collector: &mut whnf::NbeCollector,
    ds: &mut DefEqValScratch,
) -> Result<Option<ValId>, KernelError> {
    let (NbeVal::ConstLazy { name, spine, .. } | NbeVal::MemoConst { name, spine, .. }) =
        *tc.nbe.get_val(cur)
    else {
        return Ok(None);
    };
    let is_succ = Some(name) == env.well_known.nat_succ;
    let is_bin = !is_succ && env.well_known.nat_bin_op(name).is_some();
    if (!is_succ && !is_bin) || spine == EMPTY_SPINE {
        return Ok(None);
    }
    let sp0 = *tc.nbe.get_spine(spine);
    let eligible = if is_succ {
        is_val_pure_nat_lit(env, tc, sp0.arg)
    } else if sp0.prev != EMPTY_SPINE {
        let sp1 = *tc.nbe.get_spine(sp0.prev);
        is_val_pure_nat_lit(env, tc, sp0.arg) && is_val_pure_nat_lit(env, tc, sp1.arg)
    } else {
        false
    };
    if !eligible {
        return Ok(None);
    }
    let w = eval_val_with_roots(env, tc, cur, other, DeltaMode::Full, collector, ds)?;
    if w != cur {
        Ok(Some(w))
    } else {
        Ok(None)
    }
}

#[inline]
pub(super) fn step_delta_or_native_nat_val<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    cur: ValId,
    other: ValId,
    collector: &mut whnf::NbeCollector,
    ds: &mut DefEqValScratch,
) -> Result<Option<ValId>, KernelError> {
    if let Some(w) = try_eval_native_nat_val_before_unfold(env, tc, cur, other, collector, ds)? {
        return Ok(Some(w));
    }
    unfold_val_with_roots(env, tc, cur, other, collector, ds)
}

#[inline]
pub(super) fn extract_proj_bvar_field(
    pool: &ExprPool<'_>,
    val_expr: ExprId,
    max_args: usize,
) -> Option<(usize, usize)> {
    let mut body = pool.strip_mdata(val_expr);
    let mut peeled = 0usize;
    while peeled < max_args.min(16) {
        let h = pool.get_expr(body)?;
        if h.tag == ExprTag::Lam {
            body = pool.strip_mdata(ExprId(h.b));
            peeled += 1;
        } else {
            break;
        }
    }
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
    let bh = pool.get_expr(pool.strip_mdata(ExprId(ph.c)))?;
    if bh.tag != ExprTag::BVar || (bh.a as usize) >= peeled {
        return None;
    }
    Some((ph.b as usize, peeled - 1 - (bh.a as usize)))
}

pub(super) fn resolve_inst_name_proj_field_head(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    mut inst_name: NameId,
    field_idx: usize,
    expr_buf: &mut Vec<ExprId>,
) -> Option<NameId> {
    for _ in 0..=4 {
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
            expr_buf.truncate(mark);
            return None;
        };
        let end = expr_buf.len();
        let ch_name = pool
            .get_expr(ctor_h)
            .filter(|c| c.tag == ExprTag::Const)
            .map(|c| NameId(c.a));
        if let Some(cn) = ch_name {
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
        }
        expr_buf.truncate(mark);
        inst_name = unwrap_spine_head_const(pool, iv)?;
    }
    None
}

pub(super) fn unwrap_typeclass_proj_field(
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
    let (field_idx, arg_pos) = extract_proj_bvar_field(pool, *val, args.len())?;
    let inst_name = unwrap_spine_head_const(pool, args[arg_pos])?;
    resolve_inst_name_proj_field_head(env, pool, cutoff, inst_name, field_idx, expr_buf)
}

pub(super) fn target_reaches_struct_ctor_within_4_hops(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    struct_name: NameId,
    mut target: NameId,
    expr_buf: &mut Vec<ExprId>,
) -> bool {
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
                                    env, pool, cutoff, hdid, expr_buf, mark, end,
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
pub(super) fn proj_se_may_reduce_to_struct_ctor(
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
            if let Some(tc_target) =
                unwrap_typeclass_proj_fields_from_slice(env, pool, cutoff, did, expr_buf, mark, end)
            {
                target = tc_target;
            }
        }
        expr_buf.truncate(mark);
    }
    target_reaches_struct_ctor_within_4_hops(env, pool, cutoff, struct_name, target, expr_buf)
}

#[inline]
pub(super) fn unwrap_typeclass_proj_fields_from_slice(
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
pub(super) fn unwrap_val_head_const(tc: &TcState<'_>, v: ValId) -> Option<NameId> {
    match *tc.nbe.get_val(v) {
        NbeVal::ConstLazy { name, .. } | NbeVal::MemoConst { name, .. } => Some(name),
        NbeVal::Thunk { expr, .. } => unwrap_spine_head_const(&tc.pool, expr),
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => None,
    }
}

#[inline]
pub(super) fn proj_val_may_reduce_to_struct_ctor(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    mut struct_name: NameId,
    mut sv: ValId,
) -> bool {
    for _ in 0..4 {
        match *tc.nbe.get_val(sv) {
            NbeVal::NeutralProj { struct_name: s, pair, .. }
                if tc.nbe.get_spine(pair).prev == EMPTY_SPINE =>
            {
                let struct_val = tc.nbe.get_spine(pair).arg;
                struct_name = s;
                sv = struct_val;
            }
            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => break,
        }
    }
    match *tc.nbe.get_val(sv) {
        NbeVal::Thunk { expr, .. } => proj_se_may_reduce_to_struct_ctor(
            env,
            &tc.pool,
            tc.decl_cutoff,
            struct_name,
            expr,
            &mut tc.scratch.expr_buf,
        ),
        NbeVal::ConstLazy {
            name: cname, spine, ..
        } => {
            if env.has_ctor(tc.decl_cutoff, cname) {
                return true;
            }
            let Some(did) = env.get_registered(tc.decl_cutoff, cname) else {
                return false;
            };
            let Decl::Definition {
                val: def_val,
                safety: DefinitionSafety::Safe,
                ..
            } = env.arena.get_decl(did)
            else {
                return false;
            };
            let mut target = env.arena.get_decl_meta(did).body_head;
            if target == NameId::ANONYMOUS {
                let sp_len = whnf::compute_spine_len(tc, spine) as usize;
                if let Some((field_idx, arg_pos)) =
                    extract_proj_bvar_field(&tc.pool, *def_val, sp_len)
                {
                    let mut cur_sp = spine;
                    let mut inst_val = None;
                    for i in 0..=arg_pos {
                        if cur_sp == EMPTY_SPINE {
                            break;
                        }
                        let node = *tc.nbe.get_spine(cur_sp);
                        if i == arg_pos {
                            inst_val = Some(node.arg);
                        }
                        cur_sp = node.prev;
                    }
                    if let Some(iv) = inst_val {
                        if let Some(inst_name) = unwrap_val_head_const(tc, iv) {
                            if let Some(t) = resolve_inst_name_proj_field_head(
                                env,
                                &tc.pool,
                                tc.decl_cutoff,
                                inst_name,
                                field_idx,
                                &mut tc.scratch.expr_buf,
                            ) {
                                target = t;
                            }
                        }
                    }
                }
            }
            target_reaches_struct_ctor_within_4_hops(
                env,
                &tc.pool,
                tc.decl_cutoff,
                struct_name,
                target,
                &mut tc.scratch.expr_buf,
            )
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => false,
    }
}

#[inline]
pub(super) fn proj_val_head_should_reduce_before_delta(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    proj_val: ValId,
    other_val: ValId,
) -> bool {
    use crate::kernel::quot::name_matches_str_path;
    let NbeVal::NeutralProj {
        struct_name,
        field_idx,
        pair,
    } = *tc.nbe.get_val(proj_val)
    else {
        return false;
    };
    let whnf::NbeSpine {
        arg: struct_val,
        prev: spine,
    } = *tc.nbe.get_spine(pair);
    if let Some(other_head) = unwrap_val_head_const(tc, other_val) {
        if Some(other_head) == env.well_known.nat_succ
            || env.well_known.nat_bin_op(other_head).is_some()
        {
            return true;
        }
        // For x - (n + 1) vs pred (x - n) the first projection of the
        // course-of-values recursion exposes a matching pred. Unfolding
        // pred first can force the entire predecessor chain. These names
        // select the order of ordinary steps and never establish equality.
        if field_idx == 0
            && spine != EMPTY_SPINE
            && name_matches_str_path(env.arena, struct_name, &["PProd"])
            && name_matches_str_path(env.arena, other_head, &["Nat", "pred"])
            && unwrap_val_head_const(tc, struct_val).is_some_and(|head| {
                name_matches_str_path(env.arena, head, &["Nat", "brecOn", "go"])
            })
        {
            return true;
        }
    }
    proj_val_may_reduce_to_struct_ctor(env, tc, struct_name, struct_val)
}

#[inline]
pub(super) fn is_irreducible_const(env: &KernelEnv<'_>, cutoff: u32, cname: NameId) -> bool {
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
pub(super) fn is_irreducible_app_head_const(
    env: &KernelEnv<'_>,
    cutoff: u32,
    cname: NameId,
) -> bool {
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
pub(super) fn is_ground_value(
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
pub(super) fn is_cheap_or_ctor_proj(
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
pub(super) fn def_reaches_rec_ind(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    mut name: NameId,
    args_buf: &mut Vec<ExprId>,
    args_start: usize,
    args_end: usize,
) -> bool {
    let mut use_args = args_end > args_start;
    let mut last_def_val: Option<ExprId> = None;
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
                let is_rec = rec
                    .all
                    .iter()
                    .any(|&ind| env.get_ind_meta(cutoff, ind).is_some_and(|m| m.is_rec));
                if !is_rec {
                    return false;
                }
                return match last_def_val {
                    Some(prev_val) if !rec.k => {
                        whnf::def_body_reaches_recursive_rec(env, pool, cutoff, prev_val)
                    }
                    _ => true,
                };
            }
            Decl::Definition {
                val,
                safety: DefinitionSafety::Safe,
                ..
            } => {
                if hop == 4 {
                    return false;
                }
                last_def_val = Some(*val);
                let mut next = env.arena.get_decl_meta(did).body_head;
                if next == NameId::ANONYMOUS {
                    if let Some(tc_target) = if use_args {
                        unwrap_typeclass_proj_fields_from_slice(
                            env, pool, cutoff, did, args_buf, args_start, args_end,
                        )
                    } else {
                        unwrap_typeclass_proj_field(env, pool, cutoff, did, &[], args_buf)
                    } {
                        next = tc_target;
                        last_def_val = env
                            .get_registered(cutoff, next)
                            .and_then(|td| match env.arena.get_decl(td) {
                                Decl::Definition {
                                    val: tval,
                                    safety: DefinitionSafety::Safe,
                                    ..
                                } => Some(*tval),
                                Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => None,
                            })
                            .or(last_def_val);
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

/// Strictly cheap expressions for pre-unfold arg shortcuts:
/// contains NO `Definition` (not even `Abbrev` or native `Nat` ops), NO `Theorem`,
/// NO `Lam`/`ForallE`/`LetE`, and at most 16 AST nodes.
#[inline]
pub(super) fn is_truly_cheap_expr(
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
            ExprTag::LitNat | ExprTag::LitStr | ExprTag::Sort | ExprTag::FVar | ExprTag::BVar => {}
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

/// Core reducibility priority computation for a `Const(name)` applied to `spine_len` args:
/// `Abbrev` > saturated non-recursive eliminator-wrapper `Regular` > `Regular(h)` descending `h`
/// \> `Definition(Opaque)` / `Theorem` (matches Lean 4 `has_value(false)` + `Opaque` hints).
/// `Decl::Opaque` is never delta-unfolded.
#[inline]
pub(super) fn delta_priority_for_const(
    env: &KernelEnv<'_>,
    cutoff: u32,
    name: NameId,
    spine_len: usize,
) -> Option<(u8, u32, u8)> {
    let non_nat_op =
        if Some(name) == env.well_known.nat_succ || env.well_known.nat_bin_op(name).is_some() {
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
                                env.get_ind_meta(cutoff, ind).is_some_and(|m| !m.is_rec)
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
        Decl::Theorem { .. } => Some((1, 0, non_nat_op)),
        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => None,
    }
}

#[inline]
pub(super) fn delta_priority_val(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    val: ValId,
) -> Option<(u8, u32, u8)> {
    let NbeVal::ConstLazy { name, spine, .. } = *tc.nbe.get_val(val) else {
        return None;
    };
    let spine_len = whnf::compute_spine_len(tc, spine) as usize;
    delta_priority_for_const(env, tc.decl_cutoff, name, spine_len)
}

/// Prefer a common application head over forcing an eliminator or abbreviation.
/// For example, unfolding a definition with body `dite ...` against `dite ...`
/// lets ordinary congruence compare the branches without evaluating its decision.
/// Metadata affects the order of existing delta steps only.
#[inline]
pub(super) fn delta_order_val(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    cur1: ValId,
    cur2: ValId,
    prio1: (u8, u32, u8),
    prio2: (u8, u32, u8),
) -> std::cmp::Ordering {
    let order = prio1.cmp(&prio2);
    let (higher, lower) = match (prio1.0, prio2.0) {
        (3, 2) => (cur1, cur2),
        (2, 3) => (cur2, cur1),
        _ => return order,
    };
    if let (NbeVal::ConstLazy { name: target, .. }, NbeVal::ConstLazy { name, spine, .. }) =
        (*tc.nbe.get_val(higher), *tc.nbe.get_val(lower))
    {
        if let Some(did) = env.get_registered(tc.decl_cutoff, name) {
            let meta = env.arena.get_decl_meta(did);
            if meta.body_head == target
                && whnf::compute_spine_len(tc, spine) >= u32::from(meta.lam_arity)
            {
                return order.reverse();
            }
        }
    }
    order
}

#[derive(Clone, Copy)]
pub(super) struct WrapperAbsVal {
    used: u64,
    ctor: Option<NameId>,
}

pub(super) const WRAPPER_ABS_UNKNOWN: WrapperAbsVal = WrapperAbsVal {
    used: u64::MAX,
    ctor: None,
};
pub(super) const WRAPPER_ABS_LOCAL: WrapperAbsVal = WrapperAbsVal {
    used: 0,
    ctor: None,
};

pub(super) fn wrapper_abs_eval_def(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    did: crate::types::DeclId,
    actual: &[WrapperAbsVal],
    budget: &mut usize,
    depth: usize,
) -> WrapperAbsVal {
    if depth == 0 {
        return WRAPPER_ABS_UNKNOWN;
    }
    let Decl::Definition {
        val,
        safety: DefinitionSafety::Safe,
        ..
    } = env.arena.get_decl(did)
    else {
        return WRAPPER_ABS_UNKNOWN;
    };
    let mut expr = *val;
    let mut bindings = [WRAPPER_ABS_LOCAL; 64];
    let mut len = 0;
    loop {
        if *budget == 0 {
            return WRAPPER_ABS_UNKNOWN;
        }
        *budget -= 1;
        let hot = env.arena.get_expr(expr);
        match hot.tag {
            ExprTag::MData => expr = ExprId(hot.a),
            ExprTag::Lam if len < bindings.len() => {
                bindings[len] = actual.get(len).copied().unwrap_or(WRAPPER_ABS_UNKNOWN);
                len += 1;
                expr = ExprId(hot.b);
            }
            ExprTag::Lam => return WRAPPER_ABS_UNKNOWN,
            ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => break,
        }
    }
    wrapper_abs_eval_expr(env, pool, cutoff, expr, &bindings[..len], budget, depth - 1)
}

#[derive(Clone, Copy)]
struct WrapperAbsCtx<'a> {
    env: &'a KernelEnv<'a>,
    pool: &'a ExprPool<'a>,
    nbe: Option<(&'a TcState<'a>, EnvId)>,
    cutoff: u32,
}

pub(super) fn wrapper_abs_eval_val(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    cutoff: u32,
    val: ValId,
    budget: &mut usize,
    depth: usize,
) -> Option<NameId> {
    if depth == 0 || *budget == 0 {
        return None;
    }
    *budget -= 1;
    match *tc.nbe.get_val(val) {
        NbeVal::ConstLazy {
            name,
            spine: EMPTY_SPINE,
            ..
        }
        | NbeVal::MemoConst {
            name,
            spine: EMPTY_SPINE,
            ..
        } => env
            .get_ctor(cutoff, name)
            .is_some_and(|c| c.num_params == 0 && c.num_fields == 0)
            .then_some(name),
        NbeVal::ConstLazy { name, spine, .. } | NbeVal::MemoConst { name, spine, .. } => {
            let mut args = [ValId(0); 64];
            let mut len = 0usize;
            let mut cur = spine;
            while cur != EMPTY_SPINE {
                if len >= args.len() {
                    return None;
                }
                let node = *tc.nbe.get_spine(cur);
                args[len] = node.arg;
                len += 1;
                cur = node.prev;
            }
            if let Some(rec) = env.get_rec(cutoff, name) {
                let minors = (rec.num_params as usize) + (rec.num_motives as usize);
                let end = minors + rec.num_minors as usize;
                let major = end + rec.num_indices as usize;
                if major >= len
                    || rec.all.len() != 1
                    || rec.num_motives != 1
                    || !env
                        .get_ind_meta(cutoff, rec.all[0])
                        .is_some_and(|m| !m.is_rec)
                {
                    return None;
                }
                let scrut_ctor =
                    wrapper_abs_eval_val(env, tc, cutoff, args[major], budget, depth - 1);
                if let Some(ctor) = scrut_ctor.and_then(|n| env.get_ctor(cutoff, n)) {
                    if ctor.indep_ind == rec.all[0] && ctor.cidx < rec.num_minors {
                        if ctor.num_fields == 0 {
                            return wrapper_abs_eval_val(
                                env,
                                tc,
                                cutoff,
                                args[minors + ctor.cidx as usize],
                                budget,
                                depth - 1,
                            );
                        }
                        return None;
                    }
                }
                if minors == end {
                    return None;
                }
                let mut consensus: Option<NameId> = None;
                for (i, &minor) in args[minors..end].iter().enumerate() {
                    let branch = wrapper_abs_eval_val(env, tc, cutoff, minor, budget, depth - 1)?;
                    if i == 0 {
                        consensus = Some(branch);
                    } else if consensus != Some(branch) {
                        return None;
                    }
                }
                consensus
            } else {
                let did = env.get_registered(cutoff, name)?;
                let expandable = match env.arena.get_decl(did) {
                    Decl::Definition {
                        hints: ReducibilityHints::Abbrev,
                        ..
                    } => true,
                    Decl::Definition {
                        hints: ReducibilityHints::Regular(_),
                        ..
                    } => matches!(
                        delta_priority_for_const(env, cutoff, name, len),
                        Some((3, _, _))
                    ),
                    Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => false,
                };
                if !expandable {
                    return None;
                }
                let mut actual = [WRAPPER_ABS_LOCAL; 64];
                for (i, &arg) in args[..len].iter().enumerate() {
                    actual[i] = WrapperAbsVal {
                        used: 0,
                        ctor: wrapper_abs_eval_val(env, tc, cutoff, arg, budget, depth - 1),
                    };
                }
                wrapper_abs_eval_def(
                    env,
                    &tc.pool,
                    cutoff,
                    did,
                    &actual[..len],
                    budget,
                    depth - 1,
                )
                .ctor
            }
        }
        NbeVal::Thunk {
            expr, env: val_env, ..
        } => {
            let ctx = WrapperAbsCtx {
                env,
                pool: &tc.pool,
                nbe: Some((tc, val_env)),
                cutoff,
            };
            wrapper_abs_eval_expr_in(ctx, expr, &[], budget, depth).ctor
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => None,
    }
}

pub(super) fn wrapper_abs_eval_expr(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    expr: ExprId,
    bindings: &[WrapperAbsVal],
    budget: &mut usize,
    depth: usize,
) -> WrapperAbsVal {
    let ctx = WrapperAbsCtx {
        env,
        pool,
        nbe: None,
        cutoff,
    };
    wrapper_abs_eval_expr_in(ctx, expr, bindings, budget, depth)
}

fn wrapper_abs_eval_expr_in(
    ctx: WrapperAbsCtx<'_>,
    mut expr: ExprId,
    bindings: &[WrapperAbsVal],
    budget: &mut usize,
    depth: usize,
) -> WrapperAbsVal {
    if depth == 0 || *budget == 0 {
        return WRAPPER_ABS_UNKNOWN;
    }
    *budget -= 1;
    let Some(hot) = ctx.pool.get_expr(expr) else {
        return WRAPPER_ABS_UNKNOWN;
    };
    match hot.tag {
        ExprTag::BVar => {
            if let Some(i) = bindings.len().checked_sub(hot.a as usize + 1) {
                bindings[i]
            } else if let Some((tc, val_env)) = ctx.nbe {
                let mut cur_env = val_env;
                let mut rem = hot.a - bindings.len() as u32;
                while rem > 0 && cur_env != EMPTY_ENV {
                    cur_env = tc.nbe.get_env(cur_env).prev;
                    rem -= 1;
                }
                if cur_env != EMPTY_ENV {
                    let captured = tc.nbe.get_env(cur_env).val;
                    WrapperAbsVal {
                        used: 0,
                        ctor: wrapper_abs_eval_val(
                            ctx.env,
                            tc,
                            ctx.cutoff,
                            captured,
                            budget,
                            depth - 1,
                        ),
                    }
                } else {
                    WRAPPER_ABS_UNKNOWN
                }
            } else {
                WRAPPER_ABS_UNKNOWN
            }
        }
        ExprTag::Const => {
            let name = NameId(hot.a);
            if ctx
                .env
                .get_ctor(ctx.cutoff, name)
                .is_some_and(|c| c.num_params == 0 && c.num_fields == 0)
            {
                WrapperAbsVal {
                    used: 0,
                    ctor: Some(name),
                }
            } else {
                WRAPPER_ABS_UNKNOWN
            }
        }
        ExprTag::MData => wrapper_abs_eval_expr_in(ctx, ExprId(hot.a), bindings, budget, depth - 1),
        ExprTag::Lam => {
            let mut extended = [WRAPPER_ABS_LOCAL; 64];
            extended[..bindings.len()].copy_from_slice(bindings);
            let mut len = bindings.len();
            loop {
                if *budget == 0 || len == extended.len() {
                    return WRAPPER_ABS_UNKNOWN;
                }
                *budget -= 1;
                let Some(h) = ctx.pool.get_expr(expr) else {
                    return WRAPPER_ABS_UNKNOWN;
                };
                match h.tag {
                    ExprTag::Lam => {
                        len += 1;
                        expr = ExprId(h.b);
                    }
                    ExprTag::MData => expr = ExprId(h.a),
                    ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => break,
                }
            }
            wrapper_abs_eval_expr_in(ctx, expr, &extended[..len], budget, depth - 1)
        }
        ExprTag::App => {
            let mut args = [ExprId(0); 64];
            let mut len = 0;
            loop {
                if *budget == 0 {
                    return WRAPPER_ABS_UNKNOWN;
                }
                *budget -= 1;
                let Some(h) = ctx.pool.get_expr(expr) else {
                    return WRAPPER_ABS_UNKNOWN;
                };
                match h.tag {
                    ExprTag::App if len < args.len() => {
                        args[len] = ExprId(h.b);
                        len += 1;
                        expr = ExprId(h.a);
                    }
                    ExprTag::MData => expr = ExprId(h.a),
                    ExprTag::App => return WRAPPER_ABS_UNKNOWN,
                    ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => break,
                }
            }
            args[..len].reverse();
            let Some(head) = ctx.pool.get_expr(expr) else {
                return WRAPPER_ABS_UNKNOWN;
            };
            if head.tag != ExprTag::Const {
                return wrapper_abs_eval_expr_in(ctx, expr, bindings, budget, depth - 1);
            }
            let name = NameId(head.a);
            if let Some(rec) = ctx.env.get_rec(ctx.cutoff, name) {
                let minors = (rec.num_params as usize) + (rec.num_motives as usize);
                let end = minors + rec.num_minors as usize;
                let major = end + rec.num_indices as usize;
                if major >= len
                    || rec.all.len() != 1
                    || rec.num_motives != 1
                    || !ctx
                        .env
                        .get_ind_meta(ctx.cutoff, rec.all[0])
                        .is_some_and(|m| !m.is_rec)
                {
                    return WRAPPER_ABS_UNKNOWN;
                }
                let scrut = wrapper_abs_eval_expr_in(ctx, args[major], bindings, budget, depth - 1);
                if let Some(ctor) = scrut.ctor.and_then(|n| ctx.env.get_ctor(ctx.cutoff, n)) {
                    if ctor.indep_ind == rec.all[0] && ctor.cidx < rec.num_minors {
                        let mut selected = wrapper_abs_eval_expr_in(
                            ctx,
                            args[minors + ctor.cidx as usize],
                            bindings,
                            budget,
                            depth - 1,
                        );
                        selected.used |= scrut.used;
                        return selected;
                    }
                }
                let mut result = WrapperAbsVal {
                    used: scrut.used,
                    ctor: None,
                };
                for (i, &minor) in args[minors..end].iter().enumerate() {
                    let branch = wrapper_abs_eval_expr_in(ctx, minor, bindings, budget, depth - 1);
                    result.used |= branch.used;
                    if i == 0 {
                        result.ctor = branch.ctor;
                    } else if result.ctor != branch.ctor {
                        result.ctor = None;
                    }
                }
                result
            } else {
                let Some(did) = ctx.env.get_registered(ctx.cutoff, name) else {
                    return WRAPPER_ABS_UNKNOWN;
                };
                let expandable = match ctx.env.arena.get_decl(did) {
                    Decl::Definition {
                        hints: ReducibilityHints::Abbrev,
                        ..
                    } => true,
                    Decl::Definition {
                        hints: ReducibilityHints::Regular(_),
                        ..
                    } => matches!(
                        delta_priority_for_const(ctx.env, ctx.cutoff, name, len),
                        Some((3, _, _))
                    ),
                    Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => false,
                };
                if !expandable {
                    return WRAPPER_ABS_UNKNOWN;
                }
                let mut actual = [WRAPPER_ABS_LOCAL; 64];
                for (i, &arg) in args[..len].iter().enumerate() {
                    actual[i] = wrapper_abs_eval_expr_in(ctx, arg, bindings, budget, depth - 1);
                }
                wrapper_abs_eval_def(
                    ctx.env,
                    ctx.pool,
                    ctx.cutoff,
                    did,
                    &actual[..len],
                    budget,
                    depth - 1,
                )
            }
        }
        ExprTag::Sort | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::FVar => WRAPPER_ABS_UNKNOWN,
    }
}

/// Bounded branch-aware abstract interpretation for positive congruence ordering directly on
/// `NbeVal` arguments (PR #206). Known enum cases discard dead branches; unknown cases union all
/// branches so `false && expensive` unfolds immediately without forcing symbolic arguments.
pub(super) fn elim_wrapper_used_mask_val(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    did: crate::types::DeclId,
    args: &[ValId],
) -> u64 {
    let mut actual = [WRAPPER_ABS_LOCAL; 64];
    if args.len() > actual.len() {
        return u64::MAX;
    }
    let cutoff = tc.decl_cutoff;
    for (i, &arg) in args.iter().enumerate() {
        let ctor = wrapper_abs_eval_val(env, tc, cutoff, arg, &mut 64, 16);
        actual[i] = WrapperAbsVal {
            used: 1u64 << i,
            ctor,
        };
    }
    let tracked = if args.len() == 64 {
        u64::MAX
    } else {
        (1u64 << args.len()) - 1
    };
    if actual[..args.len()].iter().all(|v| v.ctor.is_none()) {
        return tracked;
    }
    wrapper_abs_eval_def(
        env,
        &tc.pool,
        cutoff,
        did,
        &actual[..args.len()],
        &mut 512,
        24,
    )
    .used
        & tracked
}

#[cfg(test)]
pub(super) fn elim_wrapper_used_mask(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    did: crate::types::DeclId,
    args: &[ExprId],
) -> u64 {
    let mut actual = [WRAPPER_ABS_LOCAL; 64];
    if args.len() > actual.len() {
        return u64::MAX;
    }
    for (i, &arg) in args.iter().enumerate() {
        let ctor = wrapper_abs_eval_expr(env, pool, cutoff, arg, &[], &mut 64, 16).ctor;
        actual[i] = WrapperAbsVal {
            used: 1u64 << i,
            ctor,
        };
    }
    let tracked = if args.len() == 64 {
        u64::MAX
    } else {
        (1u64 << args.len()) - 1
    };
    if actual[..args.len()].iter().all(|v| v.ctor.is_none()) {
        return tracked;
    }
    wrapper_abs_eval_def(env, pool, cutoff, did, &actual[..args.len()], &mut 512, 24).used & tracked
}

#[cfg(test)]
#[inline]
pub(super) fn delta_priority(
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
            _ => {
                head_hot = Some(hot);
                break;
            }
        }
    }
    let hot = head_hot?;
    if hot.tag != ExprTag::Const {
        return None;
    }
    delta_priority_for_const(env, cutoff, NameId(hot.a), spine_len)
}

#[inline]
pub(super) fn is_val_ground_value(env: &KernelEnv<'_>, tc: &TcState<'_>, root: ValId) -> bool {
    match *tc.nbe.get_val(root) {
        NbeVal::Sort(_) | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => true,
        NbeVal::ConstLazy { name, spine, .. } => {
            if spine == EMPTY_SPINE {
                return env.has_ctor(tc.decl_cutoff, name);
            }
            let Some(ctor) = env.get_ctor(tc.decl_cutoff, name) else {
                return false;
            };
            if !env
                .get_ind_meta(tc.decl_cutoff, ctor.indep_ind)
                .is_some_and(|m| !m.structure_eta.eligible)
            {
                return false;
            }
            let mut stack = [ValId(0); 64];
            let mut sp = 0usize;
            let mut budget = 64usize;
            let mut cur_sp = spine;
            while cur_sp != EMPTY_SPINE {
                if budget == 0 || sp >= stack.len() {
                    return false;
                }
                budget -= 1;
                let node = *tc.nbe.get_spine(cur_sp);
                stack[sp] = node.arg;
                sp += 1;
                cur_sp = node.prev;
            }
            while sp > 0 {
                sp -= 1;
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                match *tc.nbe.get_val(stack[sp]) {
                    NbeVal::Sort(_)
                    | NbeVal::LitNatSmall(_)
                    | NbeVal::LitNatBig(_)
                    | NbeVal::LitStr(_) => {}
                    NbeVal::NeutralFVar { fvar, spine: fsp } => {
                        if !tc.local_ctx.get(fvar).is_none_or(|d| d.val.is_none()) {
                            return false;
                        }
                        let mut c = fsp;
                        while c != EMPTY_SPINE {
                            if budget == 0 || sp >= stack.len() {
                                return false;
                            }
                            budget -= 1;
                            let n = *tc.nbe.get_spine(c);
                            stack[sp] = n.arg;
                            sp += 1;
                            c = n.prev;
                        }
                    }
                    NbeVal::ConstLazy {
                        name: cn,
                        spine: csp,
                        ..
                    } => {
                        if csp == EMPTY_SPINE {
                            if !is_irreducible_const(env, tc.decl_cutoff, cn) {
                                return false;
                            }
                        } else {
                            if !is_irreducible_app_head_const(env, tc.decl_cutoff, cn) {
                                return false;
                            }
                            let mut c = csp;
                            while c != EMPTY_SPINE {
                                if budget == 0 || sp >= stack.len() {
                                    return false;
                                }
                                budget -= 1;
                                let n = *tc.nbe.get_spine(c);
                                stack[sp] = n.arg;
                                sp += 1;
                                c = n.prev;
                            }
                        }
                    }
                    NbeVal::Thunk {
                        expr,
                        env: EMPTY_ENV,
                        lsubst: EMPTY_LEVEL_SUBST,
                        ..
                    } => {
                        if !is_ground_value(env, &tc.pool, &tc.local_ctx, tc.decl_cutoff, expr) {
                            return false;
                        }
                    }
                    NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::Thunk { .. } => return false,
                }
            }
            true
        }
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::Thunk { .. } => false,
    }
}

#[inline]
pub(super) fn is_val_truly_cheap(env: &KernelEnv<'_>, tc: &TcState<'_>, root: ValId) -> bool {
    let mut stack = [ValId(0); 32];
    let mut sp = 1usize;
    stack[0] = root;
    let mut budget = 16usize;
    while sp > 0 {
        if budget == 0 {
            return false;
        }
        budget -= 1;
        sp -= 1;
        match *tc.nbe.get_val(stack[sp]) {
            NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Sort(_) => {
            }
            NbeVal::NeutralFVar { spine, .. } | NbeVal::NeutralBVar { spine, .. } => {
                let mut c = spine;
                while c != EMPTY_SPINE {
                    if budget == 0 || sp >= stack.len() {
                        return false;
                    }
                    budget -= 1;
                    let n = *tc.nbe.get_spine(c);
                    stack[sp] = n.arg;
                    sp += 1;
                    c = n.prev;
                }
            }
            NbeVal::ConstLazy { name, spine, .. } => {
                if is_unfoldable_def(env, tc.decl_cutoff, name) {
                    return false;
                }
                let mut c = spine;
                while c != EMPTY_SPINE {
                    if budget == 0 || sp >= stack.len() {
                        return false;
                    }
                    budget -= 1;
                    let n = *tc.nbe.get_spine(c);
                    stack[sp] = n.arg;
                    sp += 1;
                    c = n.prev;
                }
            }
            NbeVal::NeutralProj { pair, .. } => {
                let whnf::NbeSpine { arg: struct_val, prev: spine } = *tc.nbe.get_spine(pair);
                if sp >= stack.len() {
                    return false;
                }
                stack[sp] = struct_val;
                sp += 1;
                let mut c = spine;
                while c != EMPTY_SPINE {
                    if budget == 0 || sp >= stack.len() {
                        return false;
                    }
                    budget -= 1;
                    let n = *tc.nbe.get_spine(c);
                    stack[sp] = n.arg;
                    sp += 1;
                    c = n.prev;
                }
            }
            NbeVal::Thunk {
                expr,
                env: EMPTY_ENV,
                ..
            } => {
                if !is_truly_cheap_expr(&tc.pool, env, tc.decl_cutoff, expr) {
                    return false;
                }
            }
            NbeVal::Thunk { .. }
            | NbeVal::MemoConst { .. }
            | NbeVal::Lam { .. }
            | NbeVal::Pi { .. } => return false,
        }
    }
    true
}

#[inline]
pub(super) fn is_val_cheap_or_ctor_proj(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    root: ValId,
) -> bool {
    if is_val_truly_cheap(env, tc, root) {
        return true;
    }
    let root_val = *tc.nbe.get_val(root);
    match root_val {
        NbeVal::Thunk {
            expr,
            env: EMPTY_ENV,
            ..
        } => is_cheap_or_ctor_proj(
            env,
            &tc.pool,
            tc.decl_cutoff,
            expr,
            &mut tc.scratch.expr_buf,
        ),
        NbeVal::NeutralProj { struct_name, pair, .. }
            if tc.nbe.get_spine(pair).prev == EMPTY_SPINE
                && proj_val_may_reduce_to_struct_ctor(env, tc, struct_name, tc.nbe.get_spine(pair).arg) =>
        {
            let mut inner = tc.nbe.get_spine(pair).arg;
            for _ in 0..4 {
                match *tc.nbe.get_val(inner) {
                    NbeVal::NeutralProj { pair, .. } if tc.nbe.get_spine(pair).prev == EMPTY_SPINE => {
                        inner = tc.nbe.get_spine(pair).arg;
                    }
                    NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => break,
                }
            }
            match *tc.nbe.get_val(inner) {
                NbeVal::ConstLazy { mut spine, .. } => {
                    while spine != EMPTY_SPINE {
                        let node = *tc.nbe.get_spine(spine);
                        if !is_val_truly_cheap(env, tc, node.arg) {
                            return false;
                        }
                        spine = node.prev;
                    }
                    true
                }
                NbeVal::Thunk {
                    expr,
                    env: EMPTY_ENV,
                    ..
                } => {
                    let mark = tc.scratch.expr_buf.len();
                    let res = if unwrap_app_spine_into(&tc.pool, expr, &mut tc.scratch.expr_buf)
                        .is_ok()
                    {
                        let end = tc.scratch.expr_buf.len();
                        tc.scratch.expr_buf[mark..end]
                            .iter()
                            .all(|&a| is_truly_cheap_expr(&tc.pool, env, tc.decl_cutoff, a))
                    } else {
                        false
                    };
                    tc.scratch.expr_buf.truncate(mark);
                    res
                }
                NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => false,
            }
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => false,
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Hash)]
enum PureNatWork {
    Val {
        vid: ValId,
        allow_binder: bool,
    },
    Expr {
        expr: ExprId,
        env: EnvId,
        env_len: u32,
        lam_binders: u32,
        allow_binder: bool,
    },
}

fn def_reaches_rec_ind_val(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    name: NameId,
    did: crate::types::DeclId,
    spine: SpineId,
) -> bool {
    let mut resolve_name = name;
    if env.arena.get_decl_meta(did).body_head == NameId::ANONYMOUS && spine != EMPTY_SPINE {
        if let Decl::Definition {
            val,
            safety: DefinitionSafety::Safe,
            ..
        } = env.arena.get_decl(did)
        {
            let spine_len = whnf::compute_spine_len(tc, spine) as usize;
            if let Some((field_idx, arg_pos)) = extract_proj_bvar_field(&tc.pool, *val, spine_len) {
                let mut cur = spine;
                for _ in 0..arg_pos {
                    cur = tc.nbe.get_spine(cur).prev;
                }
                let inst_val = tc.nbe.get_spine(cur).arg;
                if let Some(inst_name) = unwrap_val_head_const(tc, inst_val) {
                    if let Some(target) = resolve_inst_name_proj_field_head(
                        env,
                        &tc.pool,
                        tc.decl_cutoff,
                        inst_name,
                        field_idx,
                        &mut tc.scratch.expr_buf,
                    ) {
                        resolve_name = target;
                    }
                }
            }
        }
    }
    def_reaches_rec_ind(
        env,
        &tc.pool,
        tc.decl_cutoff,
        resolve_name,
        &mut tc.scratch.expr_buf,
        0,
        0,
    )
}

struct PureNatClosureCtx {
    env: EnvId,
    env_len: u32,
    lam_binders: u32,
}

fn def_reaches_rec_ind_expr_with_env(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    name: NameId,
    did: crate::types::DeclId,
    ctx: PureNatClosureCtx,
    args_range: std::ops::Range<usize>,
) -> bool {
    let mut resolve_name = name;
    if env.arena.get_decl_meta(did).body_head == NameId::ANONYMOUS && !args_range.is_empty() {
        if let Decl::Definition {
            val,
            safety: DefinitionSafety::Safe,
            ..
        } = env.arena.get_decl(did)
        {
            let args_len = args_range.len();
            if let Some((field_idx, arg_pos)) = extract_proj_bvar_field(&tc.pool, *val, args_len) {
                let arg_expr = tc
                    .pool
                    .strip_mdata(tc.scratch.expr_buf[args_range.start + arg_pos]);
                let inst_name = if let Some(ah) = tc.pool.get_expr(arg_expr) {
                    if ah.tag == ExprTag::BVar && ah.a >= ctx.lam_binders {
                        let env_idx = ah.a - ctx.lam_binders;
                        if env_idx < ctx.env_len {
                            unwrap_val_head_const(tc, whnf::env_lookup(tc, ctx.env, env_idx))
                        } else {
                            None
                        }
                    } else {
                        unwrap_spine_head_const(&tc.pool, arg_expr)
                    }
                } else {
                    None
                };
                if let Some(iname) = inst_name {
                    if let Some(target) = resolve_inst_name_proj_field_head(
                        env,
                        &tc.pool,
                        tc.decl_cutoff,
                        iname,
                        field_idx,
                        &mut tc.scratch.expr_buf,
                    ) {
                        resolve_name = target;
                    }
                }
            }
        }
    }
    def_reaches_rec_ind(
        env,
        &tc.pool,
        tc.decl_cutoff,
        resolve_name,
        &mut tc.scratch.expr_buf,
        0,
        0,
    )
}

#[inline]
fn push_pure_nat_work(
    stack: &mut [PureNatWork; 64],
    sp: &mut usize,
    spill: &mut Option<Vec<PureNatWork>>,
    item: PureNatWork,
) {
    if let Some(ref mut v) = spill {
        v.push(item);
    } else if *sp < stack.len() {
        stack[*sp] = item;
        *sp += 1;
    } else {
        let mut v = stack.to_vec();
        v.push(item);
        *spill = Some(v);
    }
}

/// Returns `true` for closed numeric/struct literal values (`LitNat`, `OfNat`, `Nat.pow`/
/// arithmetic, `Int32.minValue`, `BitVec.toNat`, `let`-bindings, non-recursive matches, closure
/// thunks) without unbound variables or recursive function applications (`Nat.rec`/`List.rec`),
/// allowing DAG-shared terms and `Theorem` proof fields.
pub(super) fn is_val_pure_nat_lit(env: &KernelEnv<'_>, tc: &mut TcState<'_>, root: ValId) -> bool {
    match *tc.nbe.get_val(root) {
        NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::Sort(_) => return true,
        NbeVal::Thunk {
            expr,
            env: EMPTY_ENV,
            ..
        } => {
            let clean = tc.pool.strip_mdata(expr);
            let Some(hot) = tc.pool.get_expr(clean) else {
                return false;
            };
            if matches!(hot.tag, ExprTag::LitNat | ExprTag::Sort) {
                return true;
            }
            if matches!(
                hot.tag,
                ExprTag::BVar | ExprTag::Lam | ExprTag::ForallE | ExprTag::LitStr | ExprTag::MData
            ) {
                return false;
            }
        }
        NbeVal::NeutralBVar { .. } | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::LitStr(_) => {
            return false
        }
        NbeVal::NeutralFVar { fvar, .. } => {
            if !tc.local_ctx.get(fvar).is_some_and(|d| d.val.is_some()) {
                return false;
            }
        }
        NbeVal::Thunk { .. }
        | NbeVal::ConstLazy { .. }
        | NbeVal::MemoConst { .. }
        | NbeVal::NeutralProj { .. } => {}
    }

    const MAX_DEF_HOPS: usize = 32;
    let mut stack = [PureNatWork::Val {
        vid: ValId(0),
        allow_binder: false,
    }; 64];
    let mut sp = 1usize;
    stack[0] = PureNatWork::Val {
        vid: root,
        allow_binder: false,
    };
    let mut spill: Option<Vec<PureNatWork>> = None;
    let mut visited_small = [stack[0]; 16];
    let mut visited_small_len = 0usize;
    let mut visited_set: Option<rustc_hash::FxHashSet<PureNatWork>> = None;
    let mut budget = 512usize;
    let mut def_hops = 0usize;

    loop {
        let item = if let Some(ref mut v) = spill {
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

        let norm_item = match item {
            PureNatWork::Val { .. } => item,
            PureNatWork::Expr {
                expr,
                env: t_env,
                env_len,
                lam_binders,
                allow_binder,
            } => PureNatWork::Expr {
                expr: tc.pool.strip_mdata(expr),
                env: t_env,
                env_len,
                lam_binders,
                allow_binder,
            },
        };

        if let Some(ref mut vs) = visited_set {
            if !vs.insert(norm_item) {
                continue;
            }
        } else if visited_small[..visited_small_len].contains(&norm_item) {
            continue;
        } else if visited_small_len < visited_small.len() {
            visited_small[visited_small_len] = norm_item;
            visited_small_len += 1;
        } else {
            let mut vs = rustc_hash::FxHashSet::default();
            vs.reserve(32);
            for &prev in &visited_small {
                vs.insert(prev);
            }
            vs.insert(norm_item);
            visited_set = Some(vs);
        }

        if budget == 0 {
            return false;
        }
        budget -= 1;

        match norm_item {
            PureNatWork::Val { vid, allow_binder } => match *tc.nbe.get_val(vid) {
                NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::Sort(_) => {}
                NbeVal::NeutralBVar { .. } | NbeVal::LitStr(_) => return false,
                NbeVal::Lam {
                    expr: lam_expr, env: l_env, ..
                } => {
                    if !allow_binder {
                        return false;
                    }
                    let Some(body) = whnf::lam_body(&tc.pool, lam_expr) else {
                        return false;
                    };
                    let l_env_len = if l_env == EMPTY_ENV {
                        0
                    } else {
                        whnf::compute_env_len(tc, l_env)
                    };
                    push_pure_nat_work(
                        &mut stack,
                        &mut sp,
                        &mut spill,
                        PureNatWork::Expr {
                            expr: body,
                            env: l_env,
                            env_len: l_env_len,
                            lam_binders: 1,
                            allow_binder: true,
                        },
                    );
                }
                NbeVal::Pi {
                    expr, env: p_env, ..
                } => {
                    if !allow_binder {
                        return false;
                    }
                    let p_env_len = if p_env == EMPTY_ENV {
                        0
                    } else {
                        whnf::compute_env_len(tc, p_env)
                    };
                    push_pure_nat_work(
                        &mut stack,
                        &mut sp,
                        &mut spill,
                        PureNatWork::Expr {
                            expr,
                            env: p_env,
                            env_len: p_env_len,
                            lam_binders: 0,
                            allow_binder: true,
                        },
                    );
                }
                NbeVal::NeutralFVar { fvar, spine } => {
                    let Some(let_expr) = tc.local_ctx.get(fvar).and_then(|d| d.val) else {
                        return false;
                    };
                    push_pure_nat_work(
                        &mut stack,
                        &mut sp,
                        &mut spill,
                        PureNatWork::Expr {
                            expr: let_expr,
                            env: EMPTY_ENV,
                            env_len: 0,
                            lam_binders: 0,
                            allow_binder,
                        },
                    );
                    let mut c = spine;
                    while c != EMPTY_SPINE {
                        let n = *tc.nbe.get_spine(c);
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Val {
                                vid: n.arg,
                                allow_binder: true,
                            },
                        );
                        c = n.prev;
                    }
                }
                NbeVal::NeutralProj { pair, .. } => {
                    let whnf::NbeSpine { arg: struct_val, prev: spine } = *tc.nbe.get_spine(pair);
                    push_pure_nat_work(
                        &mut stack,
                        &mut sp,
                        &mut spill,
                        PureNatWork::Val {
                            vid: struct_val,
                            allow_binder: true,
                        },
                    );
                    let mut c = spine;
                    while c != EMPTY_SPINE {
                        let n = *tc.nbe.get_spine(c);
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Val {
                                vid: n.arg,
                                allow_binder: true,
                            },
                        );
                        c = n.prev;
                    }
                }
                NbeVal::Thunk {
                    expr, env: t_env, ..
                } => {
                    let t_env_len = if t_env == EMPTY_ENV {
                        0
                    } else {
                        whnf::compute_env_len(tc, t_env)
                    };
                    push_pure_nat_work(
                        &mut stack,
                        &mut sp,
                        &mut spill,
                        PureNatWork::Expr {
                            expr,
                            env: t_env,
                            env_len: t_env_len,
                            lam_binders: 0,
                            allow_binder,
                        },
                    );
                }
                NbeVal::ConstLazy { name, spine, .. } | NbeVal::MemoConst { name, spine, .. } => {
                    let is_native_nat = Some(name) == env.well_known.nat_succ
                        || env.well_known.nat_bin_op(name).is_some();
                    if !is_native_nat && !env.has_ctor(tc.decl_cutoff, name) {
                        let Some(did) = env.get_registered(tc.decl_cutoff, name) else {
                            return false;
                        };
                        match env.arena.get_decl(did) {
                            Decl::Inductive(_) | Decl::Axiom { .. } | Decl::Opaque { .. } => {}
                            Decl::Theorem { .. } => {
                                if spine != EMPTY_SPINE {
                                    continue;
                                }
                            }
                            Decl::Recursor(rec) => {
                                if rec.all.iter().any(|&ind| {
                                    env.get_ind_meta(tc.decl_cutoff, ind)
                                        .is_some_and(|m| m.is_rec)
                                }) && !whnf::rec_val_is_non_recursive(tc, rec, spine)
                                {
                                    return false;
                                }
                            }
                            Decl::Definition {
                                val,
                                safety: DefinitionSafety::Safe,
                                ..
                            } => {
                                if def_reaches_rec_ind_val(env, tc, name, did, spine) {
                                    return false;
                                }
                                if spine == EMPTY_SPINE
                                    && env.arena.get_decl_meta(did).lam_arity == 0
                                {
                                    if def_hops >= MAX_DEF_HOPS {
                                        return false;
                                    }
                                    def_hops += 1;
                                    push_pure_nat_work(
                                        &mut stack,
                                        &mut sp,
                                        &mut spill,
                                        PureNatWork::Expr {
                                            expr: *val,
                                            env: EMPTY_ENV,
                                            env_len: 0,
                                            lam_binders: 0,
                                            allow_binder: true,
                                        },
                                    );
                                }
                            }
                            Decl::Definition { .. } | Decl::Quot { .. } | Decl::Constructor(_) => return false,
                        }
                    }
                    let mut c = spine;
                    while c != EMPTY_SPINE {
                        let n = *tc.nbe.get_spine(c);
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Val {
                                vid: n.arg,
                                allow_binder: true,
                            },
                        );
                        c = n.prev;
                    }
                }
            },
            PureNatWork::Expr {
                expr: clean,
                env: t_env,
                env_len,
                lam_binders,
                allow_binder,
            } => {
                let Some(hot) = tc.pool.get_expr(clean) else {
                    return false;
                };
                match hot.tag {
                    ExprTag::LitNat | ExprTag::Sort => {}
                    ExprTag::LitStr | ExprTag::MData => return false,
                    ExprTag::BVar => {
                        let idx = hot.a;
                        if idx < lam_binders {
                            continue;
                        }
                        let env_idx = idx - lam_binders;
                        if env_idx < env_len {
                            let val = whnf::env_lookup(tc, t_env, env_idx);
                            push_pure_nat_work(
                                &mut stack,
                                &mut sp,
                                &mut spill,
                                PureNatWork::Val {
                                    vid: val,
                                    allow_binder,
                                },
                            );
                        } else {
                            return false;
                        }
                    }
                    ExprTag::FVar => {
                        let Some(let_expr) = tc.local_ctx.get(FVarId(hot.a)).and_then(|d| d.val)
                        else {
                            return false;
                        };
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Expr {
                                expr: let_expr,
                                env: EMPTY_ENV,
                                env_len: 0,
                                lam_binders: 0,
                                allow_binder,
                            },
                        );
                    }
                    ExprTag::LetE => {
                        let val_id = ExprId(hot.b);
                        let body_id = ExprId(hot.c);
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Expr {
                                expr: body_id,
                                env: t_env,
                                env_len,
                                lam_binders: lam_binders + 1,
                                allow_binder,
                            },
                        );
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Expr {
                                expr: val_id,
                                env: t_env,
                                env_len,
                                lam_binders,
                                allow_binder: true,
                            },
                        );
                    }
                    ExprTag::Lam => {
                        if !allow_binder {
                            return false;
                        }
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Expr {
                                expr: ExprId(hot.b),
                                env: t_env,
                                env_len,
                                lam_binders: lam_binders + 1,
                                allow_binder: true,
                            },
                        );
                    }
                    ExprTag::ForallE => {
                        if !allow_binder {
                            return false;
                        }
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Expr {
                                expr: ExprId(hot.b),
                                env: t_env,
                                env_len,
                                lam_binders: lam_binders + 1,
                                allow_binder: true,
                            },
                        );
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Expr {
                                expr: ExprId(hot.a),
                                env: t_env,
                                env_len,
                                lam_binders,
                                allow_binder: true,
                            },
                        );
                    }
                    ExprTag::Proj => {
                        push_pure_nat_work(
                            &mut stack,
                            &mut sp,
                            &mut spill,
                            PureNatWork::Expr {
                                expr: ExprId(hot.c),
                                env: t_env,
                                env_len,
                                lam_binders,
                                allow_binder: true,
                            },
                        );
                    }
                    ExprTag::Const => {
                        let cname = NameId(hot.a);
                        if env.has_ctor(tc.decl_cutoff, cname)
                            || Some(cname) == env.well_known.nat_succ
                            || env.well_known.nat_bin_op(cname).is_some()
                        {
                            continue;
                        }
                        let Some(did) = env.get_registered(tc.decl_cutoff, cname) else {
                            return false;
                        };
                        match env.arena.get_decl(did) {
                            Decl::Inductive(_)
                            | Decl::Axiom { .. }
                            | Decl::Theorem { .. }
                            | Decl::Opaque { .. } => {}
                            Decl::Recursor(rec) => {
                                if rec.all.iter().any(|&ind| {
                                    env.get_ind_meta(tc.decl_cutoff, ind)
                                        .is_some_and(|m| m.is_rec)
                                }) {
                                    return false;
                                }
                            }
                            Decl::Definition {
                                val,
                                safety: DefinitionSafety::Safe,
                                ..
                            } => {
                                if def_reaches_rec_ind(
                                    env,
                                    &tc.pool,
                                    tc.decl_cutoff,
                                    cname,
                                    &mut tc.scratch.expr_buf,
                                    0,
                                    0,
                                ) {
                                    return false;
                                }
                                if env.arena.get_decl_meta(did).lam_arity == 0 {
                                    if def_hops >= MAX_DEF_HOPS {
                                        return false;
                                    }
                                    def_hops += 1;
                                    push_pure_nat_work(
                                        &mut stack,
                                        &mut sp,
                                        &mut spill,
                                        PureNatWork::Expr {
                                            expr: *val,
                                            env: EMPTY_ENV,
                                            env_len: 0,
                                            lam_binders: 0,
                                            allow_binder: true,
                                        },
                                    );
                                }
                            }
                            Decl::Definition { .. } | Decl::Quot { .. } | Decl::Constructor(_) => return false,
                        }
                    }
                    ExprTag::App => {
                        let mark = tc.scratch.expr_buf.len();
                        let Ok(head) =
                            unwrap_app_spine_into(&tc.pool, clean, &mut tc.scratch.expr_buf)
                        else {
                            tc.scratch.expr_buf.truncate(mark);
                            return false;
                        };
                        let end = tc.scratch.expr_buf.len();
                        let head_clean = tc.pool.strip_mdata(head);
                        let Some(hh) = tc.pool.get_expr(head_clean) else {
                            tc.scratch.expr_buf.truncate(mark);
                            return false;
                        };
                        match hh.tag {
                            ExprTag::Const => {
                                let cname = NameId(hh.a);
                                let is_native_nat = Some(cname) == env.well_known.nat_succ
                                    || env.well_known.nat_bin_op(cname).is_some();
                                if !is_native_nat && !env.has_ctor(tc.decl_cutoff, cname) {
                                    let Some(did) = env.get_registered(tc.decl_cutoff, cname)
                                    else {
                                        tc.scratch.expr_buf.truncate(mark);
                                        return false;
                                    };
                                    match env.arena.get_decl(did) {
                                        Decl::Inductive(_)
                                        | Decl::Axiom { .. }
                                        | Decl::Opaque { .. } => {}
                                        Decl::Theorem { .. } => {
                                            tc.scratch.expr_buf.truncate(mark);
                                            continue;
                                        }
                                        Decl::Recursor(rec) => {
                                            if rec.all.iter().any(|&ind| {
                                                env.get_ind_meta(tc.decl_cutoff, ind)
                                                    .is_some_and(|m| m.is_rec)
                                            }) && !whnf::rec_expr_is_non_recursive(
                                                &tc.pool,
                                                rec,
                                                &tc.scratch.expr_buf[mark..end],
                                            ) {
                                                tc.scratch.expr_buf.truncate(mark);
                                                return false;
                                            }
                                        }
                                        Decl::Definition {
                                            safety: DefinitionSafety::Safe,
                                            ..
                                        } => {
                                            if def_reaches_rec_ind_expr_with_env(
                                                env,
                                                tc,
                                                cname,
                                                did,
                                                PureNatClosureCtx {
                                                    env: t_env,
                                                    env_len,
                                                    lam_binders,
                                                },
                                                mark..end,
                                            ) {
                                                tc.scratch.expr_buf.truncate(mark);
                                                return false;
                                            }
                                        }
                                        Decl::Definition { .. } | Decl::Quot { .. } | Decl::Constructor(_) => {
                                            tc.scratch.expr_buf.truncate(mark);
                                            return false;
                                        }
                                    }
                                }
                            }
                            ExprTag::BVar => {
                                let idx = hh.a;
                                if idx >= lam_binders {
                                    let env_idx = idx - lam_binders;
                                    if env_idx >= env_len {
                                        tc.scratch.expr_buf.truncate(mark);
                                        return false;
                                    }
                                    let hv = whnf::env_lookup(tc, t_env, env_idx);
                                    push_pure_nat_work(
                                        &mut stack,
                                        &mut sp,
                                        &mut spill,
                                        PureNatWork::Val {
                                            vid: hv,
                                            allow_binder: true,
                                        },
                                    );
                                }
                            }
                            ExprTag::Lam
                            | ExprTag::LetE
                            | ExprTag::FVar
                            | ExprTag::Proj
                            | ExprTag::App => {
                                push_pure_nat_work(
                                    &mut stack,
                                    &mut sp,
                                    &mut spill,
                                    PureNatWork::Expr {
                                        expr: head_clean,
                                        env: t_env,
                                        env_len,
                                        lam_binders,
                                        allow_binder: true,
                                    },
                                );
                            }
                            ExprTag::Sort | ExprTag::ForallE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::MData => {
                                tc.scratch.expr_buf.truncate(mark);
                                return false;
                            }
                        }
                        for i in (mark..end).rev() {
                            let a = tc.scratch.expr_buf[i];
                            push_pure_nat_work(
                                &mut stack,
                                &mut sp,
                                &mut spill,
                                PureNatWork::Expr {
                                    expr: a,
                                    env: t_env,
                                    env_len,
                                    lam_binders,
                                    allow_binder: true,
                                },
                            );
                        }
                        tc.scratch.expr_buf.truncate(mark);
                    }
                }
            }
        }
    }
    true
}

/// Cheapness weight for comparing `(a1, a2)` pairs in Constructor / Neutral spines (Defense #5).
pub(super) fn expr_cheapness(
    pool: &ExprPool<'_>,
    env: &KernelEnv<'_>,
    cutoff: u32,
    e: ExprId,
) -> u8 {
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

#[inline]
pub(super) fn val_cheapness(tc: &TcState<'_>, env: &KernelEnv<'_>, v: ValId) -> u8 {
    match *tc.nbe.get_val(v) {
        NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Sort(_) => 1,
        NbeVal::NeutralFVar { spine, .. } | NbeVal::NeutralBVar { spine, .. } => {
            if spine == EMPTY_SPINE {
                1
            } else {
                3
            }
        }
        NbeVal::ConstLazy { name, spine, .. } => {
            if spine == EMPTY_SPINE {
                if is_unfoldable_def(env, tc.decl_cutoff, name) {
                    5
                } else {
                    1
                }
            } else if env.has_ctor(tc.decl_cutoff, name) {
                3
            } else {
                5
            }
        }
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::NeutralProj { .. } => 4,
        NbeVal::Thunk { expr, .. } => expr_cheapness(&tc.pool, env, tc.decl_cutoff, expr),
        NbeVal::MemoConst { .. } => 5,
    }
}

#[inline(always)]
pub(super) fn val_pair_cheap_weight(
    tc: &TcState<'_>,
    env: &KernelEnv<'_>,
    v1: ValId,
    v2: ValId,
) -> u8 {
    let w1 = val_cheapness(tc, env, v1);
    let w2 = val_cheapness(tc, env, v2);
    if w1 == 1 && w2 == 1 {
        1
    } else if w1 == 1 || w2 == 1 {
        2
    } else {
        w1.max(w2)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_val_pairs_with_prefix_cheap_first_into(
    tc: &mut TcState<'_>,
    env: &KernelEnv<'_>,
    prefix: Option<(ValId, ValId)>,
    a1_start: usize,
    a1_end: usize,
    a2_start: usize,
    a2_end: usize,
) -> PairSliceRef {
    let n = a1_end - a1_start;
    debug_assert_eq!(n, a2_end - a2_start);
    let total = n + usize::from(prefix.is_some());
    if total == 0 {
        return EMPTY_PAIR_SLICE;
    }
    if total == 1 && prefix.is_none() {
        let v1 = tc.scratch.val_buf[a1_start];
        let v2 = tc.scratch.val_buf[a2_start];
        if v1 == v2 {
            return EMPTY_PAIR_SLICE;
        }
        let start = u32::try_from(tc.scratch.defeq_val_pair_buf.len())
            .expect("defeq_val_pair_buf overflow");
        tc.scratch.defeq_val_pair_buf.push((v1, v2));
        return PairSliceRef { start, len: 1 };
    }

    let get_pair = |buf: &[ValId], idx: usize| -> (ValId, ValId) {
        if let Some(p) = prefix {
            if idx == 0 {
                p
            } else {
                (buf[a1_start + idx - 1], buf[a2_start + idx - 1])
            }
        } else {
            (buf[a1_start + idx], buf[a2_start + idx])
        }
    };

    if total <= 64 {
        let mut weighted = [(0u8, 0usize); 64];
        let mut w_len = 0usize;
        for idx in 0..total {
            let (v1, v2) = get_pair(&tc.scratch.val_buf, idx);
            if v1 == v2 {
                continue;
            }
            let w = val_pair_cheap_weight(tc, env, v1, v2);
            weighted[w_len] = (w, idx);
            w_len += 1;
        }
        if w_len == 0 {
            return EMPTY_PAIR_SLICE;
        }
        weighted[..w_len].sort_unstable_by_key(|&(w, i)| (w, i));
        let start = u32::try_from(tc.scratch.defeq_val_pair_buf.len())
            .expect("defeq_val_pair_buf overflow");
        for &(_, idx) in &weighted[..w_len] {
            let pair = get_pair(&tc.scratch.val_buf, idx);
            tc.scratch.defeq_val_pair_buf.push(pair);
        }
        PairSliceRef {
            start,
            len: w_len as u32,
        }
    } else {
        let mut weighted = Vec::with_capacity(total);
        for idx in 0..total {
            let (v1, v2) = get_pair(&tc.scratch.val_buf, idx);
            if v1 == v2 {
                continue;
            }
            let w = val_pair_cheap_weight(tc, env, v1, v2);
            weighted.push((w, idx));
        }
        if weighted.is_empty() {
            return EMPTY_PAIR_SLICE;
        }
        weighted.sort_unstable_by_key(|&(w, i)| (w, i));
        let start = u32::try_from(tc.scratch.defeq_val_pair_buf.len())
            .expect("defeq_val_pair_buf overflow");
        let len = u32::try_from(weighted.len()).expect("PairSliceRef length overflow");
        for (_, idx) in weighted {
            let pair = get_pair(&tc.scratch.val_buf, idx);
            tc.scratch.defeq_val_pair_buf.push(pair);
        }
        PairSliceRef { start, len }
    }
}

pub(super) fn build_val_interleaved_pairs_cheap_first_into(
    tc: &mut TcState<'_>,
    env: &KernelEnv<'_>,
    first_fixed: Option<(ValId, ValId)>,
    inter_start: usize,
    inter_end: usize,
) -> PairSliceRef {
    debug_assert_eq!((inter_end - inter_start) % 2, 0);
    let n_rest = (inter_end - inter_start) / 2;
    if first_fixed.is_none() && n_rest == 0 {
        return EMPTY_PAIR_SLICE;
    }
    let start =
        u32::try_from(tc.scratch.defeq_val_pair_buf.len()).expect("defeq_val_pair_buf overflow");
    if let Some(p) = first_fixed {
        tc.scratch.defeq_val_pair_buf.push(p);
    }
    if n_rest == 1 {
        let v1 = tc.scratch.val_buf[inter_start];
        let v2 = tc.scratch.val_buf[inter_start + 1];
        if v1 != v2 {
            tc.scratch.defeq_val_pair_buf.push((v1, v2));
        }
    } else if n_rest <= 64 {
        let mut weighted = [(0u8, 0usize); 64];
        let mut w_len = 0usize;
        for idx in 0..n_rest {
            let v1 = tc.scratch.val_buf[inter_start + idx * 2];
            let v2 = tc.scratch.val_buf[inter_start + idx * 2 + 1];
            if v1 == v2 {
                continue;
            }
            weighted[w_len] = (val_pair_cheap_weight(tc, env, v1, v2), idx);
            w_len += 1;
        }
        weighted[..w_len].sort_unstable_by_key(|&(w, i)| (w, i));
        for &(_, idx) in &weighted[..w_len] {
            let v1 = tc.scratch.val_buf[inter_start + idx * 2];
            let v2 = tc.scratch.val_buf[inter_start + idx * 2 + 1];
            tc.scratch.defeq_val_pair_buf.push((v1, v2));
        }
    } else {
        let mut weighted = Vec::with_capacity(n_rest);
        for idx in 0..n_rest {
            let v1 = tc.scratch.val_buf[inter_start + idx * 2];
            let v2 = tc.scratch.val_buf[inter_start + idx * 2 + 1];
            if v1 == v2 {
                continue;
            }
            weighted.push((val_pair_cheap_weight(tc, env, v1, v2), idx));
        }
        weighted.sort_unstable_by_key(|&(w, i)| (w, i));
        for (_, idx) in weighted {
            let v1 = tc.scratch.val_buf[inter_start + idx * 2];
            let v2 = tc.scratch.val_buf[inter_start + idx * 2 + 1];
            tc.scratch.defeq_val_pair_buf.push((v1, v2));
        }
    }
    let len = u32::try_from(tc.scratch.defeq_val_pair_buf.len() - start as usize)
        .expect("PairSliceRef length overflow");
    if len == 0 {
        EMPTY_PAIR_SLICE
    } else {
        PairSliceRef { start, len }
    }
}

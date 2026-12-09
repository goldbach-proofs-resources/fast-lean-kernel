use super::*;

#[inline]
pub(super) fn level_allowed_no_alloc(
    pool: &ExprPool<'_>,
    mut root: LevelId,
    allowed_params: &[NameId],
) -> bool {
    let mut stack = [LevelId::ZERO; 32];
    let mut sp = 0usize;
    loop {
        let Some(node) = pool.get_level(root) else {
            return false;
        };
        match node {
            LevelNode::Zero => {}
            LevelNode::Succ(inner) => {
                root = inner;
                continue;
            }
            LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                if sp >= stack.len() {
                    return false;
                }
                stack[sp] = b;
                sp += 1;
                root = a;
                continue;
            }
            LevelNode::Param(p) => {
                if !allowed_params.contains(&p) {
                    return false;
                }
            }
        }
        if sp == 0 {
            return true;
        }
        sp -= 1;
        root = stack[sp];
    }
}

/// Conservative O(1) check that an expression binder domain is manifestly well-formed in `Sort(_)`
/// without calling `infer_type_only` or `readback_val` (preserves Defense #2 `#14807`).
#[inline]
pub(super) fn domain_expr_trivially_sort_checked(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    dom_expr: ExprId,
) -> bool {
    let mut cur = tc.pool.strip_mdata(dom_expr);
    for _ in 0..16 {
        let Some(hot) = tc.pool.get_expr(cur) else {
            return false;
        };
        if hot.loose_bvar_range != 0 || (hot.flags & expr_flags::HAS_FVAR) != 0 {
            return false;
        }
        match hot.tag {
            ExprTag::Sort => {
                let lvl = LevelId(hot.a);
                if (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                    return tc.pool.get_level(lvl).is_some();
                }
                return level_allowed_no_alloc(&tc.pool, lvl, &tc.allowed_level_params);
            }
            ExprTag::Const => {
                if hot.c != 0 || (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0 {
                    return false;
                }
                return env
                    .get_ind_meta(tc.decl_cutoff, NameId(hot.a))
                    .is_some_and(|m| {
                        m.level_params.is_empty() && m.num_params == 0 && m.num_indices == 0
                    });
            }
            ExprTag::ForallE => {
                let Some(dhot) = tc.pool.get_expr(tc.pool.strip_mdata(ExprId(hot.a))) else {
                    return false;
                };
                if dhot.loose_bvar_range != 0 || (dhot.flags & expr_flags::HAS_FVAR) != 0 {
                    return false;
                }
                let dom_ok = match dhot.tag {
                    ExprTag::Sort => {
                        let lvl = LevelId(dhot.a);
                        if (dhot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                            tc.pool.get_level(lvl).is_some()
                        } else {
                            level_allowed_no_alloc(&tc.pool, lvl, &tc.allowed_level_params)
                        }
                    }
                    ExprTag::Const => {
                        dhot.c == 0
                            && (dhot.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                            && env
                                .get_ind_meta(tc.decl_cutoff, NameId(dhot.a))
                                .is_some_and(|m| {
                                    m.level_params.is_empty()
                                        && m.num_params == 0
                                        && m.num_indices == 0
                                })
                    }
                    ExprTag::BVar | ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => false,
                };
                if !dom_ok {
                    return false;
                }
                cur = tc.pool.strip_mdata(ExprId(hot.b));
            }
            ExprTag::BVar | ExprTag::App | ExprTag::Lam | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => return false,
        }
    }
    false
}

/// O(1) non-Prop check for a constant head `name.{levels}` applied to `spine_len` arguments.
#[inline]
pub(super) fn decl_const_known_non_prop(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    name: NameId,
    levels: LevelSliceId,
    spine_len: u32,
) -> bool {
    if let Some(ctor) = env.get_ctor(tc.decl_cutoff, name) {
        let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, ctor.indep_ind) else {
            return false;
        };
        if levels.len(&tc.scratch.nbe_levels) != ctor.level_params.len() {
            return false;
        }
        if spine_len > ctor.num_params + ctor.num_fields {
            return false;
        }
        let res_l = env.resolve_persisted_level(&mut tc.pool.levels, ind_meta.result_level);
        if whnf::level_is_always_nonzero(&tc.pool, res_l) {
            return true;
        }
        if ind_meta.level_params.is_empty() {
            return !tc.pool.levels.is_zero(res_l);
        }
        let lp = tc
            .scratch
            .nbe_levels
            .intern_names_as_levels(&ind_meta.level_params);
        let lsubst = tc.scratch.nbe_levels.intern_subst(lp, levels);
        let inst_l = whnf::subst_level_with_id(&mut tc.pool, &tc.scratch.nbe_levels, res_l, lsubst);
        return !tc.pool.levels.is_zero(inst_l);
    }
    if let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, name) {
        return levels.len(&tc.scratch.nbe_levels) == ind_meta.level_params.len()
            && spine_len <= ind_meta.num_params + ind_meta.num_indices;
    }
    let Some(did) = env.get_registered(tc.decl_cutoff, name) else {
        return false;
    };
    let decl_lparams: &[NameId] = match env.arena.get_decl(did) {
        Decl::Definition { level_params, .. }
        | Decl::Axiom { level_params, .. }
        | Decl::Opaque { level_params, .. }
        | Decl::Theorem { level_params, .. } => level_params.as_ref(),
        Decl::Recursor(rec) => rec.level_params.as_ref(),
        Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) => return false,
    };
    if levels.len(&tc.scratch.nbe_levels) != decl_lparams.len() {
        return false;
    }
    match whnf::get_or_analyze_decl_prop_info(env, tc, did) {
        whnf::DeclPropInfo::AlwaysNonProp { max_arity } => spine_len <= max_arity as u32,
        whnf::DeclPropInfo::NonPropIfLevelNonZero {
            max_arity,
            level_expr,
        } => {
            if spine_len > max_arity as u32 {
                return false;
            }
            if decl_lparams.is_empty() {
                return !tc.pool.levels.is_zero(level_expr);
            }
            let lp = tc.scratch.nbe_levels.intern_names_as_levels(decl_lparams);
            let lsubst = tc.scratch.nbe_levels.intern_subst(lp, levels);
            let inst_l =
                whnf::subst_level_with_id(&mut tc.pool, &tc.scratch.nbe_levels, level_expr, lsubst);
            !tc.pool.levels.is_zero(inst_l)
        }
        whnf::DeclPropInfo::Uncomputed | whnf::DeclPropInfo::Unknown | whnf::DeclPropInfo::AlwaysPropInd { .. } => false,
    }
}

/// Conservative O(1) non-Prop bypass (Defense #2): returns `true` ONLY when `val` is guaranteed
/// to have a non-Prop, non-stuck sort (zero `readback_val`, zero `infer_type`).
#[inline]
pub(super) fn try_val_known_non_prop(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    val: ValId,
) -> bool {
    match *tc.nbe.get_val(val) {
        NbeVal::Sort(_) => true,
        NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) => env
            .well_known
            .nat
            .and_then(|n| env.get_ind_meta(tc.decl_cutoff, n))
            .is_some_and(|m| {
                let rl = env.resolve_persisted_level(&mut tc.pool.levels, m.result_level);
                !tc.pool.levels.is_zero(rl)
            }),
        NbeVal::LitStr(_) => env
            .well_known
            .string
            .and_then(|n| env.get_ind_meta(tc.decl_cutoff, n))
            .is_some_and(|m| {
                let rl = env.resolve_persisted_level(&mut tc.pool.levels, m.result_level);
                !tc.pool.levels.is_zero(rl)
            }),
        NbeVal::ConstLazy {
            name,
            levels,
            spine,
        } => {
            let spine_len = whnf::compute_spine_len(tc, spine);
            decl_const_known_non_prop(env, tc, name, levels, spine_len)
        }
        NbeVal::Lam { expr, lsubst, .. } => {
            let mut cur = tc.pool.strip_mdata(expr);
            while let Some(hot) = tc.pool.get_expr(cur) {
                if hot.tag == ExprTag::Lam {
                    // Defense #2 (#14807): never bypass `ensure_sort` on non-trivial domains.
                    if !domain_expr_trivially_sort_checked(env, tc, ExprId(hot.a)) {
                        return false;
                    }
                    cur = tc.pool.strip_mdata(ExprId(hot.b));
                } else {
                    break;
                }
            }
            let Some(bhot) = tc.pool.get_expr(cur) else {
                return false;
            };
            match bhot.tag {
                ExprTag::Sort => {
                    let lvl = LevelId(bhot.a);
                    if (bhot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                        tc.pool.get_level(lvl).is_some()
                    } else if lsubst.is_empty() {
                        level_allowed_no_alloc(&tc.pool, lvl, &tc.allowed_level_params)
                    } else {
                        let inst = whnf::subst_level_with_id(
                            &mut tc.pool,
                            &tc.scratch.nbe_levels,
                            lvl,
                            lsubst,
                        );
                        level_allowed_no_alloc(&tc.pool, inst, &tc.allowed_level_params)
                    }
                }
                ExprTag::ForallE => domain_expr_trivially_sort_checked(env, tc, cur),
                ExprTag::LitNat => env
                    .well_known
                    .nat
                    .and_then(|n| env.get_ind_meta(tc.decl_cutoff, n))
                    .is_some_and(|m| {
                        let rl = env.resolve_persisted_level(&mut tc.pool.levels, m.result_level);
                        !tc.pool.levels.is_zero(rl)
                    }),
                ExprTag::LitStr => env
                    .well_known
                    .string
                    .and_then(|n| env.get_ind_meta(tc.decl_cutoff, n))
                    .is_some_and(|m| {
                        let rl = env.resolve_persisted_level(&mut tc.pool.levels, m.result_level);
                        !tc.pool.levels.is_zero(rl)
                    }),
                ExprTag::Const | ExprTag::App => {
                    let mut head = cur;
                    let mut app_args = 0u32;
                    while let Some(hh) = tc.pool.get_expr(head) {
                        if hh.tag == ExprTag::App {
                            app_args += 1;
                            head = tc.pool.strip_mdata(ExprId(hh.a));
                        } else {
                            break;
                        }
                    }
                    let Some(hhot) = tc.pool.get_expr(head) else {
                        return false;
                    };
                    if hhot.tag != ExprTag::Const {
                        return false;
                    }
                    let cname = NameId(hhot.a);
                    let raw_ls_len = hhot.c as usize;
                    let const_ls = if raw_ls_len == 0 {
                        whnf::EMPTY_LEVEL_SLICE
                    } else if lsubst.is_empty() || (hhot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                        let Some(raw_ls) = tc.pool.get_const_levels(head) else {
                            return false;
                        };
                        tc.scratch.nbe_levels.intern_levels(raw_ls)
                    } else if raw_ls_len <= 16 {
                        let mut raw_arr = [LevelId::ZERO; 16];
                        {
                            let Some(raw_ls) = tc.pool.get_const_levels(head) else {
                                return false;
                            };
                            raw_arr[..raw_ls_len].copy_from_slice(raw_ls);
                        }
                        let mut inst_arr = [LevelId::ZERO; 16];
                        for i in 0..raw_ls_len {
                            inst_arr[i] = whnf::subst_level_with_id(
                                &mut tc.pool,
                                &tc.scratch.nbe_levels,
                                raw_arr[i],
                                lsubst,
                            );
                        }
                        tc.scratch.nbe_levels.intern_levels(&inst_arr[..raw_ls_len])
                    } else {
                        return false;
                    };
                    decl_const_known_non_prop(env, tc, cname, const_ls, app_args)
                }
                ExprTag::BVar | ExprTag::Lam | ExprTag::LetE | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => false,
            }
        }
        NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::Thunk { .. } => false,
    }
}

/// Value-level type peeling for `ConstLazy` applications known to return a `Prop` inductive
/// (`AlwaysPropInd` or `Prop` `Constructor`): computes the instantiated type directly as a `ValId`
/// without reading back ANY unused arguments (e.g., proof trees `h1, h2` in `Eq.trans`).
#[inline]
pub(super) fn try_const_known_prop_type_val(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    name: NameId,
    levels: LevelSliceId,
    spine: SpineId,
) -> Result<Option<ValId>, KernelError> {
    let spine_len = whnf::compute_spine_len(tc, spine);
    let (decl_ty, decl_lparams): (ExprId, &[NameId]) =
        if let Some(ctor) = env.get_ctor(tc.decl_cutoff, name) {
            let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, ctor.indep_ind) else {
                return Ok(None);
            };
            let res_l = env.resolve_persisted_level(&mut tc.pool.levels, ind_meta.result_level);
            if !tc.pool.levels.is_zero(res_l)
                || levels.len(&tc.scratch.nbe_levels) != ctor.level_params.len()
                || spine_len > ctor.num_params + ctor.num_fields
            {
                return Ok(None);
            }
            (ctor.ty, ctor.level_params.as_ref())
        } else {
            let Some(did) = env.get_registered(tc.decl_cutoff, name) else {
                return Ok(None);
            };
            let whnf::DeclPropInfo::AlwaysPropInd { max_arity } =
                whnf::get_or_analyze_decl_prop_info(env, tc, did)
            else {
                return Ok(None);
            };
            if spine_len > max_arity as u32 {
                return Ok(None);
            }
            let (ty, lps): (ExprId, &[NameId]) = match env.arena.get_decl(did) {
                Decl::Definition {
                    ty, level_params, ..
                }
                | Decl::Axiom {
                    ty, level_params, ..
                }
                | Decl::Opaque {
                    ty, level_params, ..
                }
                | Decl::Theorem {
                    ty, level_params, ..
                } => (*ty, level_params.as_ref()),
                Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => return Ok(None),
            };
            if levels.len(&tc.scratch.nbe_levels) != lps.len() {
                return Ok(None);
            }
            (ty, lps)
        };

    let mut cur_ty = tc.pool.strip_mdata(decl_ty);
    for _ in 0..spine_len {
        let Some(hot) = tc.pool.get_expr(cur_ty) else {
            return Ok(None);
        };
        if hot.tag != ExprTag::ForallE {
            return Ok(None);
        }
        cur_ty = tc.pool.strip_mdata(ExprId(hot.b));
    }
    let Some(ret_hot) = tc.pool.get_expr(cur_ty) else {
        return Ok(None);
    };
    let (args_env, env_len) = if ret_hot.loose_bvar_range == 0 || spine_len == 0 {
        (EMPTY_ENV, 0u32)
    } else {
        let mut env_acc = EMPTY_ENV;
        let mut len_acc = 0u32;
        let mut cur_sp = spine;
        while cur_sp != EMPTY_SPINE {
            let sp_node = *tc.nbe.get_spine(cur_sp);
            len_acc += 1;
            env_acc = whnf::intern_env(tc, sp_node.arg, env_acc, len_acc);
            cur_sp = sp_node.prev;
        }
        (env_acc, len_acc)
    };
    let lsubst = if !decl_lparams.is_empty() && (ret_hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0 {
        let lp = tc.scratch.nbe_levels.intern_names_as_levels(decl_lparams);
        tc.scratch.nbe_levels.intern_subst(lp, levels)
    } else {
        EMPTY_LEVEL_SUBST
    };
    Ok(Some(whnf::intern_thunk_with_env(
        env, tc, cur_ty, args_env, env_len, lsubst,
    )?))
}

/// Peels a `ForallE` telescope in `NbeVal` along `spine`, evaluating non-`ForallE` type aliases
/// lazily via `eval_val_to_whnf(DeltaMode::Full)` without ever reading back any argument in `spine`.
pub(super) fn peel_pi_spine_val<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    head_ty: ExprId,
    head_env: EnvId,
    head_env_len: u32,
    head_lsubst: LevelSubstId,
    mut spine: SpineId,
) -> Result<Option<ValId>, KernelError> {
    let mut cur_ty = head_ty;
    let mut cur_env = head_env;
    let mut cur_env_len = head_env_len;
    let mut cur_lsubst = head_lsubst;

    while spine != EMPTY_SPINE {
        let sp_node = *tc.nbe.get_spine(spine);
        spine = sp_node.prev;

        cur_ty = tc.pool.strip_mdata(cur_ty);
        let Some(mut hot) = tc.pool.get_expr(cur_ty) else {
            return Ok(None);
        };
        if hot.tag != ExprTag::ForallE {
            let ty_thunk =
                whnf::intern_thunk_with_env(env, tc, cur_ty, cur_env, cur_env_len, cur_lsubst)?;
            let ty_w = whnf::eval_val_to_whnf(env, tc, ty_thunk, DeltaMode::Full, None, None)?;
            match *tc.nbe.get_val(ty_w) {
                NbeVal::Pi {
                    expr,
                    env: pe,
                    lsubst: pl,
                } => {
                    cur_ty = tc.pool.strip_mdata(expr);
                    cur_env = pe;
                    cur_env_len = whnf::compute_env_len(tc, pe);
                    cur_lsubst = pl;
                    let Some(ph) = tc.pool.get_expr(cur_ty) else {
                        return Ok(None);
                    };
                    if ph.tag != ExprTag::ForallE {
                        return Ok(None);
                    }
                    hot = ph;
                }
                NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => return Ok(None),
            }
        }
        let body = ExprId(hot.b);
        let body_closed = tc
            .pool
            .get_expr(body)
            .is_some_and(|h| h.loose_bvar_range == 0);
        if body_closed {
            cur_env = EMPTY_ENV;
            cur_env_len = 0;
        } else {
            cur_env_len += 1;
            cur_env = whnf::intern_env(tc, sp_node.arg, cur_env, cur_env_len);
        }
        cur_ty = body;
    }

    Ok(Some(whnf::intern_thunk_with_env(
        env,
        tc,
        cur_ty,
        cur_env,
        cur_env_len,
        cur_lsubst,
    )?))
}

/// Pure value-level unchecked type inference (`infer_only`) for `ConstLazy`, `NeutralFVar`,
/// and `NeutralProj` — computes the result type as a `ValId` without reading back any spine
/// arguments or captured closures.
pub(super) fn infer_val_type_fast<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    depth: u8,
) -> Result<Option<ValId>, KernelError> {
    if depth >= 8 {
        return Ok(None);
    }
    match *tc.nbe.get_val(val) {
        NbeVal::ConstLazy {
            name,
            levels,
            spine,
        } => {
            let Some(did) = env.get_registered(tc.decl_cutoff, name) else {
                return Ok(None);
            };
            let (decl_ty, decl_lparams): (ExprId, &[NameId]) = match env.arena.get_decl(did) {
                Decl::Definition {
                    ty, level_params, ..
                }
                | Decl::Axiom {
                    ty, level_params, ..
                }
                | Decl::Opaque {
                    ty, level_params, ..
                }
                | Decl::Theorem {
                    ty, level_params, ..
                }
                | Decl::Quot {
                    ty, level_params, ..
                } => (*ty, level_params.as_ref()),
                Decl::Inductive(ind) => (ind.ty, ind.level_params.as_ref()),
                Decl::Constructor(ctor) => (ctor.ty, ctor.level_params.as_ref()),
                Decl::Recursor(rec) => (rec.ty, rec.level_params.as_ref()),
            };
            if levels.len(&tc.scratch.nbe_levels) != decl_lparams.len() {
                return Ok(None);
            }
            let lsubst = if !decl_lparams.is_empty()
                && tc
                    .pool
                    .get_expr(decl_ty)
                    .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0)
            {
                let lp = tc.scratch.nbe_levels.intern_names_as_levels(decl_lparams);
                tc.scratch.nbe_levels.intern_subst(lp, levels)
            } else {
                EMPTY_LEVEL_SUBST
            };
            peel_pi_spine_val(env, tc, decl_ty, EMPTY_ENV, 0, lsubst, spine)
        }
        NbeVal::NeutralFVar { fvar, spine } => {
            let Some(decl) = tc.local_ctx.get(fvar) else {
                return Ok(None);
            };
            let fvar_ty = decl.ty;
            peel_pi_spine_val(env, tc, fvar_ty, EMPTY_ENV, 0, EMPTY_LEVEL_SUBST, spine)
        }
        NbeVal::NeutralProj {
            struct_name,
            field_idx,
            struct_val,
            spine,
        } => {
            let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, struct_name) else {
                return Ok(None);
            };
            let res_l = env.resolve_persisted_level(&mut tc.pool.levels, ind_meta.result_level);
            if ind_meta.all.len() != 1
                || ind_meta.num_indices != 0
                || ind_meta.num_nested != 0
                || ind_meta.ctors.len() != 1
                || ind_meta.is_prop
                || tc.pool.levels.is_zero(res_l)
                || field_idx >= ind_meta.structure_eta.num_fields
            {
                return Ok(None);
            }
            let Some(ctor) = env.get_ctor(tc.decl_cutoff, ind_meta.ctors[0]) else {
                return Ok(None);
            };
            if field_idx >= ctor.num_fields || ctor.num_params != ind_meta.num_params {
                return Ok(None);
            }
            let Some(struct_ty_v) = infer_val_type_fast(env, tc, struct_val, depth + 1)? else {
                return Ok(None);
            };
            let struct_ty_w =
                whnf::eval_val_to_whnf(env, tc, struct_ty_v, DeltaMode::Full, None, None)?;
            let NbeVal::ConstLazy {
                name: ty_name,
                levels: ind_ls,
                spine: ind_sp,
            } = *tc.nbe.get_val(struct_ty_w)
            else {
                return Ok(None);
            };
            if ty_name != struct_name
                || ind_ls.len(&tc.scratch.nbe_levels) != ind_meta.level_params.len()
                || ind_ls.len(&tc.scratch.nbe_levels) != ctor.level_params.len()
            {
                return Ok(None);
            }
            // Fall back to `validate_proj_safety` whenever a universe-polymorphic structure is
            // instantiated into `Prop` (`Sort 0`), so Prop-projection rules are never bypassed.
            if !whnf::level_is_always_nonzero(&tc.pool, res_l) {
                let ind_lsubst = if ind_meta.level_params.is_empty() {
                    EMPTY_LEVEL_SUBST
                } else {
                    let lp = tc
                        .scratch
                        .nbe_levels
                        .intern_names_as_levels(&ind_meta.level_params);
                    tc.scratch.nbe_levels.intern_subst(lp, ind_ls)
                };
                let inst_l = whnf::subst_level_with_id(
                    &mut tc.pool,
                    &tc.scratch.nbe_levels,
                    res_l,
                    ind_lsubst,
                );
                if tc.pool.levels.is_zero(inst_l) {
                    return Ok(None);
                }
            }
            let ctor_lsubst = if !ctor.level_params.is_empty()
                && tc
                    .pool
                    .get_expr(ctor.ty)
                    .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0)
            {
                let lp = tc
                    .scratch
                    .nbe_levels
                    .intern_names_as_levels(&ctor.level_params);
                tc.scratch.nbe_levels.intern_subst(lp, ind_ls)
            } else {
                EMPTY_LEVEL_SUBST
            };
            let mut cur_ty = tc.pool.strip_mdata(ctor.ty);
            let mut cur_env = EMPTY_ENV;
            let mut cur_env_len = 0u32;
            let mut cur_sp = ind_sp;
            for _ in 0..ctor.num_params {
                if cur_sp == EMPTY_SPINE {
                    return Ok(None);
                }
                let sp_node = *tc.nbe.get_spine(cur_sp);
                cur_sp = sp_node.prev;
                let Some(hot) = tc.pool.get_expr(cur_ty) else {
                    return Ok(None);
                };
                if hot.tag != ExprTag::ForallE {
                    return Ok(None);
                }
                let body = ExprId(hot.b);
                if tc
                    .pool
                    .get_expr(body)
                    .is_some_and(|h| h.loose_bvar_range == 0)
                {
                    cur_env = EMPTY_ENV;
                    cur_env_len = 0;
                } else {
                    cur_env_len += 1;
                    cur_env = whnf::intern_env(tc, sp_node.arg, cur_env, cur_env_len);
                }
                cur_ty = tc.pool.strip_mdata(body);
            }
            if cur_sp != EMPTY_SPINE {
                return Ok(None);
            }
            for f in 0..field_idx {
                let Some(hot) = tc.pool.get_expr(cur_ty) else {
                    return Ok(None);
                };
                if hot.tag != ExprTag::ForallE {
                    return Ok(None);
                }
                let body = ExprId(hot.b);
                if tc
                    .pool
                    .get_expr(body)
                    .is_some_and(|h| h.loose_bvar_range == 0)
                {
                    cur_env = EMPTY_ENV;
                    cur_env_len = 0;
                } else {
                    let prev_proj = whnf::intern_val(
                        tc,
                        NbeVal::NeutralProj {
                            struct_name,
                            field_idx: f,
                            struct_val,
                            spine: EMPTY_SPINE,
                        },
                    );
                    cur_env_len += 1;
                    cur_env = whnf::intern_env(tc, prev_proj, cur_env, cur_env_len);
                }
                cur_ty = tc.pool.strip_mdata(body);
            }
            let Some(fhot) = tc.pool.get_expr(cur_ty) else {
                return Ok(None);
            };
            if fhot.tag != ExprTag::ForallE {
                return Ok(None);
            }
            let field_ty_raw = ExprId(fhot.a);
            peel_pi_spine_val(
                env,
                tc,
                field_ty_raw,
                cur_env,
                cur_env_len,
                ctor_lsubst,
                spine,
            )
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralBVar { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => Ok(None),
    }
}

#[inline]
pub(super) fn val_has_sort_type_fast<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
) -> Result<Option<LevelId>, KernelError> {
    if let NbeVal::Sort(lvl) = *tc.nbe.get_val(val) {
        if tc.pool.get_level(lvl).is_some()
            && level_allowed_no_alloc(&tc.pool, lvl, &tc.allowed_level_params)
        {
            return Ok(Some(tc.pool.levels.mk_succ(lvl)));
        }
        return Ok(None);
    }
    let Some(ty_v) = infer_val_type_fast(env, tc, val, 0)? else {
        return Ok(None);
    };
    let ty_w = whnf::eval_val_to_whnf(env, tc, ty_v, DeltaMode::Full, None, None)?;
    match *tc.nbe.get_val(ty_w) {
        NbeVal::Sort(lvl) => Ok(Some(lvl)),
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => Ok(None),
    }
}

#[inline]
pub(super) fn expr_in_env_known_sort<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    expr: ExprId,
    cur_env: EnvId,
    cur_env_len: u32,
    inner_shift: u32,
    lsubst: LevelSubstId,
) -> Result<Option<LevelId>, KernelError> {
    let clean = tc.pool.strip_mdata(expr);
    let Some(hot) = tc.pool.get_expr(clean) else {
        return Ok(None);
    };
    match hot.tag {
        ExprTag::Sort => {
            let lvl = LevelId(hot.a);
            let resolved = if (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 || lsubst.is_empty() {
                lvl
            } else {
                whnf::subst_level_with_id(&mut tc.pool, &tc.scratch.nbe_levels, lvl, lsubst)
            };
            if tc.pool.get_level(resolved).is_some()
                && level_allowed_no_alloc(&tc.pool, resolved, &tc.allowed_level_params)
            {
                Ok(Some(tc.pool.levels.mk_succ(resolved)))
            } else {
                Ok(None)
            }
        }
        ExprTag::BVar if hot.a >= inner_shift => {
            let bidx = hot.a - inner_shift;
            if bidx < cur_env_len {
                let bv = whnf::env_lookup(tc, cur_env, bidx);
                val_has_sort_type_fast(env, tc, bv)
            } else {
                Ok(None)
            }
        }
        ExprTag::FVar => {
            let Some(decl) = tc.local_ctx.get(FVarId(hot.a)) else {
                return Ok(None);
            };
            let dty = whnf::intern_expr_to_val(env, tc, decl.ty)?;
            let dw = whnf::eval_val_to_whnf(env, tc, dty, DeltaMode::Full, None, None)?;
            match *tc.nbe.get_val(dw) {
                NbeVal::Sort(lvl) => Ok(Some(lvl)),
                NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => Ok(None),
            }
        }
        ExprTag::Const if hot.c == 0 && (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 => {
            let Some(m) = env.get_ind_meta(tc.decl_cutoff, NameId(hot.a)) else {
                return Ok(None);
            };
            if m.level_params.is_empty() && m.num_params == 0 && m.num_indices == 0 {
                let rl = env.resolve_persisted_level(&mut tc.pool.levels, m.result_level);
                Ok(Some(tc.pool.levels.mk_succ(rl)))
            } else {
                Ok(None)
            }
        }
        ExprTag::BVar | ExprTag::Const | ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData => Ok(None),
    }
}

/// Checks whether a binder domain `dom_raw` in `(cur_env, cur_env_len, lsubst)` is manifestly
/// sort-typed (`Sort`, 0-arg closed `Inductive`, `BVar`/`FVar` with `Sort` type, or non-dependent
/// arrows over them) without reading back bodies. Returns `Ok(false)` on unknown/complex/stuck domains.
pub(super) fn dom_val_is_sort_fast<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    dom_raw: ExprId,
    cur_env: EnvId,
    cur_env_len: u32,
    lsubst: LevelSubstId,
) -> Result<bool, KernelError> {
    if domain_expr_trivially_sort_checked(env, tc, dom_raw) {
        return Ok(true);
    }
    let mut cur = tc.pool.strip_mdata(dom_raw);
    let mut inner_shift = 0u32;
    for _ in 0..16 {
        if expr_in_env_known_sort(env, tc, cur, cur_env, cur_env_len, inner_shift, lsubst)?
            .is_some()
        {
            return Ok(true);
        }
        let Some(hot) = tc.pool.get_expr(cur) else {
            return Ok(false);
        };
        if hot.tag == ExprTag::ForallE {
            if expr_in_env_known_sort(
                env,
                tc,
                ExprId(hot.a),
                cur_env,
                cur_env_len,
                inner_shift,
                lsubst,
            )?
            .is_none()
            {
                return Ok(false);
            }
            cur = tc.pool.strip_mdata(ExprId(hot.b));
            inner_shift += 1;
        } else {
            return Ok(false);
        }
    }
    Ok(false)
}

#[inline]
pub(super) fn check_sort_domain_or_fallback<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    dom_raw: ExprId,
    cur_env: EnvId,
    cur_env_len: u32,
    lsubst: LevelSubstId,
) -> Result<ExprId, KernelError> {
    let dom_clean = tc.pool.strip_mdata(dom_raw);
    if domain_expr_trivially_sort_checked(env, tc, dom_clean) {
        return Ok(dom_clean);
    }
    let dom_fast_ok = dom_val_is_sort_fast(env, tc, dom_clean, cur_env, cur_env_len, lsubst)?;
    let d_val = whnf::intern_thunk_with_env(env, tc, dom_clean, cur_env, cur_env_len, lsubst)?;
    let d_expr = materialize_dom_expr(env, tc, dom_clean, cur_env, lsubst, d_val)?;
    if !dom_fast_ok {
        let dom_ty = infer::infer_type_only(env, tc, d_expr)?;
        let _ = infer::ensure_sort(env, tc, dom_ty)?;
    }
    Ok(d_expr)
}

/// Checks whether `ty_val` (a type in `NbeVal`) has sort `Prop` (`Sort 0`), staying in `NbeVal`
/// for `Sort`, `Inductive` types, type aliases, `NeutralFVar`/`NeutralProj`, and `Pi` telescopes
/// with sort-validated domains; falls back to `readback_val_public` + `is_prop_cached`
/// (strict `ensure_sort`) for stuck or symbolic types (preserving Defense #2 `#14807`).
pub(super) fn val_type_is_prop<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    ty_val: ValId,
    ds: &mut DefEqValScratch,
) -> Result<bool, KernelError> {
    if let Some(&cached) = ds.val_type_prop_cache.get(&ty_val) {
        return Ok(cached);
    }
    let res = val_type_is_prop_inner(env, tc, ty_val, ds)?;
    ds.val_type_prop_cache.insert(ty_val, res);
    Ok(res)
}

fn val_type_is_prop_inner<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    ty_val: ValId,
    ds: &mut DefEqValScratch,
) -> Result<bool, KernelError> {
    let mut ty_w = whnf::eval_val_to_whnf(env, tc, ty_val, DeltaMode::Off, None, None)?;
    for _ in 0..32 {
        match *tc.nbe.get_val(ty_w) {
            NbeVal::Sort(_) => return Ok(false),
            NbeVal::NeutralFVar { .. } | NbeVal::NeutralProj { .. } => {
                if let Some(sort_ty_v) = infer_val_type_fast(env, tc, ty_w, 0)? {
                    let sort_ty_w =
                        whnf::eval_val_to_whnf(env, tc, sort_ty_v, DeltaMode::Full, None, None)?;
                    if let NbeVal::Sort(lvl) = *tc.nbe.get_val(sort_ty_w) {
                        return Ok(tc.pool.levels.is_zero(lvl));
                    }
                }
                break;
            }
            NbeVal::ConstLazy {
                name,
                levels,
                spine,
            } => {
                if let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, name) {
                    if levels.len(&tc.scratch.nbe_levels) == ind_meta.level_params.len()
                        && whnf::compute_spine_len(tc, spine)
                            == ind_meta.num_params + ind_meta.num_indices
                    {
                        let res_l =
                            env.resolve_persisted_level(&mut tc.pool.levels, ind_meta.result_level);
                        if whnf::level_is_always_nonzero(&tc.pool, res_l) {
                            return Ok(false);
                        }
                        if ind_meta.level_params.is_empty() {
                            return Ok(tc.pool.levels.is_zero(res_l));
                        }
                        let lp = tc
                            .scratch
                            .nbe_levels
                            .intern_names_as_levels(&ind_meta.level_params);
                        let lsubst = tc.scratch.nbe_levels.intern_subst(lp, levels);
                        let inst_l = whnf::subst_level_with_id(
                            &mut tc.pool,
                            &tc.scratch.nbe_levels,
                            res_l,
                            lsubst,
                        );
                        return Ok(tc.pool.levels.is_zero(inst_l));
                    }
                } else if is_unfoldable_def(env, tc.decl_cutoff, name) {
                    let next = whnf::eval_val_to_whnf(env, tc, ty_w, DeltaMode::Full, None, None)?;
                    if next != ty_w {
                        ty_w = next;
                        continue;
                    }
                }
                break;
            }
            NbeVal::Pi {
                expr,
                env: pi_env,
                lsubst,
            } => {
                let saved_ctx_len = tc.local_ctx.len();
                let fast_res = (|| -> Result<Option<bool>, KernelError> {
                    let mut cur = tc.pool.strip_mdata(expr);
                    let mut cur_env = pi_env;
                    let mut cur_env_len = whnf::compute_env_len(tc, pi_env);
                    let mut peeled = 0usize;
                    while peeled < 64 {
                        let Some(hot) = tc.pool.get_expr(cur) else {
                            return Ok(None);
                        };
                        if hot.tag != ExprTag::ForallE {
                            break;
                        }
                        let dom_raw = ExprId(hot.a);
                        // Defense #2 (#14807): never skip `ForallDomain` sort checking.
                        if !dom_val_is_sort_fast(env, tc, dom_raw, cur_env, cur_env_len, lsubst)? {
                            return Ok(None);
                        }
                        let next_body = tc.pool.strip_mdata(ExprId(hot.b));
                        let need_env = cur_env_len > 0
                            || tc
                                .pool
                                .get_expr(next_body)
                                .is_none_or(|bh| bh.loose_bvar_range > 0);
                        if need_env {
                            let dom_clean = tc.pool.strip_mdata(dom_raw);
                            let d_expr = if domain_expr_trivially_sort_checked(env, tc, dom_clean) {
                                dom_clean
                            } else {
                                let d_val = whnf::intern_thunk_with_env(
                                    env,
                                    tc,
                                    dom_clean,
                                    cur_env,
                                    cur_env_len,
                                    lsubst,
                                )?;
                                materialize_dom_expr(env, tc, dom_clean, cur_env, lsubst, d_val)?
                            };
                            let info = tc
                                .pool
                                .get_binder(cur)
                                .map_or(BinderInfo::Default, |cb| cb.info);
                            let fv = tc.local_ctx.push_local(d_expr, info);
                            let fv_val = whnf::intern_val(
                                tc,
                                NbeVal::NeutralFVar {
                                    fvar: fv,
                                    spine: EMPTY_SPINE,
                                },
                            );
                            cur_env_len += 1;
                            cur_env = whnf::intern_env(tc, fv_val, cur_env, cur_env_len);
                        }
                        cur = next_body;
                        peeled += 1;
                    }
                    let Some(chot) = tc.pool.get_expr(cur) else {
                        return Ok(None);
                    };
                    if chot.tag == ExprTag::ForallE {
                        return Ok(None);
                    }
                    if chot.tag == ExprTag::Sort {
                        let lvl = LevelId(chot.a);
                        let resolved = if (chot.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                            || lsubst.is_empty()
                        {
                            lvl
                        } else {
                            whnf::subst_level_with_id(
                                &mut tc.pool,
                                &tc.scratch.nbe_levels,
                                lvl,
                                lsubst,
                            )
                        };
                        if tc.pool.get_level(resolved).is_some()
                            && level_allowed_no_alloc(&tc.pool, resolved, &tc.allowed_level_params)
                        {
                            return Ok(Some(false));
                        }
                        return Ok(None);
                    }
                    if matches!(chot.tag, ExprTag::BVar | ExprTag::FVar) {
                        if let Some(sort_lvl) =
                            expr_in_env_known_sort(env, tc, cur, cur_env, cur_env_len, 0, lsubst)?
                        {
                            return Ok(Some(tc.pool.levels.is_zero(sort_lvl)));
                        }
                        return Ok(None);
                    }
                    if (chot.tag == ExprTag::Const || chot.tag == ExprTag::App)
                        && (chot.flags & expr_flags::HAS_FVAR) == 0
                        && chot.loose_bvar_range != u16::MAX
                        && (chot.loose_bvar_range as u32) <= cur_env_len
                    {
                        let mut head = cur;
                        let mut app_args = 0u32;
                        while let Some(hh) = tc.pool.get_expr(head) {
                            if hh.tag == ExprTag::App {
                                app_args += 1;
                                head = tc.pool.strip_mdata(ExprId(hh.a));
                            } else {
                                break;
                            }
                        }
                        if let Some(hhot) = tc.pool.get_expr(head) {
                            if hhot.tag == ExprTag::Const {
                                if let Some(ind_meta) =
                                    env.get_ind_meta(tc.decl_cutoff, NameId(hhot.a))
                                {
                                    let raw_ls_len = hhot.c as usize;
                                    if raw_ls_len == ind_meta.level_params.len()
                                        && app_args == ind_meta.num_params + ind_meta.num_indices
                                        && (raw_ls_len == 0
                                            || (hhot.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                                            || !lsubst.is_empty())
                                    {
                                        let res_l = env.resolve_persisted_level(
                                            &mut tc.pool.levels,
                                            ind_meta.result_level,
                                        );
                                        if whnf::level_is_always_nonzero(&tc.pool, res_l) {
                                            return Ok(Some(false));
                                        }
                                        if tc.pool.levels.is_zero(res_l) {
                                            return Ok(Some(true));
                                        }
                                        if raw_ls_len <= 16 {
                                            if let Some(raw_ls) = tc.pool.get_const_levels(head) {
                                                let mut raw_arr = [LevelId::ZERO; 16];
                                                raw_arr[..raw_ls_len].copy_from_slice(raw_ls);
                                                let mut inst_arr = [LevelId::ZERO; 16];
                                                for i in 0..raw_ls_len {
                                                    inst_arr[i] = if lsubst.is_empty() {
                                                        raw_arr[i]
                                                    } else {
                                                        whnf::subst_level_with_id(
                                                            &mut tc.pool,
                                                            &tc.scratch.nbe_levels,
                                                            raw_arr[i],
                                                            lsubst,
                                                        )
                                                    };
                                                    if !level_allowed_no_alloc(
                                                        &tc.pool,
                                                        inst_arr[i],
                                                        &tc.allowed_level_params,
                                                    ) {
                                                        return Ok(None);
                                                    }
                                                }
                                                let head_ls_id = tc
                                                    .scratch
                                                    .nbe_levels
                                                    .intern_levels(&inst_arr[..raw_ls_len]);
                                                let lp = tc
                                                    .scratch
                                                    .nbe_levels
                                                    .intern_names_as_levels(&ind_meta.level_params);
                                                let sub = tc
                                                    .scratch
                                                    .nbe_levels
                                                    .intern_subst(lp, head_ls_id);
                                                let inst_l = whnf::subst_level_with_id(
                                                    &mut tc.pool,
                                                    &tc.scratch.nbe_levels,
                                                    res_l,
                                                    sub,
                                                );
                                                return Ok(Some(tc.pool.levels.is_zero(inst_l)));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(None)
                })();
                tc.local_ctx.pop_to(saved_ctx_len);
                match fast_res? {
                    Some(res) => return Ok(res),
                    None => break,
                }
            }
            NbeVal::Lam { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralBVar { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => break,
        }
    }
    let ty_expr = whnf::readback_val_public(env, tc, ty_w)?;
    is_prop_cached(env, tc, ty_expr, &mut ds.expr_prop_cache)
}

/// Value-level Prop / non-Prop check for `NbeVal::Lam` with `LetE`/`BVar`/`FVar`/`Proj`/`App`/nested-`Lam`
/// bodies: opens the `Lam`/`LetE` telescope directly in `NbeVal` without `finish_lam_pi_readback`
/// on the closure body. Strictly enforces Defense #2 (`ensure_sort`) on every domain and `LetE` type.
/// Returns `Ok(Some(None))` when proven non-Prop, `Ok(Some(Some(pi_ty_val)))`
/// when proven Prop (reading back only the small body type `body_ty_val`), or `Ok(None)` to fall back.
pub(super) fn check_lam_val_is_prop_fast<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    expr: ExprId,
    lam_env: EnvId,
    lsubst: LevelSubstId,
    ds: &mut DefEqValScratch,
) -> Result<Option<Option<ValId>>, KernelError> {
    let saved_ctx_len = tc.local_ctx.len();
    let res = (|| -> Result<Option<Option<ValId>>, KernelError> {
        let mut cur = tc.pool.strip_mdata(expr);
        let mut cur_env = lam_env;
        let mut cur_env_len = whnf::compute_env_len(tc, lam_env);
        let mut cur_lsubst = lsubst;
        let mut inline_binders =
            [(NameId::ANONYMOUS, BinderInfo::Default, ExprId(0), FVarId(0)); 64];
        let mut inline_len = 0usize;
        let mut extra_binders: Vec<(NameId, BinderInfo, ExprId, FVarId)> = Vec::new();
        let mut let_peeled = 0u32;

        loop {
            while let Some(hot) = tc.pool.get_expr(cur) {
                if hot.tag != ExprTag::Lam {
                    break;
                }
                let dom_raw = ExprId(hot.a);
                let d_expr = check_sort_domain_or_fallback(
                    env,
                    tc,
                    dom_raw,
                    cur_env,
                    cur_env_len,
                    cur_lsubst,
                )?;
                let cb = tc.pool.get_binder(cur).unwrap_or(ColdBinder {
                    name: NameId::ANONYMOUS,
                    info: BinderInfo::Default,
                });
                let fv = tc.local_ctx.push_local(d_expr, cb.info);
                let rec = (cb.name, cb.info, d_expr, fv);
                if inline_len < inline_binders.len() {
                    inline_binders[inline_len] = rec;
                    inline_len += 1;
                } else {
                    extra_binders.push(rec);
                }
                let fv_val = whnf::intern_val(
                    tc,
                    NbeVal::NeutralFVar {
                        fvar: fv,
                        spine: EMPTY_SPINE,
                    },
                );
                cur_env_len += 1;
                cur_env = whnf::intern_env(tc, fv_val, cur_env, cur_env_len);
                cur = tc.pool.strip_mdata(ExprId(hot.b));
            }
            while let_peeled < 128 {
                let Some(hot) = tc.pool.get_expr(cur) else {
                    return Ok(None);
                };
                if hot.tag != ExprTag::LetE {
                    break;
                }
                let let_ty_raw = ExprId(hot.a);
                let _ = check_sort_domain_or_fallback(
                    env,
                    tc,
                    let_ty_raw,
                    cur_env,
                    cur_env_len,
                    cur_lsubst,
                )?;
                let val_raw = ExprId(hot.b);
                let val_v = whnf::intern_thunk_with_env(
                    env,
                    tc,
                    val_raw,
                    cur_env,
                    cur_env_len,
                    cur_lsubst,
                )?;
                cur_env_len += 1;
                cur_env = whnf::intern_env(tc, val_v, cur_env, cur_env_len);
                cur = tc.pool.strip_mdata(ExprId(hot.c));
                let_peeled += 1;
            }
            let body_val =
                whnf::intern_thunk_with_env(env, tc, cur, cur_env, cur_env_len, cur_lsubst)?;
            let body_w = whnf::eval_val_to_whnf(env, tc, body_val, DeltaMode::Off, None, None)?;
            if let NbeVal::Lam {
                expr: next_expr,
                env: next_env,
                lsubst: next_ls,
                ..
            } = *tc.nbe.get_val(body_w)
            {
                cur = tc.pool.strip_mdata(next_expr);
                cur_env = next_env;
                cur_env_len = whnf::compute_env_len(tc, next_env);
                cur_lsubst = next_ls;
                continue;
            }
            if try_val_known_non_prop(env, tc, body_w) {
                return Ok(Some(None));
            }
            let body_ty_opt = if let NbeVal::ConstLazy {
                name,
                levels,
                spine,
            } = *tc.nbe.get_val(body_w)
            {
                if let Some(ty_v) = try_const_known_prop_type_val(env, tc, name, levels, spine)? {
                    Some((ty_v, true))
                } else if let Some(ty_v) = infer_val_type_fast(env, tc, body_w, 0)? {
                    let is_p = val_type_is_prop(env, tc, ty_v, ds)?;
                    Some((ty_v, is_p))
                } else {
                    None
                }
            } else if let Some(ty_v) = infer_val_type_fast(env, tc, body_w, 0)? {
                let is_p = val_type_is_prop(env, tc, ty_v, ds)?;
                Some((ty_v, is_p))
            } else {
                None
            };
            if let Some((body_ty_val, is_p)) = body_ty_opt {
                if !is_p {
                    return Ok(Some(None));
                }
                if inline_len == 0 {
                    return Ok(Some(Some(body_ty_val)));
                }
                // Body has type in `Prop`, so `fun (x_0 : d_0) .. => body` has type `∀ x_0.. => body_ty : Prop`.
                // Read back ONLY the small `body_ty_val` (never the lambda proof body!).
                let mut acc = whnf::readback_val_public(env, tc, body_ty_val)?;
                for &(bname, binfo, bdom, bfv) in extra_binders.iter().rev() {
                    let abs = tc.pool.abstract_fvar(acc, bfv);
                    acc = tc.pool.mk_forall(bname, bdom, abs, binfo);
                }
                for i in (0..inline_len).rev() {
                    let (bname, binfo, bdom, bfv) = inline_binders[i];
                    let abs = tc.pool.abstract_fvar(acc, bfv);
                    // Keep `bdom` unabstracted here; outer iterations call `abstract_fvar(acc, binders[j].3)`
                    // across the enclosing `ForallE`, binding each earlier `FVar` in `bdom` at exact depth `i - 1 - j`.
                    acc = tc.pool.mk_forall(bname, bdom, abs, binfo);
                }
                return Ok(Some(Some(whnf::intern_expr_to_val(env, tc, acc)?)));
            }
            return Ok(None);
        }
    })();
    tc.local_ctx.pop_to(saved_ctx_len);
    res
}

/// Returns `Ok(Some(ty_val))` if `val` has type `ty_val : Prop`, or `Ok(None)` if non-Prop.
/// Preserves Defense #2 (`ensure_sort` rejecting stuck `#14807` sorts) on every non-bypassed value.
#[inline]
pub(super) fn check_val_is_prop<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    val: ValId,
    orig_expr: Option<ExprId>,
    ds: &mut DefEqValScratch,
) -> Result<Option<ValId>, KernelError> {
    if try_val_known_non_prop(env, tc, val) {
        return Ok(None);
    }
    if let Some(&cached) = ds.val_prop_cache.get(&val) {
        return Ok(cached);
    }
    match *tc.nbe.get_val(val) {
        NbeVal::ConstLazy {
            name,
            levels,
            spine,
        } => {
            if let Some(ty_val) = try_const_known_prop_type_val(env, tc, name, levels, spine)? {
                let out = Some(ty_val);
                ds.val_prop_cache.insert(val, out);
                return Ok(out);
            }
            if let Some(ty_val) = infer_val_type_fast(env, tc, val, 0)? {
                let is_p = val_type_is_prop(env, tc, ty_val, ds)?;
                let out = is_p.then_some(ty_val);
                ds.val_prop_cache.insert(val, out);
                return Ok(out);
            }
        }
        NbeVal::NeutralFVar { .. } | NbeVal::NeutralProj { .. } => {
            if let Some(ty_val) = infer_val_type_fast(env, tc, val, 0)? {
                let is_p = val_type_is_prop(env, tc, ty_val, ds)?;
                let out = is_p.then_some(ty_val);
                ds.val_prop_cache.insert(val, out);
                return Ok(out);
            }
        }
        NbeVal::Lam {
            expr,
            env: lam_env,
            lsubst,
            ..
        } if lam_env != EMPTY_ENV || !lsubst.is_empty() => {
            if let Some(out) = check_lam_val_is_prop_fast(env, tc, expr, lam_env, lsubst, ds)? {
                ds.val_prop_cache.insert(val, out);
                return Ok(out);
            }
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralBVar { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => {}
    }
    let ty = if let Some(oe) = orig_expr.and_then(|e| tc.scratch.infer_cache.get(&e.0).copied()) {
        ExprId(oe)
    } else {
        match *tc.nbe.get_val(val) {
            NbeVal::NeutralFVar {
                fvar,
                spine: EMPTY_SPINE,
            } => {
                if let Some(decl) = tc.local_ctx.get(fvar) {
                    decl.ty
                } else {
                    let expr = whnf::readback_val_public(env, tc, val)?;
                    infer::infer_type_only(env, tc, expr)?
                }
            }
            NbeVal::Lam {
                expr,
                env: EMPTY_ENV,
                lsubst: EMPTY_LEVEL_SUBST,
                ..
            } => {
                if let Some(&c) = tc.scratch.infer_cache.get(&expr.0) {
                    ExprId(c)
                } else {
                    infer::infer_type_only(env, tc, expr)?
                }
            }
            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => {
                let expr = whnf::readback_val_public(env, tc, val)?;
                if let Some(&c) = tc.scratch.infer_cache.get(&expr.0) {
                    ExprId(c)
                } else {
                    infer::infer_type_only(env, tc, expr)?
                }
            }
        }
    };
    let is_p = is_prop_cached(env, tc, ty, &mut ds.expr_prop_cache)?;
    let out = if is_p {
        Some(whnf::intern_expr_to_val(env, tc, ty)?)
    } else {
        None
    };
    ds.val_prop_cache.insert(val, out);
    Ok(out)
}

#[inline]
pub(super) fn is_prop_cached<'a>(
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
            if let Some(&cached) = tc.scratch.prop_cache.get(&ty.0).or_else(|| {
                (clean != ty)
                    .then(|| tc.scratch.prop_cache.get(&clean.0))
                    .flatten()
            }) {
                return Ok(cached);
            }
            let res = infer::is_prop_only(env, tc, ty)?;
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
    let res = infer::is_prop_only(env, tc, ty)?;
    open_prop_cache.insert(ty, res);
    Ok(res)
}

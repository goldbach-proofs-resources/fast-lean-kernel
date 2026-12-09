use super::*;

pub(super) fn try_lit_nat_val_vs_val(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    nat_val: NbeVal,
    mut other: ValId,
) -> Option<DefEqValState> {
    let mut small: Option<u64> = None;
    let mut big: Option<BigUint> = None;
    match nat_val {
        NbeVal::LitNatSmall(n) => small = Some(n),
        NbeVal::LitNatBig(idx) => big = Some(tc.scratch.big_nats[idx as usize].clone()),
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => return None,
    }
    let mut peeled = false;
    while let NbeVal::ConstLazy {
        name,
        levels,
        spine,
    } = *tc.nbe.get_val(other)
    {
        if levels == whnf::EMPTY_LEVEL_SLICE
            && spine == EMPTY_SPINE
            && Some(name) == env.well_known.nat_zero
            && env.is_registered(tc.decl_cutoff, name)
        {
            let is_zero = match small {
                Some(n) => n == 0,
                None => false,
            };
            return Some(DefEqValState::Return(is_zero));
        }
        if levels == whnf::EMPTY_LEVEL_SLICE
            && spine != EMPTY_SPINE
            && Some(name) == env.well_known.nat_succ
            && env.is_registered(tc.decl_cutoff, name)
        {
            let sp0 = *tc.nbe.get_spine(spine);
            if sp0.prev == EMPTY_SPINE {
                if let Some(n) = small {
                    if n == 0 {
                        return Some(DefEqValState::Return(false));
                    }
                    small = Some(n - 1);
                } else if let Some(b) = big.take() {
                    let dec = b - 1u64;
                    if let Some(s) = dec.to_u64() {
                        small = Some(s);
                    } else {
                        big = Some(dec);
                    }
                }
                other = sp0.arg;
                peeled = true;
                continue;
            }
        }
        break;
    }
    if peeled {
        let pred_val = if let Some(n) = small {
            whnf::intern_val(tc, NbeVal::LitNatSmall(n))
        } else {
            let b = big?;
            let idx = tc.scratch.alloc_big_nat(b);
            tc.nbe.alloc_val(NbeVal::LitNatBig(idx))
        };
        Some(DefEqValState::CheckPair {
            v1: pred_val,
            v2: other,
        })
    } else {
        None
    }
}

pub(super) fn enter_lam_eta_val<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    lam_copy: NbeVal,
    other_val: ValId,
    stack: &mut Vec<DefEqValFrame>,
) -> Result<DefEqValState, KernelError> {
    let NbeVal::Lam {
        expr: lam_expr,
        body: body1,
        env: env1,
        lsubst: ls1,
    } = lam_copy
    else {
        return Ok(DefEqValState::Return(false));
    };
    let Some(lhot) = tc.pool.get_expr(lam_expr) else {
        return Ok(DefEqValState::Return(false));
    };
    let dom1_raw = ExprId(lhot.a);
    let info1 = tc
        .pool
        .get_binder(lam_expr)
        .unwrap_or(ColdBinder {
            name: NameId::ANONYMOUS,
            info: BinderInfo::Default,
        })
        .info;
    let env1_len = whnf::compute_env_len(tc, env1);

    // Always `whnf(infer_type(other)?)` before Eta (`eta-ctor-alias`!).
    let other_expr = whnf::readback_val_public(env, tc, other_val)?;
    let other_ty = infer::infer_type_only(env, tc, other_expr)?;
    let other_ty_w = whnf::whnf(env, tc, other_ty)?;
    let other_ty_whnf = tc.pool.strip_mdata(other_ty_w);
    let Some(ohot) = tc.pool.get_expr(other_ty_whnf) else {
        return Ok(DefEqValState::Return(false));
    };
    if ohot.tag != ExprTag::ForallE {
        return Ok(DefEqValState::Return(false));
    }
    let dom2_expr = ExprId(ohot.a);
    let dom1_val = whnf::intern_thunk_with_env(env, tc, dom1_raw, env1, env1_len, ls1)?;
    let dom2_val = whnf::intern_expr_to_val(env, tc, dom2_expr)?;

    if dom1_val == dom2_val {
        let d1_expr = materialize_dom_expr(env, tc, dom1_raw, env1, ls1, dom1_val)?;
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
        let lhs = match whnf::intern_thunk_with_env(env, tc, body1, next_env, env1_len + 1, ls1) {
            Ok(v) => v,
            Err(e) => {
                tc.local_ctx.pop_to(saved_len);
                return Err(e);
            }
        };
        let rhs = match whnf::apply_val_to_arg_intern(tc, other_val, fv_val) {
            Some(v) => v,
            None => {
                let fv_e = tc.pool.mk_fvar(fv);
                let app = tc.pool.mk_app(other_expr, fv_e);
                match whnf::intern_expr_to_val(env, tc, app) {
                    Ok(v) => v,
                    Err(e) => {
                        tc.local_ctx.pop_to(saved_len);
                        return Err(e);
                    }
                }
            }
        };
        stack.push(DefEqValFrame::RestoreCtx { saved_len });
        Ok(DefEqValState::CheckPair { v1: lhs, v2: rhs })
    } else {
        stack.push(DefEqValFrame::LamEtaDomVal {
            dom1_raw,
            dom1_val,
            body1,
            env1,
            env1_len,
            ls1,
            info1,
            other_val,
        });
        Ok(DefEqValState::CheckPair {
            v1: dom1_val,
            v2: dom2_val,
        })
    }
}

#[inline]
pub(super) fn check_struct_ctor_val(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    val: ValId,
) -> Option<(NameId, SpineId)> {
    let NbeVal::ConstLazy { name, spine, .. } = *tc.nbe.get_val(val) else {
        return None;
    };
    let ctor = env.get_ctor(tc.decl_cutoff, name)?;
    let ind_meta = env.get_ind_meta(tc.decl_cutoff, ctor.indep_ind)?;
    if !ind_meta.structure_eta.eligible
        || ind_meta.structure_eta.is_unit_like
        || ind_meta.structure_eta.ctor_name != Some(name)
    {
        return None;
    }
    if whnf::compute_spine_len(tc, spine)
        != ind_meta.structure_eta.num_params + ind_meta.structure_eta.num_fields
    {
        return None;
    }
    Some((ctor.indep_ind, spine))
}

#[inline]
pub(super) fn ind_result_level_is_zero(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    ind_meta: &crate::kernel::inductive::InductiveMetadata,
    levels: LevelSliceId,
) -> bool {
    let res_l = env.resolve_persisted_level(&mut tc.pool.levels, ind_meta.result_level);
    if ind_meta.level_params.is_empty() {
        return tc.pool.levels.is_zero(res_l);
    }
    let lp = tc
        .scratch
        .nbe_levels
        .intern_names_as_levels(&ind_meta.level_params);
    let lsubst = tc.scratch.nbe_levels.intern_subst(lp, levels);
    let inst_l = whnf::subst_level_with_id(&mut tc.pool, &tc.scratch.nbe_levels, res_l, lsubst);
    tc.pool.levels.is_zero(inst_l)
}

pub(super) fn enter_structure_eta_val<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    cur1: ValId,
    cur2: ValId,
    stack: &mut Vec<DefEqValFrame>,
) -> Result<Option<DefEqValState>, KernelError> {
    // Fast-path: check constructor shape directly on `NbeVal` before calling `readback` / `infer_type`!
    let c1 = check_struct_ctor_val(env, tc, cur1);
    let c2 = check_struct_ctor_val(env, tc, cur2);

    if let Some((ind_name, ctor_spine, non_ctor)) = match (c1, c2) {
        (Some((i1, sp1)), None) => Some((i1, sp1, cur2)),
        (None, Some((i2, sp2))) => Some((i2, sp2, cur1)),
        (Some(_), Some(_)) => return Ok(None),
        (None, None) => None,
    } {
        let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, ind_name) else {
            return Ok(None);
        };
        if let Some(ty1_v) = infer_val_type_fast(env, tc, cur1, 0)? {
            let ty1_vw = whnf::eval_val_to_whnf(env, tc, ty1_v, DeltaMode::Full, None, None)?;
            let NbeVal::ConstLazy {
                name: ty_name,
                levels: ty_ls,
                spine: ty_sp,
            } = *tc.nbe.get_val(ty1_vw)
            else {
                return Ok(None);
            };
            if ty_name != ind_name
                || whnf::compute_spine_len(tc, ty_sp) != ind_meta.num_params
                || ty_ls.len(&tc.scratch.nbe_levels) != ind_meta.level_params.len()
            {
                return Ok(None);
            }
            let inst_is_prop = ind_result_level_is_zero(env, tc, ind_meta, ty_ls);
            if !ind_meta.structure_eta.can_apply_at_runtime(inst_is_prop) {
                return Ok(None);
            }
            let np = ind_meta.structure_eta.num_params as usize;
            let nf = ind_meta.structure_eta.num_fields as usize;
            let v_mark = tc.scratch.val_buf.len();
            let _ = unwrap_val_spine_into(tc, ctor_spine);
            let rhs_mark = tc.scratch.val_buf.len();
            for i in 0..nf {
                let p_val = whnf::intern_val(
                    tc,
                    NbeVal::NeutralProj {
                        struct_name: ind_name,
                        field_idx: i as u32,
                        struct_val: non_ctor,
                        spine: EMPTY_SPINE,
                    },
                );
                tc.scratch.val_buf.push(p_val);
            }
            let pairs = build_val_pairs_with_prefix_cheap_first_into(
                tc,
                env,
                None,
                v_mark + np,
                v_mark + np + nf,
                rhs_mark,
                rhs_mark + nf,
            );
            tc.scratch.val_buf.truncate(v_mark);
            let ty2_vw = if let Some(ty2_v) = infer_val_type_fast(env, tc, cur2, 0)? {
                whnf::eval_val_to_whnf(env, tc, ty2_v, DeltaMode::Full, None, None)?
            } else {
                let cur2_e = whnf::readback_val_public(env, tc, cur2)?;
                let ty2 = infer::infer_type_only(env, tc, cur2_e)?;
                let ty2_w = whnf::whnf(env, tc, ty2)?;
                let ty2_whnf = tc.pool.strip_mdata(ty2_w);
                whnf::intern_expr_to_val(env, tc, ty2_whnf)?
            };
            if ty1_vw == ty2_vw {
                return Ok(Some(enter_val_and_list_buf(
                    pairs,
                    &mut tc.scratch.defeq_val_pair_buf,
                    stack,
                )));
            }
            stack.push(DefEqValFrame::StructEtaType { pairs });
            return Ok(Some(DefEqValState::CheckPair {
                v1: ty1_vw,
                v2: ty2_vw,
            }));
        }

        let cur1_e = whnf::readback_val_public(env, tc, cur1)?;
        let ty1 = infer::infer_type_only(env, tc, cur1_e)?;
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
        if targs_len != ind_meta.num_params as usize {
            return Ok(None);
        }
        let inst_is_prop = infer::is_prop_only(env, tc, ty1_whnf)?;
        if !ind_meta.structure_eta.can_apply_at_runtime(inst_is_prop) {
            return Ok(None);
        }

        let np = ind_meta.structure_eta.num_params as usize;
        let nf = ind_meta.structure_eta.num_fields as usize;
        let v_mark = tc.scratch.val_buf.len();
        let _ = unwrap_val_spine_into(tc, ctor_spine);
        let rhs_mark = tc.scratch.val_buf.len();
        for i in 0..nf {
            let p_val = whnf::intern_val(
                tc,
                NbeVal::NeutralProj {
                    struct_name: ind_name,
                    field_idx: i as u32,
                    struct_val: non_ctor,
                    spine: EMPTY_SPINE,
                },
            );
            tc.scratch.val_buf.push(p_val);
        }
        let pairs = build_val_pairs_with_prefix_cheap_first_into(
            tc,
            env,
            None,
            v_mark + np,
            v_mark + np + nf,
            rhs_mark,
            rhs_mark + nf,
        );
        tc.scratch.val_buf.truncate(v_mark);

        let cur2_e = whnf::readback_val_public(env, tc, cur2)?;
        let ty2 = infer::infer_type_only(env, tc, cur2_e)?;
        let ty2_w = whnf::whnf(env, tc, ty2)?;
        let ty2_whnf = tc.pool.strip_mdata(ty2_w);
        if ty1_whnf == ty2_whnf {
            return Ok(Some(enter_val_and_list_buf(
                pairs,
                &mut tc.scratch.defeq_val_pair_buf,
                stack,
            )));
        } else {
            let ty1_v = whnf::intern_expr_to_val(env, tc, ty1_whnf)?;
            let ty2_v = whnf::intern_expr_to_val(env, tc, ty2_whnf)?;
            stack.push(DefEqValFrame::StructEtaType { pairs });
            return Ok(Some(DefEqValState::CheckPair {
                v1: ty1_v,
                v2: ty2_v,
            }));
        }
    }

    // Unit-like (`is_unit_like == true`) 0-field structures:
    // Zero-readback fast pruning before falling back to `readback_val_public` + `infer_type`.
    match *tc.nbe.get_val(cur1) {
        NbeVal::Sort(_)
        | NbeVal::Lam { .. }
        | NbeVal::Pi { .. }
        | NbeVal::LitNatSmall(_)
        | NbeVal::LitNatBig(_)
        | NbeVal::LitStr(_) => return Ok(None),
        NbeVal::ConstLazy { name, spine, .. } | NbeVal::MemoConst { name, spine, .. } => {
            if let Some(ctor) = env.get_ctor(tc.decl_cutoff, name) {
                if whnf::compute_spine_len(tc, spine) == ctor.num_params + ctor.num_fields
                    && env
                        .get_ind_meta(tc.decl_cutoff, ctor.indep_ind)
                        .is_some_and(|m| !m.structure_eta.is_unit_like)
                {
                    return Ok(None);
                }
            } else if let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, name) {
                if whnf::compute_spine_len(tc, spine) == ind_meta.num_params + ind_meta.num_indices
                {
                    return Ok(None);
                }
            }
        }
        NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::Thunk { .. } => {}
    }

    if let Some(ty1_v) = infer_val_type_fast(env, tc, cur1, 0)? {
        let ty1_vw = whnf::eval_val_to_whnf(env, tc, ty1_v, DeltaMode::Full, None, None)?;
        let NbeVal::ConstLazy {
            name: ind_name,
            levels: ind_ls,
            spine: ind_sp,
        } = *tc.nbe.get_val(ty1_vw)
        else {
            return Ok(None);
        };
        let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, ind_name) else {
            return Ok(None);
        };
        if !ind_meta.structure_eta.is_unit_like
            || !ind_meta.structure_eta.eligible
            || ind_ls.len(&tc.scratch.nbe_levels) != ind_meta.level_params.len()
            || whnf::compute_spine_len(tc, ind_sp) != ind_meta.num_params
        {
            return Ok(None);
        }
        let inst_is_prop = ind_result_level_is_zero(env, tc, ind_meta, ind_ls);
        if !ind_meta.structure_eta.can_apply_at_runtime(inst_is_prop) {
            return Ok(None);
        }
        let ty2_vw = if let Some(ty2_v) = infer_val_type_fast(env, tc, cur2, 0)? {
            whnf::eval_val_to_whnf(env, tc, ty2_v, DeltaMode::Full, None, None)?
        } else {
            let cur2_e = whnf::readback_val_public(env, tc, cur2)?;
            let ty2 = infer::infer_type_only(env, tc, cur2_e)?;
            let ty2_w = whnf::whnf(env, tc, ty2)?;
            let ty2_whnf = tc.pool.strip_mdata(ty2_w);
            whnf::intern_expr_to_val(env, tc, ty2_whnf)?
        };
        return Ok(Some(DefEqValState::CheckPair {
            v1: ty1_vw,
            v2: ty2_vw,
        }));
    }

    let cur1_e = whnf::readback_val_public(env, tc, cur1)?;
    let ty1 = infer::infer_type_only(env, tc, cur1_e)?;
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
    let inst_is_prop = infer::is_prop_only(env, tc, ty1_whnf)?;
    if !ind_meta.structure_eta.can_apply_at_runtime(inst_is_prop) {
        return Ok(None);
    }
    let cur2_e = whnf::readback_val_public(env, tc, cur2)?;
    let ty2 = infer::infer_type_only(env, tc, cur2_e)?;
    let ty2_w = whnf::whnf(env, tc, ty2)?;
    let ty2_whnf = tc.pool.strip_mdata(ty2_w);
    let ty1_v = whnf::intern_expr_to_val(env, tc, ty1_whnf)?;
    let ty2_v = whnf::intern_expr_to_val(env, tc, ty2_whnf)?;
    Ok(Some(DefEqValState::CheckPair {
        v1: ty1_v,
        v2: ty2_v,
    }))
}

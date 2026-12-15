use super::*;

pub(super) enum RecStep {
    ApplyVal {
        val: ValId,
        spine: SpineId,
        spine_len: u32,
    },
    EvalEnv {
        expr: ExprId,
        env: EnvId,
        env_len: u32,
        lsubst: LevelSubstId,
        spine: SpineId,
        spine_len: u32,
    },
    Reduced {
        rule_rhs: ExprId,
        lsubst: LevelSubstId,
        spine: SpineId,
        spine_len: u32,
    },
    ExpandLitStr(ExprId),
    Stuck,
}

#[derive(Copy, Clone)]
pub(super) enum RecFields {
    None,
    One(ValId),
    ValBufRange(usize, usize),
}

#[inline]
pub(super) fn spine_exact_len_get(
    tc: &TcState<'_>,
    mut spine: SpineId,
    expected_len: usize,
    target_idx: usize,
) -> Option<ValId> {
    let mut i = 0usize;
    let mut found = None;
    while spine != EMPTY_SPINE {
        if i >= expected_len {
            return None;
        }
        let node = *tc.nbe.get_spine(spine);
        if i == target_idx {
            found = Some(node.arg);
        }
        spine = node.prev;
        i += 1;
    }
    if i == expected_len {
        found
    } else {
        None
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn alloc_single_rec_ih<const INTERN: bool>(
    tc: &mut TcState<'_>,
    rec: &RecursorInfo,
    const_ls: LevelSliceId,
    args_start: usize,
    prefix_count: usize,
    rec_field_val: ValId,
    alloc_delta: DeltaMode,
    val_app_memo: Option<&mut AppMemo>,
) -> ValId {
    if alloc_delta == DeltaMode::Full && prefix_count <= 3 {
        if let Some(memo) = val_app_memo {
            let mut key_args = [SmallValKey::Unused; 4];
            for (i, slot) in key_args.iter_mut().enumerate().take(prefix_count) {
                let arg = tc.scratch.val_buf[args_start + i];
                *slot = canonicalize_val_key(tc, arg);
            }
            key_args[prefix_count] = canonicalize_val_key(tc, rec_field_val);
            let key = Prehashed::new(ValAppMemoKey {
                name: rec.name,
                levels: const_ls,
                arity: (prefix_count + 1) as u8,
                args: key_args,
            });
            if let Some(&cached) = memo.get_prehashed(&key) {
                return cached;
            }
            let mut rec_sp = alloc_spine_mode::<INTERN>(
                tc,
                NbeSpine {
                    arg: rec_field_val,
                    prev: EMPTY_SPINE,
                },
            );
            rec_sp = push_spine_from_val_slice_mode::<INTERN>(
                tc,
                rec_sp,
                args_start,
                args_start + prefix_count,
            );
            let ih = alloc_val_mode::<INTERN>(
                tc,
                NbeVal::MemoConst {
                    name: rec.name,
                    levels: const_ls,
                    spine: rec_sp,
                    alloc_delta,
                },
            );
            memo.insert_prehashed(key, ih);
            return ih;
        }
    }
    let mut rec_sp = alloc_spine_mode::<INTERN>(
        tc,
        NbeSpine {
            arg: rec_field_val,
            prev: EMPTY_SPINE,
        },
    );
    rec_sp =
        push_spine_from_val_slice_mode::<INTERN>(tc, rec_sp, args_start, args_start + prefix_count);
    alloc_val_mode::<INTERN>(
        tc,
        NbeVal::MemoConst {
            name: rec.name,
            levels: const_ls,
            spine: rec_sp,
            alloc_delta,
        },
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_fast_rec_rule<const INTERN: bool>(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    rec: &RecursorInfo,
    rule_idx: usize,
    const_ls: LevelSliceId,
    args: ValSliceRef,
    prefix_count: usize,
    major_idx: usize,
    fields: RecFields,
    alloc_delta: DeltaMode,
    val_app_memo: Option<&mut AppMemo>,
) -> RecStep {
    let args_start = args.start as usize;
    let args_end = args_start + args.len as usize;
    let tail_start = args_start + major_idx + 1;
    let tail_len = args_end - tail_start;
    let fast_rule = get_or_analyze_fast_rec_rule(env, tc, rec, rule_idx);

    match fast_rule {
        FastRecRule::DirectMinor {
            minor_arg_idx,
            field_count,
        } => {
            let minor_val = tc.scratch.val_buf[args_start + minor_arg_idx as usize];
            if field_count > 0 {
                if let NbeVal::Lam {
                    expr: lam_expr,
                    env: m_env,
                    lsubst: m_ls,
                    ..
                } = *tc.nbe.get_val(minor_val)
                {
                    let Some(body) = lam_body(&tc.pool, lam_expr) else {
                        return RecStep::Stuck;
                    };
                    let mut r_env = m_env;
                    let mut r_env_len = compute_env_len(tc, m_env);
                    let mut cur = tc.pool.strip_mdata(body);
                    let mut sp = push_spine_from_val_slice_mode::<INTERN>(
                        tc,
                        EMPTY_SPINE,
                        tail_start,
                        args_end,
                    );
                    let mut extra_len = 0u32;
                    match fields {
                        RecFields::None => {}
                        RecFields::One(v) => {
                            r_env_len += 1;
                            r_env = alloc_env_mode::<INTERN>(
                                tc,
                                NbeEnvFrame {
                                    val: v,
                                    prev: r_env,
                                    len: r_env_len,
                                },
                            );
                        }
                        RecFields::ValBufRange(s, e) => {
                            r_env_len += 1;
                            r_env = alloc_env_mode::<INTERN>(
                                tc,
                                NbeEnvFrame {
                                    val: tc.scratch.val_buf[s],
                                    prev: r_env,
                                    len: r_env_len,
                                },
                            );
                            let mut idx = s + 1;
                            while idx < e {
                                let Some(h) = tc.pool.get_expr(cur) else {
                                    break;
                                };
                                if h.tag != ExprTag::Lam {
                                    break;
                                }
                                r_env_len += 1;
                                r_env = alloc_env_mode::<INTERN>(
                                    tc,
                                    NbeEnvFrame {
                                        val: tc.scratch.val_buf[idx],
                                        prev: r_env,
                                        len: r_env_len,
                                    },
                                );
                                idx += 1;
                                cur = tc.pool.strip_mdata(ExprId(h.b));
                            }
                            if idx < e {
                                sp = push_spine_from_val_slice_mode::<INTERN>(tc, sp, idx, e);
                                extra_len = (e - idx) as u32;
                            }
                        }
                    }
                    return RecStep::EvalEnv {
                        expr: cur,
                        env: r_env,
                        env_len: r_env_len,
                        lsubst: m_ls,
                        spine: sp,
                        spine_len: extra_len + tail_len as u32,
                    };
                }
            }
            let mut sp =
                push_spine_from_val_slice_mode::<INTERN>(tc, EMPTY_SPINE, tail_start, args_end);
            match fields {
                RecFields::None => {}
                RecFields::One(v) => {
                    sp = alloc_spine_mode::<INTERN>(tc, NbeSpine { arg: v, prev: sp });
                }
                RecFields::ValBufRange(s, e) => {
                    sp = push_spine_from_val_slice_mode::<INTERN>(tc, sp, s, e);
                }
            }
            RecStep::ApplyVal {
                val: minor_val,
                spine: sp,
                spine_len: field_count as u32 + tail_len as u32,
            }
        }
        FastRecRule::SingleRecMinor {
            minor_arg_idx,
            field_count,
            rec_field_idx,
        } => {
            let minor_val = tc.scratch.val_buf[args_start + minor_arg_idx as usize];
            let minor_closure = match *tc.nbe.get_val(minor_val) {
                NbeVal::Lam {
                    expr, env, lsubst, ..
                }
                | NbeVal::Thunk {
                    expr, env, lsubst, ..
                } => Some((expr, env, lsubst)),
                NbeVal::Sort(_) | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => None,
            };
            if let Some((m_expr, m_env, m_ls)) = minor_closure {
                if let Some(info) = get_minor_lam_info(tc, m_expr, field_count) {
                    let tail_sp = push_spine_from_val_slice_mode::<INTERN>(
                        tc,
                        EMPTY_SPINE,
                        tail_start,
                        args_end,
                    );
                    let body_closed = tc
                        .pool
                        .get_expr(info.body)
                        .is_some_and(|h| h.loose_bvar_range == 0);
                    if body_closed {
                        return RecStep::EvalEnv {
                            expr: info.body,
                            env: EMPTY_ENV,
                            env_len: 0,
                            lsubst: m_ls,
                            spine: tail_sp,
                            spine_len: tail_len as u32,
                        };
                    }
                    let mut r_env = m_env;
                    let mut r_env_len = compute_env_len(tc, m_env);
                    let mut dummy_val: Option<ValId> = None;
                    let mut get_dummy = |tc: &mut TcState<'_>| -> ValId {
                        *dummy_val.get_or_insert_with(|| {
                            alloc_val_mode::<INTERN>(tc, NbeVal::Sort(LevelId::ZERO))
                        })
                    };
                    match fields {
                        RecFields::None => {}
                        RecFields::One(v) => {
                            let fv = if (info.used_fields & 1) != 0 {
                                v
                            } else {
                                get_dummy(tc)
                            };
                            r_env_len += 1;
                            r_env = alloc_env_mode::<INTERN>(
                                tc,
                                NbeEnvFrame {
                                    val: fv,
                                    prev: r_env,
                                    len: r_env_len,
                                },
                            );
                        }
                        RecFields::ValBufRange(s, e) => {
                            for (i, buf_idx) in (s..e).enumerate() {
                                let used = i >= 64 || ((info.used_fields >> i) & 1) != 0;
                                let fv = if used {
                                    tc.scratch.val_buf[buf_idx]
                                } else {
                                    get_dummy(tc)
                                };
                                r_env_len += 1;
                                r_env = alloc_env_mode::<INTERN>(
                                    tc,
                                    NbeEnvFrame {
                                        val: fv,
                                        prev: r_env,
                                        len: r_env_len,
                                    },
                                );
                            }
                        }
                    }
                    let ih_val = if info.ih_used {
                        let rec_field_val = match fields {
                            RecFields::One(v) => v,
                            RecFields::ValBufRange(s, _) => {
                                tc.scratch.val_buf[s + rec_field_idx as usize]
                            }
                            RecFields::None => {
                                unreachable!("SingleRecMinor requires at least 1 field")
                            }
                        };
                        alloc_single_rec_ih::<INTERN>(
                            tc,
                            rec,
                            const_ls,
                            args_start,
                            prefix_count,
                            rec_field_val,
                            alloc_delta,
                            val_app_memo,
                        )
                    } else {
                        get_dummy(tc)
                    };
                    r_env_len += 1;
                    r_env = alloc_env_mode::<INTERN>(
                        tc,
                        NbeEnvFrame {
                            val: ih_val,
                            prev: r_env,
                            len: r_env_len,
                        },
                    );
                    return RecStep::EvalEnv {
                        expr: info.body,
                        env: r_env,
                        env_len: r_env_len,
                        lsubst: m_ls,
                        spine: tail_sp,
                        spine_len: tail_len as u32,
                    };
                }
            }
            let rec_field_val = match fields {
                RecFields::One(v) => v,
                RecFields::ValBufRange(s, _) => tc.scratch.val_buf[s + rec_field_idx as usize],
                RecFields::None => unreachable!("SingleRecMinor requires at least 1 field"),
            };
            let rec_val = alloc_single_rec_ih::<INTERN>(
                tc,
                rec,
                const_ls,
                args_start,
                prefix_count,
                rec_field_val,
                alloc_delta,
                val_app_memo,
            );
            let mut sp =
                push_spine_from_val_slice_mode::<INTERN>(tc, EMPTY_SPINE, tail_start, args_end);
            sp = alloc_spine_mode::<INTERN>(
                tc,
                NbeSpine {
                    arg: rec_val,
                    prev: sp,
                },
            );
            match fields {
                RecFields::None => {}
                RecFields::One(v) => {
                    sp = alloc_spine_mode::<INTERN>(tc, NbeSpine { arg: v, prev: sp });
                }
                RecFields::ValBufRange(s, e) => {
                    sp = push_spine_from_val_slice_mode::<INTERN>(tc, sp, s, e);
                }
            }
            RecStep::ApplyVal {
                val: minor_val,
                spine: sp,
                spine_len: field_count as u32 + 1 + tail_len as u32,
            }
        }
        FastRecRule::GeneralPeeled {
            total_lams,
            body,
            body_has_lparam,
        } => {
            let lsubst = if body_has_lparam {
                let lp = tc
                    .scratch
                    .nbe_levels
                    .intern_names_as_levels(&rec.level_params);
                tc.scratch.nbe_levels.intern_subst(lp, const_ls)
            } else {
                EMPTY_LEVEL_SUBST
            };
            let mut r_env = EMPTY_ENV;
            let mut r_env_len = 0u32;
            for i in 0..prefix_count {
                r_env_len += 1;
                let v = tc.scratch.val_buf[args_start + i];
                r_env = alloc_env_mode::<INTERN>(
                    tc,
                    NbeEnvFrame {
                        val: v,
                        prev: r_env,
                        len: r_env_len,
                    },
                );
            }
            match fields {
                RecFields::None => {}
                RecFields::One(v) => {
                    r_env_len += 1;
                    r_env = alloc_env_mode::<INTERN>(
                        tc,
                        NbeEnvFrame {
                            val: v,
                            prev: r_env,
                            len: r_env_len,
                        },
                    );
                }
                RecFields::ValBufRange(s, e) => {
                    for i in s..e {
                        r_env_len += 1;
                        let v = tc.scratch.val_buf[i];
                        r_env = alloc_env_mode::<INTERN>(
                            tc,
                            NbeEnvFrame {
                                val: v,
                                prev: r_env,
                                len: r_env_len,
                            },
                        );
                    }
                }
            }
            debug_assert_eq!(r_env_len, total_lams as u32);
            let tail_sp =
                push_spine_from_val_slice_mode::<INTERN>(tc, EMPTY_SPINE, tail_start, args_end);
            RecStep::EvalEnv {
                expr: body,
                env: r_env,
                env_len: r_env_len,
                lsubst,
                spine: tail_sp,
                spine_len: tail_len as u32,
            }
        }
        FastRecRule::Plain { rhs, has_lparam } => {
            let lsubst = if has_lparam {
                let lp = tc
                    .scratch
                    .nbe_levels
                    .intern_names_as_levels(&rec.level_params);
                tc.scratch.nbe_levels.intern_subst(lp, const_ls)
            } else {
                EMPTY_LEVEL_SUBST
            };
            let mut sp =
                push_spine_from_val_slice_mode::<INTERN>(tc, EMPTY_SPINE, tail_start, args_end);
            let nf = match fields {
                RecFields::None => 0usize,
                RecFields::One(v) => {
                    sp = alloc_spine_mode::<INTERN>(tc, NbeSpine { arg: v, prev: sp });
                    1
                }
                RecFields::ValBufRange(s, e) => {
                    sp = push_spine_from_val_slice_mode::<INTERN>(tc, sp, s, e);
                    e - s
                }
            };
            sp = push_spine_from_val_slice_mode::<INTERN>(
                tc,
                sp,
                args_start,
                args_start + prefix_count,
            );
            RecStep::Reduced {
                rule_rhs: rhs,
                lsubst,
                spine: sp,
                spine_len: (prefix_count + nf + tail_len) as u32,
            }
        }
    }
}

/// Fuse the wrapper's beta step with the existing literal Nat recursor rule.
/// Only the Full evaluator calls this after checking the wrapper's safety,
/// visibility and universe arity. The wrapper forwards its single universe,
/// so the recursor cannot trigger a monomorphic native Nat operation.
pub(super) fn try_nat_cases(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    rec_name: NameId,
    spine: SpineId,
    spine_len: u32,
) -> Option<EvalState> {
    if spine_len < 4 || !tc.temp_inds.is_empty() {
        return None;
    }
    let major = *tc.nbe.get_spine(tc.nbe.get_spine(spine).prev);
    let NbeVal::LitNatSmall(n) = *tc.nbe.get_val(major.arg) else {
        return None;
    };
    let rec = env.get_rec(tc.decl_cutoff, rec_name)?;
    let [z, s] = rec.rules.as_ref() else {
        return None;
    };
    if rec.name != rec_name
        || rec.k
        || rec.is_unsafe
        || rec.num_params != 0
        || rec.num_motives != 1
        || rec.num_minors != 2
        || rec.num_indices != 0
        || rec.level_params.len() != 1
        || rec.all.as_ref() != [env.well_known.nat?]
        || z.ctor != env.well_known.nat_zero?
        || z.nfields != 0
        || s.ctor != env.well_known.nat_succ?
        || s.nfields != 1
        || env.quot_lift(tc.decl_cutoff) == Some(rec_name)
        || env.quot_ind(tc.decl_cutoff) == Some(rec_name)
    {
        return None;
    }
    // Verify the same rule bodies used by generic iota reduction. A recursor
    // with the right constructor names alone is insufficient.
    if !matches!(
        get_or_analyze_fast_rec_rule(env, tc, rec, 0),
        FastRecRule::DirectMinor {
            minor_arg_idx: 1,
            field_count: 0
        }
    ) || !matches!(
        get_or_analyze_fast_rec_rule(env, tc, rec, 1),
        FastRecRule::SingleRecMinor {
            minor_arg_idx: 2,
            field_count: 1,
            rec_field_idx: 0,
        }
    ) {
        return None;
    }
    let zero = *tc.nbe.get_spine(major.prev);
    let succ = *tc.nbe.get_spine(zero.prev);
    // The recursive hypothesis is unused. Forward the remaining arguments
    // unchanged after selecting zero or applying the successor to n-1.
    if n == 0 {
        Some(EvalState::ApplySpine {
            val: zero.arg,
            spine: succ.prev,
            spine_len: spine_len - 4,
        })
    } else {
        let pred = tc.nbe.alloc_small_nat(n - 1);
        let spine = tc.nbe.alloc_spine(NbeSpine {
            arg: pred,
            prev: succ.prev,
        });
        Some(EvalState::ApplySpine {
            val: succ.arg,
            spine,
            spine_len: spine_len - 3,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_reduce_recursor_with_major<'a, const INTERN: bool>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    rec: &RecursorInfo,
    const_ls: LevelSliceId,
    args: ValSliceRef,
    major_idx: usize,
    major_val: ValId,
    alloc_delta: DeltaMode,
    allow_infer_eta: bool,
    val_app_memo: &mut AppMemo,
) -> Result<RecStep, KernelError> {
    let prefix_count = (rec.num_params + rec.num_motives + rec.num_minors) as usize;
    let major_copy = *tc.nbe.get_val(major_val);

    // Case A: major is a constructor matching a rule in `rec.rules`
    if let NbeVal::ConstLazy {
        name: c_name,
        spine: c_spine,
        ..
    } = major_copy
    {
        if let Some(ctor) = env.get_ctor(tc.decl_cutoff, c_name) {
            let expected_c_len = (ctor.num_params + ctor.num_fields) as usize;
            let c_mark = tc.scratch.val_buf.len();
            let mut cur_sp = c_spine;
            while cur_sp != EMPTY_SPINE {
                let node = *tc.nbe.get_spine(cur_sp);
                tc.scratch.val_buf.push(node.arg);
                cur_sp = node.prev;
            }
            let c_len = tc.scratch.val_buf.len() - c_mark;
            if c_len == expected_c_len {
                if let Some((rule_idx, _)) = rec
                    .rules
                    .iter()
                    .enumerate()
                    .find(|(_, r)| r.ctor == c_name && r.nfields == ctor.num_fields)
                {
                    let f_start = c_mark + ctor.num_params as usize;
                    let f_end = c_mark + c_len;
                    let fields = if f_start == f_end {
                        RecFields::None
                    } else if f_end - f_start == 1 {
                        RecFields::One(tc.scratch.val_buf[f_start])
                    } else {
                        RecFields::ValBufRange(f_start, f_end)
                    };
                    let step = dispatch_fast_rec_rule::<INTERN>(
                        env,
                        tc,
                        rec,
                        rule_idx,
                        const_ls,
                        args,
                        prefix_count,
                        major_idx,
                        fields,
                        alloc_delta,
                        Some(val_app_memo),
                    );
                    tc.scratch.val_buf.truncate(c_mark);
                    return Ok(step);
                }
            }
            tc.scratch.val_buf.truncate(c_mark);
        }
    }

    // Case B: major is `LitNatSmall` or `LitNatBig` and `Nat` is in `rec.all`.
    if matches!(major_copy, NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_))
        && env
            .well_known
            .nat
            .is_some_and(|nat_n| rec.all.contains(&nat_n))
    {
        match major_copy {
            NbeVal::LitNatSmall(0) => {
                if let Some(zero_name) = env.well_known.nat_zero {
                    if let Some((rule_idx, _)) = rec
                        .rules
                        .iter()
                        .enumerate()
                        .find(|(_, r)| r.ctor == zero_name && r.nfields == 0)
                    {
                        return Ok(dispatch_fast_rec_rule::<INTERN>(
                            env,
                            tc,
                            rec,
                            rule_idx,
                            const_ls,
                            args,
                            prefix_count,
                            major_idx,
                            RecFields::None,
                            alloc_delta,
                            Some(val_app_memo),
                        ));
                    }
                }
            }
            NbeVal::LitNatSmall(n) => {
                if let Some(succ_name) = env.well_known.nat_succ {
                    if let Some((rule_idx, _)) = rec
                        .rules
                        .iter()
                        .enumerate()
                        .find(|(_, r)| r.ctor == succ_name && r.nfields == 1)
                    {
                        let pred_val = alloc_val_mode::<INTERN>(tc, NbeVal::LitNatSmall(n - 1));
                        return Ok(dispatch_fast_rec_rule::<INTERN>(
                            env,
                            tc,
                            rec,
                            rule_idx,
                            const_ls,
                            args,
                            prefix_count,
                            major_idx,
                            RecFields::One(pred_val),
                            alloc_delta,
                            Some(val_app_memo),
                        ));
                    }
                }
            }
            NbeVal::LitNatBig(idx) => {
                if let Some(succ_name) = env.well_known.nat_succ {
                    if let Some((rule_idx, _)) = rec
                        .rules
                        .iter()
                        .enumerate()
                        .find(|(_, r)| r.ctor == succ_name && r.nfields == 1)
                    {
                        let pred = &tc.scratch.big_nats[idx as usize] - 1u64;
                        let pred_val = alloc_big_nat_val_mode::<INTERN>(tc, pred);
                        return Ok(dispatch_fast_rec_rule::<INTERN>(
                            env,
                            tc,
                            rec,
                            rule_idx,
                            const_ls,
                            args,
                            prefix_count,
                            major_idx,
                            RecFields::One(pred_val),
                            alloc_delta,
                            Some(val_app_memo),
                        ));
                    }
                }
            }
            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => {}
        }
    }

    // Case C: major is `LitStr` and `String` is in `rec.all`.
    if let NbeVal::LitStr(str_expr) = major_copy {
        if env
            .well_known
            .string
            .is_some_and(|str_n| rec.all.contains(&str_n))
        {
            if let Some(expanded) = expand_lit_str(env, tc, str_expr) {
                return Ok(RecStep::ExpandLitStr(expanded));
            }
        }
    }

    // Case D: K-like reduction (`rec.k == true`, Defense #5).
    if allow_infer_eta {
        if let Some(step) = try_k_like_rec_step::<INTERN>(
            env,
            tc,
            rec,
            const_ls,
            args,
            major_idx,
            major_val,
            alloc_delta,
        )? {
            return Ok(step);
        }
    }

    // Case E: Structure-Eta on recursor major premise (`ind_meta.structure_eta.can_apply_at_runtime`).
    if allow_infer_eta {
        if let Some((ind_name, nf)) = try_structure_eta_recursor(env, tc, rec, const_ls, major_val)?
        {
            let f_mark = tc.scratch.val_buf.len();
            for i in 0..nf {
                let fv = alloc_projection_mode::<INTERN>(tc, ind_name, i, major_val, EMPTY_SPINE);
                tc.scratch.val_buf.push(fv);
            }
            let f_end = tc.scratch.val_buf.len();
            let fields = if f_mark == f_end {
                RecFields::None
            } else if f_end - f_mark == 1 {
                RecFields::One(tc.scratch.val_buf[f_mark])
            } else {
                RecFields::ValBufRange(f_mark, f_end)
            };
            let step = dispatch_fast_rec_rule::<INTERN>(
                env,
                tc,
                rec,
                0,
                const_ls,
                args,
                prefix_count,
                major_idx,
                fields,
                alloc_delta,
                Some(val_app_memo),
            );
            tc.scratch.val_buf.truncate(f_mark);
            return Ok(step);
        }
    }

    Ok(RecStep::Stuck)
}

#[inline]
pub(super) fn const_levels_equiv_to_slice(
    pool: &mut ExprPool<'_>,
    const_expr: ExprId,
    expected: &[LevelId],
) -> Result<bool, KernelError> {
    let ls = pool
        .get_const_levels(const_expr)
        .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid Const level slice"))?;
    if ls.len() != expected.len() {
        return Ok(false);
    }
    if ls == expected {
        return Ok(true);
    }
    let n = ls.len();
    if n <= 16 {
        let mut arr = [LevelId::ZERO; 16];
        arr[..n].copy_from_slice(ls);
        Ok(pool.levels.is_equiv_slice(&arr[..n], expected))
    } else {
        let ls_vec = ls.to_vec();
        Ok(pool.levels.is_equiv_slice(&ls_vec, expected))
    }
}

#[inline]
pub(crate) fn two_consts_levels_equiv(
    pool: &mut ExprPool<'_>,
    c1: ExprId,
    c2: ExprId,
) -> Result<bool, KernelError> {
    let ls1 = pool
        .get_const_levels(c1)
        .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid Const level slice"))?;
    let ls2 = pool
        .get_const_levels(c2)
        .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid Const level slice"))?;
    if ls1.len() != ls2.len() {
        return Ok(false);
    }
    if ls1 == ls2 {
        return Ok(true);
    }
    let n = ls1.len();
    if n <= 16 {
        let mut a1 = [LevelId::ZERO; 16];
        let mut a2 = [LevelId::ZERO; 16];
        a1[..n].copy_from_slice(ls1);
        a2[..n].copy_from_slice(ls2);
        Ok(pool.levels.is_equiv_slice(&a1[..n], &a2[..n]))
    } else {
        let v1 = ls1.to_vec();
        let v2 = ls2.to_vec();
        Ok(pool.levels.is_equiv_slice(&v1, &v2))
    }
}

/// Structure-Eta reduction for a non-constructor recursor major premise,
/// matching Lean 4 `type_checker.cpp::reduce_recursor` (`to_ctor_when_structure`).
///
/// Resolves the major premise's structure inductive from `rec.rules[0].ctor` (not `rec.all[0]`),
/// so auxiliary recursors of nested/mutual inductives (e.g. `Trie.rec_2` for nested `Array`/`Prod`)
/// also eta-expand structure majors.
/// Strictly gated on `ind_meta.structure_eta.eligible` (single non-nested, single ctor,
/// `num_indices == 0`, `!is_rec`, `!level_is_zero(result_level)`) AND runtime
/// `!is_prop(whnf(infer_type(major)?)?)`.
pub(super) fn try_structure_eta_recursor<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    rec: &RecursorInfo,
    rec_ls: LevelSliceId,
    major_val: ValId,
) -> Result<Option<(NameId, u32)>, KernelError> {
    if rec.rules.len() != 1 {
        return Ok(None);
    }
    let rule = &rec.rules[0];
    let Some(ctor_info) = env.get_ctor(tc.decl_cutoff, rule.ctor) else {
        return Ok(None);
    };
    let ind_name = ctor_info.indep_ind;
    let Some(ind_meta) = env.get_ind_meta(tc.decl_cutoff, ind_name) else {
        return Ok(None);
    };
    if !ind_meta.structure_eta.eligible {
        return Ok(None);
    }
    let Some(ctor_name) = ind_meta.structure_eta.ctor_name else {
        return Ok(None);
    };
    if rule.ctor != ctor_name || rule.nfields != ind_meta.structure_eta.num_fields {
        return Ok(None);
    }

    let major_expr = readback_val(env, tc, major_val)?;
    if tc
        .pool
        .get_expr(major_expr)
        .is_some_and(|h| h.loose_bvar_range != 0)
    {
        return Ok(None);
    }

    let major_ty = infer::infer_type(env, tc, major_expr)?;
    let major_ty_w = whnf(env, tc, major_ty)?;
    let major_ty_whnf = tc.pool.strip_mdata(major_ty_w);
    let expr_mark = tc.scratch.expr_buf.len();
    let m_head = unwrap_app_spine_into(&tc.pool, major_ty_whnf, &mut tc.scratch.expr_buf)?;
    let m_args_len = tc.scratch.expr_buf.len() - expr_mark;
    tc.scratch.expr_buf.truncate(expr_mark);
    let Some(mh) = tc.pool.get_expr(m_head) else {
        return Ok(None);
    };
    if mh.tag != ExprTag::Const
        || NameId(mh.a) != ind_name
        || m_args_len != ind_meta.num_params as usize
    {
        return Ok(None);
    }

    if rec.all.len() == 1 && rec.all[0] == ind_name {
        let rec_view = tc.scratch.nbe_levels.get_levels(rec_ls);
        let rec_levels = rec_view.as_slice();
        let expected_ind_levels: &[LevelId] = if rec_levels.len() == ind_meta.level_params.len() + 1
        {
            &rec_levels[1..]
        } else if rec_levels.len() == ind_meta.level_params.len() {
            rec_levels
        } else {
            return Ok(None);
        };
        if !const_levels_equiv_to_slice(&mut tc.pool, m_head, expected_ind_levels)? {
            return Ok(None);
        }
    }

    let inst_is_prop = infer::is_prop(env, tc, major_ty_whnf)?;
    if !ind_meta.structure_eta.can_apply_at_runtime(inst_is_prop) {
        return Ok(None);
    }

    Ok(Some((ind_name, rule.nfields)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KLikeResult {
    /// Major type matches the unique nullary constructor's type: K-like reduction applies.
    Reduced,
    /// Major is closed, its WHNF type has the right inductive head/levels and matching
    /// parameters, and at least one index is not defeq to the unique constructor's index.
    /// By subject reduction, no well-typed major can reduce to that constructor.
    DefiniteStuck,
    /// Inconclusive (open term, ill-typed/non-inductive head, or parameter mismatch):
    /// fall back to evaluating `major`.
    Inconclusive,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_k_like_rec_step<'a, const INTERN: bool>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    rec: &RecursorInfo,
    const_ls: LevelSliceId,
    args: ValSliceRef,
    major_idx: usize,
    major_val: ValId,
    alloc_delta: DeltaMode,
) -> Result<Option<RecStep>, KernelError> {
    if !is_k_like_shape(rec) {
        return Ok(None);
    }
    let param_slice = ValSliceRef {
        start: args.start,
        len: rec.num_params,
    };
    match try_k_like_reduction(env, tc, rec, const_ls, param_slice, major_val)? {
        KLikeResult::Reduced => {}
        KLikeResult::DefiniteStuck => return Ok(Some(RecStep::Stuck)),
        KLikeResult::Inconclusive => return Ok(None),
    }
    let prefix_count = (rec.num_params + rec.num_motives + rec.num_minors) as usize;
    Ok(Some(dispatch_fast_rec_rule::<INTERN>(
        env,
        tc,
        rec,
        0,
        const_ls,
        args,
        prefix_count,
        major_idx,
        RecFields::None,
        alloc_delta,
        None,
    )))
}

/// Strict K-like reduction guard (Defense #5):
/// - `rec.k == true` (1 inductive, 1 zero-field constructor)
/// - Infer `major_ty = whnf(infer_type(major)?)` and `ctor_ty = whnf(infer_type(ctor params)?)`
/// - Both must unwrap to `Const(I, ls)` with `I == rec.all[0]` and equivalent levels
/// - Check `is_def_eq(m_arg, c_arg)?` for EVERY index (and param) argument!
pub(super) fn try_k_like_reduction<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    rec: &RecursorInfo,
    rec_ls: LevelSliceId,
    param_slice: ValSliceRef,
    major_val: ValId,
) -> Result<KLikeResult, KernelError> {
    if rec.rules.len() != 1 || rec.rules[0].nfields != 0 || rec.all.len() != 1 {
        return Ok(KLikeResult::Inconclusive);
    }
    let ind_name = rec.all[0];
    let ctor_name = rec.rules[0].ctor;
    let Some(ctor_info) = env.get_ctor(tc.decl_cutoff, ctor_name) else {
        return Ok(KLikeResult::Inconclusive);
    };

    let mut ctor_app = {
        let rec_view = tc.scratch.nbe_levels.get_levels(rec_ls);
        let rec_levels = rec_view.as_slice();
        let ctor_levels: &[LevelId] = if rec_levels.len() == ctor_info.level_params.len() + 1 {
            &rec_levels[1..]
        } else if rec_levels.len() == ctor_info.level_params.len() {
            rec_levels
        } else {
            return Err(KernelError::new(
                "CONST_LEVEL_ARITY",
                "bad recursor level arity in K-like reduction",
            ));
        };
        tc.pool.mk_const(ctor_name, ctor_levels)
    };
    let major_expr = readback_val(env, tc, major_val)?;
    if tc
        .pool
        .get_expr(major_expr)
        .is_some_and(|h| h.loose_bvar_range != 0)
    {
        // Open term from positivity check: cannot call `infer_type`.
        return Ok(KLikeResult::Inconclusive);
    }

    for i in 0..param_slice.len as usize {
        let pv = tc.scratch.val_buf[param_slice.start as usize + i];
        let pe = readback_val(env, tc, pv)?;
        if tc
            .pool
            .get_expr(pe)
            .is_some_and(|h| h.loose_bvar_range != 0)
        {
            return Ok(KLikeResult::Inconclusive);
        }
        ctor_app = tc.pool.mk_app(ctor_app, pe);
    }

    let major_ty = infer::infer_type(env, tc, major_expr)?;
    let major_ty_w = whnf(env, tc, major_ty)?;
    let major_ty_whnf = tc.pool.strip_mdata(major_ty_w);
    let ctor_ty = infer::infer_type(env, tc, ctor_app)?;
    let ctor_ty_w = whnf(env, tc, ctor_ty)?;
    let ctor_ty_whnf = tc.pool.strip_mdata(ctor_ty_w);

    let m_mark = tc.scratch.expr_buf.len();
    let mut index_mismatch_span: Option<(usize, usize)> = None;
    let res = try_k_like_compare_types(
        env,
        tc,
        rec,
        ind_name,
        major_ty_whnf,
        ctor_ty_whnf,
        m_mark,
        &mut index_mismatch_span,
    );
    let out = match res {
        Ok(true) => Ok(KLikeResult::Reduced),
        Ok(false) => {
            if let Some((c_mark, np)) = index_mismatch_span {
                // Head, arity, and universe levels matched, and an index failed defeq.
                // Confirm parameters match as well before concluding `DefiniteStuck`.
                let mut params_res: Result<bool, KernelError> = Ok(true);
                for r in 0..np {
                    let ma = tc.scratch.expr_buf[m_mark + r];
                    let ca = tc.scratch.expr_buf[c_mark + r];
                    if ma != ca {
                        match defeq::is_def_eq(env, tc, ma, ca) {
                            Ok(true) => {}
                            Ok(false) => {
                                params_res = Ok(false);
                                break;
                            }
                            Err(e) => {
                                params_res = Err(e);
                                break;
                            }
                        }
                    }
                }
                params_res.map(|matched| {
                    if matched {
                        KLikeResult::DefiniteStuck
                    } else {
                        KLikeResult::Inconclusive
                    }
                })
            } else {
                Ok(KLikeResult::Inconclusive)
            }
        }
        Err(e) => Err(e),
    };
    tc.scratch.expr_buf.truncate(m_mark);
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_k_like_compare_types<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    rec: &RecursorInfo,
    ind_name: NameId,
    major_ty_whnf: ExprId,
    ctor_ty_whnf: ExprId,
    m_mark: usize,
    index_mismatch_span: &mut Option<(usize, usize)>,
) -> Result<bool, KernelError> {
    let m_head = unwrap_app_spine_into(&tc.pool, major_ty_whnf, &mut tc.scratch.expr_buf)?;
    let c_mark = tc.scratch.expr_buf.len();
    let m_len = c_mark - m_mark;
    let c_head = unwrap_app_spine_into(&tc.pool, ctor_ty_whnf, &mut tc.scratch.expr_buf)?;
    let c_len = tc.scratch.expr_buf.len() - c_mark;

    let (Some(mh), Some(ch)) = (tc.pool.get_expr(m_head), tc.pool.get_expr(c_head)) else {
        return Ok(false);
    };
    if mh.tag != ExprTag::Const
        || ch.tag != ExprTag::Const
        || NameId(mh.a) != ind_name
        || NameId(ch.a) != ind_name
        || m_len != c_len
    {
        return Ok(false);
    }

    if !two_consts_levels_equiv(&mut tc.pool, m_head, c_head)? {
        return Ok(false);
    }

    let np = (rec.num_params as usize).min(m_len);
    *index_mismatch_span = Some((c_mark, np));
    for r in np..m_len {
        let ma = tc.scratch.expr_buf[m_mark + r];
        let ca = tc.scratch.expr_buf[c_mark + r];
        if !defeq::is_def_eq(env, tc, ma, ca)? {
            return Ok(false);
        }
    }
    *index_mismatch_span = None;
    for r in 0..np {
        let ma = tc.scratch.expr_buf[m_mark + r];
        let ca = tc.scratch.expr_buf[c_mark + r];
        if !defeq::is_def_eq(env, tc, ma, ca)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline]
pub(super) fn bool_const_val(env: &KernelEnv<'_>, tc: &mut TcState<'_>, b: bool) -> Option<ValId> {
    let b_name = if b {
        env.well_known.bool_true?
    } else {
        env.well_known.bool_false?
    };
    if !env.is_registered(tc.decl_cutoff, b_name) {
        return None;
    }
    Some(tc.nbe.alloc_val(NbeVal::ConstLazy {
        name: b_name,
        levels: EMPTY_LEVEL_SLICE,
        spine: EMPTY_SPINE,
    }))
}

/// Fuse only directly adjacent, saturated native operations at full delta.
/// Both registrations have already been checked by ApplyConst. Do not
/// cross memo frames or consume a pending application on either operator.
fn masked_shift_result(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    a: &BigUint,
    shift: u64,
    stack: &mut Vec<WhnfFrame>,
) -> Option<BigUint> {
    let WhnfFrame::NatBinOp1 {
        op: NativeNatBinOp::Land,
        other_arg,
        arg1_first: false,
        trailing: FrameArgs(0),
        prev_delta: DeltaMode::Full,
        ..
    } = stack.last()? else {
        return None;
    };
    let result = match val_as_nat_arg(tc, env, *other_arg)? {
        NatArg::Small(mask) => BigUint::from(big_shr_to_u64(a, shift) & mask),
        NatArg::Big(id) => crate::kernel::nat_fast::masked_shr(
            a, shift, &tc.scratch.big_nats[id as usize],
        )?,
    };
    stack.pop();
    Some(result)
}

pub(super) enum NativeNatEval {
    Reduced(ValId),
    /// Exceeded `MAX_NAT_RESULT_BITS` (DoS/OOM cap): stay stuck without retrying or delta-unfolding.
    CapExceeded,
    /// Cannot natively evaluate (e.g. `Bool` constructors not registered): may fall back to `DeltaUnfold`.
    CannotEval,
}

#[inline]
pub(super) fn eval_native_nat_binop_args(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    op: NativeNatBinOp,
    (n0, v0): (NatArg, ValId),
    (n1, v1): (NatArg, ValId),
    factors: &mut SparseFactors,
    continuation: Option<&mut Vec<WhnfFrame>>,
) -> NativeNatEval {
    match op {
        NativeNatBinOp::Add => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => match a.checked_add(b) {
                Some(s) => NativeNatEval::Reduced(tc.nbe.alloc_small_nat(s)),
                None => NativeNatEval::Reduced(alloc_big_nat_val(
                    tc,
                    BigUint::from((a as u128) + (b as u128)),
                )),
            },
            (NatArg::Big(_), NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(0), NatArg::Big(_)) => NativeNatEval::Reduced(v1),
            (NatArg::Big(i), NatArg::Small(s)) | (NatArg::Small(s), NatArg::Big(i)) => {
                let res = {
                    let b = &tc.scratch.big_nats[i as usize];
                    if let Some(bv) = big_to_u128(b) {
                        if let Some(sum) = bv.checked_add(s as u128) {
                            BigUint::from(sum)
                        } else {
                            b + s
                        }
                    } else {
                        b + s
                    }
                };
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                let res = {
                    let a = &tc.scratch.big_nats[i0 as usize];
                    let b = &tc.scratch.big_nats[i1 as usize];
                    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                        if let Some(sum) = av.checked_add(bv) {
                            BigUint::from(sum)
                        } else {
                            a + b
                        }
                    } else {
                        a + b
                    }
                };
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
        },
        NativeNatBinOp::Sub => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(a.saturating_sub(b)))
            }
            (NatArg::Small(_), NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
            }
            (NatArg::Big(_), NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Big(i), NatArg::Small(s)) => {
                let b = &tc.scratch.big_nats[i as usize];
                if let Some(bv) = big_to_u128(b) {
                    return NativeNatEval::Reduced(alloc_nat_val(
                        tc,
                        NatVal::from_u128(bv - (s as u128)),
                    ));
                }
                let res = b - s;
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                let a = &tc.scratch.big_nats[i0 as usize];
                let b = &tc.scratch.big_nats[i1 as usize];
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return NativeNatEval::Reduced(alloc_nat_val(
                        tc,
                        NatVal::from_u128(av.saturating_sub(bv)),
                    ));
                }
                if i0 == i1 || a <= b {
                    NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
                } else {
                    let res = a - b;
                    NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
                }
            }
        },
        NativeNatBinOp::Mul => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => {
                let prod = (a as u128) * (b as u128);
                if prod <= u64::MAX as u128 {
                    NativeNatEval::Reduced(tc.nbe.alloc_small_nat(prod as u64))
                } else {
                    NativeNatEval::Reduced(alloc_big_nat_val(tc, BigUint::from(prod)))
                }
            }
            (NatArg::Small(0), _) | (_, NatArg::Small(0)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
            }
            (NatArg::Big(_), NatArg::Small(1)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(1), NatArg::Big(_)) => NativeNatEval::Reduced(v1),
            (NatArg::Big(i), NatArg::Small(s)) | (NatArg::Small(s), NatArg::Big(i)) => {
                let res = mul_big_small_ref(&tc.scratch.big_nats[i as usize], s);
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                let res = factors.mul(&tc.scratch.big_nats, i0, i1);
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
        },
        NativeNatBinOp::Div => match (n0, n1) {
            (_, NatArg::Small(0)) | (NatArg::Small(_), NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
            }
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(a / b))
            }
            (NatArg::Big(_), NatArg::Small(1)) => NativeNatEval::Reduced(v0),
            (NatArg::Big(i), NatArg::Small(s)) => {
                let a = &tc.scratch.big_nats[i as usize];
                if s.is_power_of_two() {
                    let sh = s.trailing_zeros() as u64;
                    let bits = a.bits();
                    if bits - sh <= 64 {
                        return NativeNatEval::Reduced(
                            tc.nbe.alloc_small_nat(big_shr_to_u64(a, sh)),
                        );
                    }
                    if bits - sh <= 128 {
                        let res = BigUint::from(big_shr_to_u128(a, sh));
                        return NativeNatEval::Reduced(alloc_big_nat_val(tc, res));
                    }
                    let res = a >> (sh as usize);
                    return NativeNatEval::Reduced(alloc_big_nat_val(tc, res));
                }
                if let Some(av) = big_to_u128(a) {
                    return NativeNatEval::Reduced(alloc_nat_val(
                        tc,
                        NatVal::from_u128(av / (s as u128)),
                    ));
                }
                let res = if s <= u32::MAX as u64 {
                    a / (s as u32)
                } else {
                    a / s
                };
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                if i0 == i1 {
                    return NativeNatEval::Reduced(tc.nbe.alloc_small_nat(1));
                }
                let a = &tc.scratch.big_nats[i0 as usize];
                let b = &tc.scratch.big_nats[i1 as usize];
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return NativeNatEval::Reduced(alloc_nat_val(tc, NatVal::from_u128(av / bv)));
                }
                if a < b {
                    NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
                } else {
                    let res = a / b;
                    NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
                }
            }
        },
        NativeNatBinOp::Mod => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(0)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(a))
            }
            (NatArg::Big(_), NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(a % b))
            }
            (NatArg::Small(_), NatArg::Big(_)) => NativeNatEval::Reduced(v0),
            (_, NatArg::Small(1)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
            }
            (NatArg::Big(i), NatArg::Small(s)) => {
                let r = big_rem_u64(&tc.scratch.big_nats[i as usize], s);
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(r))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                if i0 == i1 {
                    return NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0));
                }
                let a = &tc.scratch.big_nats[i0 as usize];
                let b = &tc.scratch.big_nats[i1 as usize];
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return NativeNatEval::Reduced(alloc_nat_val(tc, NatVal::from_u128(av % bv)));
                }
                if a < b {
                    NativeNatEval::Reduced(v0)
                } else {
                    let res = rem_big_ref(a, b);
                    NativeNatEval::Reduced(alloc_nat_val(tc, res))
                }
            }
        },
        NativeNatBinOp::Pow => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => {
                match NatVal::Small(a).checked_pow(&NatVal::Small(b)) {
                    Some(r) => NativeNatEval::Reduced(alloc_nat_val(tc, r)),
                    None => NativeNatEval::CapExceeded,
                }
            }
            (_, NatArg::Small(0)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(1))
            }
            (NatArg::Small(0), NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
            }
            (NatArg::Small(1), NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(1))
            }
            (NatArg::Big(_), NatArg::Small(1)) => NativeNatEval::Reduced(v0),
            (NatArg::Big(i), NatArg::Small(e_u64)) => {
                let Ok(e) = u32::try_from(e_u64) else {
                    return NativeNatEval::CapExceeded;
                };
                match pow_big_u32_ref(&tc.scratch.big_nats[i as usize], e) {
                    Some(res) => NativeNatEval::Reduced(alloc_big_nat_val(tc, res)),
                    None => NativeNatEval::CapExceeded,
                }
            }
            (_, NatArg::Big(_)) => NativeNatEval::CapExceeded,
        },
        NativeNatBinOp::Gcd => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(gcd_u64(a, b)))
            }
            (NatArg::Small(0), NatArg::Big(_)) => NativeNatEval::Reduced(v1),
            (NatArg::Big(_), NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(s), NatArg::Big(i)) | (NatArg::Big(i), NatArg::Small(s)) => {
                let r = big_rem_u64(&tc.scratch.big_nats[i as usize], s);
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(gcd_u64(s, r)))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                if i0 == i1 {
                    return NativeNatEval::Reduced(v0);
                }
                let res = {
                    let a = &tc.scratch.big_nats[i0 as usize];
                    let b = &tc.scratch.big_nats[i1 as usize];
                    if a == b {
                        return NativeNatEval::Reduced(v0);
                    }
                    gcd_big_ref(a, b)
                };
                NativeNatEval::Reduced(alloc_nat_val(tc, res))
            }
        },
        NativeNatBinOp::Land => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(a & b))
            }
            (NatArg::Small(s), NatArg::Big(i)) | (NatArg::Big(i), NatArg::Small(s)) => {
                let lo = tc.scratch.big_nats[i as usize]
                    .iter_u64_digits()
                    .next()
                    .unwrap_or(0);
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(s & lo))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                if i0 == i1 {
                    return NativeNatEval::Reduced(v0);
                }
                let a = &tc.scratch.big_nats[i0 as usize];
                let b = &tc.scratch.big_nats[i1 as usize];
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return NativeNatEval::Reduced(alloc_nat_val(tc, NatVal::from_u128(av & bv)));
                }
                let mut ia = a.iter_u64_digits();
                let mut ib = b.iter_u64_digits();
                let lo = ia.next().unwrap_or(0) & ib.next().unwrap_or(0);
                if ia.zip(ib).all(|(da, db)| (da & db) == 0) {
                    return NativeNatEval::Reduced(tc.nbe.alloc_small_nat(lo));
                }
                let res = a & b;
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
        },
        NativeNatBinOp::Lor => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(a | b))
            }
            (NatArg::Small(0), NatArg::Big(_)) => NativeNatEval::Reduced(v1),
            (NatArg::Big(_), NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(s), NatArg::Big(i)) | (NatArg::Big(i), NatArg::Small(s)) => {
                let res = {
                    let b = &tc.scratch.big_nats[i as usize];
                    if let Some(bv) = big_to_u128(b) {
                        BigUint::from(bv | (s as u128))
                    } else {
                        b | &BigUint::from(s)
                    }
                };
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                if i0 == i1 {
                    return NativeNatEval::Reduced(v0);
                }
                let res = &tc.scratch.big_nats[i0 as usize] | &tc.scratch.big_nats[i1 as usize];
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
        },
        NativeNatBinOp::Xor => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(a ^ b))
            }
            (NatArg::Small(0), NatArg::Big(_)) => NativeNatEval::Reduced(v1),
            (NatArg::Big(_), NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(s), NatArg::Big(i)) | (NatArg::Big(i), NatArg::Small(s)) => {
                let res = {
                    let b = &tc.scratch.big_nats[i as usize];
                    if let Some(bv) = big_to_u128(b) {
                        BigUint::from(bv ^ (s as u128))
                    } else {
                        b ^ &BigUint::from(s)
                    }
                };
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                if i0 == i1 {
                    return NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0));
                }
                let a = &tc.scratch.big_nats[i0 as usize];
                let b = &tc.scratch.big_nats[i1 as usize];
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return NativeNatEval::Reduced(alloc_nat_val(tc, NatVal::from_u128(av ^ bv)));
                }
                let mut ia = a.iter_u64_digits();
                let mut ib = b.iter_u64_digits();
                if ia.len() == ib.len() {
                    let lo = ia.next().unwrap_or(0) ^ ib.next().unwrap_or(0);
                    if ia.eq(ib) {
                        return NativeNatEval::Reduced(tc.nbe.alloc_small_nat(lo));
                    }
                }
                let res = a ^ b;
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
        },
        NativeNatBinOp::ShiftLeft => match (n0, n1) {
            (NatArg::Small(0), _) => {
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
            }
            (_, NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(a), NatArg::Small(s_u64)) => {
                let Ok(s_u32) = u32::try_from(s_u64) else {
                    return NativeNatEval::CapExceeded;
                };
                if s_u32 < 64 && a.leading_zeros() >= s_u32 {
                    NativeNatEval::Reduced(tc.nbe.alloc_small_nat(a << s_u32))
                } else {
                    match NatVal::Small(a).checked_shift_left(&NatVal::Small(s_u64)) {
                        Some(r) => NativeNatEval::Reduced(alloc_nat_val(tc, r)),
                        None => NativeNatEval::CapExceeded,
                    }
                }
            }
            (NatArg::Big(i), NatArg::Small(s_u64)) => {
                let Ok(s_u32) = u32::try_from(s_u64) else {
                    return NativeNatEval::CapExceeded;
                };
                match shift_left_big_u32_checked(&tc.scratch.big_nats[i as usize], s_u32) {
                    Some(res) => NativeNatEval::Reduced(alloc_big_nat_val(tc, res)),
                    None => NativeNatEval::CapExceeded,
                }
            }
            (_, NatArg::Big(_)) => NativeNatEval::CapExceeded,
        },
        NativeNatBinOp::ShiftRight => match (n0, n1) {
            (_, NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(a), NatArg::Small(s)) => {
                let res = if s >= 64 { 0 } else { a >> s };
                NativeNatEval::Reduced(tc.nbe.alloc_small_nat(res))
            }
            (_, NatArg::Big(_)) => NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0)),
            (NatArg::Big(i), NatArg::Small(s)) => {
                let a = &tc.scratch.big_nats[i as usize];
                let bits = a.bits();
                if s >= bits {
                    NativeNatEval::Reduced(tc.nbe.alloc_small_nat(0))
                } else if bits - s <= 64 {
                    NativeNatEval::Reduced(
                        tc.nbe.alloc_small_nat(big_shr_to_u64(a, s)),
                    )
                } else if bits - s <= 128 {
                    let res = BigUint::from(big_shr_to_u128(a, s));
                    NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
                } else {
                    if let Some(result) = continuation.and_then(|stack| {
                        masked_shift_result(env, tc, a, s, stack)
                    }) {
                        return NativeNatEval::Reduced(alloc_big_nat_val(tc, result));
                    }
                    let res = a >> (s as usize);
                    NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
                }
            }
        },
        NativeNatBinOp::Beq => {
            let b = match (n0, n1) {
                (NatArg::Small(a), NatArg::Small(b)) => a == b,
                (NatArg::Big(i0), NatArg::Big(i1)) => {
                    i0 == i1 || tc.scratch.big_nats[i0 as usize] == tc.scratch.big_nats[i1 as usize]
                }
                _ => false,
            };
            match bool_const_val(env, tc, b) {
                Some(val) => NativeNatEval::Reduced(val),
                None => NativeNatEval::CannotEval,
            }
        }
        NativeNatBinOp::Ble => {
            let b = match (n0, n1) {
                (NatArg::Small(a), NatArg::Small(b)) => a <= b,
                (NatArg::Small(_), NatArg::Big(_)) => true,
                (NatArg::Big(_), NatArg::Small(_)) => false,
                (NatArg::Big(i0), NatArg::Big(i1)) => {
                    i0 == i1 || tc.scratch.big_nats[i0 as usize] <= tc.scratch.big_nats[i1 as usize]
                }
            };
            match bool_const_val(env, tc, b) {
                Some(val) => NativeNatEval::Reduced(val),
                None => NativeNatEval::CannotEval,
            }
        }
    }
}

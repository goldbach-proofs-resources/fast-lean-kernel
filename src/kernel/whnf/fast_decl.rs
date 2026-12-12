use super::*;

// ============================================================================
// Worker-Local Pre-Analyzed Fast Dispatch (`FastDecl` & `FastRecRule`)
// ============================================================================

#[inline]
pub(super) fn get_or_analyze_fast_decl(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    decl_id: crate::types::DeclId,
    level_params: &[NameId],
    val_expr: ExprId,
) -> FastDecl {
    let arena_id = env.arena.arena_id();
    let mutation_epoch = env.arena.mutation_epoch();
    tc.scratch
        .nbe_fast_cache
        .ensure_arena(arena_id, mutation_epoch);
    let idx = decl_id.0 as usize;
    if idx < tc.scratch.nbe_fast_cache.decls.len() {
        if let Some(fd) = tc.scratch.nbe_fast_cache.decls[idx] {
            return fd;
        }
    }
    let fd = analyze_fast_decl(env, &tc.pool, decl_id, level_params, val_expr);
    if idx >= tc.scratch.nbe_fast_cache.decls.len() {
        tc.scratch.nbe_fast_cache.decls.resize(idx + 1, None);
    }
    tc.scratch.nbe_fast_cache.decls[idx] = Some(fd);
    fd
}

/// Bounded iterative computation of the exact free `BVar` bitmask (`0..64`) of `root`.
/// Returns `None` conservatively if `loose_bvar_range > 64`, `u16::MAX`, or node budget is exceeded.
pub(super) fn compute_expr_used_bvars(pool: &ExprPool<'_>, root: ExprId) -> Option<u64> {
    let root_hot = pool.get_expr(root)?;
    if root_hot.loose_bvar_range == 0 {
        return Some(0);
    }
    if root_hot.loose_bvar_range == u16::MAX || root_hot.loose_bvar_range > 64 {
        return None;
    }
    let mut stack = [(root, 0u32); 64];
    let mut sp = 1usize;
    let mut overflow: Vec<(ExprId, u32)> = Vec::new();
    let mut mask = 0u64;
    let mut budget = 2048usize;

    while sp > 0 || !overflow.is_empty() {
        if budget == 0 {
            return None;
        }
        budget -= 1;
        let (e, depth) = if let Some(item) = overflow.pop() {
            item
        } else {
            sp -= 1;
            stack[sp]
        };
        let hot = pool.get_expr(e)?;
        if hot.loose_bvar_range != u16::MAX && (hot.loose_bvar_range as u32) <= depth {
            continue;
        }
        let mut push = |child: ExprId, d: u32| {
            if sp < stack.len() && overflow.is_empty() {
                stack[sp] = (child, d);
                sp += 1;
            } else {
                overflow.push((child, d));
            }
        };
        match hot.tag {
            ExprTag::BVar => {
                if hot.a >= depth {
                    let free = hot.a - depth;
                    if free >= 64 {
                        return None;
                    }
                    mask |= 1u64 << free;
                }
            }
            ExprTag::App => {
                push(ExprId(hot.b), depth);
                push(ExprId(hot.a), depth);
            }
            ExprTag::Lam | ExprTag::ForallE => {
                push(ExprId(hot.b), depth + 1);
                push(ExprId(hot.a), depth);
            }
            ExprTag::LetE => {
                push(ExprId(hot.c), depth + 1);
                push(ExprId(hot.b), depth);
                push(ExprId(hot.a), depth);
            }
            ExprTag::Proj => {
                push(ExprId(hot.c), depth);
            }
            ExprTag::MData => {
                push(ExprId(hot.a), depth);
            }
            ExprTag::Sort | ExprTag::Const | ExprTag::FVar | ExprTag::LitNat | ExprTag::LitStr => {}
        }
    }
    Some(mask)
}

#[inline]
pub(crate) fn get_expr_used_bvars(tc: &mut TcState<'_>, expr: ExprId) -> Option<u64> {
    let hot = tc.pool.get_expr(expr)?;
    if hot.loose_bvar_range == 0 {
        return Some(0);
    }
    if hot.loose_bvar_range == u16::MAX || hot.loose_bvar_range > 64 {
        return None;
    }
    if (expr.0 & SCRATCH_EXPR_BIT) == 0 {
        tc.scratch
            .nbe_fast_cache
            .ensure_arena(tc.pool.arena().arena_id(), tc.pool.arena().mutation_epoch());
        if let Some(&cached) = tc.scratch.nbe_fast_cache.expr_used_bvars.get(&expr) {
            return cached;
        }
        let computed = compute_expr_used_bvars(&tc.pool, expr);
        tc.scratch
            .nbe_fast_cache
            .expr_used_bvars
            .insert(expr, computed);
        computed
    } else {
        compute_expr_used_bvars(&tc.pool, expr)
    }
}

#[inline]
pub(super) fn get_minor_lam_info(
    tc: &mut TcState<'_>,
    minor_expr: ExprId,
    field_count: u16,
) -> Option<MinorLamInfo> {
    let is_global = (minor_expr.0 & SCRATCH_EXPR_BIT) == 0;
    if is_global {
        tc.scratch
            .nbe_fast_cache
            .ensure_arena(tc.pool.arena().arena_id(), tc.pool.arena().mutation_epoch());
        if let Some(&cached) = tc
            .scratch
            .nbe_fast_cache
            .minor_lam_info
            .get(&(minor_expr, field_count))
        {
            return cached;
        }
    }
    let need = field_count as usize + 1;
    let mut cur = minor_expr;
    let mut peeled = 0usize;
    while peeled < need {
        cur = tc.pool.strip_mdata(cur);
        let Some(h) = tc.pool.get_expr(cur) else {
            break;
        };
        if h.tag == ExprTag::Lam {
            cur = ExprId(h.b);
            peeled += 1;
        } else {
            break;
        }
    }
    let info = if peeled == need {
        let body = tc.pool.strip_mdata(cur);
        let used = compute_expr_used_bvars(&tc.pool, body);
        let ih_used = used.is_none_or(|m| (m & 1) != 0);
        let used_fields = match used {
            None => u64::MAX,
            Some(m) => {
                let mut fmask = 0u64;
                let lim = (field_count as usize).min(64);
                for i in 0..lim {
                    let bv = (field_count as u32) - (i as u32);
                    if bv >= 64 || ((m >> bv) & 1) != 0 {
                        fmask |= 1u64 << i;
                    }
                }
                fmask
            }
        };
        Some(MinorLamInfo {
            body,
            ih_used,
            used_fields,
        })
    } else {
        None
    };
    if is_global {
        tc.scratch
            .nbe_fast_cache
            .minor_lam_info
            .insert((minor_expr, field_count), info);
    }
    info
}

#[inline]
pub(super) fn canonicalize_val_leaf(tc: &TcState<'_>, val: ValId) -> SmallValLeaf {
    match *tc.nbe.get_val(val) {
        NbeVal::LitNatSmall(n) => SmallValLeaf::Nat(n),
        NbeVal::Sort(l) => SmallValLeaf::Sort(l),
        NbeVal::ConstLazy {
            name,
            levels,
            spine: EMPTY_SPINE,
        } => SmallValLeaf::Const0(name, levels),
        NbeVal::Thunk { expr, lsubst, .. } => {
            let clean = tc.pool.strip_mdata(expr);
            if let Some(hot) = tc.pool.get_expr(clean) {
                if hot.loose_bvar_range == 0 && (hot.flags & expr_flags::HAS_FVAR) == 0 {
                    if hot.tag == ExprTag::Const && hot.c == 0 {
                        return SmallValLeaf::Const0(NameId(hot.a), EMPTY_LEVEL_SLICE);
                    }
                    if hot.tag == ExprTag::LitNat && hot.c == 0 {
                        let n = (hot.a as u64) | ((hot.b as u64) << 32);
                        return SmallValLeaf::Nat(n);
                    }
                    let ls = if (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0 {
                        lsubst
                    } else {
                        EMPTY_LEVEL_SUBST
                    };
                    return SmallValLeaf::ClosedThunk(clean, ls);
                }
            }
            SmallValLeaf::Val(val)
        }
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => SmallValLeaf::Val(val),
    }
}

#[inline]
pub(super) fn canonicalize_val_key(tc: &mut TcState<'_>, val: ValId) -> SmallValKey {
    let (tag, expr, env_id, lsubst) = match *tc.nbe.get_val(val) {
        NbeVal::Lam {
            expr, env, lsubst, ..
        } => (0u8, expr, env, lsubst),
        NbeVal::Pi { expr, env, lsubst } => (1u8, expr, env, lsubst),
        NbeVal::Thunk {
            expr, env, lsubst, ..
        } if tc
            .pool
            .get_expr(expr)
            .is_some_and(|h| h.loose_bvar_range > 0) =>
        {
            (2u8, expr, env, lsubst)
        }
        NbeVal::Sort(_) | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => return SmallValKey::Leaf(canonicalize_val_leaf(tc, val)),
    };
    let Some(hot) = tc.pool.get_expr(expr) else {
        return SmallValKey::Leaf(SmallValLeaf::Val(val));
    };
    if (hot.flags & expr_flags::HAS_FVAR) != 0 {
        return SmallValKey::Leaf(SmallValLeaf::Val(val));
    }
    let ls = if (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0 {
        lsubst
    } else {
        EMPTY_LEVEL_SUBST
    };
    let Some(mut mask) = get_expr_used_bvars(tc, expr) else {
        return SmallValKey::Leaf(SmallValLeaf::Val(val));
    };
    let n_used = mask.count_ones();
    if n_used == 0 {
        return SmallValKey::Closure0(tag, expr, ls);
    }
    if n_used > 2 {
        return SmallValKey::Leaf(SmallValLeaf::Val(val));
    }
    let idx0 = mask.trailing_zeros();
    mask &= mask - 1;
    let mut cur = env_id;
    let mut pos = 0u32;
    while pos < idx0 {
        if cur == EMPTY_ENV {
            return SmallValKey::Leaf(SmallValLeaf::Val(val));
        }
        cur = tc.nbe.get_env(cur).prev;
        pos += 1;
    }
    if cur == EMPTY_ENV {
        return SmallValKey::Leaf(SmallValLeaf::Val(val));
    }
    let leaf0 = canonicalize_val_leaf(tc, tc.nbe.get_env(cur).val);
    if n_used == 1 {
        return SmallValKey::Closure1(tag, expr, ls, leaf0);
    }
    let idx1 = mask.trailing_zeros();
    while pos < idx1 {
        if cur == EMPTY_ENV {
            return SmallValKey::Leaf(SmallValLeaf::Val(val));
        }
        cur = tc.nbe.get_env(cur).prev;
        pos += 1;
    }
    if cur == EMPTY_ENV {
        return SmallValKey::Leaf(SmallValLeaf::Val(val));
    }
    let leaf1 = canonicalize_val_leaf(tc, tc.nbe.get_env(cur).val);
    SmallValKey::Closure2(tag, expr, ls, leaf0, leaf1)
}

/// Returns `true` if `body` invokes a genuinely recursive inductive recursor (directly or within
/// 3 safe definition hops, e.g. `List.get?Internal -> List.brecOn -> List.brecOn.go -> List.rec`),
/// excluding non-recursive case-analysis wrappers (`Nat.casesOn`, `List.casesOn`, `_sparseCasesOn`)
/// whose recursive minor premises never reference their induction hypothesis.
pub(super) fn body_reaches_recursive_rec(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    mut expr: ExprId,
) -> bool {
    let mut hops = 0u8;
    let mut rev_args: Vec<ExprId> = Vec::new();
    for _ in 0..64 {
        expr = pool.strip_mdata(expr);
        let Some(hot) = pool.get_expr(expr) else {
            return false;
        };
        match hot.tag {
            ExprTag::App => {
                rev_args.push(pool.strip_mdata(ExprId(hot.b)));
                expr = ExprId(hot.a);
            }
            ExprTag::Proj | ExprTag::LetE => {
                rev_args.clear();
                expr = ExprId(hot.c);
            }
            ExprTag::Const => {
                let name = NameId(hot.a);
                if let Some(rec) = env.get_rec(cutoff, name) {
                    let is_rec_ind = !rec.k
                        && rec
                            .all
                            .first()
                            .copied()
                            .and_then(|ind| env.get_ind_meta(cutoff, ind))
                            .is_some_and(|m| m.is_rec);
                    if !is_rec_ind {
                        return false;
                    }
                    rev_args.reverse();
                    for rule in rec.rules.iter() {
                        match analyze_single_rec_rule(pool, rec, rule) {
                            FastRecRule::DirectMinor { .. } => {}
                            FastRecRule::SingleRecMinor {
                                minor_arg_idx,
                                field_count,
                                ..
                            } => {
                                let Some(&minor_expr) = rev_args.get(minor_arg_idx as usize) else {
                                    return true;
                                };
                                let need = field_count as usize + 1;
                                let mut cur = minor_expr;
                                let mut peeled = 0usize;
                                while peeled < need {
                                    cur = pool.strip_mdata(cur);
                                    let Some(h) = pool.get_expr(cur) else {
                                        break;
                                    };
                                    if h.tag == ExprTag::Lam {
                                        cur = ExprId(h.b);
                                        peeled += 1;
                                    } else {
                                        break;
                                    }
                                }
                                if peeled < need {
                                    return true;
                                }
                                let inner = pool.strip_mdata(cur);
                                if compute_expr_used_bvars(pool, inner).is_none_or(|m| (m & 1) != 0)
                                {
                                    return true;
                                }
                            }
                            FastRecRule::GeneralPeeled { .. } | FastRecRule::Plain { .. } => {
                                return true;
                            }
                        }
                    }
                    return false;
                }
                if hops >= 3 {
                    return false;
                }
                let Some(did) = env.get_registered(cutoff, name) else {
                    return false;
                };
                if let Decl::Definition {
                    val,
                    safety: DefinitionSafety::Safe,
                    ..
                } = env.arena.get_decl(did)
                {
                    hops += 1;
                    rev_args.clear();
                    let mut cur = pool.strip_mdata(*val);
                    for _ in 0..16 {
                        let Some(h) = pool.get_expr(cur) else {
                            return false;
                        };
                        if h.tag == ExprTag::Lam {
                            cur = pool.strip_mdata(ExprId(h.b));
                        } else {
                            break;
                        }
                    }
                    expr = cur;
                    continue;
                }
                return false;
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::MData | ExprTag::FVar => return false,
        }
    }
    false
}

/// Checks a definition's `val` expression (after peeling outer lambdas) to distinguish genuinely
/// recursive recursor bodies (`ih_used == true`) from non-recursive `casesOn` wrappers.
pub(crate) fn def_body_reaches_recursive_rec(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    cutoff: u32,
    val_expr: ExprId,
) -> bool {
    let mut cur = pool.strip_mdata(val_expr);
    for _ in 0..16 {
        let Some(h) = pool.get_expr(cur) else {
            return false;
        };
        if h.tag == ExprTag::Lam {
            cur = pool.strip_mdata(ExprId(h.b));
        } else {
            break;
        }
    }
    body_reaches_recursive_rec(env, pool, cutoff, cur)
}

#[inline]
fn minor_expr_ih_unused(pool: &ExprPool<'_>, minor: ExprId, need: usize) -> bool {
    let mut cur = minor;
    let mut peeled = 0usize;
    while peeled < need {
        cur = pool.strip_mdata(cur);
        let Some(h) = pool.get_expr(cur) else {
            return false;
        };
        if h.tag == ExprTag::Lam {
            cur = ExprId(h.b);
            peeled += 1;
        } else {
            return false;
        }
    }
    let inner = pool.strip_mdata(cur);
    compute_expr_used_bvars(pool, inner).is_some_and(|m| (m & 1) == 0)
}

/// Returns `true` when an applied recursor (`ConstLazy` / `MemoConst`) has non-recursive
/// minor premises (`ih` unused across every recursive rule, e.g., `Nat.casesOn`).
pub(crate) fn rec_val_is_non_recursive(
    tc: &TcState<'_>,
    rec: &crate::types::RecursorInfo,
    spine: SpineId,
) -> bool {
    if rec.k || spine == EMPTY_SPINE {
        return false;
    }
    let spine_len = super::compute_spine_len(tc, spine) as usize;
    for rule in rec.rules.iter() {
        match analyze_single_rec_rule(&tc.pool, rec, rule) {
            FastRecRule::DirectMinor { .. } => {}
            FastRecRule::SingleRecMinor {
                minor_arg_idx,
                field_count,
                ..
            } => {
                let idx = minor_arg_idx as usize;
                if idx >= spine_len {
                    return false;
                }
                let mut cur_sp = spine;
                for _ in 0..idx {
                    cur_sp = tc.nbe.get_spine(cur_sp).prev;
                }
                let minor_val = tc.nbe.get_spine(cur_sp).arg;
                let need = field_count as usize + 1;
                let ok = match *tc.nbe.get_val(minor_val) {
                    NbeVal::Lam { expr, .. } => lam_body(&tc.pool, expr)
                        .is_some_and(|body| minor_expr_ih_unused(&tc.pool, body, need - 1)),
                    NbeVal::Thunk { expr, .. } => minor_expr_ih_unused(&tc.pool, expr, need),
                    NbeVal::Sort(_) | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::MemoConst { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => false,
                };
                if !ok {
                    return false;
                }
            }
            FastRecRule::GeneralPeeled { .. } | FastRecRule::Plain { .. } => return false,
        }
    }
    true
}

/// Expression-level companion to `rec_val_is_non_recursive` for `ExprTag::App`.
pub(crate) fn rec_expr_is_non_recursive(
    pool: &ExprPool<'_>,
    rec: &crate::types::RecursorInfo,
    args: &[ExprId],
) -> bool {
    if rec.k || args.is_empty() {
        return false;
    }
    for rule in rec.rules.iter() {
        match analyze_single_rec_rule(pool, rec, rule) {
            FastRecRule::DirectMinor { .. } => {}
            FastRecRule::SingleRecMinor {
                minor_arg_idx,
                field_count,
                ..
            } => {
                let Some(&minor_expr) = args.get(minor_arg_idx as usize) else {
                    return false;
                };
                if !minor_expr_ih_unused(pool, minor_expr, field_count as usize + 1) {
                    return false;
                }
            }
            FastRecRule::GeneralPeeled { .. } | FastRecRule::Plain { .. } => return false,
        }
    }
    true
}

#[cold]
pub(super) fn analyze_fast_decl(
    env: &KernelEnv<'_>,
    pool: &ExprPool<'_>,
    decl_id: crate::types::DeclId,
    level_params: &[NameId],
    val_expr: ExprId,
) -> FastDecl {
    let meta = env.arena.get_decl_meta(decl_id);
    let tracked = (meta.lam_arity as usize).min(64);
    let clean_val = pool.strip_mdata(val_expr);
    if tracked == 0 {
        let has_lp = !level_params.is_empty()
            && pool
                .get_expr(clean_val)
                .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0);
        return FastDecl::ZeroArity {
            body: clean_val,
            body_has_lparam: has_lp,
        };
    }

    let mut body = clean_val;
    let mut peeled = 0usize;
    while peeled < tracked {
        let Some(bhot) = pool.get_expr(body) else {
            break;
        };
        if bhot.tag == ExprTag::Lam {
            body = pool.strip_mdata(ExprId(bhot.b));
            peeled += 1;
        } else {
            break;
        }
    }
    if peeled != tracked {
        let has_lp = !level_params.is_empty()
            && pool
                .get_expr(clean_val)
                .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0);
        return FastDecl::ZeroArity {
            body: clean_val,
            body_has_lparam: has_lp,
        };
    }

    let Some(bhot) = pool.get_expr(body) else {
        return FastDecl::PeeledBody {
            arity: peeled as u16,
            body,
            used_args: meta.used_args,
            body_has_lparam: false,
            memoize: false,
        };
    };

    // Pattern 1: Pure structure projection `fun a_0..a_{k-1} => Proj(S, f, a_{arg_idx})`.
    if bhot.tag == ExprTag::Proj {
        let inner = pool.strip_mdata(ExprId(bhot.c));
        if let Some(ih) = pool.get_expr(inner) {
            if ih.tag == ExprTag::BVar && (ih.a as usize) < peeled {
                let arg_idx = peeled - 1 - (ih.a as usize);
                return FastDecl::Proj {
                    arity: peeled as u16,
                    arg_idx: arg_idx as u16,
                    struct_name: NameId(bhot.a),
                    field_idx: bhot.b,
                };
            }
        }
    }

    // Pattern 2/3: Pure `App` spine of `BVar`s or `Const` applied solely to `BVar`s (arity <= 16).
    if peeled <= 16 {
        let mut rev_args = [0u8; 16];
        let mut n_args = 0usize;
        let mut cur = body;
        let mut all_bvar_args = true;
        while let Some(ch) = pool.get_expr(cur) {
            if ch.tag == ExprTag::App {
                if n_args >= 16 {
                    all_bvar_args = false;
                    break;
                }
                let arg_clean = pool.strip_mdata(ExprId(ch.b));
                if let Some(ah) = pool.get_expr(arg_clean) {
                    if ah.tag == ExprTag::BVar && (ah.a as usize) < peeled {
                        rev_args[n_args] = (peeled - 1 - (ah.a as usize)) as u8;
                        n_args += 1;
                        cur = pool.strip_mdata(ExprId(ch.a));
                        continue;
                    }
                }
                all_bvar_args = false;
                break;
            }
            break;
        }
        if all_bvar_args {
            let mut arg_indices = [0u8; 16];
            for i in 0..n_args {
                arg_indices[i] = rev_args[n_args - 1 - i];
            }
            if let Some(hh) = pool.get_expr(cur) {
                if hh.tag == ExprTag::BVar && (hh.a as usize) < peeled {
                    let head_arg_idx = (peeled - 1 - (hh.a as usize)) as u8;
                    return FastDecl::ForwardArg {
                        arity: peeled as u8,
                        head_arg_idx,
                        num_out_args: n_args as u8,
                        arg_indices,
                    };
                }
                if hh.tag == ExprTag::Const {
                    let target = NameId(hh.a);
                    let target_has_lparam = (hh.flags & expr_flags::HAS_LEVEL_PARAM) != 0;
                    let same_levels_as_decl = pool.get_const_levels(cur).is_some_and(|ls| {
                        ls.len() == level_params.len()
                            && ls
                                .iter()
                                .zip(level_params.iter())
                                .all(|(&l, &p)| pool.get_level(l) == Some(LevelNode::Param(p)))
                    });
                    return FastDecl::ForwardConst {
                        arity: peeled as u8,
                        num_out_args: n_args as u8,
                        same_levels_as_decl,
                        target_has_lparam,
                        target,
                        target_const_expr: cur,
                        arg_indices,
                    };
                }
            }
        }
    }

    let body_has_lparam =
        !level_params.is_empty() && (bhot.flags & expr_flags::HAS_LEVEL_PARAM) != 0;
    let memoize =
        (1..=4).contains(&peeled) && body_reaches_recursive_rec(env, pool, decl_id.0, body);
    FastDecl::PeeledBody {
        arity: peeled as u16,
        body,
        used_args: meta.used_args,
        body_has_lparam,
        memoize,
    }
}

#[inline]
pub(super) fn get_or_analyze_fast_rec_rule(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    rec: &RecursorInfo,
    rule_idx: usize,
) -> FastRecRule {
    let Some(did) = env.get_registered(tc.decl_cutoff, rec.name) else {
        return analyze_single_rec_rule(&tc.pool, rec, &rec.rules[rule_idx]);
    };
    if !matches!(env.arena.get_decl(did), Decl::Recursor(_)) {
        return analyze_single_rec_rule(&tc.pool, rec, &rec.rules[rule_idx]);
    }
    let arena_id = env.arena.arena_id();
    let mutation_epoch = env.arena.mutation_epoch();
    tc.scratch
        .nbe_fast_cache
        .ensure_arena(arena_id, mutation_epoch);
    let idx = did.0 as usize;
    if idx < tc.scratch.nbe_fast_cache.rec_spans.len() {
        let (start, len) = tc.scratch.nbe_fast_cache.rec_spans[idx];
        if start != u32::MAX && rule_idx < len as usize {
            return tc.scratch.nbe_fast_cache.rec_rules[start as usize + rule_idx];
        }
    }
    let start = tc.scratch.nbe_fast_cache.rec_rules.len() as u32;
    for r in rec.rules.iter() {
        let fr = analyze_single_rec_rule(&tc.pool, rec, r);
        tc.scratch.nbe_fast_cache.rec_rules.push(fr);
    }
    let len = rec.rules.len() as u32;
    if idx >= tc.scratch.nbe_fast_cache.rec_spans.len() {
        tc.scratch
            .nbe_fast_cache
            .rec_spans
            .resize(idx + 1, (u32::MAX, 0));
    }
    tc.scratch.nbe_fast_cache.rec_spans[idx] = (start, len);
    tc.scratch.nbe_fast_cache.rec_rules[start as usize + rule_idx]
}

#[cold]
pub(super) fn analyze_single_rec_rule(
    pool: &ExprPool<'_>,
    rec: &RecursorInfo,
    rule: &crate::types::RecursorRule,
) -> FastRecRule {
    let prefix_count = (rec.num_params + rec.num_motives + rec.num_minors) as usize;
    let nf = rule.nfields as usize;
    let total_lams = prefix_count + nf;
    let clean_rhs = pool.strip_mdata(rule.rhs);
    let rhs_has_lparam = !rec.level_params.is_empty()
        && pool
            .get_expr(clean_rhs)
            .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0);

    let mut body = clean_rhs;
    let mut peeled = 0usize;
    while peeled < total_lams {
        let Some(bh) = pool.get_expr(body) else {
            break;
        };
        if bh.tag == ExprTag::Lam {
            body = pool.strip_mdata(ExprId(bh.b));
            peeled += 1;
        } else {
            break;
        }
    }
    if peeled != total_lams || total_lams > u16::MAX as usize {
        return FastRecRule::Plain {
            rhs: clean_rhs,
            has_lparam: rhs_has_lparam,
        };
    }

    // Unwrap body as an App spine `head a_0 ... a_{m-1}`.
    let mut rev_args = Vec::new();
    let mut cur = body;
    while let Some(ch) = pool.get_expr(cur) {
        if ch.tag == ExprTag::App {
            rev_args.push(pool.strip_mdata(ExprId(ch.b)));
            cur = pool.strip_mdata(ExprId(ch.a));
        } else {
            break;
        }
    }
    rev_args.reverse();
    let args = &rev_args;

    if let Some(hh) = pool.get_expr(cur) {
        if hh.tag == ExprTag::BVar && (hh.a as usize) >= nf && (hh.a as usize) < total_lams {
            let minor_arg_idx = total_lams - 1 - (hh.a as usize);
            let fields_match = args.len() >= nf
                && (0..nf).all(|j| {
                    pool.get_expr(args[j])
                        .is_some_and(|ah| ah.tag == ExprTag::BVar && ah.a as usize == nf - 1 - j)
                });
            if fields_match && args.len() == nf {
                return FastRecRule::DirectMinor {
                    minor_arg_idx: minor_arg_idx as u16,
                    field_count: nf as u16,
                };
            }
            if fields_match && args.len() == nf + 1 && rec.num_indices == 0 {
                // Check if `args[nf]` is `rec.name.{rec.level_params} p_0..m_..min_.. f_{rec_field_idx}`.
                let mut r_rev = Vec::new();
                let mut r_cur = args[nf];
                while let Some(rh) = pool.get_expr(r_cur) {
                    if rh.tag == ExprTag::App {
                        r_rev.push(pool.strip_mdata(ExprId(rh.b)));
                        r_cur = pool.strip_mdata(ExprId(rh.a));
                    } else {
                        break;
                    }
                }
                r_rev.reverse();
                if r_rev.len() == prefix_count + 1 {
                    if let Some(rhh) = pool.get_expr(r_cur) {
                        let same_rec_const = rhh.tag == ExprTag::Const
                            && NameId(rhh.a) == rec.name
                            && pool.get_const_levels(r_cur).is_some_and(|ls| {
                                ls.len() == rec.level_params.len()
                                    && ls.iter().zip(rec.level_params.iter()).all(|(&l, &p)| {
                                        pool.get_level(l) == Some(LevelNode::Param(p))
                                    })
                            });
                        let prefix_matches = same_rec_const
                            && (0..prefix_count).all(|i| {
                                pool.get_expr(r_rev[i]).is_some_and(|ah| {
                                    ah.tag == ExprTag::BVar && ah.a as usize == total_lams - 1 - i
                                })
                            });
                        if prefix_matches {
                            if let Some(fh) = pool.get_expr(r_rev[prefix_count]) {
                                if fh.tag == ExprTag::BVar && (fh.a as usize) < nf {
                                    let rec_field_idx = nf - 1 - (fh.a as usize);
                                    return FastRecRule::SingleRecMinor {
                                        minor_arg_idx: minor_arg_idx as u16,
                                        field_count: nf as u16,
                                        rec_field_idx: rec_field_idx as u16,
                                    };
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let body_has_lparam = !rec.level_params.is_empty()
        && pool
            .get_expr(body)
            .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0);
    FastRecRule::GeneralPeeled {
        total_lams: total_lams as u16,
        body,
        body_has_lparam,
    }
}

#[inline]
pub(crate) fn level_is_always_nonzero(pool: &ExprPool<'_>, root: LevelId) -> bool {
    let mut stack = [LevelId::ZERO; 16];
    let mut sp = 1usize;
    stack[0] = root;
    while sp > 0 {
        sp -= 1;
        let l = stack[sp];
        if l == LevelId::ZERO {
            continue;
        }
        match pool.levels.get(l) {
            LevelNode::Succ(_) => return true,
            LevelNode::Max(a, b) => {
                if sp + 2 <= stack.len() {
                    stack[sp] = a;
                    stack[sp + 1] = b;
                    sp += 2;
                }
            }
            LevelNode::IMax(_, b) => {
                if sp < stack.len() {
                    stack[sp] = b;
                    sp += 1;
                }
            }
            LevelNode::Zero | LevelNode::Param(_) => {}
        }
    }
    false
}

/// Returns `Some(pi_arity)` iff `decl_id` is a `Definition`/`Axiom`/`Opaque` whose verified type
/// is `forall a_0 ... a_{pi_arity-1}, R` where `R` is guaranteed non-`Prop` and non-stuck
/// (either `Sort _` or a registered `Inductive` whose `result_level` is strictly always non-zero).
#[inline]
pub(crate) fn get_or_analyze_decl_prop_info(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    decl_id: crate::types::DeclId,
) -> DeclPropInfo {
    let arena_id = env.arena.arena_id();
    let mutation_epoch = env.arena.mutation_epoch();
    tc.scratch
        .nbe_fast_cache
        .ensure_arena(arena_id, mutation_epoch);
    let idx = decl_id.0 as usize;
    if idx < tc.scratch.nbe_fast_cache.decl_prop_info.len() {
        let cached = tc.scratch.nbe_fast_cache.decl_prop_info[idx];
        if cached != DeclPropInfo::Uncomputed {
            return cached;
        }
    }
    let analyzed = analyze_decl_prop_info(env, &mut tc.pool, tc.decl_cutoff, decl_id);
    if idx >= tc.scratch.nbe_fast_cache.decl_prop_info.len() {
        tc.scratch
            .nbe_fast_cache
            .decl_prop_info
            .resize(idx + 1, DeclPropInfo::Uncomputed);
    }
    tc.scratch.nbe_fast_cache.decl_prop_info[idx] = analyzed;
    analyzed
}

#[cold]
pub(super) fn analyze_decl_prop_info(
    env: &KernelEnv<'_>,
    pool: &mut ExprPool<'_>,
    cutoff: u32,
    decl_id: crate::types::DeclId,
) -> DeclPropInfo {
    let arena_levels_len = env.arena.levels.len();
    match env.arena.get_decl(decl_id) {
        Decl::Recursor(rec) => {
            let total_arity =
                rec.num_params + rec.num_motives + rec.num_minors + rec.num_indices + 1;
            if total_arity > u16::MAX as u32 || rec.num_motives == 0 || rec.num_motives > 16 {
                return DeclPropInfo::Unknown;
            }
            let mut cur = pool.strip_mdata(rec.ty);
            for _ in 0..rec.num_params {
                let Some(hot) = pool.get_expr(cur) else {
                    return DeclPropInfo::Unknown;
                };
                if hot.tag != ExprTag::ForallE {
                    return DeclPropInfo::Unknown;
                }
                cur = pool.strip_mdata(ExprId(hot.b));
            }
            let mut motive_doms = [ExprId(0); 16];
            for m in motive_doms.iter_mut().take(rec.num_motives as usize) {
                let Some(hot) = pool.get_expr(cur) else {
                    return DeclPropInfo::Unknown;
                };
                if hot.tag != ExprTag::ForallE {
                    return DeclPropInfo::Unknown;
                }
                *m = pool.strip_mdata(ExprId(hot.a));
                cur = pool.strip_mdata(ExprId(hot.b));
            }
            let rest = rec.num_minors + rec.num_indices + 1;
            for _ in 0..rest {
                let Some(hot) = pool.get_expr(cur) else {
                    return DeclPropInfo::Unknown;
                };
                if hot.tag != ExprTag::ForallE {
                    return DeclPropInfo::Unknown;
                }
                cur = pool.strip_mdata(ExprId(hot.b));
            }
            let mut ret_head = cur;
            while let Some(rh) = pool.get_expr(ret_head) {
                if rh.tag == ExprTag::App {
                    ret_head = pool.strip_mdata(ExprId(rh.a));
                } else {
                    break;
                }
            }
            let Some(rhh) = pool.get_expr(ret_head) else {
                return DeclPropInfo::Unknown;
            };
            if rhh.tag != ExprTag::BVar || rhh.a >= total_arity {
                return DeclPropInfo::Unknown;
            }
            let binder_idx = total_arity - 1 - rhh.a;
            if binder_idx < rec.num_params || binder_idx >= rec.num_params + rec.num_motives {
                return DeclPropInfo::Unknown;
            }
            let mut mcur = motive_doms[(binder_idx - rec.num_params) as usize];
            while let Some(mh) = pool.get_expr(mcur) {
                if mh.tag == ExprTag::ForallE {
                    mcur = pool.strip_mdata(ExprId(mh.b));
                } else {
                    break;
                }
            }
            let Some(mret) = pool.get_expr(mcur) else {
                return DeclPropInfo::Unknown;
            };
            if mret.tag == ExprTag::Sort {
                let lvl = LevelId(mret.a);
                if level_is_always_nonzero(pool, lvl) {
                    return DeclPropInfo::AlwaysNonProp {
                        max_arity: total_arity as u16,
                    };
                }
                if !pool.levels.is_zero(lvl) && (lvl.0 as usize) < arena_levels_len {
                    return DeclPropInfo::NonPropIfLevelNonZero {
                        max_arity: total_arity as u16,
                        level_expr: lvl,
                    };
                }
            }
            DeclPropInfo::Unknown
        }
        Decl::Definition { ty, .. }
        | Decl::Axiom { ty, .. }
        | Decl::Opaque { ty, .. }
        | Decl::Theorem { ty, .. } => {
            let mut cur = pool.strip_mdata(*ty);
            let mut arity = 0u32;
            let mut domains = [ExprId(0); 32];
            while arity < u16::MAX as u32 {
                let Some(hot) = pool.get_expr(cur) else {
                    return DeclPropInfo::Unknown;
                };
                if hot.tag == ExprTag::ForallE {
                    if (arity as usize) < domains.len() {
                        domains[arity as usize] = ExprId(hot.a);
                    }
                    arity += 1;
                    cur = pool.strip_mdata(ExprId(hot.b));
                } else {
                    break;
                }
            }
            let Some(rhot) = pool.get_expr(cur) else {
                return DeclPropInfo::Unknown;
            };
            if rhot.tag == ExprTag::Sort {
                return DeclPropInfo::AlwaysNonProp {
                    max_arity: arity as u16,
                };
            }
            if rhot.tag == ExprTag::BVar && rhot.a < arity {
                let bidx = (arity - 1 - rhot.a) as usize;
                if bidx < domains.len() {
                    let dom = pool.strip_mdata(domains[bidx]);
                    if let Some(dhot) = pool.get_expr(dom) {
                        if dhot.tag == ExprTag::Sort {
                            let lvl = LevelId(dhot.a);
                            if level_is_always_nonzero(pool, lvl) {
                                return DeclPropInfo::AlwaysNonProp {
                                    max_arity: arity as u16,
                                };
                            }
                            if !pool.levels.is_zero(lvl) && (lvl.0 as usize) < arena_levels_len {
                                return DeclPropInfo::NonPropIfLevelNonZero {
                                    max_arity: arity as u16,
                                    level_expr: lvl,
                                };
                            }
                        }
                    }
                }
                return DeclPropInfo::Unknown;
            }
            let mut head = cur;
            let mut app_args = 0u32;
            while let Some(hh) = pool.get_expr(head) {
                if hh.tag == ExprTag::App {
                    app_args += 1;
                    head = pool.strip_mdata(ExprId(hh.a));
                } else {
                    break;
                }
            }
            let Some(hhot) = pool.get_expr(head) else {
                return DeclPropInfo::Unknown;
            };
            if hhot.tag == ExprTag::Const {
                let ind_name = NameId(hhot.a);
                if let Some(ind_meta) = env.get_ind_meta(cutoff, ind_name) {
                    if app_args == ind_meta.num_params + ind_meta.num_indices {
                        let res_lvl =
                            env.resolve_persisted_level(&mut pool.levels, ind_meta.result_level);
                        if level_is_always_nonzero(pool, res_lvl) {
                            return DeclPropInfo::AlwaysNonProp {
                                max_arity: arity as u16,
                            };
                        }
                        if pool.levels.is_zero(res_lvl) {
                            return DeclPropInfo::AlwaysPropInd {
                                max_arity: arity as u16,
                            };
                        }
                        if let Some(LevelNode::Param(p)) = pool.get_level(res_lvl) {
                            if let Some(pos) = ind_meta.level_params.iter().position(|&lp| lp == p)
                            {
                                if let Some(head_ls) = pool.get_const_levels(head) {
                                    if let Some(&sub_l) = head_ls.get(pos) {
                                        if level_is_always_nonzero(pool, sub_l) {
                                            return DeclPropInfo::AlwaysNonProp {
                                                max_arity: arity as u16,
                                            };
                                        }
                                        if pool.levels.is_zero(sub_l) {
                                            return DeclPropInfo::AlwaysPropInd {
                                                max_arity: arity as u16,
                                            };
                                        }
                                        if (sub_l.0 as usize) < arena_levels_len {
                                            return DeclPropInfo::NonPropIfLevelNonZero {
                                                max_arity: arity as u16,
                                                level_expr: sub_l,
                                            };
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            DeclPropInfo::Unknown
        }
        Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) => DeclPropInfo::Unknown,
    }
}

#[inline]
pub(crate) fn level_slices_equiv(
    pool: &mut ExprPool<'_>,
    store: &NbeLevelStore,
    ls1: LevelSliceId,
    ls2: LevelSliceId,
) -> bool {
    if ls1 == ls2 {
        return true;
    }
    let v1 = store.get_levels(ls1);
    let v2 = store.get_levels(ls2);
    let s1 = v1.as_slice();
    let s2 = v2.as_slice();
    if s1.len() != s2.len() {
        return false;
    }
    if s1 == s2 {
        return true;
    }
    pool.levels.is_equiv_slice(s1, s2)
}

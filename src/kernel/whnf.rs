//! Lazy NbE Evaluator & Explicit-Stack WHNF (zero OS stack overflow).
//! OWNER: Role 2 (`nbe-defeq`).

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::FxHashMap;

use crate::arena::intern::NativeNatBinOp;
use crate::arena::scratch::{GenMap, TypedBumpArena};
use crate::kernel::expr_pool::ExprPool;
use crate::kernel::nat_fast::{
    big_rem_u64, big_shr_to_u128, big_shr_to_u64, big_to_u128, gcd_big_ref, gcd_u64, mul_big_ref,
    mul_big_small_ref, pow_big_u32_ref, rem_big_ref, shift_left_big_u32_checked, NatVal,
};
use crate::kernel::{defeq, infer, ExprStore, KernelEnv, ReentryGuard, TcState};
use crate::sched::ClosedExprId;
use crate::types::{
    expr_flags, BinderInfo, ColdBinder, Decl, DefinitionSafety, EnvId, ExprId, ExprTag, FVarId,
    KernelError, LevelId, LevelNode, NameId, RecursorInfo, ReducibilityHints, SpineId, ValId,
};

const EMPTY_ENV: EnvId = EnvId(u32::MAX);
const EMPTY_SPINE: SpineId = SpineId(u32::MAX);
const EMPTY_LEVEL_SLICE: LevelSliceRef = LevelSliceRef { start: 0, len: 0 };
const EMPTY_VAL_SLICE: ValSliceRef = ValSliceRef { start: 0, len: 0 };

#[path = "nbe_gc.rs"]
mod gc;

/// Reference to a slice of `LevelId`s stored in `ScratchArena::level_buf`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub struct LevelSliceRef {
    pub start: u32,
    pub len: u32,
}

/// Reference to a slice of `ValId`s stored in `ScratchArena::val_buf`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
pub(crate) struct ValSliceRef {
    pub start: u32,
    pub len: u32,
}

#[derive(Copy, Clone, Debug)]
pub enum NbeVal {
    Sort(LevelId),
    Lam {
        binder_name: NameId,
        binder_info: BinderInfo,
        domain_ty: ExprId,
        body: ExprId,
        env: EnvId,
        level_params: LevelSliceRef,
        level_args: LevelSliceRef,
    },
    Pi {
        binder_name: NameId,
        binder_info: BinderInfo,
        domain_ty: ExprId,
        body: ExprId,
        env: EnvId,
        level_params: LevelSliceRef,
        level_args: LevelSliceRef,
    },
    ConstLazy {
        name: NameId,
        levels: LevelSliceRef,
        spine: SpineId,
    },
    NeutralFVar {
        fvar: FVarId,
        spine: SpineId,
    },
    /// Loose BVar relative to NbE closure env (`idx >= env.len()`), needed when `oracle.whnf`
    /// reduces open constructor field types inside `check_arg_positivity`.
    NeutralBVar {
        idx: u32,
        spine: SpineId,
    },
    NeutralProj {
        struct_name: NameId,
        field_idx: u32,
        struct_val: ValId,
        spine: SpineId,
    },
    LitNatSmall(u64),
    /// Index into `ScratchArena::big_nats` (canonically strictly `> u64::MAX`).
    LitNatBig(u32),
    LitStr(ExprId),
    Thunk {
        expr: ExprId,
        env: EnvId,
        level_params: LevelSliceRef,
        level_args: LevelSliceRef,
    },
}

#[derive(Copy, Clone, Debug, Default)]
pub struct NbeEnvFrame {
    pub val: ValId,
    pub prev: EnvId,
    pub len: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct NbeSpine {
    pub arg: ValId,
    pub prev: SpineId,
}

const _: () = assert!(std::mem::size_of::<NbeVal>() <= 40);
const _: () = assert!(std::mem::size_of::<NbeEnvFrame>() == 12);
const _: () = assert!(std::mem::size_of::<NbeSpine>() == 8);

#[inline]
fn eval_and_readback_with_rollback<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    mode: DeltaMode,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    eval_and_readback_with_rollback_impl(env, tc, mode, e, false, mode == DeltaMode::Full)
}

#[inline(never)]
fn eval_and_readback_with_rollback_impl<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    mode: DeltaMode,
    e: ExprId,
    force_root_proj: bool,
    allow_closed_harvest: bool,
) -> Result<ExprId, KernelError> {
    let nbe_mark = tc.nbe.mark();
    let level_mark = tc.scratch.level_buf.len();
    let big_nat_mark = tc.scratch.big_nats.len();
    let val_mark = tc.scratch.val_buf.len();
    let previous = tc.nbe.begin_reuse_scope();
    let previous_big = std::mem::take(&mut tc.scratch.big_nat_free);
    let mut ws = tc.scratch.take_whnf_eval_scratch();
    let res = match eval_to_val_inner(env, tc, mode, e, force_root_proj, &mut ws) {
        Ok(val_id) => {
            if allow_closed_harvest
                && ws.closed_memo.len() >= 16
                && ws.closed_memo.len().saturating_mul(16) >= ws.closed_memo.capacity()
                && !is_trivial_readback_atom(tc.nbe.get_val(val_id))
            {
                readback_val_with_closed_harvest(tc, val_id, &ws.closed_memo)
            } else {
                readback_val_no_env(tc, val_id)
            }
        }
        Err(err) => Err(err),
    };
    tc.scratch.return_whnf_eval_scratch(ws);
    tc.nbe.end_reuse_scope(previous);
    tc.scratch.big_nat_free = previous_big;
    tc.scratch.val_buf.truncate(val_mark);
    tc.nbe.rollback(nbe_mark);
    tc.scratch.level_buf.truncate(level_mark);
    tc.scratch.big_nats.truncate(big_nat_mark);
    tc.scratch.big_nat_free.retain(|&id| (id as usize) < big_nat_mark);
    res
}

/// Zero-allocation fast-path check: returns `Some(strip_mdata(e))` ONLY when `e` is
/// guaranteed to be returned unchanged by `eval_to_val` + `readback_val` under `mode`.
#[inline]
fn is_already_whnf_fast<'a>(
    env: &KernelEnv<'a>,
    tc: &TcState<'a>,
    mode: DeltaMode,
    e: ExprId,
) -> Option<ExprId> {
    let clean = tc.pool.strip_mdata(e);
    let mut cur = clean;
    let mut spine_len: u32 = 0;
    let max_steps = tc.pool.arena().expr_hot.len() + tc.pool.scratch_len() + 4;
    for _ in 0..max_steps {
        let hot = tc.pool.get_expr(cur)?;
        match hot.tag {
            ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LitStr => {
                return if spine_len == 0 { Some(clean) } else { None };
            }
            ExprTag::LitNat => {
                if spine_len == 0 && (hot.c == 0 || tc.pool.get_bignat(cur).is_some()) {
                    return Some(clean);
                }
                return None;
            }
            ExprTag::BVar => return Some(clean),
            ExprTag::FVar => {
                return if tc
                    .local_ctx
                    .get(FVarId(hot.a))
                    .is_none_or(|d| d.val.is_none())
                {
                    Some(clean)
                } else {
                    None
                };
            }
            ExprTag::App => {
                cur = ExprId(hot.a);
                spine_len += 1;
            }
            ExprTag::Const => {
                tc.pool.get_const_levels(cur)?;
                let name = NameId(hot.a);
                if hot.c == 0
                    && Some(name) == env.well_known.nat_succ
                    && spine_len >= 1
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    return None;
                }
                if hot.c == 0
                    && env.well_known.nat_bin_op(name).is_some()
                    && spine_len >= 2
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    return None;
                }
                if env.quot_ctor(tc.decl_cutoff).is_some()
                    && ((env.quot_lift(tc.decl_cutoff) == Some(name) && spine_len >= 6)
                        || (env.quot_ind(tc.decl_cutoff) == Some(name) && spine_len >= 5))
                {
                    return None;
                }
                if let Some(rec) = env.get_rec(tc.decl_cutoff, name) {
                    let major_idx = (rec.num_params as usize)
                        + (rec.num_motives as usize)
                        + (rec.num_minors as usize)
                        + (rec.num_indices as usize);
                    if (spine_len as usize) > major_idx {
                        return None;
                    }
                }
                if mode != DeltaMode::Off {
                    if let Some(decl_id) = env.get_registered(tc.decl_cutoff, name) {
                        match env.arena.get_decl(decl_id) {
                            Decl::Definition {
                                hints,
                                safety: DefinitionSafety::Safe,
                                ..
                            } if mode == DeltaMode::Full
                                || matches!(hints, ReducibilityHints::Abbrev) =>
                            {
                                return None;
                            }
                            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
                        }
                    }
                }
                return Some(clean);
            }
            ExprTag::LetE | ExprTag::Proj | ExprTag::MData => return None,
        }
    }
    None
}

/// Fast direct head-beta / zeta reduction when the peeled body head is already in WHNF under `mode`,
/// avoiding `NbeVal` closure, `readback_val`, `FxHashMap`, and `subst_levels` allocations for common
/// `(fun _ => PProd ... ) arg` / `(fun _ => Sort _) arg` redexes.
fn try_fast_beta_whnf<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    mode: DeltaMode,
    mut cur: ExprId,
) -> Option<ExprId> {
    let expr_mark = tc.scratch.expr_buf.len();
    let res = try_fast_beta_whnf_inner(env, tc, mode, &mut cur, expr_mark);
    tc.scratch.expr_buf.truncate(expr_mark);
    res
}

fn try_fast_beta_whnf_inner<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    mode: DeltaMode,
    cur: &mut ExprId,
    expr_mark: usize,
) -> Option<ExprId> {
    let mut did_step = false;
    for _ in 0..8 {
        let clean = tc.pool.strip_mdata(*cur);
        let hot = tc.pool.get_expr(clean)?;
        if hot.tag == ExprTag::App {
            tc.scratch.expr_buf.truncate(expr_mark);
            let Ok(head) = unwrap_app_spine_into(&tc.pool, clean, &mut tc.scratch.expr_buf) else {
                return None;
            };
            let args_len = tc.scratch.expr_buf.len() - expr_mark;
            let hhot = tc.pool.get_expr(head)?;
            if hhot.tag != ExprTag::Lam {
                return if did_step {
                    is_already_whnf_fast(env, tc, mode, *cur)
                } else {
                    None
                };
            }
            let mut body = head;
            let mut peeled = 0usize;
            while peeled < args_len {
                let bh = tc.pool.get_expr(tc.pool.strip_mdata(body))?;
                if bh.tag == ExprTag::Lam {
                    body = ExprId(bh.b);
                    peeled += 1;
                } else {
                    break;
                }
            }
            let rem_len = args_len - peeled;
            if tc.pool.get_expr(body).is_none()
                || tc.scratch.expr_buf[expr_mark..expr_mark + args_len]
                    .iter()
                    .any(|&arg| tc.pool.get_expr(arg).is_none())
            {
                return None;
            }
            if !is_body_head_guaranteed_whnf(env, tc, mode, body, rem_len) {
                return if did_step {
                    is_already_whnf_fast(env, tc, mode, *cur)
                } else {
                    None
                };
            }
            let inst = if peeled == 1 {
                let a0 = tc.scratch.expr_buf[expr_mark];
                tc.pool.try_instantiate_bvar0(body, a0)?
            } else if peeled <= 16 {
                let mut rev = [ExprId::INVALID; 16];
                for (dst, &src) in rev[..peeled]
                    .iter_mut()
                    .zip(tc.scratch.expr_buf[expr_mark..expr_mark + peeled].iter().rev())
                {
                    *dst = src;
                }
                tc.pool.try_instantiate_bvars(body, &rev[..peeled])?
            } else {
                let rev_mark = tc.scratch.expr_buf.len();
                for i in (expr_mark..expr_mark + peeled).rev() {
                    let v = tc.scratch.expr_buf[i];
                    tc.scratch.expr_buf.push(v);
                }
                let inst_res = tc
                    .pool
                    .try_instantiate_bvars(body, &tc.scratch.expr_buf[rev_mark..]);
                tc.scratch.expr_buf.truncate(rev_mark);
                inst_res?
            };
            let mut next = inst;
            for &a in &tc.scratch.expr_buf[expr_mark + peeled..expr_mark + args_len] {
                next = tc.pool.mk_app(next, a);
            }
            *cur = next;
            did_step = true;
        } else if hot.tag == ExprTag::LetE {
            let val = ExprId(hot.b);
            let body = ExprId(hot.c);
            if tc.pool.get_expr(val).is_none() || tc.pool.get_expr(body).is_none() {
                return None;
            }
            if !is_body_head_guaranteed_whnf(env, tc, mode, body, 0) {
                return if did_step {
                    is_already_whnf_fast(env, tc, mode, *cur)
                } else {
                    None
                };
            }
            *cur = tc.pool.try_instantiate_bvar0(body, val)?;
            did_step = true;
        } else {
            return if did_step {
                is_already_whnf_fast(env, tc, mode, *cur)
            } else {
                None
            };
        }
    }
    if did_step {
        is_already_whnf_fast(env, tc, mode, *cur)
    } else {
        None
    }
}

/// Checks if `e` applied to `extra_spine_len` trailing arguments is guaranteed in WHNF WITHOUT
/// ever forcing a substituted `BVar` at its spine head (so NbE sharing via `MemoThunk` is preserved).
#[inline]
fn is_body_head_guaranteed_whnf(
    env: &KernelEnv<'_>,
    tc: &TcState<'_>,
    mode: DeltaMode,
    e: ExprId,
    extra_spine_len: usize,
) -> bool {
    let mut cur = tc.pool.strip_mdata(e);
    let mut spine_len = extra_spine_len;
    let max_steps = 64usize;
    for _ in 0..max_steps {
        let Some(hot) = tc.pool.get_expr(cur) else {
            return false;
        };
        match hot.tag {
            ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LitStr => {
                return spine_len == 0;
            }
            ExprTag::LitNat => {
                return spine_len == 0 && (hot.c == 0 || tc.pool.get_bignat(cur).is_some());
            }
            ExprTag::BVar | ExprTag::LetE | ExprTag::Proj | ExprTag::MData => return false,
            ExprTag::FVar => {
                return tc
                    .local_ctx
                    .get(FVarId(hot.a))
                    .is_none_or(|d| d.val.is_none());
            }
            ExprTag::App => {
                cur = tc.pool.strip_mdata(ExprId(hot.a));
                spine_len += 1;
            }
            ExprTag::Const => {
                if tc.pool.get_const_levels(cur).is_none() {
                    return false;
                }
                let name = NameId(hot.a);
                if hot.c == 0
                    && Some(name) == env.well_known.nat_succ
                    && spine_len >= 1
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    return false;
                }
                if hot.c == 0
                    && env.well_known.nat_bin_op(name).is_some()
                    && spine_len >= 2
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    return false;
                }
                if env.quot_ctor(tc.decl_cutoff).is_some()
                    && ((env.quot_lift(tc.decl_cutoff) == Some(name) && spine_len >= 6)
                        || (env.quot_ind(tc.decl_cutoff) == Some(name) && spine_len >= 5))
                {
                    return false;
                }
                if let Some(rec) = env.get_rec(tc.decl_cutoff, name) {
                    let major_idx = (rec.num_params as usize)
                        + (rec.num_motives as usize)
                        + (rec.num_minors as usize)
                        + (rec.num_indices as usize);
                    if spine_len > major_idx {
                        return false;
                    }
                }
                if mode != DeltaMode::Off {
                    if let Some(decl_id) = env.get_registered(tc.decl_cutoff, name) {
                        match env.arena.get_decl(decl_id) {
                            Decl::Definition {
                                hints,
                                safety: DefinitionSafety::Safe,
                                ..
                            } if mode == DeltaMode::Full
                                || matches!(hints, ReducibilityHints::Abbrev) =>
                            {
                                return false;
                            }
                            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
                        }
                    }
                }
                return true;
            }
        }
    }
    false
}

/// Full Weak Head Normal Form reduction:
/// beta, zeta (including let-`FVar`s), delta (safe `Definition` with dead-arg skipping;
/// never unfolds `Theorem`, matching official Lean 4 kernel),
/// iota (including K-like), `Quot`, `Proj` (including `LitStr`), 1+14 native `Nat`, `Nat.succ(LitNat)`.
///
/// Results are memoized in `tc.scratch.whnf_cache` (which MUST ONLY hold full `whnf` results).
pub fn whnf<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::Full, e) {
        return Ok(fast);
    }
    if let Some(&cached) = tc.scratch.whnf_cache.get(&e.0) {
        return Ok(ExprId(cached));
    }
    let session_key = env.session_cache.and_then(|sc| {
        let ce = ClosedExprId::try_from_arena(env.arena, e)?;
        let hot = env.arena.get_expr(e);
        if (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0 && hot.tag != ExprTag::LitStr {
            Some((sc, ce))
        } else {
            None
        }
    });
    if let Some((sc, ce)) = session_key {
        if let Some(hit) = sc.get_whnf(ce, tc.current_decl_id) {
            let hit_id = hit.expr_id();
            tc.scratch.whnf_cache.insert(e.0, hit_id.0);
            return Ok(hit_id);
        }
    }
    if let Some(beta_fast) = try_fast_beta_whnf(env, &mut tc, DeltaMode::Full, e) {
        tc.scratch.whnf_cache.insert(e.0, beta_fast.0);
        return Ok(beta_fast);
    }
    let res = eval_and_readback_with_rollback(env, &mut tc, DeltaMode::Full, e)?;
    tc.scratch.whnf_cache.insert(e.0, res.0);
    if tc.temp_inds.is_empty() {
        if let Some((sc, ce)) = session_key {
            if res != e {
                if let Some(cres) = ClosedExprId::try_from_arena(env.arena, res) {
                    sc.insert_whnf(ce, cres, tc.current_decl_id);
                }
            }
        }
    }
    Ok(res)
}

/// Core Weak Head Normal Form reduction (NO head delta unfolding of `Definition`):
/// performs beta, zeta (including let-`FVar`s), iota (including K-like), `Quot`, `Proj`,
/// 1+14 native `Nat`, and `Nat.succ(LitNat)`.
///
/// NEVER reads or writes `tc.scratch.whnf_cache`.
pub fn whnf_core<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf_core")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::Off, e) {
        return Ok(fast);
    }
    if let Some(beta_fast) = try_fast_beta_whnf(env, &mut tc, DeltaMode::Off, e) {
        return Ok(beta_fast);
    }
    eval_and_readback_with_rollback(env, &mut tc, DeltaMode::Off, e)
}

/// Abbrev-only Weak Head Normal Form reduction:
/// unfolds ONLY `ReducibilityHints::Abbrev` definitions (plus beta/zeta/iota/Quot/Proj/Nat),
/// keeping `Regular`/`Opaque` definitions and `Theorem`s un-unfolded.
///
/// NEVER reads or writes `tc.scratch.whnf_cache`.
pub fn whnf_abbrev<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf_abbrev")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::AbbrevStrict, e) {
        return Ok(fast);
    }
    eval_and_readback_with_rollback(env, &mut tc, DeltaMode::AbbrevStrict, e)
}

/// Core WHNF reduction with a caller-scoped local cache (separate from `whnf_cache`).
pub(crate) fn whnf_core_cached<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
    core_cache: &mut GenMap<ExprId, ExprId>,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf_core_cached")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::Off, e) {
        return Ok(fast);
    }
    if let Some(&cached) = core_cache.get(&e) {
        return Ok(cached);
    }
    if let Some(beta_fast) = try_fast_beta_whnf(env, &mut tc, DeltaMode::Off, e) {
        core_cache.insert(e, beta_fast);
        return Ok(beta_fast);
    }
    // Internal `is_def_eq` caller: harvest strictly `DeltaMode::Full` closed subterms
    // computed inside recursor/projection major premises into `tc.scratch.whnf_cache`
    // (100% sound; public `whnf_core` / `whnf_abbrev` remain strictly cache-isolated).
    let res = eval_and_readback_with_rollback_impl(env, &mut tc, DeltaMode::Off, e, false, true)?;
    core_cache.insert(e, res);
    Ok(res)
}

/// Reduce a root `Proj` head one projection step: evaluates the projected struct
/// expression under `DeltaMode::Full` so `Proj` extracts its field, then resumes
/// in `DeltaMode::Off` so the extracted field (e.g. `Nat.add`) is NOT unfolded.
pub(crate) fn whnf_proj_one_step<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<ExprId, KernelError> {
    let mut tc = ReentryGuard::enter(tc, "whnf_proj_one_step")?;
    if let Some(fast) = is_already_whnf_fast(env, &tc, DeltaMode::Off, e) {
        return Ok(fast);
    }
    eval_and_readback_with_rollback_impl(env, &mut tc, DeltaMode::Off, e, true, false)
}

/// Single delta-unfolding step for safe `Decl::Definition` heads.
/// Never unfolds `Decl::Theorem`, `Decl::Opaque`, `Decl::Axiom`, `Constructor`, `Inductive`,
/// `Recursor`, or `Quot` (matches official Lean 4 kernel).
/// Uses `DeclMeta::used_args` / `lam_arity` to peel leading lambdas and skip dead arguments.
pub fn unfold_definition_step<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
) -> Result<Option<ExprId>, KernelError> {
    let expr_mark = tc.scratch.expr_buf.len();
    let lvl_mark = tc.scratch.level_buf.len();
    let res = unfold_definition_step_inner(env, tc, e, expr_mark);
    tc.scratch.expr_buf.truncate(expr_mark);
    tc.scratch.level_buf.truncate(lvl_mark);
    res
}

fn unfold_definition_step_inner<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    e: ExprId,
    expr_mark: usize,
) -> Result<Option<ExprId>, KernelError> {
    let head = unwrap_app_spine_into(&tc.pool, e, &mut tc.scratch.expr_buf)?;
    let args_end = tc.scratch.expr_buf.len();
    let args_len = args_end - expr_mark;
    let Some(hot) = tc.pool.get_expr(head) else {
        return Err(KernelError::new(
            "INVALID_EXPR",
            format!("ExprId({}) out of bounds", head.0),
        ));
    };
    if hot.tag != ExprTag::Const {
        return Ok(None);
    }

    let name = NameId(hot.a);
    let Some(decl_id) = env.get_registered(tc.decl_cutoff, name) else {
        return Ok(None);
    };

    let (level_params, val) = match env.arena.get_decl(decl_id) {
        Decl::Definition {
            level_params,
            val,
            safety: DefinitionSafety::Safe,
            ..
        } => (level_params.as_ref(), *val),
        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => return Ok(None),
    };

    let ls_ref = {
        let ls = tc
            .pool
            .get_const_levels(head)
            .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid Const level slice"))?;
        if ls.len() != level_params.len() {
            return Err(KernelError::new(
                "CONST_LEVEL_ARITY",
                format!(
                    "constant {} expects {} universe args, got {}",
                    env.arena.format_name(name),
                    level_params.len(),
                    ls.len()
                ),
            ));
        }
        push_level_slice(&mut tc.scratch.level_buf, ls)
    };

    if args_len == 0 {
        let ls = get_level_slice(&tc.scratch.level_buf, ls_ref);
        return Ok(Some(tc.pool.subst_levels(val, level_params, ls)));
    }

    let meta = env.arena.get_decl_meta(decl_id);
    let tracked = (meta.lam_arity as usize).min(64);

    if tracked > 0 && args_len >= tracked {
        let mut body = tc.pool.strip_mdata(val);
        let mut peeled = 0usize;
        while peeled < tracked {
            let bhot = tc.pool.get_expr(body).ok_or_else(|| {
                KernelError::new("INVALID_EXPR", "invalid ExprId in definition body")
            })?;
            if bhot.tag == ExprTag::Lam {
                body = tc.pool.strip_mdata(ExprId(bhot.b));
                peeled += 1;
            } else {
                break;
            }
        }
        if peeled == tracked {
            let ls = get_level_slice(&tc.scratch.level_buf, ls_ref);
            let inst_body = tc.pool.subst_levels(body, level_params, ls);
            // `#0` corresponds to `args[tracked - 1]`, `#(tracked - 1)` to `args[0]`.
            let dummy_unused = tc.pool.mk_sort(LevelId::ZERO);
            let rev_mark = tc.scratch.expr_buf.len();
            for i in (0..tracked).rev() {
                let v = if ((meta.used_args >> i) & 1) == 0 {
                    dummy_unused
                } else {
                    tc.scratch.expr_buf[expr_mark + i]
                };
                tc.scratch.expr_buf.push(v);
            }
            let mut res = tc
                .pool
                .instantiate_bvars(inst_body, &tc.scratch.expr_buf[rev_mark..]);
            for &extra in &tc.scratch.expr_buf[expr_mark + tracked..args_end] {
                res = tc.pool.mk_app(res, extra);
            }
            return Ok(Some(res));
        }
    }

    let ls = get_level_slice(&tc.scratch.level_buf, ls_ref);
    let mut res = tc.pool.subst_levels(val, level_params, ls);
    for &arg in &tc.scratch.expr_buf[expr_mark..args_end] {
        res = tc.pool.mk_app(res, arg);
    }
    Ok(Some(res))
}

// ============================================================================
// Level Slice Helpers on `ScratchArena::level_buf`
// ============================================================================

#[inline]
fn push_level_slice(buf: &mut Vec<LevelId>, levels: &[LevelId]) -> LevelSliceRef {
    if levels.is_empty() {
        return EMPTY_LEVEL_SLICE;
    }
    let start = u32::try_from(buf.len()).expect("ScratchArena::level_buf overflow");
    let len = u32::try_from(levels.len()).expect("LevelSliceRef length overflow");
    buf.extend_from_slice(levels);
    LevelSliceRef { start, len }
}

#[inline]
fn push_name_slice_as_levels(buf: &mut Vec<LevelId>, names: &[NameId]) -> LevelSliceRef {
    if names.is_empty() {
        return EMPTY_LEVEL_SLICE;
    }
    let start = u32::try_from(buf.len()).expect("ScratchArena::level_buf overflow");
    let len = u32::try_from(names.len()).expect("LevelSliceRef length overflow");
    for &n in names {
        buf.push(LevelId(n.0));
    }
    LevelSliceRef { start, len }
}

#[inline]
fn get_level_slice(buf: &[LevelId], slice: LevelSliceRef) -> &[LevelId] {
    if slice.len == 0 {
        return &[];
    }
    let s = slice.start as usize;
    &buf[s..s + slice.len as usize]
}

#[inline]
fn with_name_slice_from_levels<R>(
    buf: &[LevelId],
    lp: LevelSliceRef,
    f: impl FnOnce(&[NameId]) -> R,
) -> R {
    let p_slice = get_level_slice(buf, lp);
    let n = p_slice.len();
    if n <= 16 {
        let mut arr = [NameId::ANONYMOUS; 16];
        for (dst, &l) in arr[..n].iter_mut().zip(p_slice.iter()) {
            *dst = NameId(l.0);
        }
        f(&arr[..n])
    } else {
        let vec: Vec<NameId> = p_slice.iter().map(|l| NameId(l.0)).collect();
        f(&vec)
    }
}

#[inline]
fn subst_level_with_ref(
    pool: &mut ExprPool<'_>,
    level_buf: &[LevelId],
    lvl: LevelId,
    lp: LevelSliceRef,
    la: LevelSliceRef,
) -> LevelId {
    if lp.len == 0 || la.len == 0 {
        return lvl;
    }
    let a_slice = get_level_slice(level_buf, la);
    with_name_slice_from_levels(level_buf, lp, |params| {
        pool.levels.instantiate_level_params(lvl, params, a_slice)
    })
}

fn inst_const_levels_into(
    pool: &mut ExprPool<'_>,
    level_buf: &mut Vec<LevelId>,
    level_cache: &mut LevelSliceCache,
    expr: ExprId,
    lp: LevelSliceRef,
    la: LevelSliceRef,
) -> Result<LevelSliceRef, KernelError> {
    let raw_ls = pool
        .get_const_levels(expr)
        .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid Const level slice"))?;
    let rn = raw_ls.len();
    let p_slice = get_level_slice(level_buf, lp);
    let a_slice = get_level_slice(level_buf, la);
    let pn = p_slice.len().min(a_slice.len());
    if pn == 0 {
        return Ok(level_cache.push_levels(level_buf, raw_ls));
    }
    if rn <= 16 && pn <= 16 {
        let mut raw_arr = [LevelId::ZERO; 16];
        raw_arr[..rn].copy_from_slice(raw_ls);
        let mut p_arr = [NameId::ANONYMOUS; 16];
        for (dst, &l) in p_arr[..pn].iter_mut().zip(p_slice[..pn].iter()) {
            *dst = NameId(l.0);
        }
        let mut a_arr = [LevelId::ZERO; 16];
        a_arr[..pn].copy_from_slice(&a_slice[..pn]);
        let mut out_arr = [LevelId::ZERO; 16];
        for (dst, &l) in out_arr[..rn].iter_mut().zip(&raw_arr[..rn]) {
            *dst = if l == LevelId::ZERO {
                LevelId::ZERO
            } else {
                match pool.levels.get(l) {
                    LevelNode::Zero => LevelId::ZERO,
                    LevelNode::Param(p) => {
                        let mut found = l;
                        for i in 0..pn {
                            if p_arr[i] == p {
                                found = a_arr[i];
                                break;
                            }
                        }
                        found
                    }
                    LevelNode::Succ(_) | LevelNode::Max(..) | LevelNode::IMax(..) => pool
                        .levels
                        .instantiate_level_params(l, &p_arr[..pn], &a_arr[..pn]),
                }
            };
        }
        Ok(level_cache.push_levels(level_buf, &out_arr[..rn]))
    } else {
        let raw_vec = raw_ls.to_vec();
        let p_vec: Vec<NameId> = p_slice[..pn].iter().map(|l| NameId(l.0)).collect();
        let a_vec = a_slice[..pn].to_vec();
        let start = u32::try_from(level_buf.len()).expect("ScratchArena::level_buf overflow");
        for l in raw_vec {
            let out_l = pool.levels.instantiate_level_params(l, &p_vec, &a_vec);
            level_buf.push(out_l);
        }
        Ok(LevelSliceRef {
            start,
            len: rn as u32,
        })
    }
}

#[inline]
fn get_val_slice(buf: &[ValId], slice: ValSliceRef) -> &[ValId] {
    if slice.len == 0 {
        return &[];
    }
    let s = slice.start as usize;
    &buf[s..s + slice.len as usize]
}

#[inline]
fn push_spine_to_val_buf(tc: &mut TcState<'_>, mut spine: SpineId) -> ValSliceRef {
    if spine == EMPTY_SPINE {
        return EMPTY_VAL_SLICE;
    }
    let start = u32::try_from(tc.scratch.val_buf.len()).expect("ScratchArena::val_buf overflow");
    while spine != EMPTY_SPINE {
        let node = *tc.nbe.get_spine(spine);
        tc.scratch.val_buf.push(node.arg);
        spine = node.prev;
    }
    let len = u32::try_from(tc.scratch.val_buf.len() - start as usize)
        .expect("ValSliceRef length overflow");
    ValSliceRef { start, len }
}

#[inline]
fn push_spine_from_val_slice(
    nbe: &mut TypedBumpArena<NbeVal, NbeEnvFrame, NbeSpine>,
    mut base: SpineId,
    slice: &[ValId],
) -> SpineId {
    for &v in slice.iter().rev() {
        base = nbe.alloc_spine(NbeSpine { arg: v, prev: base });
    }
    base
}

#[inline]
fn pop_val_slice(val_buf: &mut Vec<ValId>, slice: ValSliceRef) {
    if slice.len > 0 {
        debug_assert!(slice.start as usize <= val_buf.len());
        val_buf.truncate(slice.start as usize);
    }
}

// ============================================================================
// Iterative Explicit-Stack NbE Evaluator
// ============================================================================

#[derive(Copy, Clone)]
enum QuotRedKind {
    Lift,
    Ind,
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
enum DeltaMode {
    Off = 0,
    AbbrevNat = 1,
    AbbrevStrict = 2,
    Full = 3,
}

#[derive(Copy, Clone, Debug)]
enum NatArg {
    Small(u64),
    Big(u32),
}

#[derive(Copy, Clone, Debug)]
enum WhnfFrame {
    MemoThunk {
        thunk_val: ValId,
        spine: SpineId,
        spine_len: u32,
        prev_delta: DeltaMode,
    },
    MemoFVar {
        fvar: FVarId,
        delta_used: DeltaMode,
        spine: SpineId,
        spine_len: u32,
    },
    MemoClosedExpr {
        expr: ExprId,
        delta_used: DeltaMode,
        spine: SpineId,
        spine_len: u32,
    },
    ReduceProj {
        struct_name: NameId,
        field_idx: u32,
        spine: SpineId,
        spine_len: u32,
        prev_delta: DeltaMode,
    },
    NatSucc {
        const_ls: LevelSliceRef,
        trailing: ValSliceRef,
        prev_delta: DeltaMode,
    },
    NatBinOp1 {
        op: NativeNatBinOp,
        name: NameId,
        const_ls: LevelSliceRef,
        other_arg: ValId,
        arg1_first: bool,
        trailing: ValSliceRef,
        prev_delta: DeltaMode,
    },
    NatBinOp2 {
        op: NativeNatBinOp,
        name: NameId,
        const_ls: LevelSliceRef,
        first_nat: NatArg,
        first_val: ValId,
        arg1_first: bool,
        trailing: ValSliceRef,
        prev_delta: DeltaMode,
    },
    QuotReduce {
        kind: QuotRedKind,
        name: NameId,
        const_ls: LevelSliceRef,
        args: ValSliceRef,
        prev_delta: DeltaMode,
    },
    RecursorMajor {
        name: NameId,
        const_ls: LevelSliceRef,
        args: ValSliceRef,
        major_idx: usize,
        prev_delta: DeltaMode,
    },
    StringExpandRec {
        rec_name: NameId,
        const_ls: LevelSliceRef,
        args: ValSliceRef,
        major_idx: usize,
        prev_delta: DeltaMode,
    },
    StringExpandProj {
        struct_name: NameId,
        field_idx: u32,
        spine: SpineId,
        spine_len: u32,
        prev_delta: DeltaMode,
    },
}

impl std::fmt::Debug for QuotRedKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuotRedKind::Lift => f.write_str("Lift"),
            QuotRedKind::Ind => f.write_str("Ind"),
        }
    }
}

const LEVEL_SLICE_CACHE_SETS: usize = 64;
const LEVEL_SLICE_CACHE_ARITY: usize = 4;

#[derive(Copy, Clone, Debug)]
struct LevelSliceCacheEntry {
    generation: u32,
    len: u8,
    levels: [LevelId; LEVEL_SLICE_CACHE_ARITY],
    slice: LevelSliceRef,
}

const EMPTY_LEVEL_SLICE_CACHE_ENTRY: LevelSliceCacheEntry = LevelSliceCacheEntry {
    generation: 0,
    len: 0,
    levels: [LevelId::ZERO; LEVEL_SLICE_CACHE_ARITY],
    slice: EMPTY_LEVEL_SLICE,
};

/// Invocation-scoped 2-way set-associative deduplication cache for short `level_buf` slices.
/// Cleared in O(1) on invocation return (`WhnfEvalScratch::clear_o1`) and whenever `nbe_gc`
/// compacts `level_buf`, preventing duplicate polymorphic universe pushes during reduction.
#[derive(Debug)]
struct LevelSliceCache {
    generation: u32,
    entries: Box<[[LevelSliceCacheEntry; 2]; LEVEL_SLICE_CACHE_SETS]>,
}

impl LevelSliceCache {
    fn new() -> Self {
        Self {
            generation: 1,
            entries: Box::new([[EMPTY_LEVEL_SLICE_CACHE_ENTRY; 2]; LEVEL_SLICE_CACHE_SETS]),
        }
    }

    #[inline]
    fn clear_o1(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.entries.fill([EMPTY_LEVEL_SLICE_CACHE_ENTRY; 2]);
            self.generation = 1;
        }
    }

    #[inline]
    fn push_levels(&mut self, buf: &mut Vec<LevelId>, levels: &[LevelId]) -> LevelSliceRef {
        let n = levels.len();
        if n == 0 {
            return EMPTY_LEVEL_SLICE;
        }
        if n <= LEVEL_SLICE_CACHE_ARITY {
            let mut h = n as u32;
            for &l in levels {
                h = h.wrapping_mul(0x9e37_79b1) ^ l.0;
            }
            let set_idx = ((h ^ (h >> 16)) as usize) & (LEVEL_SLICE_CACHE_SETS - 1);
            let gen = self.generation;
            let set = &mut self.entries[set_idx];
            if set[0].generation == gen
                && set[0].len as usize == n
                && set[0].levels[..n] == *levels
            {
                return set[0].slice;
            }
            if set[1].generation == gen
                && set[1].len as usize == n
                && set[1].levels[..n] == *levels
            {
                set.swap(0, 1);
                return set[0].slice;
            }
            let slice = push_level_slice(buf, levels);
            set[1] = set[0];
            set[0].generation = gen;
            set[0].len = n as u8;
            set[0].levels[..n].copy_from_slice(levels);
            set[0].slice = slice;
            return slice;
        }
        push_level_slice(buf, levels)
    }

    #[inline]
    fn push_names(&mut self, buf: &mut Vec<LevelId>, names: &[NameId]) -> LevelSliceRef {
        let n = names.len();
        if n == 0 {
            return EMPTY_LEVEL_SLICE;
        }
        if n <= LEVEL_SLICE_CACHE_ARITY {
            let mut tmp = [LevelId::ZERO; LEVEL_SLICE_CACHE_ARITY];
            for (dst, &nm) in tmp[..n].iter_mut().zip(names.iter()) {
                *dst = LevelId(nm.0);
            }
            return self.push_levels(buf, &tmp[..n]);
        }
        push_name_slice_as_levels(buf, names)
    }
}

#[derive(Debug)]
pub(crate) struct WhnfEvalScratch {
    stack: Vec<WhnfFrame>,
    closed_memo: GenMap<u64, ValId>,
    fvar_memo: GenMap<u64, ValId>,
    level_slice_cache: LevelSliceCache,
    // A count-bounded cache can otherwise pin gigabytes in just a few large
    // literal results. Charge admission conservatively until this invocation
    // ends; small values and all nonliteral memoization keep their old policy.
    closed_big_budget_left: u64,
}

const CLOSED_BIG_MEMO_BUDGET: u64 = 4 * 1024 * 1024;

impl WhnfEvalScratch {
    pub(crate) fn new() -> Self {
        Self {
            stack: Vec::with_capacity(64),
            closed_memo: GenMap::with_growable_pow2(1 << 8, 1 << 20),
            fvar_memo: GenMap::with_growable_pow2(1 << 6, 1 << 18),
            level_slice_cache: LevelSliceCache::new(),
            closed_big_budget_left: CLOSED_BIG_MEMO_BUDGET,
        }
    }

    #[inline]
    pub(crate) fn clear_o1(&mut self) {
        self.stack.clear();
        self.closed_memo.clear_o1();
        self.fvar_memo.clear_o1();
        self.level_slice_cache.clear_o1();
        self.closed_big_budget_left = CLOSED_BIG_MEMO_BUDGET;
    }

    pub(crate) fn shrink_if_bloated(&mut self) {
        if self.stack.capacity() > 16_384 {
            self.stack.clear();
            self.stack.shrink_to(4_096);
        }
        self.closed_memo.shrink_to_if_gt(1 << 15, 1 << 8);
        self.fvar_memo.shrink_to_if_gt(1 << 13, 1 << 6);
    }
}

#[inline(always)]
fn closed_memo_key(expr: ExprId, delta: DeltaMode) -> u64 {
    ((expr.0 as u64) << 2) | (delta as u64)
}

#[inline(always)]
fn fvar_memo_key(fvar: FVarId, delta: DeltaMode) -> u64 {
    ((fvar.0 as u64) << 2) | (delta as u64)
}

enum EvalState {
    EvalExpr {
        expr: ExprId,
        env: EnvId,
        env_len: u32,
        lp: LevelSliceRef,
        la: LevelSliceRef,
        spine: SpineId,
        spine_len: u32,
    },
    ApplySpine {
        val: ValId,
        spine: SpineId,
        spine_len: u32,
    },
    ApplyConst {
        name: NameId,
        const_ls: LevelSliceRef,
        spine: SpineId,
        spine_len: u32,
    },
    DeltaUnfold {
        name: NameId,
        const_ls: LevelSliceRef,
        spine: SpineId,
        spine_len: u32,
    },
    ReturnVal(ValId),
}

#[inline]
fn env_lookup(tc: &TcState<'_>, mut env: EnvId, mut idx: u32) -> ValId {
    while idx > 0 {
        env = tc.nbe.get_env(env).prev;
        idx -= 1;
    }
    tc.nbe.get_env(env).val
}

#[inline]
fn concat_spines(
    tc: &mut TcState<'_>,
    first: SpineId,
    second: SpineId,
    second_len: u32,
) -> (SpineId, u32) {
    if first == EMPTY_SPINE {
        return (second, second_len);
    }
    if second == EMPTY_SPINE {
        // Appending no arguments preserves this immutable chain. Rebuilding it
        // needlessly retains duplicate nodes until the evaluator is rolled back.
        let mut len = 0;
        let mut cur = first;
        while cur != EMPTY_SPINE {
            len += 1;
            cur = tc.nbe.get_spine(cur).prev;
        }
        return (first, len);
    }
    let n1 = *tc.nbe.get_spine(first);
    if n1.prev == EMPTY_SPINE {
        let sp = tc.nbe.alloc_spine(NbeSpine {
            arg: n1.arg,
            prev: second,
        });
        return (sp, second_len + 1);
    }
    let n2 = *tc.nbe.get_spine(n1.prev);
    if n2.prev == EMPTY_SPINE {
        let sp2 = tc.nbe.alloc_spine(NbeSpine {
            arg: n2.arg,
            prev: second,
        });
        let sp1 = tc.nbe.alloc_spine(NbeSpine {
            arg: n1.arg,
            prev: sp2,
        });
        return (sp1, second_len + 2);
    }
    let mark = tc.scratch.val_buf.len();
    let mut cur = first;
    while cur != EMPTY_SPINE {
        let node = *tc.nbe.get_spine(cur);
        tc.scratch.val_buf.push(node.arg);
        cur = node.prev;
    }
    let count = (tc.scratch.val_buf.len() - mark) as u32;
    let sp = push_spine_from_val_slice(&mut tc.nbe, second, &tc.scratch.val_buf[mark..]);
    tc.scratch.val_buf.truncate(mark);
    (sp, second_len + count)
}

#[inline]
fn alloc_big_nat_val(tc: &mut TcState<'_>, b: BigUint) -> ValId {
    if let Some(small) = b.to_u64() {
        return tc.nbe.alloc_val(NbeVal::LitNatSmall(small));
    }
    let idx = tc.scratch.alloc_big_nat(b);
    tc.nbe.alloc_val(NbeVal::LitNatBig(idx))
}

#[inline]
fn alloc_nat_val(tc: &mut TcState<'_>, val: NatVal) -> ValId {
    match val {
        NatVal::Small(n) => tc.nbe.alloc_val(NbeVal::LitNatSmall(n)),
        NatVal::Big(b) => alloc_big_nat_val(tc, b),
    }
}

#[inline]
fn val_as_nat_arg(tc: &TcState<'_>, env: &KernelEnv<'_>, val: ValId) -> Option<NatArg> {
    match *tc.nbe.get_val(val) {
        NbeVal::LitNatSmall(n) => Some(NatArg::Small(n)),
        NbeVal::LitNatBig(idx) => Some(NatArg::Big(idx)),
        NbeVal::ConstLazy { name, levels, spine }
            if levels.len == 0
                && spine == EMPTY_SPINE
                && Some(name) == env.well_known.nat_zero
                && env.is_registered(tc.decl_cutoff, name) =>
        {
            Some(NatArg::Small(0))
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => None,
    }
}

#[inline]
fn eval_nat_succ_arg(tc: &mut TcState<'_>, arg: NatArg) -> ValId {
    match arg {
        NatArg::Small(n) => match n.checked_add(1) {
            Some(s) => tc.nbe.alloc_val(NbeVal::LitNatSmall(s)),
            None => alloc_big_nat_val(tc, BigUint::from(u64::MAX as u128 + 1)),
        },
        NatArg::Big(idx) => {
            let res = &tc.scratch.big_nats[idx as usize] + 1u64;
            alloc_big_nat_val(tc, res)
        }
    }
}

#[inline]
fn is_manifestly_stuck_fvar(tc: &TcState<'_>, val: ValId) -> bool {
    match *tc.nbe.get_val(val) {
        NbeVal::NeutralFVar { .. } => true,
        NbeVal::Thunk { expr, .. } => {
            let clean = tc.pool.strip_mdata(expr);
            matches!(
                tc.pool.get_expr(clean),
                Some(h) if h.tag == ExprTag::FVar
                    && tc.local_ctx.get(FVarId(h.a)).is_none_or(|d| d.val.is_none())
            )
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) => false,
    }
}

#[inline]
fn pending_spine_args(stack: &[WhnfFrame]) -> u32 {
    let mut total: u32 = 0;
    for frame in stack.iter().rev() {
        match *frame {
            WhnfFrame::MemoThunk { spine_len, .. }
            | WhnfFrame::MemoFVar { spine_len, .. }
            | WhnfFrame::MemoClosedExpr { spine_len, .. } => {
                total = total.saturating_add(spine_len);
                if total >= 2 {
                    return total;
                }
            }
            WhnfFrame::ReduceProj { .. } | WhnfFrame::NatSucc { .. } | WhnfFrame::NatBinOp1 { .. } | WhnfFrame::NatBinOp2 { .. } | WhnfFrame::QuotReduce { .. } | WhnfFrame::RecursorMajor { .. } | WhnfFrame::StringExpandRec { .. } | WhnfFrame::StringExpandProj { .. } => break,
        }
    }
    total
}

#[inline(always)]
fn is_partial_nat_binop(env: &KernelEnv<'_>, tc: &TcState<'_>, val: ValId) -> bool {
    if let NbeVal::ConstLazy { name, spine, .. } = *tc.nbe.get_val(val) {
        if spine == EMPTY_SPINE || tc.nbe.get_spine(spine).prev == EMPTY_SPINE {
            return env.well_known.nat_bin_op(name).is_some();
        }
    }
    false
}

#[inline]
fn is_k_like_shape(rec: &RecursorInfo) -> bool {
    rec.k && rec.rules.len() == 1 && rec.rules[0].nfields == 0 && rec.all.len() == 1
}

#[inline]
fn is_manifest_ctor_thunk(tc: &TcState<'_>, val: ValId, rec: &RecursorInfo) -> bool {
    if !is_k_like_shape(rec) {
        return false;
    }
    let ctor_name = rec.rules[0].ctor;
    let expected_args = rec.num_params;
    let NbeVal::Thunk { expr, .. } = *tc.nbe.get_val(val) else {
        return false;
    };
    let mut cur = tc.pool.strip_mdata(expr);
    let mut n = 0u32;
    for _ in 0..=expected_args {
        let Some(hot) = tc.pool.get_expr(cur) else {
            return false;
        };
        match hot.tag {
            ExprTag::App => {
                n += 1;
                cur = tc.pool.strip_mdata(ExprId(hot.a));
            }
            ExprTag::Const => {
                return NameId(hot.a) == ctor_name && n == expected_args;
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::LitStr | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => return false,
        }
    }
    false
}

#[inline]
fn is_already_lit_nat(tc: &TcState<'_>, val: ValId) -> bool {
    match *tc.nbe.get_val(val) {
        NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) => true,
        NbeVal::Thunk { expr, .. } => {
            let clean = tc.pool.strip_mdata(expr);
            matches!(tc.pool.get_expr(clean), Some(h) if h.tag == ExprTag::LitNat)
        }
        NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) => false,
    }
}

#[cfg(test)]
fn eval_to_val<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    initial_delta: DeltaMode,
    root_expr: ExprId,
    force_root_proj: bool,
) -> Result<ValId, KernelError> {
    let val_mark = tc.scratch.val_buf.len();
    let previous = tc.nbe.begin_reuse_scope();
    let previous_big = std::mem::take(&mut tc.scratch.big_nat_free);
    let mut ws = tc.scratch.take_whnf_eval_scratch();
    let res = eval_to_val_inner(env, tc, initial_delta, root_expr, force_root_proj, &mut ws);
    tc.scratch.return_whnf_eval_scratch(ws);
    tc.nbe.end_reuse_scope(previous);
    tc.scratch.big_nat_free = previous_big;
    tc.scratch.val_buf.truncate(val_mark);
    res
}

fn eval_to_val_inner<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    initial_delta: DeltaMode,
    root_expr: ExprId,
    force_root_proj: bool,
    ws: &mut WhnfEvalScratch,
) -> Result<ValId, KernelError> {
    let mut delta = initial_delta;
    let mut allow_root_proj = force_root_proj;
    let stack = &mut ws.stack;
    let fvar_memo = &mut ws.fvar_memo;
    let closed_memo = &mut ws.closed_memo;
    let level_cache = &mut ws.level_slice_cache;
    let closed_big_budget_left = &mut ws.closed_big_budget_left;
    let mut state = EvalState::EvalExpr {
        expr: root_expr,
        env: EMPTY_ENV,
        env_len: 0,
        lp: EMPTY_LEVEL_SLICE,
        la: EMPTY_LEVEL_SLICE,
        spine: EMPTY_SPINE,
        spine_len: 0,
    };
    let mut collector = gc::Collector::new(tc);

    loop {
        if collector.due(tc) && collector.collect(tc, &mut state, stack, fvar_memo, closed_memo) {
            level_cache.clear_o1();
        }
        match state {
            EvalState::EvalExpr {
                mut expr,
                env: mut env_id,
                mut env_len,
                lp,
                la,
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
                        let fn_id = ExprId(hot.a);
                        let arg_id = ExprId(hot.b);
                        let arg_val = if let Some(ah) = tc.pool.get_expr(arg_id) {
                            match ah.tag {
                                ExprTag::BVar if ah.a < env_len => {
                                    env_lookup(tc, env_id, ah.a)
                                }
                                ExprTag::LitNat if ah.c == 0 => {
                                    let n = ((ah.b as u64) << 32) | (ah.a as u64);
                                    tc.nbe.alloc_val(NbeVal::LitNatSmall(n))
                                }
                                ExprTag::LitStr => tc.nbe.alloc_val(NbeVal::LitStr(arg_id)),
                                ExprTag::Sort
                                    if (ah.flags & expr_flags::HAS_LEVEL_PARAM) == 0 =>
                                {
                                    tc.nbe.alloc_val(NbeVal::Sort(LevelId(ah.a)))
                                }
                                ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => {
                                    let (arg_env, arg_lp, arg_la) = if ah.loose_bvar_range == 0
                                        && (ah.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                                    {
                                        (EMPTY_ENV, EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)
                                    } else if ah.loose_bvar_range == 0 {
                                        (EMPTY_ENV, lp, la)
                                    } else if (ah.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                                        (env_id, EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)
                                    } else {
                                        (env_id, lp, la)
                                    };
                                    tc.nbe.alloc_val(NbeVal::Thunk {
                                        expr: arg_id,
                                        env: arg_env,
                                        level_params: arg_lp,
                                        level_args: arg_la,
                                    })
                                }
                            }
                        } else {
                            return Err(KernelError::new(
                                "INVALID_EXPR",
                                format!("ExprId({}) out of bounds", arg_id.0),
                            ));
                        };
                        spine = tc.nbe.alloc_spine(NbeSpine {
                            arg: arg_val,
                            prev: spine,
                        });
                        spine_len += 1;
                        state = EvalState::EvalExpr {
                            expr: fn_id,
                            env: env_id,
                            env_len,
                            lp,
                            la,
                            spine,
                            spine_len,
                        };
                    }
                    ExprTag::LetE => {
                        let val_id = ExprId(hot.b);
                        let body_id = ExprId(hot.c);
                        let let_val = if let Some(vh) = tc.pool.get_expr(val_id) {
                            match vh.tag {
                                ExprTag::BVar if vh.a < env_len => {
                                    env_lookup(tc, env_id, vh.a)
                                }
                                ExprTag::LitNat if vh.c == 0 => {
                                    let n = ((vh.b as u64) << 32) | (vh.a as u64);
                                    tc.nbe.alloc_val(NbeVal::LitNatSmall(n))
                                }
                                ExprTag::LitStr => tc.nbe.alloc_val(NbeVal::LitStr(val_id)),
                                ExprTag::Sort
                                    if (vh.flags & expr_flags::HAS_LEVEL_PARAM) == 0 =>
                                {
                                    tc.nbe.alloc_val(NbeVal::Sort(LevelId(vh.a)))
                                }
                                ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::LitNat | ExprTag::Proj | ExprTag::MData | ExprTag::FVar => {
                                    let (val_env, val_lp, val_la) = if vh.loose_bvar_range == 0
                                        && (vh.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                                    {
                                        (EMPTY_ENV, EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)
                                    } else if vh.loose_bvar_range == 0 {
                                        (EMPTY_ENV, lp, la)
                                    } else if (vh.flags & expr_flags::HAS_LEVEL_PARAM) == 0 {
                                        (env_id, EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)
                                    } else {
                                        (env_id, lp, la)
                                    };
                                    tc.nbe.alloc_val(NbeVal::Thunk {
                                        expr: val_id,
                                        env: val_env,
                                        level_params: val_lp,
                                        level_args: val_la,
                                    })
                                }
                            }
                        } else {
                            return Err(KernelError::new(
                                "INVALID_EXPR",
                                format!("ExprId({}) out of bounds", val_id.0),
                            ));
                        };
                        env_id = tc.nbe.alloc_env(NbeEnvFrame {
                            val: let_val,
                            prev: env_id,
                            len: env_len + 1,
                        });
                        env_len += 1;
                        state = EvalState::EvalExpr {
                            expr: body_id,
                            env: env_id,
                            env_len,
                            lp,
                            la,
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
                            let val = tc.nbe.alloc_val(NbeVal::NeutralBVar {
                                idx: idx - env_len,
                                spine,
                            });
                            state = EvalState::ReturnVal(val);
                        }
                    }
                    ExprTag::FVar => {
                        let fvar = FVarId(hot.a);
                        if let Some(decl) = tc.local_ctx.get(fvar) {
                            if let Some(let_expr) = decl.val {
                                // Let-bound FVar zeta-unfolds in BOTH `whnf` and `whnf_core`,
                                // memoized by `(fvar, delta)` to prevent exponential DAG blowup.
                                if let Some(&cached_val) = fvar_memo.get(&fvar_memo_key(fvar, delta)) {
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
                                    lp: EMPTY_LEVEL_SLICE,
                                    la: EMPTY_LEVEL_SLICE,
                                    spine: EMPTY_SPINE,
                                    spine_len: 0,
                                };
                                continue;
                            }
                        }
                        let val = tc.nbe.alloc_val(NbeVal::NeutralFVar { fvar, spine });
                        state = EvalState::ReturnVal(val);
                    }
                    ExprTag::Lam => {
                        if spine_len == 0 {
                            let cb = tc.pool.get_binder(expr).unwrap_or(ColdBinder {
                                name: NameId::ANONYMOUS,
                                info: BinderInfo::Default,
                            });
                            let val = tc.nbe.alloc_val(NbeVal::Lam {
                                binder_name: cb.name,
                                binder_info: cb.info,
                                domain_ty: ExprId(hot.a),
                                body: ExprId(hot.b),
                                env: env_id,
                                level_params: lp,
                                level_args: la,
                            });
                            state = EvalState::ReturnVal(val);
                        } else {
                            // Batch spine beta-reduction: peel consecutive Lambdas in a tight loop.
                            let mut cur = expr;
                            let mut cur_hot = hot;
                            while cur_hot.tag == ExprTag::Lam && spine_len > 0 {
                                let sp_node = *tc.nbe.get_spine(spine);
                                spine = sp_node.prev;
                                spine_len -= 1;
                                env_id = tc.nbe.alloc_env(NbeEnvFrame {
                                    val: sp_node.arg,
                                    prev: env_id,
                                    len: env_len + 1,
                                });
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
                                lp,
                                la,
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
                        let cb = tc.pool.get_binder(expr).unwrap_or(ColdBinder {
                            name: NameId::ANONYMOUS,
                            info: BinderInfo::Default,
                        });
                        let val = tc.nbe.alloc_val(NbeVal::Pi {
                            binder_name: cb.name,
                            binder_info: cb.info,
                            domain_ty: ExprId(hot.a),
                            body: ExprId(hot.b),
                            env: env_id,
                            level_params: lp,
                            level_args: la,
                        });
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
                        let inst_l = if lp.len > 0 && la.len > 0 {
                            subst_level_with_ref(
                                &mut tc.pool,
                                &tc.scratch.level_buf,
                                raw_l,
                                lp,
                                la,
                            )
                        } else {
                            raw_l
                        };
                        let val = tc.nbe.alloc_val(NbeVal::Sort(inst_l));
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
                            tc.nbe.alloc_val(NbeVal::LitNatSmall(n))
                        } else {
                            let b = tc
                                .pool
                                .get_bignat(expr)
                                .ok_or_else(|| KernelError::new("INVALID_EXPR", "invalid LitNat node"))?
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
                        let val = tc.nbe.alloc_val(NbeVal::LitStr(expr));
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
                            lp,
                            la,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        };
                    }
                    ExprTag::Const => {
                        let name = NameId(hot.a);
                        let const_ls = if hot.c == 0 {
                            EMPTY_LEVEL_SLICE
                        } else if lp.len == 0
                            || la.len == 0
                            || (hot.flags & expr_flags::HAS_LEVEL_PARAM) == 0
                        {
                            let raw_ls = tc.pool.get_const_levels(expr).ok_or_else(|| {
                                KernelError::new("INVALID_EXPR", "invalid Const level slice")
                            })?;
                            level_cache.push_levels(&mut tc.scratch.level_buf, raw_ls)
                        } else {
                            inst_const_levels_into(
                                &mut tc.pool,
                                &mut tc.scratch.level_buf,
                                level_cache,
                                expr,
                                lp,
                                la,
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
            } => {
                match *tc.nbe.get_val(val) {
                    NbeVal::Thunk {
                        expr,
                        env: t_env,
                        level_params,
                        level_args,
                    } => {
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
                            lp: level_params,
                            la: level_args,
                            spine: EMPTY_SPINE,
                            spine_len: 0,
                        };
                    }
                    NbeVal::Lam {
                        body,
                        env: c_env,
                        level_params,
                        level_args,
                        ..
                    } => {
                        if spine_len == 0 {
                            state = EvalState::ReturnVal(val);
                        } else {
                            let sp_node = *tc.nbe.get_spine(spine);
                            let c_env_len = compute_env_len(tc, c_env);
                            let new_env = tc.nbe.alloc_env(NbeEnvFrame {
                                val: sp_node.arg,
                                prev: c_env,
                                len: c_env_len + 1,
                            });
                            let new_env_len = c_env_len + 1;
                            state = EvalState::EvalExpr {
                                expr: body,
                                env: new_env,
                                env_len: new_env_len,
                                lp: level_params,
                                la: level_args,
                                spine: sp_node.prev,
                                spine_len: spine_len - 1,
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
                            let (combined, comb_len) = concat_spines(tc, old_spine, spine, spine_len);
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
                            let (combined, _) = concat_spines(tc, old_spine, spine, spine_len);
                            let nv = tc.nbe.alloc_val(NbeVal::NeutralFVar {
                                fvar,
                                spine: combined,
                            });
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
                            let (combined, _) = concat_spines(tc, old_spine, spine, spine_len);
                            let nv = tc.nbe.alloc_val(NbeVal::NeutralBVar {
                                idx,
                                spine: combined,
                            });
                            state = EvalState::ReturnVal(nv);
                        }
                    }
                    NbeVal::NeutralProj {
                        struct_name,
                        field_idx,
                        struct_val,
                        spine: old_spine,
                    } => {
                        if spine_len == 0 {
                            state = EvalState::ReturnVal(val);
                        } else {
                            let (combined, _) = concat_spines(tc, old_spine, spine, spine_len);
                            let nv = tc.nbe.alloc_val(NbeVal::NeutralProj {
                                struct_name,
                                field_idx,
                                struct_val,
                                spine: combined,
                            });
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
                }
            }

            EvalState::ApplyConst {
                name,
                const_ls,
                spine,
                spine_len,
            } => {
                // 1. Native `Nat.succ` + 14 binary `Nat` ops (strictly excluding `Nat.log2`/`Nat.pred`).
                if const_ls.len == 0
                    && Some(name) == env.well_known.nat_succ
                    && spine_len >= 1
                    && env.is_registered(tc.decl_cutoff, name)
                {
                    let sp0 = *tc.nbe.get_spine(spine);
                    let arg0 = sp0.arg;
                    if let Some(n0) = val_as_nat_arg(tc, env, arg0) {
                        let res = eval_nat_succ_arg(tc, n0);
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
                    if const_ls.len == 0 && env.is_registered(tc.decl_cutoff, name) {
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
                                        NativeNatEval::Reduced(res_val) => {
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
                                            let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                                name,
                                                levels: const_ls,
                                                spine,
                                            });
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
                                                let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                                    name,
                                                    levels: const_ls,
                                                    spine,
                                                });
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
                            let val = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                name,
                                levels: const_ls,
                                spine,
                            });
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
                    let major_idx = (rec.num_params
                        + rec.num_motives
                        + rec.num_minors
                        + rec.num_indices) as usize;
                    if (spine_len as usize) > major_idx {
                        if const_ls.len as usize != rec.level_params.len() {
                            return Err(KernelError::new(
                                "CONST_LEVEL_ARITY",
                                format!(
                                    "recursor {} expects {} universe args, got {}",
                                    env.arena.format_name(name),
                                    rec.level_params.len(),
                                    const_ls.len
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
                            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => false,
                        };
                        let fast_step = if immediate_major {
                            let allow_infer_eta = delta != DeltaMode::AbbrevStrict;
                            Some(try_reduce_recursor_with_major(
                                env,
                                tc,
                                level_cache,
                                rec,
                                const_ls,
                                args,
                                major_idx,
                                major,
                                allow_infer_eta,
                            )?)
                        } else if delta != DeltaMode::AbbrevStrict
                            && is_k_like_shape(rec)
                            && !is_manifest_ctor_thunk(tc, major, rec)
                        {
                            // For K-like recursors (`Eq.rec`, etc.), check type-level K reduction
                            // before forcing `major` so large Prop proofs (`Nat.eq_of_beq_eq_true`
                            // on `10^9`) are not unfolded unnecessarily.
                            try_k_like_rec_step(
                                env,
                                tc,
                                level_cache,
                                rec,
                                const_ls,
                                args,
                                major_idx,
                                major,
                            )?
                        } else {
                            None
                        };
                        if let Some(step) = fast_step {
                            match step {
                                RecStep::Reduced {
                                    rule_rhs,
                                    lp,
                                    la,
                                    spine: r_spine,
                                    spine_len: r_len,
                                } => {
                                    pop_val_slice(&mut tc.scratch.val_buf, args);
                                    state = EvalState::EvalExpr {
                                        expr: rule_rhs,
                                        env: EMPTY_ENV,
                                        env_len: 0,
                                        lp,
                                        la,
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
                                    let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                        name,
                                        levels: const_ls,
                                        spine,
                                    });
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
                            if const_ls.len as usize != level_params.len() {
                                return Err(KernelError::new(
                                    "CONST_LEVEL_ARITY",
                                    format!(
                                        "constant {} expects {} universe args, got {}",
                                        env.arena.format_name(name),
                                        level_params.len(),
                                        const_ls.len
                                    ),
                                ));
                            }

                            // Dead-arg skipping via `DeclMeta::lam_arity` & `DeclMeta::used_args`.
                            let meta = env.arena.get_decl_meta(decl_id);
                            let tracked = (meta.lam_arity as usize).min(64);
                            if tracked > 0 && (spine_len as usize) >= tracked {
                                let mut body = tc.pool.strip_mdata(val_expr);
                                let mut peeled = 0usize;
                                while peeled < tracked {
                                    let bhot = tc.pool.get_expr(body).ok_or_else(|| {
                                        KernelError::new(
                                            "INVALID_EXPR",
                                            "invalid ExprId in definition body",
                                        )
                                    })?;
                                    if bhot.tag == ExprTag::Lam {
                                        body = tc.pool.strip_mdata(ExprId(bhot.b));
                                        peeled += 1;
                                    } else {
                                        break;
                                    }
                                }
                                if peeled == tracked {
                                    let (lp, la) = if !level_params.is_empty()
                                        && tc
                                            .pool
                                            .get_expr(body)
                                            .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0)
                                    {
                                        (
                                            level_cache.push_names(
                                                &mut tc.scratch.level_buf,
                                                level_params,
                                            ),
                                            const_ls,
                                        )
                                    } else {
                                        (EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)
                                    };
                                    let mut cur_spine = spine;
                                    let mut cur_spine_len = spine_len;
                                    let mut new_env = EMPTY_ENV;
                                    let mut dummy_unused: Option<ValId> = None;
                                    for i in 0..tracked {
                                        let sp_node = *tc.nbe.get_spine(cur_spine);
                                        cur_spine = sp_node.prev;
                                        cur_spine_len -= 1;
                                        let arg_val = if ((meta.used_args >> i) & 1) == 0 {
                                            *dummy_unused.get_or_insert_with(|| {
                                                tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO))
                                            })
                                        } else {
                                            sp_node.arg
                                        };
                                        new_env = tc.nbe.alloc_env(NbeEnvFrame {
                                            val: arg_val,
                                            prev: new_env,
                                            len: (i as u32) + 1,
                                        });
                                    }
                                    state = EvalState::EvalExpr {
                                        expr: body,
                                        env: new_env,
                                        env_len: tracked as u32,
                                        lp,
                                        la,
                                        spine: cur_spine,
                                        spine_len: cur_spine_len,
                                    };
                                    continue;
                                }
                            }

                            let (lp, la) = if !level_params.is_empty()
                                && tc
                                    .pool
                                    .get_expr(val_expr)
                                    .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0)
                            {
                                (
                                    level_cache.push_names(
                                        &mut tc.scratch.level_buf,
                                        level_params,
                                    ),
                                    const_ls,
                                )
                            } else {
                                (EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)
                            };
                            state = EvalState::EvalExpr {
                                expr: val_expr,
                                env: EMPTY_ENV,
                                env_len: 0,
                                lp,
                                la,
                                spine,
                                spine_len,
                            };
                            continue;
                        }
                    }
                }

                // Stuck constant / constructor / opaque / axiom / unreduced recursor.
                let val = tc.nbe.alloc_val(NbeVal::ConstLazy {
                    name,
                    levels: const_ls,
                    spine,
                });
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
                                let bytes = tc.scratch.big_nats[*id as usize].bits().div_ceil(64).saturating_mul(8);
                                if bytes <= *closed_big_budget_left {
                                    *closed_big_budget_left -= bytes;
                                    true
                                } else { false }
                            }
                            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => true,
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

                    WhnfFrame::MemoThunk {
                        thunk_val,
                        spine,
                        spine_len,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        let skip_memo = is_partial_nat_binop(env, tc, ret_val)
                            && delta == DeltaMode::Full
                            && (spine_len > 0 || pending_spine_args(stack) > 0);
                        if ret_val != thunk_val && !skip_memo {
                            let forced = *tc.nbe.get_val(ret_val);
                            *tc.nbe.get_val_mut(thunk_val) = forced;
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

                    WhnfFrame::ReduceProj {
                        struct_name,
                        field_idx,
                        spine,
                        spine_len,
                        prev_delta,
                    } => {
                        delta = prev_delta;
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
                                        lp: EMPTY_LEVEL_SLICE,
                                        la: EMPTY_LEVEL_SLICE,
                                        spine: EMPTY_SPINE,
                                        spine_len: 0,
                                    };
                                    continue;
                                }
                            }
                            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_) | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => {}
                        }
                        let stuck = tc.nbe.alloc_val(NbeVal::NeutralProj {
                            struct_name,
                            field_idx,
                            struct_val: ret_val,
                            spine,
                        });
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
                                            spine,
                                            spine_len,
                                        };
                                        continue;
                                    }
                                }
                            }
                        }
                        let stuck = tc.nbe.alloc_val(NbeVal::NeutralProj {
                            struct_name,
                            field_idx,
                            struct_val: ret_val,
                            spine,
                        });
                        state = EvalState::ReturnVal(stuck);
                    }

                    WhnfFrame::NatSucc {
                        const_ls,
                        trailing,
                        prev_delta,
                    } => {
                        delta = prev_delta;
                        if let Some(n) = val_as_nat_arg(tc, env, ret_val) {
                            let res = eval_nat_succ_arg(tc, n);
                            if trailing.len == 0 {
                                state = EvalState::ReturnVal(res);
                            } else {
                                let t_len = trailing.len;
                                let t_spine = push_spine_from_val_slice(
                                    &mut tc.nbe,
                                    EMPTY_SPINE,
                                    get_val_slice(&tc.scratch.val_buf, trailing),
                                );
                                pop_val_slice(&mut tc.scratch.val_buf, trailing);
                                state = EvalState::ApplySpine {
                                    val: res,
                                    spine: t_spine,
                                    spine_len: t_len,
                                };
                            }
                        } else if let Some(succ_name) = env.well_known.nat_succ {
                            let t_spine = push_spine_from_val_slice(
                                &mut tc.nbe,
                                EMPTY_SPINE,
                                get_val_slice(&tc.scratch.val_buf, trailing),
                            );
                            pop_val_slice(&mut tc.scratch.val_buf, trailing);
                            let sp = tc.nbe.alloc_spine(NbeSpine {
                                arg: ret_val,
                                prev: t_spine,
                            });
                            let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                name: succ_name,
                                levels: const_ls,
                                spine: sp,
                            });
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
                            let t_spine = push_spine_from_val_slice(
                                &mut tc.nbe,
                                EMPTY_SPINE,
                                get_val_slice(&tc.scratch.val_buf, trailing),
                            );
                            pop_val_slice(&mut tc.scratch.val_buf, trailing);
                            let sp1 = tc.nbe.alloc_spine(NbeSpine {
                                arg: v1,
                                prev: t_spine,
                            });
                            let sp = tc.nbe.alloc_spine(NbeSpine { arg: v0, prev: sp1 });
                            if delta == DeltaMode::Full {
                                state = EvalState::DeltaUnfold {
                                    name,
                                    const_ls,
                                    spine: sp,
                                    spine_len: sp_len,
                                };
                            } else {
                                let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                    name,
                                    levels: const_ls,
                                    spine: sp,
                                });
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
                            NativeNatEval::Reduced(res_val) => {
                                if trailing.len == 0 {
                                    state = EvalState::ReturnVal(res_val);
                                } else {
                                    let t_len = trailing.len;
                                    let t_spine = push_spine_from_val_slice(
                                        &mut tc.nbe,
                                        EMPTY_SPINE,
                                        get_val_slice(&tc.scratch.val_buf, trailing),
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
                                let t_spine = push_spine_from_val_slice(
                                    &mut tc.nbe,
                                    EMPTY_SPINE,
                                    get_val_slice(&tc.scratch.val_buf, trailing),
                                );
                                pop_val_slice(&mut tc.scratch.val_buf, trailing);
                                let sp1 = tc.nbe.alloc_spine(NbeSpine {
                                    arg: v1,
                                    prev: t_spine,
                                });
                                let sp = tc.nbe.alloc_spine(NbeSpine { arg: v0, prev: sp1 });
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
                                    let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                        name,
                                        levels: const_ls,
                                        spine: sp,
                                    });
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
                            let tail_spine = push_spine_from_val_slice(
                                &mut tc.nbe,
                                EMPTY_SPINE,
                                &tc.scratch.val_buf[tail_start..tail_end],
                            );
                            let sp_len = 1 + (tail_end - tail_start) as u32;
                            pop_val_slice(&mut tc.scratch.val_buf, args);
                            let sp = tc.nbe.alloc_spine(NbeSpine {
                                arg: a_val,
                                prev: tail_spine,
                            });
                            state = EvalState::ApplySpine {
                                val: fn_val,
                                spine: sp,
                                spine_len: sp_len,
                            };
                        } else {
                            let sp = push_spine_from_val_slice(
                                &mut tc.nbe,
                                EMPTY_SPINE,
                                get_val_slice(&tc.scratch.val_buf, args),
                            );
                            pop_val_slice(&mut tc.scratch.val_buf, args);
                            let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                name,
                                levels: const_ls,
                                spine: sp,
                            });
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
                        tc.scratch.val_buf[args.start as usize + major_idx] = ret_val;
                        let rec = env
                            .get_rec(tc.decl_cutoff, name)
                            .expect("RecursorInfo must exist");

                        let allow_infer_eta = delta != DeltaMode::AbbrevStrict;
                        match try_reduce_recursor_with_major(
                            env,
                            tc,
                            level_cache,
                            rec,
                            const_ls,
                            args,
                            major_idx,
                            ret_val,
                            allow_infer_eta,
                        )? {
                            RecStep::Reduced {
                                rule_rhs,
                                lp,
                                la,
                                spine: r_spine,
                                spine_len: r_len,
                            } => {
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                state = EvalState::EvalExpr {
                                    expr: rule_rhs,
                                    env: EMPTY_ENV,
                                    env_len: 0,
                                    lp,
                                    la,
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
                                    lp: EMPTY_LEVEL_SLICE,
                                    la: EMPTY_LEVEL_SLICE,
                                    spine: EMPTY_SPINE,
                                    spine_len: 0,
                                };
                            }
                            RecStep::Stuck => {
                                let sp = push_spine_from_val_slice(
                                    &mut tc.nbe,
                                    EMPTY_SPINE,
                                    get_val_slice(&tc.scratch.val_buf, args),
                                );
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                    name,
                                    levels: const_ls,
                                    spine: sp,
                                });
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
                        let rec = env
                            .get_rec(tc.decl_cutoff, rec_name)
                            .expect("RecursorInfo must exist");
                        let allow_infer_eta = delta != DeltaMode::AbbrevStrict;
                        match try_reduce_recursor_with_major(
                            env,
                            tc,
                            level_cache,
                            rec,
                            const_ls,
                            args,
                            major_idx,
                            ret_val,
                            allow_infer_eta,
                        )? {
                            RecStep::Reduced {
                                rule_rhs,
                                lp,
                                la,
                                spine: r_spine,
                                spine_len: r_len,
                            } => {
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                state = EvalState::EvalExpr {
                                    expr: rule_rhs,
                                    env: EMPTY_ENV,
                                    env_len: 0,
                                    lp,
                                    la,
                                    spine: r_spine,
                                    spine_len: r_len,
                                };
                            }
                            RecStep::ExpandLitStr(_) | RecStep::Stuck => {
                                let sp = push_spine_from_val_slice(
                                    &mut tc.nbe,
                                    EMPTY_SPINE,
                                    get_val_slice(&tc.scratch.val_buf, args),
                                );
                                pop_val_slice(&mut tc.scratch.val_buf, args);
                                let stuck = tc.nbe.alloc_val(NbeVal::ConstLazy {
                                    name: rec_name,
                                    levels: const_ls,
                                    spine: sp,
                                });
                                state = EvalState::ReturnVal(stuck);
                            }
                        }
                    }
                }
            }
        }
    }
}

enum RecStep {
    Reduced {
        rule_rhs: ExprId,
        lp: LevelSliceRef,
        la: LevelSliceRef,
        spine: SpineId,
        spine_len: u32,
    },
    ExpandLitStr(ExprId),
    Stuck,
}

#[inline]
fn spine_exact_len_get(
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
fn rec_rule_levels(
    tc: &mut TcState<'_>,
    level_cache: &mut LevelSliceCache,
    rec: &RecursorInfo,
    rule_rhs: ExprId,
    const_ls: LevelSliceRef,
) -> (LevelSliceRef, LevelSliceRef) {
    if !rec.level_params.is_empty()
        && tc
            .pool
            .get_expr(rule_rhs)
            .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) != 0)
    {
        (
            level_cache.push_names(&mut tc.scratch.level_buf, &rec.level_params),
            const_ls,
        )
    } else {
        (EMPTY_LEVEL_SLICE, EMPTY_LEVEL_SLICE)
    }
}

#[inline]
fn build_rec_prefix_tail_spine(
    tc: &mut TcState<'_>,
    args: ValSliceRef,
    prefix_count: usize,
    major_idx: usize,
) -> (SpineId, u32) {
    let args_start = args.start as usize;
    let args_end = args_start + args.len as usize;
    let tail_start = args_start + major_idx + 1;
    let mut sp = push_spine_from_val_slice(
        &mut tc.nbe,
        EMPTY_SPINE,
        &tc.scratch.val_buf[tail_start..args_end],
    );
    sp = push_spine_from_val_slice(
        &mut tc.nbe,
        sp,
        &tc.scratch.val_buf[args_start..args_start + prefix_count],
    );
    let len = (prefix_count + (args_end - tail_start)) as u32;
    (sp, len)
}

#[allow(clippy::too_many_arguments)]
fn try_reduce_recursor_with_major<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    level_cache: &mut LevelSliceCache,
    rec: &RecursorInfo,
    const_ls: LevelSliceRef,
    args: ValSliceRef,
    major_idx: usize,
    major_val: ValId,
    allow_infer_eta: bool,
) -> Result<RecStep, KernelError> {
    let prefix_count = (rec.num_params + rec.num_motives + rec.num_minors) as usize;
    let args_start = args.start as usize;
    let args_end = args_start + args.len as usize;
    let tail_start = args_start + major_idx + 1;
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
                if let Some(rule) = rec
                    .rules
                    .iter()
                    .find(|r| r.ctor == c_name && r.nfields == ctor.num_fields)
                {
                    let (lp, la) = rec_rule_levels(tc, level_cache, rec, rule.rhs, const_ls);
                    let mut sp = push_spine_from_val_slice(
                        &mut tc.nbe,
                        EMPTY_SPINE,
                        &tc.scratch.val_buf[tail_start..args_end],
                    );
                    sp = push_spine_from_val_slice(
                        &mut tc.nbe,
                        sp,
                        &tc.scratch.val_buf[c_mark + ctor.num_params as usize..c_mark + c_len],
                    );
                    sp = push_spine_from_val_slice(
                        &mut tc.nbe,
                        sp,
                        &tc.scratch.val_buf[args_start..args_start + prefix_count],
                    );
                    tc.scratch.val_buf.truncate(c_mark);
                    let sp_len =
                        (prefix_count + rule.nfields as usize + (args_end - tail_start)) as u32;
                    return Ok(RecStep::Reduced {
                        rule_rhs: rule.rhs,
                        lp,
                        la,
                        spine: sp,
                        spine_len: sp_len,
                    });
                }
            }
            tc.scratch.val_buf.truncate(c_mark);
        }
    }

    // Case B: major is `LitNatSmall` or `LitNatBig` and `Nat` is in `rec.all`.
    if matches!(
        major_copy,
        NbeVal::LitNatSmall(_) | NbeVal::LitNatBig(_)
    ) && env
        .well_known
        .nat
        .is_some_and(|nat_n| rec.all.contains(&nat_n))
    {
        match major_copy {
            NbeVal::LitNatSmall(0) => {
                if let Some(zero_name) = env.well_known.nat_zero {
                    if let Some(rule) = rec
                        .rules
                        .iter()
                        .find(|r| r.ctor == zero_name && r.nfields == 0)
                    {
                        let (lp, la) = rec_rule_levels(tc, level_cache, rec, rule.rhs, const_ls);
                        let (sp, sp_len) =
                            build_rec_prefix_tail_spine(tc, args, prefix_count, major_idx);
                        return Ok(RecStep::Reduced {
                            rule_rhs: rule.rhs,
                            lp,
                            la,
                            spine: sp,
                            spine_len: sp_len,
                        });
                    }
                }
            }
            NbeVal::LitNatSmall(n) => {
                if let Some(succ_name) = env.well_known.nat_succ {
                    if let Some(rule) = rec
                        .rules
                        .iter()
                        .find(|r| r.ctor == succ_name && r.nfields == 1)
                    {
                        let pred_val = tc.nbe.alloc_val(NbeVal::LitNatSmall(n - 1));
                        let (lp, la) = rec_rule_levels(tc, level_cache, rec, rule.rhs, const_ls);
                        let mut sp = push_spine_from_val_slice(
                            &mut tc.nbe,
                            EMPTY_SPINE,
                            &tc.scratch.val_buf[tail_start..args_end],
                        );
                        sp = tc.nbe.alloc_spine(NbeSpine {
                            arg: pred_val,
                            prev: sp,
                        });
                        sp = push_spine_from_val_slice(
                            &mut tc.nbe,
                            sp,
                            &tc.scratch.val_buf[args_start..args_start + prefix_count],
                        );
                        let sp_len = (prefix_count + 1 + (args_end - tail_start)) as u32;
                        return Ok(RecStep::Reduced {
                            rule_rhs: rule.rhs,
                            lp,
                            la,
                            spine: sp,
                            spine_len: sp_len,
                        });
                    }
                }
            }
            NbeVal::LitNatBig(idx) => {
                if let Some(succ_name) = env.well_known.nat_succ {
                    if let Some(rule) = rec
                        .rules
                        .iter()
                        .find(|r| r.ctor == succ_name && r.nfields == 1)
                    {
                        let pred = &tc.scratch.big_nats[idx as usize] - 1u64;
                        let pred_val = alloc_big_nat_val(tc, pred);
                        let (lp, la) = rec_rule_levels(tc, level_cache, rec, rule.rhs, const_ls);
                        let mut sp = push_spine_from_val_slice(
                            &mut tc.nbe,
                            EMPTY_SPINE,
                            &tc.scratch.val_buf[tail_start..args_end],
                        );
                        sp = tc.nbe.alloc_spine(NbeSpine {
                            arg: pred_val,
                            prev: sp,
                        });
                        sp = push_spine_from_val_slice(
                            &mut tc.nbe,
                            sp,
                            &tc.scratch.val_buf[args_start..args_start + prefix_count],
                        );
                        let sp_len = (prefix_count + 1 + (args_end - tail_start)) as u32;
                        return Ok(RecStep::Reduced {
                            rule_rhs: rule.rhs,
                            lp,
                            la,
                            spine: sp,
                            spine_len: sp_len,
                        });
                    }
                }
            }
            NbeVal::Sort(_) | NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitStr(_) | NbeVal::Thunk { .. } => {}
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
        if let Some(step) =
            try_k_like_rec_step(env, tc, level_cache, rec, const_ls, args, major_idx, major_val)?
        {
            return Ok(step);
        }
    }

    // Case E: Structure-Eta on recursor major premise (`ind_meta.structure_eta.can_apply_at_runtime`).
    if allow_infer_eta {
        if let Some((ind_name, nf)) =
            try_structure_eta_recursor(env, tc, rec, const_ls, major_val)?
        {
            let rule = &rec.rules[0];
            let (lp, la) = rec_rule_levels(tc, level_cache, rec, rule.rhs, const_ls);
            let mut sp = push_spine_from_val_slice(
                &mut tc.nbe,
                EMPTY_SPINE,
                &tc.scratch.val_buf[tail_start..args_end],
            );
            for i in (0..nf).rev() {
                let fv = tc.nbe.alloc_val(NbeVal::NeutralProj {
                    struct_name: ind_name,
                    field_idx: i,
                    struct_val: major_val,
                    spine: EMPTY_SPINE,
                });
                sp = tc.nbe.alloc_spine(NbeSpine { arg: fv, prev: sp });
            }
            sp = push_spine_from_val_slice(
                &mut tc.nbe,
                sp,
                &tc.scratch.val_buf[args_start..args_start + prefix_count],
            );
            let sp_len = (prefix_count + nf as usize + (args_end - tail_start)) as u32;
            return Ok(RecStep::Reduced {
                rule_rhs: rule.rhs,
                lp,
                la,
                spine: sp,
                spine_len: sp_len,
            });
        }
    }

    Ok(RecStep::Stuck)
}

#[inline]
fn const_levels_equiv_to_slice(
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
fn try_structure_eta_recursor<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    rec: &RecursorInfo,
    rec_ls: LevelSliceRef,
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
        let rec_levels = get_level_slice(&tc.scratch.level_buf, rec_ls);
        let expected_ind_levels: &[LevelId] =
            if rec_levels.len() == ind_meta.level_params.len() + 1 {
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn try_k_like_rec_step<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    level_cache: &mut LevelSliceCache,
    rec: &RecursorInfo,
    const_ls: LevelSliceRef,
    args: ValSliceRef,
    major_idx: usize,
    major_val: ValId,
) -> Result<Option<RecStep>, KernelError> {
    if !is_k_like_shape(rec) {
        return Ok(None);
    }
    let param_slice = ValSliceRef {
        start: args.start,
        len: rec.num_params,
    };
    if !try_k_like_reduction(env, tc, rec, const_ls, param_slice, major_val)? {
        return Ok(None);
    }
    let rule = &rec.rules[0];
    let prefix_count = (rec.num_params + rec.num_motives + rec.num_minors) as usize;
    let (lp, la) = rec_rule_levels(tc, level_cache, rec, rule.rhs, const_ls);
    let (sp, sp_len) = build_rec_prefix_tail_spine(tc, args, prefix_count, major_idx);
    Ok(Some(RecStep::Reduced {
        rule_rhs: rule.rhs,
        lp,
        la,
        spine: sp,
        spine_len: sp_len,
    }))
}

/// Strict K-like reduction guard (Defense #5):
/// - `rec.k == true` (1 inductive, 1 zero-field constructor)
/// - Infer `major_ty = whnf(infer_type(major)?)` and `ctor_ty = whnf(infer_type(ctor params)?)`
/// - Both must unwrap to `Const(I, ls)` with `I == rec.all[0]` and equivalent levels
/// - Check `is_def_eq(m_arg, c_arg)?` for EVERY index (and param) argument!
fn try_k_like_reduction<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    rec: &RecursorInfo,
    rec_ls: LevelSliceRef,
    param_slice: ValSliceRef,
    major_val: ValId,
) -> Result<bool, KernelError> {
    if rec.rules.len() != 1 || rec.rules[0].nfields != 0 || rec.all.len() != 1 {
        return Ok(false);
    }
    let ind_name = rec.all[0];
    let ctor_name = rec.rules[0].ctor;
    let Some(ctor_info) = env.get_ctor(tc.decl_cutoff, ctor_name) else {
        return Ok(false);
    };

    let rec_levels = get_level_slice(&tc.scratch.level_buf, rec_ls);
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

    let mut ctor_app = tc.pool.mk_const(ctor_name, ctor_levels);
    let major_expr = readback_val(env, tc, major_val)?;
    if tc
        .pool
        .get_expr(major_expr)
        .is_some_and(|h| h.loose_bvar_range != 0)
    {
        // Open term from positivity check: cannot call `infer_type`.
        return Ok(false);
    }

    for i in 0..param_slice.len as usize {
        let pv = tc.scratch.val_buf[param_slice.start as usize + i];
        let pe = readback_val(env, tc, pv)?;
        if tc.pool.get_expr(pe).is_some_and(|h| h.loose_bvar_range != 0) {
            return Ok(false);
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
    let res = try_k_like_compare_types(env, tc, rec, ind_name, major_ty_whnf, ctor_ty_whnf, m_mark);
    tc.scratch.expr_buf.truncate(m_mark);
    res
}

fn try_k_like_compare_types<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    rec: &RecursorInfo,
    ind_name: NameId,
    major_ty_whnf: ExprId,
    ctor_ty_whnf: ExprId,
    m_mark: usize,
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
    for r in np..m_len {
        let ma = tc.scratch.expr_buf[m_mark + r];
        let ca = tc.scratch.expr_buf[c_mark + r];
        if !defeq::is_def_eq(env, tc, ma, ca)? {
            return Ok(false);
        }
    }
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
fn bool_const_val(env: &KernelEnv<'_>, tc: &mut TcState<'_>, b: bool) -> Option<ValId> {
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

enum NativeNatEval {
    Reduced(ValId),
    /// Exceeded `MAX_NAT_RESULT_BITS` (DoS/OOM cap): stay stuck without retrying or delta-unfolding.
    CapExceeded,
    /// Cannot natively evaluate (e.g. `Bool` constructors not registered): may fall back to `DeltaUnfold`.
    CannotEval,
}

#[inline]
fn eval_native_nat_binop_args(
    env: &KernelEnv<'_>,
    tc: &mut TcState<'_>,
    op: NativeNatBinOp,
    (n0, v0): (NatArg, ValId),
    (n1, v1): (NatArg, ValId),
) -> NativeNatEval {
    match op {
        NativeNatBinOp::Add => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => match a.checked_add(b) {
                Some(s) => NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(s))),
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
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(a.saturating_sub(b))))
            }
            (NatArg::Small(_), NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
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
                    NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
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
                    NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(prod as u64)))
                } else {
                    NativeNatEval::Reduced(alloc_big_nat_val(tc, BigUint::from(prod)))
                }
            }
            (NatArg::Small(0), _) | (_, NatArg::Small(0)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
            }
            (NatArg::Big(_), NatArg::Small(1)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(1), NatArg::Big(_)) => NativeNatEval::Reduced(v1),
            (NatArg::Big(i), NatArg::Small(s)) | (NatArg::Small(s), NatArg::Big(i)) => {
                let res = mul_big_small_ref(&tc.scratch.big_nats[i as usize], s);
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                let res = mul_big_ref(
                    &tc.scratch.big_nats[i0 as usize],
                    &tc.scratch.big_nats[i1 as usize],
                );
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
        },
        NativeNatBinOp::Div => match (n0, n1) {
            (_, NatArg::Small(0)) | (NatArg::Small(_), NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
            }
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(a / b)))
            }
            (NatArg::Big(_), NatArg::Small(1)) => NativeNatEval::Reduced(v0),
            (NatArg::Big(i), NatArg::Small(s)) => {
                let a = &tc.scratch.big_nats[i as usize];
                if s.is_power_of_two() {
                    let sh = s.trailing_zeros() as u64;
                    let bits = a.bits();
                    if bits - sh <= 64 {
                        return NativeNatEval::Reduced(
                            tc.nbe.alloc_val(NbeVal::LitNatSmall(big_shr_to_u64(a, sh))),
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
                    return NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(1)));
                }
                let a = &tc.scratch.big_nats[i0 as usize];
                let b = &tc.scratch.big_nats[i1 as usize];
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return NativeNatEval::Reduced(alloc_nat_val(tc, NatVal::from_u128(av / bv)));
                }
                if a < b {
                    NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
                } else {
                    let res = a / b;
                    NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
                }
            }
        },
        NativeNatBinOp::Mod => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(0)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(a)))
            }
            (NatArg::Big(_), NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(a % b)))
            }
            (NatArg::Small(_), NatArg::Big(_)) => NativeNatEval::Reduced(v0),
            (_, NatArg::Small(1)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
            }
            (NatArg::Big(i), NatArg::Small(s)) => {
                let r = big_rem_u64(&tc.scratch.big_nats[i as usize], s);
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(r)))
            }
            (NatArg::Big(i0), NatArg::Big(i1)) => {
                if i0 == i1 {
                    return NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)));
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
            (NatArg::Small(a), NatArg::Small(b)) => match NatVal::Small(a)
                .checked_pow(&NatVal::Small(b))
            {
                Some(r) => NativeNatEval::Reduced(alloc_nat_val(tc, r)),
                None => NativeNatEval::CapExceeded,
            },
            (_, NatArg::Small(0)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(1)))
            }
            (NatArg::Small(0), NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
            }
            (NatArg::Small(1), NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(1)))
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
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(gcd_u64(a, b))))
            }
            (NatArg::Small(0), NatArg::Big(_)) => NativeNatEval::Reduced(v1),
            (NatArg::Big(_), NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(s), NatArg::Big(i)) | (NatArg::Big(i), NatArg::Small(s)) => {
                let r = big_rem_u64(&tc.scratch.big_nats[i as usize], s);
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(gcd_u64(s, r))))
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
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(a & b)))
            }
            (NatArg::Small(s), NatArg::Big(i)) | (NatArg::Big(i), NatArg::Small(s)) => {
                let lo = tc.scratch.big_nats[i as usize]
                    .iter_u64_digits()
                    .next()
                    .unwrap_or(0);
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(s & lo)))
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
                    return NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(lo)));
                }
                let res = a & b;
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
        },
        NativeNatBinOp::Lor => match (n0, n1) {
            (NatArg::Small(a), NatArg::Small(b)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(a | b)))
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
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(a ^ b)))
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
                    return NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)));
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
                        return NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(lo)));
                    }
                }
                let res = a ^ b;
                NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
            }
        },
        NativeNatBinOp::ShiftLeft => match (n0, n1) {
            (NatArg::Small(0), _) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
            }
            (_, NatArg::Small(0)) => NativeNatEval::Reduced(v0),
            (NatArg::Small(a), NatArg::Small(s_u64)) => {
                let Ok(s_u32) = u32::try_from(s_u64) else {
                    return NativeNatEval::CapExceeded;
                };
                if s_u32 < 64 && a.leading_zeros() >= s_u32 {
                    NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(a << s_u32)))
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
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(res)))
            }
            (_, NatArg::Big(_)) => {
                NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
            }
            (NatArg::Big(i), NatArg::Small(s)) => {
                let a = &tc.scratch.big_nats[i as usize];
                let bits = a.bits();
                if s >= bits {
                    NativeNatEval::Reduced(tc.nbe.alloc_val(NbeVal::LitNatSmall(0)))
                } else if bits - s <= 64 {
                    NativeNatEval::Reduced(
                        tc.nbe.alloc_val(NbeVal::LitNatSmall(big_shr_to_u64(a, s))),
                    )
                } else if bits - s <= 128 {
                    let res = BigUint::from(big_shr_to_u128(a, s));
                    NativeNatEval::Reduced(alloc_big_nat_val(tc, res))
                } else {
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

#[inline]
fn compute_env_len(tc: &TcState<'_>, env: EnvId) -> u32 {
    if env == EMPTY_ENV {
        0
    } else {
        tc.nbe.get_env(env).len
    }
}

#[inline]
fn push_env_capped_to_val_buf(tc: &mut TcState<'_>, mut env: EnvId, cap: usize) -> ValSliceRef {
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
fn env_needed_vals(pool: &ExprPool<'_>, domain_ty: ExprId, body: ExprId) -> usize {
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
enum RbHead {
    Fixed(ExprId),
    Proj {
        struct_name: NameId,
        field_idx: u32,
        struct_val: ValId,
    },
}

#[derive(Copy, Clone, Debug)]
enum RbTask {
    Enter(ValId),
    FinishApp {
        val_id: ValId,
        head: RbHead,
        spine_vals: ValSliceRef,
    },
    FinishLamPi {
        val_id: ValId,
        is_lam: bool,
        binder_name: NameId,
        binder_info: BinderInfo,
        dom: ExprId,
        body: ExprId,
        env_vals: ValSliceRef,
        lp: LevelSliceRef,
        la: LevelSliceRef,
    },
    FinishThunk {
        val_id: ValId,
        expr: ExprId,
        env_vals: ValSliceRef,
        lp: LevelSliceRef,
        la: LevelSliceRef,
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

fn readback_val<'a>(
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
        } if spine == EMPTY_SPINE => {
            return Ok(tc
                .pool
                .mk_const(name, get_level_slice(&tc.scratch.level_buf, levels)));
        }
        NbeVal::NeutralFVar { fvar, spine } if spine == EMPTY_SPINE => {
            return Ok(tc.pool.mk_fvar(fvar));
        }
        NbeVal::NeutralBVar { idx, spine } if spine == EMPTY_SPINE => {
            return Ok(tc.pool.mk_bvar(idx));
        }
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::Thunk { .. } => {}
    }

    let val_mark = tc.scratch.val_buf.len();
    let mut rs = tc.scratch.take_rb_scratch();
    let res = readback_val_inner(tc, root_val, &mut rs);
    tc.scratch.return_rb_scratch(rs);
    tc.scratch.val_buf.truncate(val_mark);
    res
}

#[inline]
fn is_trivial_readback_atom(val: &NbeVal) -> bool {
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
fn readback_val_with_closed_harvest<'a>(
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
                if !matches!(*tc.nbe.get_val(vid), NbeVal::ConstLazy { .. }) {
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

fn readback_val_no_env<'a>(tc: &mut TcState<'a>, root_val: ValId) -> Result<ExprId, KernelError> {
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
        } if spine == EMPTY_SPINE => {
            return Ok(tc
                .pool
                .mk_const(name, get_level_slice(&tc.scratch.level_buf, levels)));
        }
        NbeVal::NeutralFVar { fvar, spine } if spine == EMPTY_SPINE => {
            return Ok(tc.pool.mk_fvar(fvar));
        }
        NbeVal::NeutralBVar { idx, spine } if spine == EMPTY_SPINE => {
            return Ok(tc.pool.mk_bvar(idx));
        }
        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::Thunk { .. } => {}
    }
    let val_mark = tc.scratch.val_buf.len();
    let mut rs = tc.scratch.take_rb_scratch();
    let res = readback_val_inner(tc, root_val, &mut rs);
    tc.scratch.return_rb_scratch(rs);
    tc.scratch.val_buf.truncate(val_mark);
    res
}

/// Zero-recursion O(1) materialization of `vid` when `vid` itself or all of its immediate
/// `ConstLazy` spine arguments are already present in `memo` (or trivial atoms).
fn try_readback_shallow_from_memo<'a>(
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
        } => {
            if spine == EMPTY_SPINE {
                let ls = get_level_slice(&tc.scratch.level_buf, levels);
                return Some(tc.pool.mk_const(name, ls));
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
                            | NbeVal::Thunk {
                                env: EMPTY_ENV,
                                level_params: EMPTY_LEVEL_SLICE,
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
            let ls = get_level_slice(&tc.scratch.level_buf, levels);
            let mut acc = tc.pool.mk_const(name, ls);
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
                        } => tc.pool.mk_const(cn, get_level_slice(&tc.scratch.level_buf, cl)),
                        NbeVal::Thunk {
                            expr,
                            env: EMPTY_ENV,
                            level_params: EMPTY_LEVEL_SLICE,
                            ..
                        } => expr,
                        NbeVal::Lam { .. } | NbeVal::Pi { .. } | NbeVal::ConstLazy { .. } | NbeVal::NeutralFVar { .. } | NbeVal::NeutralBVar { .. } | NbeVal::NeutralProj { .. } | NbeVal::LitNatBig(_) | NbeVal::Thunk { .. } => unreachable!("verified ready above"),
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

fn readback_val_inner<'a>(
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
                    } => {
                        let ls = get_level_slice(&tc.scratch.level_buf, levels);
                        let head_e = tc.pool.mk_const(name, ls);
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
                        binder_name,
                        binder_info,
                        domain_ty,
                        body,
                        env: c_env,
                        level_params,
                        level_args,
                    } => {
                        let needed = if c_env == EMPTY_ENV {
                            0
                        } else {
                            env_needed_vals(&tc.pool, domain_ty, body)
                        };
                        let env_vals = push_env_capped_to_val_buf(tc, c_env, needed);
                        if env_vals.len == 0 {
                            let res = finish_lam_pi_readback(
                                &mut tc.pool,
                                &tc.scratch.level_buf,
                                true,
                                binder_name,
                                binder_info,
                                domain_ty,
                                body,
                                &[],
                                level_params,
                                level_args,
                            )?;
                            memo.insert(vid, res);
                        } else {
                            stack.push(RbTask::FinishLamPi {
                                val_id: vid,
                                is_lam: true,
                                binder_name,
                                binder_info,
                                dom: domain_ty,
                                body,
                                env_vals,
                                lp: level_params,
                                la: level_args,
                            });
                            for &ev in get_val_slice(&tc.scratch.val_buf, env_vals).iter().rev() {
                                if !memo.contains_key(&ev) {
                                    stack.push(RbTask::Enter(ev));
                                }
                            }
                        }
                    }
                    NbeVal::Pi {
                        binder_name,
                        binder_info,
                        domain_ty,
                        body,
                        env: c_env,
                        level_params,
                        level_args,
                    } => {
                        let needed = if c_env == EMPTY_ENV {
                            0
                        } else {
                            env_needed_vals(&tc.pool, domain_ty, body)
                        };
                        let env_vals = push_env_capped_to_val_buf(tc, c_env, needed);
                        if env_vals.len == 0 {
                            let res = finish_lam_pi_readback(
                                &mut tc.pool,
                                &tc.scratch.level_buf,
                                false,
                                binder_name,
                                binder_info,
                                domain_ty,
                                body,
                                &[],
                                level_params,
                                level_args,
                            )?;
                            memo.insert(vid, res);
                        } else {
                            stack.push(RbTask::FinishLamPi {
                                val_id: vid,
                                is_lam: false,
                                binder_name,
                                binder_info,
                                dom: domain_ty,
                                body,
                                env_vals,
                                lp: level_params,
                                la: level_args,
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
                        level_params,
                        level_args,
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
                            let e1 = subst_expr_with_ref(
                                &mut tc.pool,
                                &tc.scratch.level_buf,
                                expr,
                                level_params,
                                level_args,
                            );
                            memo.insert(vid, e1);
                        } else {
                            stack.push(RbTask::FinishThunk {
                                val_id: vid,
                                expr,
                                env_vals,
                                lp: level_params,
                                la: level_args,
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
                binder_name,
                binder_info,
                dom,
                body,
                env_vals,
                lp,
                la,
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
                    &tc.scratch.level_buf,
                    is_lam,
                    binder_name,
                    binder_info,
                    dom,
                    body,
                    &tc.scratch.expr_buf[expr_mark..],
                    lp,
                    la,
                );
                tc.scratch.expr_buf.truncate(expr_mark);
                memo.insert(val_id, res?);
            }

            RbTask::FinishThunk {
                val_id,
                expr,
                env_vals,
                lp,
                la,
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
                let e1 = subst_expr_with_ref(&mut tc.pool, &tc.scratch.level_buf, expr, lp, la);
                let res = if tc.scratch.expr_buf.len() == expr_mark {
                    Ok(e1)
                } else {
                    tc.pool
                        .try_instantiate_bvars(e1, &tc.scratch.expr_buf[expr_mark..])
                        .ok_or_else(|| {
                            KernelError::new("INVALID_EXPR", "out-of-bounds ExprId in thunk readback")
                        })
                };
                tc.scratch.expr_buf.truncate(expr_mark);
                memo.insert(val_id, res?);
            }
        }
    }

    Ok(memo[&root_val])
}

fn subst_expr_with_ref(
    pool: &mut ExprPool<'_>,
    level_buf: &[LevelId],
    expr: ExprId,
    lp: LevelSliceRef,
    la: LevelSliceRef,
) -> ExprId {
    if lp.len == 0 || la.len == 0 {
        return expr;
    }
    if pool
        .get_expr(expr)
        .is_some_and(|h| (h.flags & expr_flags::HAS_LEVEL_PARAM) == 0)
    {
        return expr;
    }
    let a_slice = get_level_slice(level_buf, la);
    with_name_slice_from_levels(level_buf, lp, |params| {
        pool.subst_levels(expr, params, a_slice)
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_lam_pi_readback(
    pool: &mut ExprPool<'_>,
    level_buf: &[LevelId],
    is_lam: bool,
    binder_name: NameId,
    binder_info: BinderInfo,
    dom: ExprId,
    body: ExprId,
    env_exprs: &[ExprId],
    lp: LevelSliceRef,
    la: LevelSliceRef,
) -> Result<ExprId, KernelError> {
    if pool.get_expr(dom).is_none() || pool.get_expr(body).is_none() {
        return Err(KernelError::new(
            "INVALID_EXPR",
            "out-of-bounds ExprId in binder readback",
        ));
    }
    let dom1 = subst_expr_with_ref(pool, level_buf, dom, lp, la);
    let dom2 = if env_exprs.is_empty() {
        dom1
    } else {
        pool.try_instantiate_bvars(dom1, env_exprs)
            .ok_or_else(|| KernelError::new("INVALID_EXPR", "out-of-bounds ExprId in domain readback"))?
    };
    let body1 = subst_expr_with_ref(pool, level_buf, body, lp, la);
    let body2 = if env_exprs.is_empty() {
        body1
    } else {
        instantiate_bvars_under_binder(pool, body1, env_exprs, 1)
    };
    Ok(if is_lam {
        pool.mk_lam(binder_name, dom2, body2, binder_info)
    } else {
        pool.mk_forall(binder_name, dom2, body2, binder_info)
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
                                    || pool
                                        .get_expr(arg)
                                        .is_some_and(|h| h.loose_bvar_range == 0)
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
                    ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr
                    | ExprTag::FVar => {
                        memo.insert((id, depth), id);
                    }
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE
                    | ExprTag::Proj | ExprTag::MData => {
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
pub(crate) fn expand_lit_str<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    str_expr: ExprId,
) -> Option<ExprId> {
    let s = tc.pool.get_str(str_expr)?;
    let codepoints: Vec<u32> = s.chars().map(|c| c as u32).collect();

    let char_n = env.well_known.char_?;
    let char_of_nat_n = env.well_known.char_of_nat?;
    let list_nil_n = env.well_known.list_nil?;
    let list_cons_n = env.well_known.list_cons?;
    if !env.is_registered(tc.decl_cutoff, char_n)
        || !env.is_registered(tc.decl_cutoff, char_of_nat_n)
        || !env.is_registered(tc.decl_cutoff, list_nil_n)
        || !env.is_registered(tc.decl_cutoff, list_cons_n)
    {
        return None;
    }

    let str_ctor_fn = match env.well_known.string_of_list {
        Some(n) if env.is_registered(tc.decl_cutoff, n) => n,
        _ => match env.well_known.string_mk {
            Some(n) if env.is_registered(tc.decl_cutoff, n) => n,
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

#[cfg(test)]
mod tests {
    use super::*;
    fn big_nat_pressure_probe(node_only: bool) {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let add = arena.intern_name_str(nat, "add");
        let ty = arena.intern_const(nat, &[]);
        let arrow = arena.intern_forall(NameId::ANONYMOUS, ty, ty, BinderInfo::Default);
        let add_ty = arena.intern_forall(NameId::ANONYMOUS, ty, arrow, BinderInfo::Default);
        arena.push_decl(Decl::Axiom { name: nat, level_params: Box::new([]), ty: sort1, is_unsafe: false });
        arena.push_decl(Decl::Axiom { name: add, level_params: Box::new([]), ty: add_ty, is_unsafe: false });
        let (env, mut tc) = setup_env(&arena);
        let large = (BigUint::from(1u64) << 524_287usize) + 17u64;
        let lit = tc.pool.mk_nat(NatVal::Big(large.clone()));
        let fv = tc.local_ctx.push_let(ty, lit, BinderInfo::Default);
        let source = tc.pool.mk_fvar(fv);
        let add_c = tc.pool.mk_const(add, &[]);
        let step = tc.pool.mk_app(add_c, source);
        let mut root = tc.pool.mk_nat_u64(0);
        for _ in 0..2_000 { root = tc.pool.mk_app(step, root); }
        gc::take_samples();
        gc::node_only_reference(node_only);
        let before = tc.nbe.allocations();
        let result = eval_to_val(&env, &mut tc, DeltaMode::Full, root, false).unwrap();
        gc::node_only_reference(false);
        let NbeVal::LitNatBig(id) = *tc.nbe.get_val(result) else { panic!("expected big Nat") };
        assert_eq!(tc.scratch.big_nats[id as usize], &large * 2_000u32);
        let allocations = tc.nbe.allocations().wrapping_sub(before);
        assert!(allocations < 65_536, "must stay below the node trigger");
        let samples = gc::take_samples();
        let final_bytes = tc.scratch.big_nats.iter().map(|n| n.bits().div_ceil(64) * 8).sum::<u64>();
        let peak_used_bytes = samples.iter().map(|s| s.used_limb_bytes_before).max().unwrap_or(0).max(final_bytes);
        println!("BIG_NAT_PRESSURE node_only={node_only} allocations={allocations} collections={} peak_used_limb_bytes={peak_used_bytes} final_used_limb_bytes={final_bytes} samples={samples:?}", samples.len());
        if node_only {
            assert!(samples.is_empty());
            assert!(peak_used_bytes > 100 * 1024 * 1024);
        } else {
            assert!(!samples.is_empty());
            assert!(peak_used_bytes < 20 * 1024 * 1024);
        }
    }

    #[test]
    fn automatic_big_nat_byte_pressure() { big_nat_pressure_probe(false); }

    #[test]
    fn automatic_big_nat_node_only_reference() { big_nat_pressure_probe(true); }

    #[test]
    fn automatic_gc_crosses_threshold_with_suspended_outer_prefix() {
        let mut arena = GlobalArena::new();
        let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let domain = arena.intern_sort(one);
        let zero = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let identity = arena.intern_lam(NameId::ANONYMOUS, domain, b0, BinderInfo::Default);
        let mut root = zero;
        for _ in 0..70_000 { root = arena.intern_app(identity, root); }
        let env = KernelEnv::new(&arena);
        let mut tc = TcState::new(&arena);
        for _ in 0..200_000 {
            let val = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
            tc.nbe.alloc_env(NbeEnvFrame { val, prev: EMPTY_ENV, len: 1 });
            tc.nbe.alloc_spine(NbeSpine { arg: val, prev: EMPTY_SPINE });
        }
        // Model the suspended caller's owned prefix and free lists. The inner
        // call uses the normal evaluator, collection trigger and nested scope.
        let outer = tc.nbe.begin_reuse_scope();
        gc::take_samples();
        let result = eval_to_val(&env, &mut tc, DeltaMode::Full, root, false).unwrap();
        assert!(matches!(tc.nbe.get_val(result), NbeVal::Sort(LevelId::ZERO)));
        let samples = gc::take_samples();
        assert!(!samples.is_empty(), "must cross the automatic GC threshold");
        for sample in &samples {
            assert_eq!(sample.prefix_protected, 600_000);
            assert_eq!(sample.prefix_scanned, 0);
            assert!(sample.live_slots <= sample.suffix_slots);
            assert_eq!(sample.used_limb_bytes_before, 0);
        }
        println!("AUTOMATIC_NESTED_PREFIX collections={} samples={samples:?}", samples.len());
        tc.nbe.end_reuse_scope(outer);
    }

    #[test]
    fn empty_spine_append_preserves_handles_without_allocating() {
        let arena = GlobalArena::new();
        for len in [0, 1, 17, 1024] {
            let mut tc = TcState::new(&arena);
            let mut spine = EMPTY_SPINE;
            for i in 0..len {
                let arg = tc.nbe.alloc_val(NbeVal::LitNatSmall(i as u64));
                spine = tc.nbe.alloc_spine(NbeSpine { arg, prev: spine });
            }
            let before = tc.nbe.mark();
            let (result, result_len) = concat_spines(&mut tc, spine, EMPTY_SPINE, 0);
            assert_eq!(result, spine);
            assert_eq!(result_len, len);
            assert_eq!(tc.nbe.mark(), before);
        }
    }
    use crate::arena::intern::GlobalArena;
    use crate::types::{LevelNode, QuotKind, ReducibilityHints};

    fn finalize_arena(mut arena: GlobalArena, decls: Vec<Decl>) -> GlobalArena {
        for d in decls {
            arena.push_decl(d);
        }
        arena
    }

    fn setup_env<'a>(arena: &'a GlobalArena) -> (KernelEnv<'a>, TcState<'a>) {
        let mut env = KernelEnv::new(arena);
        for (i, d) in arena.decls.iter().enumerate() {
            let did = crate::types::DeclId(i as u32);
            env.registered.insert(d.name(), did);
            match d {
                Decl::Constructor(c) => {
                    env.ctors.insert(c.name, c.clone());
                }
                Decl::Recursor(r) => {
                    env.recs.insert(r.name, r.clone());
                }
                Decl::Quot { name, kind, .. } => match kind {
                    QuotKind::Type => env.quot_state.quot_type = Some(*name),
                    QuotKind::Ctor => env.quot_state.quot_ctor = Some(*name),
                    QuotKind::Lift => env.quot_state.quot_lift = Some(*name),
                    QuotKind::Ind => env.quot_state.quot_ind = Some(*name),
                },
                _ => {}
            }
        }
        let tc = TcState::new(arena);
        (env, tc)
    }

    fn assert_expr_struct_eq(pool: &ExprPool<'_>, a: ExprId, b: ExprId) {
        let mut stack = vec![(a, b)];
        while let Some((x, y)) = stack.pop() {
            let x = pool.strip_mdata(x);
            let y = pool.strip_mdata(y);
            if x == y {
                continue;
            }
            let hx = pool.get_expr(x).expect("valid x");
            let hy = pool.get_expr(y).expect("valid y");
            assert_eq!(hx.tag, hy.tag, "tag mismatch: {:?} vs {:?}", hx.tag, hy.tag);
            match hx.tag {
                ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => assert_eq!(hx.a, hy.a),
                ExprTag::Const => {
                    assert_eq!(hx.a, hy.a);
                    assert_eq!(pool.get_const_levels(x), pool.get_const_levels(y));
                }
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    stack.push((ExprId(hx.a), ExprId(hy.a)));
                    stack.push((ExprId(hx.b), ExprId(hy.b)));
                }
                ExprTag::LetE => {
                    stack.push((ExprId(hx.a), ExprId(hy.a)));
                    stack.push((ExprId(hx.b), ExprId(hy.b)));
                    stack.push((ExprId(hx.c), ExprId(hy.c)));
                }
                ExprTag::LitNat => assert_eq!(pool.get_nat_val(x), pool.get_nat_val(y)),
                ExprTag::LitStr => assert_eq!(pool.get_str(x), pool.get_str(y)),
                ExprTag::Proj => {
                    assert_eq!(hx.a, hy.a);
                    assert_eq!(hx.b, hy.b);
                    stack.push((ExprId(hx.c), ExprId(hy.c)));
                }
                ExprTag::MData => unreachable!(),
            }
        }
    }

    #[test]
    fn whnf_vs_whnf_core_and_cache_isolation() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "myId");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = arena.intern_bvar(0);
        let lam_id = arena.intern_lam(n_x, sort1, b0, BinderInfo::Default);
        let ty_id = arena.intern_forall(n_x, sort1, sort1, BinderInfo::Default);

        let d_id = Decl::Definition {
            name: n_id,
            level_params: Box::new([]),
            ty: ty_id,
            val: lam_id,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id]),
        };
        let arena = finalize_arena(arena, vec![d_id]);
        let (env, mut tc) = setup_env(&arena);

        let c_id = tc.pool.mk_const(n_id, &[]);
        let app_e = tc.pool.mk_app(c_id, prop);

        // `whnf_core` must NOT unfold `myId` head, and must NOT pollute `whnf_cache`!
        let core_res = whnf_core(&env, &mut tc, app_e).unwrap();
        assert_eq!(core_res, app_e);
        assert!(tc.scratch.whnf_cache.get(&app_e.0).is_none());

        // `whnf` DOES unfold `myId` head and caches ONLY full `whnf` result.
        let full_res = whnf(&env, &mut tc, app_e).unwrap();
        assert_expr_struct_eq(&tc.pool, full_res, prop);
        assert_eq!(tc.scratch.whnf_cache.get(&app_e.0), Some(&full_res.0));

        // Subsequent `whnf_core` MUST still NOT return the cached `whnf` result!
        let core_res2 = whnf_core(&env, &mut tc, app_e).unwrap();
        assert_eq!(core_res2, app_e);
    }

    #[test]
    fn whnf_let_fvar_and_open_bvar_and_closure_level_subst() {
        let mut arena = GlobalArena::new();
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);
        let sort0 = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);

        let n_fam = arena.intern_name_str(NameId::ANONYMOUS, "Family");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        // Family.{u} : Sort u -> Sort (succ u) := fun (_ : Sort u) => Sort u
        let fam_val = arena.intern_lam(nx, sort_u, sort_u, BinderInfo::Default);
        let succ_lu = arena.intern_level(LevelNode::Succ(lu));
        let sort_succ_u = arena.intern_sort(succ_lu);
        let fam_ty = arena.intern_forall(nx, sort_u, sort_succ_u, BinderInfo::Default);
        let d_fam = Decl::Definition {
            name: n_fam,
            level_params: Box::new([nu]),
            ty: fam_ty,
            val: fam_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_fam]),
        };

        let arena = finalize_arena(arena, vec![d_fam]);
        let (env, mut tc) = setup_env(&arena);

        // 1. Closure level_subst (Defense #3): Family.{1} vs Family.{0} must read back with distinct level_subst!
        let f1 = tc.pool.mk_const(n_fam, &[l1]);
        let f0 = tc.pool.mk_const(n_fam, &[LevelId::ZERO]);
        let w1 = whnf(&env, &mut tc, f1).unwrap();
        let w0 = whnf(&env, &mut tc, f0).unwrap();
        assert_ne!(w1, w0);
        let exp1 = tc.pool.mk_lam(nx, sort1, sort1, BinderInfo::Default);
        let exp0 = tc.pool.mk_lam(nx, sort0, sort0, BinderInfo::Default);
        assert_expr_struct_eq(&tc.pool, w1, exp1);
        assert_expr_struct_eq(&tc.pool, w0, exp0);

        // 2. Let-bound FVar zeta-unfolding in `whnf_core`
        let fv = tc.local_ctx.push_let(sort1, sort0, BinderInfo::Default);
        let fv_e = tc.pool.mk_fvar(fv);
        let w_fv = whnf_core(&env, &mut tc, fv_e).unwrap();
        assert_expr_struct_eq(&tc.pool, w_fv, sort0);

        // 3. Open-term `whnf`: `(fun _ : Sort 0 => #1) (Sort 0)` -> `#0` (shifted properly!)
        let b1 = tc.pool.mk_bvar(1);
        let lam_open = tc.pool.mk_lam(nx, sort0, b1, BinderInfo::Default);
        let app_open = tc.pool.mk_app(lam_open, sort0);
        let res_open = whnf(&env, &mut tc, app_open).unwrap();
        assert_eq!(res_open, tc.pool.mk_bvar(0));

        // Open-term under binder: `(fun _ : Sort 0 => fun _ : Sort 0 => #2) (Sort 0)` -> `fun _ => #1`
        let b2 = tc.pool.mk_bvar(2);
        let inner_lam = tc.pool.mk_lam(nx, sort0, b2, BinderInfo::Default);
        let outer_lam = tc.pool.mk_lam(nx, sort0, inner_lam, BinderInfo::Default);
        let app_open2 = tc.pool.mk_app(outer_lam, sort0);
        let res_open2 = whnf(&env, &mut tc, app_open2).unwrap();
        let sb1 = tc.pool.mk_bvar(1);
        let expected_open2 = tc.pool.mk_lam(nx, sort0, sb1, BinderInfo::Default);
        assert_eq!(res_open2, expected_open2);
    }

    #[test]
    fn whnf_nat_1_plus_14_and_excludes_log2_pred() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_beq = arena.intern_name_str(n_nat, "beq");
        let n_log2 = arena.intern_name_str(n_nat, "log2");
        let n_pred = arena.intern_name_str(n_nat, "pred");
        let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_true = arena.intern_name_str(n_bool, "true");
        let n_false = arena.intern_name_str(n_bool, "false");

        let nat_c = arena.intern_const(n_nat, &[]);
        let bool_c = arena.intern_const(n_bool, &[]);
        let b0 = arena.intern_bvar(0);
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let id_nat = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let nat_to_bool = arena.intern_forall(nx, nat_c, bool_c, BinderInfo::Default);
        let nat2_to_bool = arena.intern_forall(nx, nat_c, nat_to_bool, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_zero, level_params: Box::new([]), ty: nat_c, is_unsafe: false },
            Decl::Axiom { name: n_succ, level_params: Box::new([]), ty: nat_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_add, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_beq, level_params: Box::new([]), ty: nat2_to_bool, is_unsafe: false },
            Decl::Axiom { name: n_bool, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_true, level_params: Box::new([]), ty: bool_c, is_unsafe: false },
            Decl::Axiom { name: n_false, level_params: Box::new([]), ty: bool_c, is_unsafe: false },
            // Custom `Nat.log2 := fun n => n` (attack `nat-log2-not-native-bad`)
            Decl::Definition {
                name: n_log2,
                level_params: Box::new([]),
                ty: nat_to_nat,
                val: id_nat,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_log2]),
            },
            // Custom `Nat.pred := fun n => n`
            Decl::Definition {
                name: n_pred,
                level_params: Box::new([]),
                ty: nat_to_nat,
                val: id_nat,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_pred]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let lit8 = tc.pool.mk_nat_u64(8);
        let lit3 = tc.pool.mk_nat_u64(3);
        let succ_c = tc.pool.mk_const(n_succ, &[]);
        let add_c = tc.pool.mk_const(n_add, &[]);
        let beq_c = tc.pool.mk_const(n_beq, &[]);
        let log2_c = tc.pool.mk_const(n_log2, &[]);
        let pred_c = tc.pool.mk_const(n_pred, &[]);

        // `Nat.succ 8` -> `9`
        let s8 = tc.pool.mk_app(succ_c, lit8);
        assert_eq!(whnf_core(&env, &mut tc, s8).unwrap(), tc.pool.mk_nat_u64(9));

        // `Nat.add 8 3` -> `11`
        let add_8 = tc.pool.mk_app(add_c, lit8);
        let add_8_3 = tc.pool.mk_app(add_8, lit3);
        assert_eq!(
            whnf_core(&env, &mut tc, add_8_3).unwrap(),
            tc.pool.mk_nat_u64(11)
        );

        // `Nat.beq 8 8` -> `Bool.true`
        let beq_8 = tc.pool.mk_app(beq_c, lit8);
        let beq_8_8 = tc.pool.mk_app(beq_8, lit8);
        assert_eq!(
            whnf_core(&env, &mut tc, beq_8_8).unwrap(),
            tc.pool.mk_const(n_true, &[])
        );

        // `Nat.log2 8` MUST unfold `Nat.log2` -> `8` (NOT natively compute `3`!)
        let log2_8 = tc.pool.mk_app(log2_c, lit8);
        assert_eq!(whnf(&env, &mut tc, log2_8).unwrap(), lit8);

        // `Nat.pred 8` MUST unfold `Nat.pred` -> `8` (NOT natively compute `7`!)
        let pred_8 = tc.pool.mk_app(pred_c, lit8);
        assert_eq!(whnf(&env, &mut tc, pred_8).unwrap(), lit8);
    }

    #[test]
    fn whnf_quot_and_utf8_litstr_expansion() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let prop = arena.intern_sort(LevelId::ZERO);

        let n_quot = arena.intern_name_str(NameId::ANONYMOUS, "Quot");
        let n_qmk = arena.intern_name_str(n_quot, "mk");
        let n_qlift = arena.intern_name_str(n_quot, "lift");
        let n_qind = arena.intern_name_str(n_quot, "ind");

        let n_a = arena.intern_name_str(NameId::ANONYMOUS, "A");
        let n_r = arena.intern_name_str(NameId::ANONYMOUS, "r");
        let n_b = arena.intern_name_str(NameId::ANONYMOUS, "B");
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let n_h = arena.intern_name_str(NameId::ANONYMOUS, "h");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let n_str = arena.intern_name_str(NameId::ANONYMOUS, "String");
        let n_str_of_list = arena.intern_name_str(n_str, "ofList");
        let n_list = arena.intern_name_str(NameId::ANONYMOUS, "List");
        let n_nil = arena.intern_name_str(n_list, "nil");
        let n_cons = arena.intern_name_str(n_list, "cons");
        let n_char = arena.intern_name_str(NameId::ANONYMOUS, "Char");
        let n_char_of_nat = arena.intern_name_str(n_char, "ofNat");

        let decls = vec![
            Decl::Quot { name: n_quot, level_params: Box::new([]), ty: prop, kind: QuotKind::Type },
            Decl::Quot { name: n_qmk, level_params: Box::new([]), ty: prop, kind: QuotKind::Ctor },
            Decl::Quot { name: n_qlift, level_params: Box::new([]), ty: prop, kind: QuotKind::Lift },
            Decl::Quot { name: n_qind, level_params: Box::new([]), ty: prop, kind: QuotKind::Ind },
            Decl::Axiom { name: n_a, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_r, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Axiom { name: n_b, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_f, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Axiom { name: n_h, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Axiom { name: n_x, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Axiom { name: n_str, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_str_of_list, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Axiom { name: n_list, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_nil, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Axiom { name: n_cons, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Axiom { name: n_char, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_char_of_nat, level_params: Box::new([]), ty: prop, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        // `Quot.lift A r B f h (Quot.mk A r x)` -> `f x`
        let a_c = tc.pool.mk_const(n_a, &[]);
        let r_c = tc.pool.mk_const(n_r, &[]);
        let b_c = tc.pool.mk_const(n_b, &[]);
        let f_c = tc.pool.mk_const(n_f, &[]);
        let h_c = tc.pool.mk_const(n_h, &[]);
        let x_c = tc.pool.mk_const(n_x, &[]);
        let qmk_c = tc.pool.mk_const(n_qmk, &[]);
        let qlift_c = tc.pool.mk_const(n_qlift, &[]);

        let q1 = tc.pool.mk_app(qmk_c, a_c);
        let q2 = tc.pool.mk_app(q1, r_c);
        let qmk_app = tc.pool.mk_app(q2, x_c);
        let mut lift_app = tc.pool.mk_app(qlift_c, a_c);
        lift_app = tc.pool.mk_app(lift_app, r_c);
        lift_app = tc.pool.mk_app(lift_app, b_c);
        lift_app = tc.pool.mk_app(lift_app, f_c);
        lift_app = tc.pool.mk_app(lift_app, h_c);
        lift_app = tc.pool.mk_app(lift_app, qmk_app);

        let reduced = whnf_core(&env, &mut tc, lift_app).unwrap();
        assert_eq!(reduced, tc.pool.mk_app(f_c, x_c));

        // UTF-8 Unicode scalar expansion: `"é"` -> `[Char.ofNat 0xE9]` (NOT 0xC3, 0xA9!)
        let lit_e_acute = tc.pool.mk_str("é");
        let expanded = expand_lit_str(&env, &mut tc, lit_e_acute).unwrap();
        let char_ty = tc.pool.mk_const(n_char, &[]);
        let nil_c = tc.pool.mk_const(n_nil, &[LevelId::ZERO]);
        let nil_e = tc.pool.mk_app(nil_c, char_ty);
        let cons_c = tc.pool.mk_const(n_cons, &[LevelId::ZERO]);
        let cons_e = tc.pool.mk_app(cons_c, char_ty);
        let char_of_nat_c = tc.pool.mk_const(n_char_of_nat, &[]);
        let lit_e9 = tc.pool.mk_nat_u64(0xE9);
        let ch_e = tc.pool.mk_app(char_of_nat_c, lit_e9);
        let cons_ch = tc.pool.mk_app(cons_e, ch_e);
        let expected_list = tc.pool.mk_app(cons_ch, nil_e);
        let str_of_list_c = tc.pool.mk_const(n_str_of_list, &[]);
        let expected_str = tc.pool.mk_app(str_of_list_c, expected_list);
        assert_eq!(expanded, expected_str);
    }

    #[test]
    fn whnf_deep_beta_chain_no_stack_overflow() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let id_lam = arena.intern_lam(NameId::ANONYMOUS, prop, b0, BinderInfo::Default);
        let mut term = prop;
        for _ in 0..12_000 {
            term = arena.intern_app(id_lam, term);
        }
        let env = KernelEnv::new(&arena);
        let mut tc = TcState::new(&arena);
        let res_deep = whnf(&env, &mut tc, term).unwrap();
        assert_expr_struct_eq(&tc.pool, res_deep, prop);
    }

    #[test]
    fn whnf_structure_eta_rec_reduction_type_singleton_and_1_field_struct() {
        use crate::kernel::inductive::{InductiveMetadata, StructureEtaInfo};
        use crate::types::{ConstructorInfo, RecursorRule};

        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);

        // 1. Unit-like Type singleton (`Single : Type`, 0 fields, `is_unit_like = true`)
        let n_single = arena.intern_name_str(NameId::ANONYMOUS, "Single");
        let n_single_mk = arena.intern_name_str(n_single, "mk");
        let n_single_rec = arena.intern_name_str(n_single, "rec");
        let n_s_ax = arena.intern_name_str(NameId::ANONYMOUS, "s");

        // 2. 1-field structure (`Wrap : Type`, ctor `Wrap.mk : Nat -> Wrap`)
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_wrap = arena.intern_name_str(NameId::ANONYMOUS, "Wrap");
        let n_wrap_mk = arena.intern_name_str(n_wrap, "mk");
        let n_wrap_rec = arena.intern_name_str(n_wrap, "rec");
        let n_w_ax = arena.intern_name_str(NameId::ANONYMOUS, "w");
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let single_c = arena.intern_const(n_single, &[]);
        let single_mk_c = arena.intern_const(n_single_mk, &[]);
        let nat_c = arena.intern_const(n_nat, &[]);
        let wrap_c = arena.intern_const(n_wrap, &[]);
        let wrap_mk_c = arena.intern_const(n_wrap_mk, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);

        // Single.rec rule RHS: fun motive minor => minor
        let s_motive_ty = arena.intern_forall(nx, single_c, sort_u, BinderInfo::Default);
        let s_minor_ty = arena.intern_app(b0, single_mk_c);
        let s_app = arena.intern_app(b1, b0);
        let s_rec_t2 = arena.intern_forall(nx, single_c, s_app, BinderInfo::Default);
        let s_rec_t1 = arena.intern_forall(nx, s_minor_ty, s_rec_t2, BinderInfo::Default);
        let s_rec_ty = arena.intern_forall(nx, s_motive_ty, s_rec_t1, BinderInfo::Default);
        let s_rhs_inner = arena.intern_lam(nx, s_minor_ty, b0, BinderInfo::Default);
        let s_rhs = arena.intern_lam(nx, s_motive_ty, s_rhs_inner, BinderInfo::Default);

        // Wrap.rec rule RHS: fun motive minor n => minor n
        let w_mk_ty = arena.intern_forall(nx, nat_c, wrap_c, BinderInfo::Default);
        let w_motive_ty = arena.intern_forall(nx, wrap_c, sort_u, BinderInfo::Default);
        let w_mk_b0 = arena.intern_app(wrap_mk_c, b0);
        let w_m_mk = arena.intern_app(b1, w_mk_b0);
        let w_minor_ty = arena.intern_forall(nx, nat_c, w_m_mk, BinderInfo::Default);
        let w_m_b0 = arena.intern_app(b1, b0);
        let w_rec_t2 = arena.intern_forall(nx, wrap_c, w_m_b0, BinderInfo::Default);
        let w_rec_t1 = arena.intern_forall(nx, w_minor_ty, w_rec_t2, BinderInfo::Default);
        let w_rec_ty = arena.intern_forall(nx, w_motive_ty, w_rec_t1, BinderInfo::Default);
        let w_app = arena.intern_app(b1, b0);
        let w_rhs_n = arena.intern_lam(nx, nat_c, w_app, BinderInfo::Default);
        let w_rhs_min = arena.intern_lam(nx, w_minor_ty, w_rhs_n, BinderInfo::Default);
        let w_rhs = arena.intern_lam(nx, w_motive_ty, w_rhs_min, BinderInfo::Default);

        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_f, level_params: Box::new([]), ty: nat_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_single, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_single_mk,
                level_params: Box::new([]),
                ty: single_c,
                indep_ind: n_single,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_single_rec,
                level_params: Box::new([nu]),
                ty: s_rec_ty,
                all: Box::new([n_single]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: n_single_mk, nfields: 0, rhs: s_rhs }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_s_ax, level_params: Box::new([]), ty: single_c, is_unsafe: false },
            Decl::Axiom { name: n_wrap, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_wrap_mk,
                level_params: Box::new([]),
                ty: w_mk_ty,
                indep_ind: n_wrap,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_wrap_rec,
                level_params: Box::new([nu]),
                ty: w_rec_ty,
                all: Box::new([n_wrap]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: n_wrap_mk, nfields: 1, rhs: w_rhs }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_w_ax, level_params: Box::new([]), ty: wrap_c, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_single,
            InductiveMetadata {
                name: n_single,
                level_params: Box::new([]),
                all: Box::new([n_single]),
                ctors: Box::new([n_single_mk]),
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
                    ctor_name: Some(n_single_mk),
                    num_params: 0,
                    num_fields: 0,
                    is_unit_like: true,
                },
            },
        );
        env.ind_metas.insert(
            n_wrap,
            InductiveMetadata {
                name: n_wrap,
                level_params: Box::new([]),
                all: Box::new([n_wrap]),
                ctors: Box::new([n_wrap_mk]),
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
                    ctor_name: Some(n_wrap_mk),
                    num_params: 0,
                    num_fields: 1,
                    is_unit_like: false,
                },
            },
        );

        // `Single.rec motive minor s` -> `minor` (even though `s` is an axiom, `k = false`)
        let s_rec_c = tc.pool.mk_const(n_single_rec, &[l1]);
        let s_motive = tc.pool.mk_lam(nx, single_c, nat_to_nat, BinderInfo::Default);
        let f_c = tc.pool.mk_const(n_f, &[]);
        let s_ax = tc.pool.mk_const(n_s_ax, &[]);
        let sr1 = tc.pool.mk_app(s_rec_c, s_motive);
        let sr2 = tc.pool.mk_app(sr1, f_c);
        let sr3 = tc.pool.mk_app(sr2, s_ax);
        let got_sr = whnf_core(&env, &mut tc, sr3).unwrap();
        assert_expr_struct_eq(&tc.pool, got_sr, f_c);

        // `Wrap.rec motive f w` -> `f (Proj(Wrap, 0, w))`
        let w_rec_c = tc.pool.mk_const(n_wrap_rec, &[l1]);
        let w_motive = tc.pool.mk_lam(nx, wrap_c, nat_c, BinderInfo::Default);
        let w_ax = tc.pool.mk_const(n_w_ax, &[]);
        let wr1 = tc.pool.mk_app(w_rec_c, w_motive);
        let wr2 = tc.pool.mk_app(wr1, f_c);
        let wr3 = tc.pool.mk_app(wr2, w_ax);
        let proj_w = tc.pool.mk_proj(n_wrap, 0, w_ax);
        let expected_w = tc.pool.mk_app(f_c, proj_w);
        let got_wr = whnf_core(&env, &mut tc, wr3).unwrap();
        assert_expr_struct_eq(&tc.pool, got_wr, expected_w);
    }

    #[test]
    fn whnf_structure_eta_rec_blocks_indexed_recursive_and_prop() {
        use crate::kernel::inductive::{InductiveMetadata, StructureEtaInfo};
        use crate::types::{ConstructorInfo, RecursorRule};

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);

        // Recursive or indexed structure with `eligible = false` (like `Acc` / `IndexedUnit`)
        // and `PUnit.{u}` (`eligible = true`, `can_apply_at_runtime(true) == false` when `u = 0`).
        let n_idx = arena.intern_name_str(NameId::ANONYMOUS, "IdxStruct");
        let n_idx_mk = arena.intern_name_str(n_idx, "mk");
        let n_idx_rec = arena.intern_name_str(n_idx, "rec");
        let n_ix = arena.intern_name_str(NameId::ANONYMOUS, "ix");
        let n_punit = arena.intern_name_str(NameId::ANONYMOUS, "PUnit");
        let n_punit_mk = arena.intern_name_str(n_punit, "unit");
        let n_punit_rec = arena.intern_name_str(n_punit, "rec");
        let n_pu = arena.intern_name_str(NameId::ANONYMOUS, "pu");
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let idx_c = arena.intern_const(n_idx, &[]);
        let idx_mk_c = arena.intern_const(n_idx_mk, &[]);
        let punit0_c = arena.intern_const(n_punit, &[LevelId::ZERO]);
        let punitu_c = arena.intern_const(n_punit, &[lu]);
        let punitu_mk_c = arena.intern_const(n_punit_mk, &[lu]);
        let nat_c = arena.intern_const(n_nat, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);

        let idx_motive_ty = arena.intern_forall(nx, idx_c, sort_u, BinderInfo::Default);
        let idx_minor_ty = arena.intern_app(b0, idx_mk_c);
        let idx_app = arena.intern_app(b1, b0);
        let idx_rec_t2 = arena.intern_forall(nx, idx_c, idx_app, BinderInfo::Default);
        let idx_rec_t1 = arena.intern_forall(nx, idx_minor_ty, idx_rec_t2, BinderInfo::Default);
        let idx_rec_ty = arena.intern_forall(nx, idx_motive_ty, idx_rec_t1, BinderInfo::Default);
        let idx_rhs_in = arena.intern_lam(nx, idx_minor_ty, b0, BinderInfo::Default);
        let idx_rhs = arena.intern_lam(nx, idx_motive_ty, idx_rhs_in, BinderInfo::Default);

        let nv = arena.intern_name_str(NameId::ANONYMOUS, "v");
        let lv = arena.intern_level(LevelNode::Param(nv));
        let sort_v = arena.intern_sort(lv);
        let pu_motive_ty = arena.intern_forall(nx, punitu_c, sort_v, BinderInfo::Default);
        let pu_minor_ty = arena.intern_app(b0, punitu_mk_c);
        let pu_app = arena.intern_app(b1, b0);
        let pu_rec_t2 = arena.intern_forall(nx, punitu_c, pu_app, BinderInfo::Default);
        let pu_rec_t1 = arena.intern_forall(nx, pu_minor_ty, pu_rec_t2, BinderInfo::Default);
        let pu_rec_ty = arena.intern_forall(nx, pu_motive_ty, pu_rec_t1, BinderInfo::Default);
        let pu_rhs_in = arena.intern_lam(nx, pu_minor_ty, b0, BinderInfo::Default);
        let pu_rhs = arena.intern_lam(nx, pu_motive_ty, pu_rhs_in, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_zero, level_params: Box::new([]), ty: nat_c, is_unsafe: false },
            Decl::Axiom { name: n_idx, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_idx_mk,
                level_params: Box::new([]),
                ty: idx_c,
                indep_ind: n_idx,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_idx_rec,
                level_params: Box::new([nu]),
                ty: idx_rec_ty,
                all: Box::new([n_idx]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: n_idx_mk, nfields: 0, rhs: idx_rhs }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_ix, level_params: Box::new([]), ty: idx_c, is_unsafe: false },
            Decl::Axiom { name: n_punit, level_params: Box::new([nu]), ty: sort_u, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_punit_mk,
                level_params: Box::new([nu]),
                ty: punitu_c,
                indep_ind: n_punit,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_punit_rec,
                level_params: Box::new([nv, nu]),
                ty: pu_rec_ty,
                all: Box::new([n_punit]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: n_punit_mk, nfields: 0, rhs: pu_rhs }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_pu, level_params: Box::new([]), ty: punit0_c, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_idx,
            InductiveMetadata {
                name: n_idx,
                level_params: Box::new([]),
                all: Box::new([n_idx]),
                ctors: Box::new([n_idx_mk]),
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
                    ctor_name: Some(n_idx_mk),
                    num_params: 0,
                    num_fields: 0,
                    is_unit_like: false,
                },
            },
        );
        env.ind_metas.insert(
            n_punit,
            InductiveMetadata {
                name: n_punit,
                level_params: Box::new([nu]),
                all: Box::new([n_punit]),
                ctors: Box::new([n_punit_mk]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: lu,
                is_rec: false,
                is_reflexive: false,
                is_prop: false,
                can_elim_to_type: true,
                is_k: false,
                is_unsafe: false,
                structure_eta: StructureEtaInfo {
                    eligible: true,
                    ctor_name: Some(n_punit_mk),
                    num_params: 0,
                    num_fields: 0,
                    is_unit_like: true,
                },
            },
        );

        let zero_c = tc.pool.mk_const(n_zero, &[]);
        // Ineligible (`eligible = false`): must stay stuck!
        let idx_rec_c = tc.pool.mk_const(n_idx_rec, &[l1]);
        let idx_motive = tc.pool.mk_lam(nx, idx_c, nat_c, BinderInfo::Default);
        let ix_c = tc.pool.mk_const(n_ix, &[]);
        let ir1 = tc.pool.mk_app(idx_rec_c, idx_motive);
        let ir2 = tc.pool.mk_app(ir1, zero_c);
        let ir3 = tc.pool.mk_app(ir2, ix_c);
        let got_ir = whnf(&env, &mut tc, ir3).unwrap();
        assert_expr_struct_eq(&tc.pool, got_ir, ir3);

        // `PUnit.{0} : Prop` (`inst_is_prop = true`, `k = false`): must stay stuck!
        let pu_rec_c = tc.pool.mk_const(n_punit_rec, &[l1, LevelId::ZERO]);
        let pu_motive = tc.pool.mk_lam(nx, punit0_c, nat_c, BinderInfo::Default);
        let pu_ax = tc.pool.mk_const(n_pu, &[]);
        let pr1 = tc.pool.mk_app(pu_rec_c, pu_motive);
        let pr2 = tc.pool.mk_app(pr1, zero_c);
        let pr3 = tc.pool.mk_app(pr2, pu_ax);
        let got_pr = whnf(&env, &mut tc, pr3).unwrap();
        assert_expr_struct_eq(&tc.pool, got_pr, pr3);
        let _ = prop;
    }

    #[test]
    fn whnf_structure_eta_nested_aux_recursor_uses_ctor_indep_ind() {
        use crate::kernel::inductive::{InductiveMetadata, StructureEtaInfo};
        use crate::types::{ConstructorInfo, RecursorRule};

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let nv = arena.intern_name_str(NameId::ANONYMOUS, "v");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let lv = arena.intern_level(LevelNode::Param(nv));
        let sort_u = arena.intern_sort(lu);

        // Outer recursive inductive (`Outer`, `eligible = false`) whose auxiliary recursor
        // `Outer.rec_2` eliminates a nested 1-field Type structure `Wrap` (`eligible = true`),
        // matching Lean 4 `to_ctor_when_structure` (e.g. `ArgReorder._sizeOf_3_eq` / `Trie.rec_2`).
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let n_outer = arena.intern_name_str(NameId::ANONYMOUS, "Outer");
        let n_outer_rec2 = arena.intern_name_str(n_outer, "rec_2");
        let n_outer_rec3 = arena.intern_name_str(n_outer, "rec_3");
        let n_wrap = arena.intern_name_str(NameId::ANONYMOUS, "Wrap");
        let n_wrap_mk = arena.intern_name_str(n_wrap, "mk");
        let n_w_ax = arena.intern_name_str(NameId::ANONYMOUS, "w");
        let n_pwrap = arena.intern_name_str(NameId::ANONYMOUS, "PWrap");
        let n_pwrap_mk = arena.intern_name_str(n_pwrap, "mk");
        let n_pw_ax = arena.intern_name_str(NameId::ANONYMOUS, "pw");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let nat_c = arena.intern_const(n_nat, &[]);
        let wrap_c = arena.intern_const(n_wrap, &[]);
        let wrap_mk_c = arena.intern_const(n_wrap_mk, &[]);
        let pwrap_c = arena.intern_const(n_pwrap, &[]);
        let pwrap_mk_c = arena.intern_const(n_pwrap_mk, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);

        let w_mk_ty = arena.intern_forall(nx, nat_c, wrap_c, BinderInfo::Default);
        let w_motive_ty = arena.intern_forall(nx, wrap_c, sort_u, BinderInfo::Default);
        let w_mk_b0 = arena.intern_app(wrap_mk_c, b0);
        let w_m_mk = arena.intern_app(b1, w_mk_b0);
        let w_minor_ty = arena.intern_forall(nx, nat_c, w_m_mk, BinderInfo::Default);
        let w_m_b0 = arena.intern_app(b1, b0);
        let w_rec_t2 = arena.intern_forall(nx, wrap_c, w_m_b0, BinderInfo::Default);
        let w_rec_t1 = arena.intern_forall(nx, w_minor_ty, w_rec_t2, BinderInfo::Default);
        let w_rec_ty = arena.intern_forall(nx, w_motive_ty, w_rec_t1, BinderInfo::Default);
        let w_app = arena.intern_app(b1, b0);
        let w_rhs_n = arena.intern_lam(nx, nat_c, w_app, BinderInfo::Default);
        let w_rhs_min = arena.intern_lam(nx, w_minor_ty, w_rhs_n, BinderInfo::Default);
        let w_rhs = arena.intern_lam(nx, w_motive_ty, w_rhs_min, BinderInfo::Default);

        let pw_mk_ty = arena.intern_forall(nx, nat_c, pwrap_c, BinderInfo::Default);
        let pw_motive_ty = arena.intern_forall(nx, pwrap_c, sort_u, BinderInfo::Default);
        let pw_mk_b0 = arena.intern_app(pwrap_mk_c, b0);
        let pw_m_mk = arena.intern_app(b1, pw_mk_b0);
        let pw_minor_ty = arena.intern_forall(nx, nat_c, pw_m_mk, BinderInfo::Default);
        let pw_m_b0 = arena.intern_app(b1, b0);
        let pw_rec_t2 = arena.intern_forall(nx, pwrap_c, pw_m_b0, BinderInfo::Default);
        let pw_rec_t1 = arena.intern_forall(nx, pw_minor_ty, pw_rec_t2, BinderInfo::Default);
        let pw_rec_ty = arena.intern_forall(nx, pw_motive_ty, pw_rec_t1, BinderInfo::Default);
        let pw_rhs_n = arena.intern_lam(nx, nat_c, w_app, BinderInfo::Default);
        let pw_rhs_min = arena.intern_lam(nx, pw_minor_ty, pw_rhs_n, BinderInfo::Default);
        let pw_rhs = arena.intern_lam(nx, pw_motive_ty, pw_rhs_min, BinderInfo::Default);

        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_f, level_params: Box::new([]), ty: nat_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_outer, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_wrap, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_wrap_mk,
                level_params: Box::new([]),
                ty: w_mk_ty,
                indep_ind: n_wrap,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            // Note: `all = [n_outer]` (differs from `Wrap`) and `level_params = [u, v]` (2 != Wrap's 0).
            Decl::Recursor(RecursorInfo {
                name: n_outer_rec2,
                level_params: Box::new([nu, nv]),
                ty: w_rec_ty,
                all: Box::new([n_outer]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: n_wrap_mk, nfields: 1, rhs: w_rhs }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_w_ax, level_params: Box::new([]), ty: wrap_c, is_unsafe: false },
            Decl::Axiom { name: n_pwrap, level_params: Box::new([]), ty: prop, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_pwrap_mk,
                level_params: Box::new([]),
                ty: pw_mk_ty,
                indep_ind: n_pwrap,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_outer_rec3,
                level_params: Box::new([nu, nv]),
                ty: pw_rec_ty,
                all: Box::new([n_outer]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: n_pwrap_mk, nfields: 1, rhs: pw_rhs }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_pw_ax, level_params: Box::new([]), ty: pwrap_c, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (mut env, mut tc) = setup_env(&arena);

        env.ind_metas.insert(
            n_outer,
            InductiveMetadata {
                name: n_outer,
                level_params: Box::new([]),
                all: Box::new([n_outer]),
                ctors: Box::new([]),
                num_params: 0,
                num_indices: 0,
                num_nested: 1,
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
            n_wrap,
            InductiveMetadata {
                name: n_wrap,
                level_params: Box::new([]),
                all: Box::new([n_wrap]),
                ctors: Box::new([n_wrap_mk]),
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
                    ctor_name: Some(n_wrap_mk),
                    num_params: 0,
                    num_fields: 1,
                    is_unit_like: false,
                },
            },
        );
        env.ind_metas.insert(
            n_pwrap,
            InductiveMetadata {
                name: n_pwrap,
                level_params: Box::new([]),
                all: Box::new([n_pwrap]),
                ctors: Box::new([n_pwrap_mk]),
                num_params: 0,
                num_indices: 0,
                num_nested: 0,
                result_level: LevelId::ZERO,
                is_rec: false,
                is_reflexive: false,
                is_prop: true,
                can_elim_to_type: false,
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

        let f_c = tc.pool.mk_const(n_f, &[]);

        // Positive: `Outer.rec_2.{1, 1} motive f w` -> `f (Proj(Wrap, 0, w))`
        let rec2_c = tc.pool.mk_const(n_outer_rec2, &[l1, l1]);
        let w_motive = tc.pool.mk_lam(nx, wrap_c, nat_c, BinderInfo::Default);
        let w_ax = tc.pool.mk_const(n_w_ax, &[]);
        let r1 = tc.pool.mk_app(rec2_c, w_motive);
        let r2 = tc.pool.mk_app(r1, f_c);
        let r3 = tc.pool.mk_app(r2, w_ax);
        let proj_w = tc.pool.mk_proj(n_wrap, 0, w_ax);
        let expected_w = tc.pool.mk_app(f_c, proj_w);
        let got_r = whnf_core(&env, &mut tc, r3).unwrap();
        assert_expr_struct_eq(&tc.pool, got_r, expected_w);

        // Negative (Soundness): `Outer.rec_3.{1, 1} motive f pw` on `PWrap : Prop` MUST stay stuck!
        let rec3_c = tc.pool.mk_const(n_outer_rec3, &[l1, l1]);
        let pw_motive = tc.pool.mk_lam(nx, pwrap_c, nat_c, BinderInfo::Default);
        let pw_ax = tc.pool.mk_const(n_pw_ax, &[]);
        let p1 = tc.pool.mk_app(rec3_c, pw_motive);
        let p2 = tc.pool.mk_app(p1, f_c);
        let p3 = tc.pool.mk_app(p2, pw_ax);
        let got_p = whnf(&env, &mut tc, p3).unwrap();
        assert_expr_struct_eq(&tc.pool, got_p, p3);
        let _ = lv;
    }

    #[test]
    fn whnf_p2a_is_already_whnf_fast_and_p3a_p4a_contracts() {
        use crate::types::ConstructorInfo;

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_sub = arena.intern_name_str(n_nat, "sub");
        let n_pow = arena.intern_name_str(n_nat, "pow");
        let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "Pair");
        let n_pair_mk = arena.intern_name_str(n_pair, "mk");
        let n_reg = arena.intern_name_str(NameId::ANONYMOUS, "regVal");
        let n_abb = arena.intern_name_str(NameId::ANONYMOUS, "abbVal");
        let n_reg_pair = arena.intern_name_str(NameId::ANONYMOUS, "regPair");
        let n_abb_pair = arena.intern_name_str(NameId::ANONYMOUS, "abbPair");
        let n_ax = arena.intern_name_str(NameId::ANONYMOUS, "ax");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let nat_c = arena.intern_const(n_nat, &[]);
        let pair_c = arena.intern_const(n_pair, &[]);
        let pair_mk_c = arena.intern_const(n_pair_mk, &[]);
        let lit7 = arena.intern_nat_u64(7);
        let lit9 = arena.intern_nat_u64(9);
        let pair_7 = arena.intern_app(pair_mk_c, lit7);
        let pair_7_9 = arena.intern_app(pair_7, lit9);
        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let nat_to_pair = arena.intern_forall(nx, nat_c, pair_c, BinderInfo::Default);
        let pair_mk_ty = arena.intern_forall(nx, nat_c, nat_to_pair, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_zero, level_params: Box::new([]), ty: nat_c, is_unsafe: false },
            Decl::Axiom { name: n_succ, level_params: Box::new([]), ty: nat_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_add, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_sub, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_pow, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_ax, level_params: Box::new([]), ty: nat_c, is_unsafe: false },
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
                name: n_reg,
                level_params: Box::new([]),
                ty: nat_c,
                val: lit7,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_reg]),
            },
            Decl::Definition {
                name: n_abb,
                level_params: Box::new([]),
                ty: nat_c,
                val: lit9,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_abb]),
            },
            Decl::Definition {
                name: n_reg_pair,
                level_params: Box::new([]),
                ty: pair_c,
                val: pair_7_9,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_reg_pair]),
            },
            Decl::Definition {
                name: n_abb_pair,
                level_params: Box::new([]),
                ty: pair_c,
                val: pair_7_9,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_abb_pair]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let ax_c = tc.pool.mk_const(n_ax, &[]);
        let reg_c = tc.pool.mk_const(n_reg, &[]);
        let abb_c = tc.pool.mk_const(n_abb, &[]);
        let add_c = tc.pool.mk_const(n_add, &[]);
        let sub_c = tc.pool.mk_const(n_sub, &[]);
        let pow_c = tc.pool.mk_const(n_pow, &[]);
        let lit2 = tc.pool.mk_nat_u64(2);
        let lit3 = tc.pool.mk_nat_u64(3);
        let lit5 = tc.pool.mk_nat_u64(5);

        // 1. P2a `is_already_whnf_fast` checks
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Full, prop), Some(prop));
        let mdata_prop = tc.pool.mk_mdata(prop);
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Full, mdata_prop), Some(prop));
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Off, reg_c), Some(reg_c));
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::AbbrevStrict, reg_c), Some(reg_c));
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Full, reg_c), None);
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Off, abb_c), Some(abb_c));
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::AbbrevStrict, abb_c), None);
        // MData on `fn` chain must NOT fast-path.
        let mdata_ax = tc.pool.mk_mdata(ax_c);
        let mdata_fn_app = tc.pool.mk_app(mdata_ax, lit2);
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Full, mdata_fn_app), None);
        // LetE and Proj must NEVER fast-path.
        let b0 = tc.pool.mk_bvar(0);
        let let_e = tc.pool.mk_let(nx, nat_c, lit2, b0, false);
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Off, let_e), None);
        let reg_pair_c = tc.pool.mk_const(n_reg_pair, &[]);
        let abb_pair_c = tc.pool.mk_const(n_abb_pair, &[]);
        let proj_reg = tc.pool.mk_proj(n_pair, 0, reg_pair_c);
        let proj_abb = tc.pool.mk_proj(n_pair, 1, abb_pair_c);
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Off, proj_reg), None);

        // Non-let FVar fast-paths; let FVar does NOT.
        let fv_local = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let fv_local_e = tc.pool.mk_fvar(fv_local);
        let fv_let = tc.local_ctx.push_let(nat_c, lit2, BinderInfo::Default);
        let fv_let_e = tc.pool.mk_fvar(fv_let);
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Off, fv_local_e), Some(fv_local_e));
        assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Off, fv_let_e), None);

        // 2. P3a `NatBinOp` arg1-first operand order preservation (`sub`, `pow`)
        let add_2 = tc.pool.mk_app(add_c, lit2);
        let two_plus_three = tc.pool.mk_app(add_2, lit3);
        let sub_lhs = tc.pool.mk_app(sub_c, two_plus_three);
        let sub_expr = tc.pool.mk_app(sub_lhs, lit2);
        assert_eq!(whnf_core(&env, &mut tc, sub_expr).unwrap(), lit3);
        let lit1 = tc.pool.mk_nat_u64(1);
        let add_1 = tc.pool.mk_app(add_c, lit1);
        let one_plus_one = tc.pool.mk_app(add_1, lit1);
        let pow_lhs = tc.pool.mk_app(pow_c, one_plus_one);
        let pow_expr = tc.pool.mk_app(pow_lhs, lit3);
        let lit8 = tc.pool.mk_nat_u64(8);
        assert_eq!(whnf_core(&env, &mut tc, pow_expr).unwrap(), lit8);
        // `arg0` already `LitNat`
        let sub_5 = tc.pool.mk_app(sub_c, lit5);
        let sub_lit = tc.pool.mk_app(sub_5, lit2);
        assert_eq!(whnf_core(&env, &mut tc, sub_lit).unwrap(), lit3);

        // 3. P3a `NatBinOp` stuck FVar guard & `AbbrevStrict` in `whnf_core`
        let add_fv = tc.pool.mk_app(add_c, fv_local_e);
        let stuck_add = tc.pool.mk_app(add_fv, two_plus_three);
        assert_eq!(whnf_core(&env, &mut tc, stuck_add).unwrap(), stuck_add);
        let add_reg = tc.pool.mk_app(add_c, reg_c);
        let stuck_add_r = tc.pool.mk_app(add_reg, fv_local_e);
        assert_eq!(whnf_core(&env, &mut tc, stuck_add_r).unwrap(), stuck_add_r);
        let reg_plus_2 = tc.pool.mk_app(add_reg, lit2);
        assert_eq!(whnf_core(&env, &mut tc, reg_plus_2).unwrap(), reg_plus_2);
        let add_abb = tc.pool.mk_app(add_c, abb_c);
        let abb_plus_2 = tc.pool.mk_app(add_abb, lit2);
        let lit11 = tc.pool.mk_nat_u64(11);
        assert_eq!(whnf_core(&env, &mut tc, abb_plus_2).unwrap(), lit11);

        // 4. P4a `cheap_proj`: `whnf_core` keeps `Off` and `whnf_abbrev` keeps `AbbrevStrict` on `Proj`
        assert_eq!(whnf_core(&env, &mut tc, proj_reg).unwrap(), proj_reg);
        assert_eq!(whnf_abbrev(&env, &mut tc, proj_reg).unwrap(), proj_reg);
        assert_eq!(whnf_abbrev(&env, &mut tc, proj_abb).unwrap(), lit9);
        assert_eq!(whnf(&env, &mut tc, proj_reg).unwrap(), lit7);

        // 5. P3a `whnf_cache` probe inside `eval_to_val` (Full only, isolated from Off/AbbrevStrict)
        let lit42 = tc.pool.mk_nat_u64(42);
        tc.scratch.whnf_cache.insert(ax_c.0, lit42.0);
        let add_ax = tc.pool.mk_app(add_c, ax_c);
        let ax_plus_1 = tc.pool.mk_app(add_ax, lit1);
        assert_eq!(whnf_core(&env, &mut tc, ax_plus_1).unwrap(), ax_plus_1);
        assert_eq!(whnf_abbrev(&env, &mut tc, ax_plus_1).unwrap(), ax_plus_1);
        let lit43 = tc.pool.mk_nat_u64(43);
        assert_eq!(whnf(&env, &mut tc, ax_plus_1).unwrap(), lit43);
    }

    #[test]
    fn whnf_core_reduces_nat_add_ofnat_regular_inst() {
        use crate::types::ConstructorInfo;

        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_ofnat_cls = arena.intern_name_str(NameId::ANONYMOUS, "OfNat");
        let n_ofnat_mk = arena.intern_name_str(n_ofnat_cls, "mk");
        let n_ofnat_fn = arena.intern_name_str(n_ofnat_cls, "ofNat");
        let n_inst_nat = arena.intern_name_str(NameId::ANONYMOUS, "instOfNatNat");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let nat_c = arena.intern_const(n_nat, &[]);
        let ofnat_cls_c = arena.intern_const(n_ofnat_cls, &[]);
        let ofnat_mk_c = arena.intern_const(n_ofnat_mk, &[]);
        let b0 = arena.intern_bvar(0);

        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let ofnat_app_nat = arena.intern_app(ofnat_cls_c, nat_c);
        let ofnat_app_nat_n = arena.intern_app(ofnat_app_nat, b0);
        let inst_ty = arena.intern_forall(nx, nat_c, ofnat_app_nat_n, BinderInfo::Default);
        let ofnat_mk_app_b0 = arena.intern_app(ofnat_mk_c, b0);
        let inst_val = arena.intern_lam(nx, nat_c, ofnat_mk_app_b0, BinderInfo::Default);

        // `OfNat.ofNat : (α : Type) -> (n : Nat) -> OfNat α n -> α := fun α n inst => Proj(OfNat, 0, inst)`
        let ofnat_proj = arena.intern_proj(n_ofnat_cls, 0, b0);
        let ofnat_lam_inst = arena.intern_lam(nx, sort1, ofnat_proj, BinderInfo::Default);
        let ofnat_lam_n = arena.intern_lam(nx, nat_c, ofnat_lam_inst, BinderInfo::Default);
        let ofnat_val = arena.intern_lam(nx, sort1, ofnat_lam_n, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_zero, level_params: Box::new([]), ty: nat_c, is_unsafe: false },
            Decl::Axiom { name: n_succ, level_params: Box::new([]), ty: nat_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_add, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_ofnat_cls, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_ofnat_mk,
                level_params: Box::new([]),
                ty: sort1,
                indep_ind: n_ofnat_cls,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_ofnat_fn,
                level_params: Box::new([]),
                ty: sort1,
                val: ofnat_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_ofnat_fn]),
            },
            Decl::Definition {
                name: n_inst_nat,
                level_params: Box::new([]),
                ty: inst_ty,
                val: inst_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_inst_nat]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let nat_e = tc.pool.mk_const(n_nat, &[]);
        let add_e = tc.pool.mk_const(n_add, &[]);
        let ofnat_e = tc.pool.mk_const(n_ofnat_fn, &[]);
        let inst_e = tc.pool.mk_const(n_inst_nat, &[]);
        let lit_a = tc.pool.mk_nat_u64(17);
        let lit_b = tc.pool.mk_nat_u64(25);
        let lit_sum = tc.pool.mk_nat_u64(42);

        let inst_a = tc.pool.mk_app(inst_e, lit_a);
        let ofnat_a1 = tc.pool.mk_app(ofnat_e, nat_e);
        let ofnat_a2 = tc.pool.mk_app(ofnat_a1, lit_a);
        let ofnat_a = tc.pool.mk_app(ofnat_a2, inst_a);

        let inst_b = tc.pool.mk_app(inst_e, lit_b);
        let ofnat_b1 = tc.pool.mk_app(ofnat_e, nat_e);
        let ofnat_b2 = tc.pool.mk_app(ofnat_b1, lit_b);
        let ofnat_b = tc.pool.mk_app(ofnat_b2, inst_b);

        let add_a = tc.pool.mk_app(add_e, ofnat_a);
        let add_ab = tc.pool.mk_app(add_a, ofnat_b);

        // `whnf_core` MUST reduce `Nat.add (OfNat.ofNat Nat 17 (instOfNatNat 17)) (OfNat.ofNat Nat 25 (instOfNatNat 25))` to `42`.
        assert_eq!(whnf_core(&env, &mut tc, add_ab).unwrap(), lit_sum);

        // `whnf_abbrev` MUST NOT unfold `Regular(1)` `instOfNatNat` inside `Proj(OfNat, 0, ...)`.
        let proj_inst_a = tc.pool.mk_proj(n_ofnat_cls, 0, inst_a);
        assert_eq!(whnf_abbrev(&env, &mut tc, ofnat_a).unwrap(), proj_inst_a);
    }

    #[test]
    fn whnf_proj_one_step_extracts_without_unfolding_field() {
        use crate::types::ConstructorInfo;

        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_nat_add = arena.intern_name_str(n_nat, "add");
        let n_add_cls = arena.intern_name_str(NameId::ANONYMOUS, "Add");
        let n_add_mk = arena.intern_name_str(n_add_cls, "mk");
        let n_inst_add_nat = arena.intern_name_str(NameId::ANONYMOUS, "instAddNat");
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let nat_c = arena.intern_const(n_nat, &[]);
        let nat_add_c = arena.intern_const(n_nat_add, &[]);
        let add_cls_c = arena.intern_const(n_add_cls, &[]);
        let add_mk_c = arena.intern_const(n_add_mk, &[]);
        let b0 = arena.intern_bvar(0);

        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let nat_add_body = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
        let nat_add_val = arena.intern_lam(nx, nat_c, nat_add_body, BinderInfo::Default);
        let add_mk_nat_add = arena.intern_app(add_mk_c, nat_add_c);
        let add_cls_nat = arena.intern_app(add_cls_c, nat_c);

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Definition {
                name: n_nat_add,
                level_params: Box::new([]),
                ty: nat2_to_nat,
                val: nat_add_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_nat_add]),
            },
            Decl::Axiom { name: n_add_cls, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_add_mk,
                level_params: Box::new([]),
                ty: sort1,
                indep_ind: n_add_cls,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_inst_add_nat,
                level_params: Box::new([]),
                ty: add_cls_nat,
                val: add_mk_nat_add,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_inst_add_nat]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let inst_e = tc.pool.mk_const(n_inst_add_nat, &[]);
        let nat_add_e = tc.pool.mk_const(n_nat_add, &[]);
        let proj_add = tc.pool.mk_proj(n_add_cls, 0, inst_e);

        // `whnf_core` leaves `Proj(Add, 0, instAddNat)` unreduced.
        assert_eq!(whnf_core(&env, &mut tc, proj_add).unwrap(), proj_add);

        // `whnf_proj_one_step` reduces `instAddNat` and returns `Nat.add` WITHOUT unfolding `Nat.add`.
        assert_eq!(whnf_proj_one_step(&env, &mut tc, proj_add).unwrap(), nat_add_e);
    }

    #[test]
    fn nbe_val_is_copy_and_compact() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<NbeVal>();
        assert_copy::<NbeEnvFrame>();
        assert_copy::<NbeSpine>();
        assert_copy::<WhnfFrame>();
        assert_copy::<RbTask>();
        assert!(
            std::mem::size_of::<NbeVal>() <= 40,
            "NbeVal grew to {} bytes",
            std::mem::size_of::<NbeVal>()
        );
        assert_eq!(std::mem::size_of::<NbeEnvFrame>(), 12);
        assert_eq!(std::mem::size_of::<NbeSpine>(), 8);

        // Verify `big_nats` O(1) rollback in `eval_and_readback_with_rollback` and BigUint arithmetic!
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let nat_c = arena.intern_const(n_nat, &[]);
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let arena = finalize_arena(
            arena,
            vec![
                Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: sort1, is_unsafe: false },
                Decl::Axiom { name: n_succ, level_params: Box::new([]), ty: nat_to_nat, is_unsafe: false },
                Decl::Axiom { name: n_add, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            ],
        );
        let (env, mut tc) = setup_env(&arena);
        let big_in = BigUint::from(u64::MAX) + 5u64;
        let big_expr = tc.pool.mk_nat_big(&big_in);
        let one = tc.pool.mk_nat_u64(1);
        let add_c = tc.pool.mk_const(n_add, &[]);
        let add_lhs = tc.pool.mk_app(add_c, big_expr);
        let sum_expr = tc.pool.mk_app(add_lhs, one);
        let before_len = tc.scratch.big_nats.len();
        let res = whnf_core(&env, &mut tc, sum_expr).unwrap();
        assert_eq!(tc.scratch.big_nats.len(), before_len);
        let expected = BigUint::from(u64::MAX) + 6u64;
        assert_eq!(tc.pool.get_bignat(res), Some(&expected));
    }

    #[test]
    fn whnf_k_like_skips_huge_major_unfold_and_preserves_soundness() {
        use crate::types::{ConstructorInfo, RecursorRule};

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let nv = arena.intern_name_str(NameId::ANONYMOUS, "v");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let lv = arena.intern_level(LevelNode::Param(nv));
        let sort_u = arena.intern_sort(lu);
        let sort_v = arena.intern_sort(lv);
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_nat_rec = arena.intern_name_str(n_nat, "rec");
        let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_true = arena.intern_name_str(n_bool, "true");
        let n_false = arena.intern_name_str(n_bool, "false");
        let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
        let n_eq_refl = arena.intern_name_str(n_eq, "refl");
        let n_eq_rec = arena.intern_name_str(n_eq, "rec");
        let n_dec = arena.intern_name_str(NameId::ANONYMOUS, "Decidable");
        let n_dec_intro = arena.intern_name_str(n_dec, "intro");
        let n_wrap = arena.intern_name_str(NameId::ANONYMOUS, "WrapEq");
        let n_wrap_mk = arena.intern_name_str(n_wrap, "mk");
        let n_wrap_rec = arena.intern_name_str(n_wrap, "rec");
        let n_huge_eq = arena.intern_name_str(NameId::ANONYMOUS, "hugeEqProof");
        let n_ax_bad_idx = arena.intern_name_str(NameId::ANONYMOUS, "axEq12");
        let n_ax_good_11 = arena.intern_name_str(NameId::ANONYMOUS, "axEq11");
        let n_ax_wrap = arena.intern_name_str(NameId::ANONYMOUS, "axWrap1");

        let nat_c = arena.intern_const(n_nat, &[]);
        let bool_c = arena.intern_const(n_bool, &[]);
        let eq_v = arena.intern_const(n_eq, &[lv]);
        let eq_1 = arena.intern_const(n_eq, &[l1]);
        let refl_v = arena.intern_const(n_eq_refl, &[lv]);
        let refl_1 = arena.intern_const(n_eq_refl, &[l1]);
        let dec_c = arena.intern_const(n_dec, &[]);
        let wrap_c = arena.intern_const(n_wrap, &[]);
        let wrap_mk_c = arena.intern_const(n_wrap_mk, &[]);

        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let b3 = arena.intern_bvar(3);
        let b4 = arena.intern_bvar(4);

        // `Nat.rec.{u}`
        let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat_zero_c = arena.intern_const(n_zero, &[]);
        let nat_succ_c = arena.intern_const(n_succ, &[]);
        let nat_mot_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
        let nat_m0_ty = arena.intern_app(b0, nat_zero_c);
        let nat_succ_b0 = arena.intern_app(nat_succ_c, b0);
        let nat_m_succ = arena.intern_app(b3, nat_succ_b0);
        let nat_m_b1 = arena.intern_app(b2, b1);
        let nat_ms_inner = arena.intern_forall(nx, nat_m_b1, nat_m_succ, BinderInfo::Default);
        let nat_ms_ty = arena.intern_forall(nx, nat_c, nat_ms_inner, BinderInfo::Default);
        let nat_res = arena.intern_app(b3, b0);
        let nat_rec_t3 = arena.intern_forall(nx, nat_c, nat_res, BinderInfo::Default);
        let nat_rec_t2 = arena.intern_forall(nx, nat_ms_ty, nat_rec_t3, BinderInfo::Default);
        let nat_rec_t1 = arena.intern_forall(nx, nat_m0_ty, nat_rec_t2, BinderInfo::Default);
        let nat_rec_ty = arena.intern_forall(nx, nat_mot_ty, nat_rec_t1, BinderInfo::Default);
        let nat_z_inner = arena.intern_lam(nx, nat_ms_ty, b1, BinderInfo::Default);
        let nat_z_mid = arena.intern_lam(nx, nat_m0_ty, nat_z_inner, BinderInfo::Default);
        let nat_z_rhs = arena.intern_lam(nx, nat_mot_ty, nat_z_mid, BinderInfo::Default);

        let nr_u = arena.intern_const(n_nat_rec, &[lu]);
        let nr_1 = arena.intern_app(nr_u, b3);
        let nr_2 = arena.intern_app(nr_1, b2);
        let nr_3 = arena.intern_app(nr_2, b1);
        let nr_4 = arena.intern_app(nr_3, b0);
        let ms_n = arena.intern_app(b1, b0);
        let ms_n_rec = arena.intern_app(ms_n, nr_4);
        let nat_s_0 = arena.intern_lam(nx, nat_c, ms_n_rec, BinderInfo::Default);
        let nat_s_1 = arena.intern_lam(nx, nat_ms_ty, nat_s_0, BinderInfo::Default);
        let nat_s_2 = arena.intern_lam(nx, nat_m0_ty, nat_s_1, BinderInfo::Default);
        let nat_s_rhs = arena.intern_lam(nx, nat_mot_ty, nat_s_2, BinderInfo::Default);

        // `Eq.{v} : (α : Sort v) -> α -> α -> Prop`
        let eq_t2 = arena.intern_forall(nx, b1, prop, BinderInfo::Default);
        let eq_t1 = arena.intern_forall(nx, b0, eq_t2, BinderInfo::Default);
        let eq_ty = arena.intern_forall(nx, sort_v, eq_t1, BinderInfo::Default);
        // `Eq.refl.{v} : (α : Sort v) -> (a : α) -> Eq.{v} α a a`
        let refl_body = {
            let e1 = arena.intern_app(eq_v, b1);
            let e2 = arena.intern_app(e1, b0);
            arena.intern_app(e2, b0)
        };
        let refl_ty_inner = arena.intern_forall(nx, b0, refl_body, BinderInfo::Default);
        let refl_ty = arena.intern_forall(nx, sort_v, refl_ty_inner, BinderInfo::Default);
        let mk_eq_app = |a: &mut GlobalArena, eq_c: ExprId, ty: ExprId, x: ExprId, y: ExprId| {
            let t1 = a.intern_app(eq_c, ty);
            let t2 = a.intern_app(t1, x);
            a.intern_app(t2, y)
        };
        let eq_mot_eq = mk_eq_app(&mut arena, eq_v, b2, b1, b0);
        let eq_mot_inner = arena.intern_forall(nx, eq_mot_eq, sort_u, BinderInfo::Default);
        let eq_mot_ty = arena.intern_forall(nx, b1, eq_mot_inner, BinderInfo::Default);
        let refl_a = {
            let r1 = arena.intern_app(refl_v, b2);
            arena.intern_app(r1, b1)
        };
        let eq_min_ty = {
            let m1 = arena.intern_app(b0, b1);
            arena.intern_app(m1, refl_a)
        };
        let eq_h_ty = mk_eq_app(&mut arena, eq_v, b4, b3, b0);
        let eq_res_ty = {
            let m1 = arena.intern_app(b3, b1);
            arena.intern_app(m1, b0)
        };
        let eq_r5 = arena.intern_forall(nx, eq_h_ty, eq_res_ty, BinderInfo::Default);
        let eq_r4 = arena.intern_forall(nx, b3, eq_r5, BinderInfo::Default);
        let eq_r3 = arena.intern_forall(nx, eq_min_ty, eq_r4, BinderInfo::Default);
        let eq_r2 = arena.intern_forall(nx, eq_mot_ty, eq_r3, BinderInfo::Default);
        let eq_r1 = arena.intern_forall(nx, b0, eq_r2, BinderInfo::Default);
        let eq_rec_ty = arena.intern_forall(nx, sort_v, eq_r1, BinderInfo::Default);
        let eq_rhs3 = arena.intern_lam(nx, eq_min_ty, b0, BinderInfo::Default);
        let eq_rhs2 = arena.intern_lam(nx, eq_mot_ty, eq_rhs3, BinderInfo::Default);
        let eq_rhs1 = arena.intern_lam(nx, b0, eq_rhs2, BinderInfo::Default);
        let eq_rhs = arena.intern_lam(nx, sort_v, eq_rhs1, BinderInfo::Default);

        // `Decidable (p : Prop)` with `Decidable.intro (p : Prop) (decide : Bool) (reflects : p) : Decidable p`
        let dec_ty = arena.intern_forall(nx, prop, sort1, BinderInfo::Default);
        let dec_p = arena.intern_app(dec_c, b2);
        let dec_i2 = arena.intern_forall(nx, b1, dec_p, BinderInfo::Default);
        let dec_i1 = arena.intern_forall(nx, bool_c, dec_i2, BinderInfo::Default);
        let dec_intro_ty = arena.intern_forall(nx, prop, dec_i1, BinderInfo::Default);

        // Non-`k` single-ctor `Prop` with 1 `Prop` field: `WrapEq (n : Nat) : Prop` | `mk (h : Eq Nat n n)`
        let wrap_ty = arena.intern_forall(nx, nat_c, prop, BinderInfo::Default);
        let eq_nat_b0_b0 = mk_eq_app(&mut arena, eq_1, nat_c, b0, b0);
        let wrap_b1 = arena.intern_app(wrap_c, b1);
        let wrap_mk_in = arena.intern_forall(nx, eq_nat_b0_b0, wrap_b1, BinderInfo::Default);
        let wrap_mk_ty = arena.intern_forall(nx, nat_c, wrap_mk_in, BinderInfo::Default);
        let wrap_b0 = arena.intern_app(wrap_c, b0);
        let wrap_mot_n = arena.intern_forall(nx, wrap_b0, sort_u, BinderInfo::Default);
        let wrap_mk_n_h = {
            let w1 = arena.intern_app(wrap_mk_c, b2);
            arena.intern_app(w1, b0)
        };
        let wrap_m_mk = arena.intern_app(b1, wrap_mk_n_h);
        let eq_nat_b1_b1 = mk_eq_app(&mut arena, eq_1, nat_c, b1, b1);
        let wrap_min_ty = arena.intern_forall(nx, eq_nat_b1_b1, wrap_m_mk, BinderInfo::Default);
        let wrap_b2 = arena.intern_app(wrap_c, b2);
        let wrap_m_b0 = arena.intern_app(b2, b0);
        let wrap_r3 = arena.intern_forall(nx, wrap_b2, wrap_m_b0, BinderInfo::Default);
        let wrap_r2 = arena.intern_forall(nx, wrap_min_ty, wrap_r3, BinderInfo::Default);
        let wrap_r1 = arena.intern_forall(nx, wrap_mot_n, wrap_r2, BinderInfo::Default);
        let wrap_rec_ty = arena.intern_forall(nx, nat_c, wrap_r1, BinderInfo::Default);
        let eq_nat_b2_b2 = mk_eq_app(&mut arena, eq_1, nat_c, b2, b2);
        let wrap_b1_b0 = arena.intern_app(b1, b0);
        let wrap_rhs3 = arena.intern_lam(nx, eq_nat_b2_b2, wrap_b1_b0, BinderInfo::Default);
        let wrap_rhs2 = arena.intern_lam(nx, wrap_min_ty, wrap_rhs3, BinderInfo::Default);
        let wrap_rhs1 = arena.intern_lam(nx, wrap_mot_n, wrap_rhs2, BinderInfo::Default);
        let wrap_rhs = arena.intern_lam(nx, nat_c, wrap_rhs1, BinderInfo::Default);

        // `hugeEqProof : (n : Nat) -> Eq.{1} Nat n n`
        let huge_ty = arena.intern_forall(nx, nat_c, eq_nat_b0_b0, BinderInfo::Default);
        let huge_mot = arena.intern_lam(nx, nat_c, eq_nat_b0_b0, BinderInfo::Default);
        let refl_zero = {
            let r1 = arena.intern_app(refl_1, nat_c);
            arena.intern_app(r1, nat_zero_c)
        };
        let huge_step = {
            let succ_k = arena.intern_app(nat_succ_c, b1);
            let eq_succ = mk_eq_app(&mut arena, eq_1, nat_c, succ_k, succ_k);
            let wrap_b1_arg = arena.intern_app(wrap_c, b1);
            let w_mot = arena.intern_lam(nx, wrap_b1_arg, eq_succ, BinderInfo::Default);
            let refl_succ = {
                let r1 = arena.intern_app(refl_1, nat_c);
                arena.intern_app(r1, succ_k)
            };
            let w_min = arena.intern_lam(nx, eq_nat_b2_b2, refl_succ, BinderInfo::Default);
            let w_maj = {
                let w1 = arena.intern_app(wrap_mk_c, b1);
                arena.intern_app(w1, b0)
            };
            let w_rec_0 = arena.intern_const(n_wrap_rec, &[LevelId::ZERO]);
            let t1 = arena.intern_app(w_rec_0, b1);
            let t2 = arena.intern_app(t1, w_mot);
            let t3 = arena.intern_app(t2, w_min);
            let t4 = arena.intern_app(t3, w_maj);
            let step_inner = arena.intern_lam(nx, eq_nat_b0_b0, t4, BinderInfo::Default);
            arena.intern_lam(nx, nat_c, step_inner, BinderInfo::Default)
        };
        let huge_val = {
            let nr_0 = arena.intern_const(n_nat_rec, &[LevelId::ZERO]);
            let t1 = arena.intern_app(nr_0, huge_mot);
            let t2 = arena.intern_app(t1, refl_zero);
            let t3 = arena.intern_app(t2, huge_step);
            let t4 = arena.intern_app(t3, b0);
            arena.intern_lam(nx, nat_c, t4, BinderInfo::Default)
        };

        let lit1 = arena.intern_nat_u64(1);
        let lit2 = arena.intern_nat_u64(2);
        let ax_bad_idx_ty = mk_eq_app(&mut arena, eq_1, nat_c, lit1, lit2);
        let ax_good_11_ty = mk_eq_app(&mut arena, eq_1, nat_c, lit1, lit1);
        let ax_wrap_ty = arena.intern_app(wrap_c, lit1);

        let decls = vec![
            Decl::Inductive(crate::types::InductiveInfo {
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
            Decl::Recursor(RecursorInfo {
                name: n_nat_rec,
                level_params: Box::new([nu]),
                ty: nat_rec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule { ctor: n_zero, nfields: 0, rhs: nat_z_rhs },
                    RecursorRule { ctor: n_succ, nfields: 1, rhs: nat_s_rhs },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_bool, level_params: Box::new([]), ty: sort1, is_unsafe: false },
            Decl::Axiom { name: n_true, level_params: Box::new([]), ty: bool_c, is_unsafe: false },
            Decl::Axiom { name: n_false, level_params: Box::new([]), ty: bool_c, is_unsafe: false },
            Decl::Axiom { name: n_eq, level_params: Box::new([nv]), ty: eq_ty, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_eq_refl,
                level_params: Box::new([nv]),
                ty: refl_ty,
                indep_ind: n_eq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_eq_rec,
                level_params: Box::new([nu, nv]),
                ty: eq_rec_ty,
                all: Box::new([n_eq]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: n_eq_refl, nfields: 0, rhs: eq_rhs }]),
                k: true,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_dec, level_params: Box::new([]), ty: dec_ty, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_dec_intro,
                level_params: Box::new([]),
                ty: dec_intro_ty,
                indep_ind: n_dec,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_wrap, level_params: Box::new([]), ty: wrap_ty, is_unsafe: false },
            Decl::Constructor(ConstructorInfo {
                name: n_wrap_mk,
                level_params: Box::new([]),
                ty: wrap_mk_ty,
                indep_ind: n_wrap,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_wrap_rec,
                level_params: Box::new([nu]),
                ty: wrap_rec_ty,
                all: Box::new([n_wrap]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule { ctor: n_wrap_mk, nfields: 1, rhs: wrap_rhs }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Theorem {
                name: n_huge_eq,
                level_params: Box::new([]),
                ty: huge_ty,
                val: huge_val,
                all: Box::new([n_huge_eq]),
            },
            Decl::Axiom { name: n_ax_bad_idx, level_params: Box::new([]), ty: ax_bad_idx_ty, is_unsafe: false },
            Decl::Axiom { name: n_ax_good_11, level_params: Box::new([]), ty: ax_good_11_ty, is_unsafe: false },
            Decl::Axiom { name: n_ax_wrap, level_params: Box::new([]), ty: ax_wrap_ty, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let big_n = tc.pool.mk_nat_u64(1_000_000_000);
        let lit1_e = tc.pool.mk_nat_u64(1);
        let lit2_e = tc.pool.mk_nat_u64(2);
        let nat_e = tc.pool.mk_const(n_nat, &[]);
        let bool_e = tc.pool.mk_const(n_bool, &[]);
        let true_e = tc.pool.mk_const(n_true, &[]);
        let eq_1_e = tc.pool.mk_const(n_eq, &[l1]);
        let refl_1_e = tc.pool.mk_const(n_eq_refl, &[l1]);
        let eq_rec_1_1 = tc.pool.mk_const(n_eq_rec, &[l1, l1]);
        let huge_c = tc.pool.mk_const(n_huge_eq, &[]);
        let huge_n = tc.pool.mk_app(huge_c, big_n);
        let dec_e = tc.pool.mk_const(n_dec, &[]);
        let dec_intro_e = tc.pool.mk_const(n_dec_intro, &[]);

        let mk_eq_e = |pool: &mut ExprPool<'_>, a: ExprId, b: ExprId| {
            let t1 = pool.mk_app(eq_1_e, nat_e);
            let t2 = pool.mk_app(t1, a);
            pool.mk_app(t2, b)
        };
        let mk_eq_rec_e = |pool: &mut ExprPool<'_>, a: ExprId, mot: ExprId, min: ExprId, b: ExprId, h: ExprId| {
            let t1 = pool.mk_app(eq_rec_1_1, nat_e);
            let t2 = pool.mk_app(t1, a);
            let t3 = pool.mk_app(t2, mot);
            let t4 = pool.mk_app(t3, min);
            let t5 = pool.mk_app(t4, b);
            pool.mk_app(t5, h)
        };

        // 1. Positive: `Eq.rec Nat 1_000_000_000 mot true 1_000_000_000 (hugeEqProof 1_000_000_000)`
        // reduces in O(1) without unfolding `hugeEqProof` in both `whnf` and `whnf_core`!
        let b0_e = tc.pool.mk_bvar(0);
        let eq_big_b0 = mk_eq_e(&mut tc.pool, big_n, b0_e);
        let mot_bool_in = tc.pool.mk_lam(nx, eq_big_b0, bool_e, BinderInfo::Default);
        let mot_bool = tc.pool.mk_lam(nx, nat_e, mot_bool_in, BinderInfo::Default);
        let rec_huge = mk_eq_rec_e(&mut tc.pool, big_n, mot_bool, true_e, big_n, huge_n);
        assert_eq!(whnf(&env, &mut tc, rec_huge).unwrap(), true_e);
        assert_eq!(whnf_core(&env, &mut tc, rec_huge).unwrap(), true_e);
        assert!(defeq::is_def_eq(&env, &mut tc, rec_huge, true_e).unwrap());

        // 2. Positive: `Decidable.decide` projection over `Eq.rec` with `hugeEqProof` reduces to `true`!
        let eq_nn = mk_eq_e(&mut tc.pool, big_n, big_n);
        let dec_eq_nn = tc.pool.mk_app(dec_e, eq_nn);
        let dec_witness = {
            let t1 = tc.pool.mk_app(dec_intro_e, eq_nn);
            let t2 = tc.pool.mk_app(t1, true_e);
            tc.pool.mk_app(t2, huge_n)
        };
        let mot_dec_in = tc.pool.mk_lam(nx, eq_big_b0, dec_eq_nn, BinderInfo::Default);
        let mot_dec = tc.pool.mk_lam(nx, nat_e, mot_dec_in, BinderInfo::Default);
        let rec_dec = mk_eq_rec_e(&mut tc.pool, big_n, mot_dec, dec_witness, big_n, huge_n);
        let proj_dec = tc.pool.mk_proj(n_dec, 0, rec_dec);
        assert_eq!(whnf(&env, &mut tc, proj_dec).unwrap(), true_e);

        // 3. Positive: manifest `Eq.refl` constructor major reduces cleanly via Case A fast path.
        let refl_big = {
            let t1 = tc.pool.mk_app(refl_1_e, nat_e);
            tc.pool.mk_app(t1, big_n)
        };
        let rec_refl = mk_eq_rec_e(&mut tc.pool, big_n, mot_bool, true_e, big_n, refl_big);
        assert_eq!(whnf(&env, &mut tc, rec_refl).unwrap(), true_e);

        // 4. `AbbrevStrict` (`whnf_abbrev`) must NOT invoke `try_k_like_reduction` or unfold `hugeEqProof`.
        assert_eq!(whnf_abbrev(&env, &mut tc, rec_huge).unwrap(), rec_huge);

        // 5. Negative soundness: index mismatch (`1 != 2`) must stay stuck!
        let eq_1_b0 = mk_eq_e(&mut tc.pool, lit1_e, b0_e);
        let mot_1_bool_in = tc.pool.mk_lam(nx, eq_1_b0, bool_e, BinderInfo::Default);
        let mot_1_bool = tc.pool.mk_lam(nx, nat_e, mot_1_bool_in, BinderInfo::Default);
        let ax_bad = tc.pool.mk_const(n_ax_bad_idx, &[]);
        let rec_bad_idx = mk_eq_rec_e(&mut tc.pool, lit1_e, mot_1_bool, true_e, lit2_e, ax_bad);
        assert_eq!(whnf(&env, &mut tc, rec_bad_idx).unwrap(), rec_bad_idx);
        assert!(!defeq::is_def_eq(&env, &mut tc, rec_bad_idx, true_e).unwrap());

        // 6. Negative soundness: param mismatch (`2 != 1`) must stay stuck!
        let eq_2_b0 = mk_eq_e(&mut tc.pool, lit2_e, b0_e);
        let mot_2_bool_in = tc.pool.mk_lam(nx, eq_2_b0, bool_e, BinderInfo::Default);
        let mot_2_bool = tc.pool.mk_lam(nx, nat_e, mot_2_bool_in, BinderInfo::Default);
        let ax_good = tc.pool.mk_const(n_ax_good_11, &[]);
        let rec_bad_param = mk_eq_rec_e(&mut tc.pool, lit2_e, mot_2_bool, true_e, lit1_e, ax_good);
        assert_eq!(whnf(&env, &mut tc, rec_bad_param).unwrap(), rec_bad_param);

        // 7. Negative soundness: ill-typed major (`Nat` instead of `Eq`, and ill-typed `App`) rejected!
        let rec_wrong_ty = mk_eq_rec_e(&mut tc.pool, lit1_e, mot_1_bool, true_e, lit1_e, lit1_e);
        assert_eq!(whnf(&env, &mut tc, rec_wrong_ty).unwrap(), rec_wrong_ty);
        let refl_nat_1 = {
            let t1 = tc.pool.mk_app(refl_1_e, nat_e);
            tc.pool.mk_app(t1, lit1_e)
        };
        let bad_lam = tc.pool.mk_lam(nx, bool_e, refl_nat_1, BinderInfo::Default);
        let ill_typed_app = tc.pool.mk_app(bad_lam, lit1_e);
        let rec_ill_app = mk_eq_rec_e(&mut tc.pool, lit1_e, mot_1_bool, true_e, lit1_e, ill_typed_app);
        assert!(whnf(&env, &mut tc, rec_ill_app).is_err());

        // 8. Negative soundness: non-`k` (`rec.k = false`) `WrapEq.rec` must NOT K-reduce an Axiom!
        let wrap_rec_1 = tc.pool.mk_const(n_wrap_rec, &[l1]);
        let wrap_c_e = tc.pool.mk_const(n_wrap, &[]);
        let wrap_1 = tc.pool.mk_app(wrap_c_e, lit1_e);
        let wrap_mot = tc.pool.mk_lam(nx, wrap_1, bool_e, BinderInfo::Default);
        let eq_1_1 = mk_eq_e(&mut tc.pool, lit1_e, lit1_e);
        let wrap_min = tc.pool.mk_lam(nx, eq_1_1, true_e, BinderInfo::Default);
        let ax_wrap_e = tc.pool.mk_const(n_ax_wrap, &[]);
        let wr = {
            let t1 = tc.pool.mk_app(wrap_rec_1, lit1_e);
            let t2 = tc.pool.mk_app(t1, wrap_mot);
            let t3 = tc.pool.mk_app(t2, wrap_min);
            tc.pool.mk_app(t3, ax_wrap_e)
        };
        assert_eq!(whnf(&env, &mut tc, wr).unwrap(), wr);
    }

    #[test]
    fn issue239_fast_beta_whnf_does_not_swallow_invalid_expr_after_step() {
        use crate::types::ExprHot;
        let mut arena = GlobalArena::new();
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let prop = arena.intern_sort(LevelId::ZERO);
        // Push a malformed `App(ExprId(999_999), Prop)` directly into `arena.expr_hot`
        // (out-of-bounds fn ExprId), then wrap it in `(fun (x : Prop) => invalid_app) Prop`.
        let bad_app_id = ExprId(arena.expr_hot.len() as u32);
        arena.expr_hot.push(ExprHot {
            tag: ExprTag::App,
            flags: 0,
            loose_bvar_range: 0,
            a: 999_999,
            b: prop.0,
            c: 0,
        });
        let lam = arena.intern_lam(n_x, prop, bad_app_id, BinderInfo::Default);
        let redex = arena.intern_app(lam, prop);

        let env = KernelEnv::new(&arena);
        let mut tc = TcState::new(&arena);
        let err = whnf(&env, &mut tc, redex)
            .expect_err("try_fast_beta_whnf must not swallow INVALID_EXPR after taking a beta step");
        assert_eq!(err.code, "INVALID_EXPR", "err={err:?}");
    }

    #[test]
    fn issue270_theorem_never_delta_unfolded_and_proof_irrel_works() {
        let mut arena = GlobalArena::new();
        let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
        let n_intro = arena.intern_name_str(n_true, "intro");
        let n_thm = arena.intern_name_str(NameId::ANONYMOUS, "myThm");
        let n_thm_fn = arena.intern_name_str(NameId::ANONYMOUS, "myThmFn");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let prop = arena.intern_sort(LevelId::ZERO);
        let true_c = arena.intern_const(n_true, &[]);
        let intro_c = arena.intern_const(n_intro, &[]);
        let b0 = arena.intern_bvar(0);
        let fn_ty = arena.intern_forall(n_x, true_c, true_c, BinderInfo::Default);
        let fn_val = arena.intern_lam(n_x, true_c, b0, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom {
                name: n_true,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_intro,
                level_params: Box::new([]),
                ty: true_c,
                is_unsafe: false,
            },
            Decl::Theorem {
                name: n_thm,
                level_params: Box::new([]),
                ty: true_c,
                val: intro_c,
                all: Box::new([n_thm]),
            },
            Decl::Theorem {
                name: n_thm_fn,
                level_params: Box::new([]),
                ty: fn_ty,
                val: fn_val,
                all: Box::new([n_thm_fn]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let thm_c = tc.pool.mk_const(n_thm, &[]);
        let thm_fn_c = tc.pool.mk_const(n_thm_fn, &[]);
        let thm_fn_app = tc.pool.mk_app(thm_fn_c, intro_c);
        let beta_thm = {
            let lam = tc.pool.mk_lam(n_x, prop, thm_c, BinderInfo::Default);
            tc.pool.mk_app(lam, prop)
        };

        // `whnf` and `unfold_definition_step` must NEVER delta-unfold `Decl::Theorem`!
        assert_eq!(whnf(&env, &mut tc, thm_c).unwrap(), thm_c);
        assert_eq!(whnf(&env, &mut tc, thm_fn_app).unwrap(), thm_fn_app);
        assert_eq!(whnf(&env, &mut tc, beta_thm).unwrap(), thm_c);
        assert_eq!(unfold_definition_step(&env, &mut tc, thm_c).unwrap(), None);
        assert_eq!(
            unfold_definition_step(&env, &mut tc, thm_fn_app).unwrap(),
            None
        );
        // `is_def_eq` still equates `myThm` and `True.intro` via Proof Irrelevance!
        assert!(defeq::is_def_eq(&env, &mut tc, thm_c, intro_c).unwrap());
        assert!(defeq::is_def_eq(&env, &mut tc, thm_fn_app, intro_c).unwrap());
    }

    fn mk_arena_apps(arena: &mut GlobalArena, mut f: ExprId, args: &[ExprId]) -> ExprId {
        for &a in args {
            f = arena.intern_app(f, a);
        }
        f
    }

    fn mk_pool_apps(pool: &mut ExprPool<'_>, mut f: ExprId, args: &[ExprId]) -> ExprId {
        for &a in args {
            f = pool.mk_app(f, a);
        }
        f
    }

    #[test]
    fn issue270_cross_module_reentry_depth_limit_returns_err() {
        let mut arena = GlobalArena::new();
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let n_v = arena.intern_name_str(NameId::ANONYMOUS, "v");
        let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let n_t0 = arena.intern_name_str(NameId::ANONYMOUS, "t0");
        let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
        let n_eq_refl = arena.intern_name_str(n_eq, "refl");
        let n_eq_rec = arena.intern_name_str(n_eq, "rec");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let lv = arena.intern_level(LevelNode::Param(n_v));
        let sort_u = arena.intern_sort(lu);
        let sort_v = arena.intern_sort(lv);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let b3 = arena.intern_bvar(3);
        let b4 = arena.intern_bvar(4);

        let t_c = arena.intern_const(n_t, &[]);
        let t0_c = arena.intern_const(n_t0, &[]);
        let eq_u = arena.intern_const(n_eq, &[lu]);
        let refl_u = arena.intern_const(n_eq_refl, &[lu]);
        let eq_ty = {
            let p1 = arena.intern_forall(n_x, b1, prop, BinderInfo::Default);
            let p2 = arena.intern_forall(n_x, b0, p1, BinderInfo::Default);
            arena.intern_forall(n_x, sort_u, p2, BinderInfo::Default)
        };
        let refl_ty = {
            let e = mk_arena_apps(&mut arena, eq_u, &[b1, b0, b0]);
            let p1 = arena.intern_forall(n_x, b0, e, BinderInfo::Default);
            arena.intern_forall(n_x, sort_u, p1, BinderInfo::Default)
        };
        let eq_in_mot = mk_arena_apps(&mut arena, eq_u, &[b2, b1, b0]);
        let mot_ty = {
            let p1 = arena.intern_forall(n_x, eq_in_mot, sort_v, BinderInfo::Default);
            arena.intern_forall(n_x, b1, p1, BinderInfo::Default)
        };
        let refl_in_min = mk_arena_apps(&mut arena, refl_u, &[b2, b1]);
        let minor_ty = mk_arena_apps(&mut arena, b0, &[b1, refl_in_min]);
        let eq_major = mk_arena_apps(&mut arena, eq_u, &[b4, b3, b0]);
        let rec_ret = mk_arena_apps(&mut arena, b3, &[b1, b0]);
        let eq_rec_ty = {
            let p5 = arena.intern_forall(n_x, eq_major, rec_ret, BinderInfo::Default);
            let p4 = arena.intern_forall(n_x, b3, p5, BinderInfo::Default);
            let p3 = arena.intern_forall(n_x, minor_ty, p4, BinderInfo::Default);
            let p2 = arena.intern_forall(n_x, mot_ty, p3, BinderInfo::Default);
            let p1 = arena.intern_forall(n_x, b0, p2, BinderInfo::Default);
            arena.intern_forall(n_x, sort_u, p1, BinderInfo::Default)
        };
        let eq_rhs = {
            let l4 = arena.intern_lam(n_x, minor_ty, b0, BinderInfo::Default);
            let l3 = arena.intern_lam(n_x, mot_ty, l4, BinderInfo::Default);
            let l2 = arena.intern_lam(n_x, b0, l3, BinderInfo::Default);
            arena.intern_lam(n_x, sort_u, l2, BinderInfo::Default)
        };

        let eq_1 = arena.intern_const(n_eq, &[l1]);
        let eq_rec_1_1 = arena.intern_const(n_eq_rec, &[l1, l1]);
        let eq_t_t0_b0 = mk_arena_apps(&mut arena, eq_1, &[t_c, t0_c, b0]);
        let mot_in = arena.intern_lam(n_x, eq_t_t0_b0, t_c, BinderInfo::Default);
        let mot = arena.intern_lam(n_x, t_c, mot_in, BinderInfo::Default);

        let mut decls = vec![
            Decl::Axiom { name: n_t, level_params: Box::new([]), ty: type0, is_unsafe: false },
            Decl::Axiom { name: n_t0, level_params: Box::new([]), ty: t_c, is_unsafe: false },
            Decl::Axiom { name: n_eq, level_params: Box::new([n_u]), ty: eq_ty, is_unsafe: false },
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_eq_refl,
                level_params: Box::new([n_u]),
                ty: refl_ty,
                indep_ind: n_eq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_eq_rec,
                level_params: Box::new([n_v, n_u]),
                ty: eq_rec_ty,
                all: Box::new([n_eq]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([crate::types::RecursorRule {
                    ctor: n_eq_refl,
                    nfields: 0,
                    rhs: eq_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }),
        ];

        // Build a 200-deep nested K-like `Eq.rec` chain:
        // `h_k : Eq T t0 e_{k-1}` and `e_k = Eq.rec T t0 mot t0 e_{k-1} h_k`.
        // Evaluating `e_k` enters `whnf -> try_k_like_reduction -> is_def_eq(e_{k-1}, t0) -> whnf_core(e_{k-1}) -> ...`
        // adding 2 reentry frames per level (200 levels => 400 > MAX_REENTRY_DEPTH).
        let mut chain = vec![t0_c];
        for k in 1..=200u32 {
            let prev = *chain.last().unwrap();
            let hk_name = arena.intern_name_num(NameId::ANONYMOUS, k as u64);
            let hk_ty = mk_arena_apps(&mut arena, eq_1, &[t_c, t0_c, prev]);
            decls.push(Decl::Axiom {
                name: hk_name,
                level_params: Box::new([]),
                ty: hk_ty,
                is_unsafe: false,
            });
            let hk_c = arena.intern_const(hk_name, &[]);
            let rec_app = mk_arena_apps(&mut arena, eq_rec_1_1, &[t_c, t0_c, mot, t0_c, prev, hk_c]);
            chain.push(rec_app);
        }

        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        // Shallow nesting (depth 5 => ~10 reentry frames) must succeed cleanly!
        assert_eq!(whnf(&env, &mut tc, chain[5]).unwrap(), t0_c);

        // Deep nesting (depth 200 => ~400 reentry frames > MAX_REENTRY_DEPTH) must fail cleanly
        // with `REENTRY_LIMIT` instead of overflowing the OS stack!
        let err = whnf(&env, &mut tc, chain[200])
            .expect_err("deep whnf<->defeq reentry chain must return Err(REENTRY_LIMIT)");
        assert_eq!(err.code, "REENTRY_LIMIT", "err={err:?}");

        // After error unwind, RAII guard must restore reentry_depth so subsequent calls succeed.
        assert_eq!(whnf(&env, &mut tc, chain[5]).unwrap(), t0_c);
    }

    #[test]
    fn issue270_fast_beta_whnf_invalid_expr_ids_no_panic() {
        use crate::types::ExprHot;

        let mut arena = GlobalArena::new();
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let prop = arena.intern_sort(LevelId::ZERO);
        let f_c = arena.intern_const(n_f, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let f_b0 = arena.intern_app(f_c, b0);
        let lam1 = arena.intern_lam(n_x, prop, f_b0, BinderInfo::Default);
        let f_b1_b0 = mk_arena_apps(&mut arena, f_c, &[b1, b0]);
        let lam2_in = arena.intern_lam(n_x, prop, f_b1_b0, BinderInfo::Default);
        let lam2 = arena.intern_lam(n_x, prop, lam2_in, BinderInfo::Default);

        let push_raw = |a: &mut GlobalArena, hot: ExprHot| -> ExprId {
            let id = ExprId(a.expr_hot.len() as u32);
            a.expr_hot.push(hot);
            id
        };

        // Case A: single-arg beta with invalid App.b (`ExprId(999_999)`).
        let bad_app1 = push_raw(
            &mut arena,
            ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 0,
                a: lam1.0,
                b: 999_999,
                c: 0,
            },
        );
        // Case B: multi-arg beta (`instantiate_bvars`) with invalid App.b.
        let app2_first = arena.intern_app(lam2, prop);
        let bad_app2 = push_raw(
            &mut arena,
            ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 0,
                a: app2_first.0,
                b: 999_999,
                c: 0,
            },
        );
        // Case C: `LetE` with invalid `val` (`LetE.b = 999_999`).
        let bad_let_val = push_raw(
            &mut arena,
            ExprHot {
                tag: ExprTag::LetE,
                flags: 0,
                loose_bvar_range: 0,
                a: prop.0,
                b: 999_999,
                c: f_b0.0,
            },
        );
        // Case D: nested invalid `ExprId(999_999)` inside `body` (`f (App(999_999, #0))`).
        let bad_inner = push_raw(
            &mut arena,
            ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 1,
                a: 999_999,
                b: b0.0,
                c: 0,
            },
        );
        let f_bad_inner = push_raw(
            &mut arena,
            ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 1,
                a: f_c.0,
                b: bad_inner.0,
                c: 0,
            },
        );
        let lam_bad_body = arena.intern_lam(n_x, prop, f_bad_inner, BinderInfo::Default);
        let bad_nested_body_app = arena.intern_app(lam_bad_body, prop);
        // Case E: `LetE` with invalid `body` (`LetE.c = 999_999`).
        let bad_let_body = push_raw(
            &mut arena,
            ExprHot {
                tag: ExprTag::LetE,
                flags: 0,
                loose_bvar_range: 0,
                a: prop.0,
                b: prop.0,
                c: 999_999,
            },
        );
        // Case F: trailing invalid arg after peeled lambda (`((fun x => f x) Prop) 999_999`).
        let lam1_prop = arena.intern_app(lam1, prop);
        let bad_trailing_arg = push_raw(
            &mut arena,
            ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 0,
                a: lam1_prop.0,
                b: 999_999,
                c: 0,
            },
        );

        let env = KernelEnv::new(&arena);
        let mut tc = TcState::new(&arena);
        for (label, expr) in [
            ("bad_app1", bad_app1),
            ("bad_app2", bad_app2),
            ("bad_let_val", bad_let_val),
            ("bad_nested_body_app", bad_nested_body_app),
            ("bad_let_body", bad_let_body),
            ("bad_trailing_arg", bad_trailing_arg),
        ] {
            match whnf(&env, &mut tc, expr) {
                Err(err) => assert_eq!(err.code, "INVALID_EXPR", "{label}: err={err:?}"),
                Ok(ok) => panic!("{label}: expected Err(INVALID_EXPR), got Ok({ok:?})"),
            }
        }
    }

    #[test]
    fn issue270_whnf_does_not_publish_session_cache_while_temp_inds_non_empty() {
        use crate::sched::session_cache::{ClosedExprId, MonotonicSessionCache};
        use crate::types::{DeclId, InductiveInfo};

        let mut arena = GlobalArena::new();
        let n_def = arena.intern_name_str(NameId::ANONYMOUS, "myPropDef");
        let n_tmp = arena.intern_name_str(NameId::ANONYMOUS, "TempInd");
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let d_def = arena.push_decl(Decl::Definition {
            name: n_def,
            level_params: Box::new([]),
            ty: type0,
            val: prop,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_def]),
        });
        let def_c = arena.intern_const(n_def, &[]);

        let cache = MonotonicSessionCache::new(&arena, 1024);
        let mut env = KernelEnv::new(&arena);
        env.registered.insert(n_def, d_def);
        env.session_cache = Some(&cache);
        let mut tc = TcState::new(&arena);
        tc.set_decl_context(1, DeclId(1));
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

        assert_eq!(whnf(&env, &mut tc, def_c).unwrap(), prop);
        let ce = ClosedExprId::try_from_arena(&arena, def_c).unwrap();
        assert!(
            cache.get_whnf(ce, DeclId(1)).is_none(),
            "whnf must NOT publish into MonotonicSessionCache while temp_inds is non-empty"
        );
    }

    #[test]
    fn issue270_nat_beq_unfolds_when_bool_unregistered() {
        let mut arena = GlobalArena::new();
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_beq = arena.intern_name_str(n_nat, "beq");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_custom = arena.intern_name_str(NameId::ANONYMOUS, "CustomBool");
        let n_custom_true = arena.intern_name_str(n_custom, "yes");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let nat_c = arena.intern_const(n_nat, &[]);
        let custom_c = arena.intern_const(n_custom, &[]);
        let custom_true_c = arena.intern_const(n_custom_true, &[]);
        let nat_to_custom = arena.intern_forall(n_x, nat_c, custom_c, BinderInfo::Default);
        let nat2_to_custom = arena.intern_forall(n_x, nat_c, nat_to_custom, BinderInfo::Default);
        let beq_in = arena.intern_lam(n_x, nat_c, custom_true_c, BinderInfo::Default);
        let beq_val = arena.intern_lam(n_x, nat_c, beq_in, BinderInfo::Default);
        let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(n_x, nat_c, nat_to_nat, BinderInfo::Default);

        // Intentionally DO NOT declare/register `Bool`, `Bool.true`, or `Bool.false`!
        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: type0, is_unsafe: false },
            Decl::Axiom { name: n_add, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_custom, level_params: Box::new([]), ty: type0, is_unsafe: false },
            Decl::Axiom { name: n_custom_true, level_params: Box::new([]), ty: custom_c, is_unsafe: false },
            Decl::Definition {
                name: n_beq,
                level_params: Box::new([]),
                ty: nat2_to_custom,
                val: beq_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_beq]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let beq_c = tc.pool.mk_const(n_beq, &[]);
        let add_c = tc.pool.mk_const(n_add, &[]);
        let lit1 = tc.pool.mk_nat_u64(1);
        let lit0 = tc.pool.mk_nat_u64(0);
        // 1. Direct literal args (ApplyConst path): must fall back to DeltaUnfold -> CustomBool.yes
        let beq_direct = mk_pool_apps(&mut tc.pool, beq_c, &[lit1, lit1]);
        assert_eq!(
            whnf(&env, &mut tc, beq_direct).unwrap(),
            custom_true_c,
            "Nat.beq with literal args must fall back to DeltaUnfold when Bool is unregistered"
        );
        // 2. Non-literal args reducing to literals (NatBinOp1 -> NatBinOp2 path):
        let add_0_1 = mk_pool_apps(&mut tc.pool, add_c, &[lit0, lit1]);
        let beq_eval = mk_pool_apps(&mut tc.pool, beq_c, &[add_0_1, add_0_1]);
        assert_eq!(
            whnf(&env, &mut tc, beq_eval).unwrap(),
            custom_true_c,
            "Nat.beq via NatBinOp2 must fall back to DeltaUnfold when Bool is unregistered"
        );
    }

    #[test]
    fn issue270_whnf_core_never_writes_whnf_cache() {
        let mut arena = GlobalArena::new();
        let n_box = arena.intern_name_str(NameId::ANONYMOUS, "Box");
        let n_box_mk = arena.intern_name_str(n_box, "mk");
        let n_box_rec = arena.intern_name_str(n_box, "rec");
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "myId");
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let sort_u = arena.intern_sort(lu);
        let box_c = arena.intern_const(n_box, &[]);
        let box_mk_c = arena.intern_const(n_box_mk, &[]);
        let f_c = arena.intern_const(n_f, &[]);
        let b0 = arena.intern_bvar(0);
        let id_ty = arena.intern_forall(n_x, box_c, box_c, BinderInfo::Default);
        let id_val = arena.intern_lam(n_x, box_c, b0, BinderInfo::Default);
        let mot_ty = arena.intern_forall(n_x, box_c, sort_u, BinderInfo::Default);
        // `Box.rec` with 0-field ctor `Box.mk : Box`, rule returns minor (`#0`).
        let rec_rhs = {
            let l1 = arena.intern_lam(n_x, type0, b0, BinderInfo::Default);
            arena.intern_lam(n_x, mot_ty, l1, BinderInfo::Default)
        };

        let decls = vec![
            Decl::Axiom { name: n_box, level_params: Box::new([]), ty: type0, is_unsafe: false },
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_box_mk,
                level_params: Box::new([]),
                ty: box_c,
                indep_ind: n_box,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_box_rec,
                level_params: Box::new([n_u]),
                ty: type0,
                all: Box::new([n_box]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([crate::types::RecursorRule {
                    ctor: n_box_mk,
                    nfields: 0,
                    rhs: rec_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_f, level_params: Box::new([]), ty: id_ty, is_unsafe: false },
            Decl::Definition {
                name: n_id,
                level_params: Box::new([]),
                ty: id_ty,
                val: id_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id]),
            },
        ];

        // `major = myId (myId (... (myId Box.mk)))` (24 nested closed Apps):
        // Under `whnf_core(Box.rec mot (f Box.mk) major)` (`mode == DeltaMode::Off`),
        // `RecursorMajor` temporarily enters `DeltaMode::Full`, inserting 24 closed Apps ->
        // `ConstLazy(Box.mk, EMPTY_SPINE)` into `ws.closed_memo`, and returns non-trivial `f Box.mk`.
        // `eval_and_readback_with_rollback_impl` must NOT harvest into `tc.scratch.whnf_cache`
        // when `mode != DeltaMode::Full`!
        let id_c = arena.intern_const(n_id, &[]);
        let mut major = box_mk_c;
        for _ in 0..24 {
            major = arena.intern_app(id_c, major);
        }
        let rec_c = arena.intern_const(n_box_rec, &[l1]);
        let mot = arena.intern_lam(n_x, box_c, box_c, BinderInfo::Default);
        let f_mk = arena.intern_app(f_c, box_mk_c);
        let root = mk_arena_apps(&mut arena, rec_c, &[mot, f_mk, major]);

        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        assert_eq!(whnf_core(&env, &mut tc, root).unwrap(), f_mk);
        assert!(
            tc.scratch.whnf_cache.is_empty(),
            "whnf_core (DeltaMode::Off) must NEVER write to tc.scratch.whnf_cache, got len={}",
            tc.scratch.whnf_cache.len()
        );
    }

    #[test]
    fn issue270_partial_nat_binop_memoization_in_whnf_core_and_full() {
        let mut arena = GlobalArena::new();
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_rec = arena.intern_name_str(n_nat, "rec");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_h = arena.intern_name_str(NameId::ANONYMOUS, "h");
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let sort_u = arena.intern_sort(lu);
        let nat_c = arena.intern_const(n_nat, &[]);
        let b1 = arena.intern_bvar(1);
        let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(n_x, nat_c, nat_to_nat, BinderInfo::Default);
        let add_in = arena.intern_lam(n_x, nat_c, b1, BinderInfo::Default);
        let add_body = arena.intern_lam(n_x, nat_c, add_in, BinderInfo::Default);
        let mot_ty = arena.intern_forall(n_x, nat_c, sort_u, BinderInfo::Default);
        let rec_rhs_zero = {
            let l2 = arena.intern_lam(n_x, type0, b1, BinderInfo::Default);
            let l1 = arena.intern_lam(n_x, type0, l2, BinderInfo::Default);
            arena.intern_lam(n_x, mot_ty, l1, BinderInfo::Default)
        };
        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: type0, is_unsafe: false },
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_rec,
                level_params: Box::new([n_u]),
                ty: type0,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([crate::types::RecursorRule {
                    ctor: n_zero,
                    nfields: 0,
                    rhs: rec_rhs_zero,
                }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_add,
                level_params: Box::new([]),
                ty: nat2_to_nat,
                val: add_body,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_add]),
            },
            Decl::Axiom { name: n_h, level_params: Box::new([]), ty: type0, is_unsafe: false },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        // 1. In `DeltaMode::Full`, `let f := Nat.add` used first as `f 0 0` (native eval via
        //    pending spine on MemoFVar) and then returned bare as `f` must STILL delta-unfold `f`
        //    to `add_body` (must NOT poison `fvar_memo` with un-unfolded `ConstLazy(Nat.add)`!).
        let add_c = tc.pool.mk_const(n_add, &[]);
        let f_fv = tc.local_ctx.push_let(nat2_to_nat, add_c, BinderInfo::Default);
        let f_e = tc.pool.mk_fvar(f_fv);
        let lit0 = tc.pool.mk_nat_u64(0);
        let f_0_0 = mk_pool_apps(&mut tc.pool, f_e, &[lit0, lit0]);
        let rec_c = tc.pool.mk_const(n_rec, &[l1]);
        let mot = tc.pool.mk_lam(n_x, nat_c, nat2_to_nat, BinderInfo::Default);
        let rec_expr = mk_pool_apps(&mut tc.pool, rec_c, &[mot, f_e, f_e, f_0_0]);
        assert_eq!(
            whnf(&env, &mut tc, rec_expr).unwrap(),
            add_body,
            "bare `f` returned after `f 0 0` must still delta-unfold in DeltaMode::Full"
        );

        // 2. In `DeltaMode::Off`, `MemoFVar` MUST memoize partial `Nat.add 1`!
        let lit1 = tc.pool.mk_nat_u64(1);
        let partial_add = tc.pool.mk_app(add_c, lit1);
        let v0_fv = tc.local_ctx.push_let(nat_to_nat, partial_add, BinderInfo::Default);
        let v0_e = tc.pool.mk_fvar(v0_fv);
        let mut ws = WhnfEvalScratch::new();
        let _ = eval_to_val_inner(&env, &mut tc, DeltaMode::Off, v0_e, false, &mut ws).unwrap();
        assert!(
            ws.fvar_memo.get(&fvar_memo_key(v0_fv, DeltaMode::Off)).is_some(),
            "DeltaMode::Off must memoize partial Nat.add 1 in fvar_memo"
        );
    }

    #[test]
    fn issue270_polymorphic_reduction_loop_bounds_level_buf() {
        let mut arena = GlobalArena::new();
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let n_v = arena.intern_name_str(NameId::ANONYMOUS, "v");
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_rec = arena.intern_name_str(n_nat, "rec");
        let n_step = arena.intern_name_str(NameId::ANONYMOUS, "polyStep");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let sort_u = arena.intern_sort(lu);
        let nat_c = arena.intern_const(n_nat, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let b3 = arena.intern_bvar(3);
        let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
        let step_ty = arena.intern_forall(n_x, sort_u, sort_u, BinderInfo::Default);
        let step_val = arena.intern_lam(n_x, sort_u, b0, BinderInfo::Default);
        let mot_ty = arena.intern_forall(n_x, nat_c, sort_u, BinderInfo::Default);
        let rec_c_u = arena.intern_const(n_rec, &[lu]);
        let rec_rhs_zero = {
            let l2 = arena.intern_lam(n_x, type0, b1, BinderInfo::Default);
            let l1 = arena.intern_lam(n_x, type0, l2, BinderInfo::Default);
            arena.intern_lam(n_x, mot_ty, l1, BinderInfo::Default)
        };
        let ih = mk_arena_apps(&mut arena, rec_c_u, &[b3, b2, b1, b0]);
        let succ_body = mk_arena_apps(&mut arena, b1, &[b0, ih]);
        let rec_rhs_succ = {
            let l3 = arena.intern_lam(n_x, nat_c, succ_body, BinderInfo::Default);
            let l2 = arena.intern_lam(n_x, type0, l3, BinderInfo::Default);
            let l1 = arena.intern_lam(n_x, type0, l2, BinderInfo::Default);
            arena.intern_lam(n_x, mot_ty, l1, BinderInfo::Default)
        };

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: type0, is_unsafe: false },
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_rec,
                level_params: Box::new([n_u]),
                ty: type0,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    crate::types::RecursorRule { ctor: n_zero, nfields: 0, rhs: rec_rhs_zero },
                    crate::types::RecursorRule { ctor: n_succ, nfields: 1, rhs: rec_rhs_succ },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_step,
                level_params: Box::new([n_u, n_v]),
                ty: step_ty,
                val: step_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_step]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let l2 = tc.pool.levels.mk_succ(l1);
        let type1 = tc.pool.mk_sort(l2);
        let prop = tc.pool.mk_sort(LevelId::ZERO);
        let rec_2 = tc.pool.mk_const(n_rec, &[l2]);
        let step_2_1 = tc.pool.mk_const(n_step, &[l2, l1]);
        let mot = tc.pool.mk_lam(n_x, nat_c, type1, BinderInfo::Default);
        let step_ih = tc.pool.mk_app(step_2_1, b0);
        let minor_in = tc.pool.mk_lam(n_x, type1, step_ih, BinderInfo::Default);
        let minor_succ = tc.pool.mk_lam(n_x, nat_c, minor_in, BinderInfo::Default);
        let iters = tc.pool.mk_nat_u64(40_000);
        let root = mk_pool_apps(&mut tc.pool, rec_2, &[mot, prop, minor_succ, iters]);

        let prefix = [LevelId(777), LevelId(888)];
        let _ = push_level_slice(&mut tc.scratch.level_buf, &prefix);
        let prefix_len = tc.scratch.level_buf.len();

        let val = eval_to_val(&env, &mut tc, DeltaMode::Full, root, false).unwrap();
        assert!(matches!(*tc.nbe.get_val(val), NbeVal::Sort(LevelId::ZERO)));
        assert_eq!(&tc.scratch.level_buf[..prefix_len], &prefix);
        assert!(
            tc.scratch.level_buf.len() < 120_000,
            "level_buf grew unboundedly during polymorphic loop: len={}",
            tc.scratch.level_buf.len()
        );
    }

    #[test]
    fn issue270_nat_pow_cap_exceeded_stays_stuck_without_unfold_or_double_eval() {
        let mut arena = GlobalArena::new();
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_pow = arena.intern_name_str(n_nat, "pow");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_sentinel = arena.intern_name_str(NameId::ANONYMOUS, "sentinelNat");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let nat_c = arena.intern_const(n_nat, &[]);
        let sentinel_c = arena.intern_const(n_sentinel, &[]);
        let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
        let nat2_to_nat = arena.intern_forall(n_x, nat_c, nat_to_nat, BinderInfo::Default);
        let pow_in = arena.intern_lam(n_x, nat_c, sentinel_c, BinderInfo::Default);
        let pow_body = arena.intern_lam(n_x, nat_c, pow_in, BinderInfo::Default);

        let decls = vec![
            Decl::Axiom { name: n_nat, level_params: Box::new([]), ty: type0, is_unsafe: false },
            Decl::Axiom { name: n_add, level_params: Box::new([]), ty: nat2_to_nat, is_unsafe: false },
            Decl::Axiom { name: n_sentinel, level_params: Box::new([]), ty: nat_c, is_unsafe: false },
            // Register `Nat.pow` as a `Definition` with sentinel body: if `CapExceeded` ever fell
            // back to `DeltaUnfold`, `whnf` would return `sentinelNat` instead of staying stuck!
            Decl::Definition {
                name: n_pow,
                level_params: Box::new([]),
                ty: nat2_to_nat,
                val: pow_body,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_pow]),
            },
        ];
        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        let pow_c = tc.pool.mk_const(n_pow, &[]);
        let add_c = tc.pool.mk_const(n_add, &[]);
        let lit3 = tc.pool.mk_nat_u64(3);
        let lit1 = tc.pool.mk_nat_u64(1);
        let lit2 = tc.pool.mk_nat_u64(2);
        let exp_over_cap = tc.pool.mk_nat_u64(11_000_000);
        let exp_a = tc.pool.mk_nat_u64(5_000_000);
        let exp_b = tc.pool.mk_nat_u64(6_000_000);

        // 1. Direct literal args (`ApplyConst` path): `3 ^ 11_000_000` exceeds 16M-bit cap.
        //    Must immediately return stuck `Nat.pow 3 11_000_000` without falling through to
        //    `NatBinOp1/NatBinOp2` (no double eval) and without `DeltaUnfold` to `sentinelNat`.
        let pow_direct = mk_pool_apps(&mut tc.pool, pow_c, &[lit3, exp_over_cap]);
        let res_direct = whnf(&env, &mut tc, pow_direct).unwrap();
        assert_eq!(
            res_direct, pow_direct,
            "ApplyConst CapExceeded must stay stuck without delta-unfolding"
        );

        // 2. Non-literal args (`NatBinOp1 -> NatBinOp2` path): `Nat.pow (1 + 2) (5M + 6M)`.
        let base_expr = mk_pool_apps(&mut tc.pool, add_c, &[lit1, lit2]);
        let exp_expr = mk_pool_apps(&mut tc.pool, add_c, &[exp_a, exp_b]);
        let pow_indirect = mk_pool_apps(&mut tc.pool, pow_c, &[base_expr, exp_expr]);
        let res_indirect = whnf(&env, &mut tc, pow_indirect).unwrap();
        assert_eq!(
            res_indirect, pow_direct,
            "NatBinOp2 CapExceeded must stay stuck with reduced args and NOT delta-unfold"
        );
    }

    #[test]
    fn whnf_core_cached_harvests_delta_full_closed_subterms_while_public_whnf_core_stays_isolated() {
        let mut arena = GlobalArena::new();
        let n_box = arena.intern_name_str(NameId::ANONYMOUS, "Box");
        let n_box_mk = arena.intern_name_str(n_box, "mk");
        let n_box_rec = arena.intern_name_str(n_box, "rec");
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "myId");
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let sort_u = arena.intern_sort(lu);
        let box_c = arena.intern_const(n_box, &[]);
        let box_mk_c = arena.intern_const(n_box_mk, &[]);
        let f_c = arena.intern_const(n_f, &[]);
        let b0 = arena.intern_bvar(0);
        let id_ty = arena.intern_forall(n_x, box_c, box_c, BinderInfo::Default);
        let id_val = arena.intern_lam(n_x, box_c, b0, BinderInfo::Default);
        let mot_ty = arena.intern_forall(n_x, box_c, sort_u, BinderInfo::Default);
        let rec_rhs = {
            let l1_lam = arena.intern_lam(n_x, type0, b0, BinderInfo::Default);
            arena.intern_lam(n_x, mot_ty, l1_lam, BinderInfo::Default)
        };

        let decls = vec![
            Decl::Axiom { name: n_box, level_params: Box::new([]), ty: type0, is_unsafe: false },
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_box_mk,
                level_params: Box::new([]),
                ty: box_c,
                indep_ind: n_box,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_box_rec,
                level_params: Box::new([n_u]),
                ty: type0,
                all: Box::new([n_box]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([crate::types::RecursorRule {
                    ctor: n_box_mk,
                    nfields: 0,
                    rhs: rec_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom { name: n_f, level_params: Box::new([]), ty: id_ty, is_unsafe: false },
            Decl::Definition {
                name: n_id,
                level_params: Box::new([]),
                ty: id_ty,
                val: id_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id]),
            },
        ];

        let id_c = arena.intern_const(n_id, &[]);
        let mut major = box_mk_c;
        for _ in 0..32 {
            major = arena.intern_app(id_c, major);
        }
        let rec_c = arena.intern_const(n_box_rec, &[l1]);
        let mot = arena.intern_lam(n_x, box_c, box_c, BinderInfo::Default);
        let f_mk = arena.intern_app(f_c, box_mk_c);
        let root = mk_arena_apps(&mut arena, rec_c, &[mot, f_mk, major]);

        let arena = finalize_arena(arena, decls);
        let (env, mut tc) = setup_env(&arena);

        // 1. Public `whnf_core` stays strictly isolated from `tc.scratch.whnf_cache`.
        assert_eq!(whnf_core(&env, &mut tc, root).unwrap(), f_mk);
        assert!(tc.scratch.whnf_cache.is_empty());

        // 2. Internal `whnf_core_cached` (used by `is_def_eq`) harvests strictly `DeltaMode::Full`
        //    closed subterms from recursor major premises into `tc.scratch.whnf_cache` so
        //    shared-subterm DAGs do not re-evaluate quadratically.
        let mut core_cache = GenMap::with_capacity_pow2(16);
        assert_eq!(whnf_core_cached(&env, &mut tc, root, &mut core_cache).unwrap(), f_mk);
        assert_eq!(
            tc.scratch.whnf_cache.get(&major.0).copied(),
            Some(box_mk_c.0),
            "whnf_core_cached must harvest DeltaMode::Full closed major subterm into whnf_cache"
        );
        // Outer non-delta `root` must NOT pollute `whnf_cache` with a DeltaMode::Off result.
        assert_eq!(tc.scratch.whnf_cache.get(&root.0), None);
    }
}

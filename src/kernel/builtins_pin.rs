//! Canonical Lean 4 built-in primitive verification (`--verify-builtins`, Issue #249).
//!
//! Inspired by `google/anneal`'s `5-pin` defense against poisoned kernel-accelerated primitives:
//! whenever a kernel dispatches native reductions or literal typing by constant name (`Nat`,
//! `Nat.zero`, `Nat.succ`, the 14 `Nat.*` binary operators, `Bool`, `String`, `Char`, `List`,
//! `UInt32`, `Eq`, `Quot`, and type annotations), a forged declaration such as
//! `def Nat.add (_ _ : Nat) : Nat := Nat.zero` or `axiom Nat : Prop` breaks soundness even in an
//! otherwise type-safe environment (`Nat.add 1 1` reduces natively to `2`, whereas `Nat.add x 1`
//! delta-unfolds to `0`, deriving `False` with zero axioms).
//!
//! This module validates every canonical built-in primitive present in a `GlobalArena` (and its
//! required companion primitives) using:
//! 1. Exact declaration-kind, safety, universe-parameter, constructor/recursor-metadata, and
//!    MData-transparent structural type verification.
//! 2. Pure non-native kernel reduction (`env.well_known.nat_* = None`) verifying symbolic Peano
//!    definitional identities and concrete probes for all 14 kernel-accelerated `Nat` operators.

use rustc_hash::FxHashSet;

use crate::arena::intern::GlobalArena;
use crate::kernel::defeq::is_def_eq;
use crate::kernel::expr_pool::ExprStore;
use crate::kernel::inductive::{
    compute_structure_eta_info, level_is_zero_in, ExternalInductiveView, InductiveMetadata,
};
use crate::kernel::level::LevelPool;
use crate::kernel::nat_fast::NatVal;
use crate::kernel::quot::{
    name_matches_str_path, name_to_string, validate_eq_prereq, validate_quot_decl, QuotEnvState,
};
use crate::kernel::whnf::{unwrap_app_spine_into, whnf};
use crate::kernel::{CheckPolicy, KernelEnv, ParallelEnv, TcState};
use crate::types::{
    BinderInfo, Decl, DeclId, DefinitionSafety, ExprId, ExprTag, KernelError, LevelId, LevelNode,
    NameId, QuotKind,
};

/// Canonical list of all Lean 4 built-in primitive names audited under `--verify-builtins`.
///
/// Covers all 39 core kernel-dispatched and type-annotation primitives (`Nat`, `Nat.zero`,
/// `Nat.succ`, 14 `Nat.*` binary operators, `Bool`, `Bool.false`, `Bool.true`, `String`,
/// `String.ofList`, `String.mk`, `List`, `List.nil`, `List.cons`, `Char`, `Char.ofNat`,
/// `UInt32`, `Eq`, `Eq.refl`, `Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind`, `outParam`,
/// `semiOutParam`, `optParam`, `autoParam`) together with Lean 4.25+/4.36 recursor and
/// UTF-8 `String` representation companions (`Nat.rec`, `Bool.rec`, `String.ofByteArray`,
/// `ByteArray`, `ByteArray.IsValidUTF8`).
pub const CANONICAL_BUILTIN_NAMES: &[&str] = &[
    "Nat",
    "Nat.zero",
    "Nat.succ",
    "Nat.rec",
    "Nat.add",
    "Nat.sub",
    "Nat.mul",
    "Nat.pow",
    "Nat.gcd",
    "Nat.mod",
    "Nat.div",
    "Nat.beq",
    "Nat.ble",
    "Nat.land",
    "Nat.lor",
    "Nat.xor",
    "Nat.shiftLeft",
    "Nat.shiftRight",
    "Bool",
    "Bool.false",
    "Bool.true",
    "Bool.rec",
    "String",
    "String.ofByteArray",
    "String.ofList",
    "String.mk",
    "ByteArray",
    "ByteArray.IsValidUTF8",
    "List",
    "List.nil",
    "List.cons",
    "Char",
    "Char.ofNat",
    "UInt32",
    "Eq",
    "Eq.refl",
    "Quot",
    "Quot.mk",
    "Quot.lift",
    "Quot.ind",
    "outParam",
    "semiOutParam",
    "optParam",
    "autoParam",
];

/// Summary report returned by `verify_builtins`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BuiltinsPinReport {
    /// Number of canonical built-in primitives present and verified in the arena.
    pub verified_count: usize,
    /// Dotted names of all verified primitives in canonical order.
    pub verified_names: Vec<&'static str>,
}

const ERR_CODE: &str = "BUILTIN_PIN_VIOLATION";

fn pin_err(msg: impl Into<String>) -> KernelError {
    KernelError::new(ERR_CODE, msg)
}

fn strip_mdata(arena: &GlobalArena, mut e: ExprId) -> ExprId {
    let limit = arena.expr_hot.len().saturating_add(1);
    for _ in 0..limit {
        match arena.expr_hot.get(e.0 as usize) {
            Some(hot) if hot.tag == ExprTag::MData => e = ExprId(hot.a),
            _ => break,
        }
    }
    e
}

fn expect_forall(arena: &GlobalArena, e: ExprId) -> Option<(ExprId, ExprId)> {
    let clean = strip_mdata(arena, e);
    let hot = arena.expr_hot.get(clean.0 as usize)?;
    if hot.tag == ExprTag::ForallE {
        Some((ExprId(hot.a), ExprId(hot.b)))
    } else {
        None
    }
}

fn expect_lam(arena: &GlobalArena, e: ExprId) -> Option<(ExprId, ExprId)> {
    let clean = strip_mdata(arena, e);
    let hot = arena.expr_hot.get(clean.0 as usize)?;
    if hot.tag == ExprTag::Lam {
        Some((ExprId(hot.a), ExprId(hot.b)))
    } else {
        None
    }
}

fn expect_app(arena: &GlobalArena, e: ExprId) -> Option<(ExprId, ExprId)> {
    let clean = strip_mdata(arena, e);
    let hot = arena.expr_hot.get(clean.0 as usize)?;
    if hot.tag == ExprTag::App {
        Some((ExprId(hot.a), ExprId(hot.b)))
    } else {
        None
    }
}

fn is_bvar(arena: &GlobalArena, e: ExprId, idx: u32) -> bool {
    let clean = strip_mdata(arena, e);
    matches!(
        arena.expr_hot.get(clean.0 as usize),
        Some(hot) if hot.tag == ExprTag::BVar && hot.a == idx
    )
}

fn is_const_no_levels(arena: &GlobalArena, e: ExprId, name: NameId) -> bool {
    let clean = strip_mdata(arena, e);
    matches!(
        arena.expr_hot.get(clean.0 as usize),
        Some(hot) if hot.tag == ExprTag::Const && NameId(hot.a) == name && hot.c == 0
    )
}

fn level_is_zero(pool: &mut LevelPool<'_>, l: LevelId) -> bool {
    if (l.0 as usize) >= pool.len() {
        return false;
    }
    let s = pool.simplify(l);
    pool.is_zero(s)
}

fn level_is_one(pool: &mut LevelPool<'_>, l: LevelId) -> bool {
    if (l.0 as usize) >= pool.len() {
        return false;
    }
    let s = pool.simplify(l);
    let (base, off) = pool.to_offset(s);
    off == 1 && pool.is_zero(base)
}

fn level_is_param(pool: &mut LevelPool<'_>, l: LevelId, param: NameId) -> bool {
    if (l.0 as usize) >= pool.len() {
        return false;
    }
    let s = pool.simplify(l);
    let (base, off) = pool.to_offset(s);
    off == 0 && matches!(pool.get(base), LevelNode::Param(p) if p == param)
}

fn level_is_param_succ(pool: &mut LevelPool<'_>, l: LevelId, param: NameId) -> bool {
    if (l.0 as usize) >= pool.len() {
        return false;
    }
    let s = pool.simplify(l);
    let (base, off) = pool.to_offset(s);
    off == 1 && matches!(pool.get(base), LevelNode::Param(p) if p == param)
}

fn is_sort_zero(arena: &GlobalArena, pool: &mut LevelPool<'_>, e: ExprId) -> bool {
    let clean = strip_mdata(arena, e);
    matches!(
        arena.expr_hot.get(clean.0 as usize),
        Some(hot) if hot.tag == ExprTag::Sort && level_is_zero(pool, LevelId(hot.a))
    )
}

fn is_sort_one(arena: &GlobalArena, pool: &mut LevelPool<'_>, e: ExprId) -> bool {
    let clean = strip_mdata(arena, e);
    matches!(
        arena.expr_hot.get(clean.0 as usize),
        Some(hot) if hot.tag == ExprTag::Sort && level_is_one(pool, LevelId(hot.a))
    )
}

fn is_sort_param(arena: &GlobalArena, pool: &mut LevelPool<'_>, e: ExprId, param: NameId) -> bool {
    let clean = strip_mdata(arena, e);
    matches!(
        arena.expr_hot.get(clean.0 as usize),
        Some(hot) if hot.tag == ExprTag::Sort && level_is_param(pool, LevelId(hot.a), param)
    )
}

fn is_sort_type_param(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    e: ExprId,
    param: NameId,
) -> bool {
    let clean = strip_mdata(arena, e);
    matches!(
        arena.expr_hot.get(clean.0 as usize),
        Some(hot) if hot.tag == ExprTag::Sort && level_is_param_succ(pool, LevelId(hot.a), param)
    )
}

fn is_const_with_param(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    e: ExprId,
    name: NameId,
    param: NameId,
) -> bool {
    let clean = strip_mdata(arena, e);
    let Some(hot) = arena.expr_hot.get(clean.0 as usize) else {
        return false;
    };
    if hot.tag != ExprTag::Const || NameId(hot.a) != name || hot.c != 1 {
        return false;
    }
    let start = hot.b as usize;
    arena
        .cold_levels
        .get(start)
        .copied()
        .is_some_and(|lvl| level_is_param(pool, lvl, param))
}

fn is_const_with_zero(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    e: ExprId,
    name: NameId,
) -> bool {
    let clean = strip_mdata(arena, e);
    let Some(hot) = arena.expr_hot.get(clean.0 as usize) else {
        return false;
    };
    if hot.tag != ExprTag::Const || NameId(hot.a) != name || hot.c != 1 {
        return false;
    }
    let start = hot.b as usize;
    arena
        .cold_levels
        .get(start)
        .copied()
        .is_some_and(|lvl| level_is_zero(pool, lvl))
}

fn is_arrow2_const(
    arena: &GlobalArena,
    e: ExprId,
    dom0: NameId,
    dom1: NameId,
    ret: NameId,
) -> bool {
    let Some((d0, r1)) = expect_forall(arena, e) else {
        return false;
    };
    let Some((d1, r2)) = expect_forall(arena, r1) else {
        return false;
    };
    is_const_no_levels(arena, d0, dom0)
        && is_const_no_levels(arena, d1, dom1)
        && is_const_no_levels(arena, r2, ret)
}

fn is_arrow1_const(arena: &GlobalArena, e: ExprId, dom0: NameId, ret: NameId) -> bool {
    let Some((d0, r1)) = expect_forall(arena, e) else {
        return false;
    };
    is_const_no_levels(arena, d0, dom0) && is_const_no_levels(arena, r1, ret)
}

fn is_list_char(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    e: ExprId,
    list_n: NameId,
    char_n: NameId,
) -> bool {
    let Some((f, arg)) = expect_app(arena, e) else {
        return false;
    };
    is_const_with_zero(arena, pool, f, list_n) && is_const_no_levels(arena, arg, char_n)
}

/// Look up the single active declaration for `path`, rejecting duplicate declarations under the
/// same pinned built-in name so no shadowing entry can bypass verification.
fn find_unique_decl<'a>(
    arena: &'a GlobalArena,
    path: &[&str],
) -> Result<Option<(NameId, DeclId, &'a Decl)>, KernelError> {
    let Some(nid) = arena.lookup_name_path(path) else {
        return Ok(None);
    };
    let mut found: Option<(DeclId, &'a Decl)> = None;
    for (idx, decl) in arena.decls.iter().enumerate() {
        if decl.name() == nid {
            if found.is_some() {
                return Err(pin_err(format!(
                    "duplicate declaration for pinned built-in `{}`",
                    name_to_string(arena, nid)
                )));
            }
            found = Some((DeclId(idx as u32), decl));
        }
    }
    Ok(found.map(|(did, d)| (nid, did, d)))
}

fn require_decl<'a>(
    arena: &'a GlobalArena,
    path: &[&str],
    requester: &str,
) -> Result<(NameId, DeclId, &'a Decl), KernelError> {
    find_unique_decl(arena, path)?.ok_or_else(|| {
        pin_err(format!(
            "`{requester}` requires pinned built-in `{}` to be declared",
            path.join(".")
        ))
    })
}

fn check_nat_family(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    nat_verified: &mut bool,
) -> Result<Option<(NameId, NameId, NameId)>, KernelError> {
    let nat_decl = find_unique_decl(arena, &["Nat"])?;
    let zero_decl = find_unique_decl(arena, &["Nat", "zero"])?;
    let succ_decl = find_unique_decl(arena, &["Nat", "succ"])?;
    let rec_decl = find_unique_decl(arena, &["Nat", "rec"])?;

    if nat_decl.is_none() && zero_decl.is_none() && succ_decl.is_none() && rec_decl.is_none() {
        return Ok(None);
    }

    let (nat_n, _, nat_d) = require_decl(arena, &["Nat"], "Nat family")?;
    let (zero_n, _, zero_d) = require_decl(arena, &["Nat", "zero"], "Nat")?;
    let (succ_n, _, succ_d) = require_decl(arena, &["Nat", "succ"], "Nat")?;

    let Decl::Inductive(ind) = nat_d else {
        return Err(pin_err(
            "`Nat` must be an inductive type (`inductive Nat : Type 0`)",
        ));
    };
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 0
        || ind.num_indices != 0
        || ind.num_nested != 0
        || !ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [nat_n]
        || ind.ctors.as_ref() != [zero_n, succ_n]
        || !is_sort_one(arena, pool, ind.ty)
    {
        return Err(pin_err(
            "`Nat` must match `inductive Nat : Type 0 | zero | succ : Nat -> Nat`",
        ));
    }

    let Decl::Constructor(c_zero) = zero_d else {
        return Err(pin_err("`Nat.zero` must be a constructor of `Nat`"));
    };
    if c_zero.is_unsafe
        || c_zero.indep_ind != nat_n
        || !c_zero.level_params.is_empty()
        || c_zero.num_params != 0
        || c_zero.num_fields != 0
        || c_zero.cidx != 0
        || !is_const_no_levels(arena, c_zero.ty, nat_n)
    {
        return Err(pin_err(
            "`Nat.zero` must have canonical signature `Nat.zero : Nat`",
        ));
    }

    let Decl::Constructor(c_succ) = succ_d else {
        return Err(pin_err("`Nat.succ` must be a constructor of `Nat`"));
    };
    if c_succ.is_unsafe
        || c_succ.indep_ind != nat_n
        || !c_succ.level_params.is_empty()
        || c_succ.num_params != 0
        || c_succ.num_fields != 1
        || c_succ.cidx != 1
        || !is_arrow1_const(arena, c_succ.ty, nat_n, nat_n)
    {
        return Err(pin_err(
            "`Nat.succ` must have canonical signature `Nat.succ : Nat -> Nat`",
        ));
    }

    if let Some((_, _, rec_d)) = rec_decl {
        validate_nat_rec(arena, pool, rec_d, nat_n, zero_n, succ_n)?;
    }

    *nat_verified = true;
    Ok(Some((nat_n, zero_n, succ_n)))
}

fn validate_nat_rec(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    decl: &Decl,
    nat_n: NameId,
    zero_n: NameId,
    succ_n: NameId,
) -> Result<(), KernelError> {
    let Decl::Recursor(r) = decl else {
        return Err(pin_err("`Nat.rec` must be a recursor for `Nat`"));
    };
    if r.is_unsafe
        || r.level_params.len() != 1
        || r.all.as_ref() != [nat_n]
        || r.num_params != 0
        || r.num_indices != 0
        || r.num_motives != 1
        || r.num_minors != 2
        || r.k
        || r.rules.len() != 2
        || r.rules[0].ctor != zero_n
        || r.rules[0].nfields != 0
        || r.rules[1].ctor != succ_n
        || r.rules[1].nfields != 1
    {
        return Err(pin_err(
            "`Nat.rec` recursor metadata does not match canonical `Nat.rec`",
        ));
    }
    let u = r.level_params[0];
    // `∀ (m : Nat -> Sort u), m Nat.zero -> (∀ (n : Nat), m n -> m (Nat.succ n)) -> ∀ (t : Nat), m t`
    let ty_ok = (|| {
        let (mot_ty, r1) = expect_forall(arena, r.ty)?;
        let (mot_dom, mot_ret) = expect_forall(arena, mot_ty)?;
        if !is_const_no_levels(arena, mot_dom, nat_n) || !is_sort_param(arena, pool, mot_ret, u) {
            return None;
        }
        let (m_zero, r2) = expect_forall(arena, r1)?;
        let (mz_f, mz_a) = expect_app(arena, m_zero)?;
        if !is_bvar(arena, mz_f, 0) || !is_const_no_levels(arena, mz_a, zero_n) {
            return None;
        }
        let (m_succ, r3) = expect_forall(arena, r2)?;
        let (ms_n, ms_r1) = expect_forall(arena, m_succ)?;
        if !is_const_no_levels(arena, ms_n, nat_n) {
            return None;
        }
        let (ms_ih, ms_ret) = expect_forall(arena, ms_r1)?;
        let (ih_f, ih_a) = expect_app(arena, ms_ih)?;
        if !is_bvar(arena, ih_f, 2) || !is_bvar(arena, ih_a, 0) {
            return None;
        }
        let (ret_f, ret_a) = expect_app(arena, ms_ret)?;
        let (succ_f, succ_a) = expect_app(arena, ret_a)?;
        if !is_bvar(arena, ret_f, 3)
            || !is_const_no_levels(arena, succ_f, succ_n)
            || !is_bvar(arena, succ_a, 1)
        {
            return None;
        }
        let (t_dom, final_ret) = expect_forall(arena, r3)?;
        if !is_const_no_levels(arena, t_dom, nat_n) {
            return None;
        }
        let (fr_f, fr_a) = expect_app(arena, final_ret)?;
        if !is_bvar(arena, fr_f, 3) || !is_bvar(arena, fr_a, 0) {
            return None;
        }
        Some(())
    })()
    .is_some();
    if !ty_ok {
        return Err(pin_err(
            "`Nat.rec` type does not match canonical eliminator signature",
        ));
    }
    Ok(())
}

fn check_bool_family(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
) -> Result<Option<(NameId, NameId, NameId)>, KernelError> {
    let bool_decl = find_unique_decl(arena, &["Bool"])?;
    let false_decl = find_unique_decl(arena, &["Bool", "false"])?;
    let true_decl = find_unique_decl(arena, &["Bool", "true"])?;
    let rec_decl = find_unique_decl(arena, &["Bool", "rec"])?;

    if bool_decl.is_none() && false_decl.is_none() && true_decl.is_none() && rec_decl.is_none() {
        return Ok(None);
    }

    let (bool_n, _, bool_d) = require_decl(arena, &["Bool"], "Bool family")?;
    let (false_n, _, false_d) = require_decl(arena, &["Bool", "false"], "Bool")?;
    let (true_n, _, true_d) = require_decl(arena, &["Bool", "true"], "Bool")?;

    let Decl::Inductive(ind) = bool_d else {
        return Err(pin_err(
            "`Bool` must be an inductive type (`inductive Bool : Type 0`)",
        ));
    };
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 0
        || ind.num_indices != 0
        || ind.num_nested != 0
        || ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [bool_n]
        || ind.ctors.as_ref() != [false_n, true_n]
        || !is_sort_one(arena, pool, ind.ty)
    {
        return Err(pin_err(
            "`Bool` must match `inductive Bool : Type 0 | false | true`",
        ));
    }

    for (expected_name, decl, expected_cidx, label) in [
        (false_n, false_d, 0u32, "Bool.false"),
        (true_n, true_d, 1u32, "Bool.true"),
    ] {
        let Decl::Constructor(c) = decl else {
            return Err(pin_err(format!(
                "`{label}` must be a constructor of `Bool`"
            )));
        };
        if c.is_unsafe
            || c.name != expected_name
            || c.indep_ind != bool_n
            || !c.level_params.is_empty()
            || c.num_params != 0
            || c.num_fields != 0
            || c.cidx != expected_cidx
            || !is_const_no_levels(arena, c.ty, bool_n)
        {
            return Err(pin_err(format!(
                "`{label}` does not match canonical constructor signature `{label} : Bool` (cidx={expected_cidx})"
            )));
        }
    }

    if let Some((_, _, rec_d)) = rec_decl {
        validate_bool_rec(arena, pool, rec_d, bool_n, false_n, true_n)?;
    }

    Ok(Some((bool_n, false_n, true_n)))
}

fn validate_bool_rec(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    decl: &Decl,
    bool_n: NameId,
    false_n: NameId,
    true_n: NameId,
) -> Result<(), KernelError> {
    let Decl::Recursor(r) = decl else {
        return Err(pin_err("`Bool.rec` must be a recursor for `Bool`"));
    };
    if r.is_unsafe
        || r.level_params.len() != 1
        || r.all.as_ref() != [bool_n]
        || r.num_params != 0
        || r.num_indices != 0
        || r.num_motives != 1
        || r.num_minors != 2
        || r.k
        || r.rules.len() != 2
        || r.rules[0].ctor != false_n
        || r.rules[0].nfields != 0
        || r.rules[1].ctor != true_n
        || r.rules[1].nfields != 0
    {
        return Err(pin_err(
            "`Bool.rec` recursor metadata does not match canonical `Bool.rec`",
        ));
    }
    let u = r.level_params[0];
    let ty_ok = (|| {
        let (mot_ty, r1) = expect_forall(arena, r.ty)?;
        let (mot_dom, mot_ret) = expect_forall(arena, mot_ty)?;
        if !is_const_no_levels(arena, mot_dom, bool_n) || !is_sort_param(arena, pool, mot_ret, u) {
            return None;
        }
        let (m_false, r2) = expect_forall(arena, r1)?;
        let (mf_f, mf_a) = expect_app(arena, m_false)?;
        if !is_bvar(arena, mf_f, 0) || !is_const_no_levels(arena, mf_a, false_n) {
            return None;
        }
        let (m_true, r3) = expect_forall(arena, r2)?;
        let (mt_f, mt_a) = expect_app(arena, m_true)?;
        if !is_bvar(arena, mt_f, 1) || !is_const_no_levels(arena, mt_a, true_n) {
            return None;
        }
        let (t_dom, final_ret) = expect_forall(arena, r3)?;
        if !is_const_no_levels(arena, t_dom, bool_n) {
            return None;
        }
        let (fr_f, fr_a) = expect_app(arena, final_ret)?;
        if !is_bvar(arena, fr_f, 3) || !is_bvar(arena, fr_a, 0) {
            return None;
        }
        Some(())
    })()
    .is_some();
    if !ty_ok {
        return Err(pin_err(
            "`Bool.rec` type does not match canonical eliminator signature",
        ));
    }
    Ok(())
}

fn check_list_family(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
) -> Result<Option<(NameId, NameId, NameId)>, KernelError> {
    let list_decl = find_unique_decl(arena, &["List"])?;
    let nil_decl = find_unique_decl(arena, &["List", "nil"])?;
    let cons_decl = find_unique_decl(arena, &["List", "cons"])?;

    if list_decl.is_none() && nil_decl.is_none() && cons_decl.is_none() {
        return Ok(None);
    }

    let (list_n, _, list_d) = require_decl(arena, &["List"], "List family")?;
    let (nil_n, _, nil_d) = require_decl(arena, &["List", "nil"], "List")?;
    let (cons_n, _, cons_d) = require_decl(arena, &["List", "cons"], "List")?;

    let Decl::Inductive(ind) = list_d else {
        return Err(pin_err(
            "`List` must be an inductive type (`inductive List.{u} (α : Type u) : Type u`)",
        ));
    };
    if ind.is_unsafe
        || ind.level_params.len() != 1
        || ind.num_params != 1
        || ind.num_indices != 0
        || ind.num_nested != 0
        || !ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [list_n]
        || ind.ctors.as_ref() != [nil_n, cons_n]
    {
        return Err(pin_err(
            "`List` inductive metadata does not match canonical `List`",
        ));
    }
    let u = ind.level_params[0];
    let list_ty_ok = expect_forall(arena, ind.ty).is_some_and(|(d, r)| {
        is_sort_type_param(arena, pool, d, u) && is_sort_type_param(arena, pool, r, u)
    });
    if !list_ty_ok {
        return Err(pin_err("`List` must have type `Type u -> Type u`"));
    }

    let Decl::Constructor(c_nil) = nil_d else {
        return Err(pin_err("`List.nil` must be a constructor of `List`"));
    };
    if c_nil.is_unsafe
        || c_nil.indep_ind != list_n
        || c_nil.level_params.len() != 1
        || c_nil.num_params != 1
        || c_nil.num_fields != 0
        || c_nil.cidx != 0
    {
        return Err(pin_err(
            "`List.nil` metadata does not match canonical `List.nil`",
        ));
    }
    let u_nil = c_nil.level_params[0];
    let nil_ty_ok = expect_forall(arena, c_nil.ty).is_some_and(|(dom, ret)| {
        is_sort_type_param(arena, pool, dom, u_nil)
            && expect_app(arena, ret).is_some_and(|(f, a)| {
                is_const_with_param(arena, pool, f, list_n, u_nil) && is_bvar(arena, a, 0)
            })
    });
    if !nil_ty_ok {
        return Err(pin_err(
            "`List.nil` must have signature `{α : Type u} -> List.{u} α`",
        ));
    }

    let Decl::Constructor(c_cons) = cons_d else {
        return Err(pin_err("`List.cons` must be a constructor of `List`"));
    };
    if c_cons.is_unsafe
        || c_cons.indep_ind != list_n
        || c_cons.level_params.len() != 1
        || c_cons.num_params != 1
        || c_cons.num_fields != 2
        || c_cons.cidx != 1
    {
        return Err(pin_err(
            "`List.cons` metadata does not match canonical `List.cons`",
        ));
    }
    let u_cons = c_cons.level_params[0];
    let cons_ty_ok = (|| {
        let (d_alpha, r1) = expect_forall(arena, c_cons.ty)?;
        if !is_sort_type_param(arena, pool, d_alpha, u_cons) {
            return None;
        }
        let (d_head, r2) = expect_forall(arena, r1)?;
        if !is_bvar(arena, d_head, 0) {
            return None;
        }
        let (d_tail, ret) = expect_forall(arena, r2)?;
        let (tf, ta) = expect_app(arena, d_tail)?;
        if !is_const_with_param(arena, pool, tf, list_n, u_cons) || !is_bvar(arena, ta, 1) {
            return None;
        }
        let (rf, ra) = expect_app(arena, ret)?;
        if !is_const_with_param(arena, pool, rf, list_n, u_cons) || !is_bvar(arena, ra, 2) {
            return None;
        }
        Some(())
    })()
    .is_some();
    if !cons_ty_ok {
        return Err(pin_err(
            "`List.cons` must have signature `{α : Type u} -> α -> List.{u} α -> List.{u} α`",
        ));
    }

    Ok(Some((list_n, nil_n, cons_n)))
}

fn check_uint32(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
) -> Result<Option<NameId>, KernelError> {
    let Some((u32_n, _, decl)) = find_unique_decl(arena, &["UInt32"])? else {
        return Ok(None);
    };
    let Decl::Inductive(ind) = decl else {
        return Err(pin_err(
            "`UInt32` must be an inductive structure (`UInt32 : Type 0`)",
        ));
    };
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 0
        || ind.num_indices != 0
        || ind.num_nested != 0
        || ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [u32_n]
        || ind.ctors.len() != 1
        || !is_sort_one(arena, pool, ind.ty)
    {
        return Err(pin_err(
            "`UInt32` metadata or type does not match canonical `UInt32 : Type 0`",
        ));
    }
    let ctor_n = ind.ctors[0];
    if !name_matches_str_path(arena, ctor_n, &["UInt32", "ofBitVec"])
        && !name_matches_str_path(arena, ctor_n, &["UInt32", "mk"])
    {
        return Err(pin_err(format!(
            "`UInt32` constructor must be `UInt32.ofBitVec` or `UInt32.mk`, got `{}`",
            name_to_string(arena, ctor_n)
        )));
    }
    let Some(ctor_did) = arena.get_decl_id(ctor_n) else {
        return Err(pin_err("`UInt32` constructor declaration missing"));
    };
    let Decl::Constructor(c) = arena.get_decl(ctor_did) else {
        return Err(pin_err("`UInt32` constructor is not a `Decl::Constructor`"));
    };
    if c.is_unsafe
        || c.indep_ind != u32_n
        || !c.level_params.is_empty()
        || c.num_params != 0
        || c.num_fields != 1
        || c.cidx != 0
    {
        return Err(pin_err(
            "`UInt32` constructor metadata does not match canonical structure",
        ));
    }
    Ok(Some(u32_n))
}

fn check_char_family(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    nat_n: Option<NameId>,
    u32_n: Option<NameId>,
) -> Result<Option<NameId>, KernelError> {
    let char_decl = find_unique_decl(arena, &["Char"])?;
    let of_nat_decl = find_unique_decl(arena, &["Char", "ofNat"])?;
    if char_decl.is_none() && of_nat_decl.is_none() {
        return Ok(None);
    }

    let (char_n, _, char_d) = require_decl(arena, &["Char"], "Char family")?;
    let Decl::Inductive(ind) = char_d else {
        return Err(pin_err(
            "`Char` must be an inductive structure (`Char : Type 0`)",
        ));
    };
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 0
        || ind.num_indices != 0
        || ind.num_nested != 0
        || ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [char_n]
        || ind.ctors.len() != 1
        || !is_sort_one(arena, pool, ind.ty)
    {
        return Err(pin_err(
            "`Char` must match `structure Char : Type 0` with single constructor `Char.mk`",
        ));
    }
    let ctor_n = ind.ctors[0];
    if !name_matches_str_path(arena, ctor_n, &["Char", "mk"]) {
        return Err(pin_err(format!(
            "`Char` constructor must be `Char.mk`, got `{}`",
            name_to_string(arena, ctor_n)
        )));
    }
    let Some(ctor_did) = arena.get_decl_id(ctor_n) else {
        return Err(pin_err("`Char.mk` declaration missing"));
    };
    let Decl::Constructor(c) = arena.get_decl(ctor_did) else {
        return Err(pin_err("`Char.mk` must be a `Decl::Constructor`"));
    };
    if c.is_unsafe
        || c.indep_ind != char_n
        || !c.level_params.is_empty()
        || c.num_params != 0
        || c.num_fields != 2
        || c.cidx != 0
    {
        return Err(pin_err(
            "`Char.mk` metadata does not match canonical 2-field `Char` structure",
        ));
    }
    let Some(u32_id) = u32_n else {
        return Err(pin_err("`Char` requires pinned built-in `UInt32`"));
    };
    let ctor_ty_ok = (|| {
        let (d0, r1) = expect_forall(arena, c.ty)?;
        let (_d1, ret) = expect_forall(arena, r1)?;
        if !is_const_no_levels(arena, d0, u32_id) || !is_const_no_levels(arena, ret, char_n) {
            return None;
        }
        Some(())
    })()
    .is_some();
    if !ctor_ty_ok {
        return Err(pin_err(
            "`Char.mk` must have signature `(val : UInt32) -> (valid : _) -> Char`",
        ));
    }

    if let Some((_, _, of_nat_d)) = of_nat_decl {
        let Some(nat_id) = nat_n else {
            return Err(pin_err("`Char.ofNat` requires pinned built-in `Nat`"));
        };
        let Decl::Definition {
            level_params,
            ty,
            safety,
            ..
        } = of_nat_d
        else {
            return Err(pin_err(
                "`Char.ofNat` must be a safe definition `Nat -> Char`",
            ));
        };
        if *safety != DefinitionSafety::Safe
            || !level_params.is_empty()
            || !is_arrow1_const(arena, *ty, nat_id, char_n)
        {
            return Err(pin_err(
                "`Char.ofNat` must be a safe definition with signature `Nat -> Char` and no level params",
            ));
        }
    }

    Ok(Some(char_n))
}

fn check_byte_array_family(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
) -> Result<(Option<NameId>, Option<NameId>), KernelError> {
    let ba_decl = find_unique_decl(arena, &["ByteArray"])?;
    let utf8_decl = find_unique_decl(arena, &["ByteArray", "IsValidUTF8"])?;
    if ba_decl.is_none() && utf8_decl.is_none() {
        return Ok((None, None));
    }

    let (ba_n, _, ba_d) = require_decl(arena, &["ByteArray"], "ByteArray family")?;
    let Decl::Inductive(ind) = ba_d else {
        return Err(pin_err(
            "`ByteArray` must be an inductive structure (`ByteArray : Type 0`)",
        ));
    };
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 0
        || ind.num_indices != 0
        || ind.num_nested != 0
        || ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [ba_n]
        || ind.ctors.len() != 1
        || !is_sort_one(arena, pool, ind.ty)
        || !name_matches_str_path(arena, ind.ctors[0], &["ByteArray", "mk"])
    {
        return Err(pin_err(
            "`ByteArray` does not match canonical `structure ByteArray : Type 0`",
        ));
    }

    let utf8_n = if let Some((un, _, ud)) = utf8_decl {
        let Decl::Inductive(uind) = ud else {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8` must be an inductive predicate",
            ));
        };
        let ty_ok = expect_forall(arena, uind.ty).is_some_and(|(d, r)| {
            is_const_no_levels(arena, d, ba_n) && is_sort_zero(arena, pool, r)
        });
        if uind.is_unsafe
            || !uind.level_params.is_empty()
            || uind.num_params != 1
            || uind.num_indices != 0
            || uind.num_nested != 0
            || uind.all.as_ref() != [un]
            || uind.ctors.len() != 1
            || !ty_ok
        {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8` does not match canonical `inductive ByteArray.IsValidUTF8 (b : ByteArray) : Prop`",
            ));
        }
        Some(un)
    } else {
        None
    };

    Ok((Some(ba_n), utf8_n))
}

fn check_string_family(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    list_n: Option<NameId>,
    char_n: Option<NameId>,
    ba_n: Option<NameId>,
    utf8_n: Option<NameId>,
) -> Result<(), KernelError> {
    let str_decl = find_unique_decl(arena, &["String"])?;
    let oba_decl = find_unique_decl(arena, &["String", "ofByteArray"])?;
    let of_list_decl = find_unique_decl(arena, &["String", "ofList"])?;
    let mk_decl = find_unique_decl(arena, &["String", "mk"])?;

    if str_decl.is_none() && oba_decl.is_none() && of_list_decl.is_none() && mk_decl.is_none() {
        return Ok(());
    }

    let (str_n, _, str_d) = require_decl(arena, &["String"], "String family")?;
    let Decl::Inductive(ind) = str_d else {
        return Err(pin_err(
            "`String` must be an inductive type (`String : Type 0`)",
        ));
    };
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 0
        || ind.num_indices != 0
        || ind.num_nested != 0
        || ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [str_n]
        || ind.ctors.len() != 1
        || !is_sort_one(arena, pool, ind.ty)
    {
        return Err(pin_err(
            "`String` must match canonical `structure String : Type 0` with 1 constructor",
        ));
    }

    let ctor_n = ind.ctors[0];
    let Some(ctor_did) = arena.get_decl_id(ctor_n) else {
        return Err(pin_err("`String` constructor declaration missing"));
    };
    let Decl::Constructor(ctor) = arena.get_decl(ctor_did) else {
        return Err(pin_err(
            "`String` constructor must be a `Decl::Constructor`",
        ));
    };
    if ctor.is_unsafe
        || ctor.indep_ind != str_n
        || !ctor.level_params.is_empty()
        || ctor.num_params != 0
        || ctor.cidx != 0
    {
        return Err(pin_err("`String` constructor metadata is invalid"));
    }

    let ctor_ok = if name_matches_str_path(arena, ctor_n, &["String", "ofByteArray"])
        && ctor.num_fields == 2
    {
        let (Some(ba_id), Some(utf8_id)) = (ba_n, utf8_n) else {
            return Err(pin_err(
                "`String.ofByteArray` requires pinned built-ins `ByteArray` and `ByteArray.IsValidUTF8`",
            ));
        };
        (|| {
            let (d0, r1) = expect_forall(arena, ctor.ty)?;
            if !is_const_no_levels(arena, d0, ba_id) {
                return None;
            }
            let (d1, ret) = expect_forall(arena, r1)?;
            let (pred, arg) = expect_app(arena, d1)?;
            if !is_const_no_levels(arena, pred, utf8_id)
                || !is_bvar(arena, arg, 0)
                || !is_const_no_levels(arena, ret, str_n)
            {
                return None;
            }
            Some(())
        })()
        .is_some()
    } else if (name_matches_str_path(arena, ctor_n, &["String", "mk"])
        || name_matches_str_path(arena, ctor_n, &["String", "ofList"]))
        && ctor.num_fields == 1
    {
        let (Some(l_id), Some(c_id)) = (list_n, char_n) else {
            return Err(pin_err(
                "`String.mk`/`String.ofList` constructor requires pinned built-ins `List` and `Char`",
            ));
        };
        expect_forall(arena, ctor.ty).is_some_and(|(dom, ret)| {
            is_list_char(arena, pool, dom, l_id, c_id) && is_const_no_levels(arena, ret, str_n)
        })
    } else {
        false
    };
    if !ctor_ok {
        return Err(pin_err(
            "`String` constructor does not match canonical `String.ofByteArray` or `String.mk : List Char -> String`",
        ));
    }

    // Validate `String.ofByteArray` if present standalone.
    if let Some((oba_n, _, _)) = oba_decl {
        if oba_n != ctor_n {
            return Err(pin_err(
                "`String.ofByteArray` must be the constructor of `String`",
            ));
        }
    }

    // Validate `String.ofList` and `String.mk` when present (either constructor or safe definition).
    for (label, maybe_decl) in [("String.ofList", of_list_decl), ("String.mk", mk_decl)] {
        if let Some((dn, _, decl)) = maybe_decl {
            if dn == ctor_n {
                continue;
            }
            let (Some(l_id), Some(c_id)) = (list_n, char_n) else {
                return Err(pin_err(format!(
                    "`{label}` requires pinned built-ins `List` and `Char`"
                )));
            };
            let Decl::Definition {
                level_params,
                ty,
                safety,
                ..
            } = decl
            else {
                return Err(pin_err(format!(
                    "`{label}` must be a safe definition or constructor of `String`"
                )));
            };
            let ty_ok = expect_forall(arena, *ty).is_some_and(|(dom, ret)| {
                is_list_char(arena, pool, dom, l_id, c_id) && is_const_no_levels(arena, ret, str_n)
            });
            if *safety != DefinitionSafety::Safe || !level_params.is_empty() || !ty_ok {
                return Err(pin_err(format!(
                    "`{label}` must have canonical signature `List.{{0}} Char -> String` with no level params"
                )));
            }
        }
    }

    Ok(())
}

fn check_eq_and_quot_family(arena: &GlobalArena) -> Result<(), KernelError> {
    let eq_decl = find_unique_decl(arena, &["Eq"])?;
    let eq_refl_decl = find_unique_decl(arena, &["Eq", "refl"])?;
    let q_type = find_unique_decl(arena, &["Quot"])?;
    let q_ctor = find_unique_decl(arena, &["Quot", "mk"])?;
    let q_lift = find_unique_decl(arena, &["Quot", "lift"])?;
    let q_ind = find_unique_decl(arena, &["Quot", "ind"])?;

    let has_any_quot = q_type.is_some() || q_ctor.is_some() || q_lift.is_some() || q_ind.is_some();
    if eq_decl.is_none() && eq_refl_decl.is_none() && !has_any_quot {
        return Ok(());
    }

    let (eq_n, _, eq_d) = require_decl(arena, &["Eq"], "Eq/Quot family")?;
    let Decl::Inductive(eq_ind) = eq_d else {
        return Err(pin_err("`Eq` must be an inductive type"));
    };
    validate_eq_prereq(arena, eq_ind)
        .map_err(|e| pin_err(format!("`Eq` failed pin check: {e}")))?;

    if !has_any_quot {
        return Ok(());
    }

    let mut qstate = QuotEnvState {
        eq_name: Some(eq_n),
        ..Default::default()
    };
    for (expected_kind, label, slot) in [
        (QuotKind::Type, "Quot", q_type),
        (QuotKind::Ctor, "Quot.mk", q_ctor),
        (QuotKind::Lift, "Quot.lift", q_lift),
        (QuotKind::Ind, "Quot.ind", q_ind),
    ] {
        let Some((name, _, decl)) = slot else {
            continue;
        };
        let Decl::Quot {
            level_params,
            ty,
            kind,
            ..
        } = decl
        else {
            return Err(pin_err(format!(
                "`{label}` must be a `Decl::Quot` ({expected_kind:?})"
            )));
        };
        if *kind != expected_kind {
            return Err(pin_err(format!(
                "`{label}` has wrong QuotKind {:?}, expected {expected_kind:?}",
                kind
            )));
        }
        validate_quot_decl(arena, name, level_params, *ty, *kind, &mut qstate)
            .map_err(|e| pin_err(format!("`{label}` failed pin check: {e}")))?;
    }

    Ok(())
}

fn check_type_annotations(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
) -> Result<(), KernelError> {
    for (name, extra_arg) in [
        ("outParam", false),
        ("semiOutParam", false),
        ("optParam", true),
        ("autoParam", true),
    ] {
        let Some((_, _, decl)) = find_unique_decl(arena, &[name])? else {
            continue;
        };
        let Decl::Definition {
            level_params,
            ty,
            val,
            safety,
            ..
        } = decl
        else {
            return Err(pin_err(format!("`{name}` must be a safe definition")));
        };
        if *safety != DefinitionSafety::Safe || level_params.len() != 1 {
            return Err(pin_err(format!(
                "`{name}` must be a safe definition with exactly 1 universe parameter"
            )));
        }
        let u = level_params[0];
        let ok = if !extra_arg {
            let ty_ok = expect_forall(arena, *ty).is_some_and(|(d, r)| {
                is_sort_param(arena, pool, d, u) && is_sort_param(arena, pool, r, u)
            });
            let val_ok = expect_lam(arena, *val).is_some_and(|(d, body)| {
                is_sort_param(arena, pool, d, u) && is_bvar(arena, body, 0)
            });
            ty_ok && val_ok
        } else {
            let ty_ok = (|| {
                let (d0, r1) = expect_forall(arena, *ty)?;
                let (d1, ret) = expect_forall(arena, r1)?;
                if !is_sort_param(arena, pool, d0, u) || !is_sort_param(arena, pool, ret, u) {
                    return None;
                }
                if name == "optParam" && !is_bvar(arena, d1, 0) {
                    return None;
                }
                Some(())
            })()
            .is_some();
            let val_ok = (|| {
                let (d0, b1) = expect_lam(arena, *val)?;
                let (_d1, body) = expect_lam(arena, b1)?;
                if !is_sort_param(arena, pool, d0, u) || !is_bvar(arena, body, 1) {
                    return None;
                }
                Some(())
            })()
            .is_some();
            ty_ok && val_ok
        };
        if !ok {
            return Err(pin_err(format!(
                "`{name}` does not match canonical identity type-annotation definition"
            )));
        }
    }
    Ok(())
}

// ============================================================================
// Pure Non-Native Kernel Verification for the 14 Accelerated `Nat.*` Operators
// ============================================================================

fn mk_peano_nat(tc: &mut TcState<'_>, zero_n: NameId, succ_n: NameId, n: u64) -> ExprId {
    let mut cur = tc.pool.mk_const(zero_n, &[]);
    let succ_c = tc.pool.mk_const(succ_n, &[]);
    for _ in 0..n {
        cur = tc.pool.mk_app(succ_c, cur);
    }
    cur
}

fn eval_whnf_to_nat<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    expr: ExprId,
    zero_n: NameId,
    succ_n: NameId,
) -> Result<Option<u64>, KernelError> {
    let mut cur = expr;
    let mut acc = 0u64;
    let mut spine = Vec::new();
    // Bounded to prevent runaway unfolding on adversarial inputs; concrete probes stay <= 64.
    for _ in 0..256 {
        let reduced = whnf(env, tc, cur)?;
        let clean = tc.pool.strip_mdata(reduced);
        if let Some(NatVal::Small(n)) = tc.pool.get_nat_val(clean) {
            return Ok(acc.checked_add(n));
        }
        spine.clear();
        let head = unwrap_app_spine_into(&tc.pool, clean, &mut spine)?;
        let Some(hot) = tc.pool.get_expr(head) else {
            return Ok(None);
        };
        if hot.tag == ExprTag::Const && hot.c == 0 {
            let cname = NameId(hot.a);
            if cname == zero_n && spine.is_empty() {
                return Ok(Some(acc));
            }
            if cname == succ_n && spine.len() == 1 {
                acc = acc.saturating_add(1);
                cur = spine[0];
                continue;
            }
        }
        return Ok(None);
    }
    Ok(None)
}

fn eval_whnf_to_bool<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    expr: ExprId,
    false_n: NameId,
    true_n: NameId,
) -> Result<Option<bool>, KernelError> {
    let reduced = whnf(env, tc, expr)?;
    let clean = tc.pool.strip_mdata(reduced);
    let Some(hot) = tc.pool.get_expr(clean) else {
        return Ok(None);
    };
    if hot.tag == ExprTag::Const && hot.c == 0 {
        let cname = NameId(hot.a);
        if cname == false_n {
            return Ok(Some(false));
        }
        if cname == true_n {
            return Ok(Some(true));
        }
    }
    Ok(None)
}

fn head_is_well_founded_stuck<'a>(
    arena: &GlobalArena,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    expr: ExprId,
) -> Result<bool, KernelError> {
    let reduced = whnf(env, tc, expr)?;
    let mut spine = Vec::new();
    let head = unwrap_app_spine_into(&tc.pool, reduced, &mut spine)?;
    let Some(hot) = tc.pool.get_expr(head) else {
        return Ok(false);
    };
    if hot.tag != ExprTag::Const {
        return Ok(false);
    }
    let cname = NameId(hot.a);
    Ok(name_matches_str_path(arena, cname, &["Acc", "rec"])
        || name_matches_str_path(arena, cname, &["WellFounded", "fix"])
        || name_matches_str_path(arena, cname, &["WellFounded", "fixF"]))
}

/// Collect constants transitively referenced by `root_decl` within a bounded traversal depth so
/// structural well-founded checks cannot be fooled by trivial constant definitions.
fn decl_transitively_mentions_any(
    arena: &GlobalArena,
    start_val: ExprId,
    target_paths: &[&[&str]],
) -> bool {
    let targets: FxHashSet<NameId> = target_paths
        .iter()
        .filter_map(|p| arena.lookup_name_path(p))
        .collect();
    if targets.is_empty() {
        return false;
    }
    let mut expr_stack = vec![start_val];
    let mut seen_exprs: FxHashSet<ExprId> = FxHashSet::default();
    let mut seen_decls: FxHashSet<NameId> = FxHashSet::default();
    let mut steps = 0usize;
    const MAX_STEPS: usize = 4096;

    while let Some(eid) = expr_stack.pop() {
        if steps >= MAX_STEPS || !seen_exprs.insert(eid) {
            continue;
        }
        steps += 1;
        let Some(hot) = arena.expr_hot.get(eid.0 as usize) else {
            continue;
        };
        match hot.tag {
            ExprTag::Const => {
                let cname = NameId(hot.a);
                if targets.contains(&cname) {
                    return true;
                }
                if seen_decls.insert(cname) {
                    if let Some(did) = arena.get_decl_id(cname) {
                        if let Decl::Definition { val, .. } = arena.get_decl(did) {
                            expr_stack.push(*val);
                        }
                    }
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                expr_stack.push(ExprId(hot.a));
                expr_stack.push(ExprId(hot.b));
            }
            ExprTag::LetE => {
                expr_stack.push(ExprId(hot.a));
                expr_stack.push(ExprId(hot.b));
                expr_stack.push(ExprId(hot.c));
            }
            ExprTag::Proj => expr_stack.push(ExprId(hot.c)),
            ExprTag::MData => expr_stack.push(ExprId(hot.a)),
            _ => {}
        }
    }
    false
}

fn check_bool_bin_truth_table<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    op_n: NameId,
    false_n: NameId,
    true_n: NameId,
    expected: [(bool, bool, bool); 4],
    label: &str,
) -> Result<(), KernelError> {
    let op_c = tc.pool.mk_const(op_n, &[]);
    let f_c = tc.pool.mk_const(false_n, &[]);
    let t_c = tc.pool.mk_const(true_n, &[]);
    for (a, b, exp) in expected {
        let ea = if a { t_c } else { f_c };
        let eb = if b { t_c } else { f_c };
        let op_ea = tc.pool.mk_app(op_c, ea);
        let call = tc.pool.mk_app(op_ea, eb);
        let got = eval_whnf_to_bool(env, tc, call, false_n, true_n)
            .map_err(|e| pin_err(format!("`{label}` evaluation error: {e}")))?;
        if got != Some(exp) {
            return Err(pin_err(format!(
                "`{label}` failed truth-table probe ({a}, {b}): expected {exp}, got {got:?}"
            )));
        }
    }
    Ok(())
}

fn populate_parallel_env_metadata(arena: &GlobalArena, penv: &ParallelEnv) {
    for (idx, decl) in arena.decls.iter().enumerate() {
        let did = DeclId(idx as u32);
        match decl {
            Decl::Inductive(ind) => {
                if ind.is_unsafe {
                    continue;
                }
                let mut ty_cur = strip_mdata(arena, ind.ty);
                let binders = ind.num_params.saturating_add(ind.num_indices);
                for _ in 0..binders {
                    if let Some((_, body)) = expect_forall(arena, ty_cur) {
                        ty_cur = strip_mdata(arena, body);
                    } else {
                        break;
                    }
                }
                let result_level = match arena.expr_hot.get(ty_cur.0 as usize) {
                    Some(hot) if hot.tag == ExprTag::Sort => LevelId(hot.a),
                    _ => LevelId::ZERO,
                };
                let is_prop = level_is_zero_in(arena, result_level);
                let ctor_num_fields = if ind.ctors.len() == 1 {
                    arena.get_decl_id(ind.ctors[0]).and_then(|cid| {
                        match arena.decls.get(cid.0 as usize) {
                            Some(Decl::Constructor(c)) => Some(c.num_fields),
                            _ => None,
                        }
                    })
                } else {
                    None
                };
                let structure_eta = compute_structure_eta_info(
                    arena,
                    ind,
                    ctor_num_fields,
                    result_level,
                    ind.is_rec,
                    ind.num_nested,
                );
                let is_k = ind.ctors.len() == 1 && is_prop && ctor_num_fields == Some(0);
                let can_elim_to_type = !is_prop || ind.ctors.is_empty() || is_k;
                let meta = InductiveMetadata {
                    name: ind.name,
                    level_params: ind.level_params.clone(),
                    all: ind.all.clone(),
                    ctors: ind.ctors.clone(),
                    num_params: ind.num_params,
                    num_indices: ind.num_indices,
                    num_nested: ind.num_nested,
                    result_level,
                    is_rec: ind.is_rec,
                    is_reflexive: ind.is_reflexive,
                    is_prop,
                    can_elim_to_type,
                    is_k,
                    is_unsafe: ind.is_unsafe,
                    structure_eta,
                };
                let ext_view = ExternalInductiveView {
                    name: ind.name,
                    level_params: ind.level_params.clone(),
                    num_params: ind.num_params,
                    num_indices: ind.num_indices,
                    is_unsafe: ind.is_unsafe,
                    positive_params: None,
                };
                penv.publish_inductive(did, meta, ext_view);
                if name_matches_str_path(arena, ind.name, &["Eq"]) {
                    let _ = penv.publish_eq(ind.name, did);
                }
            }
            Decl::Quot { name, kind, .. } => {
                let _ = penv.publish_quot(*kind, *name, did);
            }
            _ => {}
        }
    }
}

fn def_eq_ok<'a>(env: &KernelEnv<'a>, tc: &mut TcState<'a>, lhs: ExprId, rhs: ExprId) -> bool {
    is_def_eq(env, tc, lhs, rhs).unwrap_or(false)
}

#[allow(clippy::too_many_arguments)]
fn check_nat_ops(
    arena: &GlobalArena,
    nat_family: Option<(NameId, NameId, NameId)>,
    bool_family: Option<(NameId, NameId, NameId)>,
) -> Result<(), KernelError> {
    const OPS: &[(&str, bool)] = &[
        ("add", false),
        ("sub", false),
        ("mul", false),
        ("pow", false),
        ("gcd", false),
        ("mod", false),
        ("div", false),
        ("beq", true),
        ("ble", true),
        ("land", false),
        ("lor", false),
        ("xor", false),
        ("shiftLeft", false),
        ("shiftRight", false),
    ];

    let mut present: Vec<(&'static str, NameId, ExprId, bool)> = Vec::new();
    for &(seg, returns_bool) in OPS {
        if let Some((nid, _, decl)) = find_unique_decl(arena, &["Nat", seg])? {
            let Decl::Definition {
                level_params,
                ty,
                val,
                safety,
                ..
            } = decl
            else {
                return Err(pin_err(format!(
                    "`Nat.{seg}` must be a safe definition, not a non-definition declaration"
                )));
            };
            if *safety != DefinitionSafety::Safe {
                return Err(pin_err(format!(
                    "`Nat.{seg}` must have `DefinitionSafety::Safe`, got `{safety:?}`"
                )));
            }
            if !level_params.is_empty() {
                return Err(pin_err(format!(
                    "`Nat.{seg}` must have 0 universe parameters, got {}",
                    level_params.len()
                )));
            }
            let Some((nat_n, _, _)) = nat_family else {
                return Err(pin_err(format!(
                    "`Nat.{seg}` requires pinned built-in `Nat` inductive family"
                )));
            };
            let ret_ty = if returns_bool {
                let Some((bool_n, _, _)) = bool_family else {
                    return Err(pin_err(format!(
                        "`Nat.{seg}` requires pinned built-in `Bool` inductive family"
                    )));
                };
                bool_n
            } else {
                nat_n
            };
            if !is_arrow2_const(arena, *ty, nat_n, nat_n, ret_ty) {
                let expected = if returns_bool {
                    "Nat -> Nat -> Bool"
                } else {
                    "Nat -> Nat -> Nat"
                };
                return Err(pin_err(format!(
                    "`Nat.{seg}` must have canonical signature `{expected}`"
                )));
            }
            present.push((seg, nid, *val, returns_bool));
        }
    }

    if present.is_empty() {
        return Ok(());
    }

    let (nat_n, zero_n, succ_n) = nat_family.expect("checked above");
    let penv = ParallelEnv::new(arena);
    populate_parallel_env_metadata(arena, &penv);
    let mut env = KernelEnv::new_parallel(arena, &penv, None, CheckPolicy::OleanLibrary);
    // CRITICAL: disable all 14 native binary Nat shortcuts so every probe evaluates the
    // genuine Lean definition body via delta/beta/iota/proj reduction!
    env.well_known.nat_add = None;
    env.well_known.nat_sub = None;
    env.well_known.nat_mul = None;
    env.well_known.nat_pow = None;
    env.well_known.nat_gcd = None;
    env.well_known.nat_mod = None;
    env.well_known.nat_div = None;
    env.well_known.nat_beq = None;
    env.well_known.nat_ble = None;
    env.well_known.nat_land = None;
    env.well_known.nat_lor = None;
    env.well_known.nat_xor = None;
    env.well_known.nat_shift_left = None;
    env.well_known.nat_shift_right = None;

    let mut tc = TcState::new(arena);
    tc.set_decl_context(u32::MAX, DeclId(u32::MAX));
    let nat_c = tc.pool.mk_const(nat_n, &[]);
    let zero_c = tc.pool.mk_const(zero_n, &[]);
    let succ_c = tc.pool.mk_const(succ_n, &[]);
    let one_c = tc.pool.mk_app(succ_c, zero_c);
    let two_c = tc.pool.mk_app(succ_c, one_c);
    let fv_a = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let fv_b = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let var_a = tc.pool.mk_fvar(fv_a);
    let var_b = tc.pool.mk_fvar(fv_b);
    let succ_a = tc.pool.mk_app(succ_c, var_a);
    let succ_b = tc.pool.mk_app(succ_c, var_b);

    let call2 = |tc: &mut TcState<'_>, op: NameId, x: ExprId, y: ExprId| -> ExprId {
        let f = tc.pool.mk_const(op, &[]);
        let fx = tc.pool.mk_app(f, x);
        tc.pool.mk_app(fx, y)
    };

    for (seg, op_n, op_val, _returns_bool) in present {
        match seg {
            "add" => {
                // Symbolic Peano induction identity (either right-recursive or left-recursive):
                // `add a 0 ≡ a ∧ add a (succ b) ≡ succ (add a b)` OR
                // `add 0 b ≡ b ∧ add (succ a) b ≡ succ (add a b)`
                let r_base = {
                    let lhs = call2(&mut tc, op_n, var_a, zero_c);
                    def_eq_ok(&env, &mut tc, lhs, var_a)
                };
                let r_step = {
                    let lhs = call2(&mut tc, op_n, var_a, succ_b);
                    let ab = call2(&mut tc, op_n, var_a, var_b);
                    let rhs = tc.pool.mk_app(succ_c, ab);
                    def_eq_ok(&env, &mut tc, lhs, rhs)
                };
                let l_ok = if r_base && r_step {
                    true
                } else {
                    let l_base = {
                        let lhs = call2(&mut tc, op_n, zero_c, var_b);
                        def_eq_ok(&env, &mut tc, lhs, var_b)
                    };
                    let l_step = {
                        let lhs = call2(&mut tc, op_n, succ_a, var_b);
                        let ab = call2(&mut tc, op_n, var_a, var_b);
                        let rhs = tc.pool.mk_app(succ_c, ab);
                        def_eq_ok(&env, &mut tc, lhs, rhs)
                    };
                    l_base && l_step
                };
                if !l_ok {
                    return Err(pin_err(
                        "`Nat.add` body violates canonical Peano addition equations (`add a 0 = a`, `add a (succ b) = succ (add a b)`)",
                    ));
                }
                for (x, y, exp) in [(0, 0, 0), (0, 2, 2), (2, 0, 2), (2, 3, 5)] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    let res = eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)?;
                    if res != Some(exp) {
                        return Err(pin_err(format!(
                            "`Nat.add {x} {y}` evaluated to {res:?} without native shortcut, expected {exp}"
                        )));
                    }
                }
            }
            "sub" => {
                // Verify `sub a 0 ≡ a` and either `sub a (succ b) ≡ pred (sub a b)` (with valid
                // `Nat.pred`) or direct structural recursion `sub 0 b ≡ 0, sub (succ a) (succ b) ≡ sub a b`.
                let base_r = {
                    let lhs = call2(&mut tc, op_n, var_a, zero_c);
                    def_eq_ok(&env, &mut tc, lhs, var_a)
                };
                let pred_step = if let Some((pred_n, _, pred_d)) =
                    find_unique_decl(arena, &["Nat", "pred"])?
                {
                    let pred_valid = matches!(
                        pred_d,
                        Decl::Definition {
                            level_params,
                            ty,
                            safety: DefinitionSafety::Safe,
                            ..
                        } if level_params.is_empty() && is_arrow1_const(arena, *ty, nat_n, nat_n)
                    ) && {
                        let pred_c = tc.pool.mk_const(pred_n, &[]);
                        let p0 = tc.pool.mk_app(pred_c, zero_c);
                        let psa = tc.pool.mk_app(pred_c, succ_a);
                        def_eq_ok(&env, &mut tc, p0, zero_c) && def_eq_ok(&env, &mut tc, psa, var_a)
                    };
                    if pred_valid {
                        let pred_c = tc.pool.mk_const(pred_n, &[]);
                        let lhs = call2(&mut tc, op_n, var_a, succ_b);
                        let ab = call2(&mut tc, op_n, var_a, var_b);
                        let rhs = tc.pool.mk_app(pred_c, ab);
                        def_eq_ok(&env, &mut tc, lhs, rhs)
                    } else {
                        false
                    }
                } else {
                    false
                };
                let diag_ok = if base_r && pred_step {
                    true
                } else {
                    let b0 = {
                        let lhs = call2(&mut tc, op_n, zero_c, var_b);
                        def_eq_ok(&env, &mut tc, lhs, zero_c)
                    };
                    let b1 = {
                        let lhs = call2(&mut tc, op_n, succ_a, zero_c);
                        def_eq_ok(&env, &mut tc, lhs, succ_a)
                    };
                    let b2 = {
                        let lhs = call2(&mut tc, op_n, succ_a, succ_b);
                        let rhs = call2(&mut tc, op_n, var_a, var_b);
                        def_eq_ok(&env, &mut tc, lhs, rhs)
                    };
                    b0 && b1 && b2
                };
                if !diag_ok {
                    return Err(pin_err(
                        "`Nat.sub` body violates canonical truncating subtraction equations",
                    ));
                }
                for (x, y, exp) in [(0, 0, 0), (3, 0, 3), (0, 3, 0), (3, 2, 1), (2, 3, 0)] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    let res = eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)?;
                    if res != Some(exp) {
                        return Err(pin_err(format!(
                            "`Nat.sub {x} {y}` evaluated to {res:?} without native shortcut, expected {exp}"
                        )));
                    }
                }
            }
            "mul" => {
                let add_n = arena
                    .lookup_name_path(&["Nat", "add"])
                    .ok_or_else(|| pin_err("`Nat.mul` verification requires `Nat.add`"))?;
                let r_ok = {
                    let base = {
                        let lhs = call2(&mut tc, op_n, var_a, zero_c);
                        def_eq_ok(&env, &mut tc, lhs, zero_c)
                    };
                    let step = {
                        let lhs = call2(&mut tc, op_n, var_a, succ_b);
                        let ab = call2(&mut tc, op_n, var_a, var_b);
                        let rhs1 = call2(&mut tc, add_n, ab, var_a);
                        let rhs2 = call2(&mut tc, add_n, var_a, ab);
                        def_eq_ok(&env, &mut tc, lhs, rhs1) || def_eq_ok(&env, &mut tc, lhs, rhs2)
                    };
                    base && step
                };
                let l_ok = if r_ok {
                    true
                } else {
                    let base = {
                        let lhs = call2(&mut tc, op_n, zero_c, var_b);
                        def_eq_ok(&env, &mut tc, lhs, zero_c)
                    };
                    let step = {
                        let lhs = call2(&mut tc, op_n, succ_a, var_b);
                        let ab = call2(&mut tc, op_n, var_a, var_b);
                        let rhs1 = call2(&mut tc, add_n, ab, var_b);
                        let rhs2 = call2(&mut tc, add_n, var_b, ab);
                        def_eq_ok(&env, &mut tc, lhs, rhs1) || def_eq_ok(&env, &mut tc, lhs, rhs2)
                    };
                    base && step
                };
                if !l_ok {
                    return Err(pin_err(
                        "`Nat.mul` body violates canonical Peano multiplication equations",
                    ));
                }
                for (x, y, exp) in [(0, 3, 0), (3, 0, 0), (1, 3, 3), (2, 3, 6)] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    let res = eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)?;
                    if res != Some(exp) {
                        return Err(pin_err(format!(
                            "`Nat.mul {x} {y}` evaluated to {res:?} without native shortcut, expected {exp}"
                        )));
                    }
                }
            }
            "pow" => {
                let mul_n = arena
                    .lookup_name_path(&["Nat", "mul"])
                    .ok_or_else(|| pin_err("`Nat.pow` verification requires `Nat.mul`"))?;
                let base = {
                    let lhs = call2(&mut tc, op_n, var_a, zero_c);
                    def_eq_ok(&env, &mut tc, lhs, one_c)
                };
                let step = {
                    let lhs = call2(&mut tc, op_n, var_a, succ_b);
                    let ab = call2(&mut tc, op_n, var_a, var_b);
                    let rhs1 = call2(&mut tc, mul_n, ab, var_a);
                    let rhs2 = call2(&mut tc, mul_n, var_a, ab);
                    def_eq_ok(&env, &mut tc, lhs, rhs1) || def_eq_ok(&env, &mut tc, lhs, rhs2)
                };
                if !(base && step) {
                    return Err(pin_err(
                        "`Nat.pow` body violates canonical Peano exponentiation equations",
                    ));
                }
                for (x, y, exp) in [(0, 0, 1), (0, 2, 0), (1, 3, 1), (2, 3, 8), (3, 2, 9)] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    let res = eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)?;
                    if res != Some(exp) {
                        return Err(pin_err(format!(
                            "`Nat.pow {x} {y}` evaluated to {res:?} without native shortcut, expected {exp}"
                        )));
                    }
                }
            }
            "beq" => {
                let (_, false_n, true_n) = bool_family.expect("checked above");
                let false_c = tc.pool.mk_const(false_n, &[]);
                let true_c = tc.pool.mk_const(true_n, &[]);
                let c00 = call2(&mut tc, op_n, zero_c, zero_c);
                let c0s = call2(&mut tc, op_n, zero_c, succ_b);
                let cs0 = call2(&mut tc, op_n, succ_a, zero_c);
                let css = call2(&mut tc, op_n, succ_a, succ_b);
                let cab = call2(&mut tc, op_n, var_a, var_b);
                if !(def_eq_ok(&env, &mut tc, c00, true_c)
                    && def_eq_ok(&env, &mut tc, c0s, false_c)
                    && def_eq_ok(&env, &mut tc, cs0, false_c)
                    && def_eq_ok(&env, &mut tc, css, cab))
                {
                    return Err(pin_err(
                        "`Nat.beq` body violates canonical structural equality equations",
                    ));
                }
            }
            "ble" => {
                let (_, false_n, true_n) = bool_family.expect("checked above");
                let false_c = tc.pool.mk_const(false_n, &[]);
                let true_c = tc.pool.mk_const(true_n, &[]);
                let c0b = call2(&mut tc, op_n, zero_c, var_b);
                let cs0 = call2(&mut tc, op_n, succ_a, zero_c);
                let css = call2(&mut tc, op_n, succ_a, succ_b);
                let cab = call2(&mut tc, op_n, var_a, var_b);
                if !(def_eq_ok(&env, &mut tc, c0b, true_c)
                    && def_eq_ok(&env, &mut tc, cs0, false_c)
                    && def_eq_ok(&env, &mut tc, css, cab))
                {
                    return Err(pin_err(
                        "`Nat.ble` body violates canonical structural `<=` equations",
                    ));
                }
            }
            "shiftLeft" => {
                let mul_n = arena.lookup_name_path(&["Nat", "mul"]);
                let add_n = arena.lookup_name_path(&["Nat", "add"]);
                let base = {
                    let lhs = call2(&mut tc, op_n, var_a, zero_c);
                    def_eq_ok(&env, &mut tc, lhs, var_a)
                };
                let step = {
                    let lhs = call2(&mut tc, op_n, var_a, succ_b);
                    let mut ok = false;
                    if let Some(m_n) = mul_n {
                        let two_a = call2(&mut tc, m_n, two_c, var_a);
                        let rhs1 = call2(&mut tc, op_n, two_a, var_b);
                        let ab = call2(&mut tc, op_n, var_a, var_b);
                        let rhs2 = call2(&mut tc, m_n, two_c, ab);
                        let rhs3 = call2(&mut tc, m_n, ab, two_c);
                        ok = def_eq_ok(&env, &mut tc, lhs, rhs1)
                            || def_eq_ok(&env, &mut tc, lhs, rhs2)
                            || def_eq_ok(&env, &mut tc, lhs, rhs3);
                    }
                    if !ok {
                        if let Some(a_n) = add_n {
                            let ab = call2(&mut tc, op_n, var_a, var_b);
                            let rhs = call2(&mut tc, a_n, ab, ab);
                            ok = def_eq_ok(&env, &mut tc, lhs, rhs);
                        }
                    }
                    ok
                };
                if !(base && step) {
                    return Err(pin_err(
                        "`Nat.shiftLeft` body violates canonical shift-left equations",
                    ));
                }
                for (x, y, exp) in [(0, 2, 0), (1, 0, 1), (1, 2, 4), (3, 2, 12)] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    let res = eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)?;
                    if res != Some(exp) {
                        return Err(pin_err(format!(
                            "`Nat.shiftLeft {x} {y}` evaluated to {res:?} without native shortcut, expected {exp}"
                        )));
                    }
                }
            }
            "shiftRight" => {
                let div_n = arena
                    .lookup_name_path(&["Nat", "div"])
                    .ok_or_else(|| pin_err("`Nat.shiftRight` verification requires `Nat.div`"))?;
                let base = {
                    let lhs = call2(&mut tc, op_n, var_a, zero_c);
                    def_eq_ok(&env, &mut tc, lhs, var_a)
                };
                let step = {
                    let lhs = call2(&mut tc, op_n, var_a, succ_b);
                    let ab = call2(&mut tc, op_n, var_a, var_b);
                    let rhs1 = call2(&mut tc, div_n, ab, two_c);
                    let a_div_2 = call2(&mut tc, div_n, var_a, two_c);
                    let rhs2 = call2(&mut tc, op_n, a_div_2, var_b);
                    def_eq_ok(&env, &mut tc, lhs, rhs1) || def_eq_ok(&env, &mut tc, lhs, rhs2)
                };
                if !(base && step) {
                    return Err(pin_err(
                        "`Nat.shiftRight` body violates canonical shift-right equations",
                    ));
                }
                for (x, y, exp) in [(0, 2, 0), (5, 0, 5), (5, 1, 2), (9, 2, 2)] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    let res = eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)?;
                    match res {
                        Some(v) if v == exp => {}
                        None if head_is_well_founded_stuck(arena, &env, &mut tc, call)? => {}
                        _ => {
                            return Err(pin_err(format!(
                                "`Nat.shiftRight {x} {y}` evaluated to {res:?} without native shortcut, expected {exp}"
                            )));
                        }
                    }
                }
            }
            "div" => {
                let mut saw_concrete = false;
                let mut saw_wf_stuck = false;
                for (x, y, exp) in [
                    (0, 0, 0),
                    (5, 0, 0),
                    (0, 2, 0),
                    (1, 2, 0),
                    (5, 2, 2),
                    (6, 3, 2),
                    (7, 3, 2),
                ] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    match eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)? {
                        Some(v) if v == exp => saw_concrete = true,
                        Some(v) => {
                            return Err(pin_err(format!(
                                "`Nat.div {x} {y}` evaluated to {v} without native shortcut, expected {exp}"
                            )));
                        }
                        None => {
                            if head_is_well_founded_stuck(arena, &env, &mut tc, call)? {
                                saw_wf_stuck = true;
                            } else {
                                return Err(pin_err(format!(
                                    "`Nat.div {x} {y}` failed to evaluate cleanly without native shortcut"
                                )));
                            }
                        }
                    }
                }
                if !saw_concrete && saw_wf_stuck {
                    let wf_ok = decl_transitively_mentions_any(
                        arena,
                        op_val,
                        &[&["WellFounded", "fix"], &["Acc", "rec"]],
                    ) && decl_transitively_mentions_any(
                        arena,
                        op_val,
                        &[&["Nat", "sub"], &["HSub", "hSub"]],
                    );
                    if !wf_ok {
                        return Err(pin_err(
                            "`Nat.div` well-founded definition does not reference subtraction",
                        ));
                    }
                }
                if saw_concrete {
                    let lhs = call2(&mut tc, op_n, var_a, zero_c);
                    if !def_eq_ok(&env, &mut tc, lhs, zero_c) {
                        return Err(pin_err(
                            "`Nat.div` violates total division by zero (`Nat.div a 0 = 0`)",
                        ));
                    }
                }
            }
            "mod" => {
                let mut saw_concrete = false;
                let mut saw_wf_stuck = false;
                for (x, y, exp) in [
                    (0, 0, 0),
                    (5, 0, 5),
                    (0, 3, 0),
                    (5, 2, 1),
                    (6, 3, 0),
                    (2, 5, 2),
                    (7, 3, 1),
                ] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    match eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)? {
                        Some(v) if v == exp => saw_concrete = true,
                        Some(v) => {
                            return Err(pin_err(format!(
                                "`Nat.mod {x} {y}` evaluated to {v} without native shortcut, expected {exp}"
                            )));
                        }
                        None => {
                            if head_is_well_founded_stuck(arena, &env, &mut tc, call)? {
                                saw_wf_stuck = true;
                            } else {
                                return Err(pin_err(format!(
                                    "`Nat.mod {x} {y}` failed to evaluate cleanly without native shortcut"
                                )));
                            }
                        }
                    }
                }
                if !saw_concrete && saw_wf_stuck {
                    let wf_ok = decl_transitively_mentions_any(
                        arena,
                        op_val,
                        &[&["WellFounded", "fix"], &["Acc", "rec"]],
                    ) && decl_transitively_mentions_any(
                        arena,
                        op_val,
                        &[&["Nat", "sub"], &["HSub", "hSub"]],
                    );
                    if !wf_ok {
                        return Err(pin_err(
                            "`Nat.mod` well-founded definition does not reference subtraction",
                        ));
                    }
                }
            }
            "land" | "lor" | "xor" => {
                type BoolTruthTable = [(bool, bool, bool); 4];
                type BitwiseProbes = [(u64, u64, u64); 4];
                let (bool_op_seg, truth_table, probes): (&str, BoolTruthTable, BitwiseProbes) =
                    match seg {
                        "land" => (
                            "and",
                            [
                                (false, false, false),
                                (false, true, false),
                                (true, false, false),
                                (true, true, true),
                            ],
                            [(0, 5, 0), (5, 0, 0), (3, 5, 1), (6, 3, 2)],
                        ),
                        "lor" => (
                            "or",
                            [
                                (false, false, false),
                                (false, true, true),
                                (true, false, true),
                                (true, true, true),
                            ],
                            [(0, 5, 5), (5, 0, 5), (3, 5, 7), (6, 3, 7)],
                        ),
                        _ => (
                            "bne",
                            [
                                (false, false, false),
                                (false, true, true),
                                (true, false, true),
                                (true, true, false),
                            ],
                            [(0, 5, 5), (5, 0, 5), (3, 5, 6), (6, 3, 5)],
                        ),
                    };

                // First check concrete probes: any wrong concrete result is an immediate forgery!
                let mut all_concrete_matched = true;
                for (x, y, exp) in probes {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    match eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)? {
                        Some(v) if v == exp => {}
                        Some(v) => {
                            return Err(pin_err(format!(
                                "`Nat.{seg} {x} {y}` evaluated to {v} without native shortcut, expected {exp}"
                            )));
                        }
                        None => {
                            all_concrete_matched = false;
                            if !head_is_well_founded_stuck(arena, &env, &mut tc, call)? {
                                return Err(pin_err(format!(
                                    "`Nat.{seg} {x} {y}` reduced to unexpected non-value/non-WF term"
                                )));
                            }
                        }
                    }
                }
                if !all_concrete_matched {
                    // Canonical Lean 4 definition: `Nat.{land,lor,xor} := Nat.bitwise Bool.{and,or,bne}`.
                    let Some((_, false_n, true_n)) = bool_family else {
                        return Err(pin_err(format!(
                            "`Nat.{seg}` well-founded definition requires `Bool`"
                        )));
                    };
                    let (bw_n, _, bw_d) = require_decl(arena, &["Nat", "bitwise"], seg)?;
                    let Decl::Definition {
                        level_params: bw_lp,
                        val: bw_val,
                        safety: DefinitionSafety::Safe,
                        ..
                    } = bw_d
                    else {
                        return Err(pin_err("`Nat.bitwise` must be a safe definition"));
                    };
                    if !bw_lp.is_empty() {
                        return Err(pin_err("`Nat.bitwise` must have 0 universe parameters"));
                    }
                    let (bop_n, _, _) = require_decl(arena, &["Bool", bool_op_seg], seg)?;
                    check_bool_bin_truth_table(
                        &env,
                        &mut tc,
                        bop_n,
                        false_n,
                        true_n,
                        truth_table,
                        &format!("Bool.{bool_op_seg}"),
                    )?;
                    let bw_c = tc.pool.mk_const(bw_n, &[]);
                    let bop_c = tc.pool.mk_const(bop_n, &[]);
                    let bw_bop = tc.pool.mk_app(bw_c, bop_c);
                    let bw_bop_a = tc.pool.mk_app(bw_bop, var_a);
                    let expected_app = tc.pool.mk_app(bw_bop_a, var_b);
                    let actual_app = call2(&mut tc, op_n, var_a, var_b);
                    if !def_eq_ok(&env, &mut tc, actual_app, expected_app) {
                        return Err(pin_err(format!(
                            "`Nat.{seg}` body does not match `Nat.bitwise Bool.{bool_op_seg}`"
                        )));
                    }
                    let bw_wf_ok = decl_transitively_mentions_any(
                        arena,
                        *bw_val,
                        &[&["WellFounded", "fix"], &["Acc", "rec"]],
                    ) && decl_transitively_mentions_any(
                        arena,
                        *bw_val,
                        &[&["Nat", "div"], &["HDiv", "hDiv"]],
                    ) && decl_transitively_mentions_any(
                        arena,
                        *bw_val,
                        &[&["Nat", "mod"], &["HMod", "hMod"]],
                    );
                    if !bw_wf_ok {
                        return Err(pin_err(
                            "`Nat.bitwise` body does not match canonical well-founded binary recursion",
                        ));
                    }
                }
            }
            "gcd" => {
                let mut all_concrete_matched = true;
                for (x, y, exp) in [(0, 5, 5), (5, 0, 5), (6, 4, 2), (9, 6, 3), (7, 5, 1)] {
                    let ex = mk_peano_nat(&mut tc, zero_n, succ_n, x);
                    let ey = mk_peano_nat(&mut tc, zero_n, succ_n, y);
                    let call = call2(&mut tc, op_n, ex, ey);
                    match eval_whnf_to_nat(&env, &mut tc, call, zero_n, succ_n)? {
                        Some(v) if v == exp => {}
                        Some(v) => {
                            return Err(pin_err(format!(
                                "`Nat.gcd {x} {y}` evaluated to {v} without native shortcut, expected {exp}"
                            )));
                        }
                        None => {
                            all_concrete_matched = false;
                            if !head_is_well_founded_stuck(arena, &env, &mut tc, call)? {
                                return Err(pin_err(format!(
                                    "`Nat.gcd {x} {y}` reduced to unexpected non-value/non-WF term"
                                )));
                            }
                        }
                    }
                }
                if !all_concrete_matched {
                    let wf_ok = decl_transitively_mentions_any(
                        arena,
                        op_val,
                        &[&["WellFounded", "fix"], &["Acc", "rec"]],
                    ) && decl_transitively_mentions_any(
                        arena,
                        op_val,
                        &[&["Nat", "mod"], &["HMod", "hMod"], &["Nat", "sub"]],
                    );
                    if !wf_ok {
                        return Err(pin_err(
                            "`Nat.gcd` body does not match canonical well-founded Euclidean recursion",
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    Ok(())
}

/// Verify every canonical Lean 4 built-in primitive present in `arena` against its expected
/// structural signature, inductive/constructor/recursor layout, and non-native definitional
/// semantics.
///
/// Returns `Ok(BuiltinsPinReport)` when every declared built-in primitive matches canonical Lean 4
/// specifications, or `Err(KernelError)` with code `"BUILTIN_PIN_VIOLATION"` upon any mismatch
/// or forgery attempt.
pub fn verify_builtins(arena: &GlobalArena) -> Result<BuiltinsPinReport, KernelError> {
    let mut pool = LevelPool::from_arena(arena);
    let mut nat_verified = false;

    let nat_family = check_nat_family(arena, &mut pool, &mut nat_verified)?;
    let bool_family = check_bool_family(arena, &mut pool)?;
    let list_family = check_list_family(arena, &mut pool)?;
    let u32_n = check_uint32(arena, &mut pool)?;
    let char_n = check_char_family(arena, &mut pool, nat_family.map(|t| t.0), u32_n)?;
    let (ba_n, utf8_n) = check_byte_array_family(arena, &mut pool)?;
    check_string_family(
        arena,
        &mut pool,
        list_family.map(|t| t.0),
        char_n,
        ba_n,
        utf8_n,
    )?;
    check_eq_and_quot_family(arena)?;
    check_type_annotations(arena, &mut pool)?;
    check_nat_ops(arena, nat_family, bool_family)?;

    let mut verified_names = Vec::new();
    for &dotted in CANONICAL_BUILTIN_NAMES {
        let segs: Vec<&str> = dotted.split('.').collect();
        if let Some(nid) = arena.lookup_name_path(&segs) {
            if arena.get_decl_id(nid).is_some() {
                verified_names.push(dotted);
            }
        }
    }
    let _ = nat_verified;

    Ok(BuiltinsPinReport {
        verified_count: verified_names.len(),
        verified_names,
    })
}

/// Convenience wrapper verifying that all canonical inductive/constructor/recursor metadata on a
/// `Decl` matches when invoked from unit tests.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_arena_passes_verify_builtins_with_zero_verified() {
        let arena = GlobalArena::new();
        let report = verify_builtins(&arena).expect("empty arena should pass");
        assert_eq!(report.verified_count, 0);
        assert!(report.verified_names.is_empty());
    }

    #[test]
    fn canonical_builtin_table_covers_at_least_39_unique_primitives() {
        let set: FxHashSet<&str> = CANONICAL_BUILTIN_NAMES.iter().copied().collect();
        assert_eq!(set.len(), CANONICAL_BUILTIN_NAMES.len());
        assert!(
            CANONICAL_BUILTIN_NAMES.len() >= 39,
            "expected at least 39 pinned primitives, got {}",
            CANONICAL_BUILTIN_NAMES.len()
        );
    }

    #[test]
    fn verify_builtins_accepts_real_lean4_prelude_if_present() {
        let Some(lp_os) = std::env::var_os("LEAN_INIT_LIB") else {
            return;
        };
        let lp = std::path::PathBuf::from(lp_os);
        if !lp.join("Init").join("Prelude.olean").exists() {
            return;
        }
        let search = crate::parse::olean_loader::OleanSearchPath::new([&lp]);
        let (mut arena, _) = crate::parse::olean_private::load_module_closure_with_private(
            &search,
            &["Init.Prelude"],
            crate::parse::olean_loader::LoadOptions::default(),
            2,
        )
        .unwrap();
        crate::kernel::decl::topo_sort_olean_arena(&mut arena).unwrap();
        let report = verify_builtins(&arena).expect("real Lean 4 Init.Prelude must pass");
        assert!(report.verified_count >= 30);
    }
}

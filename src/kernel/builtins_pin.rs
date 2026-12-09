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
//! 1. Single-pass exact declaration-kind, safety, universe-parameter, constructor/recursor-metadata,
//!    and MData-transparent structural type verification.
//! 2. Pure non-native kernel reduction (`env.well_known.nat_* = None`) verifying complete symbolic
//!    Peano / fuel-recursive / well-founded fixpoint equations for all 14 kernel-accelerated `Nat`
//!    operators, plus full symbolic body & constructor pinning for `UInt32`, `Char`, `Char.ofNat`,
//!    `ByteArray`, `ByteArray.IsValidUTF8`, `String`, `String.ofList`, and `String.mk`.
//!    Never falls back to unverified stuck `Acc.rec`/`WellFounded.fix` heads or finite concrete
//!    lookup-table probes.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arena::intern::GlobalArena;
use crate::kernel::defeq::is_def_eq;
use crate::kernel::expr_pool::ExprStore;
use crate::kernel::inductive::{
    compute_structure_eta_info, level_is_zero_in, ExternalInductiveView, InductiveMetadata,
};
use crate::kernel::infer::infer_type;
use crate::kernel::level::LevelPool;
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

/// Full static set of canonical built-in and structural-companion paths indexed in a single pass
/// and monitored by `BuiltinsPinWatchlist`.
const WATCHED_STATIC_PATHS: &[&[&str]] = &[
    &["Nat"],
    &["Nat", "zero"],
    &["Nat", "succ"],
    &["Nat", "rec"],
    &["Nat", "pred"],
    &["Nat", "add"],
    &["Nat", "sub"],
    &["Nat", "mul"],
    &["Nat", "pow"],
    &["Nat", "gcd"],
    &["Nat", "mod"],
    &["Nat", "modCore"],
    &["Nat", "modCore", "go"],
    &["Nat", "div"],
    &["Nat", "div", "go"],
    &["Nat", "beq"],
    &["Nat", "ble"],
    &["Nat", "bitwise"],
    &["Nat", "land"],
    &["Nat", "lor"],
    &["Nat", "xor"],
    &["Nat", "shiftLeft"],
    &["Nat", "shiftRight"],
    &["Nat", "le"],
    &["Nat", "le", "refl"],
    &["Nat", "le", "step"],
    &["Nat", "lt"],
    &["Nat", "decEq"],
    &["Nat", "decLe"],
    &["Nat", "decLt"],
    &["Bool"],
    &["Bool", "false"],
    &["Bool", "true"],
    &["Bool", "rec"],
    &["Bool", "and"],
    &["Bool", "or"],
    &["Bool", "bne"],
    &["Or"],
    &["Or", "inl"],
    &["Or", "inr"],
    &["And"],
    &["And", "intro"],
    &["PSigma"],
    &["PSigma", "mk"],
    &["Acc"],
    &["Acc", "intro"],
    &["Acc", "rec"],
    &["WellFounded"],
    &["WellFounded", "intro"],
    &["WellFounded", "rec"],
    &["WellFounded", "fix"],
    &["WellFounded", "fixF"],
    &["WellFounded", "Nat", "fix"],
    &["WellFounded", "Nat", "fix", "go"],
    &["Decidable"],
    &["dite"],
    &["ite"],
    &["Fin"],
    &["Fin", "mk"],
    &["BitVec"],
    &["BitVec", "ofFin"],
    &["UInt8"],
    &["UInt8", "ofBitVec"],
    &["UInt8", "ofNat"],
    &["UInt32"],
    &["UInt32", "ofBitVec"],
    &["UInt32", "mk"],
    &["Char"],
    &["Char", "mk"],
    &["Char", "ofNat"],
    &["Char", "ofNatAux"],
    &["List"],
    &["List", "nil"],
    &["List", "cons"],
    &["List", "append"],
    &["List", "concat"],
    &["List", "flatMap"],
    &["List", "toByteArray"],
    &["List", "toByteArray", "loop"],
    &["List", "utf8Encode"],
    &["Array"],
    &["Array", "mk"],
    &["ByteArray"],
    &["ByteArray", "mk"],
    &["ByteArray", "IsValidUTF8"],
    &["ByteArray", "IsValidUTF8", "intro"],
    &["String"],
    &["String", "ofByteArray"],
    &["String", "ofList"],
    &["String", "mk"],
    &["String", "utf8EncodeChar"],
    &["Eq"],
    &["Eq", "refl"],
    &["Quot"],
    &["Quot", "mk"],
    &["Quot", "lift"],
    &["Quot", "ind"],
    &["outParam"],
    &["semiOutParam"],
    &["optParam"],
    &["autoParam"],
];

/// Summary report returned by `verify_builtins`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BuiltinsPinReport {
    /// Number of canonical built-in primitives present and verified in the arena.
    pub verified_count: usize,
    /// Dotted names of all verified primitives in canonical order.
    pub verified_names: Vec<&'static str>,
}

/// Incremental watchlist built once after verifying a daemon's base arena so `--serve-kproof`
/// requests whose delta/upgrades touch zero pinned primitives or transitive dependencies can skip
/// redundant full `verify_builtins` re-verification with zero soundness loss.
#[derive(Clone, Debug, Default)]
pub struct BuiltinsPinWatchlist {
    /// Every watched built-in / companion `NameId` present in the base arena PLUS every `NameId`
    /// transitively referenced by those base declarations.
    watched_names: FxHashSet<NameId>,
}

impl BuiltinsPinWatchlist {
    /// Build a complete watchlist from `arena` by collecting every present watched built-in /
    /// companion name and its full transitive dependency closure across `arena.decls`.
    pub fn from_arena(arena: &GlobalArena) -> Self {
        let mut watched_names: FxHashSet<NameId> = FxHashSet::default();
        let mut decl_stack: Vec<DeclId> = Vec::new();
        for &path in WATCHED_STATIC_PATHS {
            if let Some(nid) = arena.lookup_name_path(path) {
                watched_names.insert(nid);
                if let Some(did) = arena.get_decl_id(nid) {
                    decl_stack.push(did);
                }
            }
        }
        let mut seen_decls: FxHashSet<DeclId> = FxHashSet::default();
        let mut expr_stack: Vec<ExprId> = Vec::new();
        let mut seen_exprs: FxHashSet<ExprId> = FxHashSet::default();

        while let Some(did) = decl_stack.pop() {
            if !seen_decls.insert(did) {
                continue;
            }
            let Some(decl) = arena.decls.get(did.0 as usize) else {
                continue;
            };
            watched_names.insert(decl.name());
            push_decl_exprs_and_names(
                decl,
                &mut expr_stack,
                &mut watched_names,
                arena,
                &mut decl_stack,
            );
            while let Some(eid) = expr_stack.pop() {
                if !seen_exprs.insert(eid) {
                    continue;
                }
                let Some(hot) = arena.expr_hot.get(eid.0 as usize) else {
                    continue;
                };
                match hot.tag {
                    ExprTag::Const => {
                        let cname = NameId(hot.a);
                        if watched_names.insert(cname) {
                            if let Some(cdid) = arena.get_decl_id(cname) {
                                decl_stack.push(cdid);
                            }
                        } else if let Some(cdid) = arena.get_decl_id(cname) {
                            if !seen_decls.contains(&cdid) {
                                decl_stack.push(cdid);
                            }
                        }
                    }
                    ExprTag::Proj => {
                        let sname = NameId(hot.a);
                        if watched_names.insert(sname) {
                            if let Some(sdid) = arena.get_decl_id(sname) {
                                decl_stack.push(sdid);
                            }
                        }
                        expr_stack.push(ExprId(hot.c));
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
                    ExprTag::MData => expr_stack.push(ExprId(hot.a)),
                    ExprTag::BVar | ExprTag::Sort | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
                }
            }
        }
        Self { watched_names }
    }

    /// Return `true` iff any declaration added, upgraded, or re-exported by a `.kproof` delta
    /// touches a watched built-in, companion, or transitive dependency of any base built-in.
    pub fn delta_touches_builtins(
        &self,
        arena: &GlobalArena,
        base_decls_len: usize,
        upgraded_indices: &[usize],
        extra_theorems: &[Decl],
    ) -> bool {
        let touches_name = |nid: NameId| -> bool {
            self.watched_names.contains(&nid) || is_pinned_or_companion_name(arena, nid)
        };
        for decl in arena.decls.get(base_decls_len..).unwrap_or(&[]) {
            if touches_name(decl.name()) {
                return true;
            }
        }
        for &idx in upgraded_indices {
            if let Some(decl) = arena.decls.get(idx) {
                if touches_name(decl.name()) {
                    return true;
                }
            }
        }
        for decl in extra_theorems {
            if touches_name(decl.name()) {
                return true;
            }
        }
        false
    }
}

/// Return `true` iff `nid` matches any canonical built-in or structural companion name path.
pub fn is_pinned_or_companion_name(arena: &GlobalArena, nid: NameId) -> bool {
    WATCHED_STATIC_PATHS
        .iter()
        .any(|path| name_matches_str_path(arena, nid, path))
}

fn push_decl_exprs_and_names(
    decl: &Decl,
    expr_stack: &mut Vec<ExprId>,
    watched_names: &mut FxHashSet<NameId>,
    arena: &GlobalArena,
    decl_stack: &mut Vec<DeclId>,
) {
    let mut enqueue_name = |n: NameId| {
        watched_names.insert(n);
        if let Some(did) = arena.get_decl_id(n) {
            decl_stack.push(did);
        }
    };
    match decl {
        Decl::Axiom { ty, .. } | Decl::Quot { ty, .. } => expr_stack.push(*ty),
        Decl::Definition { ty, val, all, .. }
        | Decl::Theorem { ty, val, all, .. }
        | Decl::Opaque { ty, val, all, .. } => {
            expr_stack.push(*ty);
            expr_stack.push(*val);
            for &n in all.iter() {
                enqueue_name(n);
            }
        }
        Decl::Inductive(ind) => {
            expr_stack.push(ind.ty);
            for &n in ind.all.iter().chain(ind.ctors.iter()) {
                enqueue_name(n);
            }
        }
        Decl::Constructor(c) => {
            expr_stack.push(c.ty);
            enqueue_name(c.indep_ind);
        }
        Decl::Recursor(r) => {
            expr_stack.push(r.ty);
            for &n in r.all.iter() {
                enqueue_name(n);
            }
            for rule in r.rules.iter() {
                enqueue_name(rule.ctor);
                expr_stack.push(rule.rhs);
            }
        }
    }
}

const ERR_CODE: &str = "BUILTIN_PIN_VIOLATION";

fn pin_err(msg: impl Into<String>) -> KernelError {
    KernelError::new(ERR_CODE, msg)
}

/// Single-pass lookup index for all watched built-in / companion declarations in `arena`.
/// Detects duplicate declarations under any watched built-in name in one O(N) scan.
struct DeclIndex {
    by_name: FxHashMap<NameId, DeclId>,
}

impl DeclIndex {
    fn build(arena: &GlobalArena) -> Result<Self, KernelError> {
        let mut target_names: FxHashSet<NameId> = FxHashSet::default();
        target_names.reserve(WATCHED_STATIC_PATHS.len());
        for &path in WATCHED_STATIC_PATHS {
            if let Some(nid) = arena.lookup_name_path(path) {
                target_names.insert(nid);
            }
        }
        let mut by_name: FxHashMap<NameId, DeclId> = FxHashMap::default();
        if target_names.is_empty() {
            return Ok(Self { by_name });
        }
        by_name.reserve(target_names.len());
        for (idx, decl) in arena.decls.iter().enumerate() {
            let nid = decl.name();
            if target_names.contains(&nid) && by_name.insert(nid, DeclId(idx as u32)).is_some() {
                return Err(pin_err(format!(
                    "duplicate declaration for pinned built-in `{}`",
                    name_to_string(arena, nid)
                )));
            }
        }
        Ok(Self { by_name })
    }

    fn get_path<'a>(
        &self,
        arena: &'a GlobalArena,
        path: &[&str],
    ) -> Option<(NameId, DeclId, &'a Decl)> {
        let nid = arena.lookup_name_path(path)?;
        let did = *self.by_name.get(&nid)?;
        Some((nid, did, arena.get_decl(did)))
    }

    fn require_path<'a>(
        &self,
        arena: &'a GlobalArena,
        path: &[&str],
        requester: &str,
    ) -> Result<(NameId, DeclId, &'a Decl), KernelError> {
        self.get_path(arena, path).ok_or_else(|| {
            pin_err(format!(
                "`{requester}` requires pinned built-in `{}` to be declared",
                path.join(".")
            ))
        })
    }

    /// Look up any helper declaration (even if dynamically named, e.g., compiler-generated helper),
    /// rejecting duplicate declarations if the helper was not already in `by_name`.
    fn get_or_scan_unique<'a>(
        &self,
        arena: &'a GlobalArena,
        nid: NameId,
    ) -> Result<Option<(DeclId, &'a Decl)>, KernelError> {
        if let Some(&did) = self.by_name.get(&nid) {
            return Ok(Some((did, arena.get_decl(did))));
        }
        let Some(first_did) = arena.get_decl_id(nid) else {
            return Ok(None);
        };
        let mut count = 0usize;
        for decl in &arena.decls {
            if decl.name() == nid {
                count += 1;
                if count > 1 {
                    return Err(pin_err(format!(
                        "duplicate declaration for built-in helper `{}`",
                        name_to_string(arena, nid)
                    )));
                }
            }
        }
        Ok(Some((first_did, arena.get_decl(first_did))))
    }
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

fn is_list_of_const(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    e: ExprId,
    list_n: NameId,
    elem_n: NameId,
) -> bool {
    let Some((f, arg)) = expect_app(arena, e) else {
        return false;
    };
    is_const_with_zero(arena, pool, f, list_n) && is_const_no_levels(arena, arg, elem_n)
}

// ============================================================================
// Core Inductive & Type-Annotation Structural Pinning
// ============================================================================

#[derive(Copy, Clone)]
struct NatFamily {
    nat: NameId,
    zero: NameId,
    succ: NameId,
    rec: Option<NameId>,
}

#[derive(Copy, Clone)]
struct BoolFamily {
    bool_n: NameId,
    false_n: NameId,
    true_n: NameId,
    rec: Option<NameId>,
}

#[derive(Copy, Clone)]
struct ListFamily {
    list: NameId,
    nil: NameId,
    cons: NameId,
}

#[derive(Copy, Clone)]
enum UInt32Repr {
    BitVec {
        u32_n: NameId,
        bitvec_n: NameId,
        fin_n: NameId,
    },
    Fin {
        u32_n: NameId,
        fin_n: NameId,
    },
}

impl UInt32Repr {
    fn u32_name(self) -> NameId {
        match self {
            UInt32Repr::BitVec { u32_n, .. } | UInt32Repr::Fin { u32_n, .. } => u32_n,
        }
    }

    /// Project a `UInt32` expression down to its underlying `Nat` value (`Fin.val`).
    fn project_to_nat(self, tc: &mut TcState<'_>, u32_expr: ExprId) -> ExprId {
        match self {
            UInt32Repr::BitVec {
                u32_n,
                bitvec_n,
                fin_n,
            } => {
                let bv = tc.pool.mk_proj(u32_n, 0, u32_expr);
                let fin = tc.pool.mk_proj(bitvec_n, 0, bv);
                tc.pool.mk_proj(fin_n, 0, fin)
            }
            UInt32Repr::Fin { u32_n, fin_n } => {
                let fin = tc.pool.mk_proj(u32_n, 0, u32_expr);
                tc.pool.mk_proj(fin_n, 0, fin)
            }
        }
    }
}

#[derive(Copy, Clone)]
struct ByteArrayFamily {
    ba_n: NameId,
    arr_n: NameId,
    u8_n: NameId,
    bitvec_n: NameId,
    fin_n: NameId,
    utf8_n: Option<NameId>,
}

#[derive(Copy, Clone)]
enum StringCtorKind {
    OfByteArray {
        ctor_n: NameId,
        ba_n: NameId,
        array_n: NameId,
        u8_n: NameId,
        bitvec_n: NameId,
        fin_n: NameId,
    },
    OfListCtor {
        ctor_n: NameId,
    },
}

fn check_nat_family(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<NatFamily>, KernelError> {
    let nat_decl = idx.get_path(arena, &["Nat"]);
    let zero_decl = idx.get_path(arena, &["Nat", "zero"]);
    let succ_decl = idx.get_path(arena, &["Nat", "succ"]);
    let rec_decl = idx.get_path(arena, &["Nat", "rec"]);

    if nat_decl.is_none() && zero_decl.is_none() && succ_decl.is_none() && rec_decl.is_none() {
        return Ok(None);
    }

    let (nat_n, _, nat_d) = idx.require_path(arena, &["Nat"], "Nat family")?;
    let (zero_n, _, zero_d) = idx.require_path(arena, &["Nat", "zero"], "Nat")?;
    let (succ_n, _, succ_d) = idx.require_path(arena, &["Nat", "succ"], "Nat")?;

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

    let rec_n = if let Some((rn, _, rec_d)) = rec_decl {
        check_nat_rec(arena, pool, nat_n, zero_n, succ_n, rec_d)?;
        Some(rn)
    } else {
        None
    };

    Ok(Some(NatFamily {
        nat: nat_n,
        zero: zero_n,
        succ: succ_n,
        rec: rec_n,
    }))
}

fn check_nat_rec(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    nat_n: NameId,
    zero_n: NameId,
    succ_n: NameId,
    rec_d: &Decl,
) -> Result<(), KernelError> {
    let Decl::Recursor(r) = rec_d else {
        return Err(pin_err("`Nat.rec` must be a recursor of `Nat`"));
    };
    if r.is_unsafe
        || r.k
        || r.level_params.len() != 1
        || r.num_params != 0
        || r.num_indices != 0
        || r.num_motives != 1
        || r.num_minors != 2
        || r.all.as_ref() != [nat_n]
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
    let ty_ok = (|| {
        let (d_m, r1) = expect_forall(arena, r.ty)?;
        let (md, mr) = expect_forall(arena, d_m)?;
        if !is_const_no_levels(arena, md, nat_n) || !is_sort_param(arena, pool, mr, u) {
            return None;
        }
        let (d_z, r2) = expect_forall(arena, r1)?;
        let (zf, za) = expect_app(arena, d_z)?;
        if !is_bvar(arena, zf, 0) || !is_const_no_levels(arena, za, zero_n) {
            return None;
        }
        let (d_s, r3) = expect_forall(arena, r2)?;
        let (s_dom, s_r1) = expect_forall(arena, d_s)?;
        if !is_const_no_levels(arena, s_dom, nat_n) {
            return None;
        }
        let (s_ih, s_ret) = expect_forall(arena, s_r1)?;
        let (ihf, iha) = expect_app(arena, s_ih)?;
        if !is_bvar(arena, ihf, 2) || !is_bvar(arena, iha, 0) {
            return None;
        }
        let (srf, sra) = expect_app(arena, s_ret)?;
        if !is_bvar(arena, srf, 3) {
            return None;
        }
        let (sf, sa) = expect_app(arena, sra)?;
        if !is_const_no_levels(arena, sf, succ_n) || !is_bvar(arena, sa, 1) {
            return None;
        }
        let (d_t, ret) = expect_forall(arena, r3)?;
        if !is_const_no_levels(arena, d_t, nat_n) {
            return None;
        }
        let (rf, ra) = expect_app(arena, ret)?;
        if !is_bvar(arena, rf, 3) || !is_bvar(arena, ra, 0) {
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
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<BoolFamily>, KernelError> {
    let bool_decl = idx.get_path(arena, &["Bool"]);
    let false_decl = idx.get_path(arena, &["Bool", "false"]);
    let true_decl = idx.get_path(arena, &["Bool", "true"]);
    let rec_decl = idx.get_path(arena, &["Bool", "rec"]);

    if bool_decl.is_none() && false_decl.is_none() && true_decl.is_none() && rec_decl.is_none() {
        return Ok(None);
    }

    let (bool_n, _, bool_d) = idx.require_path(arena, &["Bool"], "Bool family")?;
    let (false_n, _, false_d) = idx.require_path(arena, &["Bool", "false"], "Bool")?;
    let (true_n, _, true_d) = idx.require_path(arena, &["Bool", "true"], "Bool")?;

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
                "`{label}` does not match canonical constructor signature `{label} : Bool`"
            )));
        }
    }

    let rec_n = if let Some((rn, _, rec_d)) = rec_decl {
        check_bool_rec(arena, pool, bool_n, false_n, true_n, rec_d)?;
        Some(rn)
    } else {
        None
    };

    Ok(Some(BoolFamily {
        bool_n,
        false_n,
        true_n,
        rec: rec_n,
    }))
}

fn check_bool_rec(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    bool_n: NameId,
    false_n: NameId,
    true_n: NameId,
    rec_d: &Decl,
) -> Result<(), KernelError> {
    let Decl::Recursor(r) = rec_d else {
        return Err(pin_err("`Bool.rec` must be a recursor of `Bool`"));
    };
    if r.is_unsafe
        || r.k
        || r.level_params.len() != 1
        || r.num_params != 0
        || r.num_indices != 0
        || r.num_motives != 1
        || r.num_minors != 2
        || r.all.as_ref() != [bool_n]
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
        let (d_m, r1) = expect_forall(arena, r.ty)?;
        let (md, mr) = expect_forall(arena, d_m)?;
        if !is_const_no_levels(arena, md, bool_n) || !is_sort_param(arena, pool, mr, u) {
            return None;
        }
        let (d_f, r2) = expect_forall(arena, r1)?;
        let (ff, fa) = expect_app(arena, d_f)?;
        if !is_bvar(arena, ff, 0) || !is_const_no_levels(arena, fa, false_n) {
            return None;
        }
        let (d_t, r3) = expect_forall(arena, r2)?;
        let (tf, ta) = expect_app(arena, d_t)?;
        if !is_bvar(arena, tf, 1) || !is_const_no_levels(arena, ta, true_n) {
            return None;
        }
        let (d_x, ret) = expect_forall(arena, r3)?;
        if !is_const_no_levels(arena, d_x, bool_n) {
            return None;
        }
        let (rf, ra) = expect_app(arena, ret)?;
        if !is_bvar(arena, rf, 3) || !is_bvar(arena, ra, 0) {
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
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<ListFamily>, KernelError> {
    let list_decl = idx.get_path(arena, &["List"]);
    let nil_decl = idx.get_path(arena, &["List", "nil"]);
    let cons_decl = idx.get_path(arena, &["List", "cons"]);

    if list_decl.is_none() && nil_decl.is_none() && cons_decl.is_none() {
        return Ok(None);
    }

    let (list_n, _, list_d) = idx.require_path(arena, &["List"], "List family")?;
    let (nil_n, _, nil_d) = idx.require_path(arena, &["List", "nil"], "List")?;
    let (cons_n, _, cons_d) = idx.require_path(arena, &["List", "cons"], "List")?;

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
        return Err(pin_err(
            "`List` must have signature `(α : Type u) -> Type u`",
        ));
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
    let nil_ty_ok = expect_forall(arena, c_nil.ty).is_some_and(|(d, ret)| {
        is_sort_type_param(arena, pool, d, u_nil)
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
        let (d_a, r1) = expect_forall(arena, c_cons.ty)?;
        if !is_sort_type_param(arena, pool, d_a, u_cons) {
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

    Ok(Some(ListFamily {
        list: list_n,
        nil: nil_n,
        cons: cons_n,
    }))
}

fn check_eq_and_quot_family(
    arena: &GlobalArena,
    idx: &DeclIndex,
) -> Result<Option<NameId>, KernelError> {
    let eq_decl = idx.get_path(arena, &["Eq"]);
    let eq_refl_decl = idx.get_path(arena, &["Eq", "refl"]);
    let q_type = idx.get_path(arena, &["Quot"]);
    let q_ctor = idx.get_path(arena, &["Quot", "mk"]);
    let q_lift = idx.get_path(arena, &["Quot", "lift"]);
    let q_ind = idx.get_path(arena, &["Quot", "ind"]);

    let has_any_quot = q_type.is_some() || q_ctor.is_some() || q_lift.is_some() || q_ind.is_some();
    if eq_decl.is_none() && eq_refl_decl.is_none() && !has_any_quot {
        return Ok(None);
    }

    let (eq_n, _, eq_d) = idx.require_path(arena, &["Eq"], "Eq/Quot family")?;
    let Decl::Inductive(eq_ind) = eq_d else {
        return Err(pin_err("`Eq` must be an inductive type"));
    };
    validate_eq_prereq(arena, eq_ind)
        .map_err(|e| pin_err(format!("`Eq` failed pin check: {e}")))?;

    if !has_any_quot {
        return Ok(Some(eq_n));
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

    Ok(Some(eq_n))
}

fn check_type_annotations(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<(), KernelError> {
    for (name, extra_arg) in [
        ("outParam", false),
        ("semiOutParam", false),
        ("optParam", true),
        ("autoParam", true),
    ] {
        let Some((_, _, decl)) = idx.get_path(arena, &[name]) else {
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
// Companion Inductive Validators (`Nat.le`, `Or`, `And`, `PSigma`, `Acc`, `Fin`, `BitVec`)
// ============================================================================

fn check_nat_le_canonical(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    nat_n: NameId,
    succ_n: NameId,
) -> Result<NameId, KernelError> {
    let (le_n, _, le_d) = idx.require_path(arena, &["Nat", "le"], "Nat.le")?;
    let (refl_n, _, refl_d) = idx.require_path(arena, &["Nat", "le", "refl"], "Nat.le")?;
    let (step_n, _, step_d) = idx.require_path(arena, &["Nat", "le", "step"], "Nat.le")?;
    let Decl::Inductive(ind) = le_d else {
        return Err(pin_err("`Nat.le` must be an inductive proposition"));
    };
    let ty_ok = (|| {
        let (d0, r1) = expect_forall(arena, ind.ty)?;
        let (d1, r2) = expect_forall(arena, r1)?;
        if is_const_no_levels(arena, d0, nat_n)
            && is_const_no_levels(arena, d1, nat_n)
            && is_sort_zero(arena, pool, r2)
        {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 1
        || ind.num_indices != 1
        || ind.num_nested != 0
        || !ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [le_n]
        || ind.ctors.as_ref() != [refl_n, step_n]
        || !ty_ok
    {
        return Err(pin_err(
            "`Nat.le` does not match canonical `inductive Nat.le (n : Nat) : Nat -> Prop`",
        ));
    }
    let Decl::Constructor(c_refl) = refl_d else {
        return Err(pin_err("`Nat.le.refl` must be a constructor of `Nat.le`"));
    };
    let refl_ok = (|| {
        let (d0, ret) = expect_forall(arena, c_refl.ty)?;
        if !is_const_no_levels(arena, d0, nat_n) {
            return None;
        }
        let (f1, a2) = expect_app(arena, ret)?;
        let (f0, a1) = expect_app(arena, f1)?;
        if is_const_no_levels(arena, f0, le_n) && is_bvar(arena, a1, 0) && is_bvar(arena, a2, 0) {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if c_refl.is_unsafe
        || c_refl.indep_ind != le_n
        || !c_refl.level_params.is_empty()
        || c_refl.num_params != 1
        || c_refl.num_fields != 0
        || c_refl.cidx != 0
        || !refl_ok
    {
        return Err(pin_err("`Nat.le.refl` does not match canonical signature"));
    }
    let Decl::Constructor(c_step) = step_d else {
        return Err(pin_err("`Nat.le.step` must be a constructor of `Nat.le`"));
    };
    let step_ok = (|| {
        let (dn, r1) = expect_forall(arena, c_step.ty)?;
        let (dm, r2) = expect_forall(arena, r1)?;
        let (dh, ret) = expect_forall(arena, r2)?;
        if !is_const_no_levels(arena, dn, nat_n) || !is_const_no_levels(arena, dm, nat_n) {
            return None;
        }
        let (hf1, ha2) = expect_app(arena, dh)?;
        let (hf0, ha1) = expect_app(arena, hf1)?;
        if !is_const_no_levels(arena, hf0, le_n)
            || !is_bvar(arena, ha1, 1)
            || !is_bvar(arena, ha2, 0)
        {
            return None;
        }
        let (rf1, ra2) = expect_app(arena, ret)?;
        let (rf0, ra1) = expect_app(arena, rf1)?;
        let (sf, sa) = expect_app(arena, ra2)?;
        if is_const_no_levels(arena, rf0, le_n)
            && is_bvar(arena, ra1, 2)
            && is_const_no_levels(arena, sf, succ_n)
            && is_bvar(arena, sa, 1)
        {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if c_step.is_unsafe
        || c_step.indep_ind != le_n
        || !c_step.level_params.is_empty()
        || c_step.num_params != 1
        || c_step.num_fields != 2
        || c_step.cidx != 1
        || !step_ok
    {
        return Err(pin_err("`Nat.le.step` does not match canonical signature"));
    }
    Ok(le_n)
}

fn check_or_and_canonical(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<(NameId, NameId), KernelError> {
    let (or_n, _, or_d) = idx.require_path(arena, &["Or"], "Char")?;
    let (inl_n, _, inl_d) = idx.require_path(arena, &["Or", "inl"], "Or")?;
    let (inr_n, _, inr_d) = idx.require_path(arena, &["Or", "inr"], "Or")?;
    let Decl::Inductive(or_ind) = or_d else {
        return Err(pin_err("`Or` must be an inductive proposition"));
    };
    let or_ty_ok = (|| {
        let (d0, r1) = expect_forall(arena, or_ind.ty)?;
        let (d1, r2) = expect_forall(arena, r1)?;
        if is_sort_zero(arena, pool, d0)
            && is_sort_zero(arena, pool, d1)
            && is_sort_zero(arena, pool, r2)
        {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if or_ind.is_unsafe
        || !or_ind.level_params.is_empty()
        || or_ind.num_params != 2
        || or_ind.num_indices != 0
        || or_ind.all.as_ref() != [or_n]
        || or_ind.ctors.as_ref() != [inl_n, inr_n]
        || !or_ty_ok
    {
        return Err(pin_err("`Or` does not match canonical disjunction"));
    }
    for (decl, cidx, field_bvar, label) in
        [(inl_d, 0u32, 1u32, "Or.inl"), (inr_d, 1u32, 0u32, "Or.inr")]
    {
        let Decl::Constructor(c) = decl else {
            return Err(pin_err(format!("`{label}` must be a constructor of `Or`")));
        };
        let ok = (|| {
            let (da, r1) = expect_forall(arena, c.ty)?;
            let (db, r2) = expect_forall(arena, r1)?;
            let (dh, ret) = expect_forall(arena, r2)?;
            if !is_sort_zero(arena, pool, da)
                || !is_sort_zero(arena, pool, db)
                || !is_bvar(arena, dh, field_bvar)
            {
                return None;
            }
            let (f1, a2) = expect_app(arena, ret)?;
            let (f0, a1) = expect_app(arena, f1)?;
            if is_const_no_levels(arena, f0, or_n) && is_bvar(arena, a1, 2) && is_bvar(arena, a2, 1)
            {
                Some(())
            } else {
                None
            }
        })()
        .is_some();
        if c.is_unsafe
            || c.indep_ind != or_n
            || !c.level_params.is_empty()
            || c.num_params != 2
            || c.num_fields != 1
            || c.cidx != cidx
            || !ok
        {
            return Err(pin_err(format!(
                "`{label}` does not match canonical signature"
            )));
        }
    }

    let (and_n, _, and_d) = idx.require_path(arena, &["And"], "Char")?;
    let (intro_n, _, intro_d) = idx.require_path(arena, &["And", "intro"], "And")?;
    let Decl::Inductive(and_ind) = and_d else {
        return Err(pin_err("`And` must be an inductive proposition"));
    };
    let and_ty_ok = (|| {
        let (d0, r1) = expect_forall(arena, and_ind.ty)?;
        let (d1, r2) = expect_forall(arena, r1)?;
        if is_sort_zero(arena, pool, d0)
            && is_sort_zero(arena, pool, d1)
            && is_sort_zero(arena, pool, r2)
        {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if and_ind.is_unsafe
        || !and_ind.level_params.is_empty()
        || and_ind.num_params != 2
        || and_ind.num_indices != 0
        || and_ind.all.as_ref() != [and_n]
        || and_ind.ctors.as_ref() != [intro_n]
        || !and_ty_ok
    {
        return Err(pin_err("`And` does not match canonical conjunction"));
    }
    let Decl::Constructor(c_intro) = intro_d else {
        return Err(pin_err("`And.intro` must be a constructor of `And`"));
    };
    let intro_ok = (|| {
        let (da, r1) = expect_forall(arena, c_intro.ty)?;
        let (db, r2) = expect_forall(arena, r1)?;
        let (dl, r3) = expect_forall(arena, r2)?;
        let (dr, ret) = expect_forall(arena, r3)?;
        if !is_sort_zero(arena, pool, da)
            || !is_sort_zero(arena, pool, db)
            || !is_bvar(arena, dl, 1)
            || !is_bvar(arena, dr, 1)
        {
            return None;
        }
        let (f1, a2) = expect_app(arena, ret)?;
        let (f0, a1) = expect_app(arena, f1)?;
        if is_const_no_levels(arena, f0, and_n) && is_bvar(arena, a1, 3) && is_bvar(arena, a2, 2) {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if c_intro.is_unsafe
        || c_intro.indep_ind != and_n
        || !c_intro.level_params.is_empty()
        || c_intro.num_params != 2
        || c_intro.num_fields != 2
        || c_intro.cidx != 0
        || !intro_ok
    {
        return Err(pin_err("`And.intro` does not match canonical signature"));
    }
    Ok((or_n, and_n))
}

fn check_psigma_canonical(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<(NameId, NameId), KernelError> {
    let (ps_n, _, ps_d) = idx.require_path(arena, &["PSigma"], "PSigma")?;
    let (mk_n, _, mk_d) = idx.require_path(arena, &["PSigma", "mk"], "PSigma")?;
    let Decl::Inductive(ind) = ps_d else {
        return Err(pin_err("`PSigma` must be an inductive structure"));
    };
    if ind.is_unsafe
        || ind.level_params.len() != 2
        || ind.num_params != 2
        || ind.num_indices != 0
        || ind.num_nested != 0
        || ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [ps_n]
        || ind.ctors.as_ref() != [mk_n]
    {
        return Err(pin_err(
            "`PSigma` metadata does not match canonical structure",
        ));
    }
    let u = ind.level_params[0];
    let v = ind.level_params[1];
    let ty_ok = (|| {
        let (da, r1) = expect_forall(arena, ind.ty)?;
        if !is_sort_param(arena, pool, da, u) {
            return None;
        }
        let (db, _ret) = expect_forall(arena, r1)?;
        let (b_dom, b_ret) = expect_forall(arena, db)?;
        if is_bvar(arena, b_dom, 0) && is_sort_param(arena, pool, b_ret, v) {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if !ty_ok {
        return Err(pin_err("`PSigma` type does not match canonical signature"));
    }
    let Decl::Constructor(c_mk) = mk_d else {
        return Err(pin_err("`PSigma.mk` must be a constructor of `PSigma`"));
    };
    if c_mk.is_unsafe
        || c_mk.indep_ind != ps_n
        || c_mk.level_params.len() != 2
        || c_mk.num_params != 2
        || c_mk.num_fields != 2
        || c_mk.cidx != 0
    {
        return Err(pin_err(
            "`PSigma.mk` metadata does not match canonical signature",
        ));
    }
    Ok((ps_n, mk_n))
}

/// Strictly pin canonical `Acc`, `Acc.intro`, and non-K `Acc.rec` (closing CRITICAL-1).
fn check_acc_canonical<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
) -> Result<(NameId, NameId, NameId), KernelError> {
    let (acc_n, _, acc_d) = idx.require_path(arena, &["Acc"], "Acc")?;
    let (intro_n, _, intro_d) = idx.require_path(arena, &["Acc", "intro"], "Acc")?;
    let (rec_n, _, rec_d) = idx.require_path(arena, &["Acc", "rec"], "Acc")?;

    let Decl::Inductive(ind) = acc_d else {
        return Err(pin_err("`Acc` must be an inductive proposition"));
    };
    if ind.is_unsafe
        || ind.level_params.len() != 1
        || ind.num_params != 2
        || ind.num_indices != 1
        || ind.num_nested != 0
        || !ind.is_rec
        || ind.all.as_ref() != [acc_n]
        || ind.ctors.as_ref() != [intro_n]
    {
        return Err(pin_err(
            "`Acc` does not match canonical `inductive Acc.{u} {α : Sort u} (r : α -> α -> Prop) : α -> Prop`",
        ));
    }
    let u = ind.level_params[0];
    let acc_ty_ok = (|| {
        let (da, r1) = expect_forall(arena, ind.ty)?;
        if !is_sort_param(arena, pool, da, u) {
            return None;
        }
        let (dr, r2) = expect_forall(arena, r1)?;
        let (dr0, dr1) = expect_forall(arena, dr)?;
        let (dr2, dr_ret) = expect_forall(arena, dr1)?;
        if !is_bvar(arena, dr0, 0) || !is_bvar(arena, dr2, 1) || !is_sort_zero(arena, pool, dr_ret)
        {
            return None;
        }
        let (dx, ret) = expect_forall(arena, r2)?;
        if is_bvar(arena, dx, 1) && is_sort_zero(arena, pool, ret) {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if !acc_ty_ok {
        return Err(pin_err(
            "`Acc` type does not match canonical accessibility predicate",
        ));
    }

    let Decl::Constructor(c_intro) = intro_d else {
        return Err(pin_err("`Acc.intro` must be a constructor of `Acc`"));
    };
    if c_intro.is_unsafe
        || c_intro.indep_ind != acc_n
        || c_intro.level_params.len() != 1
        || c_intro.num_params != 2
        || c_intro.num_fields != 2
        || c_intro.cidx != 0
    {
        return Err(pin_err(
            "`Acc.intro` metadata does not match canonical `Acc.intro`",
        ));
    }
    let ui = c_intro.level_params[0];
    let intro_ty_ok = (|| {
        let (da, r1) = expect_forall(arena, c_intro.ty)?;
        if !is_sort_param(arena, pool, da, ui) {
            return None;
        }
        let (dr, r2) = expect_forall(arena, r1)?;
        let (dr0, dr1) = expect_forall(arena, dr)?;
        let (dr2, dr_ret) = expect_forall(arena, dr1)?;
        if !is_bvar(arena, dr0, 0) || !is_bvar(arena, dr2, 1) || !is_sort_zero(arena, pool, dr_ret)
        {
            return None;
        }
        let (dx, r3) = expect_forall(arena, r2)?;
        if !is_bvar(arena, dx, 1) {
            return None;
        }
        // `h : ∀ (y : α), r y x -> Acc r y`
        let (dh, ret) = expect_forall(arena, r3)?;
        let (dy, dh1) = expect_forall(arena, dh)?;
        if !is_bvar(arena, dy, 2) {
            return None;
        }
        let (dryx, dh_ret) = expect_forall(arena, dh1)?;
        let (ry, rx) = expect_app(arena, dryx)?;
        let (rf, ry_arg) = expect_app(arena, ry)?;
        if !is_bvar(arena, rf, 2) || !is_bvar(arena, ry_arg, 0) || !is_bvar(arena, rx, 1) {
            return None;
        }
        let (af2, aa2) = expect_app(arena, dh_ret)?;
        let (af1, aa1) = expect_app(arena, af2)?;
        let (af0, aa0) = expect_app(arena, af1)?;
        if !is_const_with_param(arena, pool, af0, acc_n, ui)
            || !is_bvar(arena, aa0, 4)
            || !is_bvar(arena, aa1, 3)
            || !is_bvar(arena, aa2, 1)
        {
            return None;
        }
        // Return `Acc α r x`
        let (rf2, ra2) = expect_app(arena, ret)?;
        let (rf1, ra1) = expect_app(arena, rf2)?;
        let (rf0, ra0) = expect_app(arena, rf1)?;
        if is_const_with_param(arena, pool, rf0, acc_n, ui)
            && is_bvar(arena, ra0, 3)
            && is_bvar(arena, ra1, 2)
            && is_bvar(arena, ra2, 1)
        {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if !intro_ty_ok {
        return Err(pin_err(
            "`Acc.intro` type does not match canonical signature",
        ));
    }

    let Decl::Recursor(r) = rec_d else {
        return Err(pin_err("`Acc.rec` must be a recursor of `Acc`"));
    };
    if r.is_unsafe
        || r.k
        || r.level_params.len() != 2
        || r.num_params != 2
        || r.num_indices != 1
        || r.num_motives != 1
        || r.num_minors != 1
        || r.all.as_ref() != [acc_n]
        || r.rules.len() != 1
        || r.rules[0].ctor != intro_n
        || r.rules[0].nfields != 2
    {
        return Err(pin_err(
            "`Acc.rec` metadata does not match canonical non-K `Acc.rec`",
        ));
    }

    // Symbolically verify `Acc.rec` iota rule at level `(1, 1)` (`Type 0 -> Type 0`):
    // `Acc.rec α r C step x (Acc.intro α r x h) ≡ step x h (fun y hr => Acc.rec α r C step y (h y hr))`
    let saved = tc.local_ctx.len();
    let l1 = tc.pool.levels.mk_succ(LevelId::ZERO);
    let type0 = tc.pool.mk_sort(l1);
    let prop = tc.pool.mk_sort(LevelId::ZERO);
    let fv_alpha = tc.local_ctx.push_local(type0, BinderInfo::Default);
    let va = tc.pool.mk_fvar(fv_alpha);
    let r_ty_inner = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, va, prop, BinderInfo::Default);
    let r_ty = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, va, r_ty_inner, BinderInfo::Default);
    let fv_r = tc.local_ctx.push_local(r_ty, BinderInfo::Default);
    let vr = tc.pool.mk_fvar(fv_r);
    let acc_c = tc.pool.mk_const(acc_n, &[l1]);
    let acc_a = tc.pool.mk_app(acc_c, va);
    let acc_ar = tc.pool.mk_app(acc_a, vr);
    let b0 = tc.pool.mk_bvar(0);
    let acc_ar_b0 = tc.pool.mk_app(acc_ar, b0);
    let mot_inner = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, acc_ar_b0, type0, BinderInfo::Default);
    let mot_ty = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, va, mot_inner, BinderInfo::Default);
    let fv_mot = tc.local_ctx.push_local(mot_ty, BinderInfo::Default);
    let vmot = tc.pool.mk_fvar(fv_mot);
    let fv_x = tc.local_ctx.push_local(va, BinderInfo::Default);
    let vx = tc.pool.mk_fvar(fv_x);

    // `h : ∀ (y : α), r y x -> Acc α r y`
    let ry_b0 = tc.pool.mk_app(vr, b0);
    let ryx = tc.pool.mk_app(ry_b0, vx);
    let b1 = tc.pool.mk_bvar(1);
    let acc_ar_b1 = tc.pool.mk_app(acc_ar, b1);
    let h_inner = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, ryx, acc_ar_b1, BinderInfo::Default);
    let h_ty = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, va, h_inner, BinderInfo::Default);
    let fv_h = tc.local_ctx.push_local(h_ty, BinderInfo::Default);
    let vh = tc.pool.mk_fvar(fv_h);

    // `step` type instantiated from `Acc.rec.{1, 1} α r mot`
    let rec_c = tc.pool.mk_const(rec_n, &[l1, l1]);
    let rec_a = tc.pool.mk_app(rec_c, va);
    let rec_ar = tc.pool.mk_app(rec_a, vr);
    let rec_arm = tc.pool.mk_app(rec_ar, vmot);
    let rec_arm_ty = infer_type(env, tc, rec_arm)
        .and_then(|t| whnf(env, tc, t))
        .map_err(|e| pin_err(format!("`Acc.rec` type check failed: {e}")))?;
    let Some((step_ty, _)) = pool_expect_forall(&tc.pool, rec_arm_ty) else {
        tc.local_ctx.pop_to(saved);
        return Err(pin_err("`Acc.rec` minor premise type is malformed"));
    };
    let fv_step = tc.local_ctx.push_local(step_ty, BinderInfo::Default);
    let vstep = tc.pool.mk_fvar(fv_step);

    let intro_c = tc.pool.mk_const(intro_n, &[l1]);
    let intro_a = tc.pool.mk_app(intro_c, va);
    let intro_ar = tc.pool.mk_app(intro_a, vr);
    let intro_arx = tc.pool.mk_app(intro_ar, vx);
    let acc_pf = tc.pool.mk_app(intro_arx, vh);

    let rec_arms = tc.pool.mk_app(rec_arm, vstep);
    let rec_armsx = tc.pool.mk_app(rec_arms, vx);
    let lhs = tc.pool.mk_app(rec_armsx, acc_pf);

    // RHS: `step x h (fun (y : α) (hr : r y x) => Acc.rec α r mot step y (h y hr))`
    let hy = tc.pool.mk_app(vh, b1);
    let hyhr = tc.pool.mk_app(hy, b0);
    let rec_y = tc.pool.mk_app(rec_arms, b1);
    let rec_call = tc.pool.mk_app(rec_y, hyhr);
    let ih_lam_inner = tc
        .pool
        .mk_lam(NameId::ANONYMOUS, ryx, rec_call, BinderInfo::Default);
    let ih_lam = tc
        .pool
        .mk_lam(NameId::ANONYMOUS, va, ih_lam_inner, BinderInfo::Default);
    let step_x = tc.pool.mk_app(vstep, vx);
    let step_xh = tc.pool.mk_app(step_x, vh);
    let rhs = tc.pool.mk_app(step_xh, ih_lam);

    let ok = def_eq_ok(env, tc, lhs, rhs);
    tc.local_ctx.pop_to(saved);
    if !ok {
        return Err(pin_err(
            "`Acc.rec` violates canonical accessibility iota reduction rule",
        ));
    }
    Ok((acc_n, intro_n, rec_n))
}

// ============================================================================
// Pure Non-Native Kernel Verification Helpers
// ============================================================================

fn pool_expect_forall(
    pool: &crate::kernel::expr_pool::ExprPool<'_>,
    e: ExprId,
) -> Option<(ExprId, ExprId)> {
    let clean = pool.strip_mdata(e);
    let hot = pool.get_expr(clean)?;
    if hot.tag == ExprTag::ForallE {
        Some((ExprId(hot.a), ExprId(hot.b)))
    } else {
        None
    }
}

fn is_prop_type<'a>(env: &KernelEnv<'a>, tc: &mut TcState<'a>, ty: ExprId) -> bool {
    let Ok(sort_ty) = infer_type(env, tc, ty).and_then(|s| whnf(env, tc, s)) else {
        return false;
    };
    let clean = tc.pool.strip_mdata(sort_ty);
    let Some(hot) = tc.pool.get_expr(clean) else {
        return false;
    };
    if hot.tag != ExprTag::Sort {
        return false;
    }
    let lvl = tc.pool.levels.simplify(LevelId(hot.a));
    tc.pool.levels.is_zero(lvl)
}

fn def_eq_ok<'a>(env: &KernelEnv<'a>, tc: &mut TcState<'a>, lhs: ExprId, rhs: ExprId) -> bool {
    is_def_eq(env, tc, lhs, rhs).unwrap_or(false)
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

fn check_bool_bin_truth_table<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    op_expr: ExprId,
    false_n: NameId,
    true_n: NameId,
    expected: [(bool, bool, bool); 4],
    label: &str,
) -> Result<(), KernelError> {
    let f_c = tc.pool.mk_const(false_n, &[]);
    let t_c = tc.pool.mk_const(true_n, &[]);
    for (a, b, exp) in expected {
        let ea = if a { t_c } else { f_c };
        let eb = if b { t_c } else { f_c };
        let op_ea = tc.pool.mk_app(op_expr, ea);
        let call = tc.pool.mk_app(op_ea, eb);
        let got = eval_whnf_to_bool(env, tc, call, false_n, true_n)
            .map_err(|e| pin_err(format!("`{label}` evaluation error: {e}")))?;
        if got != Some(exp) {
            return Err(pin_err(format!(
                "`{label}` failed truth-table check ({a}, {b}): expected {exp}, got {got:?}"
            )));
        }
    }
    Ok(())
}

/// Extracted `Bool.rec` conditional branch from WHNF (`dite`, `ite`, `Bool.casesOn`, `Bool.rec`).
struct BoolBranch {
    major: ExprId,
    false_branch: ExprId,
    true_branch: ExprId,
}

/// Reduce `expr` to WHNF and extract a canonical `Bool.rec` branch split.
/// If `Bool.rec` has trailing arguments (e.g. `dite`'s `h.reflects_decide : b.Reflects P`),
/// verifies every trailing binder of both `minor_false` and `minor_true` lives strictly in `Prop`
/// (`Sort 0`) and instantiates them with fresh local `FVar`s (so proof irrelevance applies).
fn extract_bool_branch<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    expr: ExprId,
    bool_rec_n: NameId,
) -> Result<Option<BoolBranch>, KernelError> {
    let reduced = whnf(env, tc, expr)?;
    let clean = tc.pool.strip_mdata(reduced);
    let mut spine = Vec::new();
    let head = unwrap_app_spine_into(&tc.pool, clean, &mut spine)?;
    let Some(hot) = tc.pool.get_expr(head) else {
        return Ok(None);
    };
    if hot.tag != ExprTag::Const || NameId(hot.a) != bool_rec_n || spine.len() < 4 {
        return Ok(None);
    }
    let mut false_branch = spine[1];
    let mut true_branch = spine[2];
    let major = spine[3];
    let extra_count = spine.len() - 4;
    if extra_count > 0 {
        for _ in 0..extra_count {
            let f_ty = infer_type(env, tc, false_branch).and_then(|t| whnf(env, tc, t))?;
            let Some((f_dom, _)) = pool_expect_forall(&tc.pool, f_ty) else {
                return Ok(None);
            };
            if !is_prop_type(env, tc, f_dom) {
                return Ok(None);
            }
            let fv_f = tc.local_ctx.push_local(f_dom, BinderInfo::Default);
            let ef = tc.pool.mk_fvar(fv_f);
            false_branch = tc.pool.mk_app(false_branch, ef);

            let t_ty = infer_type(env, tc, true_branch).and_then(|t| whnf(env, tc, t))?;
            let Some((t_dom, _)) = pool_expect_forall(&tc.pool, t_ty) else {
                return Ok(None);
            };
            if !is_prop_type(env, tc, t_dom) {
                return Ok(None);
            }
            let fv_t = tc.local_ctx.push_local(t_dom, BinderInfo::Default);
            let et = tc.pool.mk_fvar(fv_t);
            true_branch = tc.pool.mk_app(true_branch, et);
        }
    }
    Ok(Some(BoolBranch {
        major,
        false_branch,
        true_branch,
    }))
}

/// Check whether `expr` equals `expected` either directly (`is_def_eq`) or across both branches of
/// a canonical `Bool.rec` wrapper (such as Lean 4.36.0's `Nat.eager n := if n == n then n else n`).
fn expr_always_eq<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    expr: ExprId,
    expected: ExprId,
    bool_rec_n: Option<NameId>,
) -> bool {
    if def_eq_ok(env, tc, expr, expected) {
        return true;
    }
    let Some(brec) = bool_rec_n else {
        return false;
    };
    let saved = tc.local_ctx.len();
    let ok = match extract_bool_branch(env, tc, expr, brec) {
        Ok(Some(br)) => {
            def_eq_ok(env, tc, br.false_branch, expected)
                && def_eq_ok(env, tc, br.true_branch, expected)
        }
        _ => false,
    };
    tc.local_ctx.pop_to(saved);
    ok
}

fn call1(tc: &mut TcState<'_>, f_n: NameId, a: ExprId) -> ExprId {
    let f = tc.pool.mk_const(f_n, &[]);
    tc.pool.mk_app(f, a)
}

fn call2(tc: &mut TcState<'_>, f_n: NameId, a: ExprId, b: ExprId) -> ExprId {
    let f = tc.pool.mk_const(f_n, &[]);
    let fa = tc.pool.mk_app(f, a);
    tc.pool.mk_app(fa, b)
}

fn app2(tc: &mut TcState<'_>, f: ExprId, a: ExprId, b: ExprId) -> ExprId {
    let fa = tc.pool.mk_app(f, a);
    tc.pool.mk_app(fa, b)
}

fn const_l0_app(tc: &mut TcState<'_>, f_n: NameId, a: ExprId) -> ExprId {
    let f = tc.pool.mk_const(f_n, &[LevelId::ZERO]);
    tc.pool.mk_app(f, a)
}

/// Populate `ParallelEnv` metadata ONLY for inductives (and `Eq`/`Quot`) in the transitive
/// dependency closure of present watched built-ins, avoiding an O(all_inductives) scan on `Lean`.
fn populate_scoped_parallel_env_metadata(arena: &GlobalArena, penv: &ParallelEnv) {
    let mut decl_stack: Vec<DeclId> = Vec::new();
    for &path in WATCHED_STATIC_PATHS {
        if let Some(nid) = arena.lookup_name_path(path) {
            if let Some(did) = arena.get_decl_id(nid) {
                decl_stack.push(did);
            }
        }
    }
    let mut seen_decls: FxHashSet<DeclId> = FxHashSet::default();
    let mut expr_stack: Vec<ExprId> = Vec::new();
    let mut seen_exprs: FxHashSet<ExprId> = FxHashSet::default();
    let mut dummy_names: FxHashSet<NameId> = FxHashSet::default();

    while let Some(did) = decl_stack.pop() {
        if !seen_decls.insert(did) {
            continue;
        }
        let Some(decl) = arena.decls.get(did.0 as usize) else {
            continue;
        };
        match decl {
            Decl::Inductive(ind) => {
                if !ind.is_unsafe {
                    publish_inductive_meta(arena, penv, did, ind);
                }
            }
            Decl::Quot { name, kind, .. } => {
                let _ = penv.publish_quot(*kind, *name, did);
            }
            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Constructor(_) | Decl::Recursor(_) => {}
        }
        push_decl_exprs_and_names(
            decl,
            &mut expr_stack,
            &mut dummy_names,
            arena,
            &mut decl_stack,
        );
        while let Some(eid) = expr_stack.pop() {
            if !seen_exprs.insert(eid) {
                continue;
            }
            let Some(hot) = arena.expr_hot.get(eid.0 as usize) else {
                continue;
            };
            match hot.tag {
                ExprTag::Const => {
                    if let Some(cdid) = arena.get_decl_id(NameId(hot.a)) {
                        if !seen_decls.contains(&cdid) {
                            decl_stack.push(cdid);
                        }
                    }
                }
                ExprTag::Proj => {
                    if let Some(sdid) = arena.get_decl_id(NameId(hot.a)) {
                        if !seen_decls.contains(&sdid) {
                            decl_stack.push(sdid);
                        }
                    }
                    expr_stack.push(ExprId(hot.c));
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
                ExprTag::MData => expr_stack.push(ExprId(hot.a)),
                ExprTag::BVar | ExprTag::Sort | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
            }
        }
    }
}

fn publish_inductive_meta(
    arena: &GlobalArena,
    penv: &ParallelEnv,
    did: DeclId,
    ind: &crate::types::InductiveInfo,
) {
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
        arena
            .get_decl_id(ind.ctors[0])
            .and_then(|cid| match arena.decls.get(cid.0 as usize) {
                Some(Decl::Constructor(c)) => Some(c.num_fields),
                _ => None,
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

// ============================================================================
// Pure Symbolic Verification for All 14 Kernel-Accelerated `Nat.*` Operators
// ============================================================================

/// Kind of binary fuel/WF recursion step check for `Nat.div` / `Nat.modCore`.
#[derive(Copy, Clone, Eq, PartialEq)]
enum DivModKind {
    Div,
    Mod,
}

/// Symbolically verify a fuel-recursive `Nat.div` or `Nat.modCore` function `op_n`:
/// - `op_n a 0 ≡ (0 for Div, a for Mod)`.
/// - `op_n a (succ b)` reduces to:
///   (1) a 5-arg fuel helper `go (y : Nat) (hy : Prop) (fuel : Nat) (x : Nat) (hfuel : Prop) : Nat`
///   called with `(succ b, _, succ a, a, _)`, whose `go vy vhy (succ vf) vx vhf` unfolds to
///   `Bool.rec` on `Nat.ble vy vx` with false branch `≡ 0` (Div) / `vx` (Mod) and true branch
///   `≡ Nat.add (go vy vhy vf (Nat.sub vx vy) _) 1` (Div) / `go vy vhy vf (Nat.sub vx vy) _` (Mod);
///   (2) direct canonical `Nat.rec` fuel recurrence on `fuel ≡ succ a` with the same step equation;
///   (3) canonical `Acc.rec` (with `Acc`/`Acc.intro`/`Acc.rec` strictly pinned) on `index ≡ a`
///   with `minor` satisfying the exact same step equation.
#[allow(clippy::too_many_arguments)]
fn verify_div_or_mod_core<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    op_n: NameId,
    kind: DivModKind,
    label: &str,
) -> Result<(), KernelError> {
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let zero_c = tc.pool.mk_const(nat.zero, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);
    let one_c = tc.pool.mk_app(succ_c, zero_c);

    let fv_a = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let fv_b = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let var_a = tc.pool.mk_fvar(fv_a);
    let var_b = tc.pool.mk_fvar(fv_b);
    let succ_a = tc.pool.mk_app(succ_c, var_a);
    let succ_b = tc.pool.mk_app(succ_c, var_b);

    // 1. Symbolic zero-divisor base case: `div a 0 ≡ 0`, `modCore a 0 ≡ a`.
    let expected_zero = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => var_a,
    };
    let lhs_zero = call2(tc, op_n, var_a, zero_c);
    if !def_eq_ok(env, tc, lhs_zero, expected_zero) {
        tc.local_ctx.pop_to(saved);
        return Err(pin_err(format!(
            "`{label}` violates symbolic zero-divisor equation"
        )));
    }

    // 2. Path A (Lean 4.36.0): canonical 5-arg fuel helper (`Nat.div.go` / `Nat.modCore.go`).
    //    Check `op_n a (succ b) ≡ go (succ b) vhy (succ a) a vhfuel` AND symbolically verify
    //    `go vy vhy (succ vf) vx vhf`!
    let go_path: &[&str] = match kind {
        DivModKind::Div => &["Nat", "div", "go"],
        DivModKind::Mod => &["Nat", "modCore", "go"],
    };
    if let Some((
        go_n,
        _,
        Decl::Definition {
            level_params,
            ty: go_ty,
            safety: DefinitionSafety::Safe,
            ..
        },
    )) = idx.get_path(arena, go_path)
    {
        if level_params.is_empty()
            && verify_div_mod_fuel_go(
                env, tc, nat, bool_rec_n, add_n, sub_n, ble_n, go_n, *go_ty, one_c, kind,
            )?
            && verify_div_mod_calls_fuel_go(env, tc, op_n, go_n, *go_ty, var_a, succ_a, succ_b)?
        {
            tc.local_ctx.pop_to(saved);
            return Ok(());
        }
    }

    // 3. Inspect WHNF of `op_n a (succ b)` for direct `Nat.rec` or canonical `Acc.rec`.
    let call_pos = call2(tc, op_n, var_a, succ_b);
    let w_pos = whnf(env, tc, call_pos)?;
    let clean_pos = tc.pool.strip_mdata(w_pos);
    let mut spine = Vec::new();
    let head = unwrap_app_spine_into(&tc.pool, clean_pos, &mut spine)?;
    let Some(hot) = tc.pool.get_expr(head) else {
        tc.local_ctx.pop_to(saved);
        return Err(pin_err(format!(
            "`{label}` positive-divisor body is not a recognized canonical recursion"
        )));
    };
    if hot.tag != ExprTag::Const {
        tc.local_ctx.pop_to(saved);
        return Err(pin_err(format!(
            "`{label}` positive-divisor body does not reduce to a canonical recursive call"
        )));
    }
    let head_n = NameId(hot.a);

    // Path B: direct canonical `Nat.rec` fuel recurrence on `fuel ≡ succ a`.
    if nat.rec == Some(head_n) && spine.len() >= 5 {
        let minor_succ = spine[2];
        let fuel_arg = spine[3];
        let x_arg = spine[4];
        if expr_always_eq(env, tc, fuel_arg, succ_a, Some(bool_rec_n))
            && def_eq_ok(env, tc, x_arg, var_a)
            && verify_div_mod_nat_rec_step(
                env, tc, nat, bool_rec_n, add_n, sub_n, ble_n, minor_succ, succ_b, one_c, kind,
            )?
        {
            tc.local_ctx.pop_to(saved);
            return Ok(());
        }
    }

    // Path C: canonical `Acc.rec` (strictly pinning `Acc`/`Acc.intro`/`Acc.rec` first!).
    if name_matches_str_path(arena, head_n, &["Acc", "rec"]) && spine.len() == 6 {
        let (_, _, acc_rec_n) = check_acc_canonical(arena, idx, pool, env, tc)?;
        if head_n == acc_rec_n
            && def_eq_ok(env, tc, spine[4], var_a)
            && verify_div_mod_acc_step(
                env, tc, nat, bool_rec_n, add_n, sub_n, ble_n, spine[3], succ_b, one_c, kind,
            )?
        {
            tc.local_ctx.pop_to(saved);
            return Ok(());
        }
    }

    tc.local_ctx.pop_to(saved);
    Err(pin_err(format!(
        "`{label}` does not satisfy a symbolically verifiable fuel-recursive or canonical well-founded equation"
    )))
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_calls_fuel_go<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    op_n: NameId,
    go_n: NameId,
    go_ty: ExprId,
    var_a: ExprId,
    succ_a: ExprId,
    succ_b: ExprId,
) -> Result<bool, KernelError> {
    let saved = tc.local_ctx.len();
    let ty0 = whnf(env, tc, go_ty)?;
    let Some((_, r1)) = pool_expect_forall(&tc.pool, ty0) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let r1_i = tc.pool.instantiate_bvar0(r1, succ_b);
    let ty1 = whnf(env, tc, r1_i)?;
    let Some((d_hy, r2)) = pool_expect_forall(&tc.pool, ty1) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !is_prop_type(env, tc, d_hy) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_hy = tc.local_ctx.push_local(d_hy, BinderInfo::Default);
    let vhy = tc.pool.mk_fvar(fv_hy);

    let r2_i = tc.pool.instantiate_bvar0(r2, vhy);
    let ty2 = whnf(env, tc, r2_i)?;
    let Some((_, r3)) = pool_expect_forall(&tc.pool, ty2) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let r3_i = tc.pool.instantiate_bvar0(r3, succ_a);
    let ty3 = whnf(env, tc, r3_i)?;
    let Some((_, r4)) = pool_expect_forall(&tc.pool, ty3) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let r4_i = tc.pool.instantiate_bvar0(r4, var_a);
    let ty4 = whnf(env, tc, r4_i)?;
    let Some((d_hfuel, _)) = pool_expect_forall(&tc.pool, ty4) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !is_prop_type(env, tc, d_hfuel) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_hfuel = tc.local_ctx.push_local(d_hfuel, BinderInfo::Default);
    let vhfuel = tc.pool.mk_fvar(fv_hfuel);

    let lhs = call2(tc, op_n, var_a, succ_b);
    let e0 = tc.pool.mk_const(go_n, &[]);
    let e1 = tc.pool.mk_app(e0, succ_b);
    let e2 = tc.pool.mk_app(e1, vhy);
    let e3 = tc.pool.mk_app(e2, succ_a);
    let e4 = tc.pool.mk_app(e3, var_a);
    let rhs = tc.pool.mk_app(e4, vhfuel);
    let ok = def_eq_ok(env, tc, lhs, rhs);
    tc.local_ctx.pop_to(saved);
    Ok(ok)
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_fuel_go<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    go_n: NameId,
    go_ty: ExprId,
    one_c: ExprId,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let zero_c = tc.pool.mk_const(nat.zero, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);

    // Telescope: `∀ (y : Nat) (hy : Hy y) (fuel : Nat) (x : Nat) (hfuel : Hfuel y hy fuel x), Nat`
    let ty0 = whnf(env, tc, go_ty)?;
    let Some((d_y, r1)) = pool_expect_forall(&tc.pool, ty0) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !def_eq_ok(env, tc, d_y, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_y = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let vy = tc.pool.mk_fvar(fv_y);

    let r1_i = tc.pool.instantiate_bvar0(r1, vy);
    let ty1 = whnf(env, tc, r1_i)?;
    let Some((d_hy, r2)) = pool_expect_forall(&tc.pool, ty1) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !is_prop_type(env, tc, d_hy) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_hy = tc.local_ctx.push_local(d_hy, BinderInfo::Default);
    let vhy = tc.pool.mk_fvar(fv_hy);

    let r2_i = tc.pool.instantiate_bvar0(r2, vhy);
    let ty2 = whnf(env, tc, r2_i)?;
    let Some((d_fuel, r3)) = pool_expect_forall(&tc.pool, ty2) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !def_eq_ok(env, tc, d_fuel, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_f = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let vf = tc.pool.mk_fvar(fv_f);
    let succ_vf = tc.pool.mk_app(succ_c, vf);

    // Inspect `r3` at `fuel = succ vf` (for LHS) and `fuel = vf` (for recursive call RHS).
    let r3_succ = tc.pool.instantiate_bvar0(r3, succ_vf);
    let ty3_s = whnf(env, tc, r3_succ)?;
    let Some((d_x, r4_s)) = pool_expect_forall(&tc.pool, ty3_s) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !def_eq_ok(env, tc, d_x, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_x = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let vx = tc.pool.mk_fvar(fv_x);

    let r4_si = tc.pool.instantiate_bvar0(r4_s, vx);
    let ty4_s = whnf(env, tc, r4_si)?;
    let Some((d_hfuel, ret_ty)) = pool_expect_forall(&tc.pool, ty4_s) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !is_prop_type(env, tc, d_hfuel) || !def_eq_ok(env, tc, ret_ty, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_hfuel = tc.local_ctx.push_local(d_hfuel, BinderInfo::Default);
    let vhfuel = tc.pool.mk_fvar(fv_hfuel);

    // Proof term type for recursive call `go vy vhy vf (Nat.sub vx vy) h_next`.
    let x_sub_y = call2(tc, sub_n, vx, vy);
    let r3_prev = tc.pool.instantiate_bvar0(r3, vf);
    let ty3_p = whnf(env, tc, r3_prev)?;
    let Some((_, r4_p)) = pool_expect_forall(&tc.pool, ty3_p) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let r4_pi = tc.pool.instantiate_bvar0(r4_p, x_sub_y);
    let ty4_p = whnf(env, tc, r4_pi)?;
    let Some((d_hnext, _)) = pool_expect_forall(&tc.pool, ty4_p) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !is_prop_type(env, tc, d_hnext) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_hnext = tc.local_ctx.push_local(d_hnext, BinderInfo::Default);
    let vhnext = tc.pool.mk_fvar(fv_hnext);

    let mk_go = |tc: &mut TcState<'_>, fuel: ExprId, x: ExprId, hf: ExprId| -> ExprId {
        let e0 = tc.pool.mk_const(go_n, &[]);
        let e1 = tc.pool.mk_app(e0, vy);
        let e2 = tc.pool.mk_app(e1, vhy);
        let e3 = tc.pool.mk_app(e2, fuel);
        let e4 = tc.pool.mk_app(e3, x);
        tc.pool.mk_app(e4, hf)
    };

    let lhs = mk_go(tc, succ_vf, vx, vhfuel);
    let Some(br) = extract_bool_branch(env, tc, lhs, bool_rec_n)? else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let expected_cond = call2(tc, ble_n, vy, vx);
    if !def_eq_ok(env, tc, br.major, expected_cond) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }

    let expected_false = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => vx,
    };
    if !def_eq_ok(env, tc, br.false_branch, expected_false) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }

    let rec_call = mk_go(tc, vf, x_sub_y, vhnext);
    let true_ok = match kind {
        DivModKind::Mod => def_eq_ok(env, tc, br.true_branch, rec_call),
        DivModKind::Div => {
            let rhs_succ = tc.pool.mk_app(succ_c, rec_call);
            let rhs_add1 = add_n.map(|an| call2(tc, an, rec_call, one_c));
            let rhs_1add = add_n.map(|an| call2(tc, an, one_c, rec_call));
            def_eq_ok(env, tc, br.true_branch, rhs_succ)
                || rhs_add1.is_some_and(|r| def_eq_ok(env, tc, br.true_branch, r))
                || rhs_1add.is_some_and(|r| def_eq_ok(env, tc, br.true_branch, r))
        }
    };
    tc.local_ctx.pop_to(saved);
    Ok(true_ok)
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_nat_rec_step<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    minor_succ: ExprId,
    vy: ExprId,
    one_c: ExprId,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let zero_c = tc.pool.mk_const(nat.zero, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);

    let mty0 = infer_type(env, tc, minor_succ).and_then(|t| whnf(env, tc, t))?;
    let Some((d_f, r1)) = pool_expect_forall(&tc.pool, mty0) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !def_eq_ok(env, tc, d_f, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_f = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let vf = tc.pool.mk_fvar(fv_f);

    let r1_i = tc.pool.instantiate_bvar0(r1, vf);
    let mty1 = whnf(env, tc, r1_i)?;
    let Some((d_ih, r2)) = pool_expect_forall(&tc.pool, mty1) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let fv_ih = tc.local_ctx.push_local(d_ih, BinderInfo::Default);
    let vih = tc.pool.mk_fvar(fv_ih);

    let r2_i = tc.pool.instantiate_bvar0(r2, vih);
    let mty2 = whnf(env, tc, r2_i)?;
    let Some((d_x, r3)) = pool_expect_forall(&tc.pool, mty2) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !def_eq_ok(env, tc, d_x, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_x = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let vx = tc.pool.mk_fvar(fv_x);

    let step_f = tc.pool.mk_app(minor_succ, vf);
    let step_fih = tc.pool.mk_app(step_f, vih);
    let mut lhs = tc.pool.mk_app(step_fih, vx);

    // Optional `Prop` proof argument `hfuel`.
    let r3_i = tc.pool.instantiate_bvar0(r3, vx);
    let mty3 = whnf(env, tc, r3_i)?;
    if let Some((d_hq, _)) = pool_expect_forall(&tc.pool, mty3) {
        if !is_prop_type(env, tc, d_hq) {
            tc.local_ctx.pop_to(saved);
            return Ok(false);
        }
        let fv_hq = tc.local_ctx.push_local(d_hq, BinderInfo::Default);
        let vhq = tc.pool.mk_fvar(fv_hq);
        lhs = tc.pool.mk_app(lhs, vhq);
    }

    // Build `ih (Nat.sub vx vy) [hp : Prop]`.
    let x_sub_y = call2(tc, sub_n, vx, vy);
    let ih_ty = whnf(env, tc, d_ih)?;
    let Some((ih_dx, ih_r1)) = pool_expect_forall(&tc.pool, ih_ty) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !def_eq_ok(env, tc, ih_dx, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let mut rec_call = tc.pool.mk_app(vih, x_sub_y);
    let ih_r1_i = tc.pool.instantiate_bvar0(ih_r1, x_sub_y);
    let ih_ty1 = whnf(env, tc, ih_r1_i)?;
    if let Some((d_hp, _)) = pool_expect_forall(&tc.pool, ih_ty1) {
        if !is_prop_type(env, tc, d_hp) {
            tc.local_ctx.pop_to(saved);
            return Ok(false);
        }
        let fv_hp = tc.local_ctx.push_local(d_hp, BinderInfo::Default);
        let vhp = tc.pool.mk_fvar(fv_hp);
        rec_call = tc.pool.mk_app(rec_call, vhp);
    }

    let Some(br) = extract_bool_branch(env, tc, lhs, bool_rec_n)? else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let expected_cond = call2(tc, ble_n, vy, vx);
    if !def_eq_ok(env, tc, br.major, expected_cond) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let expected_false = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => vx,
    };
    if !def_eq_ok(env, tc, br.false_branch, expected_false) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let true_ok = match kind {
        DivModKind::Mod => def_eq_ok(env, tc, br.true_branch, rec_call),
        DivModKind::Div => {
            let rhs_succ = tc.pool.mk_app(succ_c, rec_call);
            let rhs_add1 = add_n.map(|an| call2(tc, an, rec_call, one_c));
            let rhs_1add = add_n.map(|an| call2(tc, an, one_c, rec_call));
            def_eq_ok(env, tc, br.true_branch, rhs_succ)
                || rhs_add1.is_some_and(|r| def_eq_ok(env, tc, br.true_branch, r))
                || rhs_1add.is_some_and(|r| def_eq_ok(env, tc, br.true_branch, r))
        }
    };
    tc.local_ctx.pop_to(saved);
    Ok(true_ok)
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_acc_step<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    minor: ExprId,
    vy: ExprId,
    one_c: ExprId,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let zero_c = tc.pool.mk_const(nat.zero, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);

    // `minor : ∀ (x : Nat) (h_acc : ∀ y, r y x -> Acc r y) (ih : ∀ y, r y x -> Nat), Nat`
    let ty0 = infer_type(env, tc, minor).and_then(|t| whnf(env, tc, t))?;
    let Some((d_x, r1)) = pool_expect_forall(&tc.pool, ty0) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !def_eq_ok(env, tc, d_x, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_x = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let vx = tc.pool.mk_fvar(fv_x);

    let r1_i = tc.pool.instantiate_bvar0(r1, vx);
    let ty1 = whnf(env, tc, r1_i)?;
    let Some((d_hacc, r2)) = pool_expect_forall(&tc.pool, ty1) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !is_prop_type(env, tc, d_hacc) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_hacc = tc.local_ctx.push_local(d_hacc, BinderInfo::Default);
    let vhacc = tc.pool.mk_fvar(fv_hacc);

    let r2_i = tc.pool.instantiate_bvar0(r2, vhacc);
    let ty2 = whnf(env, tc, r2_i)?;
    let Some((d_ih, _)) = pool_expect_forall(&tc.pool, ty2) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let fv_ih = tc.local_ctx.push_local(d_ih, BinderInfo::Default);
    let vih = tc.pool.mk_fvar(fv_ih);

    let m_x = tc.pool.mk_app(minor, vx);
    let m_xh = tc.pool.mk_app(m_x, vhacc);
    let lhs = tc.pool.mk_app(m_xh, vih);

    let x_sub_y = call2(tc, sub_n, vx, vy);
    let ih_ty = whnf(env, tc, d_ih)?;
    let Some((ih_dx, ih_r1)) = pool_expect_forall(&tc.pool, ih_ty) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !def_eq_ok(env, tc, ih_dx, nat_c) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let ih_r1_i = tc.pool.instantiate_bvar0(ih_r1, x_sub_y);
    let ih_ty1 = whnf(env, tc, ih_r1_i)?;
    let Some((d_hr, _)) = pool_expect_forall(&tc.pool, ih_ty1) else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    if !is_prop_type(env, tc, d_hr) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let fv_hr = tc.local_ctx.push_local(d_hr, BinderInfo::Default);
    let vhr = tc.pool.mk_fvar(fv_hr);
    let ih_sub = tc.pool.mk_app(vih, x_sub_y);
    let rec_call = tc.pool.mk_app(ih_sub, vhr);

    let Some(br) = extract_bool_branch(env, tc, lhs, bool_rec_n)? else {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    };
    let expected_cond = call2(tc, ble_n, vy, vx);
    if !def_eq_ok(env, tc, br.major, expected_cond) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let expected_false = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => vx,
    };
    if !def_eq_ok(env, tc, br.false_branch, expected_false) {
        tc.local_ctx.pop_to(saved);
        return Ok(false);
    }
    let true_ok = match kind {
        DivModKind::Mod => def_eq_ok(env, tc, br.true_branch, rec_call),
        DivModKind::Div => {
            let rhs_succ = tc.pool.mk_app(succ_c, rec_call);
            let rhs_add1 = add_n.map(|an| call2(tc, an, rec_call, one_c));
            let rhs_1add = add_n.map(|an| call2(tc, an, one_c, rec_call));
            def_eq_ok(env, tc, br.true_branch, rhs_succ)
                || rhs_add1.is_some_and(|r| def_eq_ok(env, tc, br.true_branch, r))
                || rhs_1add.is_some_and(|r| def_eq_ok(env, tc, br.true_branch, r))
        }
    };
    tc.local_ctx.pop_to(saved);
    Ok(true_ok)
}

/// Extracted binary-recursion step harness for `Nat.gcd` and `Nat.bitwise` (supporting BOTH
/// Lean 4.36.0 `WellFounded.Nat.fix` -> `Nat.rec` fuel recursion AND pre-4.20 canonical `Acc.rec`).
enum PairRecHarness {
    /// `PSigma.mk Nat (fun _ => Nat) a b` packed argument.
    PSigma {
        step_prefix: ExprId, // already applied to `(fuel, ih)` or `(h_acc, ih)`? No: `fun q hq => ...`
        ih_fvar: ExprId,
        ih_ty: ExprId,
        psigma_mk: ExprId, // `PSigma.mk.{1, 1} Nat (fun _ => Nat)`
        needs_hq_prop: bool,
        is_acc: bool,
    },
    /// Curried `(a, b)` argument (`index = a`, extra arg `b`).
    Curried {
        step_prefix: ExprId, // applied to `(fuel, ih)` -> `fun m [hm] n => ...` or `(minor)` -> `fun m h_acc ih n => ...`
        ih_fvar: ExprId,
        ih_ty: ExprId,
        needs_hq_prop: bool,
        is_acc: bool,
    },
}

impl PairRecHarness {
    /// Evaluate the step body at symbolic pair `(m, n)`.
    fn eval_step<'a>(
        &self,
        env: &KernelEnv<'a>,
        tc: &mut TcState<'a>,
        m: ExprId,
        n: ExprId,
    ) -> Result<Option<ExprId>, KernelError> {
        match *self {
            PairRecHarness::PSigma {
                step_prefix,
                psigma_mk,
                needs_hq_prop,
                is_acc,
                ih_fvar,
                ..
            } => {
                let pm = tc.pool.mk_app(psigma_mk, m);
                let pair = tc.pool.mk_app(pm, n);
                if is_acc {
                    // `step_prefix` is `minor : ∀ q (h_acc : Prop) (ih : ...), Nat`
                    let s1 = tc.pool.mk_app(step_prefix, pair);
                    let ty1 = infer_type(env, tc, s1).and_then(|t| whnf(env, tc, t))?;
                    let Some((d_hacc, _)) = pool_expect_forall(&tc.pool, ty1) else {
                        return Ok(None);
                    };
                    if !is_prop_type(env, tc, d_hacc) {
                        return Ok(None);
                    }
                    let fv_hacc = tc.local_ctx.push_local(d_hacc, BinderInfo::Default);
                    let vhacc = tc.pool.mk_fvar(fv_hacc);
                    let s2 = tc.pool.mk_app(s1, vhacc);
                    Ok(Some(tc.pool.mk_app(s2, ih_fvar)))
                } else {
                    let s1 = tc.pool.mk_app(step_prefix, pair);
                    if needs_hq_prop {
                        let ty1 = infer_type(env, tc, s1).and_then(|t| whnf(env, tc, t))?;
                        let Some((d_hq, _)) = pool_expect_forall(&tc.pool, ty1) else {
                            return Ok(None);
                        };
                        if !is_prop_type(env, tc, d_hq) {
                            return Ok(None);
                        }
                        let fv_hq = tc.local_ctx.push_local(d_hq, BinderInfo::Default);
                        let vhq = tc.pool.mk_fvar(fv_hq);
                        Ok(Some(tc.pool.mk_app(s1, vhq)))
                    } else {
                        Ok(Some(s1))
                    }
                }
            }
            PairRecHarness::Curried {
                step_prefix,
                needs_hq_prop,
                is_acc,
                ih_fvar,
                ..
            } => {
                if is_acc {
                    let s1 = tc.pool.mk_app(step_prefix, m);
                    let ty1 = infer_type(env, tc, s1).and_then(|t| whnf(env, tc, t))?;
                    let Some((d_hacc, _)) = pool_expect_forall(&tc.pool, ty1) else {
                        return Ok(None);
                    };
                    if !is_prop_type(env, tc, d_hacc) {
                        return Ok(None);
                    }
                    let fv_hacc = tc.local_ctx.push_local(d_hacc, BinderInfo::Default);
                    let vhacc = tc.pool.mk_fvar(fv_hacc);
                    let s2 = tc.pool.mk_app(s1, vhacc);
                    let s3 = tc.pool.mk_app(s2, ih_fvar);
                    Ok(Some(tc.pool.mk_app(s3, n)))
                } else {
                    let mut cur = tc.pool.mk_app(step_prefix, m);
                    if needs_hq_prop {
                        let ty1 = infer_type(env, tc, cur).and_then(|t| whnf(env, tc, t))?;
                        let Some((d_hq, _)) = pool_expect_forall(&tc.pool, ty1) else {
                            return Ok(None);
                        };
                        if !is_prop_type(env, tc, d_hq) {
                            return Ok(None);
                        }
                        let fv_hq = tc.local_ctx.push_local(d_hq, BinderInfo::Default);
                        let vhq = tc.pool.mk_fvar(fv_hq);
                        cur = tc.pool.mk_app(cur, vhq);
                    }
                    Ok(Some(tc.pool.mk_app(cur, n)))
                }
            }
        }
    }

    /// Construct the symbolic recursive call `ih (m', n')` (with fresh `Prop` proof arg).
    fn call_ih<'a>(
        &self,
        env: &KernelEnv<'a>,
        tc: &mut TcState<'a>,
        m_next: ExprId,
        n_next: ExprId,
    ) -> Result<Option<ExprId>, KernelError> {
        match *self {
            PairRecHarness::PSigma {
                ih_fvar,
                ih_ty,
                psigma_mk,
                ..
            } => {
                let pm = tc.pool.mk_app(psigma_mk, m_next);
                let pair = tc.pool.mk_app(pm, n_next);
                let ty0 = whnf(env, tc, ih_ty)?;
                let Some((_, r1)) = pool_expect_forall(&tc.pool, ty0) else {
                    return Ok(None);
                };
                let r1_i = tc.pool.instantiate_bvar0(r1, pair);
                let ty1 = whnf(env, tc, r1_i)?;
                let Some((d_hp, _)) = pool_expect_forall(&tc.pool, ty1) else {
                    return Ok(None);
                };
                if !is_prop_type(env, tc, d_hp) {
                    return Ok(None);
                }
                let fv_hp = tc.local_ctx.push_local(d_hp, BinderInfo::Default);
                let vhp = tc.pool.mk_fvar(fv_hp);
                let c1 = tc.pool.mk_app(ih_fvar, pair);
                Ok(Some(tc.pool.mk_app(c1, vhp)))
            }
            PairRecHarness::Curried { ih_fvar, ih_ty, .. } => {
                let ty0 = whnf(env, tc, ih_ty)?;
                let Some((_, r1)) = pool_expect_forall(&tc.pool, ty0) else {
                    return Ok(None);
                };
                let r1_i = tc.pool.instantiate_bvar0(r1, m_next);
                let ty1 = whnf(env, tc, r1_i)?;
                let Some((d_hp, _)) = pool_expect_forall(&tc.pool, ty1) else {
                    return Ok(None);
                };
                if !is_prop_type(env, tc, d_hp) {
                    return Ok(None);
                }
                let fv_hp = tc.local_ctx.push_local(d_hp, BinderInfo::Default);
                let vhp = tc.pool.mk_fvar(fv_hp);
                let c1 = tc.pool.mk_app(ih_fvar, m_next);
                let c2 = tc.pool.mk_app(c1, vhp);
                Ok(Some(tc.pool.mk_app(c2, n_next)))
            }
        }
    }
}

/// Extract a canonical `Nat.rec` fuel harness (Lean 4.36.0 `WellFounded.Nat.fix`) or canonical
/// `Acc.rec` harness from `WHNF(expr)` where `expr` is called on symbolic `(var_a, var_b)`.
/// Guarantees the fuel/index measure is strictly `var_a` (`fuel ≡ Nat.succ var_a`, so `fuel = 0`
/// is mathematically unreachable whenever every recursive step strictly decreases the 1st coordinate).
#[allow(clippy::too_many_arguments)]
fn extract_pair_rec_harness<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    bool_rec_n: Option<NameId>,
    expr: ExprId,
    var_a: ExprId,
    var_b: ExprId,
) -> Result<Option<PairRecHarness>, KernelError> {
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);
    let succ_a = tc.pool.mk_app(succ_c, var_a);

    let reduced = whnf(env, tc, expr)?;
    let clean = tc.pool.strip_mdata(reduced);
    let mut spine = Vec::new();
    let head = unwrap_app_spine_into(&tc.pool, clean, &mut spine)?;
    let Some(hot) = tc.pool.get_expr(head) else {
        return Ok(None);
    };
    if hot.tag != ExprTag::Const {
        return Ok(None);
    }
    let head_n = NameId(hot.a);

    // Helper: check if `arg` equals `PSigma.mk.{1,1} Nat (fun _ => Nat) var_a var_b` (after pinning `PSigma`).
    let check_psigma_pair = |pool: &mut LevelPool<'_>,
                             tc: &mut TcState<'a>,
                             arg: ExprId|
     -> Result<Option<ExprId>, KernelError> {
        let Ok((_, ps_mk_n)) = check_psigma_canonical(arena, idx, pool) else {
            return Ok(None);
        };
        let l1 = tc.pool.levels.mk_succ(LevelId::ZERO);
        let mk_c = tc.pool.mk_const(ps_mk_n, &[l1, l1]);
        let const_nat = tc
            .pool
            .mk_lam(NameId::ANONYMOUS, nat_c, nat_c, BinderInfo::Default);
        let mk_nat = tc.pool.mk_app(mk_c, nat_c);
        let psigma_mk = tc.pool.mk_app(mk_nat, const_nat);
        let p_a = tc.pool.mk_app(psigma_mk, var_a);
        let expected_pair = tc.pool.mk_app(p_a, var_b);
        if def_eq_ok(env, tc, arg, expected_pair) {
            Ok(Some(psigma_mk))
        } else {
            Ok(None)
        }
    };

    // Case 1: `Nat.rec` fuel recursion (`WellFounded.Nat.fix` style).
    if nat.rec == Some(head_n) && spine.len() >= 5 {
        let minor_succ = spine[2];
        let fuel_arg = spine[3];
        if !expr_always_eq(env, tc, fuel_arg, succ_a, bool_rec_n) {
            return Ok(None);
        }
        // Check `minor_succ : ∀ (fuel : Nat) (ih : ih_ty) ...`
        let mty0 = infer_type(env, tc, minor_succ).and_then(|t| whnf(env, tc, t))?;
        let Some((d_f, r1)) = pool_expect_forall(&tc.pool, mty0) else {
            return Ok(None);
        };
        if !def_eq_ok(env, tc, d_f, nat_c) {
            return Ok(None);
        }
        let fv_f = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let vf = tc.pool.mk_fvar(fv_f);
        let r1_i = tc.pool.instantiate_bvar0(r1, vf);
        let mty1 = whnf(env, tc, r1_i)?;
        let Some((d_ih, _)) = pool_expect_forall(&tc.pool, mty1) else {
            return Ok(None);
        };
        let fv_ih = tc.local_ctx.push_local(d_ih, BinderInfo::Default);
        let vih = tc.pool.mk_fvar(fv_ih);
        let s1 = tc.pool.mk_app(minor_succ, vf);
        let step_prefix = tc.pool.mk_app(s1, vih);

        // Subcase 1a: `PSigma` pair in `spine[4]` (with optional `Prop` proof in `spine[5]`).
        if let Some(psigma_mk) = check_psigma_pair(pool, tc, spine[4])? {
            let needs_hq_prop = if spine.len() == 6 {
                let h_ty = infer_type(env, tc, spine[5])?;
                if !is_prop_type(env, tc, h_ty) {
                    return Ok(None);
                }
                true
            } else if spine.len() == 5 {
                false
            } else {
                return Ok(None);
            };
            return Ok(Some(PairRecHarness::PSigma {
                step_prefix,
                ih_fvar: vih,
                ih_ty: d_ih,
                psigma_mk,
                needs_hq_prop,
                is_acc: false,
            }));
        }

        // Subcase 1b: curried `spine[4] ≡ var_a`, optional `Prop` proof, last arg `var_b`.
        if def_eq_ok(env, tc, spine[4], var_a) {
            if spine.len() == 7 && def_eq_ok(env, tc, spine[6], var_b) {
                let h_ty = infer_type(env, tc, spine[5])?;
                if !is_prop_type(env, tc, h_ty) {
                    return Ok(None);
                }
                return Ok(Some(PairRecHarness::Curried {
                    step_prefix,
                    ih_fvar: vih,
                    ih_ty: d_ih,
                    needs_hq_prop: true,
                    is_acc: false,
                }));
            } else if spine.len() == 6 && def_eq_ok(env, tc, spine[5], var_b) {
                return Ok(Some(PairRecHarness::Curried {
                    step_prefix,
                    ih_fvar: vih,
                    ih_ty: d_ih,
                    needs_hq_prop: false,
                    is_acc: false,
                }));
            }
        }
    }

    // Case 2: Canonical `Acc.rec` (pre-4.20 Lean 4 `WellFounded.fix`).
    if name_matches_str_path(arena, head_n, &["Acc", "rec"]) && spine.len() >= 6 {
        let (_, _, acc_rec_n) = check_acc_canonical(arena, idx, pool, env, tc)?;
        if head_n != acc_rec_n {
            return Ok(None);
        }
        let minor = spine[3];
        let index = spine[4];
        // Inspect `minor : ∀ q (h_acc : Prop) (ih : ih_ty), ...`
        let mty0 = infer_type(env, tc, minor).and_then(|t| whnf(env, tc, t))?;
        let Some((d_q, r1)) = pool_expect_forall(&tc.pool, mty0) else {
            return Ok(None);
        };
        let fv_q = tc.local_ctx.push_local(d_q, BinderInfo::Default);
        let vq = tc.pool.mk_fvar(fv_q);
        let r1_i = tc.pool.instantiate_bvar0(r1, vq);
        let mty1 = whnf(env, tc, r1_i)?;
        let Some((d_hacc, r2)) = pool_expect_forall(&tc.pool, mty1) else {
            return Ok(None);
        };
        if !is_prop_type(env, tc, d_hacc) {
            return Ok(None);
        }
        let fv_hacc = tc.local_ctx.push_local(d_hacc, BinderInfo::Default);
        let vhacc = tc.pool.mk_fvar(fv_hacc);
        let r2_i = tc.pool.instantiate_bvar0(r2, vhacc);
        let mty2 = whnf(env, tc, r2_i)?;
        let Some((d_ih, _)) = pool_expect_forall(&tc.pool, mty2) else {
            return Ok(None);
        };
        // Note: `d_ih` may mention `vq` in `r y vq`! We need an `ih` whose relation proof arg
        // is instantiated per-call; for `Acc.rec` we only use `ih` inside `eval_step` with a
        // fresh `ih` created for the specific `(m, n)`? Even cleaner: check `d_ih` is independent
        // of `vhacc` (always true for `Acc.rec`: `ih : ∀ y, r y q -> motive y`), and instantiate
        // `r2` on `m_pair` inside `verify_gcd`/`verify_bitwise`? Actually, wait: `d_ih` depends on
        // `q`! So for `Acc.rec`, let's verify directly in a dedicated small branch below using
        // fresh `(fv_m, fv_n)` where `q` IS `⟨succ m, n⟩`!
        let _ = d_ih;
        if spine.len() == 6 {
            if let Some(psigma_mk) = check_psigma_pair(pool, tc, index)? {
                let fv_ih_placeholder = tc.pool.mk_fvar(fv_q);
                return Ok(Some(PairRecHarness::PSigma {
                    step_prefix: minor,
                    ih_fvar: fv_ih_placeholder,
                    ih_ty: d_q,
                    psigma_mk,
                    needs_hq_prop: false,
                    is_acc: true,
                }));
            }
        } else if spine.len() == 7
            && def_eq_ok(env, tc, index, var_a)
            && def_eq_ok(env, tc, spine[6], var_b)
        {
            let fv_ih_placeholder = tc.pool.mk_fvar(fv_q);
            return Ok(Some(PairRecHarness::Curried {
                step_prefix: minor,
                ih_fvar: fv_ih_placeholder,
                ih_ty: d_q,
                needs_hq_prop: false,
                is_acc: true,
            }));
        }
    }

    Ok(None)
}

/// Evaluate `Acc.rec`'s `minor` at concrete symbolic `q_val` (creating the properly typed `ih` for
/// that exact `q_val`) and return `(step_result, ih_fvar, ih_ty)`.
fn eval_acc_minor_at<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    minor: ExprId,
    q_val: ExprId,
    extra_b: Option<ExprId>,
) -> Result<Option<(ExprId, ExprId, ExprId)>, KernelError> {
    let s1 = tc.pool.mk_app(minor, q_val);
    let ty1 = infer_type(env, tc, s1).and_then(|t| whnf(env, tc, t))?;
    let Some((d_hacc, r2)) = pool_expect_forall(&tc.pool, ty1) else {
        return Ok(None);
    };
    if !is_prop_type(env, tc, d_hacc) {
        return Ok(None);
    }
    let fv_hacc = tc.local_ctx.push_local(d_hacc, BinderInfo::Default);
    let vhacc = tc.pool.mk_fvar(fv_hacc);
    let r2_i = tc.pool.instantiate_bvar0(r2, vhacc);
    let ty2 = whnf(env, tc, r2_i)?;
    let Some((d_ih, _)) = pool_expect_forall(&tc.pool, ty2) else {
        return Ok(None);
    };
    let fv_ih = tc.local_ctx.push_local(d_ih, BinderInfo::Default);
    let vih = tc.pool.mk_fvar(fv_ih);
    let s2 = tc.pool.mk_app(s1, vhacc);
    let mut res = tc.pool.mk_app(s2, vih);
    if let Some(b) = extra_b {
        res = tc.pool.mk_app(res, b);
    }
    Ok(Some((res, vih, d_ih)))
}

#[allow(clippy::too_many_arguments)]
fn verify_gcd_symbolic<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    bool_rec_n: Option<NameId>,
    mod_n: NameId,
    gcd_n: NameId,
) -> Result<(), KernelError> {
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let zero_c = tc.pool.mk_const(nat.zero, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);

    let fv_a = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let fv_b = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let var_a = tc.pool.mk_fvar(fv_a);
    let var_b = tc.pool.mk_fvar(fv_b);
    let succ_a = tc.pool.mk_app(succ_c, var_a);

    let call = call2(tc, gcd_n, var_a, var_b);
    let Some(harness) = extract_pair_rec_harness(
        arena, idx, pool, env, tc, nat, bool_rec_n, call, var_a, var_b,
    )?
    else {
        tc.local_ctx.pop_to(saved);
        return Err(pin_err(
            "`Nat.gcd` does not match a symbolically verifiable fuel-recursive or canonical `Acc.rec` Euclidean recursion",
        ));
    };

    let b_mod_sa = call2(tc, mod_n, var_b, succ_a);
    let ok = match harness {
        PairRecHarness::PSigma {
            step_prefix,
            psigma_mk,
            is_acc: true,
            ..
        } => {
            let p0 = app2(tc, psigma_mk, zero_c, var_b);
            let base_ok = match eval_acc_minor_at(env, tc, step_prefix, p0, None)? {
                Some((res, _, _)) => def_eq_ok(env, tc, res, var_b),
                None => false,
            };
            let ps = app2(tc, psigma_mk, succ_a, var_b);
            let step_ok = match eval_acc_minor_at(env, tc, step_prefix, ps, None)? {
                Some((res, vih, ih_ty)) => {
                    let h = PairRecHarness::PSigma {
                        step_prefix,
                        ih_fvar: vih,
                        ih_ty,
                        psigma_mk,
                        needs_hq_prop: false,
                        is_acc: true,
                    };
                    match h.call_ih(env, tc, b_mod_sa, succ_a)? {
                        Some(expected) => def_eq_ok(env, tc, res, expected),
                        None => false,
                    }
                }
                None => false,
            };
            base_ok && step_ok
        }
        PairRecHarness::Curried {
            step_prefix,
            is_acc: true,
            ..
        } => {
            let base_ok = match eval_acc_minor_at(env, tc, step_prefix, zero_c, Some(var_b))? {
                Some((res, _, _)) => def_eq_ok(env, tc, res, var_b),
                None => false,
            };
            let step_ok = match eval_acc_minor_at(env, tc, step_prefix, succ_a, Some(var_b))? {
                Some((res, vih, ih_ty)) => {
                    let h = PairRecHarness::Curried {
                        step_prefix,
                        ih_fvar: vih,
                        ih_ty,
                        needs_hq_prop: false,
                        is_acc: true,
                    };
                    match h.call_ih(env, tc, b_mod_sa, succ_a)? {
                        Some(expected) => def_eq_ok(env, tc, res, expected),
                        None => false,
                    }
                }
                None => false,
            };
            base_ok && step_ok
        }
        h @ PairRecHarness::PSigma { .. } | h @ PairRecHarness::Curried { .. } => {
            let base_ok = match h.eval_step(env, tc, zero_c, var_b)? {
                Some(res) => def_eq_ok(env, tc, res, var_b),
                None => false,
            };
            let step_ok = match (
                h.eval_step(env, tc, succ_a, var_b)?,
                h.call_ih(env, tc, b_mod_sa, succ_a)?,
            ) {
                (Some(res), Some(expected)) => def_eq_ok(env, tc, res, expected),
                _ => false,
            };
            base_ok && step_ok
        }
    };

    tc.local_ctx.pop_to(saved);
    if !ok {
        return Err(pin_err(
            "`Nat.gcd` step functional violates canonical Euclidean equations (`gcd 0 b = b`, `gcd (succ a) b = gcd (b % succ a) (succ a)`)",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_bitwise_symbolic<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    bf: BoolFamily,
    bool_rec_n: NameId,
    add_n: NameId,
    div_n: NameId,
    mod_n: NameId,
    beq_n: NameId,
    bw_n: NameId,
) -> Result<(), KernelError> {
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let zero_c = tc.pool.mk_const(nat.zero, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);
    let one_c = tc.pool.mk_app(succ_c, zero_c);
    let two_c = tc.pool.mk_app(succ_c, one_c);
    let bool_c = tc.pool.mk_const(bf.bool_n, &[]);
    let false_c = tc.pool.mk_const(bf.false_n, &[]);
    let true_c = tc.pool.mk_const(bf.true_n, &[]);

    let b2b = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, bool_c, bool_c, BinderInfo::Default);
    let b2b2b = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, bool_c, b2b, BinderInfo::Default);
    let fv_f = tc.local_ctx.push_local(b2b2b, BinderInfo::Default);
    let vf = tc.pool.mk_fvar(fv_f);
    let fv_a = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let fv_b = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let var_a = tc.pool.mk_fvar(fv_a);
    let var_b = tc.pool.mk_fvar(fv_b);
    let succ_a = tc.pool.mk_app(succ_c, var_a);
    let succ_b = tc.pool.mk_app(succ_c, var_b);

    let bw_c = tc.pool.mk_const(bw_n, &[]);
    let bw_f = tc.pool.mk_app(bw_c, vf);
    let bw_fa = tc.pool.mk_app(bw_f, var_a);
    let call = tc.pool.mk_app(bw_fa, var_b);

    let Some(harness) = extract_pair_rec_harness(
        arena,
        idx,
        pool,
        env,
        tc,
        nat,
        Some(bool_rec_n),
        call,
        var_a,
        var_b,
    )?
    else {
        tc.local_ctx.pop_to(saved);
        return Err(pin_err(
            "`Nat.bitwise` does not match a symbolically verifiable fuel-recursive or canonical `Acc.rec` binary recursion",
        ));
    };

    let f_ft = {
        let f_f = tc.pool.mk_app(vf, false_c);
        tc.pool.mk_app(f_f, true_c)
    };
    let f_tf = {
        let f_t = tc.pool.mk_app(vf, true_c);
        tc.pool.mk_app(f_t, false_c)
    };
    let sa_div_2 = call2(tc, div_n, succ_a, two_c);
    let sb_div_2 = call2(tc, div_n, succ_b, two_c);
    let sa_mod_2 = call2(tc, mod_n, succ_a, two_c);
    let sb_mod_2 = call2(tc, mod_n, succ_b, two_c);
    let bit1_a = call2(tc, beq_n, sa_mod_2, one_c);
    let bit1_b = call2(tc, beq_n, one_c, sa_mod_2);
    let bit2_a = call2(tc, beq_n, sb_mod_2, one_c);
    let bit2_b = call2(tc, beq_n, one_c, sb_mod_2);
    let cond_aa = {
        let t = tc.pool.mk_app(vf, bit1_a);
        tc.pool.mk_app(t, bit2_a)
    };
    let cond_bb = {
        let t = tc.pool.mk_app(vf, bit1_b);
        tc.pool.mk_app(t, bit2_b)
    };

    let check_eq1 = |tc: &mut TcState<'a>, res: ExprId| -> Result<bool, KernelError> {
        let Some(br) = extract_bool_branch(env, tc, res, bool_rec_n)? else {
            return Ok(false);
        };
        Ok(def_eq_ok(env, tc, br.major, f_ft)
            && def_eq_ok(env, tc, br.false_branch, zero_c)
            && def_eq_ok(env, tc, br.true_branch, var_b))
    };
    let check_eq2 = |tc: &mut TcState<'a>, res: ExprId| -> Result<bool, KernelError> {
        let Some(br) = extract_bool_branch(env, tc, res, bool_rec_n)? else {
            return Ok(false);
        };
        Ok(def_eq_ok(env, tc, br.major, f_tf)
            && def_eq_ok(env, tc, br.false_branch, zero_c)
            && def_eq_ok(env, tc, br.true_branch, succ_a))
    };
    let check_eq3 =
        |tc: &mut TcState<'a>, res: ExprId, r_rec: ExprId| -> Result<bool, KernelError> {
            let Some(br) = extract_bool_branch(env, tc, res, bool_rec_n)? else {
                return Ok(false);
            };
            let cond_ok =
                def_eq_ok(env, tc, br.major, cond_aa) || def_eq_ok(env, tc, br.major, cond_bb);
            let r_plus_r = call2(tc, add_n, r_rec, r_rec);
            let r_plus_r_plus_1 = call2(tc, add_n, r_plus_r, one_c);
            let succ_2r = tc.pool.mk_app(succ_c, r_plus_r);
            let false_ok = def_eq_ok(env, tc, br.false_branch, r_plus_r);
            let true_ok = def_eq_ok(env, tc, br.true_branch, r_plus_r_plus_1)
                || def_eq_ok(env, tc, br.true_branch, succ_2r);
            Ok(cond_ok && false_ok && true_ok)
        };

    let ok = match harness {
        PairRecHarness::PSigma {
            step_prefix,
            psigma_mk,
            is_acc: true,
            ..
        } => {
            let p1 = app2(tc, psigma_mk, zero_c, var_b);
            let ok1 = match eval_acc_minor_at(env, tc, step_prefix, p1, None)? {
                Some((res, _, _)) => check_eq1(tc, res)?,
                None => false,
            };
            let p2 = app2(tc, psigma_mk, succ_a, zero_c);
            let ok2 = match eval_acc_minor_at(env, tc, step_prefix, p2, None)? {
                Some((res, _, _)) => check_eq2(tc, res)?,
                None => false,
            };
            let p3 = app2(tc, psigma_mk, succ_a, succ_b);
            let ok3 = match eval_acc_minor_at(env, tc, step_prefix, p3, None)? {
                Some((res, vih, ih_ty)) => {
                    let h = PairRecHarness::PSigma {
                        step_prefix,
                        ih_fvar: vih,
                        ih_ty,
                        psigma_mk,
                        needs_hq_prop: false,
                        is_acc: true,
                    };
                    match h.call_ih(env, tc, sa_div_2, sb_div_2)? {
                        Some(r_rec) => check_eq3(tc, res, r_rec)?,
                        None => false,
                    }
                }
                None => false,
            };
            ok1 && ok2 && ok3
        }
        PairRecHarness::Curried {
            step_prefix,
            is_acc: true,
            ..
        } => {
            let ok1 = match eval_acc_minor_at(env, tc, step_prefix, zero_c, Some(var_b))? {
                Some((res, _, _)) => check_eq1(tc, res)?,
                None => false,
            };
            let ok2 = match eval_acc_minor_at(env, tc, step_prefix, succ_a, Some(zero_c))? {
                Some((res, _, _)) => check_eq2(tc, res)?,
                None => false,
            };
            let ok3 = match eval_acc_minor_at(env, tc, step_prefix, succ_a, Some(succ_b))? {
                Some((res, vih, ih_ty)) => {
                    let h = PairRecHarness::Curried {
                        step_prefix,
                        ih_fvar: vih,
                        ih_ty,
                        needs_hq_prop: false,
                        is_acc: true,
                    };
                    match h.call_ih(env, tc, sa_div_2, sb_div_2)? {
                        Some(r_rec) => check_eq3(tc, res, r_rec)?,
                        None => false,
                    }
                }
                None => false,
            };
            ok1 && ok2 && ok3
        }
        h @ PairRecHarness::PSigma { .. } | h @ PairRecHarness::Curried { .. } => {
            let ok1 = match h.eval_step(env, tc, zero_c, var_b)? {
                Some(res) => check_eq1(tc, res)?,
                None => false,
            };
            let ok2 = match h.eval_step(env, tc, succ_a, zero_c)? {
                Some(res) => check_eq2(tc, res)?,
                None => false,
            };
            let ok3 = match (
                h.eval_step(env, tc, succ_a, succ_b)?,
                h.call_ih(env, tc, sa_div_2, sb_div_2)?,
            ) {
                (Some(res), Some(r_rec)) => check_eq3(tc, res, r_rec)?,
                _ => false,
            };
            ok1 && ok2 && ok3
        }
    };

    tc.local_ctx.pop_to(saved);
    if !ok {
        return Err(pin_err(
            "`Nat.bitwise` step functional violates canonical binary bitwise recurrence equations",
        ));
    }
    Ok(())
}

/// Verified `Nat.*` operator names available to downstream checks (`Char.ofNat`, `String.utf8EncodeChar`).
#[derive(Default)]
struct VerifiedNatOps {
    add: Option<NameId>,
    sub: Option<NameId>,
    mul: Option<NameId>,
    pow: Option<NameId>,
    div: Option<NameId>,
    mod_n: Option<NameId>,
    beq: Option<NameId>,
    ble: Option<NameId>,
}

#[allow(clippy::too_many_arguments)]
fn check_nat_ops<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat_family: Option<NatFamily>,
    bool_family: Option<BoolFamily>,
) -> Result<VerifiedNatOps, KernelError> {
    // Topological dependency order:
    // Tier 1: add, sub, mul, pow, beq, ble, shiftLeft
    // Tier 2: div, mod
    // Tier 3: shiftRight, gcd, land, lor, xor
    const OPS: &[(&str, bool)] = &[
        ("add", false),
        ("sub", false),
        ("mul", false),
        ("pow", false),
        ("beq", true),
        ("ble", true),
        ("shiftLeft", false),
        ("div", false),
        ("mod", false),
        ("shiftRight", false),
        ("gcd", false),
        ("land", false),
        ("lor", false),
        ("xor", false),
    ];

    let mut present: Vec<(&'static str, NameId)> = Vec::new();
    for &(seg, returns_bool) in OPS {
        if let Some((nid, _, decl)) = idx.get_path(arena, &["Nat", seg]) {
            let Decl::Definition {
                level_params,
                ty,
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
            let Some(nat) = nat_family else {
                return Err(pin_err(format!(
                    "`Nat.{seg}` requires pinned built-in `Nat` inductive family"
                )));
            };
            let ret_ty = if returns_bool {
                let Some(bf) = bool_family else {
                    return Err(pin_err(format!(
                        "`Nat.{seg}` requires pinned built-in `Bool` inductive family"
                    )));
                };
                bf.bool_n
            } else {
                nat.nat
            };
            if !is_arrow2_const(arena, *ty, nat.nat, nat.nat, ret_ty) {
                let expected = if returns_bool {
                    "Nat -> Nat -> Bool"
                } else {
                    "Nat -> Nat -> Nat"
                };
                return Err(pin_err(format!(
                    "`Nat.{seg}` must have canonical signature `{expected}`"
                )));
            }
            present.push((seg, nid));
        }
    }

    let mut verified = VerifiedNatOps::default();
    if present.is_empty() {
        return Ok(verified);
    }

    let nat = nat_family.expect("checked above");
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let zero_c = tc.pool.mk_const(nat.zero, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);
    let one_c = tc.pool.mk_app(succ_c, zero_c);
    let two_c = tc.pool.mk_app(succ_c, one_c);
    let fv_a = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let fv_b = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let var_a = tc.pool.mk_fvar(fv_a);
    let var_b = tc.pool.mk_fvar(fv_b);
    let succ_a = tc.pool.mk_app(succ_c, var_a);
    let succ_b = tc.pool.mk_app(succ_c, var_b);
    let mut bitwise_verified = false;

    for (seg, op_n) in present {
        match seg {
            "add" => {
                let r_ok = {
                    let b_lhs = call2(tc, op_n, var_a, zero_c);
                    let b = def_eq_ok(env, tc, b_lhs, var_a);
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs = tc.pool.mk_app(succ_c, inner);
                    b && def_eq_ok(env, tc, lhs, rhs)
                };
                let l_ok = if r_ok {
                    false
                } else {
                    let b_lhs = call2(tc, op_n, zero_c, var_b);
                    let b = def_eq_ok(env, tc, b_lhs, var_b);
                    let lhs = call2(tc, op_n, succ_a, var_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs = tc.pool.mk_app(succ_c, inner);
                    b && def_eq_ok(env, tc, lhs, rhs)
                };
                if !(r_ok || l_ok) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.add` body violates canonical Peano addition equations",
                    ));
                }
                verified.add = Some(op_n);
            }
            "sub" => {
                let br_lhs = call2(tc, op_n, var_a, zero_c);
                let base_r = def_eq_ok(env, tc, br_lhs, var_a);
                let direct = {
                    let b0_lhs = call2(tc, op_n, zero_c, succ_b);
                    let b0 = def_eq_ok(env, tc, b0_lhs, zero_c);
                    let lhs = call2(tc, op_n, succ_a, succ_b);
                    let rhs = call2(tc, op_n, var_a, var_b);
                    b0 && def_eq_ok(env, tc, lhs, rhs)
                };
                let via_pred = if direct {
                    false
                } else if let Some((pred_n, _, _)) = idx.get_path(arena, &["Nat", "pred"]) {
                    let p0_lhs = call1(tc, pred_n, zero_c);
                    let p0 = def_eq_ok(env, tc, p0_lhs, zero_c);
                    let ps_lhs = call1(tc, pred_n, succ_a);
                    let ps = def_eq_ok(env, tc, ps_lhs, var_a);
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs = call1(tc, pred_n, inner);
                    p0 && ps && def_eq_ok(env, tc, lhs, rhs)
                } else {
                    false
                };
                if !(base_r && (direct || via_pred)) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.sub` body violates canonical Peano truncated-subtraction equations",
                    ));
                }
                verified.sub = Some(op_n);
            }
            "mul" => {
                let Some(add_n) = verified.add else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.mul` verification requires verified `Nat.add`",
                    ));
                };
                let r_ok = {
                    let b_lhs = call2(tc, op_n, var_a, zero_c);
                    let b = def_eq_ok(env, tc, b_lhs, zero_c);
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs1 = call2(tc, add_n, inner, var_a);
                    let rhs2 = call2(tc, add_n, var_a, inner);
                    b && (def_eq_ok(env, tc, lhs, rhs1) || def_eq_ok(env, tc, lhs, rhs2))
                };
                let l_ok = if r_ok {
                    false
                } else {
                    let b_lhs = call2(tc, op_n, zero_c, var_b);
                    let b = def_eq_ok(env, tc, b_lhs, zero_c);
                    let lhs = call2(tc, op_n, succ_a, var_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs1 = call2(tc, add_n, inner, var_b);
                    let rhs2 = call2(tc, add_n, var_b, inner);
                    b && (def_eq_ok(env, tc, lhs, rhs1) || def_eq_ok(env, tc, lhs, rhs2))
                };
                if !(r_ok || l_ok) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.mul` body violates canonical Peano multiplication equations",
                    ));
                }
                verified.mul = Some(op_n);
            }
            "pow" => {
                let Some(mul_n) = verified.mul else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.pow` verification requires verified `Nat.mul`",
                    ));
                };
                let base_lhs = call2(tc, op_n, var_a, zero_c);
                let base = def_eq_ok(env, tc, base_lhs, one_c);
                let step = {
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs1 = call2(tc, mul_n, inner, var_a);
                    let rhs2 = call2(tc, mul_n, var_a, inner);
                    def_eq_ok(env, tc, lhs, rhs1) || def_eq_ok(env, tc, lhs, rhs2)
                };
                if !(base && step) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.pow` body violates canonical Peano exponentiation equations",
                    ));
                }
                verified.pow = Some(op_n);
            }
            "beq" => {
                let bf = bool_family.expect("checked above");
                let false_c = tc.pool.mk_const(bf.false_n, &[]);
                let true_c = tc.pool.mk_const(bf.true_n, &[]);
                let l00 = call2(tc, op_n, zero_c, zero_c);
                let ok00 = def_eq_ok(env, tc, l00, true_c);
                let l0s = call2(tc, op_n, zero_c, succ_b);
                let ok0s = def_eq_ok(env, tc, l0s, false_c);
                let ls0 = call2(tc, op_n, succ_a, zero_c);
                let oks0 = def_eq_ok(env, tc, ls0, false_c);
                let lss = call2(tc, op_n, succ_a, succ_b);
                let rss = call2(tc, op_n, var_a, var_b);
                let okss = def_eq_ok(env, tc, lss, rss);
                if !(ok00 && ok0s && oks0 && okss) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.beq` body violates canonical Peano equality equations",
                    ));
                }
                verified.beq = Some(op_n);
            }
            "ble" => {
                let bf = bool_family.expect("checked above");
                let false_c = tc.pool.mk_const(bf.false_n, &[]);
                let true_c = tc.pool.mk_const(bf.true_n, &[]);
                let l0b = call2(tc, op_n, zero_c, var_b);
                let ok0b = def_eq_ok(env, tc, l0b, true_c);
                let ls0 = call2(tc, op_n, succ_a, zero_c);
                let oks0 = def_eq_ok(env, tc, ls0, false_c);
                let lss = call2(tc, op_n, succ_a, succ_b);
                let rss = call2(tc, op_n, var_a, var_b);
                let okss = def_eq_ok(env, tc, lss, rss);
                if !(ok0b && oks0 && okss) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.ble` body violates canonical Peano `<=` equations",
                    ));
                }
                verified.ble = Some(op_n);
            }
            "shiftLeft" => {
                let base_lhs = call2(tc, op_n, var_a, zero_c);
                let base = def_eq_ok(env, tc, base_lhs, var_a);
                let lhs = call2(tc, op_n, var_a, succ_b);
                let mut step = false;
                if let Some(mul_n) = verified.mul {
                    let two_a = call2(tc, mul_n, two_c, var_a);
                    let a_two = call2(tc, mul_n, var_a, two_c);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let two_inner = call2(tc, mul_n, two_c, inner);
                    let inner_two = call2(tc, mul_n, inner, two_c);
                    let r1 = call2(tc, op_n, two_a, var_b);
                    let r2 = call2(tc, op_n, a_two, var_b);
                    step = def_eq_ok(env, tc, lhs, r1)
                        || def_eq_ok(env, tc, lhs, r2)
                        || def_eq_ok(env, tc, lhs, two_inner)
                        || def_eq_ok(env, tc, lhs, inner_two);
                }
                if !step {
                    if let Some(add_n) = verified.add {
                        let a_plus_a = call2(tc, add_n, var_a, var_a);
                        let inner = call2(tc, op_n, var_a, var_b);
                        let inner_twice = call2(tc, add_n, inner, inner);
                        let r1 = call2(tc, op_n, a_plus_a, var_b);
                        step = def_eq_ok(env, tc, lhs, r1) || def_eq_ok(env, tc, lhs, inner_twice);
                    }
                }
                if !(base && step) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.shiftLeft` body violates canonical shift-left equations",
                    ));
                }
            }
            "div" => {
                let Some(sub_n) = verified.sub else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.div` verification requires verified `Nat.sub`",
                    ));
                };
                let Some(ble_n) = verified.ble else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.div` verification requires verified `Nat.ble`",
                    ));
                };
                let Some(bool_rec_n) = bool_family.and_then(|bf| bf.rec) else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.div` verification requires canonical `Bool.rec`",
                    ));
                };
                verify_div_or_mod_core(
                    arena,
                    idx,
                    pool,
                    env,
                    tc,
                    nat,
                    bool_rec_n,
                    verified.add,
                    sub_n,
                    ble_n,
                    op_n,
                    DivModKind::Div,
                    "Nat.div",
                )?;
                verified.div = Some(op_n);
            }
            "mod" => {
                let Some(sub_n) = verified.sub else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.mod` verification requires verified `Nat.sub`",
                    ));
                };
                let Some(ble_n) = verified.ble else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.mod` verification requires verified `Nat.ble`",
                    ));
                };
                let Some(bool_rec_n) = bool_family.and_then(|bf| bf.rec) else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.mod` verification requires canonical `Bool.rec`",
                    ));
                };

                // Case 1 (Lean 4.36.0 wrapper):
                // `Nat.mod 0 b ≡ 0` and `Nat.mod (succ a) b ≡ if b <= succ a then Nat.modCore (succ a) b else succ a`
                // where `Nat.modCore` itself passes full symbolic verification!
                let mut mod_ok = false;
                let mod_0_b = call2(tc, op_n, zero_c, var_b);
                if def_eq_ok(env, tc, mod_0_b, zero_c) {
                    let mod_sa_b = call2(tc, op_n, succ_a, var_b);
                    let br_saved = tc.local_ctx.len();
                    if let Some(br) = extract_bool_branch(env, tc, mod_sa_b, bool_rec_n)? {
                        let expected_cond = call2(tc, ble_n, var_b, succ_a);
                        if def_eq_ok(env, tc, br.major, expected_cond)
                            && def_eq_ok(env, tc, br.false_branch, succ_a)
                        {
                            if let Some((
                                mod_core_n,
                                _,
                                Decl::Definition {
                                    level_params,
                                    ty,
                                    safety: DefinitionSafety::Safe,
                                    ..
                                },
                            )) = idx.get_path(arena, &["Nat", "modCore"])
                            {
                                let expected_core = call2(tc, mod_core_n, succ_a, var_b);
                                if level_params.is_empty()
                                    && is_arrow2_const(arena, *ty, nat.nat, nat.nat, nat.nat)
                                    && def_eq_ok(env, tc, br.true_branch, expected_core)
                                {
                                    tc.local_ctx.pop_to(br_saved);
                                    verify_div_or_mod_core(
                                        arena,
                                        idx,
                                        pool,
                                        env,
                                        tc,
                                        nat,
                                        bool_rec_n,
                                        None,
                                        sub_n,
                                        ble_n,
                                        mod_core_n,
                                        DivModKind::Mod,
                                        "Nat.modCore",
                                    )?;
                                    mod_ok = true;
                                }
                            }
                        }
                    }
                    tc.local_ctx.pop_to(br_saved);
                }

                // Case 2: direct `Nat.mod` without `Nat.modCore` wrapper.
                if !mod_ok {
                    verify_div_or_mod_core(
                        arena,
                        idx,
                        pool,
                        env,
                        tc,
                        nat,
                        bool_rec_n,
                        None,
                        sub_n,
                        ble_n,
                        op_n,
                        DivModKind::Mod,
                        "Nat.mod",
                    )?;
                }
                verified.mod_n = Some(op_n);
            }
            "shiftRight" => {
                let Some(div_n) = verified.div else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.shiftRight` verification requires verified `Nat.div`",
                    ));
                };
                let base_lhs = call2(tc, op_n, var_a, zero_c);
                let base = def_eq_ok(env, tc, base_lhs, var_a);
                let step = {
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs1 = call2(tc, div_n, inner, two_c);
                    let a_div_2 = call2(tc, div_n, var_a, two_c);
                    let rhs2 = call2(tc, op_n, a_div_2, var_b);
                    def_eq_ok(env, tc, lhs, rhs1) || def_eq_ok(env, tc, lhs, rhs2)
                };
                if !(base && step) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.shiftRight` body violates canonical shift-right equations",
                    ));
                }
            }
            "gcd" => {
                let Some(mod_n) = verified.mod_n else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(
                        "`Nat.gcd` verification requires verified `Nat.mod`",
                    ));
                };
                verify_gcd_symbolic(
                    arena,
                    idx,
                    pool,
                    env,
                    tc,
                    nat,
                    bool_family.and_then(|bf| bf.rec),
                    mod_n,
                    op_n,
                )?;
            }
            "land" | "lor" | "xor" => {
                let Some(bf) = bool_family else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(format!("`Nat.{seg}` requires canonical `Bool`")));
                };
                let Some(bool_rec_n) = bf.rec else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(format!(
                        "`Nat.{seg}` requires canonical `Bool.rec`"
                    )));
                };
                let (Some(add_n), Some(div_n), Some(mod_n), Some(beq_n)) =
                    (verified.add, verified.div, verified.mod_n, verified.beq)
                else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(format!(
                        "`Nat.{seg}` verification requires verified `Nat.add`, `Nat.div`, `Nat.mod`, and `Nat.beq`"
                    )));
                };

                type BoolTruthTable = [(bool, bool, bool); 4];
                let truth_table: BoolTruthTable = match seg {
                    "land" => [
                        (false, false, false),
                        (false, true, false),
                        (true, false, false),
                        (true, true, true),
                    ],
                    "lor" => [
                        (false, false, false),
                        (false, true, true),
                        (true, false, true),
                        (true, true, true),
                    ],
                    _ => [
                        (false, false, false),
                        (false, true, true),
                        (true, false, true),
                        (true, true, false),
                    ],
                };

                let (bw_n, _, bw_d) = idx.require_path(arena, &["Nat", "bitwise"], seg)?;
                let Decl::Definition {
                    level_params: bw_lp,
                    safety: DefinitionSafety::Safe,
                    ..
                } = bw_d
                else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err("`Nat.bitwise` must be a safe definition"));
                };
                if !bw_lp.is_empty() {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err("`Nat.bitwise` must have 0 universe parameters"));
                }
                if !bitwise_verified {
                    verify_bitwise_symbolic(
                        arena, idx, pool, env, tc, nat, bf, bool_rec_n, add_n, div_n, mod_n, beq_n,
                        bw_n,
                    )?;
                    bitwise_verified = true;
                }

                // Extract the `Bool -> Bool -> Bool` operator passed to `Nat.bitwise` from `op_n`'s
                // definition (e.g. `Bool.and`, `Bool.or`, `bne Bool instBEqBool`, or `Bool.xor`).
                let Some((_, _, Decl::Definition { val: op_val, .. })) =
                    idx.get_path(arena, &["Nat", seg])
                else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(format!("`Nat.{seg}` declaration missing")));
                };
                let mut body = *op_val;
                for _ in 0..2 {
                    if let Some((_, inner)) = expect_lam(arena, body) {
                        body = inner;
                    }
                }
                let mut sp = Vec::new();
                let body_head =
                    unwrap_app_spine_into(&tc.pool, tc.pool.strip_mdata(body), &mut sp)?;
                let f_expr = if tc
                    .pool
                    .get_expr(body_head)
                    .is_some_and(|hh| hh.tag == ExprTag::Const && NameId(hh.a) == bw_n && hh.c == 0)
                    && !sp.is_empty()
                    && tc
                        .pool
                        .get_expr(sp[0])
                        .is_some_and(|fh| fh.loose_bvar_range == 0)
                {
                    sp[0]
                } else {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(format!(
                        "`Nat.{seg}` body does not apply `Nat.bitwise` to a closed `Bool -> Bool -> Bool` function"
                    )));
                };

                check_bool_bin_truth_table(
                    env,
                    tc,
                    f_expr,
                    bf.false_n,
                    bf.true_n,
                    truth_table,
                    &format!("Nat.{seg} bool op"),
                )?;
                let bw_c = tc.pool.mk_const(bw_n, &[]);
                let bw_bop = tc.pool.mk_app(bw_c, f_expr);
                let bw_bop_a = tc.pool.mk_app(bw_bop, var_a);
                let expected_app = tc.pool.mk_app(bw_bop_a, var_b);
                let actual_app = call2(tc, op_n, var_a, var_b);
                if !def_eq_ok(env, tc, actual_app, expected_app) {
                    tc.local_ctx.pop_to(saved);
                    return Err(pin_err(format!(
                        "`Nat.{seg}` body does not match `Nat.bitwise <op>`"
                    )));
                }
            }
            _ => {}
        }
    }

    tc.local_ctx.pop_to(saved);
    Ok(verified)
}

// ============================================================================
// Strict Constructor & Body Pinning for `UInt32`, `Char`, `ByteArray`, `String` (MAJOR-1)
// ============================================================================

fn check_fin_canonical<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    nat_le_n: NameId,
) -> Result<NameId, KernelError> {
    let (fin_n, _, fin_d) = idx.require_path(arena, &["Fin"], "Fin")?;
    let (mk_n, _, mk_d) = idx.require_path(arena, &["Fin", "mk"], "Fin")?;
    let Decl::Inductive(ind) = fin_d else {
        return Err(pin_err("`Fin` must be an inductive structure"));
    };
    let fin_ty_ok = expect_forall(arena, ind.ty)
        .is_some_and(|(d, r)| is_const_no_levels(arena, d, nat.nat) && is_sort_one(arena, pool, r));
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 1
        || ind.num_indices != 0
        || ind.num_nested != 0
        || ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [fin_n]
        || ind.ctors.as_ref() != [mk_n]
        || !fin_ty_ok
    {
        return Err(pin_err(
            "`Fin` does not match canonical `structure Fin (n : Nat) : Type 0`",
        ));
    }
    let Decl::Constructor(c_mk) = mk_d else {
        return Err(pin_err("`Fin.mk` must be a constructor of `Fin`"));
    };
    if c_mk.is_unsafe
        || c_mk.indep_ind != fin_n
        || !c_mk.level_params.is_empty()
        || c_mk.num_params != 1
        || c_mk.num_fields != 2
        || c_mk.cidx != 0
    {
        return Err(pin_err(
            "`Fin.mk` metadata does not match canonical signature",
        ));
    }
    // Verify `Fin.mk : ∀ (n val : Nat), Nat.le (Nat.succ val) n -> Fin n` (up to `is_def_eq`).
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);
    let ok = (|| -> Option<()> {
        let (dn, r1) = pool_expect_forall(&tc.pool, c_mk.ty)?;
        if !def_eq_ok(env, tc, dn, nat_c) {
            return None;
        }
        let fv_n = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let vn = tc.pool.mk_fvar(fv_n);
        let r1_i = tc.pool.instantiate_bvar0(r1, vn);
        let (dv, r2) = pool_expect_forall(&tc.pool, r1_i)?;
        if !def_eq_ok(env, tc, dv, nat_c) {
            return None;
        }
        let fv_v = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let vv = tc.pool.mk_fvar(fv_v);
        let r2_i = tc.pool.instantiate_bvar0(r2, vv);
        let (d_lt, ret) = pool_expect_forall(&tc.pool, r2_i)?;
        let succ_v = tc.pool.mk_app(succ_c, vv);
        let expected_lt = call2(tc, nat_le_n, succ_v, vn);
        let expected_ret = call1(tc, fin_n, vn);
        if is_prop_type(env, tc, d_lt)
            && def_eq_ok(env, tc, d_lt, expected_lt)
            && def_eq_ok(env, tc, ret, expected_ret)
        {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    tc.local_ctx.pop_to(saved);
    if !ok {
        return Err(pin_err(
            "`Fin.mk` fields do not match `(val : Nat) -> (isLt : val < n) -> Fin n`",
        ));
    }
    Ok(fin_n)
}

#[allow(clippy::too_many_arguments)]
fn check_bitvec_canonical<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    pow_n: NameId,
    fin_n: NameId,
) -> Result<NameId, KernelError> {
    let (bv_n, _, bv_d) = idx.require_path(arena, &["BitVec"], "BitVec")?;
    let (of_fin_n, _, of_fin_d) = idx.require_path(arena, &["BitVec", "ofFin"], "BitVec")?;
    let Decl::Inductive(ind) = bv_d else {
        return Err(pin_err("`BitVec` must be an inductive structure"));
    };
    let bv_ty_ok = expect_forall(arena, ind.ty)
        .is_some_and(|(d, r)| is_const_no_levels(arena, d, nat.nat) && is_sort_one(arena, pool, r));
    if ind.is_unsafe
        || !ind.level_params.is_empty()
        || ind.num_params != 1
        || ind.num_indices != 0
        || ind.num_nested != 0
        || ind.is_rec
        || ind.is_reflexive
        || ind.all.as_ref() != [bv_n]
        || ind.ctors.as_ref() != [of_fin_n]
        || !bv_ty_ok
    {
        return Err(pin_err(
            "`BitVec` does not match canonical `structure BitVec (w : Nat) : Type 0`",
        ));
    }
    let Decl::Constructor(c) = of_fin_d else {
        return Err(pin_err("`BitVec.ofFin` must be a constructor of `BitVec`"));
    };
    if c.is_unsafe
        || c.indep_ind != bv_n
        || !c.level_params.is_empty()
        || c.num_params != 1
        || c.num_fields != 1
        || c.cidx != 0
    {
        return Err(pin_err("`BitVec.ofFin` metadata is invalid"));
    }
    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let two_c = tc.pool.mk_nat_u64(2);
    let ok = (|| -> Option<()> {
        let (dw, r1) = pool_expect_forall(&tc.pool, c.ty)?;
        if !def_eq_ok(env, tc, dw, nat_c) {
            return None;
        }
        let fv_w = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let vw = tc.pool.mk_fvar(fv_w);
        let r1_i = tc.pool.instantiate_bvar0(r1, vw);
        let (d_fin, ret) = pool_expect_forall(&tc.pool, r1_i)?;
        let two_pow_w = call2(tc, pow_n, two_c, vw);
        let expected_fin = call1(tc, fin_n, two_pow_w);
        let expected_ret = call1(tc, bv_n, vw);
        if def_eq_ok(env, tc, d_fin, expected_fin) && def_eq_ok(env, tc, ret, expected_ret) {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    tc.local_ctx.pop_to(saved);
    if !ok {
        return Err(pin_err(
            "`BitVec.ofFin` must have canonical signature `(w : Nat) -> Fin (2 ^ w) -> BitVec w`",
        ));
    }
    Ok(bv_n)
}

#[allow(clippy::too_many_arguments)]
fn check_uint32_strict<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat_family: Option<NatFamily>,
    verified_nat: &VerifiedNatOps,
) -> Result<Option<UInt32Repr>, KernelError> {
    let Some((u32_n, _, decl)) = idx.get_path(arena, &["UInt32"]) else {
        return Ok(None);
    };
    let Some(nat) = nat_family else {
        return Err(pin_err("`UInt32` requires pinned built-in `Nat`"));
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
    let is_of_bitvec = name_matches_str_path(arena, ctor_n, &["UInt32", "ofBitVec"]);
    let is_mk = name_matches_str_path(arena, ctor_n, &["UInt32", "mk"]);
    if !is_of_bitvec && !is_mk {
        return Err(pin_err(format!(
            "`UInt32` constructor must be `UInt32.ofBitVec` or `UInt32.mk`, got `{}`",
            name_to_string(arena, ctor_n)
        )));
    }
    let Some((_, Decl::Constructor(c))) = idx.get_or_scan_unique(arena, ctor_n)? else {
        return Err(pin_err(
            "`UInt32` constructor declaration missing or invalid",
        ));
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
    let Some((d_field, ret)) = pool_expect_forall(&tc.pool, c.ty) else {
        return Err(pin_err("`UInt32` constructor type must be a function"));
    };
    let u32_c = tc.pool.mk_const(u32_n, &[]);
    if !def_eq_ok(env, tc, ret, u32_c) {
        return Err(pin_err("`UInt32` constructor must return `UInt32`"));
    }

    let nat_le_n = check_nat_le_canonical(arena, idx, pool, nat.nat, nat.succ)?;
    let fin_n = check_fin_canonical(arena, idx, pool, env, tc, nat, nat_le_n)?;
    if is_of_bitvec {
        let Some(pow_n) = verified_nat.pow else {
            return Err(pin_err(
                "`UInt32.ofBitVec` requires verified `Nat.pow` for `BitVec 32`",
            ));
        };
        let bitvec_n = check_bitvec_canonical(arena, idx, pool, env, tc, nat, pow_n, fin_n)?;
        let n32 = tc.pool.mk_nat_u64(32);
        let expected_field = call1(tc, bitvec_n, n32);
        if !def_eq_ok(env, tc, d_field, expected_field) {
            return Err(pin_err("`UInt32.ofBitVec` field type must be `BitVec 32`"));
        }
        Ok(Some(UInt32Repr::BitVec {
            u32_n,
            bitvec_n,
            fin_n,
        }))
    } else {
        // Pre-4.10 layout: `UInt32.mk : Fin 4294967296 -> UInt32`.
        let n_2p32 = tc.pool.mk_nat_u64(1u64 << 32);
        let expected_field = call1(tc, fin_n, n_2p32);
        if !def_eq_ok(env, tc, d_field, expected_field) {
            return Err(pin_err(
                "`UInt32.mk` field type must be `Fin 4294967296` (unbounded `Nat` rejected)",
            ));
        }
        Ok(Some(UInt32Repr::Fin { u32_n, fin_n }))
    }
}

#[allow(clippy::too_many_arguments)]
fn check_char_family_strict<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat_family: Option<NatFamily>,
    bool_family: Option<BoolFamily>,
    verified_nat: &VerifiedNatOps,
    u32_repr: Option<UInt32Repr>,
) -> Result<Option<(NameId, NameId)>, KernelError> {
    let char_decl = idx.get_path(arena, &["Char"]);
    let of_nat_decl = idx.get_path(arena, &["Char", "ofNat"]);
    if char_decl.is_none() && of_nat_decl.is_none() {
        return Ok(None);
    }

    let (char_n, _, char_d) = idx.require_path(arena, &["Char"], "Char family")?;
    let Some(nat) = nat_family else {
        return Err(pin_err("`Char` requires pinned built-in `Nat`"));
    };
    let Some(u32_r) = u32_repr else {
        return Err(pin_err("`Char` requires pinned built-in `UInt32`"));
    };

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
    let Some((_, Decl::Constructor(c))) = idx.get_or_scan_unique(arena, ctor_n)? else {
        return Err(pin_err(
            "`Char.mk` declaration missing or not a constructor",
        ));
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

    // Pin BOTH fields of `Char.mk`:
    //   field 0: `val : UInt32`
    //   field 1: `valid : Or (val.toNat < 0xd800) (And (0xdfff < val.toNat) (val.toNat < 0x110000))`
    let nat_le_n = check_nat_le_canonical(arena, idx, pool, nat.nat, nat.succ)?;
    let (or_n, and_n) = check_or_and_canonical(arena, idx, pool)?;
    let saved = tc.local_ctx.len();
    let u32_c = tc.pool.mk_const(u32_r.u32_name(), &[]);
    let char_c = tc.pool.mk_const(char_n, &[]);
    let succ_c = tc.pool.mk_const(nat.succ, &[]);
    let c_d800 = tc.pool.mk_nat_u64(0xd800);
    let c_dfff = tc.pool.mk_nat_u64(0xdfff);
    let c_e000 = tc.pool.mk_app(succ_c, c_dfff);
    let c_110000 = tc.pool.mk_nat_u64(0x110000);

    let ctor_ok = (|| -> Option<()> {
        let (d0, r1) = pool_expect_forall(&tc.pool, c.ty)?;
        if !def_eq_ok(env, tc, d0, u32_c) {
            return None;
        }
        let fv_v = tc.local_ctx.push_local(u32_c, BinderInfo::Default);
        let vv = tc.pool.mk_fvar(fv_v);
        let r1_i = tc.pool.instantiate_bvar0(r1, vv);
        let (d1, ret) = pool_expect_forall(&tc.pool, r1_i)?;
        if !def_eq_ok(env, tc, ret, char_c) || !is_prop_type(env, tc, d1) {
            return None;
        }
        let vn = u32_r.project_to_nat(tc, vv);
        let succ_vn = tc.pool.mk_app(succ_c, vn);
        let lt_d800 = call2(tc, nat_le_n, succ_vn, c_d800);
        let gt_dfff = call2(tc, nat_le_n, c_e000, vn);
        let lt_110000 = call2(tc, nat_le_n, succ_vn, c_110000);
        let hi_range = call2(tc, and_n, gt_dfff, lt_110000);
        let expected_valid = call2(tc, or_n, lt_d800, hi_range);
        if def_eq_ok(env, tc, d1, expected_valid) {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    tc.local_ctx.pop_to(saved);
    if !ctor_ok {
        return Err(pin_err(
            "`Char.mk` must have canonical signature `(val : UInt32) -> (valid : val.isValidChar) -> Char`",
        ));
    }

    // Symbolically pin `Char.ofNat` body for ALL `n : Nat` (closing MAJOR-1):
    //   if (n < 0xd800 || (0xdfff < n && n < 0x110000)) then Char.mk (codepoint n) _ else Char.mk (codepoint 0) _
    if let Some((of_nat_n, _, of_nat_d)) = of_nat_decl {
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
            || !is_arrow1_const(arena, *ty, nat.nat, char_n)
        {
            return Err(pin_err(
                "`Char.ofNat` must be a safe definition with signature `Nat -> Char` and no level params",
            ));
        }
        let Some(bf) = bool_family else {
            return Err(pin_err(
                "`Char.ofNat` body verification requires canonical `Bool`",
            ));
        };
        let Some(bool_rec_n) = bf.rec else {
            return Err(pin_err(
                "`Char.ofNat` body verification requires canonical `Bool.rec`",
            ));
        };
        let Some(ble_n) = verified_nat.ble else {
            return Err(pin_err(
                "`Char.ofNat` body verification requires verified `Nat.ble`",
            ));
        };
        let (or_b_n, _, _) = idx.require_path(arena, &["Bool", "or"], "Char.ofNat")?;
        let (and_b_n, _, _) = idx.require_path(arena, &["Bool", "and"], "Char.ofNat")?;
        let or_b_c = tc.pool.mk_const(or_b_n, &[]);
        let and_b_c = tc.pool.mk_const(and_b_n, &[]);
        check_bool_bin_truth_table(
            env,
            tc,
            or_b_c,
            bf.false_n,
            bf.true_n,
            [
                (false, false, false),
                (false, true, true),
                (true, false, true),
                (true, true, true),
            ],
            "Bool.or",
        )?;
        check_bool_bin_truth_table(
            env,
            tc,
            and_b_c,
            bf.false_n,
            bf.true_n,
            [
                (false, false, false),
                (false, true, false),
                (true, false, false),
                (true, true, true),
            ],
            "Bool.and",
        )?;

        let saved2 = tc.local_ctx.len();
        let nat_c = tc.pool.mk_const(nat.nat, &[]);
        let zero_c = tc.pool.mk_const(nat.zero, &[]);
        let fv_n = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let vn = tc.pool.mk_fvar(fv_n);
        let succ_n_expr = tc.pool.mk_app(succ_c, vn);

        let call = call1(tc, of_nat_n, vn);
        let Some(br) = extract_bool_branch(env, tc, call, bool_rec_n)? else {
            tc.local_ctx.pop_to(saved2);
            return Err(pin_err(
                "`Char.ofNat` body does not branch on canonical `Nat.isValidChar` predicate",
            ));
        };

        let cond_lo = call2(tc, ble_n, succ_n_expr, c_d800);
        let cond_hi1 = call2(tc, ble_n, c_e000, vn);
        let cond_hi2 = call2(tc, ble_n, succ_n_expr, c_110000);
        let cond_hi = call2(tc, and_b_n, cond_hi1, cond_hi2);
        let expected_cond = call2(tc, or_b_n, cond_lo, cond_hi);
        let cond_ok = def_eq_ok(env, tc, br.major, expected_cond);

        let check_char_codepoint = |tc: &mut TcState<'a>,
                                    char_expr: ExprId,
                                    expected_cp: ExprId|
         -> Result<bool, KernelError> {
            let w = whnf(env, tc, char_expr)?;
            let clean = tc.pool.strip_mdata(w);
            let mut sp = Vec::new();
            let h = unwrap_app_spine_into(&tc.pool, clean, &mut sp)?;
            let Some(hh) = tc.pool.get_expr(h) else {
                return Ok(false);
            };
            if hh.tag != ExprTag::Const || NameId(hh.a) != ctor_n || sp.len() != 2 {
                return Ok(false);
            }
            let cp_nat = u32_r.project_to_nat(tc, sp[0]);
            Ok(def_eq_ok(env, tc, cp_nat, expected_cp))
        };

        let true_ok = check_char_codepoint(tc, br.true_branch, vn)?;
        let false_ok = check_char_codepoint(tc, br.false_branch, zero_c)?;
        tc.local_ctx.pop_to(saved2);
        if !(cond_ok && true_ok && false_ok) {
            return Err(pin_err(
                "`Char.ofNat` body violates canonical Unicode scalar value conversion",
            ));
        }
    }

    Ok(Some((char_n, ctor_n)))
}

#[allow(clippy::too_many_arguments)]
fn check_uint8_array_bytearray_strict<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    list: ListFamily,
    verified_nat: &VerifiedNatOps,
    char_n: Option<NameId>,
    eq_n: Option<NameId>,
) -> Result<Option<ByteArrayFamily>, KernelError> {
    let ba_decl = idx.get_path(arena, &["ByteArray"]);
    let utf8_decl = idx.get_path(arena, &["ByteArray", "IsValidUTF8"]);
    if ba_decl.is_none() && utf8_decl.is_none() {
        return Ok(None);
    }

    let (ba_n, _, ba_d) = idx.require_path(arena, &["ByteArray"], "ByteArray family")?;
    let (ba_mk_n, _, ba_mk_d) = idx.require_path(arena, &["ByteArray", "mk"], "ByteArray")?;
    let Decl::Inductive(ba_ind) = ba_d else {
        return Err(pin_err(
            "`ByteArray` must be an inductive structure (`ByteArray : Type 0`)",
        ));
    };
    if ba_ind.is_unsafe
        || !ba_ind.level_params.is_empty()
        || ba_ind.num_params != 0
        || ba_ind.num_indices != 0
        || ba_ind.num_nested != 0
        || ba_ind.is_rec
        || ba_ind.is_reflexive
        || ba_ind.all.as_ref() != [ba_n]
        || ba_ind.ctors.as_ref() != [ba_mk_n]
        || !is_sort_one(arena, pool, ba_ind.ty)
    {
        return Err(pin_err(
            "`ByteArray` does not match canonical `structure ByteArray : Type 0`",
        ));
    }

    // Pin `UInt8`, `Array`, and `ByteArray.mk : Array UInt8 -> ByteArray`.
    let Some(pow_n) = verified_nat.pow else {
        return Err(pin_err("`ByteArray` pinning requires verified `Nat.pow`"));
    };
    let nat_le_n = check_nat_le_canonical(arena, idx, pool, nat.nat, nat.succ)?;
    let fin_n = check_fin_canonical(arena, idx, pool, env, tc, nat, nat_le_n)?;
    let bitvec_n = check_bitvec_canonical(arena, idx, pool, env, tc, nat, pow_n, fin_n)?;

    let (u8_n, _, u8_d) = idx.require_path(arena, &["UInt8"], "ByteArray")?;
    let (u8_ctor_n, _, u8_ctor_d) = idx.require_path(arena, &["UInt8", "ofBitVec"], "UInt8")?;
    let Decl::Inductive(u8_ind) = u8_d else {
        return Err(pin_err("`UInt8` must be an inductive structure"));
    };
    if u8_ind.is_unsafe
        || !u8_ind.level_params.is_empty()
        || u8_ind.num_params != 0
        || u8_ind.num_indices != 0
        || u8_ind.is_rec
        || u8_ind.all.as_ref() != [u8_n]
        || u8_ind.ctors.as_ref() != [u8_ctor_n]
        || !is_sort_one(arena, pool, u8_ind.ty)
    {
        return Err(pin_err(
            "`UInt8` does not match canonical `structure UInt8 : Type 0`",
        ));
    }
    let Decl::Constructor(u8_c) = u8_ctor_d else {
        return Err(pin_err("`UInt8.ofBitVec` must be a constructor of `UInt8`"));
    };
    let u8_ctor_ok = pool_expect_forall(&tc.pool, u8_c.ty).is_some_and(|(d, r)| {
        let n8 = tc.pool.mk_nat_u64(8);
        let bv8 = call1(tc, bitvec_n, n8);
        let u8_ty = tc.pool.mk_const(u8_n, &[]);
        def_eq_ok(env, tc, d, bv8) && def_eq_ok(env, tc, r, u8_ty)
    });
    if u8_c.is_unsafe || u8_c.indep_ind != u8_n || u8_c.num_fields != 1 || !u8_ctor_ok {
        return Err(pin_err(
            "`UInt8.ofBitVec` must have signature `BitVec 8 -> UInt8`",
        ));
    }

    let (arr_n, _, arr_d) = idx.require_path(arena, &["Array"], "ByteArray")?;
    let (arr_mk_n, _, arr_mk_d) = idx.require_path(arena, &["Array", "mk"], "Array")?;
    let Decl::Inductive(arr_ind) = arr_d else {
        return Err(pin_err("`Array` must be an inductive structure"));
    };
    if arr_ind.is_unsafe
        || arr_ind.level_params.len() != 1
        || arr_ind.num_params != 1
        || arr_ind.num_indices != 0
        || arr_ind.is_rec
        || arr_ind.all.as_ref() != [arr_n]
        || arr_ind.ctors.as_ref() != [arr_mk_n]
    {
        return Err(pin_err(
            "`Array` metadata does not match canonical `structure Array`",
        ));
    }
    let ua = arr_ind.level_params[0];
    let arr_ty_ok = expect_forall(arena, arr_ind.ty).is_some_and(|(d, r)| {
        is_sort_type_param(arena, pool, d, ua) && is_sort_type_param(arena, pool, r, ua)
    });
    if !arr_ty_ok {
        return Err(pin_err(
            "`Array` must have signature `(α : Type u) -> Type u`",
        ));
    }
    let Decl::Constructor(arr_c) = arr_mk_d else {
        return Err(pin_err("`Array.mk` must be a constructor of `Array`"));
    };
    let arr_mk_ok = (|| {
        let um = *arr_c.level_params.first()?;
        let (da, r1) = expect_forall(arena, arr_c.ty)?;
        let (dl, ret) = expect_forall(arena, r1)?;
        let (lf, la) = expect_app(arena, dl)?;
        let (rf, ra) = expect_app(arena, ret)?;
        if is_sort_type_param(arena, pool, da, um)
            && is_const_with_param(arena, pool, lf, list.list, um)
            && is_bvar(arena, la, 0)
            && is_const_with_param(arena, pool, rf, arr_n, um)
            && is_bvar(arena, ra, 1)
        {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
    if arr_c.is_unsafe
        || arr_c.indep_ind != arr_n
        || arr_c.level_params.len() != 1
        || arr_c.num_params != 1
        || arr_c.num_fields != 1
        || !arr_mk_ok
    {
        return Err(pin_err(
            "`Array.mk` must have signature `{α : Type u} -> List α -> Array α`",
        ));
    }

    let Decl::Constructor(ba_c) = ba_mk_d else {
        return Err(pin_err(
            "`ByteArray.mk` must be a constructor of `ByteArray`",
        ));
    };
    let ba_mk_ok = expect_forall(arena, ba_c.ty).is_some_and(|(d, ret)| {
        expect_app(arena, d).is_some_and(|(f, a)| {
            is_const_with_zero(arena, pool, f, arr_n) && is_const_no_levels(arena, a, u8_n)
        }) && is_const_no_levels(arena, ret, ba_n)
    });
    if ba_c.is_unsafe
        || ba_c.indep_ind != ba_n
        || !ba_c.level_params.is_empty()
        || ba_c.num_params != 0
        || ba_c.num_fields != 1
        || ba_c.cidx != 0
        || !ba_mk_ok
    {
        return Err(pin_err(
            "`ByteArray.mk` must have canonical signature `Array UInt8 -> ByteArray`",
        ));
    }

    // Pin `ByteArray.IsValidUTF8` AND its constructor `ByteArray.IsValidUTF8.intro`!
    let utf8_n = if let Some((un, _, ud)) = utf8_decl {
        let Decl::Inductive(uind) = ud else {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8` must be an inductive predicate",
            ));
        };
        let (intro_n, _, intro_d) = idx.require_path(
            arena,
            &["ByteArray", "IsValidUTF8", "intro"],
            "ByteArray.IsValidUTF8",
        )?;
        let ty_ok = expect_forall(arena, uind.ty).is_some_and(|(d, r)| {
            is_const_no_levels(arena, d, ba_n) && is_sort_zero(arena, pool, r)
        });
        if uind.is_unsafe
            || !uind.level_params.is_empty()
            || uind.num_params != 1
            || uind.num_indices != 0
            || uind.num_nested != 0
            || uind.all.as_ref() != [un]
            || uind.ctors.as_ref() != [intro_n]
            || !ty_ok
        {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8` does not match canonical `inductive ByteArray.IsValidUTF8 (b : ByteArray) : Prop`",
            ));
        }
        let Decl::Constructor(ic) = intro_d else {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8.intro` must be a constructor of `ByteArray.IsValidUTF8`",
            ));
        };
        let (Some(char_id), Some(eq_id)) = (char_n, eq_n) else {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8.intro` requires pinned `Char` and `Eq`",
            ));
        };
        let (utf8_enc_n, _, _) = idx.require_path(
            arena,
            &["List", "utf8Encode"],
            "ByteArray.IsValidUTF8.intro",
        )?;
        let saved = tc.local_ctx.len();
        let l1 = tc.pool.levels.mk_succ(LevelId::ZERO);
        let ba_c_e = tc.pool.mk_const(ba_n, &[]);
        let list_char_e = {
            let l0_c = tc.pool.mk_const(list.list, &[LevelId::ZERO]);
            let ch_c = tc.pool.mk_const(char_id, &[]);
            tc.pool.mk_app(l0_c, ch_c)
        };
        let intro_ok = (|| -> Option<()> {
            let (db, r1) = pool_expect_forall(&tc.pool, ic.ty)?;
            if !def_eq_ok(env, tc, db, ba_c_e) {
                return None;
            }
            let fv_b = tc.local_ctx.push_local(ba_c_e, BinderInfo::Default);
            let vb = tc.pool.mk_fvar(fv_b);
            let r1_i = tc.pool.instantiate_bvar0(r1, vb);
            let (dm, r2) = pool_expect_forall(&tc.pool, r1_i)?;
            if !def_eq_ok(env, tc, dm, list_char_e) {
                return None;
            }
            let fv_m = tc.local_ctx.push_local(list_char_e, BinderInfo::Default);
            let vm = tc.pool.mk_fvar(fv_m);
            let r2_i = tc.pool.instantiate_bvar0(r2, vm);
            let (dhm, ret) = pool_expect_forall(&tc.pool, r2_i)?;
            let eq_c = tc.pool.mk_const(eq_id, &[l1]);
            let eq_ba = tc.pool.mk_app(eq_c, ba_c_e);
            let eq_ba_b = tc.pool.mk_app(eq_ba, vb);
            let enc_m = call1(tc, utf8_enc_n, vm);
            let expected_hm = tc.pool.mk_app(eq_ba_b, enc_m);
            let expected_ret = call1(tc, un, vb);
            if def_eq_ok(env, tc, dhm, expected_hm) && def_eq_ok(env, tc, ret, expected_ret) {
                Some(())
            } else {
                None
            }
        })()
        .is_some();
        tc.local_ctx.pop_to(saved);
        if ic.is_unsafe
            || ic.indep_ind != un
            || !ic.level_params.is_empty()
            || ic.num_params != 1
            || ic.num_fields != 2
            || ic.cidx != 0
            || !intro_ok
        {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8.intro` must have canonical signature `(b : ByteArray) (m : List Char) (hm : Eq b (List.utf8Encode m)) -> ByteArray.IsValidUTF8 b`",
            ));
        }
        Some(un)
    } else {
        None
    };

    Ok(Some(ByteArrayFamily {
        ba_n,
        arr_n,
        u8_n,
        bitvec_n,
        fin_n,
        utf8_n,
    }))
}

/// Symbolically verify `UInt8.ofNat`, `String.utf8EncodeChar`, `List.append`, `List.concat`,
/// `List.flatMap`, `List.toByteArray`, and `List.utf8Encode` for ALL inputs (closing MAJOR-1).
#[allow(clippy::too_many_arguments)]
fn verify_utf8_encode_chain<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat: NatFamily,
    bf: BoolFamily,
    list: ListFamily,
    verified_nat: &VerifiedNatOps,
    u32_r: UInt32Repr,
    char_n: NameId,
    ba_n: NameId,
    arr_n: NameId,
    u8_n: NameId,
    bitvec_n: NameId,
    fin_n: NameId,
) -> Result<NameId, KernelError> {
    let Some(bool_rec_n) = bf.rec else {
        return Err(pin_err(
            "`List.utf8Encode` verification requires canonical `Bool.rec`",
        ));
    };
    let (Some(add_n), Some(pow_n), Some(div_n), Some(mod_n), Some(ble_n)) = (
        verified_nat.add,
        verified_nat.pow,
        verified_nat.div,
        verified_nat.mod_n,
        verified_nat.ble,
    ) else {
        return Err(pin_err(
            "`List.utf8Encode` verification requires verified `Nat.add`, `Nat.pow`, `Nat.div`, `Nat.mod`, and `Nat.ble`",
        ));
    };

    let (u8_of_nat_n, _, _) = idx.require_path(arena, &["UInt8", "ofNat"], "List.utf8Encode")?;
    let (enc_char_n, _, _) =
        idx.require_path(arena, &["String", "utf8EncodeChar"], "List.utf8Encode")?;
    let (append_n, _, _) = idx.require_path(arena, &["List", "append"], "List.utf8Encode")?;
    let (concat_n, _, _) = idx.require_path(arena, &["List", "concat"], "List.utf8Encode")?;
    let (flat_map_n, _, _) = idx.require_path(arena, &["List", "flatMap"], "List.utf8Encode")?;
    let (to_ba_n, _, _) = idx.require_path(arena, &["List", "toByteArray"], "List.utf8Encode")?;
    let (to_ba_loop_n, _, _) =
        idx.require_path(arena, &["List", "toByteArray", "loop"], "List.utf8Encode")?;
    let (utf8_enc_n, _, _) = idx.require_path(arena, &["List", "utf8Encode"], "String.ofList")?;
    let (arr_mk_n, _, _) = idx.require_path(arena, &["Array", "mk"], "List.utf8Encode")?;
    let (ba_mk_n, _, _) = idx.require_path(arena, &["ByteArray", "mk"], "List.utf8Encode")?;

    let saved = tc.local_ctx.len();
    let nat_c = tc.pool.mk_const(nat.nat, &[]);
    let u8_c = tc.pool.mk_const(u8_n, &[]);
    let char_c = tc.pool.mk_const(char_n, &[]);
    let ba_c = tc.pool.mk_const(ba_n, &[]);
    let l1 = tc.pool.levels.mk_succ(LevelId::ZERO);
    let type0 = tc.pool.mk_sort(l1);

    // 1. `UInt8.ofNat n` projects to `Nat.mod n (Nat.pow 2 8)`.
    {
        let fv_n = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let vn = tc.pool.mk_fvar(fv_n);
        let u8_v = call1(tc, u8_of_nat_n, vn);
        let bv = tc.pool.mk_proj(u8_n, 0, u8_v);
        let fin = tc.pool.mk_proj(bitvec_n, 0, bv);
        let proj_nat = tc.pool.mk_proj(fin_n, 0, fin);
        let two = tc.pool.mk_nat_u64(2);
        let eight = tc.pool.mk_nat_u64(8);
        let pow2_8 = call2(tc, pow_n, two, eight);
        let expected_mod_pow = call2(tc, mod_n, vn, pow2_8);
        let c256 = tc.pool.mk_nat_u64(256);
        let expected_mod_256 = call2(tc, mod_n, vn, c256);
        if !(def_eq_ok(env, tc, proj_nat, expected_mod_pow)
            || def_eq_ok(env, tc, proj_nat, expected_mod_256))
        {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err("`UInt8.ofNat` body violates `n % 256` semantics"));
        }
    }

    // 2. `String.utf8EncodeChar c`: 3 nested `Bool.rec` checks for all 4 RFC 3629 UTF-8 ranges.
    {
        let fv_c = tc.local_ctx.push_local(char_c, BinderInfo::Default);
        let vc = tc.pool.mk_fvar(fv_c);
        let c_val = tc.pool.mk_proj(char_n, 0, vc);
        let v = u32_r.project_to_nat(tc, c_val);

        let nil_u8 = const_l0_app(tc, list.nil, u8_c);
        let cons_u8 = const_l0_app(tc, list.cons, u8_c);
        let mk_u8_list = |tc: &mut TcState<'_>, elems: &[ExprId]| -> ExprId {
            let mut cur = nil_u8;
            for &el in elems.iter().rev() {
                let h = tc.pool.mk_app(cons_u8, el);
                cur = tc.pool.mk_app(h, cur);
            }
            cur
        };

        let enc_c = call1(tc, enc_char_n, vc);
        let Some(br1) = extract_bool_branch(env, tc, enc_c, bool_rec_n)? else {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`String.utf8EncodeChar` missing 1-byte range branch",
            ));
        };
        let c_7f = tc.pool.mk_nat_u64(0x7f);
        let c_7ff = tc.pool.mk_nat_u64(0x7ff);
        let c_ffff = tc.pool.mk_nat_u64(0xffff);
        let c_64 = tc.pool.mk_nat_u64(64);
        let c_4096 = tc.pool.mk_nat_u64(4096);
        let c_262144 = tc.pool.mk_nat_u64(262144);
        let c_08 = tc.pool.mk_nat_u64(0x08);
        let c_10 = tc.pool.mk_nat_u64(0x10);
        let c_20 = tc.pool.mk_nat_u64(0x20);
        let c_40 = tc.pool.mk_nat_u64(0x40);
        let c_80 = tc.pool.mk_nat_u64(0x80);
        let c_c0 = tc.pool.mk_nat_u64(0xc0);
        let c_e0 = tc.pool.mk_nat_u64(0xe0);
        let c_f0 = tc.pool.mk_nat_u64(0xf0);

        // Byte helper: `UInt8.ofNat (Nat.add (Nat.mod (Nat.div v shift_div) mask) tag)`
        let byte_div = |tc: &mut TcState<'_>,
                        div_c: Option<ExprId>,
                        mask_c: ExprId,
                        tag_c: ExprId|
         -> ExprId {
            let shifted = match div_c {
                Some(dc) => call2(tc, div_n, v, dc),
                None => v,
            };
            let masked = call2(tc, mod_n, shifted, mask_c);
            let tagged = call2(tc, add_n, masked, tag_c);
            call1(tc, u8_of_nat_n, tagged)
        };

        // Range 1: `v <= 0x7f` => `[UInt8.ofNat v]`
        let r1_cond = call2(tc, ble_n, v, c_7f);
        let b1_0 = call1(tc, u8_of_nat_n, v);
        let r1_expected = mk_u8_list(tc, &[b1_0]);
        if !def_eq_ok(env, tc, br1.major, r1_cond)
            || !def_eq_ok(env, tc, br1.true_branch, r1_expected)
        {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`String.utf8EncodeChar` 1-byte UTF-8 branch mismatch",
            ));
        }

        // Range 2: `v <= 0x7ff` => `[((v / 64) % 0x20) + 0xc0, (v % 0x40) + 0x80]`
        let Some(br2) = extract_bool_branch(env, tc, br1.false_branch, bool_rec_n)? else {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`String.utf8EncodeChar` missing 2-byte range branch",
            ));
        };
        let r2_cond = call2(tc, ble_n, v, c_7ff);
        let b2_0 = byte_div(tc, Some(c_64), c_20, c_c0);
        let b2_1 = byte_div(tc, None, c_40, c_80);
        let r2_expected = mk_u8_list(tc, &[b2_0, b2_1]);
        if !def_eq_ok(env, tc, br2.major, r2_cond)
            || !def_eq_ok(env, tc, br2.true_branch, r2_expected)
        {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`String.utf8EncodeChar` 2-byte UTF-8 branch mismatch",
            ));
        }

        // Range 3 & 4: `v <= 0xffff`
        let Some(br3) = extract_bool_branch(env, tc, br2.false_branch, bool_rec_n)? else {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`String.utf8EncodeChar` missing 3/4-byte range branch",
            ));
        };
        let r3_cond = call2(tc, ble_n, v, c_ffff);
        let b3_0 = byte_div(tc, Some(c_4096), c_10, c_e0);
        let b3_1 = byte_div(tc, Some(c_64), c_40, c_80);
        let b3_2 = byte_div(tc, None, c_40, c_80);
        let r3_expected = mk_u8_list(tc, &[b3_0, b3_1, b3_2]);

        let b4_0 = byte_div(tc, Some(c_262144), c_08, c_f0);
        let b4_1 = byte_div(tc, Some(c_4096), c_40, c_80);
        let b4_2 = byte_div(tc, Some(c_64), c_40, c_80);
        let b4_3 = byte_div(tc, None, c_40, c_80);
        let r4_expected = mk_u8_list(tc, &[b4_0, b4_1, b4_2, b4_3]);

        if !def_eq_ok(env, tc, br3.major, r3_cond)
            || !def_eq_ok(env, tc, br3.true_branch, r3_expected)
            || !def_eq_ok(env, tc, br3.false_branch, r4_expected)
        {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`String.utf8EncodeChar` 3/4-byte UTF-8 branch mismatch",
            ));
        }
    }

    // 3. `List.append` & `List.concat` at `Type 0` (abstract `α : Type 0`).
    {
        let fv_alpha = tc.local_ctx.push_local(type0, BinderInfo::Default);
        let va = tc.pool.mk_fvar(fv_alpha);
        let list_a = const_l0_app(tc, list.list, va);
        let nil_a = const_l0_app(tc, list.nil, va);
        let cons_a = const_l0_app(tc, list.cons, va);
        let fv_x = tc.local_ctx.push_local(va, BinderInfo::Default);
        let fv_xs = tc.local_ctx.push_local(list_a, BinderInfo::Default);
        let fv_ys = tc.local_ctx.push_local(list_a, BinderInfo::Default);
        let vx = tc.pool.mk_fvar(fv_x);
        let vxs = tc.pool.mk_fvar(fv_xs);
        let vys = tc.pool.mk_fvar(fv_ys);
        let cons_x_xs = app2(tc, cons_a, vx, vxs);

        let app_c = const_l0_app(tc, append_n, va);
        let app_nil = app2(tc, app_c, nil_a, vys);
        let app_cons = app2(tc, app_c, cons_x_xs, vys);
        let app_xs_ys = app2(tc, app_c, vxs, vys);
        let cons_x_app = app2(tc, cons_a, vx, app_xs_ys);
        if !def_eq_ok(env, tc, app_nil, vys) || !def_eq_ok(env, tc, app_cons, cons_x_app) {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`List.append` violates canonical list concatenation equations",
            ));
        }

        let cat_c = const_l0_app(tc, concat_n, va);
        let cat_nil = app2(tc, cat_c, nil_a, vx);
        let singleton_x = app2(tc, cons_a, vx, nil_a);
        let fv_y = tc.local_ctx.push_local(va, BinderInfo::Default);
        let vy = tc.pool.mk_fvar(fv_y);
        let cat_cons = app2(tc, cat_c, cons_x_xs, vy);
        let cat_xs_y = app2(tc, cat_c, vxs, vy);
        let cons_x_cat = app2(tc, cons_a, vx, cat_xs_y);
        if !def_eq_ok(env, tc, cat_nil, singleton_x) || !def_eq_ok(env, tc, cat_cons, cons_x_cat) {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err("`List.concat` violates canonical snoc equations"));
        }
    }

    // 4. `List.flatMap` at `(Char, UInt8)`: `flatMap f [] ≡ []`, `flatMap f (c :: cs) ≡ append (f c) (flatMap f cs)`.
    {
        let list_char = const_l0_app(tc, list.list, char_c);
        let list_u8 = const_l0_app(tc, list.list, u8_c);
        let nil_char = const_l0_app(tc, list.nil, char_c);
        let cons_char = const_l0_app(tc, list.cons, char_c);
        let nil_u8 = const_l0_app(tc, list.nil, u8_c);
        let f_ty = tc
            .pool
            .mk_forall(NameId::ANONYMOUS, char_c, list_u8, BinderInfo::Default);
        let fv_f = tc.local_ctx.push_local(f_ty, BinderInfo::Default);
        let fv_c = tc.local_ctx.push_local(char_c, BinderInfo::Default);
        let fv_cs = tc.local_ctx.push_local(list_char, BinderInfo::Default);
        let vf = tc.pool.mk_fvar(fv_f);
        let vc = tc.pool.mk_fvar(fv_c);
        let vcs = tc.pool.mk_fvar(fv_cs);
        let cons_c_cs = app2(tc, cons_char, vc, vcs);

        let fm_c = tc
            .pool
            .mk_const(flat_map_n, &[LevelId::ZERO, LevelId::ZERO]);
        let fm_ch = tc.pool.mk_app(fm_c, char_c);
        let fm_chu8 = tc.pool.mk_app(fm_ch, u8_c);
        let fm_f = tc.pool.mk_app(fm_chu8, vf);
        let fm_nil = tc.pool.mk_app(fm_f, nil_char);
        let fm_cons = tc.pool.mk_app(fm_f, cons_c_cs);
        let fc = tc.pool.mk_app(vf, vc);
        let fm_cs = tc.pool.mk_app(fm_f, vcs);
        let app_u8 = const_l0_app(tc, append_n, u8_c);
        let expected_cons = app2(tc, app_u8, fc, fm_cs);
        if !def_eq_ok(env, tc, fm_nil, nil_u8) || !def_eq_ok(env, tc, fm_cons, expected_cons) {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`List.flatMap` violates canonical flatMap equations",
            ));
        }
    }

    // 5. `List.toByteArray` & `List.toByteArray.loop`:
    //    `loop [] r ≡ r`
    //    `loop (b :: bs) (ByteArray.mk (Array.mk xs)) ≡ loop bs (ByteArray.mk (Array.mk (List.concat xs b)))`
    //    `toByteArray bs ≡ loop bs (ByteArray.mk (Array.mk []))`
    {
        let list_u8 = const_l0_app(tc, list.list, u8_c);
        let nil_u8 = const_l0_app(tc, list.nil, u8_c);
        let cons_u8 = const_l0_app(tc, list.cons, u8_c);
        let arr_mk_u8 = const_l0_app(tc, arr_mk_n, u8_c);
        let ba_mk_c = tc.pool.mk_const(ba_mk_n, &[]);
        let cat_u8 = const_l0_app(tc, concat_n, u8_c);

        let fv_b = tc.local_ctx.push_local(u8_c, BinderInfo::Default);
        let fv_bs = tc.local_ctx.push_local(list_u8, BinderInfo::Default);
        let fv_xs = tc.local_ctx.push_local(list_u8, BinderInfo::Default);
        let fv_r = tc.local_ctx.push_local(ba_c, BinderInfo::Default);
        let vb = tc.pool.mk_fvar(fv_b);
        let vbs = tc.pool.mk_fvar(fv_bs);
        let vxs = tc.pool.mk_fvar(fv_xs);
        let vr = tc.pool.mk_fvar(fv_r);

        let arr_empty = tc.pool.mk_app(arr_mk_u8, nil_u8);
        let ba_empty = tc.pool.mk_app(ba_mk_c, arr_empty);
        let arr_xs = tc.pool.mk_app(arr_mk_u8, vxs);
        let ba_xs = tc.pool.mk_app(ba_mk_c, arr_xs);
        let xs_cat_b = app2(tc, cat_u8, vxs, vb);
        let arr_xs_b = tc.pool.mk_app(arr_mk_u8, xs_cat_b);
        let ba_xs_b = tc.pool.mk_app(ba_mk_c, arr_xs_b);
        let cons_b_bs = app2(tc, cons_u8, vb, vbs);

        let loop_nil = call2(tc, to_ba_loop_n, nil_u8, vr);
        let loop_cons = call2(tc, to_ba_loop_n, cons_b_bs, ba_xs);
        let loop_step = call2(tc, to_ba_loop_n, vbs, ba_xs_b);
        let to_ba_bs = call1(tc, to_ba_n, vbs);
        let loop_init = call2(tc, to_ba_loop_n, vbs, ba_empty);
        if !def_eq_ok(env, tc, loop_nil, vr)
            || !def_eq_ok(env, tc, loop_cons, loop_step)
            || !def_eq_ok(env, tc, to_ba_bs, loop_init)
        {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`List.toByteArray` violates canonical ByteArray accumulation equations",
            ));
        }
    }

    // 6. `List.utf8Encode l ≡ List.toByteArray (List.flatMap String.utf8EncodeChar l)`.
    {
        let list_char = const_l0_app(tc, list.list, char_c);
        let fv_l = tc.local_ctx.push_local(list_char, BinderInfo::Default);
        let vl = tc.pool.mk_fvar(fv_l);
        let lhs = call1(tc, utf8_enc_n, vl);
        let fm_c = tc
            .pool
            .mk_const(flat_map_n, &[LevelId::ZERO, LevelId::ZERO]);
        let fm1 = tc.pool.mk_app(fm_c, char_c);
        let fm2 = tc.pool.mk_app(fm1, u8_c);
        let enc_fn = tc.pool.mk_const(enc_char_n, &[]);
        let fm3 = tc.pool.mk_app(fm2, enc_fn);
        let bytes = tc.pool.mk_app(fm3, vl);
        let rhs = call1(tc, to_ba_n, bytes);
        if !def_eq_ok(env, tc, lhs, rhs) {
            tc.local_ctx.pop_to(saved);
            return Err(pin_err(
                "`List.utf8Encode` body does not match `List.toByteArray (List.flatMap String.utf8EncodeChar l)`",
            ));
        }
    }

    let _ = arr_n;
    tc.local_ctx.pop_to(saved);
    Ok(utf8_enc_n)
}

#[allow(clippy::too_many_arguments)]
fn check_string_family_strict<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nat_family: Option<NatFamily>,
    bool_family: Option<BoolFamily>,
    list_family: Option<ListFamily>,
    verified_nat: &VerifiedNatOps,
    u32_repr: Option<UInt32Repr>,
    char_info: Option<(NameId, NameId)>,
    ba_info: Option<ByteArrayFamily>,
) -> Result<(), KernelError> {
    let str_decl = idx.get_path(arena, &["String"]);
    let oba_decl = idx.get_path(arena, &["String", "ofByteArray"]);
    let of_list_decl = idx.get_path(arena, &["String", "ofList"]);
    let mk_decl = idx.get_path(arena, &["String", "mk"]);

    if str_decl.is_none() && oba_decl.is_none() && of_list_decl.is_none() && mk_decl.is_none() {
        return Ok(());
    }

    let (str_n, _, str_d) = idx.require_path(arena, &["String"], "String family")?;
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
    let Some((_, Decl::Constructor(ctor))) = idx.get_or_scan_unique(arena, ctor_n)? else {
        return Err(pin_err(
            "`String` constructor declaration missing or not a `Decl::Constructor`",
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

    let ctor_kind = if name_matches_str_path(arena, ctor_n, &["String", "ofByteArray"])
        && ctor.num_fields == 2
    {
        let Some(ByteArrayFamily {
            ba_n,
            arr_n,
            u8_n,
            bitvec_n,
            fin_n,
            utf8_n: Some(utf8_n),
        }) = ba_info
        else {
            return Err(pin_err(
                "`String.ofByteArray` requires pinned built-ins `ByteArray` and `ByteArray.IsValidUTF8`",
            ));
        };
        let ok = (|| {
            let (d0, r1) = expect_forall(arena, ctor.ty)?;
            if !is_const_no_levels(arena, d0, ba_n) {
                return None;
            }
            let (d1, ret) = expect_forall(arena, r1)?;
            let (pred, arg) = expect_app(arena, d1)?;
            if is_const_no_levels(arena, pred, utf8_n)
                && is_bvar(arena, arg, 0)
                && is_const_no_levels(arena, ret, str_n)
            {
                Some(())
            } else {
                None
            }
        })()
        .is_some();
        if !ok {
            return Err(pin_err(
                "`String.ofByteArray` constructor does not match `(toByteArray : ByteArray) -> ByteArray.IsValidUTF8 toByteArray -> String`",
            ));
        }
        StringCtorKind::OfByteArray {
            ctor_n,
            ba_n,
            array_n: arr_n,
            u8_n,
            bitvec_n,
            fin_n,
        }
    } else if (name_matches_str_path(arena, ctor_n, &["String", "mk"])
        || name_matches_str_path(arena, ctor_n, &["String", "ofList"]))
        && ctor.num_fields == 1
    {
        let (Some(lf), Some((char_n, _))) = (list_family, char_info) else {
            return Err(pin_err(
                "`String.mk`/`String.ofList` constructor requires pinned built-ins `List` and `Char`",
            ));
        };
        let ok = expect_forall(arena, ctor.ty).is_some_and(|(dom, ret)| {
            is_list_of_const(arena, pool, dom, lf.list, char_n)
                && is_const_no_levels(arena, ret, str_n)
        });
        if !ok {
            return Err(pin_err(
                "`String` constructor does not match canonical `List Char -> String`",
            ));
        }
        StringCtorKind::OfListCtor { ctor_n }
    } else {
        return Err(pin_err(
            "`String` constructor does not match canonical `String.ofByteArray` or `String.mk : List Char -> String`",
        ));
    };

    if let Some((oba_n, _, _)) = oba_decl {
        if oba_n != ctor_n {
            return Err(pin_err(
                "`String.ofByteArray` must be the constructor of `String`",
            ));
        }
    }

    // If `String` is ByteArray-backed AND either `String.ofList` or `String.mk` is defined (or
    // `ByteArray.IsValidUTF8` exists), verify the complete UTF-8 encoding pipeline once!
    let mut verified_utf8_enc_n: Option<NameId> = None;
    if let StringCtorKind::OfByteArray {
        ba_n,
        array_n,
        u8_n,
        bitvec_n,
        fin_n,
        ..
    } = ctor_kind
    {
        let (Some(nat), Some(bf), Some(lf), Some(u32_r), Some((char_n, _))) =
            (nat_family, bool_family, list_family, u32_repr, char_info)
        else {
            return Err(pin_err(
                "`String.ofByteArray` requires pinned `Nat`, `Bool`, `List`, `UInt32`, and `Char`",
            ));
        };
        let enc_n = verify_utf8_encode_chain(
            arena,
            idx,
            env,
            tc,
            nat,
            bf,
            lf,
            verified_nat,
            u32_r,
            char_n,
            ba_n,
            array_n,
            u8_n,
            bitvec_n,
            fin_n,
        )?;
        verified_utf8_enc_n = Some(enc_n);
    }

    // Validate signatures AND symbolic bodies of `String.ofList` and `String.mk` (closing MAJOR-1)!
    for (label, maybe_decl) in [("String.ofList", of_list_decl), ("String.mk", mk_decl)] {
        let Some((dn, _, decl)) = maybe_decl else {
            continue;
        };
        if dn == ctor_n {
            continue;
        }
        let (Some(lf), Some((char_n, _))) = (list_family, char_info) else {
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
            is_list_of_const(arena, pool, dom, lf.list, char_n)
                && is_const_no_levels(arena, ret, str_n)
        });
        if *safety != DefinitionSafety::Safe || !level_params.is_empty() || !ty_ok {
            return Err(pin_err(format!(
                "`{label}` must have canonical signature `List.{{0}} Char -> String` with no level params"
            )));
        }

        // Body check on abstract `l : List Char`!
        let saved = tc.local_ctx.len();
        let char_c = tc.pool.mk_const(char_n, &[]);
        let list_char = const_l0_app(tc, lf.list, char_c);
        let fv_l = tc.local_ctx.push_local(list_char, BinderInfo::Default);
        let vl = tc.pool.mk_fvar(fv_l);
        let call = call1(tc, dn, vl);

        let body_ok = match ctor_kind {
            StringCtorKind::OfListCtor { ctor_n: c_n } => {
                let expected = call1(tc, c_n, vl);
                def_eq_ok(env, tc, call, expected)
            }
            StringCtorKind::OfByteArray { ctor_n: oba_n, .. } => {
                let utf8_enc_n = verified_utf8_enc_n.expect("verified above");
                let w = whnf(env, tc, call)?;
                let clean = tc.pool.strip_mdata(w);
                let mut sp = Vec::new();
                let h = unwrap_app_spine_into(&tc.pool, clean, &mut sp)?;
                let is_oba = tc.pool.get_expr(h).is_some_and(|hh| {
                    hh.tag == ExprTag::Const && NameId(hh.a) == oba_n && sp.len() == 2
                });
                let expected_ba = call1(tc, utf8_enc_n, vl);
                is_oba && def_eq_ok(env, tc, sp[0], expected_ba)
            }
        };
        tc.local_ctx.pop_to(saved);
        if !body_ok {
            return Err(pin_err(format!(
                "`{label}` body violates canonical string construction on abstract `List Char`"
            )));
        }
    }

    Ok(())
}

/// Verify every canonical Lean 4 built-in primitive present in `arena` against its expected
/// structural signature, inductive/constructor/recursor layout, and pure non-native symbolic
/// definitional semantics.
///
/// Returns `Ok(BuiltinsPinReport)` when every declared built-in primitive matches canonical Lean 4
/// specifications, or `Err(KernelError)` with code `"BUILTIN_PIN_VIOLATION"` upon any mismatch
/// or forgery attempt.
pub fn verify_builtins(arena: &GlobalArena) -> Result<BuiltinsPinReport, KernelError> {
    let idx = DeclIndex::build(arena)?;
    if idx.by_name.is_empty() {
        return Ok(BuiltinsPinReport::default());
    }

    let mut pool = LevelPool::from_arena(arena);

    let nat_family = check_nat_family(arena, &idx, &mut pool)?;
    let bool_family = check_bool_family(arena, &idx, &mut pool)?;
    let list_family = check_list_family(arena, &idx, &mut pool)?;
    let eq_n = check_eq_and_quot_family(arena, &idx)?;
    check_type_annotations(arena, &idx, &mut pool)?;

    // Build a single scoped non-native `KernelEnv` only if any symbolic check is required
    // (`Nat.*` ops, `UInt32`, `Char`, `ByteArray`, `String`).
    let need_symbolic_env = idx.get_path(arena, &["UInt32"]).is_some()
        || idx.get_path(arena, &["Char"]).is_some()
        || idx.get_path(arena, &["Char", "ofNat"]).is_some()
        || idx.get_path(arena, &["ByteArray"]).is_some()
        || idx.get_path(arena, &["ByteArray", "IsValidUTF8"]).is_some()
        || idx.get_path(arena, &["String"]).is_some()
        || idx.get_path(arena, &["String", "ofByteArray"]).is_some()
        || idx.get_path(arena, &["String", "ofList"]).is_some()
        || idx.get_path(arena, &["String", "mk"]).is_some()
        || [
            "add",
            "sub",
            "mul",
            "pow",
            "gcd",
            "mod",
            "div",
            "beq",
            "ble",
            "land",
            "lor",
            "xor",
            "shiftLeft",
            "shiftRight",
        ]
        .iter()
        .any(|seg| idx.get_path(arena, &["Nat", seg]).is_some());

    if need_symbolic_env {
        let penv = ParallelEnv::new(arena);
        populate_scoped_parallel_env_metadata(arena, &penv);
        let mut env = KernelEnv::new_parallel(arena, &penv, None, CheckPolicy::OleanLibrary);
        // CRITICAL: disable all 14 native binary Nat shortcuts so every symbolic equation evaluates
        // the genuine Lean definition body via pure delta/beta/iota/proj reduction!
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

        // Phase 1: Verify all 14 `Nat.*` operators in dependency order BEFORE `UInt32`/`Char`/`String`!
        let verified_nat = check_nat_ops(
            arena,
            &idx,
            &mut pool,
            &env,
            &mut tc,
            nat_family,
            bool_family,
        )?;

        // SOUNDNESS: Every `Nat.*` operator stored in `verified_nat` has just been symbolically
        // proved equivalent to its native arithmetic semantics for ALL `ℕ × ℕ` with native
        // shortcuts disabled. Re-enabling ONLY those already-verified shortcuts for Phase 2
        // prevents Peano blowup on large constant literals like `2^32` or `0x110000`.
        env.well_known.nat_add = verified_nat.add;
        env.well_known.nat_sub = verified_nat.sub;
        env.well_known.nat_mul = verified_nat.mul;
        env.well_known.nat_pow = verified_nat.pow;
        env.well_known.nat_div = verified_nat.div;
        env.well_known.nat_mod = verified_nat.mod_n;
        env.well_known.nat_beq = verified_nat.beq;
        env.well_known.nat_ble = verified_nat.ble;

        // Phase 2: Strictly pin `UInt32`, `Char`/`Char.mk`/`Char.ofNat`, `ByteArray`/`IsValidUTF8`,
        // and `String`/`String.ofList`/`String.mk`!
        let u32_repr = check_uint32_strict(
            arena,
            &idx,
            &mut pool,
            &env,
            &mut tc,
            nat_family,
            &verified_nat,
        )?;
        let char_info = check_char_family_strict(
            arena,
            &idx,
            &mut pool,
            &env,
            &mut tc,
            nat_family,
            bool_family,
            &verified_nat,
            u32_repr,
        )?;
        let ba_info = if let (Some(nat), Some(lf)) = (nat_family, list_family) {
            check_uint8_array_bytearray_strict(
                arena,
                &idx,
                &mut pool,
                &env,
                &mut tc,
                nat,
                lf,
                &verified_nat,
                char_info.map(|c| c.0),
                eq_n,
            )?
        } else if idx.get_path(arena, &["ByteArray"]).is_some()
            || idx.get_path(arena, &["ByteArray", "IsValidUTF8"]).is_some()
        {
            return Err(pin_err(
                "`ByteArray` requires pinned built-ins `Nat` and `List`",
            ));
        } else {
            None
        };
        check_string_family_strict(
            arena,
            &idx,
            &mut pool,
            &env,
            &mut tc,
            nat_family,
            bool_family,
            list_family,
            &verified_nat,
            u32_repr,
            char_info,
            ba_info,
        )?;
    }

    let mut verified_names = Vec::new();
    for &dotted in CANONICAL_BUILTIN_NAMES {
        let segs: Vec<&str> = dotted.split('.').collect();
        if idx.get_path(arena, &segs).is_some() {
            verified_names.push(dotted);
        }
    }

    Ok(BuiltinsPinReport {
        verified_count: verified_names.len(),
        verified_names,
    })
}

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

    #[test]
    fn builtins_watchlist_detects_direct_and_transitive_helper_modifications() {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let prop = arena.intern_sort(LevelId::ZERO);
        let eb0 = arena.intern_bvar(0);

        // Transitive helper `CustomHelper` referenced by a pinned built-in (`Nat.add`).
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_helper = arena.intern_name_str(NameId::ANONYMOUS, "CustomHelper");
        let e_nat = arena.intern_const(n_nat, &[]);
        let e_helper = arena.intern_const(n_helper, &[]);

        arena.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_helper,
            level_params: Box::default(),
            ty: e_nat,
            is_unsafe: false,
        });
        let add_ty_inner =
            arena.intern_forall(NameId::ANONYMOUS, e_nat, e_nat, BinderInfo::Default);
        let add_ty =
            arena.intern_forall(NameId::ANONYMOUS, e_nat, add_ty_inner, BinderInfo::Default);
        let add_val_inner =
            arena.intern_lam(NameId::ANONYMOUS, e_nat, e_helper, BinderInfo::Default);
        let add_val =
            arena.intern_lam(NameId::ANONYMOUS, e_nat, add_val_inner, BinderInfo::Default);
        arena.push_decl(Decl::Definition {
            name: n_add,
            level_params: Box::default(),
            ty: add_ty,
            val: add_val,
            hints: crate::types::ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![n_add].into(),
        });

        let base_len = arena.decls.len();
        let wl = BuiltinsPinWatchlist::from_arena(&arena);

        // 1. Unrelated delta does NOT trigger.
        let n_other = arena.intern_name_str(NameId::ANONYMOUS, "UserThm");
        let id_ty = arena.intern_forall(NameId::ANONYMOUS, prop, prop, BinderInfo::Default);
        let id_val = arena.intern_lam(NameId::ANONYMOUS, prop, eb0, BinderInfo::Default);
        arena.push_decl(Decl::Theorem {
            name: n_other,
            level_params: Box::default(),
            ty: id_ty,
            val: id_val,
            all: vec![n_other].into(),
        });
        assert!(!wl.delta_touches_builtins(&arena, base_len, &[], &[]));

        // 2. Upgrading `CustomHelper` (index 1, transitive dep of `Nat.add`) MUST trigger!
        assert!(wl.delta_touches_builtins(&arena, base_len, &[1], &[]));

        // 3. Introducing a previously absent companion (`Nat.div.go`) MUST trigger!
        let n_div = arena.intern_name_str(n_nat, "div");
        let n_div_go = arena.intern_name_str(n_div, "go");
        arena.push_decl(Decl::Axiom {
            name: n_div_go,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        assert!(wl.delta_touches_builtins(&arena, base_len, &[], &[]));
    }
}

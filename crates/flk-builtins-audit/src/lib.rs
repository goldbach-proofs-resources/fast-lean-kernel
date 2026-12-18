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

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

use rustc_hash::{FxHashMap, FxHashSet};

use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{
    ConstructorInfo, Decl, DeclId, DefinitionSafety, ExprId, ExprTag, FVarId, InductiveInfo,
    KernelError, LevelId, LevelNode, NameId, NameNode, QuotKind, RecursorInfo, RecursorRule,
};
use flk_kernel::audit_support::{
    format_name, AuditEval, AuditProgram, AuditScope as Scope, AuditVal as V, Levels, NatOp, U,
};
use flk_kernel::DirectProgram;

/// Formats an interned `NameId` as a dotted string (cycle-guarded).
fn name_to_string(arena: &GlobalArena, name: NameId) -> String {
    format_name(arena, name)
}

/// Returns `true` iff `name` is an exact `NameNode::Str` chain matching `path` rooted at `Anonymous`.
fn name_matches_str_path(arena: &GlobalArena, name: NameId, path: &[&str]) -> bool {
    let mut cur = name;
    for seg in path.iter().rev() {
        let Some(node) = arena.names.get(cur.0 as usize) else {
            return false;
        };
        match node {
            NameNode::Str { parent, s } if s.as_ref() == *seg => {
                cur = *parent;
            }
            NameNode::Anonymous | NameNode::Str { .. } | NameNode::Num { .. } => return false,
        }
    }
    matches!(arena.names.get(cur.0 as usize), Some(NameNode::Anonymous))
}

/// Lightweight arena level checker backed directly by `kernel_v2::level::Levels`.
struct LevelPool<'a> {
    arena: &'a GlobalArena,
    levels: Levels,
}

impl<'a> LevelPool<'a> {
    fn from_arena(arena: &'a GlobalArena) -> Self {
        Self {
            arena,
            levels: Levels::new(),
        }
    }

    fn eval_level(&mut self, l: LevelId) -> Option<U> {
        let mut stack: Vec<(LevelId, bool)> = vec![(l, false)];
        let mut vals: FxHashMap<LevelId, U> = FxHashMap::default();
        while let Some((cur, done)) = stack.pop() {
            if vals.contains_key(&cur) {
                continue;
            }
            let node = *self.arena.levels.get(cur.0 as usize)?;
            if !done {
                match node {
                    LevelNode::Zero => {
                        vals.insert(cur, 0);
                    }
                    LevelNode::Param(n) => {
                        let u = self.levels.param(n.0);
                        vals.insert(cur, u);
                    }
                    LevelNode::Succ(a) => {
                        stack.push((cur, true));
                        stack.push((a, false));
                    }
                    LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                        stack.push((cur, true));
                        stack.push((b, false));
                        stack.push((a, false));
                    }
                }
            } else {
                let u = match node {
                    LevelNode::Succ(a) => self.levels.succ(vals[&a]),
                    LevelNode::Max(a, b) => self.levels.max(vals[&a], vals[&b]),
                    LevelNode::IMax(a, b) => self.levels.imax(vals[&a], vals[&b]),
                    LevelNode::Zero | LevelNode::Param(_) => unreachable!(),
                };
                vals.insert(cur, u);
            }
        }
        vals.get(&l).copied()
    }
}

/// Canonical list of all Lean 4 built-in primitive names audited under `--verify-builtins`.
///
/// Covers all core kernel-dispatched and type-annotation primitives (`Nat`, `Nat.zero`,
/// `Nat.succ`, 14 `Nat.*` binary operators, `Bool`, `Bool.false`, `Bool.true`, `String`,
/// `String.ofList`, `String.mk`, `List`, `List.nil`, `List.cons`, `Char`, `Char.ofNat`,
/// `UInt32`, `Eq`, `Eq.refl`, `Eq.rec`, `Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind`, `outParam`,
/// `semiOutParam`, `optParam`, `autoParam`) together with Lean 4.25+/4.36 recursor and
/// UTF-8 `String` representation companions (`Nat.rec`, `Bool.rec`, `String.ofByteArray`,
/// `ByteArray`, `ByteArray.IsValidUTF8`).
///
/// Note (`IND-104`): `Decidable`, `dite`, and `ite` are NOT directly dispatched by `flk-kernel`
/// after `IND-001` removed the unsafe `compute.rs` `dite`/`ite`/`List.*` shortcuts, so they live
/// in `WATCHED_STATIC_PATHS` solely as structural companions referenced by `Nat.div`/`mod`/`gcd`/
/// `bitwise`/`Char.ofNat`. Any future kernel shortcut dispatching on them MUST promote them into
/// `CANONICAL_BUILTIN_NAMES` with direct pinning in `verify_builtins`.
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
    "Eq.rec",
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
    &["Eq", "rec"],
    &["Quot"],
    &["Quot", "mk"],
    &["Quot", "lift"],
    &["Quot", "ind"],
    &["outParam"],
    &["semiOutParam"],
    &["optParam"],
    &["autoParam"],
];

/// Structural companion paths watched by `DeclIndex` and `BuiltinsPinWatchlist` (in addition to
/// `CANONICAL_BUILTIN_NAMES`) because canonical Lean 4 bodies of `Nat.div`/`mod`/`gcd`/`bitwise`,
/// `UInt32`, `Char.ofNat`, `ByteArray`, and `String.ofList` transitively reference them.
///
/// **IND-104 boundary invariant**:
/// - None of these companion-only symbols (including `Decidable`, `dite`, and `ite`, whose
///   `compute.rs` shortcuts were removed in `IND-001`) are directly dispatched by `flk-kernel`
///   native reduction.
/// - Any future shortcut added to `flk-kernel` (e.g., `Decidable`/`dite`/`ite` or `List.*`)
///   MUST promote its dispatched constant(s) out of `COMPANION_WATCHED_PATHS` into
///   `CANONICAL_BUILTIN_NAMES` with direct structural/symbolic pinning in `verify_builtins`.
#[cfg(test)]
const COMPANION_WATCHED_PATHS: &[&[&str]] = &[
    &["Nat", "pred"],
    &["Nat", "modCore"],
    &["Nat", "modCore", "go"],
    &["Nat", "div", "go"],
    &["Nat", "bitwise"],
    &["Nat", "le"],
    &["Nat", "le", "refl"],
    &["Nat", "le", "step"],
    &["Nat", "lt"],
    &["Nat", "decEq"],
    &["Nat", "decLe"],
    &["Nat", "decLt"],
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
    &["UInt32", "ofBitVec"],
    &["UInt32", "mk"],
    &["Char", "mk"],
    &["Char", "ofNatAux"],
    &["List", "append"],
    &["List", "concat"],
    &["List", "flatMap"],
    &["List", "toByteArray"],
    &["List", "toByteArray", "loop"],
    &["List", "utf8Encode"],
    &["Array"],
    &["Array", "mk"],
    &["ByteArray", "mk"],
    &["ByteArray", "IsValidUTF8", "intro"],
    &["String", "utf8EncodeChar"],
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
                        watched_names.insert(sname);
                        if let Some(sdid) = arena.get_decl_id(sname) {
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
                    ExprTag::BVar
                    | ExprTag::Sort
                    | ExprTag::LitNat
                    | ExprTag::LitStr
                    | ExprTag::FVar => {}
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

/// O(1) leaf-segment pre-filter covering every final segment appearing in `WATCHED_STATIC_PATHS`.
/// Rejects >99% of user declarations in a single match before walking parent chains.
#[inline]
fn is_watched_leaf_segment(leaf: &str) -> bool {
    matches!(
        leaf,
        "Nat"
            | "zero"
            | "succ"
            | "rec"
            | "pred"
            | "add"
            | "sub"
            | "mul"
            | "pow"
            | "gcd"
            | "mod"
            | "modCore"
            | "go"
            | "div"
            | "beq"
            | "ble"
            | "bitwise"
            | "land"
            | "lor"
            | "xor"
            | "shiftLeft"
            | "shiftRight"
            | "le"
            | "refl"
            | "step"
            | "lt"
            | "decEq"
            | "decLe"
            | "decLt"
            | "Bool"
            | "false"
            | "true"
            | "and"
            | "or"
            | "bne"
            | "Or"
            | "inl"
            | "inr"
            | "And"
            | "intro"
            | "PSigma"
            | "mk"
            | "Acc"
            | "WellFounded"
            | "fix"
            | "fixF"
            | "Decidable"
            | "dite"
            | "ite"
            | "Fin"
            | "BitVec"
            | "ofFin"
            | "UInt8"
            | "ofBitVec"
            | "ofNat"
            | "UInt32"
            | "Char"
            | "ofNatAux"
            | "List"
            | "nil"
            | "cons"
            | "append"
            | "concat"
            | "flatMap"
            | "toByteArray"
            | "loop"
            | "utf8Encode"
            | "Array"
            | "ByteArray"
            | "IsValidUTF8"
            | "String"
            | "ofByteArray"
            | "ofList"
            | "utf8EncodeChar"
            | "Eq"
            | "Quot"
            | "lift"
            | "ind"
            | "outParam"
            | "semiOutParam"
            | "optParam"
            | "autoParam"
    )
}

/// Return `true` iff `nid` matches any canonical built-in or structural companion name path.
pub fn is_pinned_or_companion_name(arena: &GlobalArena, nid: NameId) -> bool {
    let Some(NameNode::Str { s, .. }) = arena.names.get(nid.0 as usize) else {
        return false;
    };
    if !is_watched_leaf_segment(s.as_ref()) {
        return false;
    }
    WATCHED_STATIC_PATHS
        .iter()
        .any(|path| name_matches_str_path(arena, nid, path))
}

const MAX_AUDIT_SUBSET_DECLS: usize = 16_384;
const MAX_AUDIT_SUBSET_EXPRS: usize = 524_288;

/// Pure-structural (zero symbolic evaluation) extraction of the tiny transitive declaration
/// subgraph reachable from `WATCHED_STATIC_PATHS` into a self-contained `GlobalArena`.
///
/// Used to unlock consuming-mode verification (`check_arena_v2_consuming`) under
/// `--verify-builtins` WITHOUT ever exposing an unverified arena to `AuditEval`:
/// 1. Extract this tiny subset (< 1 MiB for canonical Lean 4) purely structurally before consuming.
/// 2. Run `check_arena_v2_consuming(&mut arena, config)`.
/// 3. ONLY if the kernel returns `Accepted`, run `verify_builtins(&mini_arena)`.
///
/// Returns `None` (causing callers to fall back to non-consuming verification + post-check) if
/// the unverified input contains out-of-bounds indices, cycles, malformed inductive spans, or an
/// unusually large watched-builtin closure (> 16k decls or > 512k exprs).
pub fn extract_builtins_audit_subset(arena: &GlobalArena) -> Option<GlobalArena> {
    let mut decl_stack: Vec<DeclId> = Vec::new();
    for &path in WATCHED_STATIC_PATHS {
        if let Some(nid) = arena.lookup_name_path(path) {
            if let Some(did) = arena.get_decl_id(nid) {
                decl_stack.push(did);
            }
        }
    }
    if decl_stack.is_empty() {
        return Some(GlobalArena::new());
    }

    // Build decl -> inductive block map so any reachable member pulls its full inductive block.
    let mut block_of_decl: FxHashMap<u32, usize> = FxHashMap::default();
    for (bidx, span) in arena.inductive_blocks.iter().enumerate() {
        if span.types_start >= span.types_end
            || span.types_end != span.ctors_start
            || span.ctors_start > span.ctors_end
            || span.ctors_end != span.recs_start
            || span.recs_start > span.recs_end
            || (span.recs_end as usize) > arena.decls.len()
        {
            return None;
        }
        for d in span.types_start..span.recs_end {
            if block_of_decl.insert(d, bidx).is_some() {
                return None;
            }
        }
    }

    let mut seen_decls: FxHashSet<u32> = FxHashSet::default();
    let mut seen_exprs: FxHashSet<u32> = FxHashSet::default();
    let mut expr_stack: Vec<ExprId> = Vec::new();
    let mut watched_names_scratch: FxHashSet<NameId> = FxHashSet::default();

    while let Some(did) = decl_stack.pop() {
        if (did.0 as usize) >= arena.decls.len() {
            return None;
        }
        if !seen_decls.insert(did.0) {
            continue;
        }
        if seen_decls.len() > MAX_AUDIT_SUBSET_DECLS {
            return None;
        }
        if let Some(&bidx) = block_of_decl.get(&did.0) {
            let span = arena.inductive_blocks[bidx];
            for member in span.types_start..span.recs_end {
                if !seen_decls.contains(&member) {
                    decl_stack.push(DeclId(member));
                }
            }
        }
        let decl = &arena.decls[did.0 as usize];
        push_decl_exprs_and_names(
            decl,
            &mut expr_stack,
            &mut watched_names_scratch,
            arena,
            &mut decl_stack,
        );
        while let Some(eid) = expr_stack.pop() {
            if (eid.0 as usize) >= arena.expr_hot.len() {
                return None;
            }
            if !seen_exprs.insert(eid.0) {
                continue;
            }
            if seen_exprs.len() > MAX_AUDIT_SUBSET_EXPRS {
                return None;
            }
            let hot = arena.expr_hot[eid.0 as usize];
            match hot.tag {
                ExprTag::Const => {
                    if let Some(cdid) = arena.get_decl_id(NameId(hot.a)) {
                        if !seen_decls.contains(&cdid.0) {
                            decl_stack.push(cdid);
                        }
                    }
                }
                ExprTag::Proj => {
                    if let Some(sdid) = arena.get_decl_id(NameId(hot.a)) {
                        if !seen_decls.contains(&sdid.0) {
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
                ExprTag::BVar
                | ExprTag::Sort
                | ExprTag::LitNat
                | ExprTag::LitStr
                | ExprTag::FVar => {}
            }
        }
    }

    let mut ordered_decls: Vec<u32> = seen_decls.into_iter().collect();
    ordered_decls.sort_unstable();

    let mut dst = GlobalArena::new();
    let mut name_map: FxHashMap<NameId, NameId> = FxHashMap::default();
    name_map.insert(NameId::ANONYMOUS, NameId::ANONYMOUS);
    let mut level_map: FxHashMap<LevelId, LevelId> = FxHashMap::default();
    level_map.insert(LevelId::ZERO, LevelId::ZERO);
    let mut expr_map: FxHashMap<ExprId, ExprId> = FxHashMap::default();

    let copy_name = |src_id: NameId,
                     map: &mut FxHashMap<NameId, NameId>,
                     dst: &mut GlobalArena|
     -> Option<NameId> {
        if let Some(&mapped) = map.get(&src_id) {
            return Some(mapped);
        }
        let mut chain: Vec<NameId> = Vec::new();
        let mut visiting: FxHashSet<NameId> = FxHashSet::default();
        let mut cur = src_id;
        while !map.contains_key(&cur) {
            if !visiting.insert(cur) || (cur.0 as usize) >= arena.names.len() {
                return None;
            }
            chain.push(cur);
            cur = match &arena.names[cur.0 as usize] {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Str { parent, .. } | NameNode::Num { parent, .. } => *parent,
            };
        }
        for nid in chain.into_iter().rev() {
            let out = match &arena.names[nid.0 as usize] {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Str { parent, s } => {
                    let p = *map.get(parent)?;
                    dst.intern_name_str(p, s)
                }
                NameNode::Num { parent, n } => {
                    let p = *map.get(parent)?;
                    dst.intern_name_num(p, *n)
                }
            };
            map.insert(nid, out);
        }
        map.get(&src_id).copied()
    };

    let copy_level = |src_lv: LevelId,
                      lmap: &mut FxHashMap<LevelId, LevelId>,
                      nmap: &mut FxHashMap<NameId, NameId>,
                      dst: &mut GlobalArena|
     -> Option<LevelId> {
        if let Some(&mapped) = lmap.get(&src_lv) {
            return Some(mapped);
        }
        let mut stack: Vec<(LevelId, bool)> = vec![(src_lv, false)];
        let mut visiting: FxHashSet<LevelId> = FxHashSet::default();
        while let Some((cur, done)) = stack.pop() {
            if lmap.contains_key(&cur) {
                continue;
            }
            let &node = arena.levels.get(cur.0 as usize)?;
            if !done {
                if !visiting.insert(cur) {
                    return None;
                }
                match node {
                    LevelNode::Zero => {
                        visiting.remove(&cur);
                        lmap.insert(cur, LevelId::ZERO);
                    }
                    LevelNode::Param(p) => {
                        visiting.remove(&cur);
                        let pn = copy_name(p, nmap, dst)?;
                        let id = dst.intern_level(LevelNode::Param(pn));
                        lmap.insert(cur, id);
                    }
                    LevelNode::Succ(a) => {
                        stack.push((cur, true));
                        if !lmap.contains_key(&a) {
                            stack.push((a, false));
                        }
                    }
                    LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                        stack.push((cur, true));
                        if !lmap.contains_key(&b) {
                            stack.push((b, false));
                        }
                        if !lmap.contains_key(&a) {
                            stack.push((a, false));
                        }
                    }
                }
            } else {
                visiting.remove(&cur);
                let out = match node {
                    LevelNode::Zero => LevelId::ZERO,
                    LevelNode::Param(p) => {
                        let pn = copy_name(p, nmap, dst)?;
                        dst.intern_level(LevelNode::Param(pn))
                    }
                    LevelNode::Succ(a) => dst.intern_level(LevelNode::Succ(*lmap.get(&a)?)),
                    LevelNode::Max(a, b) => {
                        dst.intern_level(LevelNode::Max(*lmap.get(&a)?, *lmap.get(&b)?))
                    }
                    LevelNode::IMax(a, b) => {
                        dst.intern_level(LevelNode::IMax(*lmap.get(&a)?, *lmap.get(&b)?))
                    }
                };
                lmap.insert(cur, out);
            }
        }
        lmap.get(&src_lv).copied()
    };

    let copy_expr = |src_e: ExprId,
                     emap: &mut FxHashMap<ExprId, ExprId>,
                     lmap: &mut FxHashMap<LevelId, LevelId>,
                     nmap: &mut FxHashMap<NameId, NameId>,
                     dst: &mut GlobalArena|
     -> Option<ExprId> {
        if let Some(&mapped) = emap.get(&src_e) {
            return Some(mapped);
        }
        let mut stack: Vec<(ExprId, bool)> = vec![(src_e, false)];
        let mut visiting: FxHashSet<ExprId> = FxHashSet::default();
        let mut lv_buf: Vec<LevelId> = Vec::new();
        while let Some((cur, done)) = stack.pop() {
            if emap.contains_key(&cur) {
                continue;
            }
            let &hot = arena.expr_hot.get(cur.0 as usize)?;
            if !done {
                if !visiting.insert(cur) {
                    return None;
                }
                match hot.tag {
                    ExprTag::BVar => {
                        visiting.remove(&cur);
                        emap.insert(cur, dst.intern_bvar(hot.a));
                    }
                    ExprTag::FVar => {
                        visiting.remove(&cur);
                        emap.insert(cur, dst.intern_fvar(FVarId(hot.a)));
                    }
                    ExprTag::Sort => {
                        visiting.remove(&cur);
                        let lv = copy_level(LevelId(hot.a), lmap, nmap, dst)?;
                        emap.insert(cur, dst.intern_sort(lv));
                    }
                    ExprTag::Const => {
                        visiting.remove(&cur);
                        let nm = copy_name(NameId(hot.a), nmap, dst)?;
                        let start = hot.b as usize;
                        let end = start.checked_add(hot.c as usize)?;
                        let lvls = arena.cold_levels.get(start..end)?;
                        lv_buf.clear();
                        for &lv in lvls {
                            lv_buf.push(copy_level(lv, lmap, nmap, dst)?);
                        }
                        emap.insert(cur, dst.intern_const(nm, &lv_buf));
                    }
                    ExprTag::LitNat => {
                        visiting.remove(&cur);
                        let id = if hot.c != 0 {
                            let big = arena.cold_bignats.get((hot.c - 1) as usize)?;
                            dst.intern_nat_big(big)
                        } else {
                            let v = ((hot.b as u64) << 32) | (hot.a as u64);
                            dst.intern_nat_u64(v)
                        };
                        emap.insert(cur, id);
                    }
                    ExprTag::LitStr => {
                        visiting.remove(&cur);
                        let s = arena.cold_strings.get(hot.a as usize)?;
                        emap.insert(cur, dst.intern_str(s));
                    }
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        stack.push((cur, true));
                        if !emap.contains_key(&ExprId(hot.b)) {
                            stack.push((ExprId(hot.b), false));
                        }
                        if !emap.contains_key(&ExprId(hot.a)) {
                            stack.push((ExprId(hot.a), false));
                        }
                    }
                    ExprTag::LetE => {
                        stack.push((cur, true));
                        if !emap.contains_key(&ExprId(hot.c)) {
                            stack.push((ExprId(hot.c), false));
                        }
                        if !emap.contains_key(&ExprId(hot.b)) {
                            stack.push((ExprId(hot.b), false));
                        }
                        if !emap.contains_key(&ExprId(hot.a)) {
                            stack.push((ExprId(hot.a), false));
                        }
                    }
                    ExprTag::Proj => {
                        stack.push((cur, true));
                        if !emap.contains_key(&ExprId(hot.c)) {
                            stack.push((ExprId(hot.c), false));
                        }
                    }
                    ExprTag::MData => {
                        stack.push((cur, true));
                        if !emap.contains_key(&ExprId(hot.a)) {
                            stack.push((ExprId(hot.a), false));
                        }
                    }
                }
            } else {
                visiting.remove(&cur);
                let out = match hot.tag {
                    ExprTag::App => {
                        dst.intern_app(*emap.get(&ExprId(hot.a))?, *emap.get(&ExprId(hot.b))?)
                    }
                    ExprTag::Lam => {
                        let binder = *arena.cold_binders.get(hot.c as usize)?;
                        let bn = copy_name(binder.name, nmap, dst)?;
                        dst.intern_lam(
                            bn,
                            *emap.get(&ExprId(hot.a))?,
                            *emap.get(&ExprId(hot.b))?,
                            binder.info,
                        )
                    }
                    ExprTag::ForallE => {
                        let binder = *arena.cold_binders.get(hot.c as usize)?;
                        let bn = copy_name(binder.name, nmap, dst)?;
                        dst.intern_forall(
                            bn,
                            *emap.get(&ExprId(hot.a))?,
                            *emap.get(&ExprId(hot.b))?,
                            binder.info,
                        )
                    }
                    ExprTag::LetE => dst.intern_let(
                        NameId::ANONYMOUS,
                        *emap.get(&ExprId(hot.a))?,
                        *emap.get(&ExprId(hot.b))?,
                        *emap.get(&ExprId(hot.c))?,
                        (hot.flags & flk_ir::types::expr_flags::NON_DEP_LET) != 0,
                    ),
                    ExprTag::Proj => {
                        let sname = copy_name(NameId(hot.a), nmap, dst)?;
                        dst.intern_proj(sname, hot.b, *emap.get(&ExprId(hot.c))?)
                    }
                    ExprTag::MData => dst.intern_mdata(*emap.get(&ExprId(hot.a))?),
                    ExprTag::BVar
                    | ExprTag::FVar
                    | ExprTag::Sort
                    | ExprTag::Const
                    | ExprTag::LitNat
                    | ExprTag::LitStr => *emap.get(&cur)?,
                };
                emap.insert(cur, out);
            }
        }
        emap.get(&src_e).copied()
    };

    let copy_names = |src_ns: &[NameId],
                      nmap: &mut FxHashMap<NameId, NameId>,
                      dst: &mut GlobalArena|
     -> Option<Box<[NameId]>> {
        let mut out = Vec::with_capacity(src_ns.len());
        for &n in src_ns {
            out.push(copy_name(n, nmap, dst)?);
        }
        Some(out.into_boxed_slice())
    };

    let mut emitted_blocks: FxHashSet<usize> = FxHashSet::default();
    for did in ordered_decls {
        if let Some(&bidx) = block_of_decl.get(&did) {
            if !emitted_blocks.insert(bidx) {
                continue;
            }
            let span = arena.inductive_blocks[bidx];
            let mut types = Vec::with_capacity((span.types_end - span.types_start) as usize);
            let mut ctors = Vec::with_capacity((span.ctors_end - span.ctors_start) as usize);
            let mut recs = Vec::with_capacity((span.recs_end - span.recs_start) as usize);
            for d in span.types_start..span.types_end {
                let Decl::Inductive(info) = &arena.decls[d as usize] else {
                    return None;
                };
                types.push(InductiveInfo {
                    name: copy_name(info.name, &mut name_map, &mut dst)?,
                    level_params: copy_names(&info.level_params, &mut name_map, &mut dst)?,
                    ty: copy_expr(
                        info.ty,
                        &mut expr_map,
                        &mut level_map,
                        &mut name_map,
                        &mut dst,
                    )?,
                    num_params: info.num_params,
                    num_indices: info.num_indices,
                    all: copy_names(&info.all, &mut name_map, &mut dst)?,
                    ctors: copy_names(&info.ctors, &mut name_map, &mut dst)?,
                    num_nested: info.num_nested,
                    is_rec: info.is_rec,
                    is_unsafe: info.is_unsafe,
                    is_reflexive: info.is_reflexive,
                });
            }
            for d in span.ctors_start..span.ctors_end {
                let Decl::Constructor(info) = &arena.decls[d as usize] else {
                    return None;
                };
                ctors.push(ConstructorInfo {
                    name: copy_name(info.name, &mut name_map, &mut dst)?,
                    level_params: copy_names(&info.level_params, &mut name_map, &mut dst)?,
                    ty: copy_expr(
                        info.ty,
                        &mut expr_map,
                        &mut level_map,
                        &mut name_map,
                        &mut dst,
                    )?,
                    indep_ind: copy_name(info.indep_ind, &mut name_map, &mut dst)?,
                    cidx: info.cidx,
                    num_params: info.num_params,
                    num_fields: info.num_fields,
                    is_unsafe: info.is_unsafe,
                });
            }
            for d in span.recs_start..span.recs_end {
                let Decl::Recursor(info) = &arena.decls[d as usize] else {
                    return None;
                };
                let mut rules = Vec::with_capacity(info.rules.len());
                for r in info.rules.iter() {
                    rules.push(RecursorRule {
                        ctor: copy_name(r.ctor, &mut name_map, &mut dst)?,
                        nfields: r.nfields,
                        rhs: copy_expr(
                            r.rhs,
                            &mut expr_map,
                            &mut level_map,
                            &mut name_map,
                            &mut dst,
                        )?,
                    });
                }
                recs.push(RecursorInfo {
                    name: copy_name(info.name, &mut name_map, &mut dst)?,
                    level_params: copy_names(&info.level_params, &mut name_map, &mut dst)?,
                    ty: copy_expr(
                        info.ty,
                        &mut expr_map,
                        &mut level_map,
                        &mut name_map,
                        &mut dst,
                    )?,
                    all: copy_names(&info.all, &mut name_map, &mut dst)?,
                    num_params: info.num_params,
                    num_indices: info.num_indices,
                    num_motives: info.num_motives,
                    num_minors: info.num_minors,
                    rules: rules.into_boxed_slice(),
                    k: info.k,
                    is_unsafe: info.is_unsafe,
                });
            }
            dst.push_inductive_block(types, ctors, recs);
            continue;
        }
        let cloned = match &arena.decls[did as usize] {
            Decl::Axiom {
                name,
                level_params,
                ty,
                is_unsafe,
            } => Decl::Axiom {
                name: copy_name(*name, &mut name_map, &mut dst)?,
                level_params: copy_names(level_params, &mut name_map, &mut dst)?,
                ty: copy_expr(*ty, &mut expr_map, &mut level_map, &mut name_map, &mut dst)?,
                is_unsafe: *is_unsafe,
            },
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                hints,
                safety,
                all,
            } => Decl::Definition {
                name: copy_name(*name, &mut name_map, &mut dst)?,
                level_params: copy_names(level_params, &mut name_map, &mut dst)?,
                ty: copy_expr(*ty, &mut expr_map, &mut level_map, &mut name_map, &mut dst)?,
                val: copy_expr(*val, &mut expr_map, &mut level_map, &mut name_map, &mut dst)?,
                hints: *hints,
                safety: *safety,
                all: copy_names(all, &mut name_map, &mut dst)?,
            },
            Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            } => Decl::Theorem {
                name: copy_name(*name, &mut name_map, &mut dst)?,
                level_params: copy_names(level_params, &mut name_map, &mut dst)?,
                ty: copy_expr(*ty, &mut expr_map, &mut level_map, &mut name_map, &mut dst)?,
                val: copy_expr(*val, &mut expr_map, &mut level_map, &mut name_map, &mut dst)?,
                all: copy_names(all, &mut name_map, &mut dst)?,
            },
            Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                is_unsafe,
                all,
            } => Decl::Opaque {
                name: copy_name(*name, &mut name_map, &mut dst)?,
                level_params: copy_names(level_params, &mut name_map, &mut dst)?,
                ty: copy_expr(*ty, &mut expr_map, &mut level_map, &mut name_map, &mut dst)?,
                val: copy_expr(*val, &mut expr_map, &mut level_map, &mut name_map, &mut dst)?,
                is_unsafe: *is_unsafe,
                all: copy_names(all, &mut name_map, &mut dst)?,
            },
            Decl::Quot {
                name,
                level_params,
                ty,
                kind,
            } => Decl::Quot {
                name: copy_name(*name, &mut name_map, &mut dst)?,
                level_params: copy_names(level_params, &mut name_map, &mut dst)?,
                ty: copy_expr(*ty, &mut expr_map, &mut level_map, &mut name_map, &mut dst)?,
                kind: *kind,
            },
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => return None,
        };
        dst.push_decl(cloned);
    }
    Some(dst)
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
            for &n in ind.all.iter() {
                if let Some(rec_n) = arena.lookup_name_str(n, "rec") {
                    enqueue_name(rec_n);
                }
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
        let mut bloom = [0u64; 4];
        let mut min_id = u32::MAX;
        let mut max_id = 0u32;
        for &path in WATCHED_STATIC_PATHS {
            if let Some(nid) = arena.lookup_name_path(path) {
                target_names.insert(nid);
                min_id = min_id.min(nid.0);
                max_id = max_id.max(nid.0);
                let h = nid.0.wrapping_mul(0x9e37_79b9) >> 24;
                bloom[(h >> 6) as usize & 3] |= 1u64 << (h & 63);
            }
        }
        let mut by_name: FxHashMap<NameId, DeclId> = FxHashMap::default();
        if target_names.is_empty() {
            return Ok(Self { by_name });
        }
        by_name.reserve(target_names.len());
        for (idx, decl) in arena.decls.iter().enumerate() {
            let nid = decl.name();
            if nid.0 < min_id || nid.0 > max_id {
                continue;
            }
            let h = nid.0.wrapping_mul(0x9e37_79b9) >> 24;
            if (bloom[(h >> 6) as usize & 3] & (1u64 << (h & 63))) == 0 {
                continue;
            }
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
    let Some(u) = pool.eval_level(l) else {
        return false;
    };
    pool.levels.is_eq(u, 0).unwrap_or(false)
}

fn level_is_one(pool: &mut LevelPool<'_>, l: LevelId) -> bool {
    let Some(u) = pool.eval_level(l) else {
        return false;
    };
    let one = pool.levels.succ(0);
    pool.levels.is_eq(u, one).unwrap_or(false)
}

fn level_is_param(pool: &mut LevelPool<'_>, l: LevelId, param: NameId) -> bool {
    let Some(u) = pool.eval_level(l) else {
        return false;
    };
    let p = pool.levels.param(param.0);
    pool.levels.is_eq(u, p).unwrap_or(false)
}

fn level_is_param_succ(pool: &mut LevelPool<'_>, l: LevelId, param: NameId) -> bool {
    let Some(u) = pool.eval_level(l) else {
        return false;
    };
    let p = pool.levels.param(param.0);
    let p1 = pool.levels.succ(p);
    pool.levels.is_eq(u, p1).unwrap_or(false)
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
    fn project_to_nat(self, tc: &mut PinTc<'_>, u32_expr: V) -> V {
        match self {
            UInt32Repr::BitVec {
                u32_n,
                bitvec_n,
                fin_n,
            } => {
                let bv = tc.mk_proj(u32_n, 0, u32_expr);
                let fin = tc.mk_proj(bitvec_n, 0, bv);
                tc.mk_proj(fin_n, 0, fin)
            }
            UInt32Repr::Fin { u32_n, fin_n } => {
                let fin = tc.mk_proj(u32_n, 0, u32_expr);
                tc.mk_proj(fin_n, 0, fin)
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

fn check_eq_motive_ty(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    e: ExprId,
    eq_n: NameId,
    u_motive: NameId,
    u_alpha: NameId,
) -> Option<()> {
    // Pi(x : #1 -> Pi(t : Eq.{u_alpha} #2 #1 #0 -> Sort(u_motive)))
    let (d_x, r1) = expect_forall(arena, e)?;
    if !is_bvar(arena, d_x, 1) {
        return None;
    }
    let (d_t, ret) = expect_forall(arena, r1)?;
    let (eq_ax, arg_x) = expect_app(arena, d_t)?;
    let (eq_a, arg_a) = expect_app(arena, eq_ax)?;
    let (eq_c, arg_alpha) = expect_app(arena, eq_a)?;
    if !is_const_with_param(arena, pool, eq_c, eq_n, u_alpha)
        || !is_bvar(arena, arg_alpha, 2)
        || !is_bvar(arena, arg_a, 1)
        || !is_bvar(arena, arg_x, 0)
    {
        return None;
    }
    if !is_sort_param(arena, pool, ret, u_motive) {
        return None;
    }
    Some(())
}

fn check_eq_refl_minor_ty(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    e: ExprId,
    refl_n: NameId,
    u_alpha: NameId,
) -> Option<()> {
    // App(App(#0, #1), App(App(Eq.refl.{u_alpha}, #2), #1))
    let (m_a, refl_app) = expect_app(arena, e)?;
    let (m, a) = expect_app(arena, m_a)?;
    if !is_bvar(arena, m, 0) || !is_bvar(arena, a, 1) {
        return None;
    }
    let (r_alpha, r_a) = expect_app(arena, refl_app)?;
    let (r_c, alpha) = expect_app(arena, r_alpha)?;
    if !is_const_with_param(arena, pool, r_c, refl_n, u_alpha)
        || !is_bvar(arena, alpha, 2)
        || !is_bvar(arena, r_a, 1)
    {
        return None;
    }
    Some(())
}

fn check_eq_rec(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    eq_n: NameId,
    refl_n: NameId,
    rec_d: &Decl,
) -> Result<(), KernelError> {
    let Decl::Recursor(r) = rec_d else {
        return Err(pin_err("`Eq.rec` must be a recursor of `Eq`"));
    };
    if r.is_unsafe
        || !r.k
        || r.level_params.len() != 2
        || r.level_params[0] == r.level_params[1]
        || r.num_params != 2
        || r.num_indices != 1
        || r.num_motives != 1
        || r.num_minors != 1
        || r.all.as_ref() != [eq_n]
        || r.rules.len() != 1
        || r.rules[0].ctor != refl_n
        || r.rules[0].nfields != 0
    {
        return Err(pin_err(
            "`Eq.rec` recursor metadata does not match canonical `Eq.rec`",
        ));
    }
    let u_motive = r.level_params[0];
    let u_alpha = r.level_params[1];
    let ty_ok = (|| {
        let (d_alpha, r1) = expect_forall(arena, r.ty)?;
        if !is_sort_param(arena, pool, d_alpha, u_alpha) {
            return None;
        }
        let (d_a, r2) = expect_forall(arena, r1)?;
        if !is_bvar(arena, d_a, 0) {
            return None;
        }
        let (d_motive, r3) = expect_forall(arena, r2)?;
        check_eq_motive_ty(arena, pool, d_motive, eq_n, u_motive, u_alpha)?;
        let (d_refl, r4) = expect_forall(arena, r3)?;
        check_eq_refl_minor_ty(arena, pool, d_refl, refl_n, u_alpha)?;
        let (d_b, r5) = expect_forall(arena, r4)?;
        if !is_bvar(arena, d_b, 3) {
            return None;
        }
        let (d_t, ret) = expect_forall(arena, r5)?;
        let (eq_ab, arg_b) = expect_app(arena, d_t)?;
        let (eq_a, arg_a) = expect_app(arena, eq_ab)?;
        let (eq_c, arg_alpha) = expect_app(arena, eq_a)?;
        if !is_const_with_param(arena, pool, eq_c, eq_n, u_alpha)
            || !is_bvar(arena, arg_alpha, 4)
            || !is_bvar(arena, arg_a, 3)
            || !is_bvar(arena, arg_b, 0)
        {
            return None;
        }
        let (m_b, arg_t) = expect_app(arena, ret)?;
        let (m, b) = expect_app(arena, m_b)?;
        if !is_bvar(arena, m, 3) || !is_bvar(arena, b, 1) || !is_bvar(arena, arg_t, 0) {
            return None;
        }
        Some(())
    })()
    .is_some();
    if !ty_ok {
        return Err(pin_err(
            "`Eq.rec` type does not match canonical eliminator signature",
        ));
    }

    let rhs_ok = (|| {
        let (l_alpha, b1) = expect_lam(arena, r.rules[0].rhs)?;
        if !is_sort_param(arena, pool, l_alpha, u_alpha) {
            return None;
        }
        let (l_a, b2) = expect_lam(arena, b1)?;
        if !is_bvar(arena, l_a, 0) {
            return None;
        }
        let (l_motive, b3) = expect_lam(arena, b2)?;
        check_eq_motive_ty(arena, pool, l_motive, eq_n, u_motive, u_alpha)?;
        let (l_refl, body) = expect_lam(arena, b3)?;
        check_eq_refl_minor_ty(arena, pool, l_refl, refl_n, u_alpha)?;
        if !is_bvar(arena, body, 0) {
            return None;
        }
        Some(())
    })()
    .is_some();
    if !rhs_ok {
        return Err(pin_err(
            "`Eq.rec` recursor rule RHS does not match canonical `Eq.rec`",
        ));
    }
    Ok(())
}

fn check_eq_and_quot_family(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<NameId>, KernelError> {
    let eq_decl = idx.get_path(arena, &["Eq"]);
    let eq_refl_decl = idx.get_path(arena, &["Eq", "refl"]);
    let eq_rec_decl = idx.get_path(arena, &["Eq", "rec"]);
    let q_type = idx.get_path(arena, &["Quot"]);
    let q_ctor = idx.get_path(arena, &["Quot", "mk"]);
    let q_lift = idx.get_path(arena, &["Quot", "lift"]);
    let q_ind = idx.get_path(arena, &["Quot", "ind"]);

    let has_any_quot = q_type.is_some() || q_ctor.is_some() || q_lift.is_some() || q_ind.is_some();
    if eq_decl.is_none() && eq_refl_decl.is_none() && eq_rec_decl.is_none() && !has_any_quot {
        return Ok(None);
    }

    let (eq_n, _, eq_d) = idx.require_path(arena, &["Eq"], "Eq/Quot family")?;
    let Decl::Inductive(eq_ind) = eq_d else {
        return Err(pin_err("`Eq` must be an inductive type"));
    };
    if eq_ind.is_unsafe
        || eq_ind.level_params.len() != 1
        || eq_ind.num_params != 2
        || eq_ind.num_indices != 1
        || eq_ind.all.len() != 1
        || eq_ind.all[0] != eq_n
        || eq_ind.ctors.len() != 1
        || !name_matches_str_path(arena, eq_ind.ctors[0], &["Eq", "refl"])
    {
        return Err(pin_err(
            "`Eq` inductive metadata does not match canonical Eq",
        ));
    }
    let (refl_n, _, refl_d) = idx.require_path(arena, &["Eq", "refl"], "Eq")?;
    let Decl::Constructor(refl_info) = refl_d else {
        return Err(pin_err("`Eq.refl` must be a constructor"));
    };
    if refl_info.is_unsafe
        || refl_info.indep_ind != eq_n
        || refl_info.level_params != eq_ind.level_params
        || refl_info.num_params != 2
        || refl_info.num_fields != 0
    {
        return Err(pin_err(
            "`Eq.refl` constructor metadata does not match canonical Eq.refl",
        ));
    }
    if let Some((_, _, eq_rec_d)) = eq_rec_decl {
        check_eq_rec(arena, pool, eq_n, refl_n, eq_rec_d)?;
    }

    let pin_prog = PinProgram::from_arena(arena)?;
    pin_prog
        .program
        .with_eval(arena, |mut ev| -> Result<(), KernelError> {
            ev.check_quotient_eq()
                .map_err(|e| pin_err(format!("`Eq` failed pin check: {}", e.detail)))?;

            if !has_any_quot {
                return Ok(());
            }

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
                    level_params, kind, ..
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
                for i in 0..level_params.len() {
                    if level_params[i + 1..].contains(&level_params[i]) {
                        return Err(pin_err(format!(
                            "`{label}` has duplicate universe parameters"
                        )));
                    }
                }
                ev.check_quot_decl(name, *kind, label)
                    .map_err(|e| pin_err(e.detail))?;
            }
            Ok(())
        })?;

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
    tc: &mut PinTc<'a>,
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
    let l1 = tc.level_one();
    let type0 = tc.mk_sort(l1);
    let prop = tc.mk_sort(0);
    let va = tc.push_local(type0);
    let r_ty_inner = tc.mk_arrow(va, prop);
    let r_ty = tc.mk_arrow(va, r_ty_inner);
    let vr = tc.push_local(r_ty);
    let acc_c = tc.mk_const(acc_n, &[l1]);
    let acc_a = tc.mk_app(acc_c, va);
    let acc_ar = tc.mk_app(acc_a, vr);
    let vy_mot = tc.push_local(va);
    let acc_ar_y = tc.mk_app(acc_ar, vy_mot);
    let mot_inner = tc.mk_arrow(acc_ar_y, type0);
    let mot_ty = tc.mk_pi(vy_mot, mot_inner);
    let vmot = tc.push_local(mot_ty);
    let vx = tc.push_local(va);

    // `h : ∀ (y : α), r y x -> Acc α r y`
    let vy_h = tc.push_local(va);
    let ry_y = tc.mk_app(vr, vy_h);
    let ryx = tc.mk_app(ry_y, vx);
    let acc_ar_yh = tc.mk_app(acc_ar, vy_h);
    let h_inner = tc.mk_arrow(ryx, acc_ar_yh);
    let h_ty = tc.mk_pi(vy_h, h_inner);
    let vh = tc.push_local(h_ty);

    // `step` type instantiated from `Acc.rec.{1, 1} α r mot`
    let rec_c = tc.mk_const(rec_n, &[l1, l1]);
    let rec_a = tc.mk_app(rec_c, va);
    let rec_ar = tc.mk_app(rec_a, vr);
    let rec_arm = tc.mk_app(rec_ar, vmot);
    let rec_arm_ty = tc
        .infer_whnf(rec_arm)
        .map_err(|e| pin_err(format!("`Acc.rec` type check failed: {e}")))?;
    let Some((step_ty, _)) = tc.expect_forall(rec_arm_ty) else {
        return Err(pin_err("`Acc.rec` minor premise type is malformed"));
    };
    let vstep = tc.push_local(step_ty);

    let intro_c = tc.mk_const(intro_n, &[l1]);
    let intro_a = tc.mk_app(intro_c, va);
    let intro_ar = tc.mk_app(intro_a, vr);
    let intro_arx = tc.mk_app(intro_ar, vx);
    let acc_pf = tc.mk_app(intro_arx, vh);

    let rec_arms = tc.mk_app(rec_arm, vstep);
    let rec_armsx = tc.mk_app(rec_arms, vx);
    let lhs = tc.mk_app(rec_armsx, acc_pf);

    // RHS: `step x h (fun (y : α) (hr : r y x) => Acc.rec α r mot step y (h y hr))`
    let vy_lam = tc.push_local(va);
    let ry_lam = tc.mk_app(vr, vy_lam);
    let ryx_lam = tc.mk_app(ry_lam, vx);
    let vhr_lam = tc.push_local(ryx_lam);
    let hy = tc.mk_app(vh, vy_lam);
    let hyhr = tc.mk_app(hy, vhr_lam);
    let rec_y = tc.mk_app(rec_arms, vy_lam);
    let rec_call = tc.mk_app(rec_y, hyhr);
    let ih_lam_inner = tc.mk_lam(vhr_lam, rec_call);
    let ih_lam = tc.mk_lam(vy_lam, ih_lam_inner);
    let step_x = tc.mk_app(vstep, vx);
    let step_xh = tc.mk_app(step_x, vh);
    let rhs = tc.mk_app(step_xh, ih_lam);

    let ok = tc.def_eq_ok(lhs, rhs);
    if !ok {
        return Err(pin_err(
            "`Acc.rec` violates canonical accessibility iota reduction rule",
        ));
    }
    Ok((acc_n, intro_n, rec_n))
}

// ============================================================================
// Pure Non-Native `kernel_v2` Verification Runtime (`PinProgram` + `PinTc`)
// ============================================================================

struct PinProgram {
    program: AuditProgram,
}

impl PinProgram {
    fn from_arena(arena: &GlobalArena) -> Result<Self, KernelError> {
        let mut decl_stack: Vec<DeclId> = Vec::new();
        for &path in WATCHED_STATIC_PATHS {
            if let Some(nid) = arena.lookup_name_path(path) {
                if let Some(did) = arena.get_decl_id(nid) {
                    decl_stack.push(did);
                }
            }
        }
        let mut seen_decls: FxHashSet<DeclId> = FxHashSet::default();
        let mut ordered_decls: Vec<DeclId> = Vec::new();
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
            ordered_decls.push(did);
            push_decl_exprs_and_names(
                decl,
                &mut expr_stack,
                &mut dummy_names,
                arena,
                &mut decl_stack,
            );
            while let Some(eid) = expr_stack.pop() {
                if (eid.0 as usize) >= arena.expr_hot.len() || !seen_exprs.insert(eid) {
                    continue;
                }
                let hot = arena.expr_hot[eid.0 as usize];
                match hot.tag {
                    ExprTag::Const => {
                        if let Some(dep_did) = arena.get_decl_id(NameId(hot.a)) {
                            decl_stack.push(dep_did);
                        }
                    }
                    ExprTag::Proj => {
                        if let Some(dep_did) = arena.get_decl_id(NameId(hot.a)) {
                            decl_stack.push(dep_did);
                        }
                        expr_stack.push(ExprId(hot.c));
                    }
                    ExprTag::MData => expr_stack.push(ExprId(hot.a)),
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        expr_stack.push(ExprId(hot.a));
                        expr_stack.push(ExprId(hot.b));
                    }
                    ExprTag::LetE => {
                        expr_stack.push(ExprId(hot.a));
                        expr_stack.push(ExprId(hot.b));
                        expr_stack.push(ExprId(hot.c));
                    }
                    ExprTag::BVar
                    | ExprTag::Sort
                    | ExprTag::FVar
                    | ExprTag::LitNat
                    | ExprTag::LitStr => {}
                }
            }
        }
        ordered_decls.sort_unstable_by_key(|d| d.0);
        let program = AuditProgram::from_arena_subset(arena, &ordered_decls).map_err(|e| {
            pin_err(format!(
                "failed to build builtins audit subset: {}",
                e.detail
            ))
        })?;
        Ok(Self { program })
    }
}

/// Pure non-native `kernel_v2` symbolic evaluation harness for `--verify-builtins`.
struct PinTc<'a> {
    ev: AuditEval<'a>,
}

impl<'a> PinTc<'a> {
    fn new(ev: AuditEval<'a>) -> Self {
        Self { ev }
    }

    fn enable_verified_nat_ops(&mut self, verified: &VerifiedNatOps) {
        let mut insert = |opt: Option<NameId>, op: NatOp| {
            if let Some(n) = opt {
                self.ev.enable_nat_op(n, op);
            }
        };
        insert(verified.add, NatOp::Add);
        insert(verified.sub, NatOp::Sub);
        insert(verified.mul, NatOp::Mul);
        insert(verified.pow, NatOp::Pow);
        insert(verified.div, NatOp::Div);
        insert(verified.mod_n, NatOp::Mod);
        insert(verified.beq, NatOp::Beq);
        insert(verified.ble, NatOp::Ble);
        self.ev.clear_heap();
    }

    #[inline]
    fn level_one(&mut self) -> U {
        self.ev.level_one()
    }

    #[inline]
    fn mk_sort(&mut self, u: U) -> V {
        self.ev.mk_sort(u)
    }

    #[inline]
    fn mk_const(&mut self, name: NameId, levels: &[U]) -> V {
        self.ev.mk_const(name, levels)
    }

    #[inline]
    fn mk_app(&mut self, f: V, a: V) -> V {
        self.ev.mk_app(f, a)
    }

    #[inline]
    fn mk_proj(&mut self, struct_n: NameId, idx: u32, obj: V) -> V {
        self.ev.mk_proj(struct_n, idx, obj)
    }

    #[inline]
    fn mk_nat_u64(&mut self, k: u64) -> V {
        self.ev.mk_nat_u64(k)
    }

    #[inline]
    fn push_local(&mut self, ty: V) -> V {
        self.ev.push_local(ty)
    }

    #[inline]
    fn mk_pi(&mut self, local_v: V, body: V) -> V {
        self.ev.mk_pi(local_v, body)
    }

    #[inline]
    fn mk_lam(&mut self, local_v: V, body: V) -> V {
        self.ev.mk_lam(local_v, body)
    }

    #[inline]
    fn mk_arrow(&mut self, dom: V, body: V) -> V {
        let x = self.push_local(dom);
        self.mk_pi(x, body)
    }

    #[inline]
    fn mk_const_lam(&mut self, dom: V, body: V) -> V {
        let x = self.push_local(dom);
        self.mk_lam(x, body)
    }

    #[inline]
    fn expect_forall(&self, ty: V) -> Option<(V, Scope)> {
        self.ev.expect_forall(ty)
    }

    #[inline]
    fn inst(&mut self, scope: Scope, arg: V) -> Result<V, KernelError> {
        self.ev.inst(scope, arg).map_err(|e| pin_err(e.detail))
    }

    #[inline]
    fn eval_arena_expr(&mut self, arena: &GlobalArena, e: ExprId) -> Result<V, KernelError> {
        let clean = strip_mdata(arena, e);
        self.ev.eval_expr(clean).map_err(|e| pin_err(e.detail))
    }

    #[inline]
    fn whnf(&mut self, v: V) -> Result<V, KernelError> {
        self.ev.whnf(v).map_err(|e| pin_err(e.detail))
    }

    #[inline]
    fn infer_type(&mut self, v: V) -> Result<V, KernelError> {
        self.ev.infer_type(v).map_err(|e| pin_err(e.detail))
    }

    #[inline]
    fn infer_whnf(&mut self, v: V) -> Result<V, KernelError> {
        let ty = self.infer_type(v)?;
        self.whnf(ty)
    }

    #[inline]
    fn is_prop_type(&mut self, ty: V) -> bool {
        self.ev.is_prop_type(ty)
    }

    #[inline]
    fn def_eq_ok(&mut self, lhs: V, rhs: V) -> bool {
        self.ev.def_eq_ok(lhs, rhs)
    }

    #[inline]
    fn unwrap_spine(&self, v: V, out: &mut Vec<V>) -> V {
        self.ev.unwrap_spine(v, out)
    }

    #[inline]
    fn head_const_name(&self, v: V) -> Option<NameId> {
        self.ev.head_const_name(v)
    }

    #[inline]
    fn head_const_no_levels(&self, v: V) -> Option<NameId> {
        self.ev.head_const_no_levels(v)
    }
}

fn eval_whnf_to_bool(
    tc: &mut PinTc<'_>,
    expr: V,
    false_n: NameId,
    true_n: NameId,
) -> Result<Option<bool>, KernelError> {
    let reduced = tc.whnf(expr)?;
    if let Some(cname) = tc.head_const_no_levels(reduced) {
        if cname == false_n {
            return Ok(Some(false));
        }
        if cname == true_n {
            return Ok(Some(true));
        }
    }
    Ok(None)
}

fn check_bool_bin_truth_table(
    tc: &mut PinTc<'_>,
    op_expr: V,
    false_n: NameId,
    true_n: NameId,
    expected: [(bool, bool, bool); 4],
    label: &str,
) -> Result<(), KernelError> {
    let f_c = tc.mk_const(false_n, &[]);
    let t_c = tc.mk_const(true_n, &[]);
    for (a, b, exp) in expected {
        let ea = if a { t_c } else { f_c };
        let eb = if b { t_c } else { f_c };
        let op_ea = tc.mk_app(op_expr, ea);
        let call = tc.mk_app(op_ea, eb);
        let got = eval_whnf_to_bool(tc, call, false_n, true_n)
            .map_err(|e| pin_err(format!("`{label}` evaluation error: {e}")))?;
        if got != Some(exp) {
            return Err(pin_err(format!(
                "`{label}` failed truth-table check ({a}, {b}): expected {exp}, got {got:?}"
            )));
        }
    }
    Ok(())
}

struct BoolBranch {
    major: V,
    false_branch: V,
    true_branch: V,
}

fn extract_bool_branch(
    tc: &mut PinTc<'_>,
    expr: V,
    bool_rec_n: NameId,
) -> Result<Option<BoolBranch>, KernelError> {
    let reduced = tc.whnf(expr)?;
    let mut spine = Vec::new();
    let head = tc.unwrap_spine(reduced, &mut spine);
    if tc.head_const_name(head) != Some(bool_rec_n) || spine.len() < 4 {
        return Ok(None);
    }
    let mut false_branch = spine[1];
    let mut true_branch = spine[2];
    let major = spine[3];
    let extra_count = spine.len() - 4;
    if extra_count > 0 {
        for _ in 0..extra_count {
            let f_ty = tc.infer_whnf(false_branch)?;
            let Some((f_dom, _)) = tc.expect_forall(f_ty) else {
                return Ok(None);
            };
            if !tc.is_prop_type(f_dom) {
                return Ok(None);
            }
            let ef = tc.push_local(f_dom);
            false_branch = tc.mk_app(false_branch, ef);

            let t_ty = tc.infer_whnf(true_branch)?;
            let Some((t_dom, _)) = tc.expect_forall(t_ty) else {
                return Ok(None);
            };
            if !tc.is_prop_type(t_dom) {
                return Ok(None);
            }
            let et = tc.push_local(t_dom);
            true_branch = tc.mk_app(true_branch, et);
        }
    }
    Ok(Some(BoolBranch {
        major,
        false_branch,
        true_branch,
    }))
}

fn expr_always_eq(tc: &mut PinTc<'_>, expr: V, expected: V, bool_rec_n: Option<NameId>) -> bool {
    if tc.def_eq_ok(expr, expected) {
        return true;
    }
    let Some(brec) = bool_rec_n else {
        return false;
    };
    match extract_bool_branch(tc, expr, brec) {
        Ok(Some(br)) => {
            tc.def_eq_ok(br.false_branch, expected) && tc.def_eq_ok(br.true_branch, expected)
        }
        _ => false,
    }
}

fn call1(tc: &mut PinTc<'_>, f_n: NameId, a: V) -> V {
    let f = tc.mk_const(f_n, &[]);
    tc.mk_app(f, a)
}

fn call2(tc: &mut PinTc<'_>, f_n: NameId, a: V, b: V) -> V {
    let f = tc.mk_const(f_n, &[]);
    let fa = tc.mk_app(f, a);
    tc.mk_app(fa, b)
}

fn app2(tc: &mut PinTc<'_>, f: V, a: V, b: V) -> V {
    let fa = tc.mk_app(f, a);
    tc.mk_app(fa, b)
}

fn const_l0_app(tc: &mut PinTc<'_>, f_n: NameId, a: V) -> V {
    let f = tc.mk_const(f_n, &[0]);
    tc.mk_app(f, a)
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
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    op_n: NameId,
    kind: DivModKind,
    label: &str,
) -> Result<(), KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let one_c = tc.mk_app(succ_c, zero_c);

    let var_a = tc.push_local(nat_c);
    let var_b = tc.push_local(nat_c);
    let succ_a = tc.mk_app(succ_c, var_a);
    let succ_b = tc.mk_app(succ_c, var_b);

    // 1. Symbolic zero-divisor base case: `div a 0 ≡ 0`, `modCore a 0 ≡ a`.
    let expected_zero = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => var_a,
    };
    let lhs_zero = call2(tc, op_n, var_a, zero_c);
    if !tc.def_eq_ok(lhs_zero, expected_zero) {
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
        if level_params.is_empty() {
            let go_ty_v = tc.eval_arena_expr(arena, *go_ty)?;
            if verify_div_mod_fuel_go(
                tc, nat, bool_rec_n, add_n, sub_n, ble_n, go_n, go_ty_v, one_c, kind,
            )? && verify_div_mod_calls_fuel_go(tc, op_n, go_n, go_ty_v, var_a, succ_a, succ_b)?
            {
                return Ok(());
            }
        }
    }

    // 3. Inspect WHNF of `op_n a (succ b)` for direct `Nat.rec` or canonical `Acc.rec`.
    let call_pos = call2(tc, op_n, var_a, succ_b);
    let w_pos = tc.whnf(call_pos)?;
    let mut spine = Vec::new();
    let head = tc.unwrap_spine(w_pos, &mut spine);
    let Some(head_n) = tc.head_const_name(head) else {
        return Err(pin_err(format!(
            "`{label}` positive-divisor body does not reduce to a canonical recursive call"
        )));
    };

    // Path B: direct canonical `Nat.rec` fuel recurrence on `fuel ≡ succ a`.
    if nat.rec == Some(head_n) && spine.len() >= 5 {
        let minor_succ = spine[2];
        let fuel_arg = spine[3];
        let x_arg = spine[4];
        if expr_always_eq(tc, fuel_arg, succ_a, Some(bool_rec_n))
            && tc.def_eq_ok(x_arg, var_a)
            && verify_div_mod_nat_rec_step(
                tc, nat, bool_rec_n, add_n, sub_n, ble_n, minor_succ, succ_b, one_c, kind,
            )?
        {
            return Ok(());
        }
    }

    // Path C: canonical `Acc.rec` (strictly pinning `Acc`/`Acc.intro`/`Acc.rec` first!).
    if name_matches_str_path(arena, head_n, &["Acc", "rec"]) && spine.len() == 6 {
        let (_, _, acc_rec_n) = check_acc_canonical(arena, idx, pool, tc)?;
        if head_n == acc_rec_n
            && tc.def_eq_ok(spine[4], var_a)
            && verify_div_mod_acc_step(
                tc, nat, bool_rec_n, add_n, sub_n, ble_n, spine[3], succ_b, one_c, kind,
            )?
        {
            return Ok(());
        }
    }
    Err(pin_err(format!(
        "`{label}` does not satisfy a symbolically verifiable fuel-recursive or canonical well-founded equation"
    )))
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_calls_fuel_go<'a>(
    tc: &mut PinTc<'a>,
    op_n: NameId,
    go_n: NameId,
    go_ty: V,
    var_a: V,
    succ_a: V,
    succ_b: V,
) -> Result<bool, KernelError> {
    let ty0 = tc.whnf(go_ty)?;
    let Some((_, r1)) = tc.expect_forall(ty0) else {
        return Ok(false);
    };
    let r1_i = tc.inst(r1, succ_b)?;
    let ty1 = tc.whnf(r1_i)?;
    let Some((d_hy, r2)) = tc.expect_forall(ty1) else {
        return Ok(false);
    };
    if !tc.is_prop_type(d_hy) {
        return Ok(false);
    }
    let vhy = tc.push_local(d_hy);

    let r2_i = tc.inst(r2, vhy)?;
    let ty2 = tc.whnf(r2_i)?;
    let Some((_, r3)) = tc.expect_forall(ty2) else {
        return Ok(false);
    };
    let r3_i = tc.inst(r3, succ_a)?;
    let ty3 = tc.whnf(r3_i)?;
    let Some((_, r4)) = tc.expect_forall(ty3) else {
        return Ok(false);
    };
    let r4_i = tc.inst(r4, var_a)?;
    let ty4 = tc.whnf(r4_i)?;
    let Some((d_hfuel, _)) = tc.expect_forall(ty4) else {
        return Ok(false);
    };
    if !tc.is_prop_type(d_hfuel) {
        return Ok(false);
    }
    let vhfuel = tc.push_local(d_hfuel);

    let lhs = call2(tc, op_n, var_a, succ_b);
    let e0 = tc.mk_const(go_n, &[]);
    let e1 = tc.mk_app(e0, succ_b);
    let e2 = tc.mk_app(e1, vhy);
    let e3 = tc.mk_app(e2, succ_a);
    let e4 = tc.mk_app(e3, var_a);
    let rhs = tc.mk_app(e4, vhfuel);
    let ok = tc.def_eq_ok(lhs, rhs);
    Ok(ok)
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_fuel_go<'a>(
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    go_n: NameId,
    go_ty: V,
    one_c: V,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);

    // Telescope: `∀ (y : Nat) (hy : Hy y) (fuel : Nat) (x : Nat) (hfuel : Hfuel y hy fuel x), Nat`
    let ty0 = tc.whnf(go_ty)?;
    let Some((d_y, r1)) = tc.expect_forall(ty0) else {
        return Ok(false);
    };
    if !tc.def_eq_ok(d_y, nat_c) {
        return Ok(false);
    }
    let vy = tc.push_local(nat_c);

    let r1_i = tc.inst(r1, vy)?;
    let ty1 = tc.whnf(r1_i)?;
    let Some((d_hy, r2)) = tc.expect_forall(ty1) else {
        return Ok(false);
    };
    if !tc.is_prop_type(d_hy) {
        return Ok(false);
    }
    let vhy = tc.push_local(d_hy);

    let r2_i = tc.inst(r2, vhy)?;
    let ty2 = tc.whnf(r2_i)?;
    let Some((d_fuel, r3)) = tc.expect_forall(ty2) else {
        return Ok(false);
    };
    if !tc.def_eq_ok(d_fuel, nat_c) {
        return Ok(false);
    }
    let vf = tc.push_local(nat_c);
    let succ_vf = tc.mk_app(succ_c, vf);

    // Inspect `r3` at `fuel = succ vf` (for LHS) and `fuel = vf` (for recursive call RHS).
    let r3_succ = tc.inst(r3, succ_vf)?;
    let ty3_s = tc.whnf(r3_succ)?;
    let Some((d_x, r4_s)) = tc.expect_forall(ty3_s) else {
        return Ok(false);
    };
    if !tc.def_eq_ok(d_x, nat_c) {
        return Ok(false);
    }
    let vx = tc.push_local(nat_c);

    let r4_si = tc.inst(r4_s, vx)?;
    let ty4_s = tc.whnf(r4_si)?;
    let Some((d_hfuel, ret_scope)) = tc.expect_forall(ty4_s) else {
        return Ok(false);
    };
    let vhfuel = tc.push_local(d_hfuel);
    let ret_ty = tc.inst(ret_scope, vhfuel)?;
    if !tc.is_prop_type(d_hfuel) || !tc.def_eq_ok(ret_ty, nat_c) {
        return Ok(false);
    }

    // Proof term type for recursive call `go vy vhy vf (Nat.sub vx vy) h_next`.
    let x_sub_y = call2(tc, sub_n, vx, vy);
    let r3_prev = tc.inst(r3, vf)?;
    let ty3_p = tc.whnf(r3_prev)?;
    let Some((_, r4_p)) = tc.expect_forall(ty3_p) else {
        return Ok(false);
    };
    let r4_pi = tc.inst(r4_p, x_sub_y)?;
    let ty4_p = tc.whnf(r4_pi)?;
    let Some((d_hnext, _)) = tc.expect_forall(ty4_p) else {
        return Ok(false);
    };
    if !tc.is_prop_type(d_hnext) {
        return Ok(false);
    }
    let vhnext = tc.push_local(d_hnext);

    let mk_go = |tc: &mut PinTc<'_>, fuel: V, x: V, hf: V| -> V {
        let e0 = tc.mk_const(go_n, &[]);
        let e1 = tc.mk_app(e0, vy);
        let e2 = tc.mk_app(e1, vhy);
        let e3 = tc.mk_app(e2, fuel);
        let e4 = tc.mk_app(e3, x);
        tc.mk_app(e4, hf)
    };

    let lhs = mk_go(tc, succ_vf, vx, vhfuel);
    let Some(br) = extract_bool_branch(tc, lhs, bool_rec_n)? else {
        return Ok(false);
    };
    let expected_cond = call2(tc, ble_n, vy, vx);
    if !tc.def_eq_ok(br.major, expected_cond) {
        return Ok(false);
    }

    let expected_false = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => vx,
    };
    if !tc.def_eq_ok(br.false_branch, expected_false) {
        return Ok(false);
    }

    let rec_call = mk_go(tc, vf, x_sub_y, vhnext);
    let true_ok = match kind {
        DivModKind::Mod => tc.def_eq_ok(br.true_branch, rec_call),
        DivModKind::Div => {
            let rhs_succ = tc.mk_app(succ_c, rec_call);
            let rhs_add1 = add_n.map(|an| call2(tc, an, rec_call, one_c));
            let rhs_1add = add_n.map(|an| call2(tc, an, one_c, rec_call));
            tc.def_eq_ok(br.true_branch, rhs_succ)
                || rhs_add1.is_some_and(|r| tc.def_eq_ok(br.true_branch, r))
                || rhs_1add.is_some_and(|r| tc.def_eq_ok(br.true_branch, r))
        }
    };
    Ok(true_ok)
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_nat_rec_step<'a>(
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    minor_succ: V,
    vy: V,
    one_c: V,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);

    let mty0 = tc.infer_type(minor_succ).and_then(|t| tc.whnf(t))?;
    let Some((d_f, r1)) = tc.expect_forall(mty0) else {
        return Ok(false);
    };
    if !tc.def_eq_ok(d_f, nat_c) {
        return Ok(false);
    }
    let vf = tc.push_local(nat_c);

    let r1_i = tc.inst(r1, vf)?;
    let mty1 = tc.whnf(r1_i)?;
    let Some((d_ih, r2)) = tc.expect_forall(mty1) else {
        return Ok(false);
    };
    let vih = tc.push_local(d_ih);

    let r2_i = tc.inst(r2, vih)?;
    let mty2 = tc.whnf(r2_i)?;
    let Some((d_x, r3)) = tc.expect_forall(mty2) else {
        return Ok(false);
    };
    if !tc.def_eq_ok(d_x, nat_c) {
        return Ok(false);
    }
    let vx = tc.push_local(nat_c);

    let step_f = tc.mk_app(minor_succ, vf);
    let step_fih = tc.mk_app(step_f, vih);
    let mut lhs = tc.mk_app(step_fih, vx);

    // Optional `Prop` proof argument `hfuel`.
    let r3_i = tc.inst(r3, vx)?;
    let mty3 = tc.whnf(r3_i)?;
    if let Some((d_hq, _)) = tc.expect_forall(mty3) {
        if !tc.is_prop_type(d_hq) {
            return Ok(false);
        }
        let vhq = tc.push_local(d_hq);
        lhs = tc.mk_app(lhs, vhq);
    }

    // Build `ih (Nat.sub vx vy) [hp : Prop]`.
    let x_sub_y = call2(tc, sub_n, vx, vy);
    let ih_ty = tc.whnf(d_ih)?;
    let Some((ih_dx, ih_r1)) = tc.expect_forall(ih_ty) else {
        return Ok(false);
    };
    if !tc.def_eq_ok(ih_dx, nat_c) {
        return Ok(false);
    }
    let mut rec_call = tc.mk_app(vih, x_sub_y);
    let ih_r1_i = tc.inst(ih_r1, x_sub_y)?;
    let ih_ty1 = tc.whnf(ih_r1_i)?;
    if let Some((d_hp, _)) = tc.expect_forall(ih_ty1) {
        if !tc.is_prop_type(d_hp) {
            return Ok(false);
        }
        let vhp = tc.push_local(d_hp);
        rec_call = tc.mk_app(rec_call, vhp);
    }

    let Some(br) = extract_bool_branch(tc, lhs, bool_rec_n)? else {
        return Ok(false);
    };
    let expected_cond = call2(tc, ble_n, vy, vx);
    if !tc.def_eq_ok(br.major, expected_cond) {
        return Ok(false);
    }
    let expected_false = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => vx,
    };
    if !tc.def_eq_ok(br.false_branch, expected_false) {
        return Ok(false);
    }
    let true_ok = match kind {
        DivModKind::Mod => tc.def_eq_ok(br.true_branch, rec_call),
        DivModKind::Div => {
            let rhs_succ = tc.mk_app(succ_c, rec_call);
            let rhs_add1 = add_n.map(|an| call2(tc, an, rec_call, one_c));
            let rhs_1add = add_n.map(|an| call2(tc, an, one_c, rec_call));
            tc.def_eq_ok(br.true_branch, rhs_succ)
                || rhs_add1.is_some_and(|r| tc.def_eq_ok(br.true_branch, r))
                || rhs_1add.is_some_and(|r| tc.def_eq_ok(br.true_branch, r))
        }
    };
    Ok(true_ok)
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_acc_step<'a>(
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    minor: V,
    vy: V,
    one_c: V,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);

    // `minor : ∀ (x : Nat) (h_acc : ∀ y, r y x -> Acc r y) (ih : ∀ y, r y x -> Nat), Nat`
    let ty0 = tc.infer_type(minor).and_then(|t| tc.whnf(t))?;
    let Some((d_x, r1)) = tc.expect_forall(ty0) else {
        return Ok(false);
    };
    if !tc.def_eq_ok(d_x, nat_c) {
        return Ok(false);
    }
    let vx = tc.push_local(nat_c);

    let r1_i = tc.inst(r1, vx)?;
    let ty1 = tc.whnf(r1_i)?;
    let Some((d_hacc, r2)) = tc.expect_forall(ty1) else {
        return Ok(false);
    };
    if !tc.is_prop_type(d_hacc) {
        return Ok(false);
    }
    let vhacc = tc.push_local(d_hacc);

    let r2_i = tc.inst(r2, vhacc)?;
    let ty2 = tc.whnf(r2_i)?;
    let Some((d_ih, _)) = tc.expect_forall(ty2) else {
        return Ok(false);
    };
    let vih = tc.push_local(d_ih);

    let m_x = tc.mk_app(minor, vx);
    let m_xh = tc.mk_app(m_x, vhacc);
    let lhs = tc.mk_app(m_xh, vih);

    let x_sub_y = call2(tc, sub_n, vx, vy);
    let ih_ty = tc.whnf(d_ih)?;
    let Some((ih_dx, ih_r1)) = tc.expect_forall(ih_ty) else {
        return Ok(false);
    };
    if !tc.def_eq_ok(ih_dx, nat_c) {
        return Ok(false);
    }
    let ih_r1_i = tc.inst(ih_r1, x_sub_y)?;
    let ih_ty1 = tc.whnf(ih_r1_i)?;
    let Some((d_hr, _)) = tc.expect_forall(ih_ty1) else {
        return Ok(false);
    };
    if !tc.is_prop_type(d_hr) {
        return Ok(false);
    }
    let vhr = tc.push_local(d_hr);
    let ih_sub = tc.mk_app(vih, x_sub_y);
    let rec_call = tc.mk_app(ih_sub, vhr);

    let Some(br) = extract_bool_branch(tc, lhs, bool_rec_n)? else {
        return Ok(false);
    };
    let expected_cond = call2(tc, ble_n, vy, vx);
    if !tc.def_eq_ok(br.major, expected_cond) {
        return Ok(false);
    }
    let expected_false = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => vx,
    };
    if !tc.def_eq_ok(br.false_branch, expected_false) {
        return Ok(false);
    }
    let true_ok = match kind {
        DivModKind::Mod => tc.def_eq_ok(br.true_branch, rec_call),
        DivModKind::Div => {
            let rhs_succ = tc.mk_app(succ_c, rec_call);
            let rhs_add1 = add_n.map(|an| call2(tc, an, rec_call, one_c));
            let rhs_1add = add_n.map(|an| call2(tc, an, one_c, rec_call));
            tc.def_eq_ok(br.true_branch, rhs_succ)
                || rhs_add1.is_some_and(|r| tc.def_eq_ok(br.true_branch, r))
                || rhs_1add.is_some_and(|r| tc.def_eq_ok(br.true_branch, r))
        }
    };
    Ok(true_ok)
}

/// Extracted binary-recursion step harness for `Nat.gcd` and `Nat.bitwise` (supporting BOTH
/// Lean 4.36.0 `WellFounded.Nat.fix` -> `Nat.rec` fuel recursion AND pre-4.20 canonical `Acc.rec`).
enum PairRecHarness {
    /// `PSigma.mk Nat (fun _ => Nat) a b` packed argument.
    PSigma {
        step_prefix: V, // already applied to `(fuel, ih)` or `(h_acc, ih)`? No: `fun q hq => ...`
        ih_fvar: V,
        ih_ty: V,
        psigma_mk: V, // `PSigma.mk.{1, 1} Nat (fun _ => Nat)`
        needs_hq_prop: bool,
        is_acc: bool,
    },
    /// Curried `(a, b)` argument (`index = a`, extra arg `b`).
    Curried {
        step_prefix: V, // applied to `(fuel, ih)` -> `fun m [hm] n => ...` or `(minor)` -> `fun m h_acc ih n => ...`
        ih_fvar: V,
        ih_ty: V,
        needs_hq_prop: bool,
        is_acc: bool,
    },
}

impl PairRecHarness {
    /// Evaluate the step body at symbolic pair `(m, n)`.
    fn eval_step<'a>(&self, tc: &mut PinTc<'a>, m: V, n: V) -> Result<Option<V>, KernelError> {
        match *self {
            PairRecHarness::PSigma {
                step_prefix,
                psigma_mk,
                needs_hq_prop,
                is_acc,
                ih_fvar,
                ..
            } => {
                let pm = tc.mk_app(psigma_mk, m);
                let pair = tc.mk_app(pm, n);
                if is_acc {
                    // `step_prefix` is `minor : ∀ q (h_acc : Prop) (ih : ...), Nat`
                    let s1 = tc.mk_app(step_prefix, pair);
                    let ty1 = tc.infer_type(s1).and_then(|t| tc.whnf(t))?;
                    let Some((d_hacc, _)) = tc.expect_forall(ty1) else {
                        return Ok(None);
                    };
                    if !tc.is_prop_type(d_hacc) {
                        return Ok(None);
                    }
                    let vhacc = tc.push_local(d_hacc);
                    let s2 = tc.mk_app(s1, vhacc);
                    Ok(Some(tc.mk_app(s2, ih_fvar)))
                } else {
                    let s1 = tc.mk_app(step_prefix, pair);
                    if needs_hq_prop {
                        let ty1 = tc.infer_type(s1).and_then(|t| tc.whnf(t))?;
                        let Some((d_hq, _)) = tc.expect_forall(ty1) else {
                            return Ok(None);
                        };
                        if !tc.is_prop_type(d_hq) {
                            return Ok(None);
                        }
                        let vhq = tc.push_local(d_hq);
                        Ok(Some(tc.mk_app(s1, vhq)))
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
                    let s1 = tc.mk_app(step_prefix, m);
                    let ty1 = tc.infer_type(s1).and_then(|t| tc.whnf(t))?;
                    let Some((d_hacc, _)) = tc.expect_forall(ty1) else {
                        return Ok(None);
                    };
                    if !tc.is_prop_type(d_hacc) {
                        return Ok(None);
                    }
                    let vhacc = tc.push_local(d_hacc);
                    let s2 = tc.mk_app(s1, vhacc);
                    let s3 = tc.mk_app(s2, ih_fvar);
                    Ok(Some(tc.mk_app(s3, n)))
                } else {
                    let mut cur = tc.mk_app(step_prefix, m);
                    if needs_hq_prop {
                        let ty1 = tc.infer_type(cur).and_then(|t| tc.whnf(t))?;
                        let Some((d_hq, _)) = tc.expect_forall(ty1) else {
                            return Ok(None);
                        };
                        if !tc.is_prop_type(d_hq) {
                            return Ok(None);
                        }
                        let vhq = tc.push_local(d_hq);
                        cur = tc.mk_app(cur, vhq);
                    }
                    Ok(Some(tc.mk_app(cur, n)))
                }
            }
        }
    }

    /// Construct the symbolic recursive call `ih (m', n')` (with fresh `Prop` proof arg).
    fn call_ih<'a>(
        &self,
        tc: &mut PinTc<'a>,
        m_next: V,
        n_next: V,
    ) -> Result<Option<V>, KernelError> {
        match *self {
            PairRecHarness::PSigma {
                ih_fvar,
                ih_ty,
                psigma_mk,
                ..
            } => {
                let pm = tc.mk_app(psigma_mk, m_next);
                let pair = tc.mk_app(pm, n_next);
                let ty0 = tc.whnf(ih_ty)?;
                let Some((_, r1)) = tc.expect_forall(ty0) else {
                    return Ok(None);
                };
                let r1_i = tc.inst(r1, pair)?;
                let ty1 = tc.whnf(r1_i)?;
                let Some((d_hp, _)) = tc.expect_forall(ty1) else {
                    return Ok(None);
                };
                if !tc.is_prop_type(d_hp) {
                    return Ok(None);
                }
                let vhp = tc.push_local(d_hp);
                let c1 = tc.mk_app(ih_fvar, pair);
                Ok(Some(tc.mk_app(c1, vhp)))
            }
            PairRecHarness::Curried { ih_fvar, ih_ty, .. } => {
                let ty0 = tc.whnf(ih_ty)?;
                let Some((_, r1)) = tc.expect_forall(ty0) else {
                    return Ok(None);
                };
                let r1_i = tc.inst(r1, m_next)?;
                let ty1 = tc.whnf(r1_i)?;
                let Some((d_hp, _)) = tc.expect_forall(ty1) else {
                    return Ok(None);
                };
                if !tc.is_prop_type(d_hp) {
                    return Ok(None);
                }
                let vhp = tc.push_local(d_hp);
                let c1 = tc.mk_app(ih_fvar, m_next);
                let c2 = tc.mk_app(c1, vhp);
                Ok(Some(tc.mk_app(c2, n_next)))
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
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    bool_rec_n: Option<NameId>,
    expr: V,
    var_a: V,
    var_b: V,
) -> Result<Option<PairRecHarness>, KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let succ_a = tc.mk_app(succ_c, var_a);

    let reduced = tc.whnf(expr)?;
    let mut spine = Vec::new();
    let head = tc.unwrap_spine(reduced, &mut spine);
    let Some(head_n) = tc.head_const_name(head) else {
        return Ok(None);
    };

    // Helper: check if `arg` equals `PSigma.mk.{1,1} Nat (fun _ => Nat) var_a var_b` (after pinning `PSigma`).
    let check_psigma_pair =
        |pool: &mut LevelPool<'_>, tc: &mut PinTc<'a>, arg: V| -> Result<Option<V>, KernelError> {
            let Ok((_, ps_mk_n)) = check_psigma_canonical(arena, idx, pool) else {
                return Ok(None);
            };
            let l1 = tc.level_one();
            let mk_c = tc.mk_const(ps_mk_n, &[l1, l1]);
            let const_nat = tc.mk_const_lam(nat_c, nat_c);
            let mk_nat = tc.mk_app(mk_c, nat_c);
            let psigma_mk = tc.mk_app(mk_nat, const_nat);
            let p_a = tc.mk_app(psigma_mk, var_a);
            let expected_pair = tc.mk_app(p_a, var_b);
            if tc.def_eq_ok(arg, expected_pair) {
                Ok(Some(psigma_mk))
            } else {
                Ok(None)
            }
        };

    // Case 1: `Nat.rec` fuel recursion (`WellFounded.Nat.fix` style).
    if nat.rec == Some(head_n) && spine.len() >= 5 {
        let minor_succ = spine[2];
        let fuel_arg = spine[3];
        if !expr_always_eq(tc, fuel_arg, succ_a, bool_rec_n) {
            return Ok(None);
        }
        // Check `minor_succ : ∀ (fuel : Nat) (ih : ih_ty) ...`
        let mty0 = tc.infer_type(minor_succ).and_then(|t| tc.whnf(t))?;
        let Some((d_f, r1)) = tc.expect_forall(mty0) else {
            return Ok(None);
        };
        if !tc.def_eq_ok(d_f, nat_c) {
            return Ok(None);
        }
        let vf = tc.push_local(nat_c);
        let r1_i = tc.inst(r1, vf)?;
        let mty1 = tc.whnf(r1_i)?;
        let Some((d_ih, _)) = tc.expect_forall(mty1) else {
            return Ok(None);
        };
        let vih = tc.push_local(d_ih);
        let s1 = tc.mk_app(minor_succ, vf);
        let step_prefix = tc.mk_app(s1, vih);

        // Subcase 1a: `PSigma` pair in `spine[4]` (with optional `Prop` proof in `spine[5]`).
        if let Some(psigma_mk) = check_psigma_pair(pool, tc, spine[4])? {
            let needs_hq_prop = if spine.len() == 6 {
                let h_ty = tc.infer_type(spine[5])?;
                if !tc.is_prop_type(h_ty) {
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
        if tc.def_eq_ok(spine[4], var_a) {
            if spine.len() == 7 && tc.def_eq_ok(spine[6], var_b) {
                let h_ty = tc.infer_type(spine[5])?;
                if !tc.is_prop_type(h_ty) {
                    return Ok(None);
                }
                return Ok(Some(PairRecHarness::Curried {
                    step_prefix,
                    ih_fvar: vih,
                    ih_ty: d_ih,
                    needs_hq_prop: true,
                    is_acc: false,
                }));
            } else if spine.len() == 6 && tc.def_eq_ok(spine[5], var_b) {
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
        let (_, _, acc_rec_n) = check_acc_canonical(arena, idx, pool, tc)?;
        if head_n != acc_rec_n {
            return Ok(None);
        }
        let minor = spine[3];
        let index = spine[4];
        // Inspect `minor : ∀ q (h_acc : Prop) (ih : ih_ty), ...`
        let mty0 = tc.infer_type(minor).and_then(|t| tc.whnf(t))?;
        let Some((d_q, r1)) = tc.expect_forall(mty0) else {
            return Ok(None);
        };
        let vq = tc.push_local(d_q);
        let r1_i = tc.inst(r1, vq)?;
        let mty1 = tc.whnf(r1_i)?;
        let Some((d_hacc, r2)) = tc.expect_forall(mty1) else {
            return Ok(None);
        };
        if !tc.is_prop_type(d_hacc) {
            return Ok(None);
        }
        let vhacc = tc.push_local(d_hacc);
        let r2_i = tc.inst(r2, vhacc)?;
        let mty2 = tc.whnf(r2_i)?;
        let Some((d_ih, _)) = tc.expect_forall(mty2) else {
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
                let fv_ih_placeholder = vq;
                return Ok(Some(PairRecHarness::PSigma {
                    step_prefix: minor,
                    ih_fvar: fv_ih_placeholder,
                    ih_ty: d_q,
                    psigma_mk,
                    needs_hq_prop: false,
                    is_acc: true,
                }));
            }
        } else if spine.len() == 7 && tc.def_eq_ok(index, var_a) && tc.def_eq_ok(spine[6], var_b) {
            let fv_ih_placeholder = vq;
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
    tc: &mut PinTc<'a>,
    minor: V,
    q_val: V,
    extra_b: Option<V>,
) -> Result<Option<(V, V, V)>, KernelError> {
    let s1 = tc.mk_app(minor, q_val);
    let ty1 = tc.infer_type(s1).and_then(|t| tc.whnf(t))?;
    let Some((d_hacc, r2)) = tc.expect_forall(ty1) else {
        return Ok(None);
    };
    if !tc.is_prop_type(d_hacc) {
        return Ok(None);
    }
    let vhacc = tc.push_local(d_hacc);
    let r2_i = tc.inst(r2, vhacc)?;
    let ty2 = tc.whnf(r2_i)?;
    let Some((d_ih, _)) = tc.expect_forall(ty2) else {
        return Ok(None);
    };
    let vih = tc.push_local(d_ih);
    let s2 = tc.mk_app(s1, vhacc);
    let mut res = tc.mk_app(s2, vih);
    if let Some(b) = extra_b {
        res = tc.mk_app(res, b);
    }
    Ok(Some((res, vih, d_ih)))
}

#[allow(clippy::too_many_arguments)]
fn verify_gcd_symbolic<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    bool_rec_n: Option<NameId>,
    mod_n: NameId,
    gcd_n: NameId,
) -> Result<(), KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);

    let var_a = tc.push_local(nat_c);
    let var_b = tc.push_local(nat_c);
    let succ_a = tc.mk_app(succ_c, var_a);

    let call = call2(tc, gcd_n, var_a, var_b);
    let Some(harness) =
        extract_pair_rec_harness(arena, idx, pool, tc, nat, bool_rec_n, call, var_a, var_b)?
    else {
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
            let base_ok = match eval_acc_minor_at(tc, step_prefix, p0, None)? {
                Some((res, _, _)) => tc.def_eq_ok(res, var_b),
                None => false,
            };
            let ps = app2(tc, psigma_mk, succ_a, var_b);
            let step_ok = match eval_acc_minor_at(tc, step_prefix, ps, None)? {
                Some((res, vih, ih_ty)) => {
                    let h = PairRecHarness::PSigma {
                        step_prefix,
                        ih_fvar: vih,
                        ih_ty,
                        psigma_mk,
                        needs_hq_prop: false,
                        is_acc: true,
                    };
                    match h.call_ih(tc, b_mod_sa, succ_a)? {
                        Some(expected) => tc.def_eq_ok(res, expected),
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
            let base_ok = match eval_acc_minor_at(tc, step_prefix, zero_c, Some(var_b))? {
                Some((res, _, _)) => tc.def_eq_ok(res, var_b),
                None => false,
            };
            let step_ok = match eval_acc_minor_at(tc, step_prefix, succ_a, Some(var_b))? {
                Some((res, vih, ih_ty)) => {
                    let h = PairRecHarness::Curried {
                        step_prefix,
                        ih_fvar: vih,
                        ih_ty,
                        needs_hq_prop: false,
                        is_acc: true,
                    };
                    match h.call_ih(tc, b_mod_sa, succ_a)? {
                        Some(expected) => tc.def_eq_ok(res, expected),
                        None => false,
                    }
                }
                None => false,
            };
            base_ok && step_ok
        }
        h @ PairRecHarness::PSigma { .. } | h @ PairRecHarness::Curried { .. } => {
            let base_ok = match h.eval_step(tc, zero_c, var_b)? {
                Some(res) => tc.def_eq_ok(res, var_b),
                None => false,
            };
            let step_ok = match (
                h.eval_step(tc, succ_a, var_b)?,
                h.call_ih(tc, b_mod_sa, succ_a)?,
            ) {
                (Some(res), Some(expected)) => tc.def_eq_ok(res, expected),
                _ => false,
            };
            base_ok && step_ok
        }
    };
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
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    bf: BoolFamily,
    bool_rec_n: NameId,
    add_n: NameId,
    div_n: NameId,
    mod_n: NameId,
    beq_n: NameId,
    bw_n: NameId,
) -> Result<(), KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let one_c = tc.mk_app(succ_c, zero_c);
    let two_c = tc.mk_app(succ_c, one_c);
    let bool_c = tc.mk_const(bf.bool_n, &[]);
    let false_c = tc.mk_const(bf.false_n, &[]);
    let true_c = tc.mk_const(bf.true_n, &[]);

    let b2b = tc.mk_arrow(bool_c, bool_c);
    let b2b2b = tc.mk_arrow(bool_c, b2b);
    let vf = tc.push_local(b2b2b);
    let var_a = tc.push_local(nat_c);
    let var_b = tc.push_local(nat_c);
    let succ_a = tc.mk_app(succ_c, var_a);
    let succ_b = tc.mk_app(succ_c, var_b);

    let bw_c = tc.mk_const(bw_n, &[]);
    let bw_f = tc.mk_app(bw_c, vf);
    let bw_fa = tc.mk_app(bw_f, var_a);
    let call = tc.mk_app(bw_fa, var_b);

    let Some(harness) = extract_pair_rec_harness(
        arena,
        idx,
        pool,
        tc,
        nat,
        Some(bool_rec_n),
        call,
        var_a,
        var_b,
    )?
    else {
        return Err(pin_err(
            "`Nat.bitwise` does not match a symbolically verifiable fuel-recursive or canonical `Acc.rec` binary recursion",
        ));
    };

    let f_ft = {
        let f_f = tc.mk_app(vf, false_c);
        tc.mk_app(f_f, true_c)
    };
    let f_tf = {
        let f_t = tc.mk_app(vf, true_c);
        tc.mk_app(f_t, false_c)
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
        let t = tc.mk_app(vf, bit1_a);
        tc.mk_app(t, bit2_a)
    };
    let cond_bb = {
        let t = tc.mk_app(vf, bit1_b);
        tc.mk_app(t, bit2_b)
    };

    let check_eq1 = |tc: &mut PinTc<'a>, res: V| -> Result<bool, KernelError> {
        let Some(br) = extract_bool_branch(tc, res, bool_rec_n)? else {
            return Ok(false);
        };
        Ok(tc.def_eq_ok(br.major, f_ft)
            && tc.def_eq_ok(br.false_branch, zero_c)
            && tc.def_eq_ok(br.true_branch, var_b))
    };
    let check_eq2 = |tc: &mut PinTc<'a>, res: V| -> Result<bool, KernelError> {
        let Some(br) = extract_bool_branch(tc, res, bool_rec_n)? else {
            return Ok(false);
        };
        Ok(tc.def_eq_ok(br.major, f_tf)
            && tc.def_eq_ok(br.false_branch, zero_c)
            && tc.def_eq_ok(br.true_branch, succ_a))
    };
    let check_eq3 = |tc: &mut PinTc<'a>, res: V, r_rec: V| -> Result<bool, KernelError> {
        let Some(br) = extract_bool_branch(tc, res, bool_rec_n)? else {
            return Ok(false);
        };
        let cond_ok = tc.def_eq_ok(br.major, cond_aa) || tc.def_eq_ok(br.major, cond_bb);
        let r_plus_r = call2(tc, add_n, r_rec, r_rec);
        let r_plus_r_plus_1 = call2(tc, add_n, r_plus_r, one_c);
        let succ_2r = tc.mk_app(succ_c, r_plus_r);
        let false_ok = tc.def_eq_ok(br.false_branch, r_plus_r);
        let true_ok =
            tc.def_eq_ok(br.true_branch, r_plus_r_plus_1) || tc.def_eq_ok(br.true_branch, succ_2r);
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
            let ok1 = match eval_acc_minor_at(tc, step_prefix, p1, None)? {
                Some((res, _, _)) => check_eq1(tc, res)?,
                None => false,
            };
            let p2 = app2(tc, psigma_mk, succ_a, zero_c);
            let ok2 = match eval_acc_minor_at(tc, step_prefix, p2, None)? {
                Some((res, _, _)) => check_eq2(tc, res)?,
                None => false,
            };
            let p3 = app2(tc, psigma_mk, succ_a, succ_b);
            let ok3 = match eval_acc_minor_at(tc, step_prefix, p3, None)? {
                Some((res, vih, ih_ty)) => {
                    let h = PairRecHarness::PSigma {
                        step_prefix,
                        ih_fvar: vih,
                        ih_ty,
                        psigma_mk,
                        needs_hq_prop: false,
                        is_acc: true,
                    };
                    match h.call_ih(tc, sa_div_2, sb_div_2)? {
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
            let ok1 = match eval_acc_minor_at(tc, step_prefix, zero_c, Some(var_b))? {
                Some((res, _, _)) => check_eq1(tc, res)?,
                None => false,
            };
            let ok2 = match eval_acc_minor_at(tc, step_prefix, succ_a, Some(zero_c))? {
                Some((res, _, _)) => check_eq2(tc, res)?,
                None => false,
            };
            let ok3 = match eval_acc_minor_at(tc, step_prefix, succ_a, Some(succ_b))? {
                Some((res, vih, ih_ty)) => {
                    let h = PairRecHarness::Curried {
                        step_prefix,
                        ih_fvar: vih,
                        ih_ty,
                        needs_hq_prop: false,
                        is_acc: true,
                    };
                    match h.call_ih(tc, sa_div_2, sb_div_2)? {
                        Some(r_rec) => check_eq3(tc, res, r_rec)?,
                        None => false,
                    }
                }
                None => false,
            };
            ok1 && ok2 && ok3
        }
        h @ PairRecHarness::PSigma { .. } | h @ PairRecHarness::Curried { .. } => {
            let ok1 = match h.eval_step(tc, zero_c, var_b)? {
                Some(res) => check_eq1(tc, res)?,
                None => false,
            };
            let ok2 = match h.eval_step(tc, succ_a, zero_c)? {
                Some(res) => check_eq2(tc, res)?,
                None => false,
            };
            let ok3 = match (
                h.eval_step(tc, succ_a, succ_b)?,
                h.call_ih(tc, sa_div_2, sb_div_2)?,
            ) {
                (Some(res), Some(r_rec)) => check_eq3(tc, res, r_rec)?,
                _ => false,
            };
            ok1 && ok2 && ok3
        }
    };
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
    tc: &mut PinTc<'a>,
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
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let one_c = tc.mk_app(succ_c, zero_c);
    let two_c = tc.mk_app(succ_c, one_c);
    let var_a = tc.push_local(nat_c);
    let var_b = tc.push_local(nat_c);
    let succ_a = tc.mk_app(succ_c, var_a);
    let succ_b = tc.mk_app(succ_c, var_b);
    let mut bitwise_verified = false;

    for (seg, op_n) in present {
        match seg {
            "add" => {
                let r_ok = {
                    let b_lhs = call2(tc, op_n, var_a, zero_c);
                    let b = tc.def_eq_ok(b_lhs, var_a);
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs = tc.mk_app(succ_c, inner);
                    b && tc.def_eq_ok(lhs, rhs)
                };
                let l_ok = if r_ok {
                    false
                } else {
                    let b_lhs = call2(tc, op_n, zero_c, var_b);
                    let b = tc.def_eq_ok(b_lhs, var_b);
                    let lhs = call2(tc, op_n, succ_a, var_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs = tc.mk_app(succ_c, inner);
                    b && tc.def_eq_ok(lhs, rhs)
                };
                if !(r_ok || l_ok) {
                    return Err(pin_err(
                        "`Nat.add` body violates canonical Peano addition equations",
                    ));
                }
                verified.add = Some(op_n);
            }
            "sub" => {
                let br_lhs = call2(tc, op_n, var_a, zero_c);
                let base_r = tc.def_eq_ok(br_lhs, var_a);
                let direct = {
                    let b0_lhs = call2(tc, op_n, zero_c, succ_b);
                    let b0 = tc.def_eq_ok(b0_lhs, zero_c);
                    let lhs = call2(tc, op_n, succ_a, succ_b);
                    let rhs = call2(tc, op_n, var_a, var_b);
                    b0 && tc.def_eq_ok(lhs, rhs)
                };
                let via_pred = if direct {
                    false
                } else if let Some((pred_n, _, _)) = idx.get_path(arena, &["Nat", "pred"]) {
                    let p0_lhs = call1(tc, pred_n, zero_c);
                    let p0 = tc.def_eq_ok(p0_lhs, zero_c);
                    let ps_lhs = call1(tc, pred_n, succ_a);
                    let ps = tc.def_eq_ok(ps_lhs, var_a);
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs = call1(tc, pred_n, inner);
                    p0 && ps && tc.def_eq_ok(lhs, rhs)
                } else {
                    false
                };
                if !(base_r && (direct || via_pred)) {
                    return Err(pin_err(
                        "`Nat.sub` body violates canonical Peano truncated-subtraction equations",
                    ));
                }
                verified.sub = Some(op_n);
            }
            "mul" => {
                let Some(add_n) = verified.add else {
                    return Err(pin_err(
                        "`Nat.mul` verification requires verified `Nat.add`",
                    ));
                };
                let r_ok = {
                    let b_lhs = call2(tc, op_n, var_a, zero_c);
                    let b = tc.def_eq_ok(b_lhs, zero_c);
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs1 = call2(tc, add_n, inner, var_a);
                    let rhs2 = call2(tc, add_n, var_a, inner);
                    b && (tc.def_eq_ok(lhs, rhs1) || tc.def_eq_ok(lhs, rhs2))
                };
                let l_ok = if r_ok {
                    false
                } else {
                    let b_lhs = call2(tc, op_n, zero_c, var_b);
                    let b = tc.def_eq_ok(b_lhs, zero_c);
                    let lhs = call2(tc, op_n, succ_a, var_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs1 = call2(tc, add_n, inner, var_b);
                    let rhs2 = call2(tc, add_n, var_b, inner);
                    b && (tc.def_eq_ok(lhs, rhs1) || tc.def_eq_ok(lhs, rhs2))
                };
                if !(r_ok || l_ok) {
                    return Err(pin_err(
                        "`Nat.mul` body violates canonical Peano multiplication equations",
                    ));
                }
                verified.mul = Some(op_n);
            }
            "pow" => {
                let Some(mul_n) = verified.mul else {
                    return Err(pin_err(
                        "`Nat.pow` verification requires verified `Nat.mul`",
                    ));
                };
                let base_lhs = call2(tc, op_n, var_a, zero_c);
                let base = tc.def_eq_ok(base_lhs, one_c);
                let step = {
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs1 = call2(tc, mul_n, inner, var_a);
                    let rhs2 = call2(tc, mul_n, var_a, inner);
                    tc.def_eq_ok(lhs, rhs1) || tc.def_eq_ok(lhs, rhs2)
                };
                if !(base && step) {
                    return Err(pin_err(
                        "`Nat.pow` body violates canonical Peano exponentiation equations",
                    ));
                }
                verified.pow = Some(op_n);
            }
            "beq" => {
                let bf = bool_family.expect("checked above");
                let false_c = tc.mk_const(bf.false_n, &[]);
                let true_c = tc.mk_const(bf.true_n, &[]);
                let l00 = call2(tc, op_n, zero_c, zero_c);
                let ok00 = tc.def_eq_ok(l00, true_c);
                let l0s = call2(tc, op_n, zero_c, succ_b);
                let ok0s = tc.def_eq_ok(l0s, false_c);
                let ls0 = call2(tc, op_n, succ_a, zero_c);
                let oks0 = tc.def_eq_ok(ls0, false_c);
                let lss = call2(tc, op_n, succ_a, succ_b);
                let rss = call2(tc, op_n, var_a, var_b);
                let okss = tc.def_eq_ok(lss, rss);
                if !(ok00 && ok0s && oks0 && okss) {
                    return Err(pin_err(
                        "`Nat.beq` body violates canonical Peano equality equations",
                    ));
                }
                verified.beq = Some(op_n);
            }
            "ble" => {
                let bf = bool_family.expect("checked above");
                let false_c = tc.mk_const(bf.false_n, &[]);
                let true_c = tc.mk_const(bf.true_n, &[]);
                let l0b = call2(tc, op_n, zero_c, var_b);
                let ok0b = tc.def_eq_ok(l0b, true_c);
                let ls0 = call2(tc, op_n, succ_a, zero_c);
                let oks0 = tc.def_eq_ok(ls0, false_c);
                let lss = call2(tc, op_n, succ_a, succ_b);
                let rss = call2(tc, op_n, var_a, var_b);
                let okss = tc.def_eq_ok(lss, rss);
                if !(ok0b && oks0 && okss) {
                    return Err(pin_err(
                        "`Nat.ble` body violates canonical Peano `<=` equations",
                    ));
                }
                verified.ble = Some(op_n);
            }
            "shiftLeft" => {
                let base_lhs = call2(tc, op_n, var_a, zero_c);
                let base = tc.def_eq_ok(base_lhs, var_a);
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
                    step = tc.def_eq_ok(lhs, r1)
                        || tc.def_eq_ok(lhs, r2)
                        || tc.def_eq_ok(lhs, two_inner)
                        || tc.def_eq_ok(lhs, inner_two);
                }
                if !step {
                    if let Some(add_n) = verified.add {
                        let a_plus_a = call2(tc, add_n, var_a, var_a);
                        let inner = call2(tc, op_n, var_a, var_b);
                        let inner_twice = call2(tc, add_n, inner, inner);
                        let r1 = call2(tc, op_n, a_plus_a, var_b);
                        step = tc.def_eq_ok(lhs, r1) || tc.def_eq_ok(lhs, inner_twice);
                    }
                }
                if !(base && step) {
                    return Err(pin_err(
                        "`Nat.shiftLeft` body violates canonical shift-left equations",
                    ));
                }
            }
            "div" => {
                let Some(sub_n) = verified.sub else {
                    return Err(pin_err(
                        "`Nat.div` verification requires verified `Nat.sub`",
                    ));
                };
                let Some(ble_n) = verified.ble else {
                    return Err(pin_err(
                        "`Nat.div` verification requires verified `Nat.ble`",
                    ));
                };
                let Some(bool_rec_n) = bool_family.and_then(|bf| bf.rec) else {
                    return Err(pin_err(
                        "`Nat.div` verification requires canonical `Bool.rec`",
                    ));
                };
                verify_div_or_mod_core(
                    arena,
                    idx,
                    pool,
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
                    return Err(pin_err(
                        "`Nat.mod` verification requires verified `Nat.sub`",
                    ));
                };
                let Some(ble_n) = verified.ble else {
                    return Err(pin_err(
                        "`Nat.mod` verification requires verified `Nat.ble`",
                    ));
                };
                let Some(bool_rec_n) = bool_family.and_then(|bf| bf.rec) else {
                    return Err(pin_err(
                        "`Nat.mod` verification requires canonical `Bool.rec`",
                    ));
                };

                // Case 1 (Lean 4.36.0 wrapper):
                // `Nat.mod 0 b ≡ 0` and `Nat.mod (succ a) b ≡ if b <= succ a then Nat.modCore (succ a) b else succ a`
                // where `Nat.modCore` itself passes full symbolic verification!
                let mut mod_ok = false;
                let mod_0_b = call2(tc, op_n, zero_c, var_b);
                if tc.def_eq_ok(mod_0_b, zero_c) {
                    let mod_sa_b = call2(tc, op_n, succ_a, var_b);
                    if let Some(br) = extract_bool_branch(tc, mod_sa_b, bool_rec_n)? {
                        let expected_cond = call2(tc, ble_n, var_b, succ_a);
                        if tc.def_eq_ok(br.major, expected_cond)
                            && tc.def_eq_ok(br.false_branch, succ_a)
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
                                    && tc.def_eq_ok(br.true_branch, expected_core)
                                {
                                    verify_div_or_mod_core(
                                        arena,
                                        idx,
                                        pool,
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
                }

                // Case 2: direct `Nat.mod` without `Nat.modCore` wrapper.
                if !mod_ok {
                    verify_div_or_mod_core(
                        arena,
                        idx,
                        pool,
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
                    return Err(pin_err(
                        "`Nat.shiftRight` verification requires verified `Nat.div`",
                    ));
                };
                let base_lhs = call2(tc, op_n, var_a, zero_c);
                let base = tc.def_eq_ok(base_lhs, var_a);
                let step = {
                    let lhs = call2(tc, op_n, var_a, succ_b);
                    let inner = call2(tc, op_n, var_a, var_b);
                    let rhs1 = call2(tc, div_n, inner, two_c);
                    let a_div_2 = call2(tc, div_n, var_a, two_c);
                    let rhs2 = call2(tc, op_n, a_div_2, var_b);
                    tc.def_eq_ok(lhs, rhs1) || tc.def_eq_ok(lhs, rhs2)
                };
                if !(base && step) {
                    return Err(pin_err(
                        "`Nat.shiftRight` body violates canonical shift-right equations",
                    ));
                }
            }
            "gcd" => {
                let Some(mod_n) = verified.mod_n else {
                    return Err(pin_err(
                        "`Nat.gcd` verification requires verified `Nat.mod`",
                    ));
                };
                verify_gcd_symbolic(
                    arena,
                    idx,
                    pool,
                    tc,
                    nat,
                    bool_family.and_then(|bf| bf.rec),
                    mod_n,
                    op_n,
                )?;
            }
            "land" | "lor" | "xor" => {
                let Some(bf) = bool_family else {
                    return Err(pin_err(format!("`Nat.{seg}` requires canonical `Bool`")));
                };
                let Some(bool_rec_n) = bf.rec else {
                    return Err(pin_err(format!(
                        "`Nat.{seg}` requires canonical `Bool.rec`"
                    )));
                };
                let (Some(add_n), Some(div_n), Some(mod_n), Some(beq_n)) =
                    (verified.add, verified.div, verified.mod_n, verified.beq)
                else {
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
                    return Err(pin_err("`Nat.bitwise` must be a safe definition"));
                };
                if !bw_lp.is_empty() {
                    return Err(pin_err("`Nat.bitwise` must have 0 universe parameters"));
                }
                if !bitwise_verified {
                    verify_bitwise_symbolic(
                        arena, idx, pool, tc, nat, bf, bool_rec_n, add_n, div_n, mod_n, beq_n, bw_n,
                    )?;
                    bitwise_verified = true;
                }

                // Extract the `Bool -> Bool -> Bool` operator passed to `Nat.bitwise` from `op_n`'s
                // definition (e.g. `Bool.and`, `Bool.or`, `bne Bool instBEqBool`, or `Bool.xor`).
                let Some((_, _, Decl::Definition { val: op_val, .. })) =
                    idx.get_path(arena, &["Nat", seg])
                else {
                    return Err(pin_err(format!("`Nat.{seg}` declaration missing")));
                };
                let mut body = *op_val;
                for _ in 0..2 {
                    if let Some((_, inner)) = expect_lam(arena, body) {
                        body = inner;
                    }
                }
                let mut sp = Vec::new();
                let mut cur = strip_mdata(arena, body);
                while let Some((f, a)) = expect_app(arena, cur) {
                    sp.push(a);
                    cur = strip_mdata(arena, f);
                }
                sp.reverse();
                let f_arena = if is_const_no_levels(arena, cur, bw_n)
                    && !sp.is_empty()
                    && arena
                        .expr_hot
                        .get(strip_mdata(arena, sp[0]).0 as usize)
                        .is_some_and(|fh| fh.loose_bvar_range == 0)
                {
                    sp[0]
                } else {
                    return Err(pin_err(format!(
                        "`Nat.{seg}` body does not apply `Nat.bitwise` to a closed `Bool -> Bool -> Bool` function"
                    )));
                };
                let f_expr = tc.eval_arena_expr(arena, f_arena)?;

                check_bool_bin_truth_table(
                    tc,
                    f_expr,
                    bf.false_n,
                    bf.true_n,
                    truth_table,
                    &format!("Nat.{seg} bool op"),
                )?;
                let bw_c = tc.mk_const(bw_n, &[]);
                let bw_bop = tc.mk_app(bw_c, f_expr);
                let bw_bop_a = tc.mk_app(bw_bop, var_a);
                let expected_app = tc.mk_app(bw_bop_a, var_b);
                let actual_app = call2(tc, op_n, var_a, var_b);
                if !tc.def_eq_ok(actual_app, expected_app) {
                    return Err(pin_err(format!(
                        "`Nat.{seg}` body does not match `Nat.bitwise <op>`"
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(verified)
}

// ============================================================================
// Strict Constructor & Body Pinning for `UInt32`, `Char`, `ByteArray`, `String` (MAJOR-1)
// ============================================================================

fn check_fin_canonical<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'a>,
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
    let nat_c = tc.mk_const(nat.nat, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let c_mk_ty_v = tc.eval_arena_expr(arena, c_mk.ty)?;
    let ok = (|| -> Option<()> {
        let (dn, r1) = tc.expect_forall(c_mk_ty_v)?;
        if !tc.def_eq_ok(dn, nat_c) {
            return None;
        }
        let vn = tc.push_local(nat_c);
        let r1_i = tc.inst(r1, vn).ok()?;
        let (dv, r2) = tc.expect_forall(r1_i)?;
        if !tc.def_eq_ok(dv, nat_c) {
            return None;
        }
        let vv = tc.push_local(nat_c);
        let r2_i = tc.inst(r2, vv).ok()?;
        let (d_lt, ret) = tc.expect_forall(r2_i)?;
        let vlt = tc.push_local(d_lt);
        let ret_v = tc.inst(ret, vlt).ok()?;
        let succ_v = tc.mk_app(succ_c, vv);
        let expected_lt = call2(tc, nat_le_n, succ_v, vn);
        let expected_ret = call1(tc, fin_n, vn);
        if tc.is_prop_type(d_lt)
            && tc.def_eq_ok(d_lt, expected_lt)
            && tc.def_eq_ok(ret_v, expected_ret)
        {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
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
    tc: &mut PinTc<'a>,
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
    let nat_c = tc.mk_const(nat.nat, &[]);
    let two_c = tc.mk_nat_u64(2);
    let c_ty_v = tc.eval_arena_expr(arena, c.ty)?;
    let ok = (|| -> Option<()> {
        let (dw, r1) = tc.expect_forall(c_ty_v)?;
        if !tc.def_eq_ok(dw, nat_c) {
            return None;
        }
        let vw = tc.push_local(nat_c);
        let r1_i = tc.inst(r1, vw).ok()?;
        let (d_fin, ret) = tc.expect_forall(r1_i)?;
        let vfin = tc.push_local(d_fin);
        let ret_v = tc.inst(ret, vfin).ok()?;
        let two_pow_w = call2(tc, pow_n, two_c, vw);
        let expected_fin = call1(tc, fin_n, two_pow_w);
        let expected_ret = call1(tc, bv_n, vw);
        if tc.def_eq_ok(d_fin, expected_fin) && tc.def_eq_ok(ret_v, expected_ret) {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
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
    tc: &mut PinTc<'a>,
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
    let c_ty_v = tc.eval_arena_expr(arena, c.ty)?;
    let Some((d_field, ret)) = tc.expect_forall(c_ty_v) else {
        return Err(pin_err("`UInt32` constructor type must be a function"));
    };
    let u32_c = tc.mk_const(u32_n, &[]);
    let vfield = tc.push_local(d_field);
    let ret_v = tc.inst(ret, vfield)?;
    if !tc.def_eq_ok(ret_v, u32_c) {
        return Err(pin_err("`UInt32` constructor must return `UInt32`"));
    }

    let nat_le_n = check_nat_le_canonical(arena, idx, pool, nat.nat, nat.succ)?;
    let fin_n = check_fin_canonical(arena, idx, pool, tc, nat, nat_le_n)?;
    if is_of_bitvec {
        let Some(pow_n) = verified_nat.pow else {
            return Err(pin_err(
                "`UInt32.ofBitVec` requires verified `Nat.pow` for `BitVec 32`",
            ));
        };
        let bitvec_n = check_bitvec_canonical(arena, idx, pool, tc, nat, pow_n, fin_n)?;
        let n32 = tc.mk_nat_u64(32);
        let expected_field = call1(tc, bitvec_n, n32);
        if !tc.def_eq_ok(d_field, expected_field) {
            return Err(pin_err("`UInt32.ofBitVec` field type must be `BitVec 32`"));
        }
        Ok(Some(UInt32Repr::BitVec {
            u32_n,
            bitvec_n,
            fin_n,
        }))
    } else {
        // Pre-4.10 layout: `UInt32.mk : Fin 4294967296 -> UInt32`.
        let n_2p32 = tc.mk_nat_u64(1u64 << 32);
        let expected_field = call1(tc, fin_n, n_2p32);
        if !tc.def_eq_ok(d_field, expected_field) {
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
    tc: &mut PinTc<'a>,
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
    let u32_c = tc.mk_const(u32_r.u32_name(), &[]);
    let char_c = tc.mk_const(char_n, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let c_d800 = tc.mk_nat_u64(0xd800);
    let c_dfff = tc.mk_nat_u64(0xdfff);
    let c_e000 = tc.mk_app(succ_c, c_dfff);
    let c_110000 = tc.mk_nat_u64(0x110000);

    let c_ty_v = tc.eval_arena_expr(arena, c.ty)?;
    let ctor_ok = (|| -> Option<()> {
        let (d0, r1) = tc.expect_forall(c_ty_v)?;
        if !tc.def_eq_ok(d0, u32_c) {
            return None;
        }
        let vv = tc.push_local(u32_c);
        let r1_i = tc.inst(r1, vv).ok()?;
        let (d1, ret) = tc.expect_forall(r1_i)?;
        let vd1 = tc.push_local(d1);
        let ret_v = tc.inst(ret, vd1).ok()?;
        if !tc.def_eq_ok(ret_v, char_c) || !tc.is_prop_type(d1) {
            return None;
        }
        let vn = u32_r.project_to_nat(tc, vv);
        let succ_vn = tc.mk_app(succ_c, vn);
        let lt_d800 = call2(tc, nat_le_n, succ_vn, c_d800);
        let gt_dfff = call2(tc, nat_le_n, c_e000, vn);
        let lt_110000 = call2(tc, nat_le_n, succ_vn, c_110000);
        let hi_range = call2(tc, and_n, gt_dfff, lt_110000);
        let expected_valid = call2(tc, or_n, lt_d800, hi_range);
        if tc.def_eq_ok(d1, expected_valid) {
            Some(())
        } else {
            None
        }
    })()
    .is_some();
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
        let or_b_c = tc.mk_const(or_b_n, &[]);
        let and_b_c = tc.mk_const(and_b_n, &[]);
        check_bool_bin_truth_table(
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
        let nat_c = tc.mk_const(nat.nat, &[]);
        let zero_c = tc.mk_const(nat.zero, &[]);
        let vn = tc.push_local(nat_c);
        let succ_n_expr = tc.mk_app(succ_c, vn);

        let call = call1(tc, of_nat_n, vn);
        let Some(br) = extract_bool_branch(tc, call, bool_rec_n)? else {
            return Err(pin_err(
                "`Char.ofNat` body does not branch on canonical `Nat.isValidChar` predicate",
            ));
        };

        let cond_lo = call2(tc, ble_n, succ_n_expr, c_d800);
        let cond_hi1 = call2(tc, ble_n, c_e000, vn);
        let cond_hi2 = call2(tc, ble_n, succ_n_expr, c_110000);
        let cond_hi = call2(tc, and_b_n, cond_hi1, cond_hi2);
        let expected_cond = call2(tc, or_b_n, cond_lo, cond_hi);
        let cond_ok = tc.def_eq_ok(br.major, expected_cond);

        let check_char_codepoint =
            |tc: &mut PinTc<'a>, char_expr: V, expected_cp: V| -> Result<bool, KernelError> {
                let w = tc.whnf(char_expr)?;
                let mut sp = Vec::new();
                let h = tc.unwrap_spine(w, &mut sp);
                if tc.head_const_name(h) != Some(ctor_n) || sp.len() != 2 {
                    return Ok(false);
                }
                let cp_nat = u32_r.project_to_nat(tc, sp[0]);
                Ok(tc.def_eq_ok(cp_nat, expected_cp))
            };

        let true_ok = check_char_codepoint(tc, br.true_branch, vn)?;
        let false_ok = check_char_codepoint(tc, br.false_branch, zero_c)?;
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
    tc: &mut PinTc<'a>,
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
    let fin_n = check_fin_canonical(arena, idx, pool, tc, nat, nat_le_n)?;
    let bitvec_n = check_bitvec_canonical(arena, idx, pool, tc, nat, pow_n, fin_n)?;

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
    let u8_ty_v = tc.eval_arena_expr(arena, u8_c.ty)?;
    let u8_ctor_ok = tc.expect_forall(u8_ty_v).is_some_and(|(d, r)| {
        let n8 = tc.mk_nat_u64(8);
        let bv8 = call1(tc, bitvec_n, n8);
        let u8_ty = tc.mk_const(u8_n, &[]);
        let vd = tc.push_local(d);
        let Ok(r_v) = tc.inst(r, vd) else {
            return false;
        };
        tc.def_eq_ok(d, bv8) && tc.def_eq_ok(r_v, u8_ty)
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
        let l1 = tc.level_one();
        let ba_c_e = tc.mk_const(ba_n, &[]);
        let list_char_e = {
            let l0_c = tc.mk_const(list.list, &[0]);
            let ch_c = tc.mk_const(char_id, &[]);
            tc.mk_app(l0_c, ch_c)
        };
        let ic_ty_v = tc.eval_arena_expr(arena, ic.ty)?;
        let intro_ok = (|| -> Option<()> {
            let (db, r1) = tc.expect_forall(ic_ty_v)?;
            if !tc.def_eq_ok(db, ba_c_e) {
                return None;
            }
            let vb = tc.push_local(ba_c_e);
            let r1_i = tc.inst(r1, vb).ok()?;
            let (dm, r2) = tc.expect_forall(r1_i)?;
            if !tc.def_eq_ok(dm, list_char_e) {
                return None;
            }
            let vm = tc.push_local(list_char_e);
            let r2_i = tc.inst(r2, vm).ok()?;
            let (dhm, ret) = tc.expect_forall(r2_i)?;
            let vdhm = tc.push_local(dhm);
            let ret_v = tc.inst(ret, vdhm).ok()?;
            let eq_c = tc.mk_const(eq_id, &[l1]);
            let eq_ba = tc.mk_app(eq_c, ba_c_e);
            let eq_ba_b = tc.mk_app(eq_ba, vb);
            let enc_m = call1(tc, utf8_enc_n, vm);
            let expected_hm = tc.mk_app(eq_ba_b, enc_m);
            let expected_ret = call1(tc, un, vb);
            if tc.def_eq_ok(dhm, expected_hm) && tc.def_eq_ok(ret_v, expected_ret) {
                Some(())
            } else {
                None
            }
        })()
        .is_some();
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
    tc: &mut PinTc<'a>,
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
    let nat_c = tc.mk_const(nat.nat, &[]);
    let u8_c = tc.mk_const(u8_n, &[]);
    let char_c = tc.mk_const(char_n, &[]);
    let ba_c = tc.mk_const(ba_n, &[]);
    let l1 = tc.level_one();
    let type0 = tc.mk_sort(l1);

    // 1. `UInt8.ofNat n` projects to `Nat.mod n (Nat.pow 2 8)`.
    {
        let vn = tc.push_local(nat_c);
        let u8_v = call1(tc, u8_of_nat_n, vn);
        let bv = tc.mk_proj(u8_n, 0, u8_v);
        let fin = tc.mk_proj(bitvec_n, 0, bv);
        let proj_nat = tc.mk_proj(fin_n, 0, fin);
        let two = tc.mk_nat_u64(2);
        let eight = tc.mk_nat_u64(8);
        let pow2_8 = call2(tc, pow_n, two, eight);
        let expected_mod_pow = call2(tc, mod_n, vn, pow2_8);
        let c256 = tc.mk_nat_u64(256);
        let expected_mod_256 = call2(tc, mod_n, vn, c256);
        if !(tc.def_eq_ok(proj_nat, expected_mod_pow) || tc.def_eq_ok(proj_nat, expected_mod_256)) {
            return Err(pin_err("`UInt8.ofNat` body violates `n % 256` semantics"));
        }
    }

    // 2. `String.utf8EncodeChar c`: 3 nested `Bool.rec` checks for all 4 RFC 3629 UTF-8 ranges.
    {
        let vc = tc.push_local(char_c);
        let c_val = tc.mk_proj(char_n, 0, vc);
        let v = u32_r.project_to_nat(tc, c_val);

        let nil_u8 = const_l0_app(tc, list.nil, u8_c);
        let cons_u8 = const_l0_app(tc, list.cons, u8_c);
        let mk_u8_list = |tc: &mut PinTc<'_>, elems: &[V]| -> V {
            let mut cur = nil_u8;
            for &el in elems.iter().rev() {
                let h = tc.mk_app(cons_u8, el);
                cur = tc.mk_app(h, cur);
            }
            cur
        };

        let enc_c = call1(tc, enc_char_n, vc);
        let Some(br1) = extract_bool_branch(tc, enc_c, bool_rec_n)? else {
            return Err(pin_err(
                "`String.utf8EncodeChar` missing 1-byte range branch",
            ));
        };
        let c_7f = tc.mk_nat_u64(0x7f);
        let c_7ff = tc.mk_nat_u64(0x7ff);
        let c_ffff = tc.mk_nat_u64(0xffff);
        let c_64 = tc.mk_nat_u64(64);
        let c_4096 = tc.mk_nat_u64(4096);
        let c_262144 = tc.mk_nat_u64(262144);
        let c_08 = tc.mk_nat_u64(0x08);
        let c_10 = tc.mk_nat_u64(0x10);
        let c_20 = tc.mk_nat_u64(0x20);
        let c_40 = tc.mk_nat_u64(0x40);
        let c_80 = tc.mk_nat_u64(0x80);
        let c_c0 = tc.mk_nat_u64(0xc0);
        let c_e0 = tc.mk_nat_u64(0xe0);
        let c_f0 = tc.mk_nat_u64(0xf0);

        // Byte helper: `UInt8.ofNat (Nat.add (Nat.mod (Nat.div v shift_div) mask) tag)`
        let byte_div = |tc: &mut PinTc<'_>, div_c: Option<V>, mask_c: V, tag_c: V| -> V {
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
        if !tc.def_eq_ok(br1.major, r1_cond) || !tc.def_eq_ok(br1.true_branch, r1_expected) {
            return Err(pin_err(
                "`String.utf8EncodeChar` 1-byte UTF-8 branch mismatch",
            ));
        }

        // Range 2: `v <= 0x7ff` => `[((v / 64) % 0x20) + 0xc0, (v % 0x40) + 0x80]`
        let Some(br2) = extract_bool_branch(tc, br1.false_branch, bool_rec_n)? else {
            return Err(pin_err(
                "`String.utf8EncodeChar` missing 2-byte range branch",
            ));
        };
        let r2_cond = call2(tc, ble_n, v, c_7ff);
        let b2_0 = byte_div(tc, Some(c_64), c_20, c_c0);
        let b2_1 = byte_div(tc, None, c_40, c_80);
        let r2_expected = mk_u8_list(tc, &[b2_0, b2_1]);
        if !tc.def_eq_ok(br2.major, r2_cond) || !tc.def_eq_ok(br2.true_branch, r2_expected) {
            return Err(pin_err(
                "`String.utf8EncodeChar` 2-byte UTF-8 branch mismatch",
            ));
        }

        // Range 3 & 4: `v <= 0xffff`
        let Some(br3) = extract_bool_branch(tc, br2.false_branch, bool_rec_n)? else {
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

        if !tc.def_eq_ok(br3.major, r3_cond)
            || !tc.def_eq_ok(br3.true_branch, r3_expected)
            || !tc.def_eq_ok(br3.false_branch, r4_expected)
        {
            return Err(pin_err(
                "`String.utf8EncodeChar` 3/4-byte UTF-8 branch mismatch",
            ));
        }
    }

    // 3. `List.append` & `List.concat` at `Type 0` (abstract `α : Type 0`).
    {
        let va = tc.push_local(type0);
        let list_a = const_l0_app(tc, list.list, va);
        let nil_a = const_l0_app(tc, list.nil, va);
        let cons_a = const_l0_app(tc, list.cons, va);
        let vx = tc.push_local(va);
        let vxs = tc.push_local(list_a);
        let vys = tc.push_local(list_a);
        let cons_x_xs = app2(tc, cons_a, vx, vxs);

        let app_c = const_l0_app(tc, append_n, va);
        let app_nil = app2(tc, app_c, nil_a, vys);
        let app_cons = app2(tc, app_c, cons_x_xs, vys);
        let app_xs_ys = app2(tc, app_c, vxs, vys);
        let cons_x_app = app2(tc, cons_a, vx, app_xs_ys);
        if !tc.def_eq_ok(app_nil, vys) || !tc.def_eq_ok(app_cons, cons_x_app) {
            return Err(pin_err(
                "`List.append` violates canonical list concatenation equations",
            ));
        }

        let cat_c = const_l0_app(tc, concat_n, va);
        let cat_nil = app2(tc, cat_c, nil_a, vx);
        let singleton_x = app2(tc, cons_a, vx, nil_a);
        let vy = tc.push_local(va);
        let cat_cons = app2(tc, cat_c, cons_x_xs, vy);
        let cat_xs_y = app2(tc, cat_c, vxs, vy);
        let cons_x_cat = app2(tc, cons_a, vx, cat_xs_y);
        if !tc.def_eq_ok(cat_nil, singleton_x) || !tc.def_eq_ok(cat_cons, cons_x_cat) {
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
        let f_ty = tc.mk_arrow(char_c, list_u8);
        let vf = tc.push_local(f_ty);
        let vc = tc.push_local(char_c);
        let vcs = tc.push_local(list_char);
        let cons_c_cs = app2(tc, cons_char, vc, vcs);

        let fm_c = tc.mk_const(flat_map_n, &[0, 0]);
        let fm_ch = tc.mk_app(fm_c, char_c);
        let fm_chu8 = tc.mk_app(fm_ch, u8_c);
        let fm_f = tc.mk_app(fm_chu8, vf);
        let fm_nil = tc.mk_app(fm_f, nil_char);
        let fm_cons = tc.mk_app(fm_f, cons_c_cs);
        let fc = tc.mk_app(vf, vc);
        let fm_cs = tc.mk_app(fm_f, vcs);
        let app_u8 = const_l0_app(tc, append_n, u8_c);
        let expected_cons = app2(tc, app_u8, fc, fm_cs);
        if !tc.def_eq_ok(fm_nil, nil_u8) || !tc.def_eq_ok(fm_cons, expected_cons) {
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
        let ba_mk_c = tc.mk_const(ba_mk_n, &[]);
        let cat_u8 = const_l0_app(tc, concat_n, u8_c);

        let vb = tc.push_local(u8_c);
        let vbs = tc.push_local(list_u8);
        let vxs = tc.push_local(list_u8);
        let vr = tc.push_local(ba_c);

        let arr_empty = tc.mk_app(arr_mk_u8, nil_u8);
        let ba_empty = tc.mk_app(ba_mk_c, arr_empty);
        let arr_xs = tc.mk_app(arr_mk_u8, vxs);
        let ba_xs = tc.mk_app(ba_mk_c, arr_xs);
        let xs_cat_b = app2(tc, cat_u8, vxs, vb);
        let arr_xs_b = tc.mk_app(arr_mk_u8, xs_cat_b);
        let ba_xs_b = tc.mk_app(ba_mk_c, arr_xs_b);
        let cons_b_bs = app2(tc, cons_u8, vb, vbs);

        let loop_nil = call2(tc, to_ba_loop_n, nil_u8, vr);
        let loop_cons = call2(tc, to_ba_loop_n, cons_b_bs, ba_xs);
        let loop_step = call2(tc, to_ba_loop_n, vbs, ba_xs_b);
        let to_ba_bs = call1(tc, to_ba_n, vbs);
        let loop_init = call2(tc, to_ba_loop_n, vbs, ba_empty);
        if !tc.def_eq_ok(loop_nil, vr)
            || !tc.def_eq_ok(loop_cons, loop_step)
            || !tc.def_eq_ok(to_ba_bs, loop_init)
        {
            return Err(pin_err(
                "`List.toByteArray` violates canonical ByteArray accumulation equations",
            ));
        }
    }

    // 6. `List.utf8Encode l ≡ List.toByteArray (List.flatMap String.utf8EncodeChar l)`.
    {
        let list_char = const_l0_app(tc, list.list, char_c);
        let vl = tc.push_local(list_char);
        let lhs = call1(tc, utf8_enc_n, vl);
        let fm_c = tc.mk_const(flat_map_n, &[0, 0]);
        let fm1 = tc.mk_app(fm_c, char_c);
        let fm2 = tc.mk_app(fm1, u8_c);
        let enc_fn = tc.mk_const(enc_char_n, &[]);
        let fm3 = tc.mk_app(fm2, enc_fn);
        let bytes = tc.mk_app(fm3, vl);
        let rhs = call1(tc, to_ba_n, bytes);
        if !tc.def_eq_ok(lhs, rhs) {
            return Err(pin_err(
                "`List.utf8Encode` body does not match `List.toByteArray (List.flatMap String.utf8EncodeChar l)`",
            ));
        }
    }

    let _ = arr_n;
    Ok(utf8_enc_n)
}

#[allow(clippy::too_many_arguments)]
fn check_string_family_strict<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'a>,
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
        let char_c = tc.mk_const(char_n, &[]);
        let list_char = const_l0_app(tc, lf.list, char_c);
        let vl = tc.push_local(list_char);
        let call = call1(tc, dn, vl);

        let body_ok = match ctor_kind {
            StringCtorKind::OfListCtor { ctor_n: c_n } => {
                let expected = call1(tc, c_n, vl);
                tc.def_eq_ok(call, expected)
            }
            StringCtorKind::OfByteArray { ctor_n: oba_n, .. } => {
                let utf8_enc_n = verified_utf8_enc_n.expect("verified above");
                let w = tc.whnf(call)?;
                let mut sp = Vec::new();
                let h = tc.unwrap_spine(w, &mut sp);
                let is_oba = tc.head_const_name(h) == Some(oba_n) && sp.len() == 2;
                let expected_ba = call1(tc, utf8_enc_n, vl);
                is_oba && tc.def_eq_ok(sp[0], expected_ba)
            }
        };
        if !body_ok {
            return Err(pin_err(format!(
                "`{label}` body violates canonical string construction on abstract `List Char`"
            )));
        }
    }

    Ok(())
}

/// Verify canonical Lean 4 built-in primitives directly from a [`DirectProgram`] without
/// constructing a full `GlobalArena` copy (extracts only the transitive built-in subgraph).
pub fn verify_builtins_direct(program: &DirectProgram) -> Result<BuiltinsPinReport, KernelError> {
    let sub_arena = program.extract_builtins_audit_arena(WATCHED_STATIC_PATHS)?;
    if sub_arena.decls.is_empty() {
        return Ok(BuiltinsPinReport::default());
    }
    verify_builtins(&sub_arena)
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
    let eq_n = check_eq_and_quot_family(arena, &idx, &mut pool)?;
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
        let pin_prog = PinProgram::from_arena(arena)?;
        pin_prog
            .program
            .with_eval(arena, |ev| -> Result<(), KernelError> {
                let mut tc = PinTc::new(ev);

                let verified_nat =
                    check_nat_ops(arena, &idx, &mut pool, &mut tc, nat_family, bool_family)?;

                tc.enable_verified_nat_ops(&verified_nat);

                let u32_repr = check_uint32_strict(
                    arena,
                    &idx,
                    &mut pool,
                    &mut tc,
                    nat_family,
                    &verified_nat,
                )?;
                let char_info = check_char_family_strict(
                    arena,
                    &idx,
                    &mut pool,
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
                    &mut tc,
                    nat_family,
                    bool_family,
                    list_family,
                    &verified_nat,
                    u32_repr,
                    char_info,
                    ba_info,
                )
            })?;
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
    use flk_ir::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, RecursorInfo, RecursorRule, ReducibilityHints,
    };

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
            hints: ReducibilityHints::Regular(1),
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

    fn build_canonical_eq_arena(include_eq_rec: bool, forge_eq_rec_k_false: bool) -> GlobalArena {
        let mut arena = GlobalArena::new();
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let n_u1 = arena.intern_name_str(NameId::ANONYMOUS, "u_1");
        let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
        let n_refl = arena.intern_name_str(n_eq, "refl");
        let n_rec = arena.intern_name_str(n_eq, "rec");

        let lv_u = arena.intern_level(LevelNode::Param(n_u));
        let lv_u1 = arena.intern_level(LevelNode::Param(n_u1));
        let sort_u = arena.intern_sort(lv_u);
        let sort_u1 = arena.intern_sort(lv_u1);
        let prop = arena.intern_sort(LevelId::ZERO);

        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let b3 = arena.intern_bvar(3);
        let b4 = arena.intern_bvar(4);

        // Eq.{u_1} : (α : Sort u_1) → α → α → Prop
        let eq_ty_2 = arena.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
        let eq_ty_1 = arena.intern_forall(NameId::ANONYMOUS, b0, eq_ty_2, BinderInfo::Default);
        let eq_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u1, eq_ty_1, BinderInfo::Implicit);

        // Eq.refl.{u_1} : (α : Sort u_1) → (a : α) → Eq.{u_1} α a a
        let eq_c = arena.intern_const(n_eq, &[lv_u1]);
        let eq_b1 = arena.intern_app(eq_c, b1);
        let eq_b1_b0 = arena.intern_app(eq_b1, b0);
        let eq_b1_b0_b0 = arena.intern_app(eq_b1_b0, b0);
        let refl_ty_1 =
            arena.intern_forall(NameId::ANONYMOUS, b0, eq_b1_b0_b0, BinderInfo::Default);
        let refl_ty =
            arena.intern_forall(NameId::ANONYMOUS, sort_u1, refl_ty_1, BinderInfo::Implicit);

        arena.push_decl(Decl::Inductive(InductiveInfo {
            name: n_eq,
            level_params: vec![n_u1].into(),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: vec![n_eq].into(),
            ctors: vec![n_refl].into(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_refl,
            level_params: vec![n_u1].into(),
            ty: refl_ty,
            indep_ind: n_eq,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }));

        if include_eq_rec {
            // motive : (x : #1) → (t : Eq.{u_1} #2 #1 #0) → Sort u
            let m_eq_0 = arena.intern_app(eq_c, b2);
            let m_eq_1 = arena.intern_app(m_eq_0, b1);
            let m_eq_2 = arena.intern_app(m_eq_1, b0);
            let m_r1 = arena.intern_forall(NameId::ANONYMOUS, m_eq_2, sort_u, BinderInfo::Default);
            let motive_ty = arena.intern_forall(NameId::ANONYMOUS, b1, m_r1, BinderInfo::Default);

            // refl_minor : (#0 #1) (Eq.refl.{u_1} #2 #1)
            let refl_c = arena.intern_const(n_refl, &[lv_u1]);
            let r_app_0 = arena.intern_app(refl_c, b2);
            let r_app_1 = arena.intern_app(r_app_0, b1);
            let m_app_0 = arena.intern_app(b0, b1);
            let refl_minor_ty = arena.intern_app(m_app_0, r_app_1);

            // major_eq : Eq.{u_1} #4 #3 #0
            let maj_0 = arena.intern_app(eq_c, b4);
            let maj_1 = arena.intern_app(maj_0, b3);
            let maj_2 = arena.intern_app(maj_1, b0);
            let ret_0 = arena.intern_app(b3, b1);
            let ret_1 = arena.intern_app(ret_0, b0);

            let t5 = arena.intern_forall(NameId::ANONYMOUS, maj_2, ret_1, BinderInfo::Default);
            let t4 = arena.intern_forall(NameId::ANONYMOUS, b3, t5, BinderInfo::Implicit);
            let t3 = arena.intern_forall(NameId::ANONYMOUS, refl_minor_ty, t4, BinderInfo::Default);
            let t2 = arena.intern_forall(NameId::ANONYMOUS, motive_ty, t3, BinderInfo::Implicit);
            let t1 = arena.intern_forall(NameId::ANONYMOUS, b0, t2, BinderInfo::Implicit);
            let rec_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u1, t1, BinderInfo::Implicit);

            let rhs3 = arena.intern_lam(NameId::ANONYMOUS, refl_minor_ty, b0, BinderInfo::Default);
            let rhs2 = arena.intern_lam(NameId::ANONYMOUS, motive_ty, rhs3, BinderInfo::Implicit);
            let rhs1 = arena.intern_lam(NameId::ANONYMOUS, b0, rhs2, BinderInfo::Implicit);
            let rhs = arena.intern_lam(NameId::ANONYMOUS, sort_u1, rhs1, BinderInfo::Implicit);

            arena.push_decl(Decl::Recursor(RecursorInfo {
                name: n_rec,
                level_params: vec![n_u, n_u1].into(),
                ty: rec_ty,
                all: vec![n_eq].into(),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecursorRule {
                    ctor: n_refl,
                    nfields: 0,
                    rhs,
                }]
                .into(),
                k: !forge_eq_rec_k_false,
                is_unsafe: false,
            }));
        }
        arena
    }

    #[test]
    fn ind104_canonical_eq_rec_verified_and_forged_eq_rec_rejected() {
        // 1. Canonical Eq + Eq.refl + Eq.rec passes and reports "Eq.rec".
        let ok_arena = build_canonical_eq_arena(true, false);
        let report = verify_builtins(&ok_arena).expect("canonical Eq.rec must pass");
        assert!(
            report.verified_names.contains(&"Eq.rec"),
            "verified_names must include Eq.rec, got {:?}",
            report.verified_names
        );

        // 2. Forged Eq.rec with k=false must be rejected.
        let bad_k = build_canonical_eq_arena(true, true);
        let err = verify_builtins(&bad_k).expect_err("Eq.rec with k=false must fail");
        assert_eq!(err.code, ERR_CODE);

        // 3. Forged Eq.rec as an Axiom alongside canonical Eq/Eq.refl must be rejected.
        let mut bad_ax = build_canonical_eq_arena(false, false);
        let n_eq = bad_ax.lookup_name_path(&["Eq"]).unwrap();
        let n_rec = bad_ax.intern_name_str(n_eq, "rec");
        let prop = bad_ax.intern_sort(LevelId::ZERO);
        bad_ax.push_decl(Decl::Axiom {
            name: n_rec,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let err = verify_builtins(&bad_ax).expect_err("forged axiom Eq.rec must fail");
        assert_eq!(err.code, ERR_CODE);

        // 4. Orphan forged Eq.rec without Eq must be rejected.
        let mut orphan = GlobalArena::new();
        let n_eq2 = orphan.intern_name_str(NameId::ANONYMOUS, "Eq");
        let n_rec2 = orphan.intern_name_str(n_eq2, "rec");
        let prop2 = orphan.intern_sort(LevelId::ZERO);
        orphan.push_decl(Decl::Axiom {
            name: n_rec2,
            level_params: Box::default(),
            ty: prop2,
            is_unsafe: false,
        });
        let err = verify_builtins(&orphan).expect_err("orphan Eq.rec without Eq must fail");
        assert_eq!(err.code, ERR_CODE);

        // 5. BuiltinsPinWatchlist must detect a delta introducing Eq.rec.
        let mut base = build_canonical_eq_arena(false, false);
        let wl = BuiltinsPinWatchlist::from_arena(&base);
        let base_len = base.decls.len();
        let n_eq3 = base.lookup_name_path(&["Eq"]).unwrap();
        let n_rec3 = base.intern_name_str(n_eq3, "rec");
        let prop3 = base.intern_sort(LevelId::ZERO);
        base.push_decl(Decl::Axiom {
            name: n_rec3,
            level_params: Box::default(),
            ty: prop3,
            is_unsafe: false,
        });
        assert!(wl.delta_touches_builtins(&base, base_len, &[], &[]));
    }

    #[test]
    fn ind104_watched_paths_and_canonical_builtins_partition_is_exhaustive() {
        let canonical: FxHashSet<String> = CANONICAL_BUILTIN_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let watched: Vec<String> = WATCHED_STATIC_PATHS.iter().map(|p| p.join(".")).collect();
        let watched_set: FxHashSet<String> = watched.iter().cloned().collect();
        assert_eq!(
            watched.len(),
            watched_set.len(),
            "WATCHED_STATIC_PATHS must not contain duplicate entries"
        );
        for name in &canonical {
            assert!(
                watched_set.contains(name),
                "CANONICAL_BUILTIN_NAMES entry `{name}` missing from WATCHED_STATIC_PATHS"
            );
        }
        // Every watched path not directly in CANONICAL_BUILTIN_NAMES must be explicitly accounted
        // for as a structural companion (including Decidable/dite/ite, which are companion-only
        // after IND-001 removed compute.rs dite/ite shortcuts).
        let companions: FxHashSet<String> = COMPANION_WATCHED_PATHS
            .iter()
            .map(|p| p.join("."))
            .collect();
        assert_eq!(companions.len(), COMPANION_WATCHED_PATHS.len());
        for c in &companions {
            assert!(
                !canonical.contains(c),
                "path `{c}` listed in both CANONICAL_BUILTIN_NAMES and COMPANION_WATCHED_PATHS"
            );
            assert!(
                watched_set.contains(c),
                "companion path `{c}` missing from WATCHED_STATIC_PATHS"
            );
        }
        for w in &watched_set {
            assert!(
                canonical.contains(w) || companions.contains(w),
                "WATCHED_STATIC_PATHS entry `{w}` is neither canonical nor in COMPANION_WATCHED_PATHS"
            );
        }
        // Every path in WATCHED_STATIC_PATHS must be admitted by `is_watched_leaf_segment`.
        for &path in WATCHED_STATIC_PATHS {
            let leaf = *path.last().expect("non-empty watched path");
            assert!(
                is_watched_leaf_segment(leaf),
                "leaf `{leaf}` from `{}` missing from `is_watched_leaf_segment`",
                path.join(".")
            );
        }
        assert!(!is_watched_leaf_segment("DefinitelyNotABuiltinLeaf"));
    }

    #[test]
    fn issue391_verify_builtins_direct_accepts_canonical_and_rejects_forged_and_unsafe() {
        use flk_kernel::{CheckPolicy, DirectProgramBuilder};

        // 1. Canonical `outParam` + unrelated user axiom in DirectProgram -> Accepted.
        {
            let mut b = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
            let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
            let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
            let sort_u = b.push_sort(l_u).unwrap();
            let b0 = b.push_bvar(0).unwrap();
            let out_ty = b.push_forall(sort_u, sort_u).unwrap();
            let out_val = b.push_lam(sort_u, b0).unwrap();
            let n_out = b.intern_name_str(NameId::ANONYMOUS, "outParam").unwrap();
            b.push_def(
                n_out,
                &[n_u],
                out_ty,
                out_val,
                flk_ir::types::ReducibilityHints::Abbrev,
                DefinitionSafety::Safe,
            );
            let n_user = b.intern_name_str(NameId::ANONYMOUS, "UserProp").unwrap();
            let prop = b.push_sort(LevelId::ZERO).unwrap();
            b.push_axiom(n_user, &[], prop, false);
            let prog = b.finish();
            let report = verify_builtins_direct(&prog).expect("canonical DirectProgram passes");
            assert_eq!(report.verified_count, 1);
            assert_eq!(report.verified_names, vec!["outParam"]);
        }

        // 2. Forged `axiom Nat : Prop` in DirectProgram -> Rejected with BUILTIN_PIN_VIOLATION.
        {
            let mut b = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
            let n_nat = b.intern_name_str(NameId::ANONYMOUS, "Nat").unwrap();
            let prop = b.push_sort(LevelId::ZERO).unwrap();
            b.push_axiom(n_nat, &[], prop, false);
            let prog = b.finish();
            let err = verify_builtins_direct(&prog).expect_err("forged Nat must fail");
            assert_eq!(err.code, "BUILTIN_PIN_VIOLATION");
        }

        // 3. Forged `unsafe axiom Nat : Prop` under OleanLibrary policy -> Rejected (not silently skipped!).
        {
            let mut b = DirectProgramBuilder::with_input_len(4096, CheckPolicy::OleanLibrary);
            let n_nat = b.intern_name_str(NameId::ANONYMOUS, "Nat").unwrap();
            let prop = b.push_sort(LevelId::ZERO).unwrap();
            b.push_axiom(n_nat, &[], prop, true);
            let prog = b.finish();
            let err = verify_builtins_direct(&prog).expect_err("unsafe Nat must fail");
            assert_eq!(err.code, "BUILTIN_PIN_VIOLATION");
        }

        // 4. Forged `outParam` with non-identity body (`fun x => Prop`) -> Rejected.
        {
            let mut b = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
            let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
            let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
            let sort_u = b.push_sort(l_u).unwrap();
            let prop = b.push_sort(LevelId::ZERO).unwrap();
            let out_ty = b.push_forall(sort_u, sort_u).unwrap();
            let bad_val = b.push_lam(sort_u, prop).unwrap();
            let n_out = b.intern_name_str(NameId::ANONYMOUS, "outParam").unwrap();
            b.push_def(
                n_out,
                &[n_u],
                out_ty,
                bad_val,
                flk_ir::types::ReducibilityHints::Abbrev,
                DefinitionSafety::Safe,
            );
            let prog = b.finish();
            let err = verify_builtins_direct(&prog).expect_err("forged outParam must fail");
            assert_eq!(err.code, "BUILTIN_PIN_VIOLATION");
        }
    }
}

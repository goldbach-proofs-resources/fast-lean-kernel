//! Quotient (`Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind`) Validation.
//! OWNER: Role 3 (`inductive-spec`).
//!
//! Strictly aligns with `lean4/src/kernel/quot.cpp` and `docs/audits/INDUCTIVE_DESIGN_SPEC.md` §9:
//! - Enforces exact hierarchical constant names (`Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind`).
//! - Enforces exact universe parameter counts and distinctness (`[u]`, `[u]`, `[u, v]`, `[u]`).
//! - Enforces prerequisite existence and exact signature of `Eq` (and prior `Quot` / `Quot.mk`).
//! - Enforces exact structural types (transparent to `MData`, zero-trust on exported types),
//!   blocking exploits such as `bad/bugs/quot-bad-type.ndjson` (`Quot.{u} : False`).

use rustc_hash::FxHashMap;

use crate::arena::intern::{GlobalArena, InductiveBlockSpan};
use crate::types::{
    ConstructorInfo, Decl, ExprHot, ExprId, ExprTag, InductiveInfo, KernelError, LevelId,
    LevelNode, NameId, NameNode, QuotKind,
};

/// Canonical dotted name for each `QuotKind`.
pub const fn expected_quot_name(kind: QuotKind) -> &'static str {
    match kind {
        QuotKind::Type => "Quot",
        QuotKind::Ctor => "Quot.mk",
        QuotKind::Lift => "Quot.lift",
        QuotKind::Ind => "Quot.ind",
    }
}

/// Canonical hierarchical path segments for each `QuotKind`.
pub const fn expected_quot_path(kind: QuotKind) -> &'static [&'static str] {
    match kind {
        QuotKind::Type => &["Quot"],
        QuotKind::Ctor => &["Quot", "mk"],
        QuotKind::Lift => &["Quot", "lift"],
        QuotKind::Ind => &["Quot", "ind"],
    }
}

/// Exact number of universe parameters required for each `QuotKind`.
pub const fn expected_level_param_count(kind: QuotKind) -> usize {
    match kind {
        QuotKind::Type => 1,
        QuotKind::Ctor => 1,
        QuotKind::Lift => 2,
        QuotKind::Ind => 1,
    }
}

/// Tracks validated Quotient-related declarations in the current environment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QuotEnvState {
    /// Validated `Eq` inductive constant (required before `Quot` / `Quot.lift`).
    pub eq_name: Option<NameId>,
    /// Validated `Quot` (`QuotKind::Type`).
    pub quot_type: Option<NameId>,
    /// Validated `Quot.mk` (`QuotKind::Ctor`).
    pub quot_ctor: Option<NameId>,
    /// Validated `Quot.lift` (`QuotKind::Lift`).
    pub quot_lift: Option<NameId>,
    /// Validated `Quot.ind` (`QuotKind::Ind`).
    pub quot_ind: Option<NameId>,
}

impl QuotEnvState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` iff all 4 Quotient primitives have been validated and registered.
    pub fn is_initialized(&self) -> bool {
        self.quot_type.is_some()
            && self.quot_ctor.is_some()
            && self.quot_lift.is_some()
            && self.quot_ind.is_some()
    }
}

/// Formats an interned `NameId` as a dotted string for diagnostics (cycle-guarded).
pub fn name_to_string(arena: &GlobalArena, name: NameId) -> String {
    let mut parts = Vec::new();
    let mut cur = name;
    let max_steps = arena.names.len().saturating_add(1);
    for _ in 0..max_steps {
        let Some(node) = arena.names.get(cur.0 as usize) else {
            parts.push(format!("<invalid-name:{}>", cur.0));
            break;
        };
        match node {
            NameNode::Anonymous => break,
            NameNode::Str { parent, s } => {
                parts.push(s.to_string());
                cur = *parent;
            }
            NameNode::Num { parent, n } => {
                parts.push(n.to_string());
                cur = *parent;
            }
        }
    }
    if parts.is_empty() {
        return "[anonymous]".to_string();
    }
    parts.reverse();
    parts.join(".")
}

/// Returns `true` iff `name` is an exact `NameNode::Str` chain matching `path` rooted at `Anonymous`.
/// Rejects numeric name components, extra prefixes, invalid IDs, or malformed parent cycles.
pub fn name_matches_str_path(arena: &GlobalArena, name: NameId, path: &[&str]) -> bool {
    let mut cur = name;
    for seg in path.iter().rev() {
        let Some(node) = arena.names.get(cur.0 as usize) else {
            return false;
        };
        match node {
            NameNode::Str { parent, s } if s.as_ref() == *seg => {
                cur = *parent;
            }
            _ => return false,
        }
    }
    matches!(arena.names.get(cur.0 as usize), Some(NameNode::Anonymous))
}

/// Returns `true` iff any declaration (inductive, constructor, or recursor) inside `span`
/// is marked `is_unsafe` (matching `decl::scan_inductive_span_safety`) or `span` is malformed.
fn span_has_unsafe_decl(arena: &GlobalArena, span: InductiveBlockSpan) -> bool {
    let start = span.types_start as usize;
    let end = span.recs_end as usize;
    let Some(slice) = arena.decls.get(start..end) else {
        return true;
    };
    slice.iter().any(|decl| match decl {
        Decl::Inductive(i) => i.is_unsafe,
        Decl::Constructor(c) => c.is_unsafe,
        Decl::Recursor(r) => r.is_unsafe,
        _ => true,
    })
}

/// Extracts the safe `Decl::Constructor` named `ctor_name` from `span`'s constructor range.
fn find_safe_ctor_in_span(
    arena: &GlobalArena,
    span: InductiveBlockSpan,
    ctor_name: NameId,
) -> Option<&ConstructorInfo> {
    let slice = arena
        .decls
        .get(span.ctors_start as usize..span.ctors_end as usize)?;
    for decl in slice {
        if let Decl::Constructor(c) = decl {
            if c.name == ctor_name && !c.is_unsafe {
                return Some(c);
            }
        }
    }
    None
}

/// Locates the safe `Decl::Constructor` for `Eq.refl` belonging to `eq_ind`.
fn find_eq_refl_ctor<'a>(
    arena: &'a GlobalArena,
    eq_ind: &InductiveInfo,
    ctor_name: NameId,
) -> Option<&'a ConstructorInfo> {
    // Pass 1: exact pointer identity against `arena.decls` when the caller passed a direct
    // reference into `arena`, guarding against any unsafe decl inside the block.
    for &span in &arena.inductive_blocks {
        if span.types_end.saturating_sub(span.types_start) != 1 {
            continue;
        }
        let Some(Decl::Inductive(ind)) = arena.decls.get(span.types_start as usize) else {
            continue;
        };
        if std::ptr::eq(ind, eq_ind) {
            if span_has_unsafe_decl(arena, span) {
                return None;
            }
            return find_safe_ctor_in_span(arena, span, ctor_name);
        }
    }

    // Pass 2: for cloned `InductiveInfo` (e.g. `decl.rs` scratch buffers), skip EVERY block
    // containing any unsafe inductive/constructor/recursor (so an earlier skipped unsafe block
    // in `OleanLibrary` mode can never shadow a later safe `Eq` block), and require uniqueness
    // among safe `Eq` blocks so duplicate safe blocks cannot race or cross-shadow.
    if !arena.inductive_blocks.is_empty() {
        let mut matched_span: Option<InductiveBlockSpan> = None;
        for &span in &arena.inductive_blocks {
            if span.types_end.saturating_sub(span.types_start) != 1 {
                continue;
            }
            if span_has_unsafe_decl(arena, span) {
                continue;
            }
            let Some(Decl::Inductive(ind)) = arena.decls.get(span.types_start as usize) else {
                continue;
            };
            if ind.name == eq_ind.name {
                if matched_span.is_some() {
                    // Ambiguous duplicate safe `Eq` blocks in arena.
                    return None;
                }
                if ind.ty == eq_ind.ty
                    && !ind.is_unsafe
                    && ind.num_nested == 0
                    && ind.level_params == eq_ind.level_params
                    && ind.ctors == eq_ind.ctors
                {
                    matched_span = Some(span);
                } else {
                    return None;
                }
            }
        }
        return matched_span.and_then(|span| find_safe_ctor_in_span(arena, span, ctor_name));
    }

    // Fallback for standalone unit tests that push `Decl::Constructor` without `push_inductive_block`.
    if let Some(&did) = arena.decl_by_name.get(&ctor_name) {
        if let Some(Decl::Constructor(c)) = arena.decls.get(did.0 as usize) {
            if c.name == ctor_name && !c.is_unsafe {
                return Some(c);
            }
        }
    }
    None
}

/// Validates that `eq_ind` is the authentic Lean 4 `Eq` inductive type required by `Quot`:
/// - Name is exactly `Eq`, `!is_unsafe`, `num_nested == 0`
/// - `level_params = [u]` (1 universe param)
/// - `num_params == 2`, `num_indices == 1`
/// - Type is structurally `∀ (α : Sort u) (a : #0) (b : #1), Sort 0` (transparent to `MData`)
/// - Exactly 1 safe constructor `Eq.refl` with `level_params == eq_ind.level_params`,
///   `num_params == 2`, `num_fields == 0`, and type structurally
///   `∀ (α : Sort u) (a : #0), Eq.{u} #1 #0 #0` (transparent to `MData`).
pub fn validate_eq_prereq(arena: &GlobalArena, eq_ind: &InductiveInfo) -> Result<(), KernelError> {
    if !name_matches_str_path(arena, eq_ind.name, &["Eq"]) {
        return Err(KernelError::new(
            "QUOT_BAD_EQ_PREREQ",
            format!("expected Eq declaration, got {}", name_to_string(arena, eq_ind.name)),
        ));
    }
    if eq_ind.is_unsafe || eq_ind.num_nested != 0 {
        return Err(KernelError::new(
            "QUOT_BAD_EQ_PREREQ",
            format!(
                "Eq must be safe and non-nested, got is_unsafe={}, num_nested={}",
                eq_ind.is_unsafe, eq_ind.num_nested
            ),
        ));
    }
    if eq_ind.level_params.len() != 1 {
        return Err(KernelError::new(
            "QUOT_BAD_EQ_PREREQ",
            format!("Eq must have exactly 1 universe parameter, got {}", eq_ind.level_params.len()),
        ));
    }
    if eq_ind.num_params != 2 || eq_ind.num_indices != 1 {
        return Err(KernelError::new(
            "QUOT_BAD_EQ_PREREQ",
            format!(
                "Eq must have num_params=2, num_indices=1, got num_params={}, num_indices={}",
                eq_ind.num_params, eq_ind.num_indices
            ),
        ));
    }
    let u = eq_ind.level_params[0];
    // Expected: ∀ (α : Sort u), ∀ (a : #0), ∀ (b : #1), Sort 0
    let (dom_alpha, rest1) = expect_forall(arena, eq_ind.ty, "Eq α binder")?;
    expect_sort_param(arena, dom_alpha, u, "Eq α : Sort u")?;
    let (dom_a, rest2) = expect_forall(arena, rest1, "Eq a binder")?;
    expect_bvar(arena, dom_a, 0, "Eq a : #0")?;
    let (dom_b, body) = expect_forall(arena, rest2, "Eq b binder")?;
    expect_bvar(arena, dom_b, 1, "Eq b : #1")?;
    expect_sort_zero(arena, body, "Eq result : Sort 0")?;

    // Strict constructor check: `Eq` MUST have exactly one safe constructor `Eq.refl`.
    if eq_ind.ctors.len() != 1 {
        return Err(KernelError::new(
            "QUOT_BAD_EQ_PREREQ",
            format!(
                "Eq must have exactly 1 constructor (Eq.refl), got {}",
                eq_ind.ctors.len()
            ),
        ));
    }
    let ctor_name = eq_ind.ctors[0];
    if !name_matches_str_path(arena, ctor_name, &["Eq", "refl"]) {
        return Err(KernelError::new(
            "QUOT_BAD_EQ_PREREQ",
            format!(
                "Eq constructor must be Eq.refl, got {}",
                name_to_string(arena, ctor_name)
            ),
        ));
    }
    let Some(ctor) = find_eq_refl_ctor(arena, eq_ind, ctor_name) else {
        return Err(KernelError::new(
            "QUOT_BAD_EQ_PREREQ",
            "Eq.refl constructor declaration missing from arena",
        ));
    };
    if ctor.is_unsafe
        || ctor.indep_ind != eq_ind.name
        || ctor.level_params.as_ref() != eq_ind.level_params.as_ref()
        || ctor.num_params != 2
        || ctor.num_fields != 0
        || ctor.cidx != 0
    {
        return Err(KernelError::new(
            "QUOT_BAD_EQ_PREREQ",
            format!(
                "Eq.refl metadata mismatch: is_unsafe={}, num_params={}, num_fields={}, cidx={}, level_params={}",
                ctor.is_unsafe,
                ctor.num_params,
                ctor.num_fields,
                ctor.cidx,
                ctor.level_params.len()
            ),
        ));
    }
    // Expected `Eq.refl`: ∀ (α : Sort u) (a : #0), Eq.{u} #1 #0 #0 (MData-transparent)
    let (refl_alpha, refl_rest) = expect_forall(arena, ctor.ty, "Eq.refl α binder")?;
    expect_sort_param(arena, refl_alpha, u, "Eq.refl α : Sort u")?;
    let (refl_a, refl_body) = expect_forall(arena, refl_rest, "Eq.refl a binder")?;
    expect_bvar(arena, refl_a, 0, "Eq.refl a : #0")?;
    let (eq_alpha_a, rhs_arg) = expect_app(arena, refl_body, "Eq.refl result Eq α a a (rhs)")?;
    expect_bvar(arena, rhs_arg, 0, "Eq.refl rhs a (#0)")?;
    let (eq_alpha, lhs_arg) = expect_app(arena, eq_alpha_a, "Eq.refl result Eq α a (lhs)")?;
    expect_bvar(arena, lhs_arg, 0, "Eq.refl lhs a (#0)")?;
    let (eq_const, alpha_arg) = expect_app(arena, eq_alpha, "Eq.refl result Eq α")?;
    expect_bvar(arena, alpha_arg, 1, "Eq.refl α (#1)")?;
    expect_const_with_param_level(arena, eq_const, &["Eq"], u, "Eq.refl head Eq.{u}")?;

    Ok(())
}

/// Validates a `Decl::Quot` against exact Lean 4 Quotient rules AND environment prerequisites,
/// registering it in `state` on success.
pub fn validate_quot_decl(
    arena: &GlobalArena,
    name: NameId,
    level_params: &[NameId],
    ty: ExprId,
    kind: QuotKind,
    state: &mut QuotEnvState,
) -> Result<(), KernelError> {
    // 1. Check duplicate declaration of this QuotKind.
    let slot = match kind {
        QuotKind::Type => &state.quot_type,
        QuotKind::Ctor => &state.quot_ctor,
        QuotKind::Lift => &state.quot_lift,
        QuotKind::Ind => &state.quot_ind,
    };
    if slot.is_some() {
        return Err(KernelError::new(
            "QUOT_DUPLICATE",
            format!("duplicate Quotient declaration for {}", expected_quot_name(kind)),
        ));
    }

    // 2. Check prerequisites in environment (`lean4/src/kernel/quot.cpp`).
    match kind {
        QuotKind::Type => {
            if state.eq_name.is_none() {
                return Err(KernelError::new(
                    "QUOT_MISSING_EQ",
                    "Eq must be declared before Quot",
                ));
            }
        }
        QuotKind::Ctor => {
            if state.quot_type.is_none() {
                return Err(KernelError::new(
                    "QUOT_MISSING_TYPE",
                    "Quot must be declared before Quot.mk",
                ));
            }
        }
        QuotKind::Lift => {
            if state.eq_name.is_none() || state.quot_type.is_none() {
                return Err(KernelError::new(
                    "QUOT_MISSING_PREREQ",
                    "Eq and Quot must be declared before Quot.lift",
                ));
            }
        }
        QuotKind::Ind => {
            if state.quot_type.is_none() || state.quot_ctor.is_none() {
                return Err(KernelError::new(
                    "QUOT_MISSING_PREREQ",
                    "Quot and Quot.mk must be declared before Quot.ind",
                ));
            }
        }
    }

    // 3. Validate canonical name, level params, and exact structural type.
    check_quot_signature(arena, name, level_params, ty, kind)?;

    // 4. Register validated constant in state.
    match kind {
        QuotKind::Type => state.quot_type = Some(name),
        QuotKind::Ctor => state.quot_ctor = Some(name),
        QuotKind::Lift => state.quot_lift = Some(name),
        QuotKind::Ind => state.quot_ind = Some(name),
    }
    Ok(())
}

/// Stateless structural check of a `Decl::Quot`'s name, universe parameters, and type signature.
///
/// Exact expected signatures (de Bruijn indices verified against `good/init-prelude.ndjson`
/// and `good/tutorial/126..131`):
/// - `Quot.{u}`:
///   `∀ (α : Sort u) (r : ∀ (_ : #0) (_ : #1), Sort 0), Sort u`
/// - `Quot.mk.{u}`:
///   `∀ (α : Sort u) (r : ∀ (_ : #0) (_ : #1), Sort 0) (a : #1), Quot.{u} #2 #1`
/// - `Quot.lift.{u, v}`:
///   `∀ (α : Sort u) (r : ∀ (_ : #0) (_ : #1), Sort 0) (β : Sort v) (f : ∀ (_ : #2), #1)
///      (h : ∀ (a : #3) (b : #4) (_ : (#4 #1) #0), Eq.{v} #4 (#3 #2) (#3 #1))
///      (q : Quot.{u} #4 #3), #3`
/// - `Quot.ind.{u}`:
///   `∀ (α : Sort u) (r : ∀ (_ : #0) (_ : #1), Sort 0) (β : ∀ (_ : Quot.{u} #1 #0), Sort 0)
///      (mk : ∀ (a : #2), #1 (Quot.mk.{u} #3 #2 #0))
///      (q : Quot.{u} #3 #2), #2 #0`
pub fn check_quot_signature(
    arena: &GlobalArena,
    name: NameId,
    level_params: &[NameId],
    ty: ExprId,
    kind: QuotKind,
) -> Result<(), KernelError> {
    // 1. Exact constant name check.
    let exp_path = expected_quot_path(kind);
    if !name_matches_str_path(arena, name, exp_path) {
        return Err(KernelError::new(
            "QUOT_BAD_NAME",
            format!(
                "QuotKind::{kind:?} requires name '{}', got '{}'",
                expected_quot_name(kind),
                name_to_string(arena, name)
            ),
        ));
    }

    // 2. Exact universe parameter count and distinctness check.
    let exp_lp = expected_level_param_count(kind);
    if level_params.len() != exp_lp {
        return Err(KernelError::new(
            "QUOT_BAD_LEVEL_PARAMS",
            format!(
                "{} requires {} universe parameter(s), got {}",
                expected_quot_name(kind),
                exp_lp,
                level_params.len()
            ),
        ));
    }
    if level_params.len() == 2 && level_params[0] == level_params[1] {
        return Err(KernelError::new(
            "QUOT_DUP_LEVEL_PARAM",
            format!(
                "{} has duplicate universe parameter '{}'",
                expected_quot_name(kind),
                name_to_string(arena, level_params[0])
            ),
        ));
    }

    // 3. Common prefix: ∀ (α : Sort u) (r : α → α → Prop) ...
    let u = level_params[0];
    let (dom_alpha, rest_after_alpha) = expect_forall(arena, ty, "α : Sort u")?;
    expect_sort_param(arena, dom_alpha, u, "α domain must be Sort u")?;

    let (dom_r, rest_after_r) = expect_forall(arena, rest_after_alpha, "r : α → α → Prop")?;
    expect_rel_type(arena, dom_r, 0, "r : α → α → Prop")?;

    match kind {
        QuotKind::Type => {
            expect_sort_param(arena, rest_after_r, u, "Quot result must be Sort u")?;
        }
        QuotKind::Ctor => {
            // ∀ (a : #1), Quot.{u} #2 #1
            let (dom_a, body) = expect_forall(arena, rest_after_r, "Quot.mk a binder")?;
            expect_bvar(arena, dom_a, 1, "Quot.mk a : α (#1)")?;
            expect_quot_app(arena, body, u, 2, 1, "Quot.mk result Quot.{u} #2 #1")?;
        }
        QuotKind::Lift => {
            let v = level_params[1];
            // Depth 2: (β : Sort v)
            let (dom_beta, r3) = expect_forall(arena, rest_after_r, "Quot.lift β binder")?;
            expect_sort_param(arena, dom_beta, v, "Quot.lift β : Sort v")?;

            // Depth 3: (f : ∀ (_ : #2), #1)
            let (dom_f, r4) = expect_forall(arena, r3, "Quot.lift f binder")?;
            let (f_dom, f_body) = expect_forall(arena, dom_f, "Quot.lift f arrow")?;
            expect_bvar(arena, f_dom, 2, "Quot.lift f domain α (#2)")?;
            expect_bvar(arena, f_body, 1, "Quot.lift f codomain β (#1)")?;

            // Depth 4: (h : ∀ (a : #3) (b : #4) (_ : (#4 #1) #0), Eq.{v} #4 (#3 #2) (#3 #1))
            let (dom_h, r5) = expect_forall(arena, r4, "Quot.lift h binder")?;
            let (ha_dom, h1) = expect_forall(arena, dom_h, "Quot.lift h.a")?;
            expect_bvar(arena, ha_dom, 3, "Quot.lift h.a : α (#3)")?;
            let (hb_dom, h2) = expect_forall(arena, h1, "Quot.lift h.b")?;
            expect_bvar(arena, hb_dom, 4, "Quot.lift h.b : α (#4)")?;
            let (hr_dom, h_body) = expect_forall(arena, h2, "Quot.lift h.rab")?;
            // hr_dom = ((r #1) #0) where r = #4
            let (r_a, b_arg) = expect_app(arena, hr_dom, "Quot.lift r a b")?;
            expect_bvar(arena, b_arg, 0, "Quot.lift r a b [b=#0]")?;
            let (r_head, a_arg) = expect_app(arena, r_a, "Quot.lift r a")?;
            expect_bvar(arena, r_head, 4, "Quot.lift r a [r=#4]")?;
            expect_bvar(arena, a_arg, 1, "Quot.lift r a [a=#1]")?;

            // h_body = (((Eq.{v} #4) (#3 #2)) (#3 #1))
            let (eq_beta_fa, fb) = expect_app(arena, h_body, "Quot.lift Eq ... (f b)")?;
            let (eq_beta, fa) = expect_app(arena, eq_beta_fa, "Quot.lift Eq β (f a)")?;
            let (eq_const, beta_arg) = expect_app(arena, eq_beta, "Quot.lift Eq β")?;
            expect_const_with_param_level(arena, eq_const, &["Eq"], v, "Quot.lift Eq.{v}")?;
            expect_bvar(arena, beta_arg, 4, "Quot.lift Eq β (#4)")?;

            let (f1, a_in_fa) = expect_app(arena, fa, "Quot.lift f a")?;
            expect_bvar(arena, f1, 3, "Quot.lift f in (f a) (#3)")?;
            expect_bvar(arena, a_in_fa, 2, "Quot.lift a in (f a) (#2)")?;

            let (f2, b_in_fb) = expect_app(arena, fb, "Quot.lift f b")?;
            expect_bvar(arena, f2, 3, "Quot.lift f in (f b) (#3)")?;
            expect_bvar(arena, b_in_fb, 1, "Quot.lift b in (f b) (#1)")?;

            // Depth 5: (q : Quot.{u} #4 #3) -> #3
            let (dom_q, body) = expect_forall(arena, r5, "Quot.lift q binder")?;
            expect_quot_app(arena, dom_q, u, 4, 3, "Quot.lift q : Quot.{u} #4 #3")?;
            expect_bvar(arena, body, 3, "Quot.lift result β (#3)")?;
        }
        QuotKind::Ind => {
            // Depth 2: (β : ∀ (_ : Quot.{u} #1 #0), Sort 0)
            let (dom_beta, r3) = expect_forall(arena, rest_after_r, "Quot.ind β binder")?;
            let (beta_dom, beta_body) = expect_forall(arena, dom_beta, "Quot.ind β arrow")?;
            expect_quot_app(arena, beta_dom, u, 1, 0, "Quot.ind β domain Quot.{u} #1 #0")?;
            expect_sort_zero(arena, beta_body, "Quot.ind β codomain Sort 0 (Prop)")?;

            // Depth 3: (mk : ∀ (a : #2), #1 (Quot.mk.{u} #3 #2 #0))
            let (dom_mk, r4) = expect_forall(arena, r3, "Quot.ind mk binder")?;
            let (mk_a_dom, mk_body) = expect_forall(arena, dom_mk, "Quot.ind mk.a")?;
            expect_bvar(arena, mk_a_dom, 2, "Quot.ind mk.a : α (#2)")?;
            let (beta_head, qmk_app) = expect_app(arena, mk_body, "Quot.ind β (Quot.mk ...)")?;
            expect_bvar(arena, beta_head, 1, "Quot.ind β head (#1)")?;
            expect_quot_mk_app(arena, qmk_app, u, 3, 2, 0, "Quot.ind Quot.mk.{u} #3 #2 #0")?;

            // Depth 4: (q : Quot.{u} #3 #2) -> (#2 #0)
            let (dom_q, body) = expect_forall(arena, r4, "Quot.ind q binder")?;
            expect_quot_app(arena, dom_q, u, 3, 2, "Quot.ind q : Quot.{u} #3 #2")?;
            let (res_beta, res_q) = expect_app(arena, body, "Quot.ind result β q")?;
            expect_bvar(arena, res_beta, 2, "Quot.ind result β (#2)")?;
            expect_bvar(arena, res_q, 0, "Quot.ind result q (#0)")?;
        }
    }

    Ok(())
}

// ============================================================================
// Internal structural matchers (bounds-checked, MData-transparent, zero-panic)
// ============================================================================

fn strip_mdata(arena: &GlobalArena, mut e: ExprId) -> Result<&ExprHot, KernelError> {
    let limit = arena.expr_hot.len().saturating_add(1);
    for _ in 0..limit {
        let Some(node) = arena.expr_hot.get(e.0 as usize) else {
            return Err(KernelError::new(
                "QUOT_INVALID_EXPR",
                format!("ExprId({}) out of bounds", e.0),
            ));
        };
        if node.tag == ExprTag::MData {
            e = ExprId(node.a);
        } else {
            return Ok(node);
        }
    }
    Err(KernelError::new("QUOT_INVALID_EXPR", "cyclic MData chain"))
}

fn expect_forall(arena: &GlobalArena, e: ExprId, ctx: &str) -> Result<(ExprId, ExprId), KernelError> {
    let node = strip_mdata(arena, e)?;
    if node.tag != ExprTag::ForallE {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected ForallE at {ctx}, got {:?}", node.tag),
        ));
    }
    Ok((ExprId(node.a), ExprId(node.b)))
}

fn expect_app(arena: &GlobalArena, e: ExprId, ctx: &str) -> Result<(ExprId, ExprId), KernelError> {
    let node = strip_mdata(arena, e)?;
    if node.tag != ExprTag::App {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected App at {ctx}, got {:?}", node.tag),
        ));
    }
    Ok((ExprId(node.a), ExprId(node.b)))
}

fn expect_bvar(arena: &GlobalArena, e: ExprId, expected_idx: u32, ctx: &str) -> Result<(), KernelError> {
    let node = strip_mdata(arena, e)?;
    if node.tag != ExprTag::BVar || node.a != expected_idx {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected BVar(#{expected_idx}) at {ctx}, got {:?}(a={})", node.tag, node.a),
        ));
    }
    Ok(())
}

fn expect_sort_param(arena: &GlobalArena, e: ExprId, expected_param: NameId, ctx: &str) -> Result<(), KernelError> {
    let node = strip_mdata(arena, e)?;
    if node.tag != ExprTag::Sort {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected Sort at {ctx}, got {:?}", node.tag),
        ));
    }
    let l = LevelId(node.a);
    match arena.levels.get(l.0 as usize) {
        Some(LevelNode::Param(p)) if *p == expected_param => Ok(()),
        other => Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected Sort(Param({})) at {ctx}, got {other:?}", name_to_string(arena, expected_param)),
        )),
    }
}

fn expect_sort_zero(arena: &GlobalArena, e: ExprId, ctx: &str) -> Result<(), KernelError> {
    let node = strip_mdata(arena, e)?;
    if node.tag != ExprTag::Sort {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected Sort(0) at {ctx}, got {:?}", node.tag),
        ));
    }
    if !is_level_zero_strict(arena, LevelId(node.a)) {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected Sort(0) at {ctx}, got LevelId({})", node.a),
        ));
    }
    Ok(())
}

/// Iterative, DAG-memoized, cycle-rejecting zero-level check
/// (handles `Zero`, `Max(0, 0)`, `IMax(_, 0)`).
fn is_level_zero_strict(arena: &GlobalArena, root: LevelId) -> bool {
    if root == LevelId::ZERO {
        return true;
    }
    // `state`: `false` = active DFS ancestor (cycle if revisited), `true` = verified zero.
    let mut state: FxHashMap<LevelId, bool> = FxHashMap::default();
    let mut stack: Vec<(LevelId, bool)> = vec![(root, false)];
    let mut steps = 0usize;
    let max_steps = arena.levels.len().saturating_mul(2).saturating_add(4);
    while let Some((l, exit)) = stack.pop() {
        if exit {
            state.insert(l, true);
            continue;
        }
        if let Some(&done) = state.get(&l) {
            if done {
                continue;
            }
            return false;
        }
        steps += 1;
        if steps > max_steps {
            return false;
        }
        state.insert(l, false);
        match arena.levels.get(l.0 as usize) {
            Some(LevelNode::Zero) => {
                state.insert(l, true);
            }
            Some(LevelNode::Max(a, b)) => {
                stack.push((l, true));
                stack.push((*a, false));
                if *a != *b {
                    stack.push((*b, false));
                }
            }
            Some(LevelNode::IMax(_, b)) => {
                stack.push((l, true));
                stack.push((*b, false));
            }
            Some(LevelNode::Succ(_)) | Some(LevelNode::Param(_)) | None => return false,
        }
    }
    true
}

fn expect_const_with_param_level(
    arena: &GlobalArena,
    e: ExprId,
    expected_path: &[&str],
    expected_param: NameId,
    ctx: &str,
) -> Result<(), KernelError> {
    let node = strip_mdata(arena, e)?;
    if node.tag != ExprTag::Const {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected Const at {ctx}, got {:?}", node.tag),
        ));
    }
    let cname = NameId(node.a);
    if !name_matches_str_path(arena, cname, expected_path) {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected Const {:?} at {ctx}, got {}", expected_path, name_to_string(arena, cname)),
        ));
    }
    if node.c != 1 {
        return Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected 1 universe arg on Const at {ctx}, got {}", node.c),
        ));
    }
    let start = node.b as usize;
    let Some(&lvl) = arena.cold_levels.get(start) else {
        return Err(KernelError::new(
            "QUOT_INVALID_EXPR",
            format!("cold_levels slice out of bounds at {ctx}"),
        ));
    };
    match arena.levels.get(lvl.0 as usize) {
        Some(LevelNode::Param(p)) if *p == expected_param => Ok(()),
        other => Err(KernelError::new(
            "QUOT_BAD_TYPE",
            format!("expected universe param {} at {ctx}, got {other:?}", name_to_string(arena, expected_param)),
        )),
    }
}

/// Checks `∀ (_ : #alpha_bvar) (_ : #(alpha_bvar + 1)), Sort 0`.
fn expect_rel_type(arena: &GlobalArena, e: ExprId, alpha_bvar: u32, ctx: &str) -> Result<(), KernelError> {
    let (dom1, rest) = expect_forall(arena, e, ctx)?;
    expect_bvar(arena, dom1, alpha_bvar, ctx)?;
    let (dom2, body) = expect_forall(arena, rest, ctx)?;
    expect_bvar(arena, dom2, alpha_bvar + 1, ctx)?;
    expect_sort_zero(arena, body, ctx)?;
    Ok(())
}

/// Checks `((Quot.{u} #alpha_idx) #r_idx)`.
fn expect_quot_app(
    arena: &GlobalArena,
    e: ExprId,
    u: NameId,
    alpha_idx: u32,
    r_idx: u32,
    ctx: &str,
) -> Result<(), KernelError> {
    let (q_alpha, r_arg) = expect_app(arena, e, ctx)?;
    expect_bvar(arena, r_arg, r_idx, ctx)?;
    let (q_const, alpha_arg) = expect_app(arena, q_alpha, ctx)?;
    expect_bvar(arena, alpha_arg, alpha_idx, ctx)?;
    expect_const_with_param_level(arena, q_const, &["Quot"], u, ctx)?;
    Ok(())
}

/// Checks `(((Quot.mk.{u} #alpha_idx) #r_idx) #a_idx)`.
fn expect_quot_mk_app(
    arena: &GlobalArena,
    e: ExprId,
    u: NameId,
    alpha_idx: u32,
    r_idx: u32,
    a_idx: u32,
    ctx: &str,
) -> Result<(), KernelError> {
    let (qmk_ar, a_arg) = expect_app(arena, e, ctx)?;
    expect_bvar(arena, a_arg, a_idx, ctx)?;
    let (qmk_a, r_arg) = expect_app(arena, qmk_ar, ctx)?;
    expect_bvar(arena, r_arg, r_idx, ctx)?;
    let (qmk_const, alpha_arg) = expect_app(arena, qmk_a, ctx)?;
    expect_bvar(arena, alpha_arg, alpha_idx, ctx)?;
    expect_const_with_param_level(arena, qmk_const, &["Quot", "mk"], u, ctx)?;
    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BinderInfo, ColdBinder};

    struct TestBuilder {
        arena: GlobalArena,
    }

    impl TestBuilder {
        fn new() -> Self {
            Self { arena: GlobalArena::new() }
        }

        fn name(&mut self, path: &[&str]) -> NameId {
            let mut cur = NameId::ANONYMOUS;
            for &seg in path {
                let id = NameId(self.arena.names.len() as u32);
                self.arena.names.push(NameNode::Str {
                    parent: cur,
                    s: seg.into(),
                });
                cur = id;
            }
            cur
        }

        fn level_param(&mut self, n: NameId) -> LevelId {
            let id = LevelId(self.arena.levels.len() as u32);
            self.arena.levels.push(LevelNode::Param(n));
            id
        }

        fn push_expr(&mut self, tag: ExprTag, a: u32, b: u32, c: u32) -> ExprId {
            let id = ExprId(self.arena.expr_hot.len() as u32);
            self.arena.expr_hot.push(ExprHot {
                tag,
                flags: 0,
                loose_bvar_range: 0,
                a,
                b,
                c,
            });
            id
        }

        fn bvar(&mut self, idx: u32) -> ExprId {
            self.push_expr(ExprTag::BVar, idx, 0, 0)
        }

        fn sort(&mut self, l: LevelId) -> ExprId {
            self.push_expr(ExprTag::Sort, l.0, 0, 0)
        }

        fn cnst(&mut self, n: NameId, ls: &[LevelId]) -> ExprId {
            let start = self.arena.cold_levels.len() as u32;
            self.arena.cold_levels.extend_from_slice(ls);
            self.push_expr(ExprTag::Const, n.0, start, ls.len() as u32)
        }

        fn app(&mut self, f: ExprId, a: ExprId) -> ExprId {
            self.push_expr(ExprTag::App, f.0, a.0, 0)
        }

        fn forall(&mut self, dom: ExprId, body: ExprId) -> ExprId {
            let cidx = self.arena.cold_binders.len() as u32;
            self.arena.cold_binders.push(ColdBinder {
                name: NameId::ANONYMOUS,
                info: BinderInfo::Default,
            });
            self.push_expr(ExprTag::ForallE, dom.0, body.0, cidx)
        }

        fn mdata(&mut self, inner: ExprId) -> ExprId {
            self.push_expr(ExprTag::MData, inner.0, 0, 0)
        }

        fn build_eq_ind(&mut self) -> (NameId, InductiveInfo) {
            let eq_n = self.name(&["Eq"]);
            let refl_n = self.name(&["Eq", "refl"]);
            let u_n = self.name(&["u"]);
            let u_l = self.level_param(u_n);
            let sort_u = self.sort(u_l);
            let sort_0 = self.sort(LevelId::ZERO);
            let b0 = self.bvar(0);
            let b1 = self.bvar(1);
            let t3 = self.forall(b1, sort_0);
            let t2 = self.forall(b0, t3);
            let ty = self.forall(sort_u, t2);
            let eq_c = self.cnst(eq_n, &[u_l]);
            let eq_a = self.app(eq_c, b1);
            let eq_aa = self.app(eq_a, b0);
            let eq_aaa = self.app(eq_aa, b0);
            let refl_inner = self.forall(b0, eq_aaa);
            let refl_ty = self.forall(sort_u, refl_inner);
            let info = InductiveInfo {
                name: eq_n,
                level_params: Box::new([u_n]),
                ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([eq_n]),
                ctors: Box::new([refl_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            };
            let ctor = ConstructorInfo {
                name: refl_n,
                level_params: Box::new([u_n]),
                ty: refl_ty,
                indep_ind: eq_n,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            };
            self.arena.push_decl(Decl::Inductive(info.clone()));
            self.arena.push_decl(Decl::Constructor(ctor));
            (eq_n, info)
        }

        fn build_rel_ty(&mut self) -> ExprId {
            let sort_0 = self.sort(LevelId::ZERO);
            let b0 = self.bvar(0);
            let b1 = self.bvar(1);
            let inner = self.forall(b1, sort_0);
            self.forall(b0, inner)
        }

        fn build_quot_type(&mut self, u_l: LevelId) -> ExprId {
            let sort_u = self.sort(u_l);
            let rel = self.build_rel_ty();
            let r_pi = self.forall(rel, sort_u);
            self.forall(sort_u, r_pi)
        }

        fn build_quot_mk(&mut self, quot_n: NameId, u_l: LevelId) -> ExprId {
            let sort_u = self.sort(u_l);
            let rel = self.build_rel_ty();
            let q = self.cnst(quot_n, &[u_l]);
            let b2 = self.bvar(2);
            let b1 = self.bvar(1);
            let q_a = self.app(q, b2);
            let q_ar = self.app(q_a, b1);
            let a_pi = self.forall(b1, q_ar);
            let r_pi = self.forall(rel, a_pi);
            self.forall(sort_u, r_pi)
        }

        fn build_quot_lift(&mut self, eq_n: NameId, quot_n: NameId, u_l: LevelId, v_l: LevelId) -> ExprId {
            let sort_u = self.sort(u_l);
            let sort_v = self.sort(v_l);
            let rel = self.build_rel_ty();

            // f : ∀ (_ : #2), #1
            let b2 = self.bvar(2);
            let b1 = self.bvar(1);
            let f_ty = self.forall(b2, b1);

            // h : ∀ (a : #3) (b : #4) (_ : (#4 #1) #0), Eq.{v} #4 (#3 #2) (#3 #1)
            let b0 = self.bvar(0);
            let b3 = self.bvar(3);
            let b4 = self.bvar(4);
            let r_a = self.app(b4, b1);
            let r_ab = self.app(r_a, b0);
            let eq_c = self.cnst(eq_n, &[v_l]);
            let eq_beta = self.app(eq_c, b4);
            let fa = self.app(b3, b2);
            let fb = self.app(b3, b1);
            let eq_beta_fa = self.app(eq_beta, fa);
            let eq_full = self.app(eq_beta_fa, fb);
            let h3 = self.forall(r_ab, eq_full);
            let h2 = self.forall(b4, h3);
            let h_ty = self.forall(b3, h2);

            // q : Quot.{u} #4 #3 -> #3
            let q_c = self.cnst(quot_n, &[u_l]);
            let q_a = self.app(q_c, b4);
            let q_ar = self.app(q_a, b3);
            let q_pi = self.forall(q_ar, b3);

            let h_pi = self.forall(h_ty, q_pi);
            let f_pi = self.forall(f_ty, h_pi);
            let beta_pi = self.forall(sort_v, f_pi);
            let r_pi = self.forall(rel, beta_pi);
            self.forall(sort_u, r_pi)
        }

        fn build_quot_ind(&mut self, quot_n: NameId, qmk_n: NameId, u_l: LevelId) -> ExprId {
            let sort_u = self.sort(u_l);
            let sort_0 = self.sort(LevelId::ZERO);
            let rel = self.build_rel_ty();
            let b0 = self.bvar(0);
            let b1 = self.bvar(1);
            let b2 = self.bvar(2);
            let b3 = self.bvar(3);

            // β : ∀ (_ : Quot.{u} #1 #0), Sort 0
            let q_c = self.cnst(quot_n, &[u_l]);
            let q_1 = self.app(q_c, b1);
            let q_10 = self.app(q_1, b0);
            let beta_ty = self.forall(q_10, sort_0);

            // mk : ∀ (a : #2), #1 (Quot.mk.{u} #3 #2 #0)
            let qmk_c = self.cnst(qmk_n, &[u_l]);
            let qmk_3 = self.app(qmk_c, b3);
            let qmk_32 = self.app(qmk_3, b2);
            let qmk_app = self.app(qmk_32, b0);
            let beta_qmk = self.app(b1, qmk_app);
            let mk_ty = self.forall(b2, beta_qmk);

            // q : Quot.{u} #3 #2 -> #2 #0
            let q_3 = self.app(q_c, b3);
            let q_32 = self.app(q_3, b2);
            let res = self.app(b2, b0);
            let q_pi = self.forall(q_32, res);

            let mk_pi = self.forall(mk_ty, q_pi);
            let beta_pi = self.forall(beta_ty, mk_pi);
            let r_pi = self.forall(rel, beta_pi);
            self.forall(sort_u, r_pi)
        }
    }

    #[test]
    fn valid_full_quot_suite_and_mdata() {
        let mut tb = TestBuilder::new();
        let (eq_n, eq_info) = tb.build_eq_ind();
        validate_eq_prereq(&tb.arena, &eq_info).expect("valid Eq must pass");

        let mut state = QuotEnvState::new();
        state.eq_name = Some(eq_n);

        let u_n = tb.name(&["u"]);
        let v_n = tb.name(&["v"]);
        let u_l = tb.level_param(u_n);
        let v_l = tb.level_param(v_n);
        let quot_n = tb.name(&["Quot"]);
        let qmk_n = tb.name(&["Quot", "mk"]);
        let qlift_n = tb.name(&["Quot", "lift"]);
        let qind_n = tb.name(&["Quot", "ind"]);

        let quot_ty = tb.build_quot_type(u_l);
        let quot_ty_wrapped = tb.mdata(quot_ty);
        validate_quot_decl(&tb.arena, quot_n, &[u_n], quot_ty_wrapped, QuotKind::Type, &mut state)
            .expect("Quot must pass (including MData)");

        let qmk_ty = tb.build_quot_mk(quot_n, u_l);
        validate_quot_decl(&tb.arena, qmk_n, &[u_n], qmk_ty, QuotKind::Ctor, &mut state)
            .expect("Quot.mk must pass");

        let qlift_ty = tb.build_quot_lift(eq_n, quot_n, u_l, v_l);
        validate_quot_decl(&tb.arena, qlift_n, &[u_n, v_n], qlift_ty, QuotKind::Lift, &mut state)
            .expect("Quot.lift must pass");

        let qind_ty = tb.build_quot_ind(quot_n, qmk_n, u_l);
        validate_quot_decl(&tb.arena, qind_n, &[u_n], qind_ty, QuotKind::Ind, &mut state)
            .expect("Quot.ind must pass");

        assert!(state.is_initialized());
    }

    #[test]
    fn reject_quot_bad_type_false_exploit() {
        // Mirrors bad/bugs/quot-bad-type.ndjson: `QUOT Quot.{u} : False`
        let mut tb = TestBuilder::new();
        let (eq_n, _) = tb.build_eq_ind();
        let false_n = tb.name(&["False"]);
        let false_const = tb.cnst(false_n, &[]);
        let u_n = tb.name(&["u"]);
        let quot_n = tb.name(&["Quot"]);

        let mut state = QuotEnvState { eq_name: Some(eq_n), ..Default::default() };
        let err = validate_quot_decl(&tb.arena, quot_n, &[u_n], false_const, QuotKind::Type, &mut state)
            .expect_err("forged Quot : False must be rejected");
        assert_eq!(err.code, "QUOT_BAD_TYPE");
    }

    #[test]
    fn reject_wrong_name_and_level_arity_and_duplicates() {
        let mut tb = TestBuilder::new();
        let (eq_n, _) = tb.build_eq_ind();
        let u_n = tb.name(&["u"]);
        let u_l = tb.level_param(u_n);
        let quot_n = tb.name(&["Quot"]);
        let fake_n = tb.name(&["Fake", "Quot"]);
        let qlift_n = tb.name(&["Quot", "lift"]);

        let quot_ty = tb.build_quot_type(u_l);
        let mut state = QuotEnvState { eq_name: Some(eq_n), ..Default::default() };

        // Wrong name
        let e = validate_quot_decl(&tb.arena, fake_n, &[u_n], quot_ty, QuotKind::Type, &mut state)
            .expect_err("wrong Quot name must fail");
        assert_eq!(e.code, "QUOT_BAD_NAME");

        // Wrong universe param count (0 instead of 1)
        let e = validate_quot_decl(&tb.arena, quot_n, &[], quot_ty, QuotKind::Type, &mut state)
            .expect_err("0 level params for Quot must fail");
        assert_eq!(e.code, "QUOT_BAD_LEVEL_PARAMS");

        // Register valid Quot
        validate_quot_decl(&tb.arena, quot_n, &[u_n], quot_ty, QuotKind::Type, &mut state).unwrap();

        // Duplicate Quot
        let e = validate_quot_decl(&tb.arena, quot_n, &[u_n], quot_ty, QuotKind::Type, &mut state)
            .expect_err("duplicate Quot must fail");
        assert_eq!(e.code, "QUOT_DUPLICATE");

        // Duplicate universe params in Quot.lift.{u, u}
        let lift_dup = tb.build_quot_lift(eq_n, quot_n, u_l, u_l);
        let e = validate_quot_decl(&tb.arena, qlift_n, &[u_n, u_n], lift_dup, QuotKind::Lift, &mut state)
            .expect_err("Quot.lift.{u, u} must fail");
        assert_eq!(e.code, "QUOT_DUP_LEVEL_PARAM");
    }

    #[test]
    fn reject_missing_prerequisites() {
        let mut tb = TestBuilder::new();
        let u_n = tb.name(&["u"]);
        let u_l = tb.level_param(u_n);
        let quot_n = tb.name(&["Quot"]);
        let qmk_n = tb.name(&["Quot", "mk"]);
        let quot_ty = tb.build_quot_type(u_l);
        let qmk_ty = tb.build_quot_mk(quot_n, u_l);

        let mut empty_state = QuotEnvState::new();
        let e = validate_quot_decl(&tb.arena, quot_n, &[u_n], quot_ty, QuotKind::Type, &mut empty_state)
            .expect_err("Quot without Eq must fail");
        assert_eq!(e.code, "QUOT_MISSING_EQ");

        let e = validate_quot_decl(&tb.arena, qmk_n, &[u_n], qmk_ty, QuotKind::Ctor, &mut empty_state)
            .expect_err("Quot.mk without Quot must fail");
        assert_eq!(e.code, "QUOT_MISSING_TYPE");
    }

    #[test]
    fn reject_quot_ind_large_elim_motive() {
        // Soundness check: Quot.ind motive β MUST eliminate into Sort 0 (Prop), NEVER Sort u!
        let mut tb = TestBuilder::new();
        let (eq_n, _) = tb.build_eq_ind();
        let u_n = tb.name(&["u"]);
        let u_l = tb.level_param(u_n);
        let quot_n = tb.name(&["Quot"]);
        let qmk_n = tb.name(&["Quot", "mk"]);
        let qind_n = tb.name(&["Quot", "ind"]);

        let sort_u = tb.sort(u_l);
        let rel = tb.build_rel_ty();
        let b0 = tb.bvar(0);
        let b1 = tb.bvar(1);
        let b2 = tb.bvar(2);
        let b3 = tb.bvar(3);
        let q_c = tb.cnst(quot_n, &[u_l]);
        let q_1 = tb.app(q_c, b1);
        let q_10 = tb.app(q_1, b0);
        // POISON: Sort u instead of Sort 0!
        let bad_beta_ty = tb.forall(q_10, sort_u);
        let qmk_c = tb.cnst(qmk_n, &[u_l]);
        let qmk_3 = tb.app(qmk_c, b3);
        let qmk_32 = tb.app(qmk_3, b2);
        let qmk_app = tb.app(qmk_32, b0);
        let beta_qmk = tb.app(b1, qmk_app);
        let mk_ty = tb.forall(b2, beta_qmk);
        let q_3 = tb.app(q_c, b3);
        let q_32 = tb.app(q_3, b2);
        let res_app = tb.app(b2, b0);
        let q_pi = tb.forall(q_32, res_app);
        let p4 = tb.forall(mk_ty, q_pi);
        let p3 = tb.forall(bad_beta_ty, p4);
        let p2 = tb.forall(rel, p3);
        let bad_qind_ty = tb.forall(sort_u, p2);

        let mut state = QuotEnvState {
            eq_name: Some(eq_n),
            quot_type: Some(quot_n),
            quot_ctor: Some(qmk_n),
            ..Default::default()
        };
        let e = validate_quot_decl(&tb.arena, qind_n, &[u_n], bad_qind_ty, QuotKind::Ind, &mut state)
            .expect_err("Quot.ind eliminating into Sort u must be rejected");
        assert_eq!(e.code, "QUOT_BAD_TYPE");
    }

    #[test]
    fn reject_forged_eq_prereq() {
        let mut tb = TestBuilder::new();
        let (eq_n, mut eq_info) = tb.build_eq_ind();
        eq_info.ty = tb.sort(LevelId::ZERO); // Forged `Eq : Prop`
        let e = validate_eq_prereq(&tb.arena, &eq_info).expect_err("forged Eq must fail");
        assert_eq!(e.code, "QUOT_BAD_TYPE");
        let _ = eq_n;
    }

    #[test]
    fn reject_forged_eq_ctors_and_accept_mdata_refl() {
        // 1. 0 constructors rejected
        let mut tb = TestBuilder::new();
        let (_, mut eq_info) = tb.build_eq_ind();
        eq_info.ctors = Box::new([]);
        let e = validate_eq_prereq(&tb.arena, &eq_info).expect_err("Eq with 0 ctors must fail");
        assert_eq!(e.code, "QUOT_BAD_EQ_PREREQ");

        // 2. Forged `Eq.bad : (b : α) -> Eq α a b` rejected
        let mut tb = TestBuilder::new();
        let eq_n = tb.name(&["Eq"]);
        let bad_n = tb.name(&["Eq", "bad"]);
        let u_n = tb.name(&["u"]);
        let u_l = tb.level_param(u_n);
        let sort_u = tb.sort(u_l);
        let sort_0 = tb.sort(LevelId::ZERO);
        let b0 = tb.bvar(0);
        let b1 = tb.bvar(1);
        let b2 = tb.bvar(2);
        let eq_t3 = tb.forall(b1, sort_0);
        let eq_t2 = tb.forall(b0, eq_t3);
        let eq_ty = tb.forall(sort_u, eq_t2);
        let eq_c = tb.cnst(eq_n, &[u_l]);
        let bad_a1 = tb.app(eq_c, b2);
        let bad_a2 = tb.app(bad_a1, b1);
        let bad_ret = tb.app(bad_a2, b0);
        let bad_t3 = tb.forall(b1, bad_ret);
        let bad_t2 = tb.forall(b0, bad_t3);
        let bad_ty = tb.forall(sort_u, bad_t2);
        let bad_eq_info = InductiveInfo {
            name: eq_n,
            level_params: Box::new([u_n]),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: Box::new([eq_n]),
            ctors: Box::new([bad_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        tb.arena.push_decl(Decl::Inductive(bad_eq_info.clone()));
        tb.arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: bad_n,
            level_params: Box::new([u_n]),
            ty: bad_ty,
            indep_ind: eq_n,
            cidx: 0,
            num_params: 2,
            num_fields: 1,
            is_unsafe: false,
        }));
        let e = validate_eq_prereq(&tb.arena, &bad_eq_info).expect_err("Eq.bad must fail");
        assert_eq!(e.code, "QUOT_BAD_EQ_PREREQ");

        // 3. MData-wrapped authentic `Eq.refl` accepted
        let mut tb = TestBuilder::new();
        let eq_n = tb.name(&["Eq"]);
        let refl_n = tb.name(&["Eq", "refl"]);
        let u_n = tb.name(&["u"]);
        let u_l = tb.level_param(u_n);
        let sort_u = tb.sort(u_l);
        let sort_0 = tb.sort(LevelId::ZERO);
        let b0 = tb.bvar(0);
        let b1 = tb.bvar(1);
        let eq_t3 = tb.forall(b1, sort_0);
        let eq_t2 = tb.forall(b0, eq_t3);
        let eq_ty = tb.forall(sort_u, eq_t2);
        let eq_c = tb.cnst(eq_n, &[u_l]);
        let eq_c_md = tb.mdata(eq_c);
        let refl_a1 = tb.app(eq_c_md, b1);
        let refl_a2 = tb.app(refl_a1, b0);
        let refl_a3 = tb.app(refl_a2, b0);
        let refl_ret = tb.mdata(refl_a3);
        let refl_f1 = tb.forall(b0, refl_ret);
        let refl_f1_md = tb.mdata(refl_f1);
        let refl_f0 = tb.forall(sort_u, refl_f1_md);
        let refl_ty = tb.mdata(refl_f0);
        let eq_info = InductiveInfo {
            name: eq_n,
            level_params: Box::new([u_n]),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: Box::new([eq_n]),
            ctors: Box::new([refl_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        tb.arena.push_decl(Decl::Inductive(eq_info.clone()));
        tb.arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: refl_n,
            level_params: Box::new([u_n]),
            ty: refl_ty,
            indep_ind: eq_n,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }));
        validate_eq_prereq(&tb.arena, &eq_info).expect("MData-wrapped Eq.refl must pass");
    }

    #[test]
    fn is_level_zero_strict_handles_20_layer_dag_and_rejects_cycle() {
        let mut tb = TestBuilder::new();
        // 20-layer diamond Max(0, 0) DAG: 2^20 paths, <= 42 distinct nodes
        let l_a0 = LevelId(tb.arena.levels.len() as u32);
        tb.arena.levels.push(LevelNode::Max(LevelId::ZERO, LevelId::ZERO));
        let l_b0 = LevelId(tb.arena.levels.len() as u32);
        tb.arena.levels.push(LevelNode::IMax(LevelId::ZERO, LevelId::ZERO));
        let (mut a, mut b) = (l_a0, l_b0);
        for _ in 0..20 {
            let na = LevelId(tb.arena.levels.len() as u32);
            tb.arena.levels.push(LevelNode::Max(a, b));
            let nb = LevelId(tb.arena.levels.len() as u32);
            tb.arena.levels.push(LevelNode::Max(b, a));
            a = na;
            b = nb;
        }
        assert!(is_level_zero_strict(&tb.arena, a));

        // Malformed cyclic LevelNode must return false (no infinite loop or false true)
        let cyc = LevelId(tb.arena.levels.len() as u32);
        tb.arena.levels.push(LevelNode::Max(cyc, cyc));
        assert!(!is_level_zero_strict(&tb.arena, cyc));
    }
}

//! Inductive, Mutual Inductive, Nested Inductive Strict Positivity,
//! Large Elimination, K-like, Recursor Metadata & Primitive Projection Safety Verification.
//! OWNER: Role 3 (`inductive-spec`).
//!
//! Design Specification: `docs/audits/INDUCTIVE_DESIGN_SPEC.md`.
//! Strictly aligns with `lean4/src/kernel/inductive.cpp` and `lean4/src/kernel/type_checker.cpp`.
//!
//! Soundness-First Invariants:
//! 1. Zero-trust on exported metadata (`all`, `is_rec`, `is_reflexive`, `num_nested`, `num_fields`, `k`).
//! 2. All traversals use explicit heap stacks (zero OS stack overflow on deep terms).
//! 3. Strict positivity applies WHNF to field types & Pi bodies, NEVER to Pi domains (blocking `057_indNegReducible`),
//!    and NEVER to the outer constructor return type (blocking `056_reduceCtorType`).
//! 4. Large elimination checks `level_is_not_zero` (blocking `large-elim-param` on `Sort u`) and
//!    exact subsingleton elimination (including bare index-field exemption for `076` vs `077`).
//! 5. `.proj` safety checks structure eligibility + instantiated `Prop` protection along the entire
//!    dependent telescope (matching `089`–`094`, `proj-of-imax-prop`, `proj-of-param-prop`,
//!    `proj-of-stuck-prop`, `proj-of-subst-prop`, `nested-unused-param`).
//! 6. Recursor type & rule RHS verification uses `expr_strict_alpha_eq` (ZERO proof irrelevance!).

use crate::arena::intern::GlobalArena;
use crate::kernel::expr_pool::{ExprPool, ExprStore};
use crate::kernel::quot::name_to_string;
use crate::kernel::{defeq, infer, whnf, KernelEnv, TcState};
use crate::types::{
    BinderInfo, ColdBinder, ConstructorInfo, Decl, DeclId, DefinitionSafety, ExprHot, ExprId,
    ExprTag, FVarId, InductiveInfo, KernelError, LevelId, LevelNode, NameId, RecursorInfo,
};
use num_bigint::BigUint;
use rustc_hash::{FxHashMap, FxHashSet};
use std::fmt;

// ============================================================================
// Core Verified Data Structures
// ============================================================================

/// Structure-eta eligibility metadata consumed by Role 2 (`defeq.rs`).
///
/// An inductive type `I` supports structure-eta (`e ≡ I.mk params (e.0) ... (e.{k-1})`)
/// ONLY when:
/// - Single inductive in block (`all.len() == 1`) and non-nested (`num_nested == 0`)
/// - Exactly one constructor (`ctors.len() == 1`)
/// - Zero indices (`num_indices == 0`) — blocks `111_indexedUnitEta`, `113_indexedStructEta`
/// - Non-recursive (`!is_rec`) — blocks `125_accRecNoEta`
/// - Not statically `Prop` (`!level_is_zero(result_level)`) — and at runtime, `!is_prop(instantiated_ty)`!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructureEtaInfo {
    pub eligible: bool,
    pub ctor_name: Option<NameId>,
    pub num_params: u32,
    pub num_fields: u32,
    /// `true` for 0-field eligible structures (e.g. `Unit`, `PUnit` when not in `Prop`).
    pub is_unit_like: bool,
}

impl StructureEtaInfo {
    /// Runtime guard for Role 2 (`defeq.rs`): structure-eta MUST NOT fire when the
    /// instantiated structure type lives in `Prop` (proof irrelevance handles `Prop`,
    /// and synthesizing `.proj` on a `Prop` structure with non-`Prop` fields is unsound).
    #[inline]
    pub fn can_apply_at_runtime(&self, instantiated_is_prop: bool) -> bool {
        self.eligible && !instantiated_is_prop
    }
}

/// Kernel-verified metadata for an accepted inductive type.
/// All boolean flags (`is_rec`, `is_reflexive`, `is_prop`, `can_elim_to_type`, `is_k`)
/// are independently computed by the kernel and verified against exported fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InductiveMetadata {
    pub name: NameId,
    pub level_params: Box<[NameId]>,
    pub all: Box<[NameId]>,
    pub ctors: Box<[NameId]>,
    pub num_params: u32,
    pub num_indices: u32,
    pub num_nested: u32,
    /// Result universe extracted via `whnf` after peeling `num_params + num_indices` binders.
    pub result_level: LevelId,
    pub is_rec: bool,
    pub is_reflexive: bool,
    /// `true` iff `level_is_zero(result_level)` (strictly `Prop` for all universe assignments).
    pub is_prop: bool,
    /// `true` iff large elimination into arbitrary `Sort u_elim` is sound (`!elim_only_at_zero`).
    pub can_elim_to_type: bool,
    /// `true` iff K-like reduction is sound on the primary recursor (`is_k_target`).
    pub is_k: bool,
    pub is_unsafe: bool,
    pub structure_eta: StructureEtaInfo,
}

/// Atomic view of a Lean 4 `{"inductive": {"types", "ctors", "recs"}}` declaration block.
#[derive(Clone, Copy, Debug)]
pub struct InductiveBlockRef<'a> {
    pub types: &'a [InductiveInfo],
    pub ctors: &'a [ConstructorInfo],
    pub recs: &'a [RecursorInfo],
}

/// Read-only view of a previously validated external inductive type, used when
/// checking nested inductive occurrences (`List (Tree α)`, `Array Syntax`, etc.).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalInductiveView {
    pub name: NameId,
    pub level_params: Box<[NameId]>,
    pub num_params: u32,
    pub num_indices: u32,
    pub is_unsafe: bool,
    /// Optional per-parameter strict-positivity summary: `positive_params[i]` is `true`
    /// iff parameter `i` only occurs strictly positively in all constructors of this external type.
    /// `None` forces conservative rejection unless full nested-block expansion is run.
    pub positive_params: Option<Box<[bool]>>,
}

/// Per-field summary used to determine subsingleton / large elimination (`can_elim_to_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldElimInfo {
    /// `true` iff `whnf(infer_type(field_ty)) == Sort(l)` with `level_is_zero(l)`.
    pub is_prop: bool,
    /// `true` iff this field's BVar appears **directly as a bare syntactic argument**
    /// in one of the constructor return type's index arguments (matching `076` vs `077`).
    pub appears_directly_as_index: bool,
}

/// Per-constructor field summary for `can_elim_to_type`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtorElimSummary {
    pub fields: Box<[FieldElimInfo]>,
}

/// Result of checking a single constructor field's strict positivity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PositivityOutcome {
    /// Field does not mention any inductive type in the current mutual block.
    NonRecursive,
    /// Direct or reflexive recursive occurrence of `target ∈ all_inds`.
    Recursive {
        target: NameId,
        /// `true` iff the recursive occurrence is beneath at least one `ForallE` binder.
        reflexive: bool,
    },
    /// Nested recursive occurrence inside an external inductive `outer_ind`.
    NestedRecursive {
        outer_ind: NameId,
        inst_levels: Box<[LevelId]>,
        nested_param_args: Box<[ExprId]>,
        field_depth: u32,
        reflexive: bool,
    },
}

/// Analysis record for a single constructor field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtorFieldAnalysis {
    pub field_idx: u32,
    pub field_ty: ExprId,
    pub outcome: PositivityOutcome,
    /// `true` iff this field's BVar appears bare in at least one index argument of ctor's return type.
    pub appears_directly_as_index: bool,
}

/// Complete syntactic & strict-positivity analysis of one constructor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtorAnalysis {
    pub ctor_name: NameId,
    pub indep_ind: NameId,
    pub num_fields: u32,
    pub is_rec: bool,
    pub is_reflexive: bool,
    pub fields: Vec<CtorFieldAnalysis>,
    pub index_args: Vec<ExprId>,
}

/// Shared context for positivity checking of a mutual inductive block.
#[derive(Clone, Debug)]
pub struct InductiveCheckCtx<'a> {
    pub all_inds: &'a [NameId],
    pub num_indices_by_ind: &'a FxHashMap<NameId, u32>,
    pub level_params: &'a [NameId],
    pub num_params: u32,
    pub is_unsafe: bool,
}

/// Structured error returned by inductive block / strict positivity / recursor checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PositivityError {
    EmptyInductiveBlock,
    DuplicateName(NameId),
    NameAlreadyDeclared(NameId),
    ForgedOrMismatchedAll {
        decl: NameId,
        expected: Box<[NameId]>,
        actual: Box<[NameId]>,
    },
    DuplicateLevelParam {
        decl: NameId,
        param: NameId,
    },
    UndeclaredLevelParam {
        decl: NameId,
        param: NameId,
    },
    LevelParamsMismatch {
        decl: NameId,
    },
    ParamCountMismatch {
        decl: NameId,
        expected: u32,
        actual: u32,
    },
    NonSortResult {
        ind: NameId,
        expr: ExprId,
    },
    CtorUnknownInductive {
        ctor: NameId,
        indep_ind: NameId,
    },
    CtorListMismatch {
        ind: NameId,
    },
    CtorIndexMismatch {
        ctor: NameId,
        expected: u32,
        actual: u32,
    },
    CtorTooFewParams {
        ctor: NameId,
        expected: u32,
        actual: u32,
    },
    CtorFieldCountMismatch {
        ctor: NameId,
        expected: u32,
        actual: u32,
    },
    CtorResultWrongHead {
        ctor: NameId,
        expected: NameId,
        actual: Option<NameId>,
    },
    CtorResultWrongLevels {
        ctor: NameId,
    },
    CtorResultWrongArity {
        ctor: NameId,
        expected: usize,
        actual: usize,
    },
    CtorResultWrongParam {
        ctor: NameId,
        param_pos: u32,
    },
    InductiveInIndex {
        ctor: NameId,
        expr: ExprId,
    },
    NegativeOccurrence {
        ctor: NameId,
        expr: ExprId,
    },
    NonPositiveOccurrence {
        ctor: NameId,
        expr: ExprId,
    },
    NestedInductiveInvalid {
        ctor: NameId,
        outer_ind: NameId,
        detail: String,
    },
    NestedParamDependsOnLocal {
        ctor: NameId,
        outer_ind: NameId,
        param_pos: usize,
    },
    UniverseConstraintViolation {
        ctor: NameId,
        field_idx: u32,
        field_level: LevelId,
        ind_level: LevelId,
    },
    MetadataMismatch {
        decl: NameId,
        field: &'static str,
        expected: String,
        actual: String,
    },
    RecursorCountMismatch {
        expected: usize,
        actual: usize,
    },
    RecursorUnexpectedOrMissing {
        name: NameId,
    },
    RecursorRuleMismatch {
        rec: NameId,
        ctor: NameId,
        detail: String,
    },
    InvalidArenaRef(String),
}

impl fmt::Display for PositivityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PositivityError {}

impl From<PositivityError> for KernelError {
    fn from(err: PositivityError) -> Self {
        let code = match &err {
            PositivityError::ForgedOrMismatchedAll { .. } => "IND_FORGED_ALL",
            PositivityError::DuplicateName(_) | PositivityError::NameAlreadyDeclared(_) => {
                "IND_DUP_NAME"
            }
            PositivityError::DuplicateLevelParam { .. }
            | PositivityError::UndeclaredLevelParam { .. } => "IND_BAD_LEVEL_PARAM",
            PositivityError::NegativeOccurrence { .. } => "IND_NEGATIVE_OCC",
            PositivityError::NonPositiveOccurrence { .. } => "IND_NON_POSITIVE_OCC",
            PositivityError::InductiveInIndex { .. } => "IND_OCC_IN_INDEX",
            PositivityError::NestedInductiveInvalid { .. }
            | PositivityError::NestedParamDependsOnLocal { .. } => "IND_BAD_NESTED",
            PositivityError::UniverseConstraintViolation { .. } => "IND_UNIVERSE_TOO_HIGH",
            PositivityError::MetadataMismatch { .. }
            | PositivityError::RecursorCountMismatch { .. }
            | PositivityError::RecursorUnexpectedOrMissing { .. }
            | PositivityError::RecursorRuleMismatch { .. } => "IND_BAD_RECURSOR",
            PositivityError::EmptyInductiveBlock | PositivityError::LevelParamsMismatch { .. } | PositivityError::ParamCountMismatch { .. } | PositivityError::NonSortResult { .. } | PositivityError::CtorUnknownInductive { .. } | PositivityError::CtorListMismatch { .. } | PositivityError::CtorIndexMismatch { .. } | PositivityError::CtorTooFewParams { .. } | PositivityError::CtorFieldCountMismatch { .. } | PositivityError::CtorResultWrongHead { .. } | PositivityError::CtorResultWrongLevels { .. } | PositivityError::CtorResultWrongArity { .. } | PositivityError::CtorResultWrongParam { .. } | PositivityError::InvalidArenaRef(_) => "IND_INVALID",
        };
        KernelError::new(code, err.to_string())
    }
}

/// Structured error returned by `.proj` safety validation (`validate_proj_safety`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjError {
    UnknownInductive(NameId),
    NotStructureMutual(NameId),
    NotStructureCtorCount { ind: NameId, ctors: usize },
    NotStructureHasIndices { ind: NameId, num_indices: u32 },
    NotStructureRecursiveOrNested { ind: NameId, is_rec: bool, num_nested: u32 },
    FieldOutOfRange { ind: NameId, field_idx: u32, num_fields: u32 },
    StructTypeMismatch { expected_ind: NameId, actual_head: Option<NameId> },
    StructTypeLevelArityMismatch { ind: NameId, expected: usize, actual: usize },
    StructTypeParamArityMismatch { ind: NameId, expected: u32, actual: usize },
    PropProjNonPropField { ind: NameId, field_idx: u32 },
    PropProjDependsOnNonPropField { ind: NameId, target_field: u32, dep_field: u32 },
    CtorTelescopeTooShort { ind: NameId, ctor: NameId, required: u32 },
    OracleError(String),
}

impl fmt::Display for ProjError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ProjError {}

impl From<ProjError> for KernelError {
    fn from(err: ProjError) -> Self {
        let code = match &err {
            ProjError::PropProjNonPropField { .. }
            | ProjError::PropProjDependsOnNonPropField { .. } => "PROJ_PROP_FORBIDDEN",
            ProjError::FieldOutOfRange { .. } => "PROJ_OUT_OF_RANGE",
            ProjError::NotStructureMutual(_)
            | ProjError::NotStructureCtorCount { .. }
            | ProjError::NotStructureHasIndices { .. }
            | ProjError::NotStructureRecursiveOrNested { .. } => "PROJ_NOT_STRUCTURE",
            ProjError::UnknownInductive(_) | ProjError::StructTypeMismatch { .. } | ProjError::StructTypeLevelArityMismatch { .. } | ProjError::StructTypeParamArityMismatch { .. } | ProjError::CtorTelescopeTooShort { .. } | ProjError::OracleError(_) => "PROJ_INVALID",
        };
        KernelError::new(code, err.to_string())
    }
}

/// Verified outcome of `validate_proj_safety`, returning the inferred field type and
/// audit information about any earlier dependent fields verified along the telescope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjSafetyCheck {
    pub struct_name: NameId,
    pub ctor_name: NameId,
    pub field_idx: u32,
    pub is_prop_struct: bool,
    pub field_type: ExprId,
    /// Indices `j < field_idx` whose bindings were referenced by the remaining telescope
    /// (all verified safe under `Prop` rules).
    pub dependent_prior_fields: Vec<u32>,
}

// ============================================================================
// Callback Traits for Role 2 (`whnf` / `defeq` / `infer` / `level`) Integration
// ============================================================================

/// Callback interface needed by inductive positivity & universe checking from Role 2.
pub trait InductiveOracle {
    /// Weak-head normal form reduction (used ONLY on field types and Pi bodies, NEVER on Pi domains
    /// or outer constructor spines).
    fn whnf(&mut self, expr: ExprId) -> ExprId;

    /// Lookup an already-validated external inductive type for nested inductive checking.
    fn lookup_external_inductive(&self, name: NameId) -> Option<ExternalInductiveView>;

    /// Universe inequality `lhs <= rhs` (with `imax` parameter case-splitting in Role 2 `level.rs`).
    fn is_level_leq(&self, arena: &GlobalArena, lhs: LevelId, rhs: LevelId) -> bool {
        level_struct_eq(arena, lhs, rhs) || level_is_zero(arena, lhs)
    }

    fn resolve_expr(&self, arena: &GlobalArena, id: ExprId) -> Option<ExprHot> {
        ExprStore::get_expr(arena, id)
    }

    fn resolve_const_levels<'a>(
        &'a self,
        arena: &'a GlobalArena,
        id: ExprId,
    ) -> Option<&'a [LevelId]> {
        ExprStore::get_const_levels(arena, id)
    }

    fn resolve_level(&self, arena: &GlobalArena, id: LevelId) -> Option<LevelNode> {
        ExprStore::get_level(arena, id)
    }

    fn resolve_bignat<'a>(&'a self, arena: &'a GlobalArena, id: ExprId) -> Option<&'a BigUint> {
        ExprStore::get_bignat(arena, id)
    }

    fn resolve_str<'a>(&'a self, arena: &'a GlobalArena, id: ExprId) -> Option<&'a str> {
        ExprStore::get_str(arena, id)
    }

    fn resolve_binder(&self, arena: &GlobalArena, id: ExprId) -> Option<ColdBinder> {
        ExprStore::get_binder(arena, id)
    }
}

/// Callback interface needed by `.proj` safety checking (`validate_proj_safety`) from Role 2.
pub trait ProjOracle {
    /// Weak-head normal form reduction (must reduce `delta`, `beta`, `zeta`, `iota`, and K-like
    /// so `proj-of-stuck-prop` and `proj-of-subst-prop` resolve their true `Sort`!).
    fn whnf(&mut self, expr: ExprId) -> ExprId;

    /// Returns `true` iff `whnf(infer_type(ty))` is `Sort(l)` with `level_is_zero(l)`.
    fn is_prop_type(&mut self, ty: ExprId) -> Result<bool, KernelError>;

    /// Instantiates `ctor_ty` with universe args `inst_levels` and `param_args`, returning
    /// the remaining field telescope (`ForallE(f_0, ForallE(f_1, ...))`).
    fn instantiate_ctor_fields(
        &mut self,
        ctor_ty: ExprId,
        level_params: &[NameId],
        inst_levels: &[LevelId],
        param_args: &[ExprId],
    ) -> Result<ExprId, KernelError>;

    /// Substitutes de Bruijn `#0` in `body` with `Proj(struct_name, field_idx, struct_expr)`.
    fn subst_bvar0_with_proj(
        &mut self,
        body: ExprId,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError>;

    /// Lowers all loose bvars `> 0` in `body` by 1 (valid only when `!has_loose_bvar(body, 0)`).
    fn lower_bvar0(&mut self, body: ExprId) -> Result<ExprId, KernelError>;

    /// Lowers all loose bvars `>= cutoff` in `expr` by `amount`.
    fn lower_bvars(
        &mut self,
        expr: ExprId,
        amount: u32,
        cutoff: u32,
    ) -> Result<ExprId, KernelError> {
        let _ = cutoff;
        let mut cur = expr;
        for _ in 0..amount {
            cur = self.lower_bvar0(cur)?;
        }
        Ok(cur)
    }

    fn resolve_expr(&self, arena: &GlobalArena, id: ExprId) -> Option<ExprHot> {
        ExprStore::get_expr(arena, id)
    }

    fn resolve_const_levels<'a>(
        &'a self,
        arena: &'a GlobalArena,
        id: ExprId,
    ) -> Option<&'a [LevelId]> {
        ExprStore::get_const_levels(arena, id)
    }

    fn resolve_level(&self, arena: &GlobalArena, id: LevelId) -> Option<LevelNode> {
        ExprStore::get_level(arena, id)
    }

    fn resolve_bignat<'a>(&'a self, arena: &'a GlobalArena, id: ExprId) -> Option<&'a BigUint> {
        ExprStore::get_bignat(arena, id)
    }

    fn resolve_str<'a>(&'a self, arena: &'a GlobalArena, id: ExprId) -> Option<&'a str> {
        ExprStore::get_str(arena, id)
    }

    fn resolve_binder(&self, arena: &GlobalArena, id: ExprId) -> Option<ColdBinder> {
        ExprStore::get_binder(arena, id)
    }
}

/// Read-only `ExprStore` adapter backed by an `InductiveOracle` (reads both global & scratch nodes).
pub struct OracleStore<'a, O: ?Sized>(pub &'a GlobalArena, pub &'a O);

impl<'a, O: InductiveOracle + ?Sized> ExprStore for OracleStore<'a, O> {
    #[inline]
    fn get_expr(&self, id: ExprId) -> Option<ExprHot> {
        self.1.resolve_expr(self.0, id)
    }

    #[inline]
    fn get_const_levels(&self, id: ExprId) -> Option<&[LevelId]> {
        self.1.resolve_const_levels(self.0, id)
    }

    #[inline]
    fn get_level(&self, id: LevelId) -> Option<LevelNode> {
        self.1.resolve_level(self.0, id)
    }

    #[inline]
    fn get_bignat(&self, id: ExprId) -> Option<&BigUint> {
        self.1.resolve_bignat(self.0, id)
    }

    #[inline]
    fn get_str(&self, id: ExprId) -> Option<&str> {
        self.1.resolve_str(self.0, id)
    }

    #[inline]
    fn get_binder(&self, id: ExprId) -> Option<ColdBinder> {
        self.1.resolve_binder(self.0, id)
    }
}

/// Read-only `ExprStore` adapter backed by a `ProjOracle` (reads both global & scratch nodes).
pub struct ProjOracleStore<'a, O: ?Sized>(pub &'a GlobalArena, pub &'a O);

impl<'a, O: ProjOracle + ?Sized> ExprStore for ProjOracleStore<'a, O> {
    #[inline]
    fn get_expr(&self, id: ExprId) -> Option<ExprHot> {
        self.1.resolve_expr(self.0, id)
    }

    #[inline]
    fn get_const_levels(&self, id: ExprId) -> Option<&[LevelId]> {
        self.1.resolve_const_levels(self.0, id)
    }

    #[inline]
    fn get_level(&self, id: LevelId) -> Option<LevelNode> {
        self.1.resolve_level(self.0, id)
    }

    #[inline]
    fn get_bignat(&self, id: ExprId) -> Option<&BigUint> {
        self.1.resolve_bignat(self.0, id)
    }

    #[inline]
    fn get_str(&self, id: ExprId) -> Option<&str> {
        self.1.resolve_str(self.0, id)
    }

    #[inline]
    fn get_binder(&self, id: ExprId) -> Option<ColdBinder> {
        self.1.resolve_binder(self.0, id)
    }
}

/// Live environment oracle for `check_inductive_block`, delegating to `whnf`, `level`, and `ExprPool`.
pub struct EnvInductiveOracle<'a, 'b> {
    pub env: &'b KernelEnv<'a>,
    pub tc: &'b mut TcState<'a>,
    pub last_error: Option<KernelError>,
}

impl<'a, 'b> EnvInductiveOracle<'a, 'b> {
    pub fn new(env: &'b KernelEnv<'a>, tc: &'b mut TcState<'a>) -> Self {
        Self {
            env,
            tc,
            last_error: None,
        }
    }
}

impl<'a, 'b> InductiveOracle for EnvInductiveOracle<'a, 'b> {
    fn whnf(&mut self, expr: ExprId) -> ExprId {
        match whnf::whnf(self.env, self.tc, expr) {
            Ok(w) => w,
            Err(e) => {
                if self.last_error.is_none() {
                    self.last_error = Some(e);
                }
                expr
            }
        }
    }

    fn lookup_external_inductive(&self, name: NameId) -> Option<ExternalInductiveView> {
        self.env
            .get_external_view(self.tc.decl_cutoff, name)
            .cloned()
    }

    fn is_level_leq(&self, arena: &GlobalArena, lhs: LevelId, rhs: LevelId) -> bool {
        if (lhs.0 as usize) < arena.levels.len() && (rhs.0 as usize) < arena.levels.len() {
            crate::kernel::level::is_leq(&arena.levels, lhs, rhs)
        } else {
            let len = self.tc.pool.levels.len();
            let mut nodes = Vec::with_capacity(len);
            for i in 0..len {
                nodes.push(self.tc.pool.levels.get(LevelId(i as u32)));
            }
            crate::kernel::level::is_leq(&nodes, lhs, rhs)
        }
    }

    fn resolve_expr(&self, _arena: &GlobalArena, id: ExprId) -> Option<ExprHot> {
        self.tc.pool.get_expr(id)
    }

    fn resolve_const_levels<'r>(
        &'r self,
        _arena: &'r GlobalArena,
        id: ExprId,
    ) -> Option<&'r [LevelId]> {
        self.tc.pool.get_const_levels(id)
    }

    fn resolve_level(&self, _arena: &GlobalArena, id: LevelId) -> Option<LevelNode> {
        self.tc.pool.get_level(id)
    }

    fn resolve_bignat<'r>(
        &'r self,
        _arena: &'r GlobalArena,
        id: ExprId,
    ) -> Option<&'r BigUint> {
        self.tc.pool.get_bignat(id)
    }

    fn resolve_str<'r>(&'r self, _arena: &'r GlobalArena, id: ExprId) -> Option<&'r str> {
        self.tc.pool.get_str(id)
    }

    fn resolve_binder(&self, _arena: &GlobalArena, id: ExprId) -> Option<ColdBinder> {
        self.tc.pool.get_binder(id)
    }
}

/// Live environment oracle for `.proj` safety validation (`infer.rs` `ExprTag::Proj`).
pub struct EnvProjOracle<'a, 'b> {
    pub env: &'b KernelEnv<'a>,
    pub tc: &'b mut TcState<'a>,
    pub last_error: Option<KernelError>,
}

impl<'a, 'b> EnvProjOracle<'a, 'b> {
    pub fn new(env: &'b KernelEnv<'a>, tc: &'b mut TcState<'a>) -> Self {
        Self {
            env,
            tc,
            last_error: None,
        }
    }
}

impl<'a, 'b> ProjOracle for EnvProjOracle<'a, 'b> {
    fn whnf(&mut self, expr: ExprId) -> ExprId {
        match whnf::whnf(self.env, self.tc, expr) {
            Ok(w) => w,
            Err(e) => {
                if self.last_error.is_none() {
                    self.last_error = Some(e);
                }
                expr
            }
        }
    }

    fn is_prop_type(&mut self, ty: ExprId) -> Result<bool, KernelError> {
        if let Some(e) = self.last_error.take() {
            return Err(e);
        }
        infer::is_prop(self.env, self.tc, ty)
    }

    fn instantiate_ctor_fields(
        &mut self,
        ctor_ty: ExprId,
        level_params: &[NameId],
        inst_levels: &[LevelId],
        param_args: &[ExprId],
    ) -> Result<ExprId, KernelError> {
        if let Some(e) = self.last_error.take() {
            return Err(e);
        }
        let mut cur = self.tc.pool.subst_levels(ctor_ty, level_params, inst_levels);
        for &p_arg in param_args {
            let w = whnf::whnf(self.env, self.tc, cur)?;
            cur = self.tc.pool.strip_mdata(w);
            let Some(node) = self.tc.pool.get_expr(cur) else {
                return Err(KernelError::new(
                    "PROJ_INVALID",
                    "ctor telescope out of bounds",
                ));
            };
            if node.tag != ExprTag::ForallE {
                return Err(KernelError::new(
                    "PROJ_INVALID",
                    "ctor telescope shorter than num_params",
                ));
            }
            cur = self.tc.pool.instantiate_bvar0(ExprId(node.b), p_arg);
        }
        Ok(cur)
    }

    fn subst_bvar0_with_proj(
        &mut self,
        body: ExprId,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError> {
        let proj = self.tc.pool.mk_proj(struct_name, field_idx, struct_expr);
        Ok(self.tc.pool.instantiate_bvar0(body, proj))
    }

    fn lower_bvar0(&mut self, body: ExprId) -> Result<ExprId, KernelError> {
        Ok(self.tc.pool.lower_bvar0(body))
    }

    fn lower_bvars(
        &mut self,
        expr: ExprId,
        amount: u32,
        cutoff: u32,
    ) -> Result<ExprId, KernelError> {
        if amount == 0 {
            return Ok(expr);
        }
        let delta = -i32::try_from(amount)
            .map_err(|_| KernelError::new("PROJ_INVALID", "bvar shift overflow"))?;
        Ok(self.tc.pool.shift_bvars(expr, delta, cutoff))
    }

    fn resolve_expr(&self, _arena: &GlobalArena, id: ExprId) -> Option<ExprHot> {
        self.tc.pool.get_expr(id)
    }

    fn resolve_const_levels<'r>(
        &'r self,
        _arena: &'r GlobalArena,
        id: ExprId,
    ) -> Option<&'r [LevelId]> {
        self.tc.pool.get_const_levels(id)
    }

    fn resolve_level(&self, _arena: &GlobalArena, id: LevelId) -> Option<LevelNode> {
        self.tc.pool.get_level(id)
    }

    fn resolve_bignat<'r>(
        &'r self,
        _arena: &'r GlobalArena,
        id: ExprId,
    ) -> Option<&'r BigUint> {
        self.tc.pool.get_bignat(id)
    }

    fn resolve_str<'r>(&'r self, _arena: &'r GlobalArena, id: ExprId) -> Option<&'r str> {
        self.tc.pool.get_str(id)
    }

    fn resolve_binder(&self, _arena: &GlobalArena, id: ExprId) -> Option<ColdBinder> {
        self.tc.pool.get_binder(id)
    }
}

/// Pure syntactic oracle (no delta/beta reduction) useful for standalone unit testing.
#[derive(Default)]
pub struct SyntacticOracle {
    pub externals: FxHashMap<NameId, ExternalInductiveView>,
}

impl InductiveOracle for SyntacticOracle {
    fn whnf(&mut self, expr: ExprId) -> ExprId {
        expr
    }

    fn lookup_external_inductive(&self, name: NameId) -> Option<ExternalInductiveView> {
        self.externals.get(&name).cloned()
    }
}

// ============================================================================
// Pure Universe Level Predicates (Explicit-Stack, Zero OS Stack Overflow)
// ============================================================================

/// `ExprStore`-generic `level_is_zero`.
pub fn level_is_zero_in(store: &dyn ExprStore, root: LevelId) -> bool {
    let mut stack = vec![root];
    let mut visited: Option<FxHashSet<LevelId>> = None;
    let mut steps = 0usize;
    while let Some(l) = stack.pop() {
        steps += 1;
        if steps == 32 {
            visited = Some(FxHashSet::default());
        }
        if let Some(ref mut vis) = visited {
            if !vis.insert(l) {
                continue;
            }
        }
        match store.get_level(l) {
            Some(LevelNode::Zero) => {}
            Some(LevelNode::Max(a, b)) => {
                stack.push(a);
                stack.push(b);
            }
            Some(LevelNode::IMax(_, b)) => {
                stack.push(b);
            }
            Some(LevelNode::Succ(_)) | Some(LevelNode::Param(_)) | None => return false,
        }
    }
    true
}

/// Returns `true` iff `l` evaluates to `0` (`Prop`) for **all** universe parameter assignments.
/// Correctly handles `Zero`, `Max(0, 0)`, and `IMax(a, 0)` (blocking `proj-of-imax-prop`!).
/// Returns `false` for `Param(u)` (because `u` can be `>= 1`) and `Succ(_)`.
pub fn level_is_zero(arena: &GlobalArena, root: LevelId) -> bool {
    level_is_zero_in(arena, root)
}

/// `ExprStore`-generic `level_is_not_zero`.
pub fn level_is_not_zero_in(store: &dyn ExprStore, root: LevelId) -> bool {
    let mut stack = vec![root];
    let mut visited: Option<FxHashSet<LevelId>> = None;
    let mut steps = 0usize;
    while let Some(l) = stack.pop() {
        steps += 1;
        if steps == 32 {
            visited = Some(FxHashSet::default());
        }
        if let Some(ref mut vis) = visited {
            if !vis.insert(l) {
                continue;
            }
        }
        match store.get_level(l) {
            Some(LevelNode::Succ(_)) => return true,
            Some(LevelNode::Max(a, b)) => {
                stack.push(a);
                stack.push(b);
            }
            Some(LevelNode::IMax(_, b)) => {
                stack.push(b);
            }
            Some(LevelNode::Zero) | Some(LevelNode::Param(_)) | None => {}
        }
    }
    false
}

/// Returns `true` iff `l` is strictly `> 0` (`Type _`) for **all** universe parameter assignments.
/// Crucially returns `false` for `Param(u)` (because `u` may be instantiated to `0`!),
/// blocking `bad/bugs/large-elim-param.ndjson` (`MyBool.{u} : Sort u` with 2 constructors)!
pub fn level_is_not_zero(arena: &GlobalArena, root: LevelId) -> bool {
    level_is_not_zero_in(arena, root)
}

/// `ExprStore`-generic exact structural equality of two universe level expressions.
pub fn level_struct_eq_in(store: &dyn ExprStore, a: LevelId, b: LevelId) -> bool {
    let mut stack = vec![(a, b)];
    let mut visited: Option<FxHashSet<(LevelId, LevelId)>> = None;
    let mut steps = 0usize;
    while let Some((x, y)) = stack.pop() {
        if x == y {
            continue;
        }
        steps += 1;
        if steps == 32 {
            visited = Some(FxHashSet::default());
        }
        if let Some(ref mut vis) = visited {
            if !vis.insert((x, y)) {
                continue;
            }
        }
        match (store.get_level(x), store.get_level(y)) {
            (Some(LevelNode::Zero), Some(LevelNode::Zero)) => {}
            (Some(LevelNode::Succ(x1)), Some(LevelNode::Succ(y1))) => stack.push((x1, y1)),
            (Some(LevelNode::Max(x1, x2)), Some(LevelNode::Max(y1, y2)))
            | (Some(LevelNode::IMax(x1, x2)), Some(LevelNode::IMax(y1, y2))) => {
                stack.push((x1, y1));
                stack.push((x2, y2));
            }
            (Some(LevelNode::Param(p1)), Some(LevelNode::Param(p2))) if p1 == p2 => {}
            _ => return false,
        }
    }
    true
}

/// Exact structural equality of two universe level expressions (explicit stack).
pub fn level_struct_eq(arena: &GlobalArena, a: LevelId, b: LevelId) -> bool {
    level_struct_eq_in(arena, a, b)
}

/// `ExprStore`-generic `check_level_params_closed`.
pub fn check_level_params_closed_in(
    store: &dyn ExprStore,
    root: LevelId,
    allowed: &[NameId],
) -> Result<(), NameId> {
    let mut stack = vec![root];
    let mut visited = FxHashSet::default();
    while let Some(l) = stack.pop() {
        if !visited.insert(l) {
            continue;
        }
        match store.get_level(l) {
            Some(LevelNode::Zero) | None => {}
            Some(LevelNode::Succ(inner)) => stack.push(inner),
            Some(LevelNode::Max(a, b)) | Some(LevelNode::IMax(a, b)) => {
                stack.push(a);
                stack.push(b);
            }
            Some(LevelNode::Param(p)) => {
                if !allowed.contains(&p) {
                    return Err(p);
                }
            }
        }
    }
    Ok(())
}

/// Verifies every `LevelNode::Param(p)` reachable in `root` is present in `allowed`.
/// Blocks `bad/other/inductive-undeclared-universe.ndjson`.
pub fn check_level_params_closed(
    arena: &GlobalArena,
    root: LevelId,
    allowed: &[NameId],
) -> Result<(), NameId> {
    check_level_params_closed_in(arena, root, allowed)
}

/// `ExprStore`-generic `check_expr_level_params_closed`.
pub fn check_expr_level_params_closed_in(
    store: &dyn ExprStore,
    root: ExprId,
    allowed: &[NameId],
) -> Result<(), PositivityError> {
    let mut stack = vec![root];
    let mut visited = FxHashSet::default();
    while let Some(e) = stack.pop() {
        if !visited.insert(e) {
            continue;
        }
        let Some(node) = store.get_expr(e) else {
            return Err(PositivityError::InvalidArenaRef(format!(
                "ExprId({}) out of bounds",
                e.0
            )));
        };
        match node.tag {
            ExprTag::Sort => {
                if let Err(p) = check_level_params_closed_in(store, LevelId(node.a), allowed) {
                    return Err(PositivityError::UndeclaredLevelParam {
                        decl: NameId::ANONYMOUS,
                        param: p,
                    });
                }
            }
            ExprTag::Const => {
                let Some(slice) = store.get_const_levels(e) else {
                    return Err(PositivityError::InvalidArenaRef(format!(
                        "cold_levels slice out of bounds for ExprId({})",
                        e.0
                    )));
                };
                for &lvl in slice {
                    if let Err(p) = check_level_params_closed_in(store, lvl, allowed) {
                        return Err(PositivityError::UndeclaredLevelParam {
                            decl: NameId(node.a),
                            param: p,
                        });
                    }
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.push(ExprId(node.a));
                stack.push(ExprId(node.b));
            }
            ExprTag::LetE => {
                stack.push(ExprId(node.a));
                stack.push(ExprId(node.b));
                stack.push(ExprId(node.c));
            }
            ExprTag::Proj => stack.push(ExprId(node.c)),
            ExprTag::MData => stack.push(ExprId(node.a)),
            ExprTag::BVar | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
        }
    }
    Ok(())
}

/// Verifies every universe parameter referenced anywhere inside `root` (in `Sort` or `Const`)
/// is declared in `allowed`. Explicit-stack traversal with DAG memoization.
pub fn check_expr_level_params_closed(
    arena: &GlobalArena,
    root: ExprId,
    allowed: &[NameId],
) -> Result<(), PositivityError> {
    check_expr_level_params_closed_in(arena, root, allowed)
}

// ============================================================================
// Syntactic Expression Utilities (Explicit-Stack, Zero OS Stack Overflow)
// ============================================================================

/// `ExprStore`-generic `strip_mdata`.
pub fn strip_mdata_in(store: &dyn ExprStore, mut e: ExprId) -> Result<ExprId, PositivityError> {
    let mut visited: Option<FxHashSet<ExprId>> = None;
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps == 32 {
            visited = Some(FxHashSet::default());
        }
        if let Some(ref mut vis) = visited {
            if !vis.insert(e) {
                return Err(PositivityError::InvalidArenaRef("cyclic MData chain".into()));
            }
        }
        let Some(node) = store.get_expr(e) else {
            return Err(PositivityError::InvalidArenaRef(format!(
                "ExprId({}) out of bounds",
                e.0
            )));
        };
        if node.tag == ExprTag::MData {
            e = ExprId(node.a);
        } else {
            return Ok(e);
        }
    }
}

/// Strips transparent `ExprTag::MData` wrappers (cycle-guarded).
pub fn strip_mdata(arena: &GlobalArena, e: ExprId) -> Result<ExprId, PositivityError> {
    strip_mdata_in(arena, e)
}

/// `ExprStore`-generic `unwrap_app_spine`.
pub fn unwrap_app_spine_in(
    store: &dyn ExprStore,
    root: ExprId,
) -> Result<(ExprId, Vec<ExprId>), PositivityError> {
    let mut cur = strip_mdata_in(store, root)?;
    let mut args = Vec::new();
    let mut visited: Option<FxHashSet<ExprId>> = None;
    let mut steps = 0usize;
    loop {
        steps += 1;
        if steps == 32 {
            visited = Some(FxHashSet::default());
        }
        if let Some(ref mut vis) = visited {
            if !vis.insert(cur) {
                return Err(PositivityError::InvalidArenaRef("cyclic App spine".into()));
            }
        }
        let Some(node) = store.get_expr(cur) else {
            return Err(PositivityError::InvalidArenaRef(format!(
                "ExprId({}) out of bounds",
                cur.0
            )));
        };
        if node.tag == ExprTag::App {
            args.push(ExprId(node.b));
            cur = strip_mdata_in(store, ExprId(node.a))?;
        } else {
            args.reverse();
            return Ok((cur, args));
        }
    }
}

/// Unwraps an application spine `(((head a_0) a_1) ... a_{k-1})` (stripping `MData`),
/// returning `(head, [a_0, ..., a_{k-1}])`.
pub fn unwrap_app_spine(
    arena: &GlobalArena,
    root: ExprId,
) -> Result<(ExprId, Vec<ExprId>), PositivityError> {
    unwrap_app_spine_in(arena, root)
}

/// `ExprStore`-generic `has_const_occ`.
pub fn has_const_occ_in(store: &dyn ExprStore, root: ExprId, targets: &[NameId]) -> bool {
    if targets.is_empty() {
        return false;
    }
    let mut stack = vec![root];
    let mut visited = FxHashSet::default();
    while let Some(e) = stack.pop() {
        if !visited.insert(e) {
            continue;
        }
        let Some(node) = store.get_expr(e) else {
            continue;
        };
        match node.tag {
            ExprTag::Const => {
                if targets.contains(&NameId(node.a)) {
                    return true;
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.push(ExprId(node.a));
                stack.push(ExprId(node.b));
            }
            ExprTag::LetE => {
                stack.push(ExprId(node.a));
                stack.push(ExprId(node.b));
                stack.push(ExprId(node.c));
            }
            ExprTag::Proj => {
                if targets.contains(&NameId(node.a)) {
                    return true;
                }
                stack.push(ExprId(node.c));
            }
            ExprTag::MData => stack.push(ExprId(node.a)),
            ExprTag::BVar | ExprTag::Sort | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
        }
    }
    false
}

/// Syntactic occurrence check: returns `true` iff any `Const(name, _)` with `name ∈ targets`
/// occurs anywhere in `root`.
///
/// **CRITICAL**: NEVER performs `whnf`! This intentionally matches `lean4/src/kernel/inductive.cpp::has_ind_occ`,
/// ensuring reducible negative occurrences like `bad/tutorial/057_indNegReducible.ndjson`
/// (`∀ (_ : constType aType indNegReducible), indNegReducible`) are strictly REJECTED!
pub fn has_const_occ(arena: &GlobalArena, root: ExprId, targets: &[NameId]) -> bool {
    has_const_occ_in(arena, root, targets)
}

/// `ExprStore`-generic `has_loose_bvar`.
pub fn has_loose_bvar_in(store: &dyn ExprStore, root: ExprId, target_idx: u32) -> bool {
    let Some(root_node) = store.get_expr(root) else {
        return false;
    };
    if root_node.loose_bvar_range != u16::MAX
        && target_idx >= u32::from(root_node.loose_bvar_range)
    {
        return false;
    }
    let mut stack = vec![(root, 0u32)];
    let mut visited = FxHashSet::default();
    while let Some((e, depth)) = stack.pop() {
        let Some(node) = store.get_expr(e) else {
            continue;
        };
        let Some(want) = target_idx.checked_add(depth) else {
            continue;
        };
        if node.loose_bvar_range != u16::MAX && want >= u32::from(node.loose_bvar_range) {
            continue;
        }
        if !visited.insert((e, depth)) {
            continue;
        }
        match node.tag {
            ExprTag::BVar => {
                if node.a == want {
                    return true;
                }
            }
            ExprTag::App => {
                stack.push((ExprId(node.a), depth));
                stack.push((ExprId(node.b), depth));
            }
            ExprTag::Lam | ExprTag::ForallE => {
                stack.push((ExprId(node.a), depth));
                if let Some(next_d) = depth.checked_add(1) {
                    stack.push((ExprId(node.b), next_d));
                }
            }
            ExprTag::LetE => {
                stack.push((ExprId(node.a), depth));
                stack.push((ExprId(node.b), depth));
                if let Some(next_d) = depth.checked_add(1) {
                    stack.push((ExprId(node.c), next_d));
                }
            }
            ExprTag::Proj => stack.push((ExprId(node.c), depth)),
            ExprTag::MData => stack.push((ExprId(node.a), depth)),
            ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
        }
    }
    false
}

/// Returns `true` iff de Bruijn index `target_idx` occurs free in `root` (explicit stack).
/// Properly increments binder depth under `Lam`, `ForallE`, and `LetE` bodies.
///
/// Used by `validate_proj_safety` to implement Lean 4's exact dependent-telescope rule:
/// - Allows `good/tutorial/091_projProp3` (earlier non-Prop field NOT referenced by remaining telescope)
/// - Rejects `bad/tutorial/093_projProp5` and `bad/tutorial/094_projProp6` (earlier non-Prop field
///   referenced anywhere in remaining telescope!).
pub fn has_loose_bvar(arena: &GlobalArena, root: ExprId, target_idx: u32) -> bool {
    has_loose_bvar_in(arena, root, target_idx)
}

/// Checks that every loose BVar in `root` falls in `[min_allowed, max_exclusive)` (i.e., only
/// references the outer inductive's `num_params` parameter binders, never local fields or inner `∀`s).
fn all_loose_bvars_in_param_range_in(
    store: &dyn ExprStore,
    root: ExprId,
    min_allowed: u32,
    max_exclusive: u32,
) -> bool {
    let Some(root_node) = store.get_expr(root) else {
        return false;
    };
    if root_node.loose_bvar_range == 0 {
        return true;
    }
    let mut stack = vec![(root, 0u32)];
    let mut visited = FxHashSet::default();
    while let Some((e, depth)) = stack.pop() {
        let Some(node) = store.get_expr(e) else {
            return false;
        };
        if node.loose_bvar_range != u16::MAX && u32::from(node.loose_bvar_range) <= depth {
            continue;
        }
        if !visited.insert((e, depth)) {
            continue;
        }
        match node.tag {
            ExprTag::BVar => {
                if node.a >= depth {
                    let free_idx = node.a - depth;
                    if free_idx < min_allowed || free_idx >= max_exclusive {
                        return false;
                    }
                }
            }
            ExprTag::App => {
                stack.push((ExprId(node.a), depth));
                stack.push((ExprId(node.b), depth));
            }
            ExprTag::Lam | ExprTag::ForallE => {
                stack.push((ExprId(node.a), depth));
                match depth.checked_add(1) {
                    Some(nd) => stack.push((ExprId(node.b), nd)),
                    None => return false,
                }
            }
            ExprTag::LetE => {
                stack.push((ExprId(node.a), depth));
                stack.push((ExprId(node.b), depth));
                match depth.checked_add(1) {
                    Some(nd) => stack.push((ExprId(node.c), nd)),
                    None => return false,
                }
            }
            ExprTag::Proj => stack.push((ExprId(node.c), depth)),
            ExprTag::MData => stack.push((ExprId(node.a), depth)),
            ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
        }
    }
    true
}

/// `ExprStore`-generic strict structural alpha-equivalence comparator.
pub fn expr_strict_alpha_eq_in(store: &dyn ExprStore, a: ExprId, b: ExprId) -> bool {
    let mut stack = vec![(a, b)];
    let mut visited = FxHashSet::default();
    while let Some((e1, e2)) = stack.pop() {
        let Ok(e1) = strip_mdata_in(store, e1) else {
            return false;
        };
        let Ok(e2) = strip_mdata_in(store, e2) else {
            return false;
        };
        if e1 == e2 {
            continue;
        }
        if !visited.insert((e1, e2)) {
            continue;
        }
        let (Some(n1), Some(n2)) = (store.get_expr(e1), store.get_expr(e2)) else {
            return false;
        };
        if n1.tag != n2.tag {
            return false;
        }
        match n1.tag {
            ExprTag::BVar | ExprTag::FVar => {
                if n1.a != n2.a {
                    return false;
                }
            }
            ExprTag::Sort => {
                if !level_struct_eq_in(store, LevelId(n1.a), LevelId(n2.a)) {
                    return false;
                }
            }
            ExprTag::Const => {
                if n1.a != n2.a || n1.c != n2.c {
                    return false;
                }
                let (Some(ls1), Some(ls2)) =
                    (store.get_const_levels(e1), store.get_const_levels(e2))
                else {
                    return false;
                };
                if ls1.len() != ls2.len() {
                    return false;
                }
                for (&l1, &l2) in ls1.iter().zip(ls2.iter()) {
                    if !level_struct_eq_in(store, l1, l2) {
                        return false;
                    }
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                // Deliberately ignore `n1.c` / `n2.c` (`ColdBinder`: binder name & BinderInfo).
                stack.push((ExprId(n1.a), ExprId(n2.a)));
                stack.push((ExprId(n1.b), ExprId(n2.b)));
            }
            ExprTag::LetE => {
                stack.push((ExprId(n1.a), ExprId(n2.a)));
                stack.push((ExprId(n1.b), ExprId(n2.b)));
                stack.push((ExprId(n1.c), ExprId(n2.c)));
            }
            ExprTag::LitNat => {
                if n1.c == 0 && n2.c == 0 {
                    if n1.a != n2.a || n1.b != n2.b {
                        return false;
                    }
                } else if n1.c > 0 && n2.c > 0 {
                    let (Some(b1), Some(b2)) = (store.get_bignat(e1), store.get_bignat(e2)) else {
                        return false;
                    };
                    if b1 != b2 {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            ExprTag::LitStr => {
                let (Some(s1), Some(s2)) = (store.get_str(e1), store.get_str(e2)) else {
                    return false;
                };
                if s1 != s2 {
                    return false;
                }
            }
            ExprTag::Proj => {
                if n1.a != n2.a || n1.b != n2.b {
                    return false;
                }
                stack.push((ExprId(n1.c), ExprId(n2.c)));
            }
            ExprTag::MData => unreachable!("MData already stripped"),
        }
    }
    true
}

fn describe_expr_head(arena: &GlobalArena, pool: &ExprPool<'_>, e: ExprId) -> String {
    let e = strip_mdata_in(pool, e).unwrap_or(e);
    let Some(n) = pool.get_expr(e) else {
        return format!("OOB({})", e.0);
    };
    match n.tag {
        ExprTag::BVar => format!("BVar(#{})", n.a),
        ExprTag::FVar => format!("FVar({})", n.a),
        ExprTag::Sort => format!("Sort({:?})", pool.get_level(LevelId(n.a))),
        ExprTag::Const => {
            let ls = pool.get_const_levels(e).unwrap_or(&[]);
            format!("Const({}, ls={})", name_to_string(arena, NameId(n.a)), ls.len())
        }
        ExprTag::App => "App".into(),
        ExprTag::Lam => "Lam".into(),
        ExprTag::ForallE => "ForallE".into(),
        ExprTag::LetE => "LetE".into(),
        ExprTag::LitNat => "LitNat".into(),
        ExprTag::LitStr => "LitStr".into(),
        ExprTag::Proj => format!("Proj({}, #{})", name_to_string(arena, NameId(n.a)), n.b),
        ExprTag::MData => "MData".into(),
    }
}

fn describe_first_diff(
    arena: &GlobalArena,
    pool: &mut ExprPool<'_>,
    a: ExprId,
    b: ExprId,
) -> String {
    let mut stack: Vec<(String, ExprId, ExprId)> = vec![(String::new(), a, b)];
    let mut visited = FxHashSet::default();
    while let Some((path, e1, e2)) = stack.pop() {
        let Ok(e1) = strip_mdata_in(pool, e1) else {
            return format!("at [{path}]: invalid lhs {}", e1.0);
        };
        let Ok(e2) = strip_mdata_in(pool, e2) else {
            return format!("at [{path}]: invalid rhs {}", e2.0);
        };
        if e1 == e2 || !visited.insert((e1, e2)) {
            continue;
        }
        let (Some(n1), Some(n2)) = (pool.get_expr(e1), pool.get_expr(e2)) else {
            return format!("at [{path}]: missing node");
        };
        if n1.tag != n2.tag {
            return format!(
                "at [{path}]: tag {} != {}",
                describe_expr_head(arena, pool, e1),
                describe_expr_head(arena, pool, e2)
            );
        }
        match n1.tag {
            ExprTag::BVar | ExprTag::FVar => {
                if n1.a != n2.a {
                    return format!(
                        "at [{path}]: {} != {}",
                        describe_expr_head(arena, pool, e1),
                        describe_expr_head(arena, pool, e2)
                    );
                }
            }
            ExprTag::Sort => {
                if !pool.levels.is_equiv(LevelId(n1.a), LevelId(n2.a)) {
                    return format!(
                        "at [{path}]: {} != {}",
                        describe_expr_head(arena, pool, e1),
                        describe_expr_head(arena, pool, e2)
                    );
                }
            }
            ExprTag::Const => {
                let ls1: Vec<LevelId> = pool.get_const_levels(e1).unwrap_or(&[]).to_vec();
                let ls2: Vec<LevelId> = pool.get_const_levels(e2).unwrap_or(&[]).to_vec();
                if n1.a != n2.a || ls1.len() != ls2.len() || !pool.levels.is_equiv_slice(&ls1, &ls2) {
                    return format!(
                        "at [{path}]: {} != {}",
                        describe_expr_head(arena, pool, e1),
                        describe_expr_head(arena, pool, e2)
                    );
                }
            }
            ExprTag::App => {
                stack.push((format!("{path}.arg"), ExprId(n1.b), ExprId(n2.b)));
                stack.push((format!("{path}.fn"), ExprId(n1.a), ExprId(n2.a)));
            }
            ExprTag::Lam | ExprTag::ForallE => {
                stack.push((format!("{path}.body"), ExprId(n1.b), ExprId(n2.b)));
                stack.push((format!("{path}.dom"), ExprId(n1.a), ExprId(n2.a)));
            }
            ExprTag::LetE => {
                stack.push((format!("{path}.body"), ExprId(n1.c), ExprId(n2.c)));
                stack.push((format!("{path}.val"), ExprId(n1.b), ExprId(n2.b)));
                stack.push((format!("{path}.ty"), ExprId(n1.a), ExprId(n2.a)));
            }
            ExprTag::Proj => {
                if n1.a != n2.a || n1.b != n2.b {
                    return format!(
                        "at [{path}]: {} != {}",
                        describe_expr_head(arena, pool, e1),
                        describe_expr_head(arena, pool, e2)
                    );
                }
                stack.push((format!("{path}.struct"), ExprId(n1.c), ExprId(n2.c)));
            }
            ExprTag::LitNat | ExprTag::LitStr | ExprTag::MData => {}
        }
    }
    "unknown diff".into()
}

/// Strict structural alpha-equivalence comparator (strips `MData`, ignores binder names and
/// `BinderInfo`, performs **ZERO** beta/zeta/delta/iota/proof-irrelevance reductions!).
///
/// **CRITICAL SECURITY ROLE**: Used to compare exported `RecursorInfo.ty` and `RecursorRule.rhs`
/// against kernel-synthesized recursors, completely defeating proof-irrelevance poisoning attacks:
/// - `bad/bugs/rec-type-proof-irrel.ndjson`
/// - `bad/bugs/rec-rule-proof-irrel.ndjson`
/// - `bad/bugs/rec-rule-proof-irrel-nested.ndjson`
/// - `bad/bugs/rec-rule-wrong-arg.ndjson`
/// - `bad/bugs/unit-rec-rule.ndjson`
/// - `bad/bugs/nat-rec-rules.ndjson`
/// - `bad/bugs/nested-name-capture.ndjson`
pub fn expr_strict_alpha_eq(arena: &GlobalArena, a: ExprId, b: ExprId) -> bool {
    expr_strict_alpha_eq_in(arena, a, b)
}

/// Strict structural alpha-equivalence comparator using `LevelPool::is_equiv` for
/// universe levels (strips `MData`, ignores binder names and `BinderInfo`, performs
/// **ZERO** beta/zeta/delta/iota/proof-irrelevance reductions!).
pub fn expr_strict_alpha_eq_with_levels(
    pool: &mut ExprPool<'_>,
    a: ExprId,
    b: ExprId,
) -> bool {
    let mut stack = vec![(a, b)];
    let mut visited = FxHashSet::default();
    while let Some((e1, e2)) = stack.pop() {
        let Ok(e1) = strip_mdata_in(pool, e1) else {
            return false;
        };
        let Ok(e2) = strip_mdata_in(pool, e2) else {
            return false;
        };
        if e1 == e2 {
            continue;
        }
        if !visited.insert((e1, e2)) {
            continue;
        }
        let (Some(n1), Some(n2)) = (pool.get_expr(e1), pool.get_expr(e2)) else {
            return false;
        };
        if n1.tag != n2.tag {
            return false;
        }
        match n1.tag {
            ExprTag::BVar | ExprTag::FVar => {
                if n1.a != n2.a {
                    return false;
                }
            }
            ExprTag::Sort => {
                if !pool.levels.is_equiv(LevelId(n1.a), LevelId(n2.a)) {
                    return false;
                }
            }
            ExprTag::Const => {
                if n1.a != n2.a || n1.c != n2.c {
                    return false;
                }
                let (Some(ls1), Some(ls2)) = (pool.get_const_levels(e1), pool.get_const_levels(e2))
                else {
                    return false;
                };
                if ls1.len() != ls2.len() {
                    return false;
                }
                let ls1: Vec<LevelId> = ls1.to_vec();
                let ls2: Vec<LevelId> = ls2.to_vec();
                if !pool.levels.is_equiv_slice(&ls1, &ls2) {
                    return false;
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.push((ExprId(n1.a), ExprId(n2.a)));
                stack.push((ExprId(n1.b), ExprId(n2.b)));
            }
            ExprTag::LetE => {
                stack.push((ExprId(n1.a), ExprId(n2.a)));
                stack.push((ExprId(n1.b), ExprId(n2.b)));
                stack.push((ExprId(n1.c), ExprId(n2.c)));
            }
            ExprTag::LitNat => {
                if n1.c == 0 && n2.c == 0 {
                    if n1.a != n2.a || n1.b != n2.b {
                        return false;
                    }
                } else if n1.c > 0 && n2.c > 0 {
                    let (Some(b1), Some(b2)) = (pool.get_bignat(e1), pool.get_bignat(e2)) else {
                        return false;
                    };
                    if b1 != b2 {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            ExprTag::LitStr => {
                let (Some(s1), Some(s2)) = (pool.get_str(e1), pool.get_str(e2)) else {
                    return false;
                };
                if s1 != s2 {
                    return false;
                }
            }
            ExprTag::Proj => {
                if n1.a != n2.a || n1.b != n2.b {
                    return false;
                }
                stack.push((ExprId(n1.c), ExprId(n2.c)));
            }
            ExprTag::MData => unreachable!("MData already stripped"),
        }
    }
    true
}

// ============================================================================
// Block Integrity & `all` Anti-Forgery Validation (§1)
// ============================================================================

/// Validates structural integrity, namespace freshness/uniqueness, `all` consistency,
/// level parameter distinctness & closure, and constructor grouping of an atomic inductive block.
///
/// Directly blocks:
/// - `bad/bugs/inductive-forged-all.ndjson`
/// - `bad/bugs/inductive-split-all.ndjson`
/// - `bad/bugs/orphan-rec.ndjson`
/// - `bad/other/orphan-ctor.ndjson`
/// - `bad/other/inductive-undeclared-universe.ndjson`
/// - `bad/tutorial/048_inductLevelParam.ndjson`
/// - `bad/tutorial/133..139` (duplicate ind/ctor/rec names)
pub fn validate_inductive_block_structure(
    arena: &GlobalArena,
    block: &InductiveBlockRef<'_>,
    is_declared: impl Fn(NameId) -> bool,
) -> Result<(), PositivityError> {
    if block.types.is_empty() {
        return Err(PositivityError::EmptyInductiveBlock);
    }

    let block_names: Box<[NameId]> = block.types.iter().map(|t| t.name).collect();
    let expected_lps = &block.types[0].level_params;
    let expected_num_params = block.types[0].num_params;

    // 1. Check level_params uniqueness on the block's first type.
    check_no_dup_level_params(block.types[0].name, expected_lps)?;

    let mut seen_names = FxHashSet::default();
    let mut ind_map: FxHashMap<NameId, &InductiveInfo> = FxHashMap::default();

    // 2. Validate every InductiveInfo in `types`.
    for ind in block.types {
        if is_declared(ind.name) {
            return Err(PositivityError::NameAlreadyDeclared(ind.name));
        }
        if !seen_names.insert(ind.name) {
            return Err(PositivityError::DuplicateName(ind.name));
        }
        if ind.all.as_ref() != block_names.as_ref() {
            return Err(PositivityError::ForgedOrMismatchedAll {
                decl: ind.name,
                expected: block_names.clone(),
                actual: ind.all.clone(),
            });
        }
        if ind.level_params.as_ref() != expected_lps.as_ref() {
            return Err(PositivityError::LevelParamsMismatch { decl: ind.name });
        }
        if ind.num_params != expected_num_params {
            return Err(PositivityError::ParamCountMismatch {
                decl: ind.name,
                expected: expected_num_params,
                actual: ind.num_params,
            });
        }
        check_expr_level_params_closed(arena, ind.ty, &ind.level_params).map_err(|e| match e {
            PositivityError::UndeclaredLevelParam { param, .. } => {
                PositivityError::UndeclaredLevelParam {
                    decl: ind.name,
                    param,
                }
            }
            other @ PositivityError::EmptyInductiveBlock | other @ PositivityError::DuplicateName(_) | other @ PositivityError::NameAlreadyDeclared(_) | other @ PositivityError::ForgedOrMismatchedAll { .. } | other @ PositivityError::DuplicateLevelParam { .. } | other @ PositivityError::LevelParamsMismatch { .. } | other @ PositivityError::ParamCountMismatch { .. } | other @ PositivityError::NonSortResult { .. } | other @ PositivityError::CtorUnknownInductive { .. } | other @ PositivityError::CtorListMismatch { .. } | other @ PositivityError::CtorIndexMismatch { .. } | other @ PositivityError::CtorTooFewParams { .. } | other @ PositivityError::CtorFieldCountMismatch { .. } | other @ PositivityError::CtorResultWrongHead { .. } | other @ PositivityError::CtorResultWrongLevels { .. } | other @ PositivityError::CtorResultWrongArity { .. } | other @ PositivityError::CtorResultWrongParam { .. } | other @ PositivityError::InductiveInIndex { .. } | other @ PositivityError::NegativeOccurrence { .. } | other @ PositivityError::NonPositiveOccurrence { .. } | other @ PositivityError::NestedInductiveInvalid { .. } | other @ PositivityError::NestedParamDependsOnLocal { .. } | other @ PositivityError::UniverseConstraintViolation { .. } | other @ PositivityError::MetadataMismatch { .. } | other @ PositivityError::RecursorCountMismatch { .. } | other @ PositivityError::RecursorUnexpectedOrMissing { .. } | other @ PositivityError::RecursorRuleMismatch { .. } | other @ PositivityError::InvalidArenaRef(_) => other,
        })?;
        ind_map.insert(ind.name, ind);
    }

    // 3. Validate every ConstructorInfo in `ctors` and match per-type ctor sequences & cidx.
    let mut ctors_by_ind: FxHashMap<NameId, Vec<NameId>> = FxHashMap::default();
    for ctor in block.ctors {
        if is_declared(ctor.name) {
            return Err(PositivityError::NameAlreadyDeclared(ctor.name));
        }
        if !seen_names.insert(ctor.name) {
            return Err(PositivityError::DuplicateName(ctor.name));
        }
        let Some(&parent_ind) = ind_map.get(&ctor.indep_ind) else {
            return Err(PositivityError::CtorUnknownInductive {
                ctor: ctor.name,
                indep_ind: ctor.indep_ind,
            });
        };
        if ctor.level_params.as_ref() != parent_ind.level_params.as_ref() {
            return Err(PositivityError::LevelParamsMismatch { decl: ctor.name });
        }
        if ctor.num_params != parent_ind.num_params {
            return Err(PositivityError::ParamCountMismatch {
                decl: ctor.name,
                expected: parent_ind.num_params,
                actual: ctor.num_params,
            });
        }
        let list = ctors_by_ind.entry(ctor.indep_ind).or_default();
        let expected_cidx = list.len() as u32;
        if ctor.cidx != expected_cidx {
            return Err(PositivityError::CtorIndexMismatch {
                ctor: ctor.name,
                expected: expected_cidx,
                actual: ctor.cidx,
            });
        }
        list.push(ctor.name);
        check_expr_level_params_closed(arena, ctor.ty, &ctor.level_params).map_err(|e| match e {
            PositivityError::UndeclaredLevelParam { param, .. } => {
                PositivityError::UndeclaredLevelParam {
                    decl: ctor.name,
                    param,
                }
            }
            other @ PositivityError::EmptyInductiveBlock | other @ PositivityError::DuplicateName(_) | other @ PositivityError::NameAlreadyDeclared(_) | other @ PositivityError::ForgedOrMismatchedAll { .. } | other @ PositivityError::DuplicateLevelParam { .. } | other @ PositivityError::LevelParamsMismatch { .. } | other @ PositivityError::ParamCountMismatch { .. } | other @ PositivityError::NonSortResult { .. } | other @ PositivityError::CtorUnknownInductive { .. } | other @ PositivityError::CtorListMismatch { .. } | other @ PositivityError::CtorIndexMismatch { .. } | other @ PositivityError::CtorTooFewParams { .. } | other @ PositivityError::CtorFieldCountMismatch { .. } | other @ PositivityError::CtorResultWrongHead { .. } | other @ PositivityError::CtorResultWrongLevels { .. } | other @ PositivityError::CtorResultWrongArity { .. } | other @ PositivityError::CtorResultWrongParam { .. } | other @ PositivityError::InductiveInIndex { .. } | other @ PositivityError::NegativeOccurrence { .. } | other @ PositivityError::NonPositiveOccurrence { .. } | other @ PositivityError::NestedInductiveInvalid { .. } | other @ PositivityError::NestedParamDependsOnLocal { .. } | other @ PositivityError::UniverseConstraintViolation { .. } | other @ PositivityError::MetadataMismatch { .. } | other @ PositivityError::RecursorCountMismatch { .. } | other @ PositivityError::RecursorUnexpectedOrMissing { .. } | other @ PositivityError::RecursorRuleMismatch { .. } | other @ PositivityError::InvalidArenaRef(_) => other,
        })?;
    }

    for ind in block.types {
        let actual = ctors_by_ind.get(&ind.name).map(Vec::as_slice).unwrap_or(&[]);
        if ind.ctors.as_ref() != actual {
            return Err(PositivityError::CtorListMismatch { ind: ind.name });
        }
    }

    // 4. Validate every RecursorInfo in `recs` (freshness, uniqueness, `all`, level closure).
    for rec in block.recs {
        if is_declared(rec.name) {
            return Err(PositivityError::NameAlreadyDeclared(rec.name));
        }
        if !seen_names.insert(rec.name) {
            return Err(PositivityError::DuplicateName(rec.name));
        }
        if rec.all.as_ref() != block_names.as_ref() {
            return Err(PositivityError::ForgedOrMismatchedAll {
                decl: rec.name,
                expected: block_names.clone(),
                actual: rec.all.clone(),
            });
        }
        check_no_dup_level_params(rec.name, &rec.level_params)?;
        check_expr_level_params_closed(arena, rec.ty, &rec.level_params).map_err(|e| match e {
            PositivityError::UndeclaredLevelParam { param, .. } => {
                PositivityError::UndeclaredLevelParam {
                    decl: rec.name,
                    param,
                }
            }
            other @ PositivityError::EmptyInductiveBlock | other @ PositivityError::DuplicateName(_) | other @ PositivityError::NameAlreadyDeclared(_) | other @ PositivityError::ForgedOrMismatchedAll { .. } | other @ PositivityError::DuplicateLevelParam { .. } | other @ PositivityError::LevelParamsMismatch { .. } | other @ PositivityError::ParamCountMismatch { .. } | other @ PositivityError::NonSortResult { .. } | other @ PositivityError::CtorUnknownInductive { .. } | other @ PositivityError::CtorListMismatch { .. } | other @ PositivityError::CtorIndexMismatch { .. } | other @ PositivityError::CtorTooFewParams { .. } | other @ PositivityError::CtorFieldCountMismatch { .. } | other @ PositivityError::CtorResultWrongHead { .. } | other @ PositivityError::CtorResultWrongLevels { .. } | other @ PositivityError::CtorResultWrongArity { .. } | other @ PositivityError::CtorResultWrongParam { .. } | other @ PositivityError::InductiveInIndex { .. } | other @ PositivityError::NegativeOccurrence { .. } | other @ PositivityError::NonPositiveOccurrence { .. } | other @ PositivityError::NestedInductiveInvalid { .. } | other @ PositivityError::NestedParamDependsOnLocal { .. } | other @ PositivityError::UniverseConstraintViolation { .. } | other @ PositivityError::MetadataMismatch { .. } | other @ PositivityError::RecursorCountMismatch { .. } | other @ PositivityError::RecursorUnexpectedOrMissing { .. } | other @ PositivityError::RecursorRuleMismatch { .. } | other @ PositivityError::InvalidArenaRef(_) => other,
        })?;
        for rule in &rec.rules {
            check_expr_level_params_closed(arena, rule.rhs, &rec.level_params).map_err(
                |e| match e {
                    PositivityError::UndeclaredLevelParam { param, .. } => {
                        PositivityError::UndeclaredLevelParam {
                            decl: rec.name,
                            param,
                        }
                    }
                    other @ PositivityError::EmptyInductiveBlock | other @ PositivityError::DuplicateName(_) | other @ PositivityError::NameAlreadyDeclared(_) | other @ PositivityError::ForgedOrMismatchedAll { .. } | other @ PositivityError::DuplicateLevelParam { .. } | other @ PositivityError::LevelParamsMismatch { .. } | other @ PositivityError::ParamCountMismatch { .. } | other @ PositivityError::NonSortResult { .. } | other @ PositivityError::CtorUnknownInductive { .. } | other @ PositivityError::CtorListMismatch { .. } | other @ PositivityError::CtorIndexMismatch { .. } | other @ PositivityError::CtorTooFewParams { .. } | other @ PositivityError::CtorFieldCountMismatch { .. } | other @ PositivityError::CtorResultWrongHead { .. } | other @ PositivityError::CtorResultWrongLevels { .. } | other @ PositivityError::CtorResultWrongArity { .. } | other @ PositivityError::CtorResultWrongParam { .. } | other @ PositivityError::InductiveInIndex { .. } | other @ PositivityError::NegativeOccurrence { .. } | other @ PositivityError::NonPositiveOccurrence { .. } | other @ PositivityError::NestedInductiveInvalid { .. } | other @ PositivityError::NestedParamDependsOnLocal { .. } | other @ PositivityError::UniverseConstraintViolation { .. } | other @ PositivityError::MetadataMismatch { .. } | other @ PositivityError::RecursorCountMismatch { .. } | other @ PositivityError::RecursorUnexpectedOrMissing { .. } | other @ PositivityError::RecursorRuleMismatch { .. } | other @ PositivityError::InvalidArenaRef(_) => other,
                },
            )?;
        }
    }

    Ok(())
}

fn check_no_dup_level_params(decl: NameId, lps: &[NameId]) -> Result<(), PositivityError> {
    let mut seen = FxHashSet::default();
    for &p in lps {
        if !seen.insert(p) {
            return Err(PositivityError::DuplicateLevelParam { decl, param: p });
        }
    }
    Ok(())
}

// ============================================================================
// Strict Positivity Checker (Mutual + Reflexive + Nested) (§3, §4)
// ============================================================================

/// `ExprStore`-generic `check_valid_ind_app`.
pub fn check_valid_ind_app_in(
    store: &dyn ExprStore,
    expr: ExprId,
    ctx: &InductiveCheckCtx<'_>,
    ctor_name: NameId,
    expected_head: Option<NameId>,
    param_depth: u32,
) -> Result<(NameId, Vec<ExprId>), PositivityError> {
    let (head, args) = unwrap_app_spine_in(store, expr)?;
    let Some(hnode) = store.get_expr(head) else {
        return Err(PositivityError::InvalidArenaRef(format!(
            "ExprId({}) out of bounds",
            head.0
        )));
    };
    if hnode.tag != ExprTag::Const {
        return match expected_head {
            Some(exp) => Err(PositivityError::CtorResultWrongHead {
                ctor: ctor_name,
                expected: exp,
                actual: None,
            }),
            None => Err(PositivityError::NonPositiveOccurrence {
                ctor: ctor_name,
                expr,
            }),
        };
    }

    let head_name = NameId(hnode.a);
    match expected_head {
        Some(exp) if head_name != exp => {
            return Err(PositivityError::CtorResultWrongHead {
                ctor: ctor_name,
                expected: exp,
                actual: Some(head_name),
            });
        }
        None if !ctx.all_inds.contains(&head_name) => {
            return Err(PositivityError::NonPositiveOccurrence {
                ctor: ctor_name,
                expr,
            });
        }
        _ => {}
    }

    // Check universe arguments match `ctx.level_params` in exact order.
    let Some(ls) = store.get_const_levels(head) else {
        return Err(PositivityError::InvalidArenaRef("cold_levels out of bounds".into()));
    };
    if ls.len() != ctx.level_params.len() {
        return Err(PositivityError::CtorResultWrongLevels { ctor: ctor_name });
    }
    for (&lvl, &expected_p) in ls.iter().zip(ctx.level_params.iter()) {
        match store.get_level(lvl) {
            Some(LevelNode::Param(p)) if p == expected_p => {}
            _ => return Err(PositivityError::CtorResultWrongLevels { ctor: ctor_name }),
        }
    }

    // Check total arity: `num_params + num_indices(head_name)`.
    let num_indices = ctx.num_indices_by_ind.get(&head_name).copied().unwrap_or(0);
    let expected_arity = (ctx.num_params as usize).saturating_add(num_indices as usize);
    if args.len() != expected_arity {
        return Err(PositivityError::CtorResultWrongArity {
            ctor: ctor_name,
            expected: expected_arity,
            actual: args.len(),
        });
    }

    // Check first `num_params` arguments are exact parameter BVars `#(param_depth - 1 - j)`.
    if param_depth < ctx.num_params {
        return Err(PositivityError::CtorTooFewParams {
            ctor: ctor_name,
            expected: ctx.num_params,
            actual: param_depth,
        });
    }
    for j in 0..ctx.num_params {
        let want_bvar = param_depth - 1 - j;
        let arg = strip_mdata_in(store, args[j as usize])?;
        let Some(anode) = store.get_expr(arg) else {
            return Err(PositivityError::InvalidArenaRef("arg out of bounds".into()));
        };
        if anode.tag != ExprTag::BVar || anode.a != want_bvar {
            return Err(PositivityError::CtorResultWrongParam {
                ctor: ctor_name,
                param_pos: j,
            });
        }
    }

    // Check index arguments do NOT syntactically contain any inductive from `ctx.all_inds`.
    let index_args = args[ctx.num_params as usize..].to_vec();
    for &idx_arg in &index_args {
        if has_const_occ_in(store, idx_arg, ctx.all_inds) {
            return Err(PositivityError::InductiveInIndex {
                ctor: ctor_name,
                expr: idx_arg,
            });
        }
    }

    Ok((head_name, index_args))
}

pub fn check_valid_ind_app(
    arena: &GlobalArena,
    expr: ExprId,
    ctx: &InductiveCheckCtx<'_>,
    ctor_name: NameId,
    expected_head: Option<NameId>,
    param_depth: u32,
) -> Result<(NameId, Vec<ExprId>), PositivityError> {
    check_valid_ind_app_in(arena, expr, ctx, ctor_name, expected_head, param_depth)
}

/// Checks strict positivity of a single constructor field type `arg_ty` (explicit loop over `ForallE`).
///
/// Exact Lean 4 `inductive.cpp::check_positivity` semantics:
/// 1. `t = strip_mdata(oracle.whnf(cur))` (allows `055`/`119`/`120` reducible positive occurrences).
/// 2. If `!has_const_occ(t, all_inds)` => `NonRecursive`.
/// 3. If `t` is `ForallE(dom, body)`:
///    - **WITHOUT calling `whnf` on `dom`**: if `has_const_occ(dom, all_inds)` => `NegativeOccurrence`!
///      (Blocks `054_indNeg`, `057_indNegReducible`, `117_reflOccLeft`, `inductive-split-all`!)
///    - Advance into `body` with `depth += 1`, `under_forall = true`.
/// 4. Otherwise:
///    - If head is in `all_inds`: validate via `check_valid_ind_app` (blocks `118_reflOccInIndex`!).
///    - Else try nested inductive occurrence via `oracle.lookup_external_inductive`:
///      - External inductive must exist and respect safety (`!outer.is_unsafe || ctx.is_unsafe`),
///      - Exact level & arg arity,
///      - NO `all_inds` occurrence in `outer`'s index args,
///      - Every param arg of `outer` depends ONLY on outer block's `num_params` params (no local fields/∀s!),
///      - Every param position containing `all_inds` must be strictly positive in `outer`!
///    - Otherwise => `NonPositiveOccurrence` (blocks stuck recursors like `rec-missing-ih`!).
pub fn check_arg_positivity<O: InductiveOracle>(
    arena: &GlobalArena,
    oracle: &mut O,
    arg_ty: ExprId,
    ctx: &InductiveCheckCtx<'_>,
    ctor_name: NameId,
    initial_param_depth: u32,
) -> Result<PositivityOutcome, PositivityError> {
    check_arg_positivity_impl(arena, oracle, arg_ty, ctx, ctor_name, initial_param_depth, false)
}

fn check_arg_positivity_impl<O: InductiveOracle>(
    arena: &GlobalArena,
    oracle: &mut O,
    arg_ty: ExprId,
    ctx: &InductiveCheckCtx<'_>,
    ctor_name: NameId,
    initial_param_depth: u32,
    initial_allow_lam: bool,
) -> Result<PositivityOutcome, PositivityError> {
    let limit = arena.expr_hot.len().saturating_add(100_000);
    // Explicit heap work stack for nested inductive parameter verification (zero OS stack recursion).
    let mut work: Vec<(ExprId, u32, bool)> = Vec::new();
    work.push((arg_ty, initial_param_depth, initial_allow_lam));
    let mut top_outcome: Option<PositivityOutcome> = None;
    let mut visited_nested: Option<FxHashSet<(ExprId, u32)>> = None;
    let mut nested_checks: usize = 0;

    while let Some((start_expr, start_depth, start_allow_lam)) = work.pop() {
        let is_top = top_outcome.is_none();
        if !is_top {
            nested_checks += 1;
            if nested_checks == 16 {
                visited_nested = Some(FxHashSet::default());
            }
            if let Some(ref mut vis) = visited_nested {
                if !vis.insert((start_expr, start_depth)) {
                    continue;
                }
            }
        }

        let mut cur = start_expr;
        let mut depth = start_depth;
        let mut under_forall = false;
        let mut allow_lam = start_allow_lam;
        let mut item_done = false;

        for _ in 0..limit {
            let w = oracle.whnf(cur);
            let (t, node, has_occ) = {
                let store = OracleStore(arena, oracle);
                let t = strip_mdata_in(&store, w)?;
                let has_occ = has_const_occ_in(&store, t, ctx.all_inds);
                let node = store.get_expr(t);
                (t, node, has_occ)
            };
            if !has_occ {
                if is_top {
                    top_outcome = Some(PositivityOutcome::NonRecursive);
                }
                item_done = true;
                break;
            }
            let Some(node) = node else {
                return Err(PositivityError::InvalidArenaRef(format!(
                    "ExprId({}) out of bounds",
                    t.0
                )));
            };
            if node.tag == ExprTag::ForallE {
                let dom = ExprId(node.a);
                let body = ExprId(node.b);
                // CRITICAL: Syntactic check on `dom` WITHOUT calling `whnf` (blocks `057_indNegReducible`!).
                if has_const_occ_in(&OracleStore(arena, oracle), dom, ctx.all_inds) {
                    return Err(PositivityError::NegativeOccurrence {
                        ctor: ctor_name,
                        expr: dom,
                    });
                }
                cur = body;
                depth = depth.saturating_add(1);
                under_forall = true;
                allow_lam = false;
                continue;
            }
            if allow_lam && node.tag == ExprTag::Lam {
                // Type-level lambda parameter passed to a nested inductive (e.g. `fun _ => T` in `Std.TreeMap.Raw`).
                cur = ExprId(node.b);
                depth = depth.saturating_add(1);
                continue;
            }

            // Not a ForallE and contains an occurrence of `ctx.all_inds`.
            let (_head, args, hnode, inst_levels) = {
                let store = OracleStore(arena, oracle);
                let (head, args) = unwrap_app_spine_in(&store, t)?;
                let hnode = store.get_expr(head);
                let inst_levels: Box<[LevelId]> = store
                    .get_const_levels(head)
                    .map(|s| s.to_vec().into_boxed_slice())
                    .unwrap_or_else(|| Box::new([]));
                (head, args, hnode, inst_levels)
            };
            let Some(hnode) = hnode else {
                return Err(PositivityError::InvalidArenaRef("head out of bounds".into()));
            };
            if hnode.tag != ExprTag::Const {
                return Err(PositivityError::NonPositiveOccurrence {
                    ctor: ctor_name,
                    expr: t,
                });
            }
            let head_name = NameId(hnode.a);

            // Case A: Direct / mutual recursive occurrence (`head_name ∈ ctx.all_inds`).
            if ctx.all_inds.contains(&head_name) {
                let (target, _) = check_valid_ind_app_in(
                    &OracleStore(arena, oracle),
                    t,
                    ctx,
                    ctor_name,
                    None,
                    depth,
                )?;
                if is_top {
                    top_outcome = Some(PositivityOutcome::Recursive {
                        target,
                        reflexive: under_forall,
                    });
                }
                item_done = true;
                break;
            }

            // Case B: Nested inductive occurrence (`head_name` is an external inductive in env).
            let Some(outer) = oracle.lookup_external_inductive(head_name) else {
                return Err(PositivityError::NonPositiveOccurrence {
                    ctor: ctor_name,
                    expr: t,
                });
            };
            if outer.is_unsafe && !ctx.is_unsafe {
                return Err(PositivityError::NestedInductiveInvalid {
                    ctor: ctor_name,
                    outer_ind: head_name,
                    detail: "safe inductive cannot nest inside unsafe inductive".into(),
                });
            }
            if inst_levels.len() != outer.level_params.len() {
                return Err(PositivityError::NestedInductiveInvalid {
                    ctor: ctor_name,
                    outer_ind: head_name,
                    detail: format!(
                        "expected {} universe args, got {}",
                        outer.level_params.len(),
                        inst_levels.len()
                    ),
                });
            }
            let expected_arity = (outer.num_params as usize).saturating_add(outer.num_indices as usize);
            if args.len() != expected_arity {
                return Err(PositivityError::NestedInductiveInvalid {
                    ctor: ctor_name,
                    outer_ind: head_name,
                    detail: format!("expected {expected_arity} args, got {}", args.len()),
                });
            }

            // Indices of the external nested inductive MUST NOT mention `ctx.all_inds`.
            {
                let store = OracleStore(arena, oracle);
                for &idx_arg in &args[outer.num_params as usize..] {
                    if has_const_occ_in(&store, idx_arg, ctx.all_inds) {
                        return Err(PositivityError::InductiveInIndex {
                            ctor: ctor_name,
                            expr: idx_arg,
                        });
                    }
                }
            }

            // Nested parameter arguments may ONLY depend on the outer inductive's `num_params` params
            // (indices `[depth - ctx.num_params, depth)`), never on local fields or inner `∀` binders!
            let min_param_bvar = depth.saturating_sub(ctx.num_params);
            let param_args = &args[..outer.num_params as usize];
            let mut any_rec_param = false;
            let work_mark = work.len();
            for (p_idx, &p_arg) in param_args.iter().enumerate() {
                let (in_range, has_rec) = {
                    let store = OracleStore(arena, oracle);
                    (
                        all_loose_bvars_in_param_range_in(&store, p_arg, min_param_bvar, depth),
                        has_const_occ_in(&store, p_arg, ctx.all_inds),
                    )
                };
                if !in_range {
                    return Err(PositivityError::NestedParamDependsOnLocal {
                        ctor: ctor_name,
                        outer_ind: head_name,
                        param_pos: p_idx,
                    });
                }
                if has_rec {
                    any_rec_param = true;
                    // Check positive-param certificate if provided; conservative reject if negative/unknown.
                    match &outer.positive_params {
                        Some(flags) if flags.get(p_idx).copied().unwrap_or(false) => {
                            // Defer verification onto explicit heap work stack (zero OS stack recursion).
                            work.push((p_arg, depth, true));
                        }
                        Some(_) => {
                            return Err(PositivityError::NestedInductiveInvalid {
                                ctor: ctor_name,
                                outer_ind: head_name,
                                detail: format!(
                                    "external inductive {} uses param #{p_idx} non-positively",
                                    name_to_string(arena, head_name)
                                ),
                            });
                        }
                        None => {
                            return Err(PositivityError::NestedInductiveInvalid {
                                ctor: ctor_name,
                                outer_ind: head_name,
                                detail: format!(
                                    "missing positivity summary / expansion for external inductive {}",
                                    name_to_string(arena, head_name)
                                ),
                            });
                        }
                    }
                }
            }
            if !any_rec_param {
                return Err(PositivityError::NonPositiveOccurrence {
                    ctor: ctor_name,
                    expr: t,
                });
            }
            // Reverse newly pushed nested param checks so LIFO pop preserves left-to-right order.
            work[work_mark..].reverse();
            if is_top {
                top_outcome = Some(PositivityOutcome::NestedRecursive {
                    outer_ind: head_name,
                    inst_levels,
                    nested_param_args: param_args.to_vec().into_boxed_slice(),
                    field_depth: depth,
                    reflexive: under_forall,
                });
            }
            item_done = true;
            break;
        }

        if !item_done {
            return Err(PositivityError::InvalidArenaRef(
                "exceeded traversal bound in check_arg_positivity".into(),
            ));
        }
    }

    top_outcome.ok_or_else(|| {
        PositivityError::InvalidArenaRef("empty work stack in check_arg_positivity".into())
    })
}

/// Checks a single constructor's syntactic telescope, field count, return type, and strict positivity.
///
/// **CRITICAL**: Peels the constructor telescope **syntactically** (no outer `whnf`), matching
/// Lean 4 `inductive.cpp::check_intro_rules` and blocking `bad/tutorial/056_reduceCtorType.mk.ndjson`
/// and `bad/bugs/ctor-num-fields.ndjson`.
pub fn check_ctor_positivity<O: InductiveOracle>(
    arena: &GlobalArena,
    oracle: &mut O,
    ctor: &ConstructorInfo,
    ctx: &InductiveCheckCtx<'_>,
) -> Result<CtorAnalysis, PositivityError> {
    let (field_types, index_args, bare_index_bvars) = {
        let store = OracleStore(arena, oracle);
        // 1. Peel `ctx.num_params` syntactic `ForallE` binders for parameters.
        let mut cur = strip_mdata_in(&store, ctor.ty)?;
        for p in 0..ctx.num_params {
            let Some(node) = store.get_expr(cur) else {
                return Err(PositivityError::InvalidArenaRef(
                    "ctor param out of bounds".into(),
                ));
            };
            if node.tag != ExprTag::ForallE {
                return Err(PositivityError::CtorTooFewParams {
                    ctor: ctor.name,
                    expected: ctx.num_params,
                    actual: p,
                });
            }
            cur = strip_mdata_in(&store, ExprId(node.b))?;
        }

        // 2. Peel remaining syntactic `ForallE` binders as constructor fields.
        let mut field_types = Vec::new();
        let limit = arena.expr_hot.len().saturating_add(100_000);
        for _ in 0..limit {
            let Some(node) = store.get_expr(cur) else {
                return Err(PositivityError::InvalidArenaRef(
                    "ctor field out of bounds".into(),
                ));
            };
            if node.tag == ExprTag::ForallE {
                field_types.push(ExprId(node.a));
                cur = strip_mdata_in(&store, ExprId(node.b))?;
            } else {
                break;
            }
        }

        let true_num_fields = field_types.len() as u32;
        if true_num_fields != ctor.num_fields {
            return Err(PositivityError::CtorFieldCountMismatch {
                ctor: ctor.name,
                expected: true_num_fields,
                actual: ctor.num_fields,
            });
        }

        // 3. Validate constructor return type syntactically (NO outer `whnf`!).
        let ret_depth = ctx.num_params.saturating_add(true_num_fields);
        let (_head, index_args) = check_valid_ind_app_in(
            &store,
            cur,
            ctx,
            ctor.name,
            Some(ctor.indep_ind),
            ret_depth,
        )?;

        // Record which field BVars (`0 .. true_num_fields`) appear bare as an index argument
        // (required for exact subsingleton large-elim check: `good/076` vs `good/077`).
        let mut bare_index_bvars = FxHashSet::default();
        for &idx_arg in &index_args {
            let clean = strip_mdata_in(&store, idx_arg)?;
            if let Some(anode) = store.get_expr(clean) {
                if anode.tag == ExprTag::BVar && anode.a < true_num_fields {
                    bare_index_bvars.insert(anode.a);
                }
            }
        }

        (field_types, index_args, bare_index_bvars)
    };

    let true_num_fields = field_types.len() as u32;

    // 4. Check strict positivity of every field.
    let mut is_rec = false;
    let mut is_reflexive = false;
    let mut fields = Vec::with_capacity(field_types.len());
    for (idx, &fty) in field_types.iter().enumerate() {
        let field_depth = ctx.num_params.saturating_add(idx as u32);
        let outcome = check_arg_positivity(arena, oracle, fty, ctx, ctor.name, field_depth)?;
        match &outcome {
            PositivityOutcome::NonRecursive => {}
            PositivityOutcome::Recursive { reflexive, .. }
            | PositivityOutcome::NestedRecursive { reflexive, .. } => {
                is_rec = true;
                if *reflexive {
                    is_reflexive = true;
                }
            }
        }
        // At return type depth, field `idx` has de Bruijn index `true_num_fields - 1 - idx`.
        let field_bvar_at_ret = true_num_fields - 1 - (idx as u32);
        fields.push(CtorFieldAnalysis {
            field_idx: idx as u32,
            field_ty: fty,
            outcome,
            appears_directly_as_index: bare_index_bvars.contains(&field_bvar_at_ret),
        });
    }

    Ok(CtorAnalysis {
        ctor_name: ctor.name,
        indep_ind: ctor.indep_ind,
        num_fields: true_num_fields,
        is_rec,
        is_reflexive,
        fields,
        index_args,
    })
}

/// Checks universe constraint for a single constructor field type's universe `field_level`
/// against the inductive type's result universe `ind_level` (§2.2).
///
/// - If `level_is_zero(ind_level)` (`Prop`): ALWAYS permitted (impredicativity of `Prop`).
/// - Otherwise (including `Param(u)`!): requires `oracle.is_level_leq(field_level, ind_level)`.
///   Blocks `bad/tutorial/061_typeWithTooHighTypeField.mk.ndjson`.
pub fn check_field_universe_constraint<O: InductiveOracle>(
    arena: &GlobalArena,
    oracle: &O,
    ctor_name: NameId,
    field_idx: u32,
    field_level: LevelId,
    ind_level: LevelId,
) -> Result<(), PositivityError> {
    if level_is_zero_in(&OracleStore(arena, oracle), ind_level) {
        return Ok(());
    }
    if oracle.is_level_leq(arena, field_level, ind_level) {
        Ok(())
    } else {
        Err(PositivityError::UniverseConstraintViolation {
            ctor: ctor_name,
            field_idx,
            field_level,
            ind_level,
        })
    }
}

// ============================================================================
// Large Elimination (`can_elim_to_type`), `is_k`, and `StructureEtaInfo` (§5, §6, §7.3)
// ============================================================================

/// `ExprStore`-generic `can_elim_to_type`.
pub fn can_elim_to_type_in(
    store: &dyn ExprStore,
    ind_level: LevelId,
    num_types_in_block: usize,
    num_nested: u32,
    ctors_field_info: &[CtorElimSummary],
) -> bool {
    if level_is_not_zero_in(store, ind_level) {
        return true;
    }
    if num_types_in_block != 1 || num_nested > 0 {
        return false;
    }
    match ctors_field_info {
        [] => true,
        [single_ctor] => single_ctor
            .fields
            .iter()
            .all(|f| f.is_prop || f.appears_directly_as_index),
        _ => false,
    }
}

/// Determines whether an inductive type is permitted to eliminate into an arbitrary universe
/// `Sort u_elim` (`!elim_only_at_universe_zero`), matching `lean4/src/kernel/inductive.cpp`.
///
/// Exact rules:
/// 1. If `level_is_not_zero(ind_level)` (provably `Type _` for ALL universe assignments): `true`.
/// 2. Otherwise (`ind_level` may be `0`, including `Zero`, `Param(u)`, `IMax(_, 0)`, `IMax(_, u)`):
///    - Must be single non-nested inductive (`num_types_in_block == 1 && num_nested == 0`).
///    - 0 constructors (`False`, `PEmpty`) => `true`.
///    - 1 constructor (`True`, `Eq`, `And`, `Acc`, `PUnit`, `SortElimProp`) =>
///      `true` iff EVERY field is either `Prop` OR appears directly as a bare index arg!
///    - `>= 2` constructors (`Or`, `NewBool : Prop`, `MyBool.{u} : Sort u`) => `false`!
///      Blocks `bad/bugs/large-elim-param.ndjson` and `bad/bugs/large-elim-prop-bool.ndjson`!
pub fn can_elim_to_type(
    arena: &GlobalArena,
    ind_level: LevelId,
    num_types_in_block: usize,
    num_nested: u32,
    ctors_field_info: &[CtorElimSummary],
) -> bool {
    can_elim_to_type_in(
        arena,
        ind_level,
        num_types_in_block,
        num_nested,
        ctors_field_info,
    )
}

/// `ExprStore`-generic `compute_is_k`.
pub fn compute_is_k_in(
    store: &dyn ExprStore,
    ind_level: LevelId,
    num_types_in_block: usize,
    num_nested: u32,
    ctor_num_fields: &[u32],
) -> bool {
    level_is_zero_in(store, ind_level)
        && num_types_in_block == 1
        && num_nested == 0
        && ctor_num_fields.len() == 1
        && ctor_num_fields[0] == 0
}

/// Determines whether K-like reduction (`RecursorInfo.k == true`) is sound for an inductive type,
/// matching `lean4/src/kernel/inductive.cpp::is_k_target`.
///
/// `true` iff ALL 5 hold:
/// 1. `level_is_zero(ind_level)` (strictly `Prop` — note `PUnit.{u}` with `Param(u)` is `false`!)
/// 2. `num_types_in_block == 1`
/// 3. `num_nested == 0`
/// 4. `ctor_num_fields.len() == 1`
/// 5. `ctor_num_fields[0] == 0` (`True`, `Eq` => `true`; `And`, `Acc`, `Nat`, `Bool`, `False` => `false`!)
pub fn compute_is_k(
    arena: &GlobalArena,
    ind_level: LevelId,
    num_types_in_block: usize,
    num_nested: u32,
    ctor_num_fields: &[u32],
) -> bool {
    compute_is_k_in(
        arena,
        ind_level,
        num_types_in_block,
        num_nested,
        ctor_num_fields,
    )
}

/// `ExprStore`-generic `compute_structure_eta_info`.
pub fn compute_structure_eta_info_in(
    store: &dyn ExprStore,
    ind: &InductiveInfo,
    ctor_num_fields: Option<u32>,
    result_level: LevelId,
    computed_is_rec: bool,
    computed_num_nested: u32,
) -> StructureEtaInfo {
    let eligible = ind.all.len() == 1
        && computed_num_nested == 0
        && ind.ctors.len() == 1
        && ind.num_indices == 0
        && !computed_is_rec
        && !level_is_zero_in(store, result_level);
    let num_fields = ctor_num_fields.unwrap_or(0);
    StructureEtaInfo {
        eligible,
        ctor_name: if ind.ctors.len() == 1 {
            Some(ind.ctors[0])
        } else {
            None
        },
        num_params: ind.num_params,
        num_fields,
        is_unit_like: eligible && num_fields == 0,
    }
}

/// Computes `StructureEtaInfo` for Role 2 (`defeq.rs`).
pub fn compute_structure_eta_info(
    arena: &GlobalArena,
    ind: &InductiveInfo,
    ctor_num_fields: Option<u32>,
    result_level: LevelId,
    computed_is_rec: bool,
    computed_num_nested: u32,
) -> StructureEtaInfo {
    compute_structure_eta_info_in(
        arena,
        ind,
        ctor_num_fields,
        result_level,
        computed_is_rec,
        computed_num_nested,
    )
}

/// `ExprStore`-generic `build_and_verify_inductive_metadata`.
#[allow(clippy::too_many_arguments)]
pub fn build_and_verify_inductive_metadata_in(
    store: &dyn ExprStore,
    ind: &InductiveInfo,
    result_level: LevelId,
    computed_num_indices: u32,
    computed_num_nested: u32,
    computed_is_rec: bool,
    computed_is_reflexive: bool,
    ctors_elim: &[CtorElimSummary],
    ctor_num_fields: &[u32],
) -> Result<InductiveMetadata, PositivityError> {
    if ind.num_indices != computed_num_indices {
        return Err(PositivityError::MetadataMismatch {
            decl: ind.name,
            field: "num_indices",
            expected: computed_num_indices.to_string(),
            actual: ind.num_indices.to_string(),
        });
    }
    if ind.num_nested != computed_num_nested {
        return Err(PositivityError::MetadataMismatch {
            decl: ind.name,
            field: "num_nested",
            expected: computed_num_nested.to_string(),
            actual: ind.num_nested.to_string(),
        });
    }
    if ind.is_rec != computed_is_rec {
        return Err(PositivityError::MetadataMismatch {
            decl: ind.name,
            field: "is_rec",
            expected: computed_is_rec.to_string(),
            actual: ind.is_rec.to_string(),
        });
    }
    if ind.is_reflexive != computed_is_reflexive {
        return Err(PositivityError::MetadataMismatch {
            decl: ind.name,
            field: "is_reflexive",
            expected: computed_is_reflexive.to_string(),
            actual: ind.is_reflexive.to_string(),
        });
    }

    let num_types = ind.all.len();
    let is_prop = level_is_zero_in(store, result_level);
    let large_elim = can_elim_to_type_in(
        store,
        result_level,
        num_types,
        computed_num_nested,
        ctors_elim,
    );
    let is_k = compute_is_k_in(
        store,
        result_level,
        num_types,
        computed_num_nested,
        ctor_num_fields,
    );
    let single_nf = if ctor_num_fields.len() == 1 {
        Some(ctor_num_fields[0])
    } else {
        None
    };
    let structure_eta = compute_structure_eta_info_in(
        store,
        ind,
        single_nf,
        result_level,
        computed_is_rec,
        computed_num_nested,
    );

    Ok(InductiveMetadata {
        name: ind.name,
        level_params: ind.level_params.clone(),
        all: ind.all.clone(),
        ctors: ind.ctors.clone(),
        num_params: ind.num_params,
        num_indices: computed_num_indices,
        num_nested: computed_num_nested,
        result_level,
        is_rec: computed_is_rec,
        is_reflexive: computed_is_reflexive,
        is_prop,
        can_elim_to_type: large_elim,
        is_k,
        is_unsafe: ind.is_unsafe,
        structure_eta,
    })
}

/// Constructs a verified `InductiveMetadata` and validates that exported `InductiveInfo` flags
/// (`is_rec`, `is_reflexive`, `num_nested`, `num_indices`) match kernel-computed truth.
#[allow(clippy::too_many_arguments)]
pub fn build_and_verify_inductive_metadata(
    arena: &GlobalArena,
    ind: &InductiveInfo,
    result_level: LevelId,
    computed_num_indices: u32,
    computed_num_nested: u32,
    computed_is_rec: bool,
    computed_is_reflexive: bool,
    ctors_elim: &[CtorElimSummary],
    ctor_num_fields: &[u32],
) -> Result<InductiveMetadata, PositivityError> {
    build_and_verify_inductive_metadata_in(
        arena,
        ind,
        result_level,
        computed_num_indices,
        computed_num_nested,
        computed_is_rec,
        computed_is_reflexive,
        ctors_elim,
        ctor_num_fields,
    )
}

// ============================================================================
// Recursor Metadata & Rule Header Verification (§8)
// ============================================================================

/// Validates an exported `RecursorInfo`'s metadata fields (name, `all`, `level_params`, `k`,
/// `num_params`, `num_indices`, `num_motives`, `num_minors`, `is_unsafe`, and rule `(ctor, nfields)`)
/// against kernel-computed expectations.
///
/// Combine with `expr_strict_alpha_eq` on kernel-synthesized `rec.ty` and `rule.rhs` to block
/// ALL recursor forgery and proof-irrelevance poisoning attacks.
#[allow(clippy::too_many_arguments)]
pub fn validate_recursor_metadata(
    ind_meta: &InductiveMetadata,
    rec: &RecursorInfo,
    expected_name: NameId,
    is_primary: bool,
    expected_num_indices: u32,
    expected_num_motives: u32,
    expected_num_minors: u32,
    expected_ctors_nfields: &[(NameId, u32)],
) -> Result<(), PositivityError> {
    if rec.name != expected_name {
        return Err(PositivityError::RecursorUnexpectedOrMissing { name: rec.name });
    }
    if rec.all.as_ref() != ind_meta.all.as_ref() {
        return Err(PositivityError::ForgedOrMismatchedAll {
            decl: rec.name,
            expected: ind_meta.all.clone(),
            actual: rec.all.clone(),
        });
    }

    // Validate `level_params` wrt `can_elim_to_type` (blocks `large-elim-param`, `large-elim-prop-bool`!).
    if ind_meta.can_elim_to_type {
        if rec.level_params.len() != ind_meta.level_params.len() + 1 {
            return Err(PositivityError::MetadataMismatch {
                decl: rec.name,
                field: "level_params.len",
                expected: (ind_meta.level_params.len() + 1).to_string(),
                actual: rec.level_params.len().to_string(),
            });
        }
        let u_elim = rec.level_params[0];
        if ind_meta.level_params.contains(&u_elim)
            || rec.level_params[1..] != *ind_meta.level_params
        {
            return Err(PositivityError::LevelParamsMismatch { decl: rec.name });
        }
    } else if rec.level_params.as_ref() != ind_meta.level_params.as_ref() {
        return Err(PositivityError::MetadataMismatch {
            decl: rec.name,
            field: "level_params (elim_only_at_zero)",
            expected: format!("{} params (no elim universe)", ind_meta.level_params.len()),
            actual: format!("{} params", rec.level_params.len()),
        });
    }

    let expected_k = is_primary && ind_meta.is_k;
    if rec.k != expected_k {
        return Err(PositivityError::MetadataMismatch {
            decl: rec.name,
            field: "k",
            expected: expected_k.to_string(),
            actual: rec.k.to_string(),
        });
    }
    if rec.num_params != ind_meta.num_params {
        return Err(PositivityError::MetadataMismatch {
            decl: rec.name,
            field: "num_params",
            expected: ind_meta.num_params.to_string(),
            actual: rec.num_params.to_string(),
        });
    }
    if rec.num_indices != expected_num_indices {
        return Err(PositivityError::MetadataMismatch {
            decl: rec.name,
            field: "num_indices",
            expected: expected_num_indices.to_string(),
            actual: rec.num_indices.to_string(),
        });
    }
    if rec.num_motives != expected_num_motives {
        return Err(PositivityError::MetadataMismatch {
            decl: rec.name,
            field: "num_motives",
            expected: expected_num_motives.to_string(),
            actual: rec.num_motives.to_string(),
        });
    }
    if rec.num_minors != expected_num_minors {
        return Err(PositivityError::MetadataMismatch {
            decl: rec.name,
            field: "num_minors",
            expected: expected_num_minors.to_string(),
            actual: rec.num_minors.to_string(),
        });
    }
    if rec.is_unsafe != ind_meta.is_unsafe {
        return Err(PositivityError::MetadataMismatch {
            decl: rec.name,
            field: "is_unsafe",
            expected: ind_meta.is_unsafe.to_string(),
            actual: rec.is_unsafe.to_string(),
        });
    }

    // Validate rules array length, constructor alignment, and exact `nfields`.
    if rec.rules.len() != expected_ctors_nfields.len() {
        return Err(PositivityError::MetadataMismatch {
            decl: rec.name,
            field: "rules.len",
            expected: expected_ctors_nfields.len().to_string(),
            actual: rec.rules.len().to_string(),
        });
    }
    for (rule, &(exp_ctor, exp_nf)) in rec.rules.iter().zip(expected_ctors_nfields.iter()) {
        if rule.ctor != exp_ctor {
            return Err(PositivityError::RecursorRuleMismatch {
                rec: rec.name,
                ctor: rule.ctor,
                detail: format!("expected rule for ctor {:?}", exp_ctor),
            });
        }
        if rule.nfields != exp_nf {
            return Err(PositivityError::RecursorRuleMismatch {
                rec: rec.name,
                ctor: rule.ctor,
                detail: format!("nfields mismatch: expected {exp_nf}, got {}", rule.nfields),
            });
        }
    }
    Ok(())
}

// ============================================================================
// Primitive Projection (`.proj`) Safety Guard (§7)
// ============================================================================

/// Validates a primitive projection `Proj(struct_name, field_idx, struct_expr)` where
/// `struct_expr` has inferred type `struct_expr_ty`.
///
/// Implements the exact `lean4/src/kernel/type_checker.cpp::infer_proj` safety barrier:
/// 1. `struct_name` must be a single-ctor, 0-index inductive type
///    (`ctors.len()==1 && num_indices==0`; Lean 4 allows `Expr.proj` on recursive, nested,
///    and `mutual structure` types such as `Lean.Meta.Grind.Arith.CommRing.EqCnstr`, while
///    Structure-Eta remains strictly gated on `all.len()==1 && !is_rec && num_nested==0`).
/// 2. `field_idx < ctor.num_fields`.
/// 3. `whnf(struct_expr_ty)` must be `Const(struct_name, inst_levels)` applied to `num_params` args.
/// 4. `is_prop_struct = oracle.is_prop_type(whnf_struct_ty)? || ind_meta.is_prop`.
/// 5. Walking instantiated constructor fields `i = 0 ..= field_idx`:
///    - For each prior field `i < field_idx`: if `has_loose_bvar(body, 0)`:
///      - If `is_prop_struct && !oracle.is_prop_type(dom)?` => REJECT (`PropProjDependsOnNonPropField`)!
///        (Blocks `093_projProp5` AND `094_projProp6`, while allowing `091_projProp3`!)
///      - Substitute `#0 := Proj(struct_name, i, struct_expr)`.
///    - Else lower `#0` without forbidding unrelated non-Prop prior fields.
///    - At target field `i == field_idx`:
///      - If `is_prop_struct && !oracle.is_prop_type(dom)?` => REJECT (`PropProjNonPropField`)!
///        (Blocks `090_projProp2`, `092_projProp4`, `proj-of-imax-prop`, `proj-of-param-prop`,
///        `proj-of-stuck-prop`, `proj-of-subst-prop`, `other/proj-of-prop`!)
#[allow(clippy::too_many_arguments)]
pub fn validate_proj_safety<O: ProjOracle>(
    arena: &GlobalArena,
    oracle: &mut O,
    struct_name: NameId,
    field_idx: u32,
    struct_expr: ExprId,
    struct_expr_ty: ExprId,
    ind_meta: &InductiveMetadata,
    ctor: &ConstructorInfo,
) -> Result<ProjSafetyCheck, ProjError> {
    if ind_meta.name != struct_name {
        return Err(ProjError::UnknownInductive(struct_name));
    }
    if ind_meta.ctors.len() != 1 || ctor.name != ind_meta.ctors[0] {
        return Err(ProjError::NotStructureCtorCount {
            ind: struct_name,
            ctors: ind_meta.ctors.len(),
        });
    }
    if ind_meta.num_indices != 0 {
        return Err(ProjError::NotStructureHasIndices {
            ind: struct_name,
            num_indices: ind_meta.num_indices,
        });
    }
    if field_idx >= ctor.num_fields {
        return Err(ProjError::FieldOutOfRange {
            ind: struct_name,
            field_idx,
            num_fields: ctor.num_fields,
        });
    }

    // 3. Fast-path `struct_expr_ty` when head is already `Const(struct_name, _)`; otherwise reduce via `whnf`.
    let fast_match = {
        let store = ProjOracleStore(arena, oracle);
        let clean_ty = strip_mdata_in(&store, struct_expr_ty)
            .map_err(|e| ProjError::OracleError(e.to_string()))?;
        let (head, param_args) = unwrap_app_spine_in(&store, clean_ty)
            .map_err(|e| ProjError::OracleError(e.to_string()))?;
        let hnode = store.get_expr(head);
        match hnode {
            Some(h) if h.tag == ExprTag::Const && NameId(h.a) == struct_name => {
                let inst_levels: Option<Vec<LevelId>> =
                    store.get_const_levels(head).map(|s| s.to_vec());
                Some((clean_ty, param_args, h, inst_levels))
            }
            Some(_) => None,
            None => {
                return Err(ProjError::OracleError("struct type head out of bounds".into()));
            }
        }
    };
    let (whnf_struct_ty, param_args, hnode, inst_levels) = match fast_match {
        Some((clean_ty, param_args, hnode, inst_levels)) => {
            (clean_ty, param_args, Some(hnode), inst_levels)
        }
        None => {
            let whnf_struct_ty = oracle.whnf(struct_expr_ty);
            let (param_args, hnode, inst_levels) = {
                let store = ProjOracleStore(arena, oracle);
                let (head, param_args) = unwrap_app_spine_in(&store, whnf_struct_ty)
                    .map_err(|e| ProjError::OracleError(e.to_string()))?;
                let hnode = store.get_expr(head);
                let inst_levels: Option<Vec<LevelId>> =
                    store.get_const_levels(head).map(|s| s.to_vec());
                (param_args, hnode, inst_levels)
            };
            (whnf_struct_ty, param_args, hnode, inst_levels)
        }
    };
    let Some(hnode) = hnode else {
        return Err(ProjError::OracleError("struct type head out of bounds".into()));
    };
    if hnode.tag != ExprTag::Const || NameId(hnode.a) != struct_name {
        let actual_head = if hnode.tag == ExprTag::Const {
            Some(NameId(hnode.a))
        } else {
            None
        };
        return Err(ProjError::StructTypeMismatch {
            expected_ind: struct_name,
            actual_head,
        });
    }
    let Some(inst_levels) = inst_levels else {
        return Err(ProjError::OracleError("cold_levels slice out of bounds".into()));
    };
    if inst_levels.len() != ind_meta.level_params.len() {
        return Err(ProjError::StructTypeLevelArityMismatch {
            ind: struct_name,
            expected: ind_meta.level_params.len(),
            actual: inst_levels.len(),
        });
    }
    if param_args.len() != ind_meta.num_params as usize {
        return Err(ProjError::StructTypeParamArityMismatch {
            ind: struct_name,
            expected: ind_meta.num_params,
            actual: param_args.len(),
        });
    }

    // 4. Determine whether the instantiated structure type lives in `Prop`.
    // Double-locked: both runtime `whnf(infer_type(whnf_struct_ty)) == Sort 0` AND static `ind_meta.is_prop`.
    let runtime_is_prop = oracle
        .is_prop_type(whnf_struct_ty)
        .map_err(|e| ProjError::OracleError(e.to_string()))?;
    let is_prop_struct = runtime_is_prop || ind_meta.is_prop;

    // 5. Instantiate constructor telescope with `inst_levels` and `param_args`, then walk `0..=field_idx`.
    let mut cur = oracle
        .instantiate_ctor_fields(ctor.ty, &ind_meta.level_params, &inst_levels, &param_args)
        .map_err(|e| ProjError::OracleError(e.to_string()))?;

    let mut dependent_prior_fields = Vec::new();
    let mut pending_lowers: u32 = 0;
    for i in 0..field_idx {
        let (mut dom, mut body) = {
            let direct = {
                let store = ProjOracleStore(arena, oracle);
                let c_clean = strip_mdata_in(&store, cur)
                    .map_err(|e| ProjError::OracleError(e.to_string()))?;
                match store.get_expr(c_clean) {
                    Some(node) if node.tag == ExprTag::ForallE => {
                        Some((ExprId(node.a), ExprId(node.b)))
                    }
                    _ => None,
                }
            };
            match direct {
                Some(pair) => pair,
                None => {
                    if pending_lowers > 0 {
                        cur = oracle
                            .lower_bvars(cur, pending_lowers, pending_lowers)
                            .map_err(|e| ProjError::OracleError(e.to_string()))?;
                        pending_lowers = 0;
                    }
                    let w = oracle.whnf(cur);
                    let store = ProjOracleStore(arena, oracle);
                    let w_clean = strip_mdata_in(&store, w)
                        .map_err(|e| ProjError::OracleError(e.to_string()))?;
                    let node = store.get_expr(w_clean).ok_or_else(|| {
                        ProjError::OracleError("ctor field telescope out of bounds".into())
                    })?;
                    if node.tag != ExprTag::ForallE {
                        return Err(ProjError::CtorTelescopeTooShort {
                            ind: struct_name,
                            ctor: ctor.name,
                            required: field_idx + 1,
                        });
                    }
                    (ExprId(node.a), ExprId(node.b))
                }
            }
        };

        if has_loose_bvar_in(&ProjOracleStore(arena, oracle), body, 0) {
            if pending_lowers > 0 {
                cur = oracle
                    .lower_bvars(cur, pending_lowers, pending_lowers)
                    .map_err(|e| ProjError::OracleError(e.to_string()))?;
                pending_lowers = 0;
                let store = ProjOracleStore(arena, oracle);
                cur = strip_mdata_in(&store, cur)
                    .map_err(|e| ProjError::OracleError(e.to_string()))?;
                let node = store.get_expr(cur).ok_or_else(|| {
                    ProjError::OracleError("ctor field telescope out of bounds".into())
                })?;
                if node.tag != ExprTag::ForallE {
                    return Err(ProjError::CtorTelescopeTooShort {
                        ind: struct_name,
                        ctor: ctor.name,
                        required: field_idx + 1,
                    });
                }
                dom = ExprId(node.a);
                body = ExprId(node.b);
            }
            if is_prop_struct {
                let dom_is_prop = oracle
                    .is_prop_type(dom)
                    .map_err(|e| ProjError::OracleError(e.to_string()))?;
                if !dom_is_prop {
                    return Err(ProjError::PropProjDependsOnNonPropField {
                        ind: struct_name,
                        target_field: field_idx,
                        dep_field: i,
                    });
                }
            }
            dependent_prior_fields.push(i);
            cur = oracle
                .subst_bvar0_with_proj(body, struct_name, i, struct_expr)
                .map_err(|e| ProjError::OracleError(e.to_string()))?;
        } else {
            pending_lowers = pending_lowers
                .checked_add(1)
                .ok_or_else(|| ProjError::OracleError("pending_lowers overflow".into()))?;
            cur = body;
        }
    }

    // Target field `field_idx`.
    if pending_lowers > 0 {
        cur = oracle
            .lower_bvars(cur, pending_lowers, pending_lowers)
            .map_err(|e| ProjError::OracleError(e.to_string()))?;
    }
    let target_dom = {
        let direct = {
            let store = ProjOracleStore(arena, oracle);
            let c_clean = strip_mdata_in(&store, cur)
                .map_err(|e| ProjError::OracleError(e.to_string()))?;
            match store.get_expr(c_clean) {
                Some(node) if node.tag == ExprTag::ForallE => Some(ExprId(node.a)),
                _ => None,
            }
        };
        if let Some(dom) = direct {
            dom
        } else {
            let w = oracle.whnf(cur);
            let store = ProjOracleStore(arena, oracle);
            let w_clean = strip_mdata_in(&store, w)
                .map_err(|e| ProjError::OracleError(e.to_string()))?;
            let node = store
                .get_expr(w_clean)
                .ok_or_else(|| ProjError::OracleError("target field out of bounds".into()))?;
            if node.tag != ExprTag::ForallE {
                return Err(ProjError::CtorTelescopeTooShort {
                    ind: struct_name,
                    ctor: ctor.name,
                    required: field_idx + 1,
                });
            }
            ExprId(node.a)
        }
    };
    if is_prop_struct {
        let target_is_prop = oracle
            .is_prop_type(target_dom)
            .map_err(|e| ProjError::OracleError(e.to_string()))?;
        if !target_is_prop {
            return Err(ProjError::PropProjNonPropField {
                ind: struct_name,
                field_idx,
            });
        }
    }

    Ok(ProjSafetyCheck {
        struct_name,
        ctor_name: ctor.name,
        field_idx,
        is_prop_struct,
        field_type: target_dom,
        dependent_prior_fields,
    })
}

// ============================================================================
// Full 6-Stage Inductive Block Closure & Recursor Synthesis (§1..§8)
// ============================================================================

const AUX_IND_NAME_BIT: u32 = 0x8000_0000;
const AUX_CTOR_NAME_BIT: u32 = 0xC000_0000;

/// Verified summary produced by `check_inductive_block` for registration in `KernelEnv`.
#[derive(Clone, Debug)]
pub struct InductiveBlockSummary {
    pub ind_metas: Vec<InductiveMetadata>,
    pub external_views: Vec<ExternalInductiveView>,
    pub raw_result_level: LevelId,
}

#[derive(Copy, Clone, Debug, Default)]
struct VerifiedTypeAnnotations {
    out_param: Option<NameId>,
    semi_out_param: Option<NameId>,
    opt_param: Option<NameId>,
    auto_param: Option<NameId>,
}

/// On-demand, DAG-safe verifier for Lean 4's 4 transparent identity type annotations.
///
/// Only triggers `verify_identity_annotation` when `strip` actually encounters `Const(name)`
/// for one of the 4 annotation names, guaranteeing `name` is already a transitive DAG predecessor
/// of the inductive block and avoiding cross-thread `OnceLock` races on unrelated declarations.
struct LazyTypeAnnotations<'a, 'b> {
    env: &'b KernelEnv<'a>,
    cutoff: u32,
    cached: [Option<bool>; 4],
}

impl<'a, 'b> LazyTypeAnnotations<'a, 'b> {
    #[inline]
    fn new(env: &'b KernelEnv<'a>, cutoff: u32) -> Self {
        Self {
            env,
            cutoff,
            cached: [None; 4],
        }
    }

    fn is_verified(&mut self, kind: crate::kernel::TypeAnnotationKind) -> bool {
        let idx = kind as usize;
        if let Some(ok) = self.cached[idx] {
            return ok;
        }
        let Some(name) = self.env.type_ann_names.name_of(kind) else {
            self.cached[idx] = Some(false);
            return false;
        };
        let Some(decl_id) = self.env.get_registered(self.cutoff, name) else {
            self.cached[idx] = Some(false);
            return false;
        };
        let slot = self.env.type_annotation_slot(kind);
        if let Some(&(cached_did, ok)) = slot.get() {
            if cached_did == decl_id {
                self.cached[idx] = Some(ok);
                return ok;
            }
        }
        let ok = verify_identity_annotation(self.env, decl_id, kind.extra_args());
        let _ = slot.set((decl_id, ok));
        self.cached[idx] = Some(ok);
        ok
    }

    #[inline]
    fn strip(&mut self, pool: &mut ExprPool<'_>, expr: ExprId) -> ExprId {
        strip_type_annotations_with(pool, expr, self.env.type_ann_names, |kind| {
            self.is_verified(kind)
        })
    }
}

/// Verifies that `decl_id` is a safe definition whose type is
/// `∀ (α : Sort u) [(_ : d_ty)], Sort u` (`level_params.len() == 1`) and whose value
/// is definitionally equal to `fun (α : Sort u) [(_ : d_ty)] => α`.
fn verify_identity_annotation<'a>(
    env: &KernelEnv<'a>,
    decl_id: DeclId,
    extra_args: usize,
) -> bool {
    let Decl::Definition {
        level_params,
        ty,
        val,
        safety: DefinitionSafety::Safe,
        ..
    } = &env.arena.decls[decl_id.0 as usize]
    else {
        return false;
    };
    if level_params.len() != 1 {
        return false;
    }
    let u = level_params[0];

    // Run annotation verification with `session_cache: None` (in parallel/daemon mode) so
    // base-declaration (`decl_id < base_cutoff`) reductions can NEVER write delta `ExprId`s
    // into `MonotonicSessionCache` under `valid_from < base_cutoff` (which would survive
    // `retain_below` + `arena.rollback` and poison subsequent requests).
    let isolated_parallel = env
        .parallel
        .map(|p| KernelEnv::new_parallel(env.arena, p, None, env.policy));
    let check_env = isolated_parallel.as_ref().unwrap_or(env);

    let mut ann_tc = TcState::new(env.arena);
    ann_tc.decl_cutoff = decl_id.0;
    ann_tc.current_decl_id = if isolated_parallel.is_some() {
        decl_id
    } else {
        DeclId(u32::MAX)
    };
    ann_tc.reset_for_decl(check_env, level_params);
    let base_mark = ann_tc.local_ctx.len();

    (|| -> Option<bool> {
        let u_lvl = ann_tc.pool.levels.mk_param(u);
        let sort_u = ann_tc.pool.mk_sort(u_lvl);

        let ty_w = whnf::whnf(check_env, &mut ann_tc, *ty).ok()?;
        let ty_s = ann_tc.pool.strip_mdata(ty_w);
        let node0 = ann_tc.pool.get_expr(ty_s)?;
        if node0.tag != ExprTag::ForallE {
            return Some(false);
        }
        let dom0 = ExprId(node0.a);
        let body0 = ExprId(node0.b);
        if !defeq::is_def_eq(check_env, &mut ann_tc, dom0, sort_u).ok()? {
            return Some(false);
        }

        let fv0 = ann_tc.local_ctx.push_local(sort_u, BinderInfo::Default);
        let fv0_e = ann_tc.pool.mk_fvar(fv0);
        let body0_inst = ann_tc.pool.instantiate_bvar0(body0, fv0_e);

        let expected_val = if extra_args == 0 {
            if !defeq::is_def_eq(check_env, &mut ann_tc, body0_inst, sort_u).ok()? {
                return Some(false);
            }
            ann_tc.local_ctx.pop_to(base_mark);
            let b0 = ann_tc.pool.mk_bvar(0);
            ann_tc
                .pool
                .mk_lam(NameId::ANONYMOUS, sort_u, b0, BinderInfo::Default)
        } else if extra_args == 1 {
            let b0_w = whnf::whnf(check_env, &mut ann_tc, body0_inst).ok()?;
            let b0_s = ann_tc.pool.strip_mdata(b0_w);
            let node1 = ann_tc.pool.get_expr(b0_s)?;
            if node1.tag != ExprTag::ForallE {
                return Some(false);
            }
            let dom1_fvar = ExprId(node1.a);
            let body1 = ExprId(node1.b);
            let fv1 = ann_tc.local_ctx.push_local(dom1_fvar, BinderInfo::Default);
            let fv1_e = ann_tc.pool.mk_fvar(fv1);
            let body1_inst = ann_tc.pool.instantiate_bvar0(body1, fv1_e);
            if !defeq::is_def_eq(check_env, &mut ann_tc, body1_inst, sort_u).ok()? {
                return Some(false);
            }
            ann_tc.local_ctx.pop_to(base_mark);
            let dom1_bvar = abstract_fvars(&mut ann_tc.pool, dom1_fvar, &[fv0]);
            let b1 = ann_tc.pool.mk_bvar(1);
            let inner = ann_tc
                .pool
                .mk_lam(NameId::ANONYMOUS, dom1_bvar, b1, BinderInfo::Default);
            ann_tc
                .pool
                .mk_lam(NameId::ANONYMOUS, sort_u, inner, BinderInfo::Default)
        } else {
            return Some(false);
        };

        defeq::is_def_eq(check_env, &mut ann_tc, *val, expected_val).ok()
    })()
    .unwrap_or(false)
}

fn strip_type_annotations_with(
    pool: &mut ExprPool<'_>,
    expr: ExprId,
    names: crate::kernel::TypeAnnotationNames,
    mut is_verified: impl FnMut(crate::kernel::TypeAnnotationKind) -> bool,
) -> ExprId {
    if names.out_param.is_none()
        && names.semi_out_param.is_none()
        && names.opt_param.is_none()
        && names.auto_param.is_none()
    {
        return expr;
    }

    let mut cur = expr;
    for _ in 0..64 {
        let stripped = pool.strip_mdata(cur);
        let Some(hot) = pool.get_expr(stripped) else {
            break;
        };
        if hot.tag != ExprTag::App {
            break;
        }
        let Ok((head, args)) = unwrap_app_spine_in(pool, stripped) else {
            break;
        };
        let Some(hnode) = pool.get_expr(head) else {
            break;
        };
        if hnode.tag != ExprTag::Const {
            break;
        }
        if pool.get_const_levels(head).map(|s| s.len()) != Some(1) {
            break;
        }
        let hname = NameId(hnode.a);
        let (kind, drop_n) = if Some(hname) == names.out_param && !args.is_empty() {
            (crate::kernel::TypeAnnotationKind::Out, 1usize)
        } else if Some(hname) == names.semi_out_param && !args.is_empty() {
            (crate::kernel::TypeAnnotationKind::SemiOut, 1usize)
        } else if Some(hname) == names.opt_param && args.len() >= 2 {
            (crate::kernel::TypeAnnotationKind::Opt, 2usize)
        } else if Some(hname) == names.auto_param && args.len() >= 2 {
            (crate::kernel::TypeAnnotationKind::Auto, 2usize)
        } else {
            break;
        };
        if !is_verified(kind) {
            break;
        }
        let mut next = args[0];
        for &ra in &args[drop_n..] {
            next = pool.mk_app(next, ra);
        }
        cur = next;
    }
    cur
}

/// Strips Lean 4's 4 verified transparent identity annotations (`outParam`, `semiOutParam`,
/// `optParam`, `autoParam`) ONLY at the top level of a binder's domain (stripping transparent
/// `MData` wrappers and preserving any trailing arguments, without descending into `App` args,
/// `ForallE`, or `Lam`). Never strips an annotation unless `VerifiedTypeAnnotations` proved it
/// to be a sound `Sort u -> ... -> Sort u` identity in `env`.
#[cfg_attr(not(test), allow(dead_code))]
fn strip_type_annotations(
    anns: &VerifiedTypeAnnotations,
    pool: &mut ExprPool<'_>,
    expr: ExprId,
) -> ExprId {
    let names = crate::kernel::TypeAnnotationNames {
        out_param: anns.out_param,
        semi_out_param: anns.semi_out_param,
        opt_param: anns.opt_param,
        auto_param: anns.auto_param,
    };
    strip_type_annotations_with(pool, expr, names, |_| true)
}

/// Abstract a slice of `FVarId`s `[fv_0, ..., fv_{k-1}]` into `BVar(depth + k - 1 - idx)`
/// in one iterative, DAG-memoized pass (`fv_0` becomes outermost `BVar(k-1)`).
fn abstract_fvars(pool: &mut ExprPool<'_>, expr: ExprId, fvs: &[FVarId]) -> ExprId {
    if fvs.is_empty() {
        return expr;
    }
    let Some(root_hot) = pool.get_expr(expr) else {
        return expr;
    };
    if (root_hot.flags & crate::types::expr_flags::HAS_FVAR) == 0
        && root_hot.loose_bvar_range == 0
    {
        return expr;
    }

    enum AbsTask {
        Enter(ExprId, u32),
        Finish { orig: ExprId, depth: u32, hot: ExprHot },
    }

    let n_fvs = fvs.len() as u32;
    let mut fv_index: FxHashMap<FVarId, u32> = FxHashMap::default();
    for (idx, &fv) in fvs.iter().enumerate() {
        fv_index.insert(fv, idx as u32);
    }

    let mut memo: FxHashMap<(ExprId, u32), ExprId> = FxHashMap::default();
    let mut stack = vec![AbsTask::Enter(expr, 0)];

    while let Some(task) = stack.pop() {
        match task {
            AbsTask::Enter(id, depth) => {
                if memo.contains_key(&(id, depth)) {
                    continue;
                }
                let Some(hot) = pool.get_expr(id) else {
                    memo.insert((id, depth), id);
                    continue;
                };
                let no_fvar = (hot.flags & crate::types::expr_flags::HAS_FVAR) == 0;
                let no_shift_bvar =
                    hot.loose_bvar_range != u16::MAX && (hot.loose_bvar_range as u32) <= depth;
                if no_fvar && no_shift_bvar {
                    memo.insert((id, depth), id);
                    continue;
                }
                match hot.tag {
                    ExprTag::FVar => {
                        let res = if let Some(&idx) = fv_index.get(&FVarId(hot.a)) {
                            pool.mk_bvar(depth + (n_fvs - 1 - idx))
                        } else {
                            id
                        };
                        memo.insert((id, depth), res);
                    }
                    ExprTag::BVar => {
                        let res = if hot.a >= depth {
                            pool.mk_bvar(hot.a + n_fvs)
                        } else {
                            id
                        };
                        memo.insert((id, depth), res);
                    }
                    ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr => {
                        memo.insert((id, depth), id);
                    }
                    ExprTag::App => {
                        stack.push(AbsTask::Finish {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.a);
                        let c1 = ExprId(hot.b);
                        if !memo.contains_key(&(c1, depth)) {
                            stack.push(AbsTask::Enter(c1, depth));
                        }
                        if c0 != c1 && !memo.contains_key(&(c0, depth)) {
                            stack.push(AbsTask::Enter(c0, depth));
                        }
                    }
                    ExprTag::Lam | ExprTag::ForallE => {
                        stack.push(AbsTask::Finish {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.a);
                        let c1 = ExprId(hot.b);
                        let nd = depth + 1;
                        if !memo.contains_key(&(c1, nd)) {
                            stack.push(AbsTask::Enter(c1, nd));
                        }
                        if !memo.contains_key(&(c0, depth)) {
                            stack.push(AbsTask::Enter(c0, depth));
                        }
                    }
                    ExprTag::LetE => {
                        stack.push(AbsTask::Finish {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.a);
                        let c1 = ExprId(hot.b);
                        let c2 = ExprId(hot.c);
                        let nd = depth + 1;
                        if !memo.contains_key(&(c2, nd)) {
                            stack.push(AbsTask::Enter(c2, nd));
                        }
                        if !memo.contains_key(&(c1, depth)) {
                            stack.push(AbsTask::Enter(c1, depth));
                        }
                        if c0 != c1 && !memo.contains_key(&(c0, depth)) {
                            stack.push(AbsTask::Enter(c0, depth));
                        }
                    }
                    ExprTag::Proj => {
                        stack.push(AbsTask::Finish {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.c);
                        if !memo.contains_key(&(c0, depth)) {
                            stack.push(AbsTask::Enter(c0, depth));
                        }
                    }
                    ExprTag::MData => {
                        stack.push(AbsTask::Finish {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.a);
                        if !memo.contains_key(&(c0, depth)) {
                            stack.push(AbsTask::Enter(c0, depth));
                        }
                    }
                }
            }
            AbsTask::Finish { orig, depth, hot } => {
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
                            let non_dep =
                                (hot.flags & crate::types::expr_flags::NON_DEP_LET) != 0;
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

    memo[&(expr, 0)]
}

#[derive(Clone, Debug)]
struct NestedEntry {
    aux_ind_name: NameId,
    outer_ind: NameId,
    inst_levels: Box<[LevelId]>,
    shifted_params: Box<[ExprId]>,
    orig_ctor_names: Box<[NameId]>,
    aux_ctor_names: Box<[NameId]>,
    num_indices: u32,
    index_domains_bvar: Vec<ExprId>,
    aux_ctors: Vec<ConstructorInfo>,
    aux_ctor_analyses: Vec<CtorAnalysis>,
}

#[derive(Clone, Debug)]
struct ExtIndTarget {
    name: NameId,
    num_indices: u32,
    index_domains_bvar: Vec<ExprId>,
    ctor_range_start: usize,
    ctor_range_len: usize,
}

#[derive(Clone, Debug)]
struct ExtCtorRecord {
    ctor_info: ConstructorInfo,
    analysis: CtorAnalysis,
    owner_ext_idx: usize,
    /// For each field `0..num_fields`, `Some(target_ext_idx)` if recursive/nested, else `None`.
    field_rec_targets: Vec<Option<usize>>,
}

/// Replaces occurrences of `outer_ind.{inst_levels} shifted_params` at depth `N + d`
/// with `aux_ind_name.{block_level_exprs} p_0..p_{N-1}` inside `expr` (at initial depth `0` above `N`).
#[allow(clippy::too_many_arguments)]
fn replace_nested_app_in_expr(
    pool: &mut ExprPool<'_>,
    expr: ExprId,
    outer_ind: NameId,
    outer_num_params: u32,
    inst_levels: &[LevelId],
    shifted_params: &[ExprId],
    aux_ind_name: NameId,
    block_level_exprs: &[LevelId],
    block_num_params: u32,
) -> ExprId {
    enum RepTask {
        Enter(ExprId, u32),
        FinishMatched {
            orig: ExprId,
            depth: u32,
            trailing_args: Vec<ExprId>,
        },
        FinishNode {
            orig: ExprId,
            depth: u32,
            hot: ExprHot,
        },
    }

    let m = outer_num_params as usize;
    let mut memo: FxHashMap<(ExprId, u32), ExprId> = FxHashMap::default();
    let mut stack = vec![RepTask::Enter(expr, 0)];

    while let Some(task) = stack.pop() {
        match task {
            RepTask::Enter(id, depth) => {
                if memo.contains_key(&(id, depth)) {
                    continue;
                }
                let Some(hot) = pool.get_expr(id) else {
                    memo.insert((id, depth), id);
                    continue;
                };
                if matches!(hot.tag, ExprTag::App | ExprTag::Const | ExprTag::MData) {
                    if let Ok((head, args)) = unwrap_app_spine_in(pool, id) {
                        if let Some(hnode) = pool.get_expr(head) {
                            if hnode.tag == ExprTag::Const
                                && NameId(hnode.a) == outer_ind
                                && args.len() >= m
                            {
                                let ls_copy = pool.get_const_levels(head).map(|ls| ls.to_vec());
                                let ls_match = ls_copy
                                    .as_deref()
                                    .map(|ls| pool.levels.is_equiv_slice(ls, inst_levels))
                                    .unwrap_or(false);
                                if ls_match {
                                    let mut params_match = true;
                                    for a in 0..m {
                                        let exp_q = pool.shift_bvars(
                                            shifted_params[a],
                                            depth as i32,
                                            0,
                                        );
                                        if !expr_strict_alpha_eq_in(pool, args[a], exp_q) {
                                            params_match = false;
                                            break;
                                        }
                                    }
                                    if params_match {
                                        let trailing = args[m..].to_vec();
                                        stack.push(RepTask::FinishMatched {
                                            orig: id,
                                            depth,
                                            trailing_args: trailing.clone(),
                                        });
                                        for &ta in &trailing {
                                            if !memo.contains_key(&(ta, depth)) {
                                                stack.push(RepTask::Enter(ta, depth));
                                            }
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }

                match hot.tag {
                    ExprTag::BVar
                    | ExprTag::Sort
                    | ExprTag::Const
                    | ExprTag::LitNat
                    | ExprTag::LitStr
                    | ExprTag::FVar => {
                        memo.insert((id, depth), id);
                    }
                    ExprTag::App => {
                        stack.push(RepTask::FinishNode {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.a);
                        let c1 = ExprId(hot.b);
                        if !memo.contains_key(&(c1, depth)) {
                            stack.push(RepTask::Enter(c1, depth));
                        }
                        if c0 != c1 && !memo.contains_key(&(c0, depth)) {
                            stack.push(RepTask::Enter(c0, depth));
                        }
                    }
                    ExprTag::Lam | ExprTag::ForallE => {
                        stack.push(RepTask::FinishNode {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.a);
                        let c1 = ExprId(hot.b);
                        if !memo.contains_key(&(c1, depth + 1)) {
                            stack.push(RepTask::Enter(c1, depth + 1));
                        }
                        if !memo.contains_key(&(c0, depth)) {
                            stack.push(RepTask::Enter(c0, depth));
                        }
                    }
                    ExprTag::LetE => {
                        stack.push(RepTask::FinishNode {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.a);
                        let c1 = ExprId(hot.b);
                        let c2 = ExprId(hot.c);
                        if !memo.contains_key(&(c2, depth + 1)) {
                            stack.push(RepTask::Enter(c2, depth + 1));
                        }
                        if !memo.contains_key(&(c1, depth)) {
                            stack.push(RepTask::Enter(c1, depth));
                        }
                        if c0 != c1 && !memo.contains_key(&(c0, depth)) {
                            stack.push(RepTask::Enter(c0, depth));
                        }
                    }
                    ExprTag::Proj => {
                        stack.push(RepTask::FinishNode {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.c);
                        if !memo.contains_key(&(c0, depth)) {
                            stack.push(RepTask::Enter(c0, depth));
                        }
                    }
                    ExprTag::MData => {
                        stack.push(RepTask::FinishNode {
                            orig: id,
                            depth,
                            hot,
                        });
                        let c0 = ExprId(hot.a);
                        if !memo.contains_key(&(c0, depth)) {
                            stack.push(RepTask::Enter(c0, depth));
                        }
                    }
                }
            }
            RepTask::FinishMatched {
                orig,
                depth,
                trailing_args,
            } => {
                let mut res = pool.mk_const(aux_ind_name, block_level_exprs);
                for p in 0..block_num_params {
                    let pv = pool.mk_bvar(block_num_params + depth - 1 - p);
                    res = pool.mk_app(res, pv);
                }
                for ta in trailing_args {
                    let rta = memo[&(ta, depth)];
                    res = pool.mk_app(res, rta);
                }
                memo.insert((orig, depth), res);
            }
            RepTask::FinishNode { orig, depth, hot } => {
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
                            let non_dep =
                                (hot.flags & crate::types::expr_flags::NON_DEP_LET) != 0;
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

    memo[&(expr, 0)]
}

/// Restores internal `_aux_nested_k` and `_aux_nested_k.ctor_j` names back to
/// `J_k.{ls} q_0..q_{m-1}` and `J_k.ctor_j.{ls} q_0..q_{m-1}` without name capture.
/// Pre-restores `nested_entries[k].shifted_params` in discovery order so transitive
/// `_aux_nested_*` references inside `shifted_params` are cleanly eliminated.
fn restore_nested_rec(
    pool: &mut ExprPool<'_>,
    expr: ExprId,
    nested_entries: &[NestedEntry],
    block_num_params: u32,
) -> ExprId {
    if nested_entries.is_empty() {
        return expr;
    }

    let mut restored_entries: Vec<NestedEntry> = Vec::with_capacity(nested_entries.len());
    for entry in nested_entries {
        let mut cloned = entry.clone();
        if !restored_entries.is_empty() {
            let new_params: Vec<ExprId> = entry
                .shifted_params
                .iter()
                .map(|&q| {
                    restore_nested_rec_with_entries(pool, q, &restored_entries, block_num_params)
                })
                .collect();
            cloned.shifted_params = new_params.into_boxed_slice();
        }
        restored_entries.push(cloned);
    }

    restore_nested_rec_with_entries(pool, expr, &restored_entries, block_num_params)
}

fn restore_nested_rec_with_entries(
    pool: &mut ExprPool<'_>,
    expr: ExprId,
    nested_entries: &[NestedEntry],
    block_num_params: u32,
) -> ExprId {
    if nested_entries.is_empty() {
        return expr;
    }

    let mut aux_ind_map: FxHashMap<NameId, usize> = FxHashMap::default();
    let mut aux_ctor_map: FxHashMap<NameId, (usize, usize)> = FxHashMap::default();
    for (k, entry) in nested_entries.iter().enumerate() {
        aux_ind_map.insert(entry.aux_ind_name, k);
        for (j, &cn) in entry.aux_ctor_names.iter().enumerate() {
            aux_ctor_map.insert(cn, (k, j));
        }
    }

    enum RestoreTask {
        Enter(ExprId),
        FinishAux {
            orig: ExprId,
            aux_idx: usize,
            ctor_idx: Option<usize>,
            args: Vec<ExprId>,
        },
        FinishNode {
            orig: ExprId,
            hot: ExprHot,
        },
    }

    let n = block_num_params as usize;
    let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut stack = vec![RestoreTask::Enter(expr)];

    while let Some(task) = stack.pop() {
        match task {
            RestoreTask::Enter(id) => {
                if memo.contains_key(&id) {
                    continue;
                }
                let Some(hot) = pool.get_expr(id) else {
                    memo.insert(id, id);
                    continue;
                };

                if matches!(hot.tag, ExprTag::App | ExprTag::Const | ExprTag::MData) {
                    if let Ok((head, args)) = unwrap_app_spine_in(pool, id) {
                        if let Some(hnode) = pool.get_expr(head) {
                            if hnode.tag == ExprTag::Const && args.len() >= n {
                                let hname = NameId(hnode.a);
                                let found = aux_ind_map
                                    .get(&hname)
                                    .map(|&k| (k, None))
                                    .or_else(|| {
                                        aux_ctor_map.get(&hname).map(|&(k, j)| (k, Some(j)))
                                    });
                                if let Some((aux_idx, ctor_idx)) = found {
                                    stack.push(RestoreTask::FinishAux {
                                        orig: id,
                                        aux_idx,
                                        ctor_idx,
                                        args: args.clone(),
                                    });
                                    for &a in &args {
                                        if !memo.contains_key(&a) {
                                            stack.push(RestoreTask::Enter(a));
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                }

                match hot.tag {
                    ExprTag::BVar
                    | ExprTag::Sort
                    | ExprTag::Const
                    | ExprTag::LitNat
                    | ExprTag::LitStr
                    | ExprTag::FVar => {
                        memo.insert(id, id);
                    }
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        stack.push(RestoreTask::FinishNode { orig: id, hot });
                        let c0 = ExprId(hot.a);
                        let c1 = ExprId(hot.b);
                        if !memo.contains_key(&c1) {
                            stack.push(RestoreTask::Enter(c1));
                        }
                        if c0 != c1 && !memo.contains_key(&c0) {
                            stack.push(RestoreTask::Enter(c0));
                        }
                    }
                    ExprTag::LetE => {
                        stack.push(RestoreTask::FinishNode { orig: id, hot });
                        let c0 = ExprId(hot.a);
                        let c1 = ExprId(hot.b);
                        let c2 = ExprId(hot.c);
                        if !memo.contains_key(&c2) {
                            stack.push(RestoreTask::Enter(c2));
                        }
                        if !memo.contains_key(&c1) {
                            stack.push(RestoreTask::Enter(c1));
                        }
                        if c0 != c1 && !memo.contains_key(&c0) {
                            stack.push(RestoreTask::Enter(c0));
                        }
                    }
                    ExprTag::Proj => {
                        stack.push(RestoreTask::FinishNode { orig: id, hot });
                        let c0 = ExprId(hot.c);
                        if !memo.contains_key(&c0) {
                            stack.push(RestoreTask::Enter(c0));
                        }
                    }
                    ExprTag::MData => {
                        stack.push(RestoreTask::FinishNode { orig: id, hot });
                        let c0 = ExprId(hot.a);
                        if !memo.contains_key(&c0) {
                            stack.push(RestoreTask::Enter(c0));
                        }
                    }
                }
            }
            RestoreTask::FinishAux {
                orig,
                aux_idx,
                ctor_idx,
                args,
            } => {
                let entry = &nested_entries[aux_idx];
                let real_name = match ctor_idx {
                    None => entry.outer_ind,
                    Some(j) => entry.orig_ctor_names[j],
                };
                let rev_params: Vec<ExprId> = args[..n].iter().rev().map(|a| memo[a]).collect();
                let mut res = pool.mk_const(real_name, &entry.inst_levels);
                for &q in &entry.shifted_params {
                    let inst_q = pool.instantiate_bvars(q, &rev_params);
                    res = pool.mk_app(res, inst_q);
                }
                for &ta in &args[n..] {
                    res = pool.mk_app(res, memo[&ta]);
                }
                memo.insert(orig, res);
            }
            RestoreTask::FinishNode { orig, hot } => {
                let res = match hot.tag {
                    ExprTag::App => {
                        let c0 = memo[&ExprId(hot.a)];
                        let c1 = memo[&ExprId(hot.b)];
                        if c0.0 == hot.a && c1.0 == hot.b {
                            orig
                        } else {
                            pool.mk_app(c0, c1)
                        }
                    }
                    ExprTag::Lam => {
                        let c0 = memo[&ExprId(hot.a)];
                        let c1 = memo[&ExprId(hot.b)];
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
                        let c0 = memo[&ExprId(hot.a)];
                        let c1 = memo[&ExprId(hot.b)];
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
                        let c0 = memo[&ExprId(hot.a)];
                        let c1 = memo[&ExprId(hot.b)];
                        let c2 = memo[&ExprId(hot.c)];
                        if c0.0 == hot.a && c1.0 == hot.b && c2.0 == hot.c {
                            orig
                        } else {
                            let non_dep =
                                (hot.flags & crate::types::expr_flags::NON_DEP_LET) != 0;
                            pool.mk_let(NameId::ANONYMOUS, c0, c1, c2, non_dep)
                        }
                    }
                    ExprTag::Proj => {
                        let c0 = memo[&ExprId(hot.c)];
                        if c0.0 == hot.c {
                            orig
                        } else {
                            pool.mk_proj(NameId(hot.a), hot.b, c0)
                        }
                    }
                    ExprTag::MData => {
                        let c0 = memo[&ExprId(hot.a)];
                        if c0.0 == hot.a {
                            orig
                        } else {
                            pool.mk_mdata(c0)
                        }
                    }
                    ExprTag::BVar | ExprTag::Sort | ExprTag::Const | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => orig,
                };
                memo.insert(orig, res);
            }
        }
    }

    memo[&expr]
}

/// Shift an expression from constructor field depth (`num_params + field_idx + inner_t`)
/// to minor/rule depth where:
/// - `0 .. inner_t` stay unshifted,
/// - `inner_t .. inner_t + field_idx` (earlier fields) shift by `field_shift`,
/// - `>= inner_t + field_idx` (outer params) shift by `param_shift + field_shift`.
#[inline]
fn shift_from_ctor_field(
    pool: &mut ExprPool<'_>,
    expr: ExprId,
    field_idx: u32,
    param_shift: u32,
    field_shift: u32,
    inner_t: u32,
) -> ExprId {
    let e1 = pool.shift_bvars(expr, param_shift as i32, field_idx + inner_t);
    pool.shift_bvars(e1, field_shift as i32, inner_t)
}

/// Peel `ForallE` binders via `whnf` from a recursive field type `fty` to extract
/// `(ih_binder_domains, rec_index_args)` for recursor IH & rule RHS synthesis.
fn extract_recursive_field_ih_info<O: InductiveOracle>(
    arena: &GlobalArena,
    oracle: &mut O,
    fty: ExprId,
    target_num_indices: u32,
) -> Result<(Vec<ExprId>, Vec<ExprId>), PositivityError> {
    let mut cur = fty;
    let mut ih_domains = Vec::new();
    let limit = arena.expr_hot.len().saturating_add(100_000);
    for _ in 0..limit {
        let w = oracle.whnf(cur);
        let (clean, node) = {
            let store = OracleStore(arena, oracle);
            let clean = strip_mdata_in(&store, w)?;
            let node = store.get_expr(clean);
            (clean, node)
        };
        let Some(node) = node else {
            return Err(PositivityError::InvalidArenaRef(
                "IH extraction expr out of bounds".into(),
            ));
        };
        if node.tag == ExprTag::ForallE {
            ih_domains.push(ExprId(node.a));
            cur = ExprId(node.b);
        } else {
            let (_, args) = unwrap_app_spine_in(&OracleStore(arena, oracle), clean)?;
            let split = args.len().saturating_sub(target_num_indices as usize);
            let rec_indices = args[split..].to_vec();
            return Ok((ih_domains, rec_indices));
        }
    }
    Err(PositivityError::InvalidArenaRef(
        "exceeded traversal bound extracting recursive field IH".into(),
    ))
}

/// Check if parameter `p_idx` (`0 <= p_idx < num_params`) is strictly positive across all constructors
/// of `ext_ctors` (used to populate `ExternalInductiveView.positive_params`).
fn compute_positive_params_for_block<O: InductiveOracle>(
    arena: &GlobalArena,
    oracle: &mut O,
    num_params: u32,
    ext_ind_names: &[NameId],
    ext_ctors: &[ExtCtorRecord],
) -> Result<Box<[bool]>, PositivityError> {
    let mut result = vec![true; num_params as usize];
    for p_idx in 0..num_params {
        let mut is_pos = true;
        'ctor_loop: for rec in ext_ctors {
            let ret_depth = num_params.saturating_add(rec.analysis.num_fields);
            let p_bvar_at_ret = ret_depth - 1 - p_idx;
            {
                let store = OracleStore(arena, oracle);
                for &idx_arg in &rec.analysis.index_args {
                    if has_loose_bvar_in(&store, idx_arg, p_bvar_at_ret) {
                        is_pos = false;
                        break 'ctor_loop;
                    }
                }
            }
            for (f_idx, f) in rec.analysis.fields.iter().enumerate() {
                let field_depth = num_params.saturating_add(f_idx as u32);
                let ok = is_param_pos_in_field(
                    arena,
                    oracle,
                    f.field_ty,
                    p_idx,
                    field_depth,
                    num_params,
                    ext_ind_names,
                )?;
                if !ok {
                    is_pos = false;
                    break 'ctor_loop;
                }
            }
        }
        result[p_idx as usize] = is_pos;
    }
    Ok(result.into_boxed_slice())
}

fn is_param_pos_in_field<O: InductiveOracle>(
    arena: &GlobalArena,
    oracle: &mut O,
    field_ty: ExprId,
    p_idx: u32,
    field_depth: u32,
    block_num_params: u32,
    ext_ind_names: &[NameId],
) -> Result<bool, PositivityError> {
    let mut work = vec![(field_ty, 0u32, false)];
    let mut steps = 0usize;
    let limit = arena.expr_hot.len().saturating_add(100_000);

    while let Some((mut cur, mut inner_d, mut in_nested_param)) = work.pop() {
        loop {
            steps += 1;
            if steps > limit {
                return Ok(false);
            }
            let w = oracle.whnf(cur);
            let p_bvar = field_depth + inner_d - 1 - p_idx;
            let (t, has_p, node) = {
                let store = OracleStore(arena, oracle);
                let t = strip_mdata_in(&store, w)?;
                let has_p = has_loose_bvar_in(&store, t, p_bvar);
                let node = store.get_expr(t);
                (t, has_p, node)
            };
            if !has_p {
                break;
            }
            let Some(node) = node else {
                return Ok(false);
            };
            if node.tag == ExprTag::ForallE {
                let dom = ExprId(node.a);
                let body = ExprId(node.b);
                if has_loose_bvar_in(&OracleStore(arena, oracle), dom, p_bvar) {
                    return Ok(false);
                }
                cur = body;
                inner_d = inner_d.saturating_add(1);
                in_nested_param = false;
                continue;
            }
            if in_nested_param && node.tag == ExprTag::Lam {
                // Parameter lambda passed to a nested inductive (e.g. `fun _ => β` in `Std.TreeMap.Raw`).
                cur = ExprId(node.b);
                inner_d = inner_d.saturating_add(1);
                continue;
            }
            let (head, args, hnode) = {
                let store = OracleStore(arena, oracle);
                let (head, args) = unwrap_app_spine_in(&store, t)?;
                let hnode = store.get_expr(head);
                (head, args, hnode)
            };
            let _ = head;
            let Some(hnode) = hnode else {
                return Ok(false);
            };
            if hnode.tag == ExprTag::BVar && hnode.a == p_bvar {
                let store = OracleStore(arena, oracle);
                for &arg in &args {
                    if has_loose_bvar_in(&store, arg, p_bvar) {
                        return Ok(false);
                    }
                }
                break;
            }
            if hnode.tag != ExprTag::Const {
                return Ok(false);
            }
            let hname = NameId(hnode.a);
            if ext_ind_names.contains(&hname) {
                let store = OracleStore(arena, oracle);
                if args.len() < block_num_params as usize {
                    return Ok(false);
                }
                for &idx_arg in &args[block_num_params as usize..] {
                    if has_loose_bvar_in(&store, idx_arg, p_bvar) {
                        return Ok(false);
                    }
                }
                for &p_arg in &args[..block_num_params as usize] {
                    if has_loose_bvar_in(&store, p_arg, p_bvar) {
                        let clean = strip_mdata_in(&store, p_arg)?;
                        match store.get_expr(clean) {
                            Some(an) if an.tag == ExprTag::BVar => {}
                            _ => return Ok(false),
                        }
                    }
                }
                break;
            }
            let Some(ext) = oracle.lookup_external_inductive(hname) else {
                return Ok(false);
            };
            if args.len() < ext.num_params as usize {
                return Ok(false);
            }
            {
                let store = OracleStore(arena, oracle);
                for &idx_arg in &args[ext.num_params as usize..] {
                    if has_loose_bvar_in(&store, idx_arg, p_bvar) {
                        return Ok(false);
                    }
                }
            }
            let Some(flags) = ext.positive_params else {
                return Ok(false);
            };
            for (j, &p_arg) in args[..ext.num_params as usize].iter().enumerate() {
                if has_loose_bvar_in(&OracleStore(arena, oracle), p_arg, p_bvar) {
                    if !flags.get(j).copied().unwrap_or(false) {
                        return Ok(false);
                    }
                    work.push((p_arg, inner_d, true));
                }
            }
            break;
        }
    }

    Ok(true)
}

type RecBinderDomains = (Vec<ExprId>, Vec<ExprId>, Vec<ExprId>);

/// Extract `(param_domains, motive_types, minor_types)` from a synthesized recursor type `rec_ty`
/// (which has exact telescope `params(N) -> motives(M) -> minors(K) -> ...`) for `rule.rhs` synthesis.
fn extract_rec_binder_domains(
    pool: &ExprPool<'_>,
    mut rec_ty: ExprId,
    n_params: usize,
    n_motives: usize,
    n_minors: usize,
) -> Result<RecBinderDomains, PositivityError> {
    let mut params = Vec::with_capacity(n_params);
    let mut motives = Vec::with_capacity(n_motives);
    let mut minors = Vec::with_capacity(n_minors);

    for _ in 0..n_params {
        rec_ty = pool.strip_mdata(rec_ty);
        let Some(node) = pool.get_expr(rec_ty) else {
            return Err(PositivityError::InvalidArenaRef("rec param out of bounds".into()));
        };
        if node.tag != ExprTag::ForallE {
            return Err(PositivityError::InvalidArenaRef("rec param not ForallE".into()));
        }
        params.push(ExprId(node.a));
        rec_ty = ExprId(node.b);
    }
    for _ in 0..n_motives {
        rec_ty = pool.strip_mdata(rec_ty);
        let Some(node) = pool.get_expr(rec_ty) else {
            return Err(PositivityError::InvalidArenaRef("rec motive out of bounds".into()));
        };
        if node.tag != ExprTag::ForallE {
            return Err(PositivityError::InvalidArenaRef("rec motive not ForallE".into()));
        }
        motives.push(ExprId(node.a));
        rec_ty = ExprId(node.b);
    }
    for _ in 0..n_minors {
        rec_ty = pool.strip_mdata(rec_ty);
        let Some(node) = pool.get_expr(rec_ty) else {
            return Err(PositivityError::InvalidArenaRef("rec minor out of bounds".into()));
        };
        if node.tag != ExprTag::ForallE {
            return Err(PositivityError::InvalidArenaRef("rec minor not ForallE".into()));
        }
        minors.push(ExprId(node.a));
        rec_ty = ExprId(node.b);
    }

    Ok((params, motives, minors))
}

/// Full 6-stage verification of an atomic `InductiveBlockRef`:
/// 1. `validate_inductive_block_structure` + `loose_bvar_range == 0`
/// 2. `check_inductive_types` (peel params + indices via `whnf`, mutual `is_def_eq`, `Sort` result, `is_equiv`)
/// 3. Register `block.types` in `tc.temp_inds`; typecheck raw `ctor.ty` BEFORE nested expansion,
///    verify param domains `is_def_eq`, `check_ctor_positivity`, `field_universe_constraint`
/// 4. `elim_nested_inductive` (worklist expansion of nested & transitive nested inductives into `I_ext`)
/// 5. `build_and_verify_inductive_metadata_in` + `positive_params` (caller persists `raw_result_level`)
/// 6. Synthesize recursors on `I_ext`, `restore_nested_rec`, match `block.recs` by name,
///    `validate_recursor_metadata`, and `expr_strict_alpha_eq_in` (ZERO proof irrelevance!)
pub fn check_inductive_block<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    block: &InductiveBlockRef<'_>,
) -> Result<InductiveBlockSummary, KernelError> {
    let arena = env.arena;

    // Stage 1: Structural & Namespace Validation + closedness (`loose_bvar_range == 0`).
    validate_inductive_block_structure(arena, block, |n| env.is_registered(tc.decl_cutoff, n))?;
    let check_closed = |e: ExprId, decl: NameId| -> Result<(), KernelError> {
        let Some(hot) = arena.expr_hot.get(e.0 as usize) else {
            return Err(KernelError::new(
                "IND_INVALID",
                format!("ExprId({}) out of bounds in {}", e.0, name_to_string(arena, decl)),
            ));
        };
        if hot.loose_bvar_range != 0
            && (hot.loose_bvar_range != u16::MAX
                || crate::kernel::decl::expr_has_loose_bvar_exact(arena, e))
        {
            return Err(KernelError::new(
                "LOOSE_BVAR",
                format!(
                    "declaration {} contains loose BVar (range={})",
                    name_to_string(arena, decl),
                    hot.loose_bvar_range
                ),
            ));
        }
        if (hot.flags & crate::types::expr_flags::HAS_FVAR) != 0 {
            return Err(KernelError::new(
                "LOOSE_FVAR",
                format!(
                    "declaration {} contains free variable (FVar)",
                    name_to_string(arena, decl),
                ),
            ));
        }
        Ok(())
    };
    for ind in block.types {
        check_closed(ind.ty, ind.name)?;
    }
    for ctor in block.ctors {
        check_closed(ctor.ty, ctor.name)?;
    }
    for rec in block.recs {
        check_closed(rec.ty, rec.name)?;
        for rule in &rec.rules {
            check_closed(rule.rhs, rec.name)?;
        }
    }

    let block_lps = &block.types[0].level_params;
    let num_params = block.types[0].num_params;
    let block_is_unsafe = block.types.iter().any(|t| t.is_unsafe);

    // Verify any encountered `outParam`/`semiOutParam`/`optParam`/`autoParam` lazily on demand
    // so unrelated inductives never read uncompleted DAG siblings or redo annotation checks.
    let mut verified_anns = LazyTypeAnnotations::new(env, tc.decl_cutoff);

    // Reset per-declaration workspace with block's level params.
    tc.reset_for_decl(env, block_lps);
    let base_ctx_mark = tc.local_ctx.len();

    // Stage 2: `check_inductive_types`
    let mut param_fvars: Vec<FVarId> = Vec::with_capacity(num_params as usize);
    let mut param_domains_fvar: Vec<ExprId> = Vec::with_capacity(num_params as usize);
    let mut param_domains_bvar: Vec<ExprId> = Vec::with_capacity(num_params as usize);
    let mut ind_index_domains_bvar: Vec<Vec<ExprId>> = Vec::with_capacity(block.types.len());
    let mut result_level_0 = LevelId::ZERO;

    for (ind_idx, ind) in block.types.iter().enumerate() {
        let ind_ty_sort = infer::infer_type(env, tc, ind.ty)?;
        let _ = infer::ensure_sort(env, tc, ind_ty_sort)?;

        let mut cur = ind.ty;
        for p in 0..num_params {
            let w = whnf::whnf(env, tc, cur)?;
            cur = tc.pool.strip_mdata(w);
            let Some(node) = tc.pool.get_expr(cur) else {
                return Err(PositivityError::InvalidArenaRef("ind param out of bounds".into()).into());
            };
            if node.tag != ExprTag::ForallE {
                return Err(PositivityError::ParamCountMismatch {
                    decl: ind.name,
                    expected: num_params,
                    actual: p,
                }
                .into());
            }
            let dom = ExprId(node.a);
            let body = ExprId(node.b);
            let info = tc
                .pool
                .get_binder(cur)
                .map(|cb| cb.info)
                .unwrap_or(BinderInfo::Default);
            if ind_idx == 0 {
                let dom_bvar = abstract_fvars(&mut tc.pool, dom, &param_fvars);
                let dom_bvar = verified_anns.strip(&mut tc.pool, dom_bvar);
                let fv = tc.local_ctx.push_local(dom, info);
                param_fvars.push(fv);
                param_domains_fvar.push(dom);
                param_domains_bvar.push(dom_bvar);
                let fv_e = tc.pool.mk_fvar(fv);
                cur = tc.pool.instantiate_bvar0(body, fv_e);
            } else {
                if !defeq::is_def_eq(env, tc, dom, param_domains_fvar[p as usize])? {
                    return Err(KernelError::new(
                        "IND_MUTUAL_PARAM_MISMATCH",
                        format!(
                            "mutual inductive {} parameter #{p} does not match {}",
                            name_to_string(arena, ind.name),
                            name_to_string(arena, block.types[0].name)
                        ),
                    ));
                }
                let fv = param_fvars[p as usize];
                let fv_e = tc.pool.mk_fvar(fv);
                cur = tc.pool.instantiate_bvar0(body, fv_e);
            }
        }

        let after_params_mark = tc.local_ctx.len();
        let mut idx_fvars: Vec<FVarId> = Vec::new();
        let mut idx_domains_bvar: Vec<ExprId> = Vec::new();
        let mut computed_indices: u32 = 0;

        loop {
            let w = whnf::whnf(env, tc, cur)?;
            cur = tc.pool.strip_mdata(w);
            let Some(node) = tc.pool.get_expr(cur) else {
                return Err(PositivityError::InvalidArenaRef("ind index out of bounds".into()).into());
            };
            if node.tag == ExprTag::ForallE {
                let dom = ExprId(node.a);
                let body = ExprId(node.b);
                let info = tc
                    .pool
                    .get_binder(cur)
                    .map(|cb| cb.info)
                    .unwrap_or(BinderInfo::Default);
                let mut fvs_in_scope = param_fvars.clone();
                fvs_in_scope.extend_from_slice(&idx_fvars);
                let dom_bvar = abstract_fvars(&mut tc.pool, dom, &fvs_in_scope);
                let dom_bvar = verified_anns.strip(&mut tc.pool, dom_bvar);
                let fv = tc.local_ctx.push_local(dom, info);
                idx_fvars.push(fv);
                idx_domains_bvar.push(dom_bvar);
                computed_indices += 1;
                let fv_e = tc.pool.mk_fvar(fv);
                cur = tc.pool.instantiate_bvar0(body, fv_e);
            } else {
                break;
            }
        }

        if computed_indices != ind.num_indices {
            tc.local_ctx.pop_to(base_ctx_mark);
            return Err(PositivityError::MetadataMismatch {
                decl: ind.name,
                field: "num_indices",
                expected: computed_indices.to_string(),
                actual: ind.num_indices.to_string(),
            }
            .into());
        }

        let Some(final_node) = tc.pool.get_expr(cur) else {
            tc.local_ctx.pop_to(base_ctx_mark);
            return Err(PositivityError::NonSortResult {
                ind: ind.name,
                expr: cur,
            }
            .into());
        };
        if final_node.tag != ExprTag::Sort {
            tc.local_ctx.pop_to(base_ctx_mark);
            return Err(PositivityError::NonSortResult {
                ind: ind.name,
                expr: cur,
            }
            .into());
        }
        let res_lvl = LevelId(final_node.a);
        if ind_idx == 0 {
            result_level_0 = res_lvl;
        } else if !tc.pool.levels.is_equiv(res_lvl, result_level_0) {
            tc.local_ctx.pop_to(base_ctx_mark);
            return Err(KernelError::new(
                "IND_MUTUAL_LEVEL_MISMATCH",
                format!(
                    "mutual inductive {} result level does not match {}",
                    name_to_string(arena, ind.name),
                    name_to_string(arena, block.types[0].name)
                ),
            ));
        }

        ind_index_domains_bvar.push(idx_domains_bvar);
        tc.local_ctx.pop_to(after_params_mark);
    }

    // Stage 3: Register `block.types` in `tc.temp_inds`, typecheck raw `ctor.ty` BEFORE nested expansion.
    tc.temp_inds.clear();
    for ind in block.types {
        tc.temp_inds.insert(ind.name, ind.clone());
    }

    let res = check_inductive_block_stages_3_to_6(
        env,
        tc,
        block,
        &param_fvars,
        &param_domains_fvar,
        &param_domains_bvar,
        &ind_index_domains_bvar,
        result_level_0,
        block_is_unsafe,
        &mut verified_anns,
    );

    // Always clear `tc.temp_inds` and `tc.local_ctx` even on failure!
    tc.temp_inds.clear();
    tc.local_ctx.pop_to(base_ctx_mark);
    res
}

fn find_matching_nested_entry<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nested_entries: &[NestedEntry],
    param_fvars: &[FVarId],
    outer_ind: NameId,
    inst_levels: &[LevelId],
    shifted_params: &[ExprId],
) -> Result<Option<usize>, KernelError> {
    let num_params = param_fvars.len() as u32;
    let mut param_fvars_expr: Option<Vec<ExprId>> = None;
    for (k, existing) in nested_entries.iter().enumerate() {
        if existing.outer_ind == outer_ind
            && tc.pool.levels.is_equiv_slice(&existing.inst_levels, inst_levels)
            && existing.shifted_params.len() == shifted_params.len()
        {
            let mut all_eq = true;
            for (&a, &b) in existing.shifted_params.iter().zip(shifted_params.iter()) {
                if expr_strict_alpha_eq_in(&tc.pool, a, b) {
                    continue;
                }
                // Restore synthetic `AUX_IND_NAME_BIT` placeholders back to real environment
                // constants before calling `is_def_eq` -> `infer_type` (which formats names
                // against `GlobalArena::names`).
                let a_restored = restore_nested_rec(&mut tc.pool, a, nested_entries, num_params);
                let b_restored = restore_nested_rec(&mut tc.pool, b, nested_entries, num_params);
                if expr_strict_alpha_eq_in(&tc.pool, a_restored, b_restored) {
                    continue;
                }
                let fvs = param_fvars_expr.get_or_insert_with(|| {
                    param_fvars
                        .iter()
                        .rev()
                        .map(|&fv| tc.pool.mk_fvar(fv))
                        .collect()
                });
                let a_inst = tc.pool.instantiate_bvars(a_restored, fvs);
                let b_inst = tc.pool.instantiate_bvars(b_restored, fvs);
                if !defeq::is_def_eq(env, tc, a_inst, b_inst)? {
                    all_eq = false;
                    break;
                }
            }
            if all_eq {
                return Ok(Some(k));
            }
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn find_or_push_nested<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nested_entries: &mut Vec<NestedEntry>,
    aux_ctor_seq: &mut u32,
    param_fvars: &[FVarId],
    num_params: u32,
    block_is_unsafe: bool,
    outer_ind: NameId,
    inst_levels: &[LevelId],
    raw_param_args: &[ExprId],
    field_depth: u32,
    ctor_name: NameId,
) -> Result<usize, KernelError> {
    let arena = env.arena;
    let shift_delta = -((field_depth - num_params) as i32);
    let shifted_params: Box<[ExprId]> = raw_param_args
        .iter()
        .map(|&q| tc.pool.shift_bvars(q, shift_delta, 0))
        .collect();

    // Deduplicate in discovery order
    if let Some(k) = find_matching_nested_entry(
        env,
        tc,
        nested_entries,
        param_fvars,
        outer_ind,
        inst_levels,
        &shifted_params,
    )? {
        return Ok(k);
    }

    let Some(j_decl_id) = env.get_registered(tc.decl_cutoff, outer_ind) else {
        return Err(PositivityError::NestedInductiveInvalid {
            ctor: ctor_name,
            outer_ind,
            detail: "external inductive not declared".into(),
        }
        .into());
    };
    let Decl::Inductive(j_info) = &arena.decls[j_decl_id.0 as usize] else {
        return Err(PositivityError::NestedInductiveInvalid {
            ctor: ctor_name,
            outer_ind,
            detail: "target is not an inductive type".into(),
        }
        .into());
    };
    if j_info.is_unsafe && !block_is_unsafe {
        return Err(PositivityError::NestedInductiveInvalid {
            ctor: ctor_name,
            outer_ind,
            detail: "safe inductive cannot nest inside unsafe inductive".into(),
        }
        .into());
    }

    let k = nested_entries.len();
    let aux_ind_name = NameId(AUX_IND_NAME_BIT | (k as u32));
    let orig_ctor_names = j_info.ctors.clone();
    let mut aux_ctor_names = Vec::with_capacity(orig_ctor_names.len());
    for _ in &orig_ctor_names {
        aux_ctor_names.push(NameId(AUX_CTOR_NAME_BIT | *aux_ctor_seq));
        *aux_ctor_seq += 1;
    }

    nested_entries.push(NestedEntry {
        aux_ind_name,
        outer_ind,
        inst_levels: inst_levels.to_vec().into_boxed_slice(),
        shifted_params,
        orig_ctor_names,
        aux_ctor_names: aux_ctor_names.into_boxed_slice(),
        num_indices: j_info.num_indices,
        index_domains_bvar: Vec::new(),
        aux_ctors: Vec::new(),
        aux_ctor_analyses: Vec::new(),
    });
    Ok(k)
}

#[allow(clippy::too_many_arguments)]
fn resolve_rec_target<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    nested_entries: &[NestedEntry],
    ind_idx_by_name: &FxHashMap<NameId, usize>,
    num_block_types: usize,
    param_fvars: &[FVarId],
    num_params: u32,
    outcome: &PositivityOutcome,
) -> Result<Option<usize>, KernelError> {
    match outcome {
        PositivityOutcome::NonRecursive => Ok(None),
        PositivityOutcome::Recursive { target, .. } => {
            if let Some(&idx) = ind_idx_by_name.get(target) {
                Ok(Some(idx))
            } else {
                let aux_pos = nested_entries
                    .iter()
                    .position(|e| e.aux_ind_name == *target)
                    .ok_or_else(|| {
                        KernelError::new("IND_INTERNAL", "unknown recursive target in I_ext")
                    })?;
                Ok(Some(num_block_types + aux_pos))
            }
        }
        PositivityOutcome::NestedRecursive {
            outer_ind,
            inst_levels,
            nested_param_args,
            field_depth,
            ..
        } => {
            let shift_delta = -((*field_depth - num_params) as i32);
            let shifted_params: Vec<ExprId> = nested_param_args
                .iter()
                .map(|&q| tc.pool.shift_bvars(q, shift_delta, 0))
                .collect();
            if let Some(k) = find_matching_nested_entry(
                env,
                tc,
                nested_entries,
                param_fvars,
                *outer_ind,
                inst_levels,
                &shifted_params,
            )? {
                return Ok(Some(num_block_types + k));
            }
            Err(KernelError::new(
                "IND_INTERNAL",
                "missing nested entry during recursor synthesis",
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_inductive_block_stages_3_to_6<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    block: &InductiveBlockRef<'_>,
    param_fvars: &[FVarId],
    param_domains_fvar: &[ExprId],
    param_domains_bvar: &[ExprId],
    ind_index_domains_bvar: &[Vec<ExprId>],
    result_level_0: LevelId,
    block_is_unsafe: bool,
    verified_anns: &mut LazyTypeAnnotations<'a, '_>,
) -> Result<InductiveBlockSummary, KernelError> {
    let arena = env.arena;
    let block_lps = &block.types[0].level_params;
    let num_params = block.types[0].num_params;

    let block_names: Vec<NameId> = block.types.iter().map(|t| t.name).collect();
    let mut num_indices_by_ind: FxHashMap<NameId, u32> = FxHashMap::default();
    let mut ind_idx_by_name: FxHashMap<NameId, usize> = FxHashMap::default();
    for (i, ind) in block.types.iter().enumerate() {
        num_indices_by_ind.insert(ind.name, ind.num_indices);
        ind_idx_by_name.insert(ind.name, i);
    }

    let base_ctx = InductiveCheckCtx {
        all_inds: &block_names,
        num_indices_by_ind: &num_indices_by_ind,
        level_params: block_lps,
        num_params,
        is_unsafe: block_is_unsafe,
    };

    let after_params_mark = tc.local_ctx.len();
    let mut ctor_analyses: Vec<CtorAnalysis> = Vec::with_capacity(block.ctors.len());
    let mut ctor_whnf_fields: Vec<Vec<ExprId>> = Vec::with_capacity(block.ctors.len());
    let mut ctor_elim_by_ind: Vec<Vec<CtorElimSummary>> = vec![Vec::new(); block.types.len()];
    let mut ctor_nfields_by_ind: Vec<Vec<u32>> = vec![Vec::new(); block.types.len()];

    for ctor in block.ctors {
        // CRITICAL: Typecheck raw `ctor.ty` BEFORE any nested expansion (`nested-unused-param`!).
        // Check in empty local_ctx (`tc.local_ctx` temporarily popped? `infer_type` on closed `ctor.ty`
        // ignores `local_ctx` because `ctor.ty` has no `FVar`s, only closed `BVar`s).
        let ctor_ty_sort = infer::infer_type(env, tc, ctor.ty)?;
        let _ = infer::ensure_sort(env, tc, ctor_ty_sort)?;

        // Verify parameter domains match `ind_0` via `is_def_eq`, and build FVar-instantiated field telescope.
        let mut cur = tc.pool.strip_mdata(ctor.ty);
        for p in 0..num_params {
            let Some(node) = tc.pool.get_expr(cur) else {
                return Err(PositivityError::InvalidArenaRef("ctor param out of bounds".into()).into());
            };
            if node.tag != ExprTag::ForallE {
                return Err(PositivityError::CtorTooFewParams {
                    ctor: ctor.name,
                    expected: num_params,
                    actual: p,
                }
                .into());
            }
            let dom = ExprId(node.a);
            let body = ExprId(node.b);
            if !defeq::is_def_eq(env, tc, dom, param_domains_fvar[p as usize])? {
                return Err(KernelError::new(
                    "CTOR_PARAM_MISMATCH",
                    format!(
                        "constructor {} parameter #{p} type mismatch",
                        name_to_string(arena, ctor.name)
                    ),
                ));
            }
            let fv_e = tc.pool.mk_fvar(param_fvars[p as usize]);
            let next_cur = tc.pool.instantiate_bvar0(body, fv_e);
            cur = tc.pool.strip_mdata(next_cur);
        }

        // Strict positivity check on syntactic constructor shape.
        let analysis = {
            let mut oracle = EnvInductiveOracle::new(env, tc);
            let res = check_ctor_positivity(arena, &mut oracle, ctor, &base_ctx);
            if let Some(err) = oracle.last_error.take() {
                return Err(err);
            }
            res?
        };

        // Field universe constraints + FieldElimInfo + stripped field domains for recursor synthesis (`optParam`!).
        let mut field_elims = Vec::with_capacity(analysis.num_fields as usize);
        let mut whnf_fields = Vec::with_capacity(analysis.num_fields as usize);
        let result_is_zero = tc.pool.levels.is_zero(result_level_0);
        for j in 0..analysis.num_fields {
            let Some(node) = tc.pool.get_expr(cur) else {
                return Err(PositivityError::InvalidArenaRef("ctor field out of bounds".into()).into());
            };
            if node.tag != ExprTag::ForallE {
                return Err(PositivityError::CtorFieldCountMismatch {
                    ctor: ctor.name,
                    expected: j,
                    actual: analysis.num_fields,
                }
                .into());
            }
            let fdom = ExprId(node.a);
            let fbody = ExprId(node.b);
            let info = tc
                .pool
                .get_binder(cur)
                .map(|cb| cb.info)
                .unwrap_or(BinderInfo::Default);

            let f_sort_ty = infer::infer_type(env, tc, fdom)?;
            let f_sort = infer::ensure_sort(env, tc, f_sort_ty)?;
            if !result_is_zero && !tc.pool.levels.is_leq(f_sort, result_level_0) {
                return Err(PositivityError::UniverseConstraintViolation {
                    ctor: ctor.name,
                    field_idx: j,
                    field_level: f_sort,
                    ind_level: result_level_0,
                }
                .into());
            }

            let fdom_stripped =
                verified_anns.strip(&mut tc.pool, analysis.fields[j as usize].field_ty);
            whnf_fields.push(fdom_stripped);

            field_elims.push(FieldElimInfo {
                is_prop: tc.pool.levels.is_zero(f_sort),
                appears_directly_as_index: analysis.fields[j as usize].appears_directly_as_index,
            });

            let fv = tc.local_ctx.push_local(fdom, info);
            let fv_e = tc.pool.mk_fvar(fv);
            let next_cur = tc.pool.instantiate_bvar0(fbody, fv_e);
            cur = tc.pool.strip_mdata(next_cur);
        }
        tc.local_ctx.pop_to(after_params_mark);

        let owner_idx = ind_idx_by_name[&ctor.indep_ind];
        ctor_elim_by_ind[owner_idx].push(CtorElimSummary {
            fields: field_elims.into_boxed_slice(),
        });
        ctor_nfields_by_ind[owner_idx].push(analysis.num_fields);
        ctor_analyses.push(analysis);
        ctor_whnf_fields.push(whnf_fields);
    }

    // Stage 4: Nested Inductive Expansion (`elim_nested_inductive`)
    let block_level_exprs: Vec<LevelId> = block_lps
        .iter()
        .map(|&lp| tc.pool.levels.mk_param(lp))
        .collect();

    let mut nested_entries: Vec<NestedEntry> = Vec::new();
    let mut aux_ctor_seq: u32 = 0;

    // Seed initial nested entries from block.ctors
    for (c_i, analysis) in ctor_analyses.iter().enumerate() {
        for f in &analysis.fields {
            if let PositivityOutcome::NestedRecursive {
                outer_ind,
                inst_levels,
                nested_param_args,
                field_depth,
                ..
            } = &f.outcome
            {
                find_or_push_nested(
                    env,
                    tc,
                    &mut nested_entries,
                    &mut aux_ctor_seq,
                    param_fvars,
                    num_params,
                    block_is_unsafe,
                    *outer_ind,
                    inst_levels,
                    nested_param_args,
                    *field_depth,
                    block.ctors[c_i].name,
                )?;
            }
        }
    }

    // Worklist loop expanding nested inductives (handles transitive nested inductives like `Array -> List`)
    let mut next_expand = 0usize;
    let mut ext_ind_names: Vec<NameId> = block_names.clone();
    let mut ext_num_indices_by_ind = num_indices_by_ind.clone();
    let mut computed_is_rec = ctor_analyses.iter().any(|a| a.is_rec);
    let mut computed_is_reflexive = ctor_analyses.iter().any(|a| a.is_reflexive);

    // Pre-compute primary block `can_elim_to_type` check wrt `num_nested` (if `nested_entries` is non-empty,
    // `num_nested > 0`, so `can_elim_to_type` is `level_is_not_zero_in(&tc.pool, result_level_0)`).
    let block_can_elim_if_nested = level_is_not_zero_in(&tc.pool, result_level_0);

    while next_expand < nested_entries.len() {
        let entry_idx = next_expand;
        next_expand += 1;

        let (aux_ind_name, outer_ind, inst_levels, shifted_params, aux_ctor_names) = {
            let e = &nested_entries[entry_idx];
            (
                e.aux_ind_name,
                e.outer_ind,
                e.inst_levels.clone(),
                e.shifted_params.clone(),
                e.aux_ctor_names.clone(),
            )
        };

        let diag_ctor = block.ctors.first().map_or(NameId::ANONYMOUS, |c| c.name);
        let Some(j_decl_id) = env.get_registered(tc.decl_cutoff, outer_ind) else {
            return Err(PositivityError::NestedInductiveInvalid {
                ctor: diag_ctor,
                outer_ind,
                detail: "external inductive not declared".into(),
            }
            .into());
        };
        let Decl::Inductive(j_info) = &arena.decls[j_decl_id.0 as usize] else {
            return Err(PositivityError::NestedInductiveInvalid {
                ctor: diag_ctor,
                outer_ind,
                detail: "target is not an inductive type".into(),
            }
            .into());
        };
        let Some(j_meta) = env.get_ind_meta(tc.decl_cutoff, outer_ind) else {
            return Err(PositivityError::NestedInductiveInvalid {
                ctor: diag_ctor,
                outer_ind,
                detail: "missing inductive metadata for external inductive".into(),
            }
            .into());
        };
        let j_result_level = env.resolve_persisted_level(&mut tc.pool.levels, j_meta.result_level);
        let aux_result_level = tc.pool.levels.instantiate_level_params(
            j_result_level,
            &j_info.level_params,
            &inst_levels,
        );
        if block_can_elim_if_nested
            && !(j_meta.can_elim_to_type || level_is_not_zero_in(&tc.pool, aux_result_level))
        {
            return Err(PositivityError::NestedInductiveInvalid {
                ctor: diag_ctor,
                outer_ind,
                detail: "nested inductive does not support large elimination".into(),
            }
            .into());
        }

        // Instantiate `j_info.ty` with `inst_levels` and `shifted_params`, peel `num_indices` domains
        let mut j_ty_cur = tc
            .pool
            .subst_levels(j_info.ty, &j_info.level_params, &inst_levels);
        for &q in shifted_params.iter() {
            let w = whnf::whnf(env, tc, j_ty_cur)?;
            j_ty_cur = tc.pool.strip_mdata(w);
            let Some(node) = tc.pool.get_expr(j_ty_cur) else {
                return Err(PositivityError::InvalidArenaRef("nested ind ty out of bounds".into()).into());
            };
            if node.tag != ExprTag::ForallE {
                return Err(PositivityError::NestedInductiveInvalid {
                    ctor: diag_ctor,
                    outer_ind,
                    detail: "nested inductive type shorter than num_params".into(),
                }
                .into());
            }
            j_ty_cur = tc.pool.instantiate_bvar0(ExprId(node.b), q);
        }
        let mut aux_index_domains_bvar = Vec::with_capacity(j_info.num_indices as usize);
        for _ in 0..j_info.num_indices {
            let w = whnf::whnf(env, tc, j_ty_cur)?;
            j_ty_cur = tc.pool.strip_mdata(w);
            let Some(node) = tc.pool.get_expr(j_ty_cur) else {
                return Err(PositivityError::InvalidArenaRef("nested ind idx out of bounds".into()).into());
            };
            if node.tag != ExprTag::ForallE {
                return Err(PositivityError::NestedInductiveInvalid {
                    ctor: diag_ctor,
                    outer_ind,
                    detail: "nested inductive type shorter than num_indices".into(),
                }
                .into());
            }
            let idx_dom_stripped = verified_anns.strip(&mut tc.pool, ExprId(node.a));
            aux_index_domains_bvar.push(idx_dom_stripped);
            // Keep BVar telescope as-is by advancing into `node.b` directly (BVars in `node.b` already
            // reference `0..j` for earlier indices and `j..j+N` for outer params!).
            j_ty_cur = ExprId(node.b);
        }

        ext_ind_names.push(aux_ind_name);
        ext_num_indices_by_ind.insert(aux_ind_name, j_info.num_indices);

        // Instantiate all constructors of `J`
        let mut aux_ctors = Vec::with_capacity(j_info.ctors.len());
        let mut aux_analyses = Vec::with_capacity(j_info.ctors.len());
        let ext_ctx = InductiveCheckCtx {
            all_inds: &ext_ind_names,
            num_indices_by_ind: &ext_num_indices_by_ind,
            level_params: block_lps,
            num_params,
            is_unsafe: block_is_unsafe,
        };

        for (c_j_idx, &orig_ctor_name) in j_info.ctors.iter().enumerate() {
            let Some(orig_ctor) = env.get_ctor(tc.decl_cutoff, orig_ctor_name) else {
                return Err(PositivityError::NestedInductiveInvalid {
                    ctor: orig_ctor_name,
                    outer_ind,
                    detail: "missing constructor for external inductive".into(),
                }
                .into());
            };
            let mut c_cur =
                tc.pool
                    .subst_levels(orig_ctor.ty, &orig_ctor.level_params, &inst_levels);
            for &q in shifted_params.iter() {
                c_cur = tc.pool.strip_mdata(c_cur);
                let Some(node) = tc.pool.get_expr(c_cur) else {
                    return Err(PositivityError::InvalidArenaRef("nested ctor param out of bounds".into()).into());
                };
                if node.tag != ExprTag::ForallE {
                    return Err(PositivityError::NestedInductiveInvalid {
                        ctor: orig_ctor_name,
                        outer_ind,
                        detail: "nested ctor shorter than num_params".into(),
                    }
                    .into());
                }
                c_cur = tc.pool.instantiate_bvar0(ExprId(node.b), q);
            }

            // Replace `J.{ls} shifted_params` with `aux_ind_name.{block_lps} p_0..p_{N-1}`
            let mut replaced_body = replace_nested_app_in_expr(
                &mut tc.pool,
                c_cur,
                outer_ind,
                j_info.num_params,
                &inst_levels,
                &shifted_params,
                aux_ind_name,
                &block_level_exprs,
                num_params,
            );

            // Wrap outer `num_params` binders around `replaced_body`
            for a in (0..num_params as usize).rev() {
                replaced_body = tc.pool.mk_forall(
                    NameId::ANONYMOUS,
                    param_domains_bvar[a],
                    replaced_body,
                    BinderInfo::Default,
                );
            }

            let aux_ctor_info = ConstructorInfo {
                name: aux_ctor_names[c_j_idx],
                level_params: block_lps.clone(),
                ty: replaced_body,
                indep_ind: aux_ind_name,
                cidx: c_j_idx as u32,
                num_params,
                num_fields: orig_ctor.num_fields,
                is_unsafe: block_is_unsafe,
            };

            let mut analysis = {
                let mut oracle = EnvInductiveOracle::new(env, tc);
                let res = check_ctor_positivity(arena, &mut oracle, &aux_ctor_info, &ext_ctx);
                if let Some(err) = oracle.last_error.take() {
                    return Err(err);
                }
                res?
            };

            if analysis.is_rec {
                computed_is_rec = true;
            }
            if analysis.is_reflexive {
                computed_is_reflexive = true;
            }

            // Discover any transitive nested occurrences (e.g., `Array Syntax -> List Syntax`)
            for f in &analysis.fields {
                if let PositivityOutcome::NestedRecursive {
                    outer_ind: next_outer,
                    inst_levels: next_lvls,
                    nested_param_args: next_params,
                    field_depth,
                    ..
                } = &f.outcome
                {
                    find_or_push_nested(
                        env,
                        tc,
                        &mut nested_entries,
                        &mut aux_ctor_seq,
                        param_fvars,
                        num_params,
                        block_is_unsafe,
                        *next_outer,
                        next_lvls,
                        next_params,
                        *field_depth,
                        orig_ctor_name,
                    )?;
                }
            }

            // Strip verified transparent identity annotations (`outParam`/`semiOutParam`/`optParam`/`autoParam`)
            // on `aux_ctor_info` field domains for recursor synthesis.
            for f in &mut analysis.fields {
                f.field_ty = verified_anns.strip(&mut tc.pool, f.field_ty);
            }

            aux_ctors.push(aux_ctor_info);
            aux_analyses.push(analysis);
        }

        nested_entries[entry_idx].index_domains_bvar = aux_index_domains_bvar;
        nested_entries[entry_idx].aux_ctors = aux_ctors;
        nested_entries[entry_idx].aux_ctor_analyses = aux_analyses;
    }

    let computed_num_nested = nested_entries.len() as u32;

    // Stage 5: Metadata verification + `positive_params` computation (caller persists `raw_result_level`)
    let mut ind_metas = Vec::with_capacity(block.types.len());
    for (idx, ind) in block.types.iter().enumerate() {
        let meta = build_and_verify_inductive_metadata_in(
            &tc.pool,
            ind,
            result_level_0,
            ind.num_indices,
            computed_num_nested,
            computed_is_rec,
            computed_is_reflexive,
            &ctor_elim_by_ind[idx],
            &ctor_nfields_by_ind[idx],
        )?;
        ind_metas.push(meta);
    }

    // Build flattened `I_ext` target list and `I_ext` constructor list for Stage 5 (`positive_params`) & Stage 6.
    let mut all_ext: Vec<ExtIndTarget> = Vec::with_capacity(block.types.len() + nested_entries.len());
    let mut ext_ctors: Vec<ExtCtorRecord> = Vec::new();

    for (idx, ind) in block.types.iter().enumerate() {
        let start = ext_ctors.len();
        for &c_name in &ind.ctors {
            let c_pos = block
                .ctors
                .iter()
                .position(|c| c.name == c_name)
                .ok_or_else(|| KernelError::new("IND_INTERNAL", "missing ctor in block"))?;
            let mut analysis = ctor_analyses[c_pos].clone();
            for (fi, &wf) in ctor_whnf_fields[c_pos].iter().enumerate() {
                analysis.fields[fi].field_ty = wf;
            }
            let mut field_rec_targets = Vec::with_capacity(analysis.fields.len());
            for f in &analysis.fields {
                field_rec_targets.push(resolve_rec_target(
                    env,
                    tc,
                    &nested_entries,
                    &ind_idx_by_name,
                    block.types.len(),
                    param_fvars,
                    num_params,
                    &f.outcome,
                )?);
            }
            ext_ctors.push(ExtCtorRecord {
                ctor_info: block.ctors[c_pos].clone(),
                analysis,
                owner_ext_idx: idx,
                field_rec_targets,
            });
        }
        let len = ext_ctors.len() - start;
        all_ext.push(ExtIndTarget {
            name: ind.name,
            num_indices: ind.num_indices,
            index_domains_bvar: ind_index_domains_bvar[idx].clone(),
            ctor_range_start: start,
            ctor_range_len: len,
        });
    }

    for (k, entry) in nested_entries.iter().enumerate() {
        let owner_idx = block.types.len() + k;
        let start = ext_ctors.len();
        for (c_info, analysis) in entry.aux_ctors.iter().zip(entry.aux_ctor_analyses.iter()) {
            let mut field_rec_targets = Vec::with_capacity(analysis.fields.len());
            for f in &analysis.fields {
                field_rec_targets.push(resolve_rec_target(
                    env,
                    tc,
                    &nested_entries,
                    &ind_idx_by_name,
                    block.types.len(),
                    param_fvars,
                    num_params,
                    &f.outcome,
                )?);
            }
            ext_ctors.push(ExtCtorRecord {
                ctor_info: c_info.clone(),
                analysis: analysis.clone(),
                owner_ext_idx: owner_idx,
                field_rec_targets,
            });
        }
        let len = ext_ctors.len() - start;
        all_ext.push(ExtIndTarget {
            name: entry.aux_ind_name,
            num_indices: entry.num_indices,
            index_domains_bvar: entry.index_domains_bvar.clone(),
            ctor_range_start: start,
            ctor_range_len: len,
        });
    }

    let pos_params = {
        let mut oracle = EnvInductiveOracle::new(env, tc);
        let res = compute_positive_params_for_block(
            arena,
            &mut oracle,
            num_params,
            &ext_ind_names,
            &ext_ctors,
        );
        if let Some(err) = oracle.last_error.take() {
            return Err(err);
        }
        res?
    };

    let external_views: Vec<ExternalInductiveView> = block
        .types
        .iter()
        .map(|ind| ExternalInductiveView {
            name: ind.name,
            level_params: ind.level_params.clone(),
            num_params: ind.num_params,
            num_indices: ind.num_indices,
            is_unsafe: ind.is_unsafe,
            positive_params: Some(pos_params.clone()),
        })
        .collect();

    // Stage 6: Recursor Synthesis, Nested Restoration & Strict Alpha-Equivalence Check
    let expected_rec_count = all_ext.len();
    if block.recs.len() != expected_rec_count {
        return Err(PositivityError::RecursorCountMismatch {
            expected: expected_rec_count,
            actual: block.recs.len(),
        }
        .into());
    }

    let mut rec_names_by_ext: Vec<NameId> = Vec::with_capacity(expected_rec_count);
    for (target_idx, _) in all_ext.iter().enumerate() {
        let expected_name = if target_idx < block.types.len() {
            arena.lookup_name_str(block.types[target_idx].name, "rec")
        } else {
            let k = target_idx - block.types.len() + 1;
            arena.lookup_name_str(block.types[0].name, &format!("rec_{k}"))
        };
        let Some(rec_name) = expected_name else {
            return Err(PositivityError::RecursorCountMismatch {
                expected: expected_rec_count,
                actual: block.recs.len(),
            }
            .into());
        };
        rec_names_by_ext.push(rec_name);
    }

    let total_motives = all_ext.len() as u32;
    let total_minors = ext_ctors.len() as u32;

    let mut ih_info_map: FxHashMap<(usize, usize), (Vec<ExprId>, Vec<ExprId>)> =
        FxHashMap::default();
    {
        let mut oracle = EnvInductiveOracle::new(env, tc);
        for (ci, crec) in ext_ctors.iter().enumerate() {
            for (fi, opt_t) in crec.field_rec_targets.iter().enumerate() {
                if let Some(target_ext_idx) = opt_t {
                    let target_num_indices = all_ext[*target_ext_idx].num_indices;
                    let info = extract_recursive_field_ih_info(
                        arena,
                        &mut oracle,
                        crec.analysis.fields[fi].field_ty,
                        target_num_indices,
                    )?;
                    ih_info_map.insert((ci, fi), info);
                }
            }
        }
        if let Some(err) = oracle.last_error.take() {
            return Err(err);
        }
    }
    for (ih_doms, _) in ih_info_map.values_mut() {
        for dom in ih_doms.iter_mut() {
            *dom = verified_anns.strip(&mut tc.pool, *dom);
        }
    }

    for (target_idx, target) in all_ext.iter().enumerate() {
        let expected_name = rec_names_by_ext[target_idx];
        let Some(rec) = block.recs.iter().find(|r| r.name == expected_name) else {
            return Err(PositivityError::RecursorUnexpectedOrMissing {
                name: expected_name,
            }
            .into());
        };

        let is_primary = target_idx == 0;
        let expected_ctors_nfields: Vec<(NameId, u32)> = if target_idx < block.types.len() {
            (target.ctor_range_start..target.ctor_range_start + target.ctor_range_len)
                .map(|ci| {
                    (
                        ext_ctors[ci].ctor_info.name,
                        ext_ctors[ci].analysis.num_fields,
                    )
                })
                .collect()
        } else {
            let entry = &nested_entries[target_idx - block.types.len()];
            (target.ctor_range_start..target.ctor_range_start + target.ctor_range_len)
                .enumerate()
                .map(|(j, ci)| (entry.orig_ctor_names[j], ext_ctors[ci].analysis.num_fields))
                .collect()
        };

        validate_recursor_metadata(
            &ind_metas[0],
            rec,
            expected_name,
            is_primary,
            target.num_indices,
            total_motives,
            total_minors,
            &expected_ctors_nfields,
        )?;

        let u_elim_lvl = if ind_metas[0].can_elim_to_type {
            tc.pool.levels.mk_param(rec.level_params[0])
        } else {
            LevelId::ZERO
        };
        let rec_lvl_args: Vec<LevelId> = rec
            .level_params
            .iter()
            .map(|&lp| tc.pool.levels.mk_param(lp))
            .collect();

        let synth_rec_ty = synthesize_expected_rec_ty_with_ih(
            &mut tc.pool,
            param_domains_bvar,
            &block_level_exprs,
            u_elim_lvl,
            &all_ext,
            &ext_ctors,
            &ih_info_map,
            target_idx,
        );
        let restored_rec_ty =
            restore_nested_rec(&mut tc.pool, synth_rec_ty, &nested_entries, num_params);
        if !expr_strict_alpha_eq_with_levels(&mut tc.pool, rec.ty, restored_rec_ty) {
            let diff = describe_first_diff(arena, &mut tc.pool, rec.ty, restored_rec_ty);
            return Err(PositivityError::RecursorRuleMismatch {
                rec: rec.name,
                ctor: expected_name,
                detail: format!(
                    "recursor {} type does not strictly alpha-match synthesized type ({diff})",
                    name_to_string(arena, rec.name)
                ),
            }
            .into());
        }

        let (rec_params, rec_motives, rec_minors) = extract_rec_binder_domains(
            &tc.pool,
            synth_rec_ty,
            num_params as usize,
            total_motives as usize,
            total_minors as usize,
        )?;

        for (rule_idx, rule) in rec.rules.iter().enumerate() {
            let ext_c_idx = target.ctor_range_start + rule_idx;
            let synth_rhs = synthesize_expected_rule_rhs_with_ih(
                &mut tc.pool,
                &rec_params,
                &rec_motives,
                &rec_minors,
                &rec_names_by_ext,
                &rec_lvl_args,
                &ext_ctors,
                &ih_info_map,
                ext_c_idx,
            );
            let restored_rhs =
                restore_nested_rec(&mut tc.pool, synth_rhs, &nested_entries, num_params);
            if !expr_strict_alpha_eq_with_levels(&mut tc.pool, rule.rhs, restored_rhs) {
                let diff = describe_first_diff(arena, &mut tc.pool, rule.rhs, restored_rhs);
                return Err(PositivityError::RecursorRuleMismatch {
                    rec: rec.name,
                    ctor: rule.ctor,
                    detail: format!(
                        "recursor {} rule {} RHS does not strictly alpha-match synthesized RHS ({diff})",
                        name_to_string(arena, rec.name),
                        name_to_string(arena, rule.ctor)
                    ),
                }
                .into());
            }
        }
    }

    Ok(InductiveBlockSummary {
        ind_metas,
        external_views,
        raw_result_level: result_level_0,
    })
}

type IhInfoMap = FxHashMap<(usize, usize), (Vec<ExprId>, Vec<ExprId>)>;

#[allow(clippy::too_many_arguments)]
fn synthesize_expected_rec_ty_with_ih(
    pool: &mut ExprPool<'_>,
    param_domains_bvar: &[ExprId],
    block_ind_lvl_args: &[LevelId],
    u_elim_lvl: LevelId,
    all_ext: &[ExtIndTarget],
    ext_ctors: &[ExtCtorRecord],
    ih_info_map: &IhInfoMap,
    target_ext_idx: usize,
) -> ExprId {
    let n = param_domains_bvar.len() as u32;
    let m = all_ext.len() as u32;
    let k_total = ext_ctors.len() as u32;
    let target = &all_ext[target_ext_idx];
    let s_target = target.num_indices;

    // 1. Final body: `motive_{target} i_0..i_{s-1} major`
    let mut body = pool.mk_bvar(m - 1 - (target_ext_idx as u32) + k_total + s_target + 1);
    for j in 0..s_target {
        let iv = pool.mk_bvar(s_target - 1 - j + 1);
        body = pool.mk_app(body, iv);
    }
    let major_var = pool.mk_bvar(0);
    body = pool.mk_app(body, major_var);

    // 2. Major binder
    let mut major_ty = pool.mk_const(target.name, block_ind_lvl_args);
    for a in 0..n {
        let pv = pool.mk_bvar(n - 1 - a + m + k_total + s_target);
        major_ty = pool.mk_app(major_ty, pv);
    }
    for j in 0..s_target {
        let iv = pool.mk_bvar(s_target - 1 - j);
        major_ty = pool.mk_app(major_ty, iv);
    }
    body = pool.mk_forall(NameId::ANONYMOUS, major_ty, body, BinderInfo::Default);

    // 3. Target index binders
    for j in (0..s_target).rev() {
        let idx_dom = pool.shift_bvars(target.index_domains_bvar[j as usize], (m + k_total) as i32, j);
        body = pool.mk_forall(NameId::ANONYMOUS, idx_dom, body, BinderInfo::Default);
    }

    // 4. Minor binders
    for (c_idx, ctor_rec) in ext_ctors.iter().enumerate().rev() {
        let c_idx_u32 = c_idx as u32;
        let owner_idx = ctor_rec.owner_ext_idx;
        let f_count = ctor_rec.analysis.num_fields;

        let mut rec_field_ihs: Vec<(u32, usize, &Vec<ExprId>, &Vec<ExprId>)> = Vec::new();
        for (f_idx, opt_target) in ctor_rec.field_rec_targets.iter().enumerate() {
            if let Some(rec_target_idx) = opt_target {
                let (ih_doms, rec_indices) = &ih_info_map[&(c_idx, f_idx)];
                rec_field_ihs.push((f_idx as u32, *rec_target_idx, ih_doms, rec_indices));
            }
        }
        let total_ihs = rec_field_ihs.len() as u32;

        let mut minor_ty = pool.mk_bvar(m - 1 - (owner_idx as u32) + c_idx_u32 + f_count + total_ihs);
        for &idx_arg in &ctor_rec.analysis.index_args {
            let shifted_idx =
                shift_from_ctor_field(pool, idx_arg, f_count, m + c_idx_u32, total_ihs, 0);
            minor_ty = pool.mk_app(minor_ty, shifted_idx);
        }
        let mut ctor_app = pool.mk_const(ctor_rec.ctor_info.name, block_ind_lvl_args);
        for a in 0..n {
            let pv = pool.mk_bvar(n - 1 - a + m + c_idx_u32 + f_count + total_ihs);
            ctor_app = pool.mk_app(ctor_app, pv);
        }
        for j in 0..f_count {
            let fv = pool.mk_bvar(f_count - 1 - j + total_ihs);
            ctor_app = pool.mk_app(ctor_app, fv);
        }
        minor_ty = pool.mk_app(minor_ty, ctor_app);

        for (ih_pos, (f_idx, rec_target_idx, ih_doms, rec_indices)) in
            rec_field_ihs.iter().enumerate().rev()
        {
            let ih_pos_u32 = ih_pos as u32;
            let r = ih_doms.len() as u32;
            let field_shift = (f_count - *f_idx) + ih_pos_u32;
            let param_shift = m + c_idx_u32;

            let mut ih_ty = pool.mk_bvar(
                m - 1 - (*rec_target_idx as u32) + c_idx_u32 + f_count + ih_pos_u32 + r,
            );
            for &ridx in *rec_indices {
                let s_ridx = shift_from_ctor_field(pool, ridx, *f_idx, param_shift, field_shift, r);
                ih_ty = pool.mk_app(ih_ty, s_ridx);
            }
            let mut f_app = pool.mk_bvar(f_count - 1 - *f_idx + ih_pos_u32 + r);
            for t in 0..r {
                let av = pool.mk_bvar(r - 1 - t);
                f_app = pool.mk_app(f_app, av);
            }
            ih_ty = pool.mk_app(ih_ty, f_app);

            for (t, &dom_t) in ih_doms.iter().enumerate().rev() {
                let s_dom =
                    shift_from_ctor_field(pool, dom_t, *f_idx, param_shift, field_shift, t as u32);
                ih_ty = pool.mk_forall(NameId::ANONYMOUS, s_dom, ih_ty, BinderInfo::Default);
            }
            minor_ty = pool.mk_forall(NameId::ANONYMOUS, ih_ty, minor_ty, BinderInfo::Default);
        }

        for j in (0..f_count).rev() {
            let f_dom = pool.shift_bvars(
                ctor_rec.analysis.fields[j as usize].field_ty,
                (m + c_idx_u32) as i32,
                j,
            );
            minor_ty = pool.mk_forall(NameId::ANONYMOUS, f_dom, minor_ty, BinderInfo::Default);
        }

        body = pool.mk_forall(NameId::ANONYMOUS, minor_ty, body, BinderInfo::Default);
    }

    // 5. Motive binders
    let sort_elim = pool.mk_sort(u_elim_lvl);
    for (m_idx, ext_ind) in all_ext.iter().enumerate().rev() {
        let m_idx_u32 = m_idx as u32;
        let s_m = ext_ind.num_indices;
        let mut major_m_ty = pool.mk_const(ext_ind.name, block_ind_lvl_args);
        for a in 0..n {
            let pv = pool.mk_bvar(n - 1 - a + m_idx_u32 + s_m);
            major_m_ty = pool.mk_app(major_m_ty, pv);
        }
        for j in 0..s_m {
            let iv = pool.mk_bvar(s_m - 1 - j);
            major_m_ty = pool.mk_app(major_m_ty, iv);
        }
        let mut motive_ty =
            pool.mk_forall(NameId::ANONYMOUS, major_m_ty, sort_elim, BinderInfo::Default);
        for j in (0..s_m).rev() {
            let idx_dom =
                pool.shift_bvars(ext_ind.index_domains_bvar[j as usize], m_idx_u32 as i32, j);
            motive_ty =
                pool.mk_forall(NameId::ANONYMOUS, idx_dom, motive_ty, BinderInfo::Default);
        }
        body = pool.mk_forall(NameId::ANONYMOUS, motive_ty, body, BinderInfo::Default);
    }

    // 6. Param binders
    for a in (0..n).rev() {
        body = pool.mk_forall(
            NameId::ANONYMOUS,
            param_domains_bvar[a as usize],
            body,
            BinderInfo::Default,
        );
    }

    body
}

#[allow(clippy::too_many_arguments)]
fn synthesize_expected_rule_rhs_with_ih(
    pool: &mut ExprPool<'_>,
    param_domains_bvar: &[ExprId],
    motive_types: &[ExprId],
    minor_types: &[ExprId],
    rec_names_by_ext: &[NameId],
    rec_lvl_args: &[LevelId],
    ext_ctors: &[ExtCtorRecord],
    ih_info_map: &IhInfoMap,
    c_idx: usize,
) -> ExprId {
    let n = param_domains_bvar.len() as u32;
    let m = motive_types.len() as u32;
    let k_total = minor_types.len() as u32;
    let c_idx_u32 = c_idx as u32;
    let ctor_rec = &ext_ctors[c_idx];
    let f_count = ctor_rec.analysis.num_fields;

    let mut rhs_body = pool.mk_bvar(k_total - 1 - c_idx_u32 + f_count);
    for j in 0..f_count {
        let fv = pool.mk_bvar(f_count - 1 - j);
        rhs_body = pool.mk_app(rhs_body, fv);
    }

    for (f_idx, opt_target) in ctor_rec.field_rec_targets.iter().enumerate() {
        let Some(rec_target_idx) = opt_target else {
            continue;
        };
        let f_idx_u32 = f_idx as u32;
        let (ih_doms, rec_indices) = &ih_info_map[&(c_idx, f_idx)];
        let r = ih_doms.len() as u32;
        let field_shift = f_count - f_idx_u32;
        let param_shift = m + k_total;

        let mut ih_term = pool.mk_const(rec_names_by_ext[*rec_target_idx], rec_lvl_args);
        for a in 0..n {
            let pv = pool.mk_bvar(n - 1 - a + m + k_total + f_count + r);
            ih_term = pool.mk_app(ih_term, pv);
        }
        for m_i in 0..m {
            let mv = pool.mk_bvar(m - 1 - m_i + k_total + f_count + r);
            ih_term = pool.mk_app(ih_term, mv);
        }
        for k_i in 0..k_total {
            let kv = pool.mk_bvar(k_total - 1 - k_i + f_count + r);
            ih_term = pool.mk_app(ih_term, kv);
        }
        for &ridx in rec_indices {
            let s_ridx = shift_from_ctor_field(pool, ridx, f_idx_u32, param_shift, field_shift, r);
            ih_term = pool.mk_app(ih_term, s_ridx);
        }
        let mut f_app = pool.mk_bvar(f_count - 1 - f_idx_u32 + r);
        for t in 0..r {
            let av = pool.mk_bvar(r - 1 - t);
            f_app = pool.mk_app(f_app, av);
        }
        ih_term = pool.mk_app(ih_term, f_app);

        for (t, &dom_t) in ih_doms.iter().enumerate().rev() {
            let s_dom =
                shift_from_ctor_field(pool, dom_t, f_idx_u32, param_shift, field_shift, t as u32);
            ih_term = pool.mk_lam(NameId::ANONYMOUS, s_dom, ih_term, BinderInfo::Default);
        }
        rhs_body = pool.mk_app(rhs_body, ih_term);
    }

    for j in (0..f_count).rev() {
        let f_dom = pool.shift_bvars(
            ctor_rec.analysis.fields[j as usize].field_ty,
            (m + k_total) as i32,
            j,
        );
        rhs_body = pool.mk_lam(NameId::ANONYMOUS, f_dom, rhs_body, BinderInfo::Default);
    }

    for &minor_ty in minor_types.iter().rev() {
        rhs_body = pool.mk_lam(NameId::ANONYMOUS, minor_ty, rhs_body, BinderInfo::Default);
    }

    for &motive_ty in motive_types.iter().rev() {
        rhs_body = pool.mk_lam(NameId::ANONYMOUS, motive_ty, rhs_body, BinderInfo::Default);
    }

    for &p_dom in param_domains_bvar.iter().rev() {
        rhs_body = pool.mk_lam(NameId::ANONYMOUS, p_dom, rhs_body, BinderInfo::Default);
    }

    rhs_body
}

// ============================================================================
// Unit Tests (Directly Mirroring Real `/root/fast-lean-kernel-assets/bad/` & `good/` Cases)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BinderInfo, ColdBinder, ExprHot, RecursorRule};

    struct ArenaBuilder {
        arena: GlobalArena,
    }

    impl ArenaBuilder {
        fn new() -> Self {
            Self { arena: GlobalArena::new() }
        }

        fn name(&mut self, path: &[&str]) -> NameId {
            let mut cur = NameId::ANONYMOUS;
            for &seg in path {
                cur = self.arena.intern_name_str(cur, seg);
            }
            cur
        }

        fn succ(&mut self, l: LevelId) -> LevelId {
            let id = LevelId(self.arena.levels.len() as u32);
            self.arena.levels.push(LevelNode::Succ(l));
            id
        }

        fn max(&mut self, a: LevelId, b: LevelId) -> LevelId {
            let id = LevelId(self.arena.levels.len() as u32);
            self.arena.levels.push(LevelNode::Max(a, b));
            id
        }

        fn imax(&mut self, a: LevelId, b: LevelId) -> LevelId {
            let id = LevelId(self.arena.levels.len() as u32);
            self.arena.levels.push(LevelNode::IMax(a, b));
            id
        }

        fn lparam(&mut self, n: NameId) -> LevelId {
            let id = LevelId(self.arena.levels.len() as u32);
            self.arena.levels.push(LevelNode::Param(n));
            id
        }

        fn push_expr_with_range(
            &mut self,
            tag: ExprTag,
            a: u32,
            b: u32,
            c: u32,
            loose_bvar_range: u16,
        ) -> ExprId {
            let id = ExprId(self.arena.expr_hot.len() as u32);
            self.arena.expr_hot.push(ExprHot {
                tag,
                flags: 0,
                loose_bvar_range,
                a,
                b,
                c,
            });
            id
        }

        fn loose_range(&self, id: ExprId) -> u16 {
            self.arena
                .expr_hot
                .get(id.0 as usize)
                .map(|e| e.loose_bvar_range)
                .unwrap_or(0)
        }

        fn bvar(&mut self, idx: u32) -> ExprId {
            let r = idx.saturating_add(1).min(u16::MAX as u32) as u16;
            self.push_expr_with_range(ExprTag::BVar, idx, 0, 0, r)
        }

        fn sort(&mut self, l: LevelId) -> ExprId {
            self.push_expr_with_range(ExprTag::Sort, l.0, 0, 0, 0)
        }

        fn cnst(&mut self, n: NameId, ls: &[LevelId]) -> ExprId {
            let start = self.arena.cold_levels.len() as u32;
            self.arena.cold_levels.extend_from_slice(ls);
            self.push_expr_with_range(ExprTag::Const, n.0, start, ls.len() as u32, 0)
        }

        fn app(&mut self, f: ExprId, a: ExprId) -> ExprId {
            let r = self.loose_range(f).max(self.loose_range(a));
            self.push_expr_with_range(ExprTag::App, f.0, a.0, 0, r)
        }

        fn forall(&mut self, dom: ExprId, body: ExprId) -> ExprId {
            let cidx = self.arena.cold_binders.len() as u32;
            self.arena.cold_binders.push(ColdBinder {
                name: NameId::ANONYMOUS,
                info: BinderInfo::Default,
            });
            let rb = self.loose_range(body);
            let dec_rb = if rb == u16::MAX {
                u16::MAX
            } else {
                rb.saturating_sub(1)
            };
            let r = self.loose_range(dom).max(dec_rb);
            self.push_expr_with_range(ExprTag::ForallE, dom.0, body.0, cidx, r)
        }

        fn lam(&mut self, dom: ExprId, body: ExprId) -> ExprId {
            let cidx = self.arena.cold_binders.len() as u32;
            self.arena.cold_binders.push(ColdBinder {
                name: NameId::ANONYMOUS,
                info: BinderInfo::Default,
            });
            let rb = self.loose_range(body);
            let dec_rb = if rb == u16::MAX {
                u16::MAX
            } else {
                rb.saturating_sub(1)
            };
            let r = self.loose_range(dom).max(dec_rb);
            self.push_expr_with_range(ExprTag::Lam, dom.0, body.0, cidx, r)
        }

        fn mdata(&mut self, inner: ExprId) -> ExprId {
            let r = self.loose_range(inner);
            self.push_expr_with_range(ExprTag::MData, inner.0, 0, 0, r)
        }
    }

    // ------------------------------------------------------------------------
    // 1. Level Predicates (`level_is_zero`, `level_is_not_zero`)
    // ------------------------------------------------------------------------

    #[test]
    fn level_zero_and_not_zero_semantics() {
        let mut ab = ArenaBuilder::new();
        let l0 = LevelId::ZERO;
        let l1 = ab.succ(l0);
        let u = ab.name(&["u"]);
        let lu = ab.lparam(u);
        let imax_1_0 = ab.imax(l1, l0); // `proj-of-imax-prop`: Sort(imax 1 0) == Prop!
        let imax_1_u = ab.imax(l1, lu);
        let imax_u_1 = ab.imax(lu, l1);
        let max_u_1 = ab.max(lu, l1);
        let max_0_u = ab.max(l0, lu);

        assert!(level_is_zero(&ab.arena, l0));
        assert!(level_is_zero(&ab.arena, imax_1_0));
        assert!(!level_is_zero(&ab.arena, l1));
        assert!(!level_is_zero(&ab.arena, lu));
        assert!(!level_is_zero(&ab.arena, imax_1_u));

        assert!(!level_is_not_zero(&ab.arena, l0));
        assert!(!level_is_not_zero(&ab.arena, imax_1_0));
        assert!(!level_is_not_zero(&ab.arena, lu)); // CRITICAL for `large-elim-param`!
        assert!(!level_is_not_zero(&ab.arena, imax_1_u));
        assert!(!level_is_not_zero(&ab.arena, max_0_u));
        assert!(level_is_not_zero(&ab.arena, l1));
        assert!(level_is_not_zero(&ab.arena, imax_u_1));
        assert!(level_is_not_zero(&ab.arena, max_u_1));
    }

    // ------------------------------------------------------------------------
    // 2. `all` Forgery & Splitting (`inductive-forged-all`, `inductive-split-all`)
    // ------------------------------------------------------------------------

    #[test]
    fn reject_inductive_forged_all_and_split_all() {
        let mut ab = ArenaBuilder::new();
        let false_n = ab.name(&["False"]);
        let fake_n = ab.name(&["Fake"]);
        let fake_mk = ab.name(&["Fake", "mk"]);
        let a_n = ab.name(&["A"]);
        let b_n = ab.name(&["B"]);
        let sort0 = ab.sort(LevelId::ZERO);
        let l1 = ab.succ(LevelId::ZERO);
        let sort1 = ab.sort(l1);
        let false_c = ab.cnst(false_n, &[]);

        // Case 1: `bad/bugs/inductive-forged-all.ndjson`
        // Fake claims `all = [False, Fake]` when block only declares `[Fake]`.
        let forged_ind = InductiveInfo {
            name: fake_n,
            level_params: Box::new([]),
            ty: sort0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([false_n, fake_n]),
            ctors: Box::new([fake_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        let forged_ctor = ConstructorInfo {
            name: fake_mk,
            level_params: Box::new([]),
            ty: false_c,
            indep_ind: fake_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let block = InductiveBlockRef {
            types: &[forged_ind],
            ctors: &[forged_ctor],
            recs: &[],
        };
        let err = validate_inductive_block_structure(&ab.arena, &block, |n| n == false_n)
            .expect_err("forged `all` must be rejected");
        assert!(matches!(err, PositivityError::ForgedOrMismatchedAll { .. }));

        // Case 2: `bad/bugs/inductive-split-all.ndjson`
        // Mutual block `[A, B]` lies `A.all = [A]`, `B.all = [B]`.
        let ind_a = InductiveInfo {
            name: a_n,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([a_n]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        let ind_b = InductiveInfo {
            name: b_n,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([b_n]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        let split_block = InductiveBlockRef {
            types: &[ind_a, ind_b],
            ctors: &[],
            recs: &[],
        };
        let err = validate_inductive_block_structure(&ab.arena, &split_block, |_| false)
            .expect_err("split `all` in mutual block must be rejected");
        assert!(matches!(err, PositivityError::ForgedOrMismatchedAll { .. }));
    }

    #[test]
    fn reject_undeclared_universe_and_dup_level_param() {
        let mut ab = ArenaBuilder::new();
        let u_ind = ab.name(&["U"]);
        let u_lp = ab.name(&["u"]);
        let lu = ab.lparam(u_lp);
        let sort_u = ab.sort(lu);

        // `bad/other/inductive-undeclared-universe.ndjson`: `U.[] : Sort(u)`
        let bad_u = InductiveInfo {
            name: u_ind,
            level_params: Box::new([]),
            ty: sort_u,
            num_params: 0,
            num_indices: 0,
            all: Box::new([u_ind]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        let err = validate_inductive_block_structure(
            &ab.arena,
            &InductiveBlockRef { types: &[bad_u], ctors: &[], recs: &[] },
            |_| false,
        )
        .expect_err("undeclared universe param must be rejected");
        assert!(matches!(err, PositivityError::UndeclaredLevelParam { param, .. } if param == u_lp));

        // `bad/tutorial/048_inductLevelParam.ndjson`: `levelParams = [u, u]`
        let dup_lp = InductiveInfo {
            name: u_ind,
            level_params: Box::new([u_lp, u_lp]),
            ty: sort_u,
            num_params: 0,
            num_indices: 0,
            all: Box::new([u_ind]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        let err = validate_inductive_block_structure(
            &ab.arena,
            &InductiveBlockRef { types: &[dup_lp], ctors: &[], recs: &[] },
            |_| false,
        )
        .expect_err("duplicate level param must be rejected");
        assert!(matches!(err, PositivityError::DuplicateLevelParam { param, .. } if param == u_lp));
    }

    // ------------------------------------------------------------------------
    // 3. Strict Positivity (`054`, `056`, `057`, `117`, `118`, `ctor-num-fields`, nested)
    // ------------------------------------------------------------------------

    #[test]
    fn positivity_rejects_negative_and_reducible_negative_and_index_occ() {
        let mut ab = ArenaBuilder::new();
        let bad_n = ab.name(&["Bad"]);
        let bad_mk = ab.name(&["Bad", "mk"]);
        let const_type_n = ab.name(&["constType"]);
        let a_type_n = ab.name(&["aType"]);
        let nat_n = ab.name(&["Nat"]);

        let bad_c = ab.cnst(bad_n, &[]);
        let nat_c = ab.cnst(nat_n, &[]);
        let a_type_c = ab.cnst(a_type_n, &[]);
        let const_type_c = ab.cnst(const_type_n, &[]);

        let mut num_idx = FxHashMap::default();
        num_idx.insert(bad_n, 0);
        let ctx = InductiveCheckCtx {
            all_inds: &[bad_n],
            num_indices_by_ind: &num_idx,
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };
        let mut oracle = SyntacticOracle::default();

        // Case 1 (`bad/tutorial/054_indNeg.ndjson`): `(Bad -> Bad) -> Bad`
        let neg_field = ab.forall(bad_c, bad_c);
        let err = check_arg_positivity(&ab.arena, &mut oracle, neg_field, &ctx, bad_mk, 0)
            .expect_err("Bad -> Bad must fail strict positivity");
        assert!(matches!(err, PositivityError::NegativeOccurrence { .. }));

        // Case 2 (`bad/tutorial/057_indNegReducible.ndjson`):
        // `(constType aType Bad -> Bad) -> Bad` MUST fail even if constType reduces to aType,
        // because Pi domains are checked syntactically WITHOUT whnf!
        let ct_a = ab.app(const_type_c, a_type_c);
        let ct_app = ab.app(ct_a, bad_c);
        let red_neg_field = ab.forall(ct_app, bad_c);
        let err = check_arg_positivity(&ab.arena, &mut oracle, red_neg_field, &ctx, bad_mk, 0)
            .expect_err("reducible negative occurrence in Pi domain must fail");
        assert!(matches!(err, PositivityError::NegativeOccurrence { .. }));

        // Case 3 (`bad/tutorial/117_reflOccLeft.ndjson`): `(Nat -> Bad -> Nat)`
        let inner_bad = ab.forall(bad_c, nat_c);
        let refl_left = ab.forall(nat_c, inner_bad);
        let err = check_arg_positivity(&ab.arena, &mut oracle, refl_left, &ctx, bad_mk, 0)
            .expect_err("Nat -> Bad -> Nat must fail");
        assert!(matches!(err, PositivityError::NegativeOccurrence { .. }));

        // Case 4 (Valid reflexive `good/tutorial/121_rTreeRec.ndjson`): `(Nat -> Bad)`
        let valid_refl = ab.forall(nat_c, bad_c);
        let out = check_arg_positivity(&ab.arena, &mut oracle, valid_refl, &ctx, bad_mk, 0)
            .expect("Nat -> Bad is strictly positive and reflexive");
        assert_eq!(
            out,
            PositivityOutcome::Recursive {
                target: bad_n,
                reflexive: true,
            }
        );

        // Case 5 (`bad/tutorial/118_reflOccInIndex.ndjson`): `∀ (x : Nat), IdxBad (IdxBad x)`
        let idx_bad_n = ab.name(&["IdxBad"]);
        let idx_bad_c = ab.cnst(idx_bad_n, &[]);
        let b0 = ab.bvar(0);
        let inner_idx = ab.app(idx_bad_c, b0);
        let outer_idx = ab.app(idx_bad_c, inner_idx);
        let field_idx_occ = ab.forall(nat_c, outer_idx);
        let mut num_idx2 = FxHashMap::default();
        num_idx2.insert(idx_bad_n, 1);
        let ctx2 = InductiveCheckCtx {
            all_inds: &[idx_bad_n],
            num_indices_by_ind: &num_idx2,
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };
        let err = check_arg_positivity(&ab.arena, &mut oracle, field_idx_occ, &ctx2, bad_mk, 0)
            .expect_err("inductive occurrence in index argument must fail");
        assert!(matches!(err, PositivityError::InductiveInIndex { .. }));
    }

    #[test]
    fn positivity_nested_valid_and_negative_and_local_dep() {
        let mut ab = ArenaBuilder::new();
        let tree_n = ab.name(&["Tree"]);
        let tree_mk = ab.name(&["Tree", "node"]);
        let list_n = ab.name(&["List"]);
        let neg_box_n = ab.name(&["NegBox"]);
        let nat_n = ab.name(&["Nat"]);
        let u_n = ab.name(&["u"]);
        let l0 = LevelId::ZERO;

        let tree_c = ab.cnst(tree_n, &[]);
        let list_c = ab.cnst(list_n, &[l0]);
        let neg_box_c = ab.cnst(neg_box_n, &[]);
        let nat_c = ab.cnst(nat_n, &[]);
        let b0 = ab.bvar(0);

        let mut oracle = SyntacticOracle::default();
        oracle.externals.insert(
            list_n,
            ExternalInductiveView {
                name: list_n,
                level_params: Box::new([u_n]),
                num_params: 1,
                num_indices: 0,
                is_unsafe: false,
                positive_params: Some(Box::new([true])),
            },
        );
        oracle.externals.insert(
            neg_box_n,
            ExternalInductiveView {
                name: neg_box_n,
                level_params: Box::new([]),
                num_params: 1,
                num_indices: 0,
                is_unsafe: false,
                positive_params: Some(Box::new([false])),
            },
        );

        let mut num_idx = FxHashMap::default();
        num_idx.insert(tree_n, 0);
        let ctx = InductiveCheckCtx {
            all_inds: &[tree_n],
            num_indices_by_ind: &num_idx,
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };

        // Valid nested: `List.{0} Tree`
        let list_tree = ab.app(list_c, tree_c);
        let out = check_arg_positivity(&ab.arena, &mut oracle, list_tree, &ctx, tree_mk, 0)
            .expect("List Tree must be accepted");
        assert!(matches!(
            out,
            PositivityOutcome::NestedRecursive { outer_ind, reflexive: false, .. } if outer_ind == list_n
        ));

        // Invalid nested: `NegBox Tree` (external inductive uses param negatively!)
        let neg_tree = ab.app(neg_box_c, tree_c);
        let err = check_arg_positivity(&ab.arena, &mut oracle, neg_tree, &ctx, tree_mk, 0)
            .expect_err("NegBox Tree must be rejected");
        assert!(matches!(err, PositivityError::NestedInductiveInvalid { .. }));

        // Invalid nested: parameter of external inductive depends on local binder `∀ (n : Nat), List (f n)`
        let vec_n = ab.name(&["Vec2"]);
        let vec_c = ab.cnst(vec_n, &[]);
        oracle.externals.insert(
            vec_n,
            ExternalInductiveView {
                name: vec_n,
                level_params: Box::new([]),
                num_params: 2,
                num_indices: 0,
                is_unsafe: false,
                positive_params: Some(Box::new([true, true])),
            },
        );
        // `∀ (n : Nat), Vec2 Tree #0` — param #1 is `#0` (the local `n` binder, NOT outer param!)
        let vec_tree = ab.app(vec_c, tree_c);
        let vec_local = ab.app(vec_tree, b0);
        let pi_vec = ab.forall(nat_c, vec_local);
        let err = check_arg_positivity(&ab.arena, &mut oracle, pi_vec, &ctx, tree_mk, 0)
            .expect_err("nested param depending on local ∀ binder must be rejected");
        assert!(matches!(err, PositivityError::NestedParamDependsOnLocal { param_pos: 1, .. }));
    }

    #[test]
    fn ctor_field_count_lie_and_bare_index_detection() {
        let mut ab = ArenaBuilder::new();
        let s_n = ab.name(&["S"]);
        let s_mk = ab.name(&["S", "mk"]);
        let bool_n = ab.name(&["Bool"]);
        let s_c = ab.cnst(s_n, &[]);
        let bool_c = ab.cnst(bool_n, &[]);
        let s_mk_ty = ab.forall(bool_c, s_c);

        let mut num_idx = FxHashMap::default();
        num_idx.insert(s_n, 0);
        let ctx = InductiveCheckCtx {
            all_inds: &[s_n],
            num_indices_by_ind: &num_idx,
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };
        let mut oracle = SyntacticOracle::default();

        // `bad/bugs/ctor-num-fields.ndjson`: 1 field `(f : Bool)`, lies `num_fields = 0`!
        let lying_ctor = ConstructorInfo {
            name: s_mk,
            level_params: Box::new([]),
            ty: s_mk_ty,
            indep_ind: s_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let err = check_ctor_positivity(&ab.arena, &mut oracle, &lying_ctor, &ctx)
            .expect_err("lying ctor.num_fields must be rejected");
        assert_eq!(
            err,
            PositivityError::CtorFieldCountMismatch {
                ctor: s_mk,
                expected: 1,
                actual: 0,
            }
        );

        // `good/tutorial/076_sortElimPropRec.ndjson` vs `077_sortElimProp2Rec.ndjson`!
        let sep_n = ab.name(&["SortElimProp"]);
        let sep_mk = ab.name(&["SortElimProp", "mk"]);
        let id_n = ab.name(&["id"]);
        let sep_c = ab.cnst(sep_n, &[]);
        let id_c = ab.cnst(id_n, &[]);
        let b0 = ab.bvar(0);
        let b1 = ab.bvar(1);
        let b2 = ab.bvar(2);

        // 076: `∀ (b : Bool) (b1 : Bool) (b2 : Bool), SortElimProp #2 #0 #1`
        let s_b2 = ab.app(sep_c, b2);
        let s_b2_b0 = ab.app(s_b2, b0);
        let ret_076 = ab.app(s_b2_b0, b1);
        let t_076_2 = ab.forall(bool_c, ret_076);
        let t_076_1 = ab.forall(bool_c, t_076_2);
        let ty_076 = ab.forall(bool_c, t_076_1);
        let ctor_076 = ConstructorInfo {
            name: sep_mk,
            level_params: Box::new([]),
            ty: ty_076,
            indep_ind: sep_n,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        };
        let mut idx_map = FxHashMap::default();
        idx_map.insert(sep_n, 2);
        let sep_ctx = InductiveCheckCtx {
            all_inds: &[sep_n],
            num_indices_by_ind: &idx_map,
            level_params: &[],
            num_params: 1,
            is_unsafe: false,
        };
        let an_076 = check_ctor_positivity(&ab.arena, &mut oracle, &ctor_076, &sep_ctx)
            .expect("076 must pass");
        assert!(an_076.fields[0].appears_directly_as_index);
        assert!(an_076.fields[1].appears_directly_as_index);
        let elim_076 = [CtorElimSummary {
            fields: an_076
                .fields
                .iter()
                .map(|f| FieldElimInfo {
                    is_prop: false,
                    appears_directly_as_index: f.appears_directly_as_index,
                })
                .collect(),
        }];
        assert!(can_elim_to_type(&ab.arena, LevelId::ZERO, 1, 0, &elim_076));

        // 077: `∀ (b : Bool) (b1 : Bool) (b2 : Bool), SortElimProp #2 #0 (id Bool #1)`
        let id_bool = ab.app(id_c, bool_c);
        let wrapped_b1 = ab.app(id_bool, b1);
        let s77_b2 = ab.app(sep_c, b2);
        let s77_b2_b0 = ab.app(s77_b2, b0);
        let ret_077 = ab.app(s77_b2_b0, wrapped_b1);
        let t_077_2 = ab.forall(bool_c, ret_077);
        let t_077_1 = ab.forall(bool_c, t_077_2);
        let ty_077 = ab.forall(bool_c, t_077_1);
        let ctor_077 = ConstructorInfo { ty: ty_077, ..ctor_076 };
        let an_077 = check_ctor_positivity(&ab.arena, &mut oracle, &ctor_077, &sep_ctx)
            .expect("077 must pass positivity");
        assert!(!an_077.fields[0].appears_directly_as_index);
        assert!(an_077.fields[1].appears_directly_as_index);
        let elim_077 = [CtorElimSummary {
            fields: an_077
                .fields
                .iter()
                .map(|f| FieldElimInfo {
                    is_prop: false,
                    appears_directly_as_index: f.appears_directly_as_index,
                })
                .collect(),
        }];
        assert!(!can_elim_to_type(&ab.arena, LevelId::ZERO, 1, 0, &elim_077));
    }

    // ------------------------------------------------------------------------
    // 4. Large Elimination & `is_k` (`large-elim-param`, `large-elim-prop-bool`, `rec-k-lie`)
    // ------------------------------------------------------------------------

    #[test]
    fn large_elim_and_is_k_exact_matrix() {
        let mut ab = ArenaBuilder::new();
        let l0 = LevelId::ZERO;
        let l1 = ab.succ(l0);
        let u = ab.name(&["u"]);
        let lu = ab.lparam(u);

        let empty_ctor = CtorElimSummary { fields: Box::new([]) };
        let prop_field_ctor = CtorElimSummary {
            fields: Box::new([FieldElimInfo { is_prop: true, appears_directly_as_index: false }]),
        };
        let data_field_ctor = CtorElimSummary {
            fields: Box::new([FieldElimInfo { is_prop: false, appears_directly_as_index: false }]),
        };

        // `False : Prop` (0 ctors): large-elim = true, is_k = false
        assert!(can_elim_to_type(&ab.arena, l0, 1, 0, &[]));
        assert!(!compute_is_k(&ab.arena, l0, 1, 0, &[]));

        // `True / Eq : Prop` (1 ctor, 0 fields): large-elim = true, is_k = true
        assert!(can_elim_to_type(&ab.arena, l0, 1, 0, std::slice::from_ref(&empty_ctor)));
        assert!(compute_is_k(&ab.arena, l0, 1, 0, &[0]));

        // `PUnit.{u} : Sort u` (1 ctor, 0 fields): large-elim = true, is_k = FALSE!
        assert!(can_elim_to_type(&ab.arena, lu, 1, 0, std::slice::from_ref(&empty_ctor)));
        assert!(!compute_is_k(&ab.arena, lu, 1, 0, &[0]));

        // `And / Acc : Prop` (1 ctor, Prop fields, >0 fields): large-elim = true, is_k = false
        assert!(can_elim_to_type(&ab.arena, l0, 1, 0, &[prop_field_ctor]));
        assert!(!compute_is_k(&ab.arena, l0, 1, 0, &[2]));

        // `Exists : Prop` (1 ctor with Type field not in index): large-elim = false, is_k = false
        assert!(!can_elim_to_type(&ab.arena, l0, 1, 0, &[data_field_ctor]));
        assert!(!compute_is_k(&ab.arena, l0, 1, 0, &[1]));

        // `bad/bugs/large-elim-prop-bool.ndjson`: `NewBool : Prop` (2 ctors) => large-elim = FALSE!
        assert!(!can_elim_to_type(&ab.arena, l0, 1, 0, &[empty_ctor.clone(), empty_ctor.clone()]));

        // `bad/bugs/large-elim-param.ndjson`: `MyBool.{u} : Sort u` (2 ctors) => large-elim = FALSE!
        assert!(!can_elim_to_type(&ab.arena, lu, 1, 0, &[empty_ctor.clone(), empty_ctor.clone()]));

        // `Bool : Sort 1` (2 ctors) => large-elim = true, is_k = false (`rec-k-lie`!)
        assert!(can_elim_to_type(&ab.arena, l1, 1, 0, &[empty_ctor.clone(), empty_ctor]));
        assert!(!compute_is_k(&ab.arena, l1, 1, 0, &[0, 0]));
    }

    // ------------------------------------------------------------------------
    // 5. `.proj` Safety Guard (`087`–`094`, `proj-non-structure`, `proj-of-*-prop`, `nested`)
    // ------------------------------------------------------------------------

    struct MockProjOracle {
        prop_types: FxHashSet<ExprId>,
        whnf_map: FxHashMap<ExprId, ExprId>,
        inst_fields: ExprId,
        /// Maps `(body, field_idx)` -> next telescope expression (simulating `subst` / `lower`).
        step_map: FxHashMap<(ExprId, u32), ExprId>,
    }

    impl ProjOracle for MockProjOracle {
        fn whnf(&mut self, expr: ExprId) -> ExprId {
            self.whnf_map.get(&expr).copied().unwrap_or(expr)
        }

        fn is_prop_type(&mut self, ty: ExprId) -> Result<bool, KernelError> {
            let w = self.whnf(ty);
            Ok(self.prop_types.contains(&w))
        }

        fn instantiate_ctor_fields(
            &mut self,
            _ctor_ty: ExprId,
            _level_params: &[NameId],
            _inst_levels: &[LevelId],
            _param_args: &[ExprId],
        ) -> Result<ExprId, KernelError> {
            Ok(self.inst_fields)
        }

        fn subst_bvar0_with_proj(
            &mut self,
            body: ExprId,
            _struct_name: NameId,
            field_idx: u32,
            _struct_expr: ExprId,
        ) -> Result<ExprId, KernelError> {
            Ok(self.step_map.get(&(body, field_idx)).copied().unwrap_or(body))
        }

        fn lower_bvar0(&mut self, body: ExprId) -> Result<ExprId, KernelError> {
            Ok(body)
        }
    }

    #[test]
    fn proj_safety_matches_089_to_094_prop_structure_exact_rules() {
        // Exact mirror of `PropStructure` in `good/089`, `bad/090`, `good/091`, `bad/092`, `bad/093`, `bad/094`:
        // field 0: aProof : PropTy
        // field 1: someData : DataTy         (NOT depended on by later fields!)
        // field 2: aSecondProof : PropTy
        // field 3: someMoreData : DataTy     (DEPENDED ON by field 4 via `#0`!)
        // field 4: aProofAboutData : Eq #0 #0 (PropTy, depends on field 3!)
        // field 5: aFinalProof : PropTy
        let mut ab = ArenaBuilder::new();
        let ps_n = ab.name(&["PropStructure"]);
        let ps_mk = ab.name(&["PropStructure", "mk"]);
        let punit_prop_n = ab.name(&["PUnitProp"]);
        let punit_data_n = ab.name(&["PUnitData"]);
        let eq_n = ab.name(&["Eq"]);
        let x_n = ab.name(&["x"]);
        let prop_ty = ab.cnst(punit_prop_n, &[]);
        let data_ty = ab.cnst(punit_data_n, &[]);
        let eq_c = ab.cnst(eq_n, &[]);
        let ps_c = ab.cnst(ps_n, &[]);
        let b0 = ab.bvar(0);
        let eq_0 = ab.app(eq_c, b0);
        let eq_0_0 = ab.app(eq_0, b0); // depends on bvar 0 (field 3)!
        let x_expr = ab.cnst(x_n, &[]);

        // Build telescope from field 5 backwards:
        let f5 = ab.forall(prop_ty, ps_c);
        let f4 = ab.forall(eq_0_0, f5);
        let f3 = ab.forall(data_ty, f4);
        let f2 = ab.forall(prop_ty, f3);
        let f1 = ab.forall(data_ty, f2);
        let f0 = ab.forall(prop_ty, f1);

        let ind_meta = InductiveMetadata {
            name: ps_n,
            level_params: Box::new([]),
            all: Box::new([ps_n]),
            ctors: Box::new([ps_mk]),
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
                ctor_name: Some(ps_mk),
                num_params: 0,
                num_fields: 6,
                is_unit_like: false,
            },
        };
        let ctor = ConstructorInfo {
            name: ps_mk,
            level_params: Box::new([]),
            ty: f0,
            indep_ind: ps_n,
            cidx: 0,
            num_params: 0,
            num_fields: 6,
            is_unsafe: false,
        };

        let mut prop_types = FxHashSet::default();
        prop_types.insert(ps_c);
        prop_types.insert(prop_ty);
        prop_types.insert(eq_0_0);

        let mk_oracle = || MockProjOracle {
            prop_types: prop_types.clone(),
            whnf_map: FxHashMap::default(),
            inst_fields: f0,
            step_map: FxHashMap::default(),
        };

        // 089_projProp1 (field 0: Prop) => OK!
        let r0 = validate_proj_safety(&ab.arena, &mut mk_oracle(), ps_n, 0, x_expr, ps_c, &ind_meta, &ctor)
            .expect("089_projProp1 (field 0) must be accepted");
        assert_eq!(r0.field_type, prop_ty);

        // 090_projProp2 (field 1: Data) => REJECT (PropProjNonPropField)!
        let e1 = validate_proj_safety(&ab.arena, &mut mk_oracle(), ps_n, 1, x_expr, ps_c, &ind_meta, &ctor)
            .expect_err("090_projProp2 (field 1) must be rejected");
        assert_eq!(e1, ProjError::PropProjNonPropField { ind: ps_n, field_idx: 1 });

        // 091_projProp3 (field 2: Prop, skipping independent non-Prop field 1!) => OK!
        let r2 = validate_proj_safety(&ab.arena, &mut mk_oracle(), ps_n, 2, x_expr, ps_c, &ind_meta, &ctor)
            .expect("091_projProp3 (field 2) must be accepted");
        assert_eq!(r2.field_type, prop_ty);

        // 092_projProp4 (field 3: Data) => REJECT!
        let e3 = validate_proj_safety(&ab.arena, &mut mk_oracle(), ps_n, 3, x_expr, ps_c, &ind_meta, &ctor)
            .expect_err("092_projProp4 (field 3) must be rejected");
        assert_eq!(e3, ProjError::PropProjNonPropField { ind: ps_n, field_idx: 3 });

        // 093_projProp5 (field 4: Prop, depends on non-Prop field 3) => REJECT!
        let e4 = validate_proj_safety(&ab.arena, &mut mk_oracle(), ps_n, 4, x_expr, ps_c, &ind_meta, &ctor)
            .expect_err("093_projProp5 (field 4) must be rejected");
        assert_eq!(
            e4,
            ProjError::PropProjDependsOnNonPropField {
                ind: ps_n,
                target_field: 4,
                dep_field: 3,
            }
        );

        // 094_projProp6 (field 5: Prop, does NOT directly use field 3, but field 3 IS used in f4!) => REJECT!
        let e5 = validate_proj_safety(&ab.arena, &mut mk_oracle(), ps_n, 5, x_expr, ps_c, &ind_meta, &ctor)
            .expect_err("094_projProp6 (field 5) must be rejected");
        assert_eq!(
            e5,
            ProjError::PropProjDependsOnNonPropField {
                ind: ps_n,
                target_field: 5,
                dep_field: 3,
            }
        );

        // 087_projOutOfRange (field 6) => REJECT!
        let e6 = validate_proj_safety(&ab.arena, &mut mk_oracle(), ps_n, 6, x_expr, ps_c, &ind_meta, &ctor)
            .expect_err("out-of-range field must be rejected");
        assert_eq!(e6, ProjError::FieldOutOfRange { ind: ps_n, field_idx: 6, num_fields: 6 });
    }

    #[test]
    fn proj_safety_allows_nested_and_blocks_runtime_subst_prop() {
        let mut ab = ArenaBuilder::new();
        let e_n = ab.name(&["E"]);
        let e_mk = ab.name(&["E", "mk"]);
        let bool_n = ab.name(&["Bool"]);
        let x_n = ab.name(&["x"]);
        let bool_ty = ab.cnst(bool_n, &[]);
        let e_c = ab.cnst(e_n, &[]);
        let ctor_ty = ab.forall(bool_ty, e_c);
        let x_expr = ab.cnst(x_n, &[]);
        let ctor = ConstructorInfo {
            name: e_mk,
            level_params: Box::new([]),
            ty: ctor_ty,
            indep_ind: e_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        };

        // Case 1: Recursive/nested inductive (`nested-unused-param`: `E` has `is_rec=true, num_nested=1`)
        let nested_meta = InductiveMetadata {
            name: e_n,
            level_params: Box::new([]),
            all: Box::new([e_n]),
            ctors: Box::new([e_mk]),
            num_params: 0,
            num_indices: 0,
            num_nested: 1,
            result_level: ab.succ(LevelId::ZERO),
            is_rec: true,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: Some(e_mk),
                num_params: 0,
                num_fields: 1,
                is_unit_like: false,
            },
        };
        let mut oracle = MockProjOracle {
            prop_types: FxHashSet::default(),
            whnf_map: FxHashMap::default(),
            inst_fields: ctor_ty,
            step_map: FxHashMap::default(),
        };
        let projection =
            validate_proj_safety(&ab.arena, &mut oracle, e_n, 0, x_expr, e_c, &nested_meta, &ctor)
                .expect("proj on recursive/nested inductive must be accepted");
        assert_eq!(projection.field_type, bool_ty);

        // Case 2: Runtime-Prop instantiation (e.g. `Owner.{u} : Sort u` instantiated at `u = 0` or `PR14806Subst.Owner witness`)
        // Even if `ind_meta.is_prop == false` (polymorphic `Sort u`), `oracle.is_prop_type(whnf_struct_ty) == true` MUST block!
        let poly_meta = InductiveMetadata {
            is_rec: false,
            num_nested: 0,
            is_prop: false,
            ..nested_meta
        };
        oracle.prop_types.insert(e_c); // Instantiated `e_c` reduces via whnf to Prop!
        let err = validate_proj_safety(&ab.arena, &mut oracle, e_n, 0, x_expr, e_c, &poly_meta, &ctor)
            .expect_err("proj of non-Prop field from runtime Prop instantiation must be rejected");
        assert_eq!(err, ProjError::PropProjNonPropField { ind: e_n, field_idx: 0 });
    }

    #[test]
    fn recursive_single_constructor_projection_typechecks_without_eta() {
        let mut arena = GlobalArena::new();
        let name = arena.intern_name_str(NameId::ANONYMOUS, "Recursive");
        let mk = arena.intern_name_str(name, "mk");
        let x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(one);
        let rec_ty = arena.intern_const(name, &[]);
        let ctor_ty = arena.intern_forall(x, rec_ty, rec_ty, BinderInfo::Default);
        let ind = InductiveInfo {
            name,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([name]),
            ctors: Box::new([mk]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        };
        let ctor = ConstructorInfo {
            name: mk,
            level_params: Box::new([]),
            ty: ctor_ty,
            indep_ind: name,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        };
        let meta = build_and_verify_inductive_metadata(&arena, &ind, one, 0, 0, true, false, &[], &[1])
            .unwrap();
        assert!(!meta.structure_eta.eligible);
        let ind_id = arena.push_decl(Decl::Inductive(ind));
        let ctor_id = arena.push_decl(Decl::Constructor(ctor.clone()));
        let mk_const = arena.intern_const(mk, &[]);
        let var = arena.intern_bvar(0);
        let proj = arena.intern_proj(name, 0, var);
        let rebuilt = arena.intern_app(mk_const, proj);
        let project_fn = arena.intern_lam(x, rec_ty, proj, BinderInfo::Default);
        let rebuild_fn = arena.intern_lam(x, rec_ty, rebuilt, BinderInfo::Default);
        let id_fn = arena.intern_lam(x, rec_ty, var, BinderInfo::Default);
        let mut env = KernelEnv::new(&arena);
        env.registered.insert(name, ind_id);
        env.registered.insert(mk, ctor_id);
        env.ind_metas.insert(name, meta);
        env.ctors.insert(mk, ctor);
        let mut tc = TcState::new(&arena);
        let inferred = infer::infer_type(&env, &mut tc, project_fn).unwrap();
        assert!(defeq::is_def_eq(&env, &mut tc, inferred, ctor_ty).unwrap());
        assert!(!defeq::is_def_eq(&env, &mut tc, rebuild_fn, id_fn).unwrap());
    }

    struct CountingPoolProjOracle<'a, 'p> {
        pool: &'p mut ExprPool<'a>,
        prop_types: FxHashSet<ExprId>,
        whnf_map: FxHashMap<ExprId, ExprId>,
        whnf_calls: usize,
        lower_bvar0_calls: usize,
        lower_bvars_calls: Vec<(u32, u32)>,
        is_prop_calls: Vec<ExprId>,
    }

    impl<'a, 'p> ProjOracle for CountingPoolProjOracle<'a, 'p> {
        fn whnf(&mut self, expr: ExprId) -> ExprId {
            self.whnf_calls += 1;
            self.whnf_map.get(&expr).copied().unwrap_or(expr)
        }

        fn is_prop_type(&mut self, ty: ExprId) -> Result<bool, KernelError> {
            self.is_prop_calls.push(ty);
            let w = self.whnf_map.get(&ty).copied().unwrap_or(ty);
            Ok(self.prop_types.contains(&w))
        }

        fn instantiate_ctor_fields(
            &mut self,
            ctor_ty: ExprId,
            _level_params: &[NameId],
            _inst_levels: &[LevelId],
            param_args: &[ExprId],
        ) -> Result<ExprId, KernelError> {
            let mut cur = self.pool.strip_mdata(ctor_ty);
            for _ in 0..param_args.len() {
                let hot = self.pool.get_expr(cur).expect("param forall");
                assert_eq!(hot.tag, ExprTag::ForallE);
                cur = self.pool.strip_mdata(ExprId(hot.b));
            }
            if param_args.is_empty() {
                Ok(cur)
            } else {
                let rev: Vec<ExprId> = param_args.iter().copied().rev().collect();
                Ok(self.pool.instantiate_bvars(cur, &rev))
            }
        }

        fn subst_bvar0_with_proj(
            &mut self,
            body: ExprId,
            struct_name: NameId,
            field_idx: u32,
            struct_expr: ExprId,
        ) -> Result<ExprId, KernelError> {
            let proj = self.pool.mk_proj(struct_name, field_idx, struct_expr);
            Ok(self.pool.instantiate_bvar0(body, proj))
        }

        fn lower_bvar0(&mut self, body: ExprId) -> Result<ExprId, KernelError> {
            self.lower_bvar0_calls += 1;
            Ok(self.pool.lower_bvar0(body))
        }

        fn lower_bvars(
            &mut self,
            expr: ExprId,
            amount: u32,
            cutoff: u32,
        ) -> Result<ExprId, KernelError> {
            self.lower_bvars_calls.push((amount, cutoff));
            if amount == 0 {
                return Ok(expr);
            }
            let delta = -i32::try_from(amount)
                .map_err(|_| KernelError::new("PROJ_INVALID", "bvar shift overflow"))?;
            Ok(self.pool.shift_bvars(expr, delta, cutoff))
        }

        fn resolve_expr(&self, _arena: &GlobalArena, id: ExprId) -> Option<ExprHot> {
            self.pool.get_expr(id)
        }

        fn resolve_const_levels<'s>(
            &'s self,
            _arena: &'s GlobalArena,
            id: ExprId,
        ) -> Option<&'s [LevelId]> {
            self.pool.get_const_levels(id)
        }

        fn resolve_level(&self, _arena: &GlobalArena, id: LevelId) -> Option<LevelNode> {
            self.pool.get_level(id)
        }

        fn resolve_bignat<'s>(
            &'s self,
            _arena: &'s GlobalArena,
            id: ExprId,
        ) -> Option<&'s BigUint> {
            self.pool.get_bignat(id)
        }

        fn resolve_str<'s>(&'s self, _arena: &'s GlobalArena, id: ExprId) -> Option<&'s str> {
            self.pool.get_str(id)
        }

        fn resolve_binder(&self, _arena: &GlobalArena, id: ExprId) -> Option<ColdBinder> {
            self.pool.get_binder(id)
        }
    }

    #[test]
    fn proj_safety_fast_paths_and_batched_non_dep_mdata_telescope() {
        let mut ab = ArenaBuilder::new();
        let s_n = ab.name(&["MultiStruct"]);
        let s_mk = ab.name(&["MultiStruct", "mk"]);
        let prop_ty_n = ab.name(&["PropTy"]);
        let data_ty_n = ab.name(&["DataTy"]);
        let pred_n = ab.name(&["Pred"]);
        let eq_n = ab.name(&["Eq"]);
        let alias_n = ab.name(&["Alias"]);
        let x_n = ab.name(&["x"]);

        let s_c = ab.cnst(s_n, &[]);
        let prop_ty = ab.cnst(prop_ty_n, &[]);
        let data_ty = ab.cnst(data_ty_n, &[]);
        let pred_c = ab.cnst(pred_n, &[]);
        let eq_c = ab.cnst(eq_n, &[]);
        let alias_c = ab.cnst(alias_n, &[]);
        let x_expr = ab.cnst(x_n, &[]);
        let sort0 = ab.sort(LevelId::ZERO);

        // Parameterized constructor with 1 param `p` (`#0` in param position):
        // f0 : PropTy (non-dep)
        // f1 : DataTy (non-dep)
        // f2 : PropTy (non-dep)
        // f3 : Pred p (depended on by f4! `p` is `#3` after f0, f1, f2)
        // f4 : Eq #0 #0 (depends on f3 via `#0`, non-dep for f5)
        // f5 : Pred p (target field, `p` is `#5` in ctor telescope)
        // Wrap nodes in MData to verify strip_mdata fast paths + pending_lowers flush normalization.
        let mut pool = ExprPool::new(&ab.arena);
        let b0 = pool.mk_bvar(0);
        let b3 = pool.mk_bvar(3);
        let b5 = pool.mk_bvar(5);
        let pred_p_at_3 = pool.mk_app(pred_c, b3);
        let pred_p_at_5 = pool.mk_app(pred_c, b5);
        let pred_p_at_0 = pool.mk_app(pred_c, b0);
        let eq_0 = pool.mk_app(eq_c, b0);
        let eq_0_0 = pool.mk_app(eq_0, b0);

        let f5 = pool.mk_forall(NameId::ANONYMOUS, pred_p_at_5, s_c, BinderInfo::Default);
        let f5_m = pool.mk_mdata(f5);
        let f4 = pool.mk_forall(NameId::ANONYMOUS, eq_0_0, f5_m, BinderInfo::Default);
        let f4_m = pool.mk_mdata(f4);
        let f3 = pool.mk_forall(NameId::ANONYMOUS, pred_p_at_3, f4_m, BinderInfo::Default);
        let f3_m = pool.mk_mdata(f3);
        let f2 = pool.mk_forall(NameId::ANONYMOUS, prop_ty, f3_m, BinderInfo::Default);
        let f2_m = pool.mk_mdata(f2);
        let f1 = pool.mk_forall(NameId::ANONYMOUS, data_ty, f2_m, BinderInfo::Default);
        let f1_m = pool.mk_mdata(f1);
        let f0 = pool.mk_forall(NameId::ANONYMOUS, prop_ty, f1_m, BinderInfo::Default);
        let f0_m = pool.mk_mdata(f0);
        let ctor_ty = pool.mk_forall(NameId::ANONYMOUS, sort0, f0_m, BinderInfo::Default);

        // Param arg is `BVar(0)` (simulating open outer binder) so batched `lower_bvars` shifts `#3 -> #0`.
        let s_app_b0 = pool.mk_app(s_c, b0);
        let s_app_b0_m = pool.mk_mdata(s_app_b0);
        let proj_f3 = pool.mk_proj(s_n, 3, x_expr);
        let eq_proj = pool.mk_app(eq_c, proj_f3);
        let eq_proj_proj = pool.mk_app(eq_proj, proj_f3);

        let ind_meta = InductiveMetadata {
            name: s_n,
            level_params: Box::new([]),
            all: Box::new([s_n]),
            ctors: Box::new([s_mk]),
            num_params: 1,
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
                ctor_name: Some(s_mk),
                num_params: 1,
                num_fields: 6,
                is_unit_like: false,
            },
        };
        let ctor = ConstructorInfo {
            name: s_mk,
            level_params: Box::new([]),
            ty: ctor_ty,
            indep_ind: s_n,
            cidx: 0,
            num_params: 1,
            num_fields: 6,
            is_unsafe: false,
        };

        // Case 1: `Pred #0` is Prop => projecting field 5 skips whnf completely, batches f0..f2 into
        // `lower_bvars(_, 3, 3)`, verifies `Pred #0` in `is_prop_type`, and batches trailing f4.
        let mut prop_types = FxHashSet::default();
        prop_types.insert(s_app_b0);
        prop_types.insert(pred_p_at_0);
        prop_types.insert(eq_proj_proj);

        let mut oracle = CountingPoolProjOracle {
            pool: &mut pool,
            prop_types: prop_types.clone(),
            whnf_map: FxHashMap::default(),
            whnf_calls: 0,
            lower_bvar0_calls: 0,
            lower_bvars_calls: Vec::new(),
            is_prop_calls: Vec::new(),
        };
        let res = validate_proj_safety(
            &ab.arena,
            &mut oracle,
            s_n,
            5,
            x_expr,
            s_app_b0_m,
            &ind_meta,
            &ctor,
        )
        .expect("projection of Prop field 5 with MData wrappers and non-dep DataTy f1 must succeed");
        assert_eq!(oracle.whnf_calls, 0, "redundant whnf calls must be skipped");
        assert_eq!(oracle.lower_bvar0_calls, 0, "must batch via lower_bvars, not lower_bvar0");
        assert_eq!(oracle.lower_bvars_calls, vec![(3, 3), (1, 1)]);
        assert_eq!(oracle.is_prop_calls, vec![s_app_b0, pred_p_at_0, pred_p_at_0]);
        assert_eq!(res.field_type, pred_p_at_0);
        assert_eq!(res.dependent_prior_fields, vec![3]);

        // Case 2: `Pred #0` is NOT Prop => f3 is lowered to `Pred #0` before `is_prop_type` and rejected!
        let mut non_prop_types = FxHashSet::default();
        non_prop_types.insert(s_app_b0);
        let mut oracle_bad = CountingPoolProjOracle {
            pool: &mut pool,
            prop_types: non_prop_types,
            whnf_map: FxHashMap::default(),
            whnf_calls: 0,
            lower_bvar0_calls: 0,
            lower_bvars_calls: Vec::new(),
            is_prop_calls: Vec::new(),
        };
        let err = validate_proj_safety(
            &ab.arena,
            &mut oracle_bad,
            s_n,
            5,
            x_expr,
            s_app_b0_m,
            &ind_meta,
            &ctor,
        )
        .expect_err("dependent non-Prop field 3 must still be rejected after batched lower_bvars");
        assert_eq!(
            err,
            ProjError::PropProjDependsOnNonPropField {
                ind: s_n,
                target_field: 5,
                dep_field: 3,
            }
        );
        assert_eq!(oracle_bad.whnf_calls, 0);
        assert_eq!(oracle_bad.lower_bvars_calls, vec![(3, 3)]);
        assert_eq!(oracle_bad.is_prop_calls, vec![s_app_b0, pred_p_at_0]);

        // Case 3: Non-ForallE node reached after pending_lowers > 0 flushes `lower_bvars` BEFORE `whnf`.
        let b2 = pool.mk_bvar(2);
        let alias_b2 = pool.mk_app(alias_c, b2);
        let alias_b0 = pool.mk_app(alias_c, b0);
        let pred_p_at_0_for_alias = pool.mk_forall(
            NameId::ANONYMOUS,
            pred_p_at_0,
            s_c,
            BinderInfo::Default,
        );
        let alias_f1 = pool.mk_forall(NameId::ANONYMOUS, data_ty, alias_b2, BinderInfo::Default);
        let alias_f0 = pool.mk_forall(NameId::ANONYMOUS, prop_ty, alias_f1, BinderInfo::Default);
        let alias_ctor_ty =
            pool.mk_forall(NameId::ANONYMOUS, sort0, alias_f0, BinderInfo::Default);
        let alias_ctor = ConstructorInfo {
            num_fields: 3,
            ty: alias_ctor_ty,
            ..ctor.clone()
        };
        let mut whnf_map = FxHashMap::default();
        whnf_map.insert(alias_b0, pred_p_at_0_for_alias);
        let mut oracle_alias = CountingPoolProjOracle {
            pool: &mut pool,
            prop_types: prop_types.clone(),
            whnf_map,
            whnf_calls: 0,
            lower_bvar0_calls: 0,
            lower_bvars_calls: Vec::new(),
            is_prop_calls: Vec::new(),
        };
        let res_alias = validate_proj_safety(
            &ab.arena,
            &mut oracle_alias,
            s_n,
            2,
            x_expr,
            s_app_b0,
            &ind_meta,
            &alias_ctor,
        )
        .expect("pending_lowers must flush before whnf on non-ForallE telescope node");
        assert_eq!(oracle_alias.whnf_calls, 1);
        assert_eq!(oracle_alias.lower_bvars_calls, vec![(2, 2)]);
        assert_eq!(res_alias.field_type, pred_p_at_0);

        // Case 4: Non-ForallE node reached inside `0..field_idx` loop when `pending_lowers > 0`
        // flushes `lower_bvars` BEFORE calling `whnf` on the intermediate field.
        let b1 = pool.mk_bvar(1);
        let pred_p_at_1 = pool.mk_app(pred_c, b1);
        let pred_p_at_1_for_alias = pool.mk_forall(
            NameId::ANONYMOUS,
            pred_p_at_1,
            s_c,
            BinderInfo::Default,
        );
        let mut whnf_map_loop = FxHashMap::default();
        let pred_then_target = pool.mk_forall(
            NameId::ANONYMOUS,
            prop_ty,
            pred_p_at_1_for_alias,
            BinderInfo::Default,
        );
        whnf_map_loop.insert(alias_b0, pred_then_target);
        let alias_ctor_loop = ConstructorInfo {
            num_fields: 4,
            ty: alias_ctor_ty,
            ..ctor
        };
        let mut oracle_alias_loop = CountingPoolProjOracle {
            pool: &mut pool,
            prop_types,
            whnf_map: whnf_map_loop,
            whnf_calls: 0,
            lower_bvar0_calls: 0,
            lower_bvars_calls: Vec::new(),
            is_prop_calls: Vec::new(),
        };
        let res_alias_loop = validate_proj_safety(
            &ab.arena,
            &mut oracle_alias_loop,
            s_n,
            3,
            x_expr,
            s_app_b0,
            &ind_meta,
            &alias_ctor_loop,
        )
        .expect("pending_lowers must flush before whnf inside 0..field_idx loop");
        assert_eq!(oracle_alias_loop.whnf_calls, 1);
        assert_eq!(oracle_alias_loop.lower_bvars_calls, vec![(2, 2), (1, 1)]);
        assert_eq!(res_alias_loop.field_type, pred_p_at_0);
    }

    // ------------------------------------------------------------------------
    // 6. Strict Alpha-Eq & Recursor Metadata (`rec-rule-proof-irrel`, `rec-k-lie`, `nested-rec-rule-nfields`)
    // ------------------------------------------------------------------------

    #[test]
    fn strict_alpha_eq_catches_proof_irrel_poisoning_and_ignores_mdata() {
        let mut ab = ArenaBuilder::new();
        let id_n = ab.name(&["id"]);
        let box_mk = ab.name(&["Box", "mk"]);
        let bool_true_n = ab.name(&["Bool", "true"]);
        let bool_true = ab.cnst(bool_true_n, &[]);
        let sort0 = ab.sort(LevelId::ZERO);
        let b0 = ab.bvar(0);
        let b1 = ab.bvar(1);

        // Synthesized rule RHS: `fun (motive : ...) => fun (j1 : ...) => #1`
        let exp_inner = ab.lam(sort0, b1);
        let expected_rhs = ab.lam(sort0, exp_inner);
        let m_b1 = ab.mdata(b1);
        let m_inner = ab.lam(sort0, m_b1);
        let m_wrap = ab.mdata(m_inner);
        let m_outer = ab.lam(sort0, m_wrap);
        let expected_rhs_mdata = ab.mdata(m_outer);
        assert!(expr_strict_alpha_eq(&ab.arena, expected_rhs, expected_rhs_mdata));

        // Poisoned rule RHS (`bad/bugs/rec-rule-proof-irrel.ndjson`):
        // `fun (motive : ...) => fun (j1 : ...) => id (Box.mk Bool.true)`
        let id_c = ab.cnst(id_n, &[LevelId::ZERO]);
        let box_mk_c = ab.cnst(box_mk, &[]);
        let box_true = ab.app(box_mk_c, bool_true);
        let poisoned_body = ab.app(id_c, box_true);
        let p_inner = ab.lam(sort0, poisoned_body);
        let poisoned_rhs = ab.lam(sort0, p_inner);
        assert!(!expr_strict_alpha_eq(&ab.arena, expected_rhs, poisoned_rhs));

        // Wrong de Bruijn index (`bad/bugs/nat-rec-rules.ndjson` / `unit-rec-rule.ndjson`)
        let w_inner = ab.lam(sort0, b0);
        let wrong_bvar_rhs = ab.lam(sort0, w_inner);
        assert!(!expr_strict_alpha_eq(&ab.arena, expected_rhs, wrong_bvar_rhs));
    }

    #[test]
    fn recursor_metadata_blocks_k_lie_large_elim_lie_and_nfields_lie() {
        let mut ab = ArenaBuilder::new();
        let mb_n = ab.name(&["MyBool"]);
        let mb_tt = ab.name(&["MyBool", "tt"]);
        let mb_ff = ab.name(&["MyBool", "ff"]);
        let mb_rec = ab.name(&["MyBool", "rec"]);
        let u_n = ab.name(&["u"]);
        let v_n = ab.name(&["v"]);
        let lu = ab.lparam(u_n);
        let dummy_e = ab.sort(LevelId::ZERO);

        let ind_meta = InductiveMetadata {
            name: mb_n,
            level_params: Box::new([u_n]),
            all: Box::new([mb_n]),
            ctors: Box::new([mb_tt, mb_ff]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: lu,
            is_rec: false,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: false, // 2 ctors at Sort u => NO large elim!
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        };

        // 1. `bad/bugs/large-elim-param.ndjson`: claims `level_params = [v, u]`!
        let bad_large_elim_rec = RecursorInfo {
            name: mb_rec,
            level_params: Box::new([v_n, u_n]),
            ty: dummy_e,
            all: Box::new([mb_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule { ctor: mb_tt, nfields: 0, rhs: dummy_e },
                RecursorRule { ctor: mb_ff, nfields: 0, rhs: dummy_e },
            ]),
            k: false,
            is_unsafe: false,
        };
        let err = validate_recursor_metadata(
            &ind_meta,
            &bad_large_elim_rec,
            mb_rec,
            true,
            0,
            1,
            2,
            &[(mb_tt, 0), (mb_ff, 0)],
        )
        .expect_err("MyBool.{u} large elim must be rejected");
        assert!(matches!(err, PositivityError::MetadataMismatch { .. }));

        // 2. `bad/bugs/rec-k-lie.ndjson`: claims `k = true`!
        let bad_k_rec = RecursorInfo {
            level_params: Box::new([u_n]),
            k: true,
            ..bad_large_elim_rec.clone()
        };
        let err = validate_recursor_metadata(
            &ind_meta,
            &bad_k_rec,
            mb_rec,
            true,
            0,
            1,
            2,
            &[(mb_tt, 0), (mb_ff, 0)],
        )
        .expect_err("rec-k-lie must be rejected");
        assert!(matches!(err, PositivityError::MetadataMismatch { field: "k", .. }));

        // 3. `bad/bugs/nested-rec-rule-nfields.ndjson`: rule lies `nfields = 1` instead of `0`!
        let bad_nf_rec = RecursorInfo {
            level_params: Box::new([u_n]),
            k: false,
            rules: Box::new([
                RecursorRule { ctor: mb_tt, nfields: 1, rhs: dummy_e },
                RecursorRule { ctor: mb_ff, nfields: 0, rhs: dummy_e },
            ]),
            ..bad_large_elim_rec
        };
        let err = validate_recursor_metadata(
            &ind_meta,
            &bad_nf_rec,
            mb_rec,
            true,
            0,
            1,
            2,
            &[(mb_tt, 0), (mb_ff, 0)],
        )
        .expect_err("wrong rule nfields must be rejected");
        assert!(matches!(err, PositivityError::RecursorRuleMismatch { .. }));
    }

    // ------------------------------------------------------------------------
    // 7. Additional Adversarial Regression Tests (`051`, `052`, `053`, `055`, `056`, `061`,
    //    `orphan-ctor`, `orphan-rec`, `138`, `139`, `proj-non-structure`, `StructureEtaInfo`)
    // ------------------------------------------------------------------------

    struct ReducingMockOracle {
        whnf_map: FxHashMap<ExprId, ExprId>,
    }

    impl InductiveOracle for ReducingMockOracle {
        fn whnf(&mut self, expr: ExprId) -> ExprId {
            self.whnf_map.get(&expr).copied().unwrap_or(expr)
        }

        fn lookup_external_inductive(&self, _name: NameId) -> Option<ExternalInductiveView> {
            None
        }
    }

    #[test]
    fn ctor_result_checks_051_052_053_055_056_and_061() {
        let mut ab = ArenaBuilder::new();
        let u1 = ab.name(&["u1"]);
        let u2 = ab.name(&["u2"]);
        let lu1 = ab.lparam(u1);
        let lu2 = ab.lparam(u2);
        let l1 = ab.succ(LevelId::ZERO);
        let l2 = ab.succ(l1);
        let sort0 = ab.sort(LevelId::ZERO);
        let b0 = ab.bvar(0);
        let b1 = ab.bvar(1);

        let ind_n = ab.name(&["MyInd"]);
        let mk_n = ab.name(&["MyInd", "mk"]);
        let id_n = ab.name(&["id"]);
        let const_ty_n = ab.name(&["constType"]);

        let mut num_idx = FxHashMap::default();
        num_idx.insert(ind_n, 0);
        let ctx = InductiveCheckCtx {
            all_inds: &[ind_n],
            num_indices_by_ind: &num_idx,
            level_params: &[u1, u2],
            num_params: 2,
            is_unsafe: false,
        };
        let mut oracle = SyntacticOracle::default();

        // 051_inductWrongCtorResParams: swapped params `MyInd.{u1, u2} #0 #1` instead of `#1 #0`
        let ind_ok_lvls = ab.cnst(ind_n, &[lu1, lu2]);
        let app_0 = ab.app(ind_ok_lvls, b0);
        let ret_051 = ab.app(app_0, b1);
        let inner_051 = ab.forall(sort0, ret_051);
        let ty_051 = ab.forall(sort0, inner_051);
        let ctor_051 = ConstructorInfo {
            name: mk_n,
            level_params: Box::new([u1, u2]),
            ty: ty_051,
            indep_ind: ind_n,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        };
        let err = check_ctor_positivity(&ab.arena, &mut oracle, &ctor_051, &ctx)
            .expect_err("051 swapped param args must be rejected");
        assert_eq!(err, PositivityError::CtorResultWrongParam { ctor: mk_n, param_pos: 0 });

        // 052_inductWrongCtorResLevel: swapped universe args `MyInd.{u2, u1} #1 #0`
        let ind_swapped_lvls = ab.cnst(ind_n, &[lu2, lu1]);
        let app_1 = ab.app(ind_swapped_lvls, b1);
        let ret_052 = ab.app(app_1, b0);
        let inner_052 = ab.forall(sort0, ret_052);
        let ty_052 = ab.forall(sort0, inner_052);
        let ctor_052 = ConstructorInfo { ty: ty_052, ..ctor_051.clone() };
        let err = check_ctor_positivity(&ab.arena, &mut oracle, &ctor_052, &ctx)
            .expect_err("052 swapped level args must be rejected");
        assert_eq!(err, PositivityError::CtorResultWrongLevels { ctor: mk_n });

        // 056_reduceCtorType: constructor return is `id MyInd` (NOT syntactic `MyInd`)!
        let ind_0 = ab.cnst(ind_n, &[]);
        let id_c = ab.cnst(id_n, &[]);
        let ret_056 = ab.app(id_c, ind_0);
        let ctx_0 = InductiveCheckCtx {
            all_inds: &[ind_n],
            num_indices_by_ind: &num_idx,
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };
        let ctor_056 = ConstructorInfo {
            name: mk_n,
            level_params: Box::new([]),
            ty: ret_056,
            indep_ind: ind_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        // Even if oracle reduces `id MyInd` -> `MyInd`, `check_ctor_positivity` MUST NOT whnf ctor return!
        let mut red_oracle = ReducingMockOracle { whnf_map: FxHashMap::default() };
        red_oracle.whnf_map.insert(ret_056, ind_0);
        let err = check_ctor_positivity(&ab.arena, &mut red_oracle, &ctor_056, &ctx_0)
            .expect_err("056 reducible ctor return type must be rejected");
        assert_eq!(
            err,
            PositivityError::CtorResultWrongHead {
                ctor: mk_n,
                expected: ind_n,
                actual: Some(id_n),
            }
        );

        // 055_reduceCtorParam: field type `constType MyInd MyInd` DOES reduce via whnf to `MyInd` => ACCEPTED!
        let ct_c = ab.cnst(const_ty_n, &[]);
        let ct_1 = ab.app(ct_c, ind_0);
        let ct_field = ab.app(ct_1, ind_0);
        red_oracle.whnf_map.insert(ct_field, ind_0);
        let ty_055 = ab.forall(ct_field, ind_0);
        let ctor_055 = ConstructorInfo {
            ty: ty_055,
            num_fields: 1,
            ..ctor_056
        };
        let an_055 = check_ctor_positivity(&ab.arena, &mut red_oracle, &ctor_055, &ctx_0)
            .expect("055 reducible positive field must be accepted");
        assert!(an_055.is_rec && !an_055.is_reflexive);

        // 061_typeWithTooHighTypeField: `Type 0` (Sort 1) cannot contain field of type `Sort 2`,
        // whereas `Prop` (Sort 0) CAN (impredicativity)!
        let err = check_field_universe_constraint(&ab.arena, &oracle, mk_n, 0, l2, l1)
            .expect_err("061 Sort 2 field in Sort 1 inductive must be rejected");
        assert!(matches!(err, PositivityError::UniverseConstraintViolation { .. }));
        check_field_universe_constraint(&ab.arena, &oracle, mk_n, 0, l2, LevelId::ZERO)
            .expect("Prop impredicativity allows Sort 2 field in Sort 0");
    }

    #[test]
    fn reject_orphan_ctor_orphan_rec_and_dup_names_138_139() {
        let mut ab = ArenaBuilder::new();
        let false_n = ab.name(&["False"]);
        let orphan_n = ab.name(&["Orphan"]);
        let rogue_n = ab.name(&["rogue"]);
        let dup_n = ab.name(&["Dup"]);
        let dup_mk = ab.name(&["Dup", "mk"]);
        let dup_rec = ab.name(&["Dup", "rec"]);
        let sort0 = ab.sort(LevelId::ZERO);
        let false_c = ab.cnst(false_n, &[]);

        let false_ind = InductiveInfo {
            name: false_n,
            level_params: Box::new([]),
            ty: sort0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([false_n]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };

        // `bad/other/orphan-ctor.ndjson`
        let orphan_ctor = ConstructorInfo {
            name: rogue_n,
            level_params: Box::new([]),
            ty: false_c,
            indep_ind: orphan_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let err = validate_inductive_block_structure(
            &ab.arena,
            &InductiveBlockRef {
                types: std::slice::from_ref(&false_ind),
                ctors: &[orphan_ctor],
                recs: &[],
            },
            |_| false,
        )
        .expect_err("orphan ctor must be rejected");
        assert_eq!(err, PositivityError::CtorUnknownInductive { ctor: rogue_n, indep_ind: orphan_n });

        // `bad/bugs/orphan-rec.ndjson` (`all = []`)
        let orphan_rec = RecursorInfo {
            name: rogue_n,
            level_params: Box::new([]),
            ty: false_c,
            all: Box::new([]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        };
        let err = validate_inductive_block_structure(
            &ab.arena,
            &InductiveBlockRef { types: &[false_ind], ctors: &[], recs: &[orphan_rec] },
            |_| false,
        )
        .expect_err("orphan rec with all=[] must be rejected");
        assert!(matches!(err, PositivityError::ForgedOrMismatchedAll { .. }));

        // `bad/tutorial/138_dup_ctor_rec.ndjson`: ctor name collides with rec name (`Dup.rec`)
        let dup_ind = InductiveInfo {
            name: dup_n,
            level_params: Box::new([]),
            ty: sort0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([dup_n]),
            ctors: Box::new([dup_rec]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        let colliding_ctor = ConstructorInfo {
            name: dup_rec,
            level_params: Box::new([]),
            ty: sort0,
            indep_ind: dup_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let colliding_rec = RecursorInfo {
            name: dup_rec,
            level_params: Box::new([]),
            ty: sort0,
            all: Box::new([dup_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        };
        let err = validate_inductive_block_structure(
            &ab.arena,
            &InductiveBlockRef {
                types: std::slice::from_ref(&dup_ind),
                ctors: &[colliding_ctor],
                recs: &[colliding_rec],
            },
            |_| false,
        )
        .expect_err("138 ctor/rec name collision must be rejected");
        assert_eq!(err, PositivityError::DuplicateName(dup_rec));

        // `bad/tutorial/139_DupConCon.ndjson`: two ctors with identical name `Dup.mk`
        let dup_ind2 = InductiveInfo { ctors: Box::new([dup_mk, dup_mk]), ..dup_ind };
        let c1 = ConstructorInfo {
            name: dup_mk,
            level_params: Box::new([]),
            ty: sort0,
            indep_ind: dup_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let c2 = ConstructorInfo { cidx: 1, ..c1.clone() };
        let err = validate_inductive_block_structure(
            &ab.arena,
            &InductiveBlockRef { types: &[dup_ind2], ctors: &[c1, c2], recs: &[] },
            |_| false,
        )
        .expect_err("139 duplicate ctor names must be rejected");
        assert_eq!(err, PositivityError::DuplicateName(dup_mk));
    }

    #[test]
    fn structure_eta_eligibility_blocks_indexed_recursive_and_prop() {
        let mut ab = ArenaBuilder::new();
        let l0 = LevelId::ZERO;
        let l1 = ab.succ(l0);
        let u = ab.name(&["u"]);
        let lu = ab.lparam(u);
        let n = ab.name(&["S"]);
        let mk = ab.name(&["S", "mk"]);
        let sort1 = ab.sort(l1);

        let base_ind = InductiveInfo {
            name: n,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n]),
            ctors: Box::new([mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };

        // Plain 1-field Type structure (`Prod` / `Box`): eligible!
        let ok = compute_structure_eta_info(&ab.arena, &base_ind, Some(1), l1, false, 0);
        assert!(ok.eligible && !ok.is_unit_like && ok.can_apply_at_runtime(false));
        assert!(!ok.can_apply_at_runtime(true));

        // Polymorphic `PUnit.{u}` (0 fields): eligible when `u >= 1`, disabled at runtime when `u = 0`!
        let punit = compute_structure_eta_info(&ab.arena, &base_ind, Some(0), lu, false, 0);
        assert!(punit.eligible && punit.is_unit_like);
        assert!(punit.can_apply_at_runtime(false));
        assert!(!punit.can_apply_at_runtime(true));

        // `111_indexedUnitEta` / `113_indexedStructEta` (`num_indices = 1`): NOT eligible!
        let indexed = InductiveInfo { num_indices: 1, ..base_ind.clone() };
        assert!(!compute_structure_eta_info(&ab.arena, &indexed, Some(0), l1, false, 0).eligible);

        // `125_accRecNoEta` (`is_rec = true`): NOT eligible!
        assert!(!compute_structure_eta_info(&ab.arena, &base_ind, Some(2), l1, true, 0).eligible);

        // `Prop` structure (`result_level = 0`): NOT eligible!
        assert!(!compute_structure_eta_info(&ab.arena, &base_ind, Some(1), l0, false, 0).eligible);
    }

    // ------------------------------------------------------------------------
    // 8. Milestone B: OracleStore, Nested Expansion & Recursor Synthesis
    // ------------------------------------------------------------------------

    struct PoolOracle<'a, 'b> {
        pool: &'b ExprPool<'a>,
        externals: FxHashMap<NameId, ExternalInductiveView>,
    }

    impl<'a, 'b> InductiveOracle for PoolOracle<'a, 'b> {
        fn whnf(&mut self, expr: ExprId) -> ExprId {
            expr
        }

        fn lookup_external_inductive(&self, name: NameId) -> Option<ExternalInductiveView> {
            self.externals.get(&name).cloned()
        }

        fn resolve_expr(&self, _arena: &GlobalArena, id: ExprId) -> Option<ExprHot> {
            self.pool.get_expr(id)
        }

        fn resolve_const_levels<'r>(
            &'r self,
            _arena: &'r GlobalArena,
            id: ExprId,
        ) -> Option<&'r [LevelId]> {
            self.pool.get_const_levels(id)
        }

        fn resolve_level(&self, _arena: &GlobalArena, id: LevelId) -> Option<LevelNode> {
            self.pool.get_level(id)
        }

        fn resolve_bignat<'r>(
            &'r self,
            _arena: &'r GlobalArena,
            id: ExprId,
        ) -> Option<&'r BigUint> {
            self.pool.get_bignat(id)
        }

        fn resolve_str<'r>(&'r self, _arena: &'r GlobalArena, id: ExprId) -> Option<&'r str> {
            self.pool.get_str(id)
        }

        fn resolve_binder(&self, _arena: &GlobalArena, id: ExprId) -> Option<ColdBinder> {
            self.pool.get_binder(id)
        }
    }

    #[test]
    fn oracle_store_resolves_scratch_exprs_and_levels() {
        let mut ab = ArenaBuilder::new();
        let nat_n = ab.name(&["Nat"]);
        let nat_global = ab.cnst(nat_n, &[]);
        let u_n = ab.name(&["u"]);

        let mut pool = ExprPool::new(&ab.arena);
        let lu_scratch = pool.levels.mk_param(u_n);
        let l1_scratch = pool.levels.mk_succ(LevelId::ZERO);
        let imax_scratch = pool.levels.mk_imax_raw(l1_scratch, LevelId::ZERO);
        let nat_scratch = pool.mk_const(nat_n, &[]);

        assert!(level_is_zero_in(&pool, imax_scratch));
        assert!(!level_is_zero_in(&pool, lu_scratch));
        assert!(level_is_not_zero_in(&pool, l1_scratch));
        assert!(!level_is_not_zero_in(&pool, lu_scratch));
        assert!(expr_strict_alpha_eq_in(&pool, nat_global, nat_scratch));

        let oracle = PoolOracle {
            pool: &pool,
            externals: FxHashMap::default(),
        };
        let store = OracleStore(&ab.arena, &oracle);
        assert!(expr_strict_alpha_eq_in(&store, nat_global, nat_scratch));
        assert!(level_is_zero_in(&store, imax_scratch));
    }

    #[test]
    fn recursor_synthesis_nat_matches_exact_and_rejects_poisoned() {
        let mut ab = ArenaBuilder::new();
        let nat_n = ab.name(&["Nat"]);
        let zero_n = ab.name(&["Nat", "zero"]);
        let succ_n = ab.name(&["Nat", "succ"]);
        let rec_n = ab.name(&["Nat", "rec"]);
        let u_n = ab.name(&["u"]);
        let lu = ab.lparam(u_n);
        let l1 = ab.succ(LevelId::ZERO);
        let sort1 = ab.sort(l1);
        let sort_u = ab.sort(lu);

        let nat_c = ab.cnst(nat_n, &[]);
        let zero_c = ab.cnst(zero_n, &[]);
        let succ_c = ab.cnst(succ_n, &[]);
        let rec_c = ab.cnst(rec_n, &[lu]);
        let b0 = ab.bvar(0);
        let b1 = ab.bvar(1);
        let b2 = ab.bvar(2);
        let b3 = ab.bvar(3);

        // Build expected `Nat.rec.{u}` type:
        // ∀ (motive : Nat → Sort u), motive Nat.zero → (∀ (n : Nat), motive n → motive (Nat.succ n)) → ∀ (t : Nat), motive t
        let motive_dom = ab.forall(nat_c, sort_u);
        // zero minor (under motive): `#0 Nat.zero`
        let zero_minor = ab.app(b0, zero_c);
        // succ minor (under motive, zero_minor): `∀ (n : Nat), #2 #0 → #3 (Nat.succ #1)`
        let succ_n_app = ab.app(succ_c, b1);
        let m_succ_n = ab.app(b3, succ_n_app);
        let m_n = ab.app(b2, b0);
        let ih_pi = ab.forall(m_n, m_succ_n);
        let succ_minor = ab.forall(nat_c, ih_pi);
        // target `(t : Nat) → #3 t`
        let ret = ab.app(b3, b0);
        let t_pi = ab.forall(nat_c, ret);
        let s_pi = ab.forall(succ_minor, t_pi);
        let z_pi = ab.forall(zero_minor, s_pi);
        let expected_nat_rec_ty = ab.forall(motive_dom, z_pi);

        // Build expected `Nat.succ` rule RHS:
        // `fun (motive : ...) (z : ...) (s : ...) (n : Nat) => s n (Nat.rec.{u} motive z s n)`
        let r_m = ab.app(rec_c, b3);
        let r_mz = ab.app(r_m, b2);
        let r_mzs = ab.app(r_mz, b1);
        let r_mzsn = ab.app(r_mzs, b0);
        let s_n = ab.app(b1, b0);
        let rhs_body = ab.app(s_n, r_mzsn);
        let rhs_n = ab.lam(nat_c, rhs_body);
        let rhs_s = ab.lam(succ_minor, rhs_n);
        let rhs_z = ab.lam(zero_minor, rhs_s);
        let expected_succ_rhs = ab.lam(motive_dom, rhs_z);

        // Synthesize via `synthesize_expected_rec_ty_with_ih` + `synthesize_expected_rule_rhs_with_ih`
        let succ_ty = ab.forall(nat_c, nat_c);
        let zero_ctor = ConstructorInfo {
            name: zero_n,
            level_params: Box::new([]),
            ty: nat_c,
            indep_ind: nat_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let succ_ctor = ConstructorInfo {
            name: succ_n,
            level_params: Box::new([]),
            ty: succ_ty,
            indep_ind: nat_n,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        };

        let mut num_idx = FxHashMap::default();
        num_idx.insert(nat_n, 0);
        let ctx = InductiveCheckCtx {
            all_inds: &[nat_n],
            num_indices_by_ind: &num_idx,
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };
        let mut s_oracle = SyntacticOracle::default();
        let a_zero = check_ctor_positivity(&ab.arena, &mut s_oracle, &zero_ctor, &ctx).unwrap();
        let a_succ = check_ctor_positivity(&ab.arena, &mut s_oracle, &succ_ctor, &ctx).unwrap();

        let ext_targets = [ExtIndTarget {
            name: nat_n,
            num_indices: 0,
            index_domains_bvar: vec![],
            ctor_range_start: 0,
            ctor_range_len: 2,
        }];
        let ext_ctors = [
            ExtCtorRecord {
                ctor_info: zero_ctor,
                analysis: a_zero,
                owner_ext_idx: 0,
                field_rec_targets: vec![],
            },
            ExtCtorRecord {
                ctor_info: succ_ctor,
                analysis: a_succ,
                owner_ext_idx: 0,
                field_rec_targets: vec![Some(0)],
            },
        ];
        let mut ih_map = FxHashMap::default();
        ih_map.insert((1usize, 0usize), (vec![], vec![]));

        // `bad/bugs/nat-rec-rules.ndjson`: dropping IH (returning `z`, i.e., `#2`) must fail!
        let bad_rhs_body = ab.bvar(2);
        let bad_rhs_n = ab.lam(nat_c, bad_rhs_body);
        let bad_rhs_s = ab.lam(succ_minor, bad_rhs_n);
        let bad_rhs_z = ab.lam(zero_minor, bad_rhs_s);
        let bad_succ_rhs = ab.lam(motive_dom, bad_rhs_z);

        let mut pool = ExprPool::new(&ab.arena);
        let u_lvl = pool.levels.mk_param(u_n);
        let synth_ty = synthesize_expected_rec_ty_with_ih(
            &mut pool,
            &[],
            &[],
            u_lvl,
            &ext_targets,
            &ext_ctors,
            &ih_map,
            0,
        );
        assert!(
            expr_strict_alpha_eq_in(&pool, expected_nat_rec_ty, synth_ty),
            "synthesized Nat.rec type must strictly alpha-match"
        );

        let (_, rec_motives, rec_minors) =
            extract_rec_binder_domains(&pool, synth_ty, 0, 1, 2).unwrap();
        let synth_succ_rhs = synthesize_expected_rule_rhs_with_ih(
            &mut pool,
            &[],
            &rec_motives,
            &rec_minors,
            &[rec_n],
            &[u_lvl],
            &ext_ctors,
            &ih_map,
            1,
        );
        assert!(
            expr_strict_alpha_eq_in(&pool, expected_succ_rhs, synth_succ_rhs),
            "synthesized Nat.succ rule RHS must strictly alpha-match"
        );

        assert!(!expr_strict_alpha_eq_in(&pool, bad_succ_rhs, synth_succ_rhs));
        let _ = sort1;
    }

    #[test]
    fn nested_expansion_and_restore_nested_rec_reflexive_shadow_and_name_capture() {
        // Mirrors `bad/bugs/nested-name-capture.ndjson`:
        // `Cov (α : Type) : Type | mk : (Nat → α) → Cov α`
        // `Shadow : Type | mk : Cov Shadow → Shadow`
        let mut ab = ArenaBuilder::new();
        let nat_n = ab.name(&["Nat"]);
        let cov_n = ab.name(&["Cov"]);
        let cov_mk = ab.name(&["Cov", "mk"]);
        let shadow_n = ab.name(&["Shadow"]);
        let shadow_mk = ab.name(&["Shadow", "mk"]);
        let shadow_rec = ab.name(&["Shadow", "rec"]);
        let shadow_rec_1 = ab.name(&["Shadow", "rec_1"]);
        let rogue_aux_rec = ab.name(&["_nested", "Cov_1", "rec"]);
        let u_n = ab.name(&["u"]);
        let lu = ab.lparam(u_n);
        let l1 = ab.succ(LevelId::ZERO);
        let sort1 = ab.sort(l1);

        let nat_c = ab.cnst(nat_n, &[]);
        let cov_c = ab.cnst(cov_n, &[]);
        let shadow_c = ab.cnst(shadow_n, &[]);
        let cov_shadow = ab.app(cov_c, shadow_c);
        let b0 = ab.bvar(0);
        let b1 = ab.bvar(1);
        let b2 = ab.bvar(2);
        let b3 = ab.bvar(3);

        // `Cov.mk : ∀ (α : Type) (f : Nat → α), Cov α`
        let f_ty = ab.forall(nat_c, b1);
        let cov_res = ab.app(cov_c, b1);
        let cov_mk_inner = ab.forall(f_ty, cov_res);
        let cov_mk_ty = ab.forall(sort1, cov_mk_inner);
        // `Shadow.mk : Cov Shadow -> Shadow`
        let shadow_mk_ty = ab.forall(cov_shadow, shadow_c);

        let aux_ind_n = NameId(AUX_IND_NAME_BIT);
        let aux_ctor_n = NameId(AUX_CTOR_NAME_BIT);

        let mut pool = ExprPool::new(&ab.arena);
        // Instantiate `Cov.mk` at `α = Shadow` and replace `Cov Shadow` -> `aux_ind_n`
        let ExprHot { b, .. } = pool.get_expr(cov_mk_ty).unwrap();
        let c_body = pool.instantiate_bvar0(ExprId(b), shadow_c);
        let replaced = replace_nested_app_in_expr(
            &mut pool,
            c_body,
            cov_n,
            1,
            &[],
            &[shadow_c],
            aux_ind_n,
            &[],
            0,
        );
        let aux_ctor = ConstructorInfo {
            name: aux_ctor_n,
            level_params: Box::new([]),
            ty: replaced,
            indep_ind: aux_ind_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        };
        let mut ext_num_idx = FxHashMap::default();
        ext_num_idx.insert(shadow_n, 0);
        ext_num_idx.insert(aux_ind_n, 0);
        let ext_ctx = InductiveCheckCtx {
            all_inds: &[shadow_n, aux_ind_n],
            num_indices_by_ind: &ext_num_idx,
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };
        let aux_analysis = {
            let mut oracle = PoolOracle {
                pool: &pool,
                externals: FxHashMap::default(),
            };
            check_ctor_positivity(&ab.arena, &mut oracle, &aux_ctor, &ext_ctx).unwrap()
        };
        // Propagated reflexivity: `Cov.mk` field `(Nat -> Shadow)` is reflexive!
        assert!(aux_analysis.is_rec && aux_analysis.is_reflexive);

        let shadow_ctor = ConstructorInfo {
            name: shadow_mk,
            level_params: Box::new([]),
            ty: shadow_mk_ty,
            indep_ind: shadow_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        };
        let mut base_num_idx = FxHashMap::default();
        base_num_idx.insert(shadow_n, 0);
        let base_ctx = InductiveCheckCtx {
            all_inds: &[shadow_n],
            num_indices_by_ind: &base_num_idx,
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };
        let shadow_analysis = {
            let mut exts = FxHashMap::default();
            exts.insert(
                cov_n,
                ExternalInductiveView {
                    name: cov_n,
                    level_params: Box::new([]),
                    num_params: 1,
                    num_indices: 0,
                    is_unsafe: false,
                    positive_params: Some(Box::new([true])),
                },
            );
            let mut oracle = PoolOracle {
                pool: &pool,
                externals: exts,
            };
            check_ctor_positivity(&ab.arena, &mut oracle, &shadow_ctor, &base_ctx).unwrap()
        };
        assert!(matches!(
            shadow_analysis.fields[0].outcome,
            PositivityOutcome::NestedRecursive { outer_ind, .. } if outer_ind == cov_n
        ));

        let nested_entries = vec![NestedEntry {
            aux_ind_name: aux_ind_n,
            outer_ind: cov_n,
            inst_levels: Box::new([]),
            shifted_params: Box::new([shadow_c]),
            orig_ctor_names: Box::new([cov_mk]),
            aux_ctor_names: Box::new([aux_ctor_n]),
            num_indices: 0,
            index_domains_bvar: vec![],
            aux_ctors: vec![aux_ctor.clone()],
            aux_ctor_analyses: vec![aux_analysis.clone()],
        }];
        let all_ext = [
            ExtIndTarget {
                name: shadow_n,
                num_indices: 0,
                index_domains_bvar: vec![],
                ctor_range_start: 0,
                ctor_range_len: 1,
            },
            ExtIndTarget {
                name: aux_ind_n,
                num_indices: 0,
                index_domains_bvar: vec![],
                ctor_range_start: 1,
                ctor_range_len: 1,
            },
        ];
        let ext_ctors = [
            ExtCtorRecord {
                ctor_info: shadow_ctor,
                analysis: shadow_analysis,
                owner_ext_idx: 0,
                field_rec_targets: vec![Some(1)],
            },
            ExtCtorRecord {
                ctor_info: aux_ctor,
                analysis: aux_analysis,
                owner_ext_idx: 1,
                field_rec_targets: vec![Some(0)],
            },
        ];
        let mut ih_map = FxHashMap::default();
        ih_map.insert((0usize, 0usize), (vec![], vec![]));
        ih_map.insert((1usize, 0usize), (vec![nat_c], vec![]));

        let u_lvl = pool.levels.mk_param(u_n);
        let synth_rec_ty = synthesize_expected_rec_ty_with_ih(
            &mut pool,
            &[],
            &[],
            u_lvl,
            &all_ext,
            &ext_ctors,
            &ih_map,
            0,
        );
        let restored_ty = restore_nested_rec(&mut pool, synth_rec_ty, &nested_entries, 0);
        // Verify restored type has NO internal aux names (only `cov_n`, `cov_mk`, `shadow_n`, `shadow_mk`)!
        assert!(!has_const_occ_in(&pool, restored_ty, &[aux_ind_n, aux_ctor_n]));
        assert!(has_const_occ_in(&pool, restored_ty, &[cov_n, cov_mk]));

        let (_, rec_motives, rec_minors) =
            extract_rec_binder_domains(&pool, synth_rec_ty, 0, 2, 2).unwrap();
        let synth_shadow_rhs = synthesize_expected_rule_rhs_with_ih(
            &mut pool,
            &[],
            &rec_motives,
            &rec_minors,
            &[shadow_rec, shadow_rec_1],
            &[u_lvl],
            &ext_ctors,
            &ih_map,
            0,
        );
        let restored_rhs = restore_nested_rec(&mut pool, synth_shadow_rhs, &nested_entries, 0);

        // Expected restored RHS for `Shadow.mk`:
        // `fun m1 m2 min_s min_c x => min_s x (Shadow.rec_1.{u} m1 m2 min_s min_c x)`
        let pu_lvl = pool.levels.mk_param(u_n);
        let rec1_c = pool.mk_const(shadow_rec_1, &[pu_lvl]);
        let pb0 = pool.mk_bvar(0);
        let pb1 = pool.mk_bvar(1);
        let pb2 = pool.mk_bvar(2);
        let pb3 = pool.mk_bvar(3);
        let pb4 = pool.mk_bvar(4);
        let valid_call = {
            let t = pool.mk_app(rec1_c, pb4);
            let t = pool.mk_app(t, pb3);
            let t = pool.mk_app(t, pb2);
            let t = pool.mk_app(t, pb1);
            pool.mk_app(t, pb0)
        };
        let valid_body = {
            let t = pool.mk_app(pb2, pb0);
            pool.mk_app(t, valid_call)
        };
        let rm0 = pool.strip_mdata(rec_motives[0]);
        let rm1 = restore_nested_rec(&mut pool, rec_motives[1], &nested_entries, 0);
        let rmin0 = restore_nested_rec(&mut pool, rec_minors[0], &nested_entries, 0);
        let rmin1 = restore_nested_rec(&mut pool, rec_minors[1], &nested_entries, 0);
        let valid_rhs = {
            let t = pool.mk_lam(NameId::ANONYMOUS, cov_shadow, valid_body, BinderInfo::Default);
            let t = pool.mk_lam(NameId::ANONYMOUS, rmin1, t, BinderInfo::Default);
            let t = pool.mk_lam(NameId::ANONYMOUS, rmin0, t, BinderInfo::Default);
            let t = pool.mk_lam(NameId::ANONYMOUS, rm1, t, BinderInfo::Default);
            pool.mk_lam(NameId::ANONYMOUS, rm0, t, BinderInfo::Default)
        };
        assert!(expr_strict_alpha_eq_in(&pool, valid_rhs, restored_rhs));

        // Poisoned `nested-name-capture`: replacing `Shadow.rec_1` with `_nested.Cov_1.rec` MUST fail!
        let rogue_c = pool.mk_const(rogue_aux_rec, &[pu_lvl]);
        let rogue_call = {
            let t = pool.mk_app(rogue_c, pb4);
            let t = pool.mk_app(t, pb3);
            let t = pool.mk_app(t, pb2);
            let t = pool.mk_app(t, pb1);
            pool.mk_app(t, pb0)
        };
        let rogue_body = {
            let t = pool.mk_app(pb2, pb0);
            pool.mk_app(t, rogue_call)
        };
        let rogue_rhs = {
            let t = pool.mk_lam(NameId::ANONYMOUS, cov_shadow, rogue_body, BinderInfo::Default);
            let t = pool.mk_lam(NameId::ANONYMOUS, rmin1, t, BinderInfo::Default);
            let t = pool.mk_lam(NameId::ANONYMOUS, rmin0, t, BinderInfo::Default);
            let t = pool.mk_lam(NameId::ANONYMOUS, rm1, t, BinderInfo::Default);
            pool.mk_lam(NameId::ANONYMOUS, rm0, t, BinderInfo::Default)
        };
        assert!(!expr_strict_alpha_eq_in(&pool, rogue_rhs, restored_rhs));
        let _ = (lu, b0, b1, b2, b3);
    }

    #[test]
    fn nested_ih_extraction_uses_target_num_indices_and_level_equiv() {
        let mut ab = ArenaBuilder::new();
        let list_n = ab.name(&["List"]);
        let tree_n = ab.name(&["Tree"]);
        let u_n = ab.name(&["u"]);
        let lu = ab.lparam(u_n);
        let lmax = ab.max(LevelId::ZERO, lu);
        let sort_u = ab.sort(lu);
        let sort_max = ab.sort(lmax);

        let list_c = ab.cnst(list_n, &[LevelId::ZERO]);
        let tree_c = ab.cnst(tree_n, &[]);
        let list_tree = ab.app(list_c, tree_c);

        let mut pool = ExprPool::new(&ab.arena);
        let mut oracle = PoolOracle {
            pool: &pool,
            externals: FxHashMap::default(),
        };
        // `List` has `num_params = 1`, `num_indices = 0`, while `Tree` has `num_params = 0`.
        // `extract_recursive_field_ih_info` with `target_num_indices = 0` must NOT treat `Tree`
        // as an index argument of `List`!
        let (ih_doms, rec_indices) =
            extract_recursive_field_ih_info(&ab.arena, &mut oracle, list_tree, 0).unwrap();
        assert!(ih_doms.is_empty());
        assert!(rec_indices.is_empty());

        assert!(expr_strict_alpha_eq_with_levels(&mut pool, sort_u, sort_max));
    }

    #[test]
    fn strip_type_annotations_strips_out_semi_opt_auto_param_only() {
        let mut ab = ArenaBuilder::new();
        let out_n = ab.name(&["outParam"]);
        let semi_n = ab.name(&["semiOutParam"]);
        let opt_n = ab.name(&["optParam"]);
        let auto_n = ab.name(&["autoParam"]);
        let lt_n = ab.name(&["LT", "lt"]);
        let bool_n = ab.name(&["Bool"]);
        let bool_false = ab.name(&["Bool", "false"]);
        let tac_n = ab.name(&["tac"]);
        let u_n = ab.name(&["u"]);
        let lu = ab.lparam(u_n);
        let l1 = ab.succ(LevelId::ZERO);
        let sort1 = ab.sort(l1);

        let out_c = ab.cnst(out_n, &[lu]);
        let semi_c = ab.cnst(semi_n, &[lu]);
        let opt_c = ab.cnst(opt_n, &[l1]);
        let auto_c = ab.cnst(auto_n, &[l1]);
        let lt_c = ab.cnst(lt_n, &[]);
        let bool_c = ab.cnst(bool_n, &[]);
        let false_c = ab.cnst(bool_false, &[]);
        let tac_c = ab.cnst(tac_n, &[]);
        let b0 = ab.bvar(0);

        let out_type = ab.app(out_c, sort1);
        let semi_type = ab.app(semi_c, sort1);
        let opt_c_bool = ab.app(opt_c, bool_c);
        let opt_bool = ab.app(opt_c_bool, false_c);
        let auto_c_bool = ab.app(auto_c, bool_c);
        let auto_bool = ab.app(auto_c_bool, tac_c);
        let lt_b0 = ab.app(lt_c, b0);
        let lt_app = ab.app(lt_b0, b0);
        let chained = ab.app(out_c, opt_bool);
        let forall_expr = ab.forall(out_type, opt_bool);
        let out_c_bad_lvls = ab.cnst(out_n, &[]);
        let out_bad_lvls_app = ab.app(out_c_bad_lvls, sort1);

        let anns = VerifiedTypeAnnotations {
            out_param: Some(out_n),
            semi_out_param: Some(semi_n),
            opt_param: Some(opt_n),
            auto_param: Some(auto_n),
        };
        let mut pool = ExprPool::new(&ab.arena);
        assert_eq!(strip_type_annotations(&anns, &mut pool, out_type), sort1);
        assert_eq!(strip_type_annotations(&anns, &mut pool, semi_type), sort1);
        assert_eq!(strip_type_annotations(&anns, &mut pool, opt_bool), bool_c);
        assert_eq!(strip_type_annotations(&anns, &mut pool, auto_bool), bool_c);
        assert_eq!(strip_type_annotations(&anns, &mut pool, lt_app), lt_app);
        assert_eq!(strip_type_annotations(&anns, &mut pool, chained), bool_c);
        // Must NOT strip when `outParam` has wrong universe arity (`0 != 1`) or unverified `anns`!
        assert_eq!(
            strip_type_annotations(&anns, &mut pool, out_bad_lvls_app),
            out_bad_lvls_app
        );
        assert_eq!(
            strip_type_annotations(&VerifiedTypeAnnotations::default(), &mut pool, out_type),
            out_type
        );
        // Must NOT descend inside `ForallE` or `App` args!
        assert_eq!(
            strip_type_annotations(&anns, &mut pool, forall_expr),
            forall_expr
        );
    }

    #[test]
    fn restore_nested_rec_transitively_restores_shifted_params() {
        let mut ab = ArenaBuilder::new();
        let foo_n = ab.name(&["Foo"]);
        let list_n = ab.name(&["List"]);
        let box_n = ab.name(&["Box"]);
        let list_nil = ab.name(&["List", "nil"]);
        let box_mk = ab.name(&["Box", "mk"]);

        let foo_c = ab.cnst(foo_n, &[]);
        let aux_0 = NameId(AUX_IND_NAME_BIT);
        let aux_0_ctor = NameId(AUX_CTOR_NAME_BIT);
        let aux_1 = NameId(AUX_IND_NAME_BIT | 1);
        let aux_1_ctor = NameId(AUX_CTOR_NAME_BIT | 1);

        let mut pool = ExprPool::new(&ab.arena);
        let aux_0_c = pool.mk_const(aux_0, &[]);
        let aux_1_c = pool.mk_const(aux_1, &[]);
        // `nested_entries[0]` = `List Foo`; `nested_entries[1]` = `Box aux_0` (transitive!)
        let nested_entries = vec![
            NestedEntry {
                aux_ind_name: aux_0,
                outer_ind: list_n,
                inst_levels: Box::new([]),
                shifted_params: Box::new([foo_c]),
                orig_ctor_names: Box::new([list_nil]),
                aux_ctor_names: Box::new([aux_0_ctor]),
                num_indices: 0,
                index_domains_bvar: vec![],
                aux_ctors: vec![],
                aux_ctor_analyses: vec![],
            },
            NestedEntry {
                aux_ind_name: aux_1,
                outer_ind: box_n,
                inst_levels: Box::new([]),
                shifted_params: Box::new([aux_0_c]),
                orig_ctor_names: Box::new([box_mk]),
                aux_ctor_names: Box::new([aux_1_ctor]),
                num_indices: 0,
                index_domains_bvar: vec![],
                aux_ctors: vec![],
                aux_ctor_analyses: vec![],
            },
        ];

        let restored = restore_nested_rec(&mut pool, aux_1_c, &nested_entries, 0);
        let list_c = pool.mk_const(list_n, &[]);
        let list_foo = pool.mk_app(list_c, foo_c);
        let box_c = pool.mk_const(box_n, &[]);
        let expected = pool.mk_app(box_c, list_foo);
        assert!(expr_strict_alpha_eq_in(&pool, restored, expected));
        assert!(!has_const_occ_in(&pool, restored, &[aux_0, aux_1]));
    }

    #[test]
    fn nested_external_inductive_lambda_and_family_positivity_matrix() {
        let mut ab = ArenaBuilder::new();
        let l0 = LevelId::ZERO;
        let l1 = ab.succ(l0);
        let sort1 = ab.sort(l1);
        let nat_n = ab.name(&["Nat"]);
        let nat_c = ab.cnst(nat_n, &[]);
        let dmap_n = ab.name(&["DMap"]);
        let dep_box_n = ab.name(&["DepBox"]);
        let tree_n = ab.name(&["Tree"]);
        let tree_mk = ab.name(&["Tree", "mk"]);
        let impl_n = ab.name(&["Impl"]);
        let impl_inner = ab.name(&["Impl", "inner"]);
        let self_app_n = ab.name(&["SelfApp"]);
        let self_app_mk = ab.name(&["SelfApp", "mk"]);
        let wrap_n = ab.name(&["Wrap"]);
        let wrap_mk = ab.name(&["Wrap", "mk"]);
        let wrap_neg_n = ab.name(&["WrapNeg"]);
        let wrap_neg_mk = ab.name(&["WrapNeg", "mk"]);

        let b0 = ab.bvar(0);
        let b1 = ab.bvar(1);
        let b2 = ab.bvar(2);
        let b3 = ab.bvar(3);
        let b4 = ab.bvar(4);
        let b5 = ab.bvar(5);
        let type_to_type = ab.forall(sort1, sort1);

        // 1. `Impl (α : Type) (β : α → Type)` with `inner (k : α) (v : β k) (l r : Impl α β) : Impl α β`
        let impl_c = ab.cnst(impl_n, &[]);
        let impl_b3 = ab.app(impl_c, b3);
        let impl_b3_b2 = ab.app(impl_b3, b2);
        let impl_b4 = ab.app(impl_c, b4);
        let impl_b4_b3 = ab.app(impl_b4, b3);
        let impl_b5 = ab.app(impl_c, b5);
        let impl_b5_b4 = ab.app(impl_b5, b4);
        let v_ty = ab.app(b1, b0); // β k (depth: α=#2, β=#1, k=#0)
        let beta_ty = ab.forall(b0, sort1);
        let t5 = ab.forall(impl_b4_b3, impl_b5_b4);
        let t4 = ab.forall(impl_b3_b2, t5);
        let t3 = ab.forall(v_ty, t4);
        let t2 = ab.forall(b1, t3);
        let t1 = ab.forall(beta_ty, t2);
        let impl_inner_ty = ab.forall(sort1, t1);
        let mut oracle = SyntacticOracle::default();
        let impl_ctor = ConstructorInfo {
            name: impl_inner,
            level_params: Box::new([]),
            ty: impl_inner_ty,
            indep_ind: impl_n,
            cidx: 0,
            num_params: 2,
            num_fields: 4,
            is_unsafe: false,
        };
        let impl_ctx = InductiveCheckCtx {
            all_inds: &[impl_n],
            num_indices_by_ind: &FxHashMap::from_iter([(impl_n, 0)]),
            level_params: &[],
            num_params: 2,
            is_unsafe: false,
        };
        let impl_analysis =
            check_ctor_positivity(&ab.arena, &mut oracle, &impl_ctor, &impl_ctx)
                .expect("Impl.inner positivity");
        let impl_pos = compute_positive_params_for_block(
            &ab.arena,
            &mut oracle,
            2,
            &[impl_n],
            &[ExtCtorRecord {
                ctor_info: impl_ctor,
                analysis: impl_analysis,
                owner_ext_idx: 0,
                field_rec_targets: vec![None, None, None, None],
            }],
        )
        .expect("compute_positive_params for Impl");
        assert_eq!(impl_pos.as_ref(), &[true, true]);

        // 2. `SelfApp (F : Type → Type)` with `mk (v : F (F Nat)) : SelfApp F` => `[false]`
        let self_app_c = ab.cnst(self_app_n, &[]);
        let f_nat = ab.app(b0, nat_c);
        let f_f_nat = ab.app(b0, f_nat);
        let self_app_b1 = ab.app(self_app_c, b1);
        let self_body = ab.forall(f_f_nat, self_app_b1);
        let self_app_mk_ty = ab.forall(type_to_type, self_body);
        let self_ctor = ConstructorInfo {
            name: self_app_mk,
            level_params: Box::new([]),
            ty: self_app_mk_ty,
            indep_ind: self_app_n,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        };
        let self_ctx = InductiveCheckCtx {
            all_inds: &[self_app_n],
            num_indices_by_ind: &FxHashMap::from_iter([(self_app_n, 0)]),
            level_params: &[],
            num_params: 1,
            is_unsafe: false,
        };
        let self_analysis =
            check_ctor_positivity(&ab.arena, &mut oracle, &self_ctor, &self_ctx)
                .expect("SelfApp.mk syntactic positivity");
        let self_pos = compute_positive_params_for_block(
            &ab.arena,
            &mut oracle,
            1,
            &[self_app_n],
            &[ExtCtorRecord {
                ctor_info: self_ctor,
                analysis: self_analysis,
                owner_ext_idx: 0,
                field_rec_targets: vec![None],
            }],
        )
        .expect("compute_positive_params for SelfApp");
        assert_eq!(self_pos.as_ref(), &[false]);

        // 3. `DMap (α : Type) (β : α → Type)` with `positive_params = [true, true]`
        oracle.externals.insert(
            dmap_n,
            ExternalInductiveView {
                name: dmap_n,
                level_params: Box::new([]),
                num_params: 2,
                num_indices: 0,
                is_unsafe: false,
                positive_params: Some(Box::new([true, true])),
            },
        );
        oracle.externals.insert(
            dep_box_n,
            ExternalInductiveView {
                name: dep_box_n,
                level_params: Box::new([]),
                num_params: 2,
                num_indices: 0,
                is_unsafe: false,
                positive_params: Some(Box::new([true, true])),
            },
        );

        let dmap_c = ab.cnst(dmap_n, &[]);
        let dmap_b1 = ab.app(dmap_c, b1);
        // `Wrap (α : Type) (β : Type)` field: `DMap α (fun _ : α => β)` => `[true, true]`
        let lam_const_beta = ab.lam(b1, b1); // under `(α=#1, β=#0)`: dom=`α(#1)`, body=`β(#1)`
        let wrap_field = ab.app(dmap_b1, lam_const_beta);
        let wrap_c = ab.cnst(wrap_n, &[]);
        let wrap_b2 = ab.app(wrap_c, b2);
        let wrap_b2_b1 = ab.app(wrap_b2, b1);
        let wrap_t2 = ab.forall(wrap_field, wrap_b2_b1);
        let wrap_t1 = ab.forall(sort1, wrap_t2);
        let wrap_mk_ty = ab.forall(sort1, wrap_t1);
        let wrap_ctor = ConstructorInfo {
            name: wrap_mk,
            level_params: Box::new([]),
            ty: wrap_mk_ty,
            indep_ind: wrap_n,
            cidx: 0,
            num_params: 2,
            num_fields: 1,
            is_unsafe: false,
        };
        let wrap_ctx = InductiveCheckCtx {
            all_inds: &[wrap_n],
            num_indices_by_ind: &FxHashMap::from_iter([(wrap_n, 0)]),
            level_params: &[],
            num_params: 2,
            is_unsafe: false,
        };
        let wrap_analysis = check_ctor_positivity(&ab.arena, &mut oracle, &wrap_ctor, &wrap_ctx)
            .expect("Wrap.mk positivity");
        let wrap_pos = compute_positive_params_for_block(
            &ab.arena,
            &mut oracle,
            2,
            &[wrap_n],
            &[ExtCtorRecord {
                ctor_info: wrap_ctor,
                analysis: wrap_analysis,
                owner_ext_idx: 0,
                field_rec_targets: vec![None],
            }],
        )
        .expect("compute_positive_params for Wrap");
        assert_eq!(wrap_pos.as_ref(), &[true, true]);

        // 4. `WrapNeg (α : Type) (β : Type)` field: `DMap α (fun _ : α => (β → Nat))` => `[true, false]`
        let b1_to_nat = ab.forall(b1, nat_c);
        let lam_neg_beta = ab.lam(b1, b1_to_nat);
        let wrap_neg_field = ab.app(dmap_b1, lam_neg_beta);
        let wrap_neg_c = ab.cnst(wrap_neg_n, &[]);
        let wrap_neg_b2 = ab.app(wrap_neg_c, b2);
        let wrap_neg_b2_b1 = ab.app(wrap_neg_b2, b1);
        let wrap_neg_t2 = ab.forall(wrap_neg_field, wrap_neg_b2_b1);
        let wrap_neg_t1 = ab.forall(sort1, wrap_neg_t2);
        let wrap_neg_mk_ty = ab.forall(sort1, wrap_neg_t1);
        let wrap_neg_ctor = ConstructorInfo {
            name: wrap_neg_mk,
            level_params: Box::new([]),
            ty: wrap_neg_mk_ty,
            indep_ind: wrap_neg_n,
            cidx: 0,
            num_params: 2,
            num_fields: 1,
            is_unsafe: false,
        };
        let wrap_neg_ctx = InductiveCheckCtx {
            all_inds: &[wrap_neg_n],
            num_indices_by_ind: &FxHashMap::from_iter([(wrap_neg_n, 0)]),
            level_params: &[],
            num_params: 2,
            is_unsafe: false,
        };
        let wrap_neg_analysis =
            check_ctor_positivity(&ab.arena, &mut oracle, &wrap_neg_ctor, &wrap_neg_ctx)
                .expect("WrapNeg.mk syntactic positivity");
        let wrap_neg_pos = compute_positive_params_for_block(
            &ab.arena,
            &mut oracle,
            2,
            &[wrap_neg_n],
            &[ExtCtorRecord {
                ctor_info: wrap_neg_ctor,
                analysis: wrap_neg_analysis,
                owner_ext_idx: 0,
                field_rec_targets: vec![None],
            }],
        )
        .expect("compute_positive_params for WrapNeg");
        assert_eq!(wrap_neg_pos.as_ref(), &[true, false]);

        // 5. `check_arg_positivity` on nested constant-domain lambda vs negative lambda vs bare top-level Lam
        let tree_c = ab.cnst(tree_n, &[]);
        let tree_ctx = InductiveCheckCtx {
            all_inds: &[tree_n],
            num_indices_by_ind: &FxHashMap::from_iter([(tree_n, 0)]),
            level_params: &[],
            num_params: 0,
            is_unsafe: false,
        };
        let lam_tree = ab.lam(nat_c, tree_c);
        // Bare Lam at constructor field top-level MUST be rejected
        let bare_err = check_arg_positivity(&ab.arena, &mut oracle, lam_tree, &tree_ctx, tree_mk, 0)
            .expect_err("bare Lam cannot be a constructor field");
        assert!(matches!(bare_err, PositivityError::NonPositiveOccurrence { .. }));

        // Nested external `DMap Nat (fun _ : Nat => Tree)` MUST pass
        let dmap_nat = ab.app(dmap_c, nat_c);
        let dmap_good = ab.app(dmap_nat, lam_tree);
        let good_out =
            check_arg_positivity(&ab.arena, &mut oracle, dmap_good, &tree_ctx, tree_mk, 0)
                .expect("DMap Nat (fun _ => Tree) must be accepted");
        assert!(matches!(
            good_out,
            PositivityOutcome::NestedRecursive { outer_ind, .. } if outer_ind == dmap_n
        ));

        // Dependent lambda whose domain mentions `Tree`: `DepBox Tree (fun (_ : Tree) => Nat)` MUST pass
        let dep_box_c = ab.cnst(dep_box_n, &[]);
        let lam_dom_tree = ab.lam(tree_c, nat_c);
        let dep_tree = ab.app(dep_box_c, tree_c);
        let dep_good = ab.app(dep_tree, lam_dom_tree);
        let dep_out =
            check_arg_positivity(&ab.arena, &mut oracle, dep_good, &tree_ctx, tree_mk, 0)
                .expect("DepBox Tree (fun _ : Tree => Nat) must be accepted");
        assert!(matches!(
            dep_out,
            PositivityOutcome::NestedRecursive { outer_ind, .. } if outer_ind == dep_box_n
        ));

        // Negative occurrence inside lambda body: `DMap Nat (fun _ => (Tree → Nat))` MUST reject
        let tree_to_nat = ab.forall(tree_c, nat_c);
        let lam_neg_tree = ab.lam(nat_c, tree_to_nat);
        let dmap_bad = ab.app(dmap_nat, lam_neg_tree);
        let bad_err = check_arg_positivity(&ab.arena, &mut oracle, dmap_bad, &tree_ctx, tree_mk, 0)
            .expect_err("DMap Nat (fun _ => Tree -> Nat) must reject");
        assert!(matches!(bad_err, PositivityError::NegativeOccurrence { .. }));
    }

    #[test]
    fn find_matching_nested_entry_restores_aux_names_before_defeq() {
        let mut ab = ArenaBuilder::new();
        let l0 = LevelId::ZERO;
        let l1 = ab.succ(l0);
        let sort1 = ab.sort(l1);
        let box_n = ab.name(&["Box"]);
        let box_mk = ab.name(&["Box", "mk"]);
        let list_n = ab.name(&["List"]);
        let list_nil = ab.name(&["List", "nil"]);
        let tree_n = ab.name(&["Tree"]);
        let tree_mk = ab.name(&["Tree", "mk"]);

        let box_ty = ab.forall(sort1, sort1);
        let list_ty = ab.forall(sort1, sort1);
        let box_c = ab.cnst(box_n, &[]);
        let b0 = ab.bvar(0);
        let b1 = ab.bvar(1);
        let box_b1 = ab.app(box_c, b1);
        let box_mk_body = ab.forall(b0, box_b1);
        let box_mk_ty = ab.forall(sort1, box_mk_body);
        ab.arena.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::new([]),
                ty: box_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([box_n]),
                ctors: Box::new([box_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: box_mk,
                level_params: Box::new([]),
                ty: box_mk_ty,
                indep_ind: box_n,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![],
        );
        let list_c = ab.cnst(list_n, &[]);
        let list_b0 = ab.app(list_c, b0);
        let list_nil_ty = ab.forall(sort1, list_b0);
        ab.arena.push_inductive_block(
            vec![InductiveInfo {
                name: list_n,
                level_params: Box::new([]),
                ty: list_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([list_n]),
                ctors: Box::new([list_nil]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: list_nil,
                level_params: Box::new([]),
                ty: list_nil_ty,
                indep_ind: list_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![],
        );

        let tree_c = ab.cnst(tree_n, &[]);
        let box_tree = ab.app(box_c, tree_c);
        let list_tree = ab.app(list_c, tree_c);

        let mut env = KernelEnv::new(&ab.arena);
        env.registered.insert(box_n, DeclId(0));
        env.registered.insert(list_n, DeclId(2));
        let mut tc = TcState::new(&ab.arena);
        tc.temp_inds.insert(
            tree_n,
            InductiveInfo {
                name: tree_n,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([tree_n]),
                ctors: Box::new([tree_mk]),
                num_nested: 1,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            },
        );

        let aux_0 = NameId(AUX_IND_NAME_BIT);
        let aux_0_c = tc.pool.mk_const(aux_0, &[]);
        let aux_1 = NameId(AUX_IND_NAME_BIT | 1);
        let mut nested_entries = vec![
            NestedEntry {
                aux_ind_name: aux_0,
                outer_ind: box_n,
                inst_levels: Box::new([]),
                shifted_params: Box::new([tree_c]),
                orig_ctor_names: Box::new([box_mk]),
                aux_ctor_names: Box::new([NameId(AUX_CTOR_NAME_BIT)]),
                num_indices: 0,
                index_domains_bvar: vec![],
                aux_ctors: vec![],
                aux_ctor_analyses: vec![],
            },
            NestedEntry {
                aux_ind_name: aux_1,
                outer_ind: list_n,
                inst_levels: Box::new([]),
                shifted_params: Box::new([aux_0_c]),
                orig_ctor_names: Box::new([list_nil]),
                aux_ctor_names: Box::new([NameId(AUX_CTOR_NAME_BIT | 1)]),
                num_indices: 0,
                index_domains_bvar: vec![],
                aux_ctors: vec![],
                aux_ctor_analyses: vec![],
            },
        ];
        let mut aux_ctor_seq = 2;

        // Different param (`List Tree` vs restored `Box Tree`) must NOT panic in `format_name(AUX_0)`!
        let idx_diff = find_or_push_nested(
            &env,
            &mut tc,
            &mut nested_entries,
            &mut aux_ctor_seq,
            &[],
            0,
            false,
            list_n,
            &[],
            &[list_tree],
            0,
            tree_mk,
        )
        .expect("find_or_push_nested with AUX_0 in existing entry must not panic");
        assert_eq!(idx_diff, 2);

        // Equivalent param (`Box Tree` vs `AUX_0` restored to `Box Tree`) deduplicates cleanly to index 1!
        let idx_same = find_or_push_nested(
            &env,
            &mut tc,
            &mut nested_entries,
            &mut aux_ctor_seq,
            &[],
            0,
            false,
            list_n,
            &[],
            &[box_tree],
            0,
            tree_mk,
        )
        .expect("find_or_push_nested deduplicating against AUX_0 must succeed");
        assert_eq!(idx_same, 1);
    }

    #[test]
    fn has_loose_bvar_in_prunes_via_loose_bvar_range_and_handles_saturation() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let b2 = arena.intern_bvar(2);
        let b_sat = arena.intern_bvar(u32::from(u16::MAX) + 5);
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

        // Closed term `fun x : Prop => x` has loose_bvar_range == 0.
        let closed = arena.intern_lam(nx, prop, b0, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(closed), 0);
        assert!(!has_loose_bvar(&arena, closed, 0));
        assert!(all_loose_bvars_in_param_range_in(&arena, closed, 1, 2));

        // `fun x : Prop => #2` has loose_bvar_range == 2 (free #1 only).
        let free1 = arena.intern_lam(nx, prop, b2, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(free1), 2);
        assert!(!has_loose_bvar(&arena, free1, 0));
        assert!(has_loose_bvar(&arena, free1, 1));
        assert!(!has_loose_bvar(&arena, free1, 2));
        assert!(all_loose_bvars_in_param_range_in(&arena, free1, 1, 2));
        assert!(!all_loose_bvars_in_param_range_in(&arena, free1, 2, 3));

        // Saturated `u16::MAX` must NOT falsely prune high BVar indices!
        let sat_lam = arena.intern_lam(nx, prop, b_sat, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(sat_lam), u16::MAX);
        assert!(has_loose_bvar(&arena, sat_lam, u32::from(u16::MAX) + 4));
        assert!(!has_loose_bvar(&arena, sat_lam, u32::from(u16::MAX) + 3));
    }

    #[test]
    fn issue241_deep_nested_inductive_positivity_uses_heap_stack_not_os_stack() {
        let mut arena = GlobalArena::new();
        let n_wrap = arena.intern_name_str(NameId::ANONYMOUS, "Wrap");
        let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let n_mk = arena.intern_name_str(n_t, "mk");

        let e_wrap = arena.intern_const(n_wrap, &[]);
        let e_t = arena.intern_const(n_t, &[]);
        // Build 1200-deep `Wrap (Wrap (... (Wrap T)...))`.
        let mut deep = e_t;
        for _ in 0..1200 {
            deep = arena.intern_app(e_wrap, deep);
        }

        let mut oracle = SyntacticOracle::default();
        oracle.externals.insert(
            n_wrap,
            ExternalInductiveView {
                name: n_wrap,
                level_params: Box::new([]),
                num_params: 1,
                num_indices: 0,
                is_unsafe: false,
                positive_params: Some(Box::new([true])),
            },
        );
        let mut num_indices_by_ind = FxHashMap::default();
        num_indices_by_ind.insert(n_t, 0);

        let handle = std::thread::Builder::new()
            .name("issue241-nested-pos".into())
            .stack_size(256 * 1024)
            .spawn(move || {
                let all_inds = [n_t];
                let ctx = InductiveCheckCtx {
                    all_inds: &all_inds,
                    num_indices_by_ind: &num_indices_by_ind,
                    level_params: &[],
                    num_params: 0,
                    is_unsafe: false,
                };
                check_arg_positivity(&arena, &mut oracle, deep, &ctx, n_mk, 0)
            })
            .expect("spawn constrained-stack thread");

        let outcome = handle
            .join()
            .expect("deep nested inductive positivity must not overflow 256 KiB OS stack")
            .expect("1200-deep Wrap (... T) is strictly positive");
        assert!(matches!(
            outcome,
            PositivityOutcome::NestedRecursive { outer_ind, .. } if outer_ind == n_wrap
        ));
    }
}

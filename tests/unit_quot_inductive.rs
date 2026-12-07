//! Issue #14: boundary tests for `kernel::quot` and `kernel::inductive`, through the public API only.
use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::inductive::*;
use fast_lean_kernel::kernel::quot::*;
use fast_lean_kernel::types::*;
use rustc_hash::FxHashMap;
use std::cell::RefCell;

/// Term builder over the public arena API; `#n` in comments is a de Bruijn index. The `RefCell` only exists so that
/// nested `b.app(b.cnst(..), ..)` calls compile; build terms first, only then pass `&b.0.borrow()` to the kernel.
struct B(RefCell<GlobalArena>);
/// Canonical names / universe params of the Quotient suite; `qc` / `mkc` are the constants `Quot.{u}` / `Quot.mk.{u}`.
#[derive(Clone, Copy)]
struct Q { eq: NameId, q: NameId, mk: NameId, lift: NameId, ind: NameId, u: NameId, v: NameId, lu: LevelId, lv: LevelId }
type Forge = fn(&B, &Q) -> ExprId; // a forged signature of `QuotKind`
impl B {
    fn new() -> Self { Self(RefCell::new(GlobalArena::new())) }
    fn name(&self, path: &[&str]) -> NameId { path.iter().fold(NameId::ANONYMOUS, |p, s| self.0.borrow_mut().intern_name_str(p, s)) }
    fn level(&self, n: LevelNode) -> LevelId { self.0.borrow_mut().intern_level(n) }
    fn bv(&self, i: u32) -> ExprId { self.0.borrow_mut().intern_bvar(i) }
    fn sort(&self, l: LevelId) -> ExprId { self.0.borrow_mut().intern_sort(l) }
    /// `Sort 0` (`Prop`).
    fn s0(&self) -> ExprId { self.sort(LevelId::ZERO) }
    fn cnst(&self, n: NameId, ls: &[LevelId]) -> ExprId { self.0.borrow_mut().intern_const(n, ls) }
    fn mdata(&self, e: ExprId) -> ExprId { self.0.borrow_mut().intern_mdata(e) }
    /// `f a b ..` (left-nested `App`).
    fn app(&self, f: ExprId, args: &[ExprId]) -> ExprId { args.iter().fold(f, |f, &x| self.0.borrow_mut().intern_app(f, x)) }
    /// `∀ (doms...), body` (domains live in the context outside the whole `∀`); `lam` is the matching `fun`.
    fn pi(&self, doms: &[ExprId], body: ExprId) -> ExprId { doms.iter().rev().fold(body, |y, &d| self.0.borrow_mut().intern_forall(NameId::ANONYMOUS, d, y, BinderInfo::Default)) }
    fn lam(&self, d: ExprId, body: ExprId) -> ExprId { self.0.borrow_mut().intern_lam(NameId::ANONYMOUS, d, body, BinderInfo::Default) }
    /// `∀ (_ : #0) (_ : #1), body`: the relation binder shared by all four Quotient primitives.
    fn rel(&self, body: ExprId) -> ExprId { self.pi(&[self.bv(0), self.bv(1)], body) }
    fn quot(&self) -> Q {
        let (u, v) = (self.name(&["u"]), self.name(&["v"]));
        Q { eq: self.name(&["Eq"]), q: self.name(&["Quot"]), mk: self.name(&["Quot", "mk"]), lift: self.name(&["Quot", "lift"]), ind: self.name(&["Quot", "ind"]), lu: self.level(LevelNode::Param(u)), lv: self.level(LevelNode::Param(v)), u, v }
    }
    /// Signature pieces (exact shapes: doc on `check_quot_signature`); each leaves free exactly what a forgery replaces.
    /// `Quot.{u} : ∀ (α : Sort u) (r : rel), result`.
    fn quot_t(&self, q: &Q, rel: ExprId, result: ExprId) -> ExprId { self.pi(&[self.sort(q.lu), rel], result) }
    /// `Quot.lift.{u, v} : ∀ (α) (r : α → α → Prop) (β : Sort v) (f : ∀ (_ : #2), #1) (h : ∀ (a : #3) (b : #4) (_ : (#4 #1) #0), eq #4 (#3 #2) (#3 #1)) (q : Quot.{u} #4 #3), #3`.
    fn lift_sig(&self, q: &Q, eq: ExprId) -> ExprId {
        let (fa, fb) = (self.app(self.bv(3), &[self.bv(2)]), self.app(self.bv(3), &[self.bv(1)]));
        let h = self.pi(&[self.bv(3), self.bv(4), self.app(self.bv(4), &[self.bv(1), self.bv(0)])], self.app(eq, &[self.bv(4), fa, fb]));
        self.pi(&[self.sort(q.lu), self.rel(self.s0()), self.sort(q.lv), self.pi(&[self.bv(2)], self.bv(1)), h, self.app(q.qc(self), &[self.bv(4), self.bv(3)])], self.bv(3))
    }
    /// `Quot.ind.{u} : ∀ (α) (r) (β : ∀ (_ : Quot.{u} #1 #0), beta) (mk : ∀ (a : #2), #1 (mkc #3 #2 #0)) (q : Quot.{u} #3 #2), #2 #0`.
    fn ind_sig(&self, q: &Q, beta: ExprId, mkc: ExprId) -> ExprId {
        let (be, mk) = (self.pi(&[self.app(q.qc(self), &[self.bv(1), self.bv(0)])], beta), self.pi(&[self.bv(2)], self.app(self.bv(1), &[self.app(mkc, &[self.bv(3), self.bv(2), self.bv(0)])])));
        self.pi(&[self.sort(q.lu), self.rel(self.s0()), be, mk, self.app(q.qc(self), &[self.bv(3), self.bv(2)])], self.app(self.bv(2), &[self.bv(0)]))
    }
    /// The legal signature of `kind`.
    fn quot_sig(&self, q: &Q, kind: QuotKind) -> ExprId {
        match kind {
            QuotKind::Type => self.quot_t(q, self.rel(self.s0()), self.sort(q.lu)),
            QuotKind::Ctor => self.quot_t(q, self.rel(self.s0()), self.pi(&[self.bv(1)], self.app(q.qc(self), &[self.bv(2), self.bv(1)]))),
            QuotKind::Lift => self.lift_sig(q, self.cnst(q.eq, &[q.lv])),
            QuotKind::Ind => self.ind_sig(q, self.s0(), q.mkc(self)),
        }
    }
}
impl Q {
    fn qc(self, b: &B) -> ExprId { b.cnst(self.q, &[self.lu]) }
    fn mkc(self, b: &B) -> ExprId { b.cnst(self.mk, &[self.lu]) }
    /// Declaration name and legal universe params of `kind` (`expected_level_param_count`).
    fn decl(self, kind: QuotKind) -> (NameId, Vec<NameId>) {
        let n = match kind { QuotKind::Type => self.q, QuotKind::Ctor => self.mk, QuotKind::Lift => self.lift, QuotKind::Ind => self.ind };
        (n, [self.u, self.v][..expected_level_param_count(kind)].to_vec())
    }
}
/// Fixture builders: no params, no universe params, all flags off; `ty` is the declared type.
fn ind(ty: ExprId, name: NameId, all: &[NameId], ctors: &[NameId]) -> InductiveInfo {
    InductiveInfo { name, level_params: Box::new([]), ty, num_params: 0, num_indices: 0, all: all.into(), ctors: ctors.into(), num_nested: 0, is_rec: false, is_unsafe: false, is_reflexive: false }
}
fn ctor(ty: ExprId, name: NameId, indep_ind: NameId, cidx: u32, num_fields: u32) -> ConstructorInfo {
    ConstructorInfo { name, level_params: Box::new([]), ty, indep_ind, cidx, num_params: 0, num_fields, is_unsafe: false }
}
fn rec(ty: ExprId, name: NameId, all: &[NameId]) -> RecursorInfo {
    RecursorInfo { name, level_params: Box::new([]), ty, all: all.into(), num_params: 0, num_indices: 0, num_motives: 1, num_minors: 1, rules: Box::new([]), k: false, is_unsafe: false }
}
/// Positivity-check context of the mutual block `all` (index counts in `idx`) with `np` leading parameters.
fn ctx<'a>(all: &'a [NameId], idx: &'a FxHashMap<NameId, u32>, np: u32) -> InductiveCheckCtx<'a> {
    InductiveCheckCtx { all_inds: all, num_indices_by_ind: idx, level_params: &[], num_params: np, is_unsafe: false }
}
#[test]
fn quot_signatures_and_environment_gates() {
    let b = B::new(); let q = b.quot();
    // All four legal signatures pass.
    for kind in [QuotKind::Type, QuotKind::Ctor, QuotKind::Lift, QuotKind::Ind] {
        let (name, lps) = q.decl(kind); let ty = b.quot_sig(&q, kind);
        check_quot_signature(&b.0.borrow(), name, &lps, ty, kind).expect("legal signature");
    }
    // `Sort (imax u 0)` is still `Prop` (`is_level_zero_strict`; Lean: `imax u 0 = 0`), so this relation is legal too.
    let imax_u_0 = b.sort(b.level(LevelNode::IMax(q.lu, LevelId::ZERO)));
    let ty = b.quot_t(&q, b.rel(imax_u_0), b.sort(q.lu)); check_quot_signature(&b.0.borrow(), q.q, &[q.u], ty, QuotKind::Type).expect("imax u 0 is Prop");
    // Forged signatures (kind, type): each must fail the structural check with `QUOT_BAD_TYPE`.
    let cases: &[(QuotKind, Forge)] = &[
        (QuotKind::Type, |b, q| { let su = b.sort(q.lu); b.quot_t(q, b.rel(su), su) }), // `Type`-valued relation
        (QuotKind::Ctor, |b, q| b.quot_t(q, b.rel(b.s0()), b.pi(&[b.bv(0)], b.app(q.qc(b), &[b.bv(2), b.bv(1)])))), // `a` inhabits `r`, not `α`
        (QuotKind::Lift, |b, q| b.lift_sig(q, b.cnst(q.eq, &[q.lu]))), // `Eq.{u}` instead of `Eq.{v}`
        (QuotKind::Lift, |b, q| b.lift_sig(q, b.cnst(q.mk, &[q.lv]))), // `Quot.mk.{v}` instead of `Eq.{v}`
        (QuotKind::Ind, |b, q| b.ind_sig(q, b.sort(b.level(LevelNode::Succ(LevelId::ZERO))), q.mkc(b))), // motive into `Type 0`
    ];
    for &(kind, forge) in cases {
        let (name, lps) = q.decl(kind); let ty = forge(&b, &q);
        let err = check_quot_signature(&b.0.borrow(), name, &lps, ty, kind).expect_err("forged signature");
        assert_eq!(err.code, "QUOT_BAD_TYPE", "{kind:?}");
    }
    // (environment, kind, expected code): `Quot.lift` needs `Eq` AND `Quot`, `Quot.ind` needs `Quot` AND `Quot.mk`;
    // re-declaring a registered primitive is `QUOT_DUPLICATE`, which is checked before everything else.
    for (before, kind, code) in [
        (QuotEnvState { eq_name: Some(q.eq), ..Default::default() }, QuotKind::Lift, "QUOT_MISSING_PREREQ"),
        (QuotEnvState { quot_type: Some(q.q), ..Default::default() }, QuotKind::Lift, "QUOT_MISSING_PREREQ"),
        (QuotEnvState { quot_type: Some(q.q), ..Default::default() }, QuotKind::Ind, "QUOT_MISSING_PREREQ"),
        (QuotEnvState { quot_type: Some(q.q), quot_ctor: Some(q.mk), ..Default::default() }, QuotKind::Ctor, "QUOT_DUPLICATE"),
    ] {
        let (mut after, (name, lps)) = (before.clone(), q.decl(kind)); let ty = b.quot_sig(&q, kind);
        let err = validate_quot_decl(&b.0.borrow(), name, &lps, ty, kind, &mut after).expect_err("rejected declaration");
        assert_eq!((err.code, after == before), (code, true), "{kind:?}: a rejected declaration must not register");
    }
    // Universe arity: `Quot.{u, u}` never reaches the duplicate-parameter check because the arity check fires first.
    let ty = b.quot_sig(&q, QuotKind::Type); for (kind, lps) in [(QuotKind::Ctor, &[] as &[NameId]), (QuotKind::Lift, &[q.u]), (QuotKind::Ind, &[q.u, q.v]), (QuotKind::Type, &[q.u, q.u])] {
        let err = check_quot_signature(&b.0.borrow(), q.decl(kind).0, lps, ty, kind).expect_err("wrong universe arity"); assert_eq!(err.code, "QUOT_BAD_LEVEL_PARAMS", "{kind:?}");
    }
    let lift = b.quot_sig(&q, QuotKind::Lift); let err = check_quot_signature(&b.0.borrow(), q.lift, &[q.u, q.u], lift, QuotKind::Lift).expect_err("repeated universe parameter"); assert_eq!(err.code, "QUOT_DUP_LEVEL_PARAM"); // right arity, so the duplicate check fires
}

#[test]
fn inductive_block_positivity_elim_matrix_and_strict_alpha_eq() {
    let b = B::new(); let (a, am, ad, d, c, r, u) = (b.name(&["A"]), b.name(&["A", "mk"]), b.name(&["A", "mk2"]), b.name(&["D"]), b.name(&["C"]), b.name(&["R"]), b.name(&["u"]));
    let lu = b.level(LevelNode::Param(u));
    // `C` is an already-declared name; `ty` (any closed type) stands in for every declared type of the block.
    let ty = b.cnst(a, &[]);
    let (i, k, rc) = (|n: NameId, all: &[NameId]| ind(ty, n, all, &[]), |n: NameId, p: NameId| ctor(ty, n, p, 0, 0), |n: NameId, all: &[NameId]| rec(ty, n, all));
    macro_rules! rejects { ($types:expr, $ctors:expr, $recs:expr, $($pat:tt)*) => {{
        let block = InductiveBlockRef { types: &$types, ctors: &$ctors, recs: &$recs };
        let err = validate_inductive_block_structure(&b.0.borrow(), &block, |n| n == c).expect_err("block must be rejected");
        assert!(matches!(err, $($pat)*), "{err:?}");
    }}}
    // `validate_inductive_block_structure`: boundaries beyond the in-crate tests (which pin down forged/split `all`,
    // orphan ctor/rec and ctor-name collisions); `all` must equal the block's type list, in order.
    rejects!([i(a, &[d, a]), i(d, &[a, d])], [], [], PositivityError::ForgedOrMismatchedAll { decl, .. } if decl == a); // permuted `all`
    rejects!([i(a, &[a, d]), i(d, &[a, d])], [], [rc(r, &[d, a])], PositivityError::ForgedOrMismatchedAll { decl, .. } if decl == r); // permuted recursor `all`
    rejects!([], [], [], PositivityError::EmptyInductiveBlock);
    rejects!([i(a, &[a])], [], [rc(c, &[a])], PositivityError::NameAlreadyDeclared(n) if n == c); // rec name already declared
    rejects!([i(a, &[a, a]), i(a, &[a, a])], [], [], PositivityError::DuplicateName(n) if n == a); // two types sharing a name
    rejects!([i(a, &[a, d]), InductiveInfo { level_params: Box::new([u]), ..i(d, &[a, d]) }], [], [], PositivityError::LevelParamsMismatch { decl } if decl == d);
    rejects!([i(a, &[a])], [k(am, a)], [], PositivityError::CtorListMismatch { ind } if ind == a); // ctor not listed by its type
    rejects!([i(a, &[a])], [k(am, a), k(ad, a)], [], PositivityError::CtorIndexMismatch { ctor, expected: 1, actual: 0 } if ctor == ad); // repeated `cidx`
    rejects!([i(a, &[a])], [], [RecursorInfo { ty: b.sort(lu), ..rc(r, &[a]) }], PositivityError::UndeclaredLevelParam { decl, param } if decl == r && param == u);
    // `check_ctor_positivity` on whole constructors (in-crate tests pin down `051..061` and the `num_fields = 0` lie).
    let (n, z, s, t, tn, bad, bm, x, xm) = (b.name(&["Nat"]), b.name(&["Nat", "zero"]), b.name(&["Nat", "succ"]), b.name(&["Tree"]), b.name(&["Tree", "node"]), b.name(&["Bad"]), b.name(&["Bad", "mk"]), b.name(&["Idx"]), b.name(&["Idx", "mk"]));
    let (cn, ct, cb, cx) = (b.cnst(n, &[]), b.cnst(t, &[]), b.cnst(bad, &[]), b.cnst(x, &[]));
    let none: FxHashMap<NameId, u32> = FxHashMap::default();
    macro_rules! check { ($np:expr, $all:expr, $idx:expr, $ctor:expr, $($pat:tt)*) => {{
        let (ctor, all, idx) = ($ctor, $all, $idx);
        let result = check_ctor_positivity(&b.0.borrow(), &mut SyntacticOracle::default(), &ctor, &ctx(&all, &idx, $np));
        assert!(matches!(&result, $($pat)*), "{result:?}");
    }}}
    check!(0, [n], none.clone(), ctor(cn, z, n, 0, 0), Ok(a) if !a.is_rec); // `Nat.zero : Nat`
    check!(0, [n], none.clone(), ctor(b.pi(&[b.mdata(cn)], cn), s, n, 0, 1), Ok(a) if a.is_rec && !a.is_reflexive && matches!(&a.fields[0].outcome, PositivityOutcome::Recursive { target, reflexive: false } if *target == n)); // `Nat.succ`, field under `MData`
    check!(0, [t], none.clone(), ctor(b.pi(&[b.pi(&[cn], ct)], ct), tn, t, 0, 1), Ok(a) if a.is_reflexive); // `Tree.node : (Nat → Tree) → Tree`
    check!(0, [bad], none.clone(), ctor(b.pi(&[b.pi(&[cb], b.s0())], cb), bm, bad, 0, 1), Err(PositivityError::NegativeOccurrence { .. })); // `(Bad → Prop) → Bad`
    check!(0, [n], none.clone(), ctor(b.pi(&[cn], cn), s, n, 0, 2), Err(PositivityError::CtorFieldCountMismatch { expected: 1, actual: 2, .. })); // over-reported `num_fields`
    check!(0, [x], FxHashMap::from_iter([(x, 1u32)]), ctor(b.pi(&[b.s0()], b.app(cx, &[b.app(cx, &[b.bv(0)])])), xm, x, 0, 1), Err(PositivityError::InductiveInIndex { .. })); // result `Idx (Idx p)`
    check!(1, [n], none, ctor(cn, z, n, 0, 0), Err(PositivityError::CtorTooFewParams { expected: 1, actual: 0, .. })); // parameter binder missing
    // (sort of the inductive, types in block, nesting depth, ctors, may eliminate into `Sort u`, K-like). One ctor per
    // comma-separated group; field letters: `p` = `Prop` field, `i` = data field used as a bare index, `d` = other data field, `.` = none.
    // `max 0 0` / `imax u 0` are always `Prop`; `max 0 u` / `imax 0 u` may be `Prop`; `max u 1` / `imax u 1` never are (Lean: `max u 1 ≥ 1`).
    let (ul, one) = (b.level(LevelNode::Param(u)), b.level(LevelNode::Succ(LevelId::ZERO)));
    for (level, types, nested, shape, elim, k) in [
        (LevelId::ZERO, 1, 0, "pi", true, false), // `Eq` / `Acc` shape: proof field + data field that is a bare index
        (LevelId::ZERO, 1, 0, "di", false, false), // a data field that is not an index blocks large elimination
        (LevelId::ZERO, 1, 0, "p,i", false, false), // two ctors: never large-eliminable in `Prop`
        (LevelId::ZERO, 1, 0, ".,.", false, false),
        (LevelId::ZERO, 2, 0, "", false, false),
        (LevelId::ZERO, 1, 1, ".", false, false),
        (b.level(LevelNode::IMax(ul, LevelId::ZERO)), 1, 0, ".", true, true),
        (b.level(LevelNode::Max(LevelId::ZERO, ul)), 1, 0, ".,.", false, false),
        (b.level(LevelNode::Max(ul, one)), 1, 0, "d,.", true, false),
    ] {
        let ctors: Vec<CtorElimSummary> = shape.split(',').filter(|_| !shape.is_empty()).map(|c| CtorElimSummary { fields: c.bytes().filter(|&f| f != b'.').map(|f| FieldElimInfo { is_prop: f == b'p', appears_directly_as_index: f == b'i' }).collect() }).collect();
        let nfields: Vec<u32> = ctors.iter().map(|c| c.fields.len() as u32).collect(); let actual = (can_elim_to_type(&b.0.borrow(), level, types, nested, &ctors), compute_is_k(&b.0.borrow(), level, types, nested, &nfields));
        assert_eq!(actual, (elim, k), "level {level:?}, ctors {shape:?}");
    }
    // `expr_strict_alpha_eq` is purely structural (in-crate tests cover a bare `MData` wrapper and an unwrapped poisoned RHS).
    let (f, id, mk, tt) = (b.name(&["f"]), b.name(&["id"]), b.name(&["Box", "mk"]), b.name(&["Bool", "true"]));
    let poison = b.lam(b.s0(), b.mdata(b.app(b.cnst(id, &[LevelId::ZERO]), &[b.app(b.cnst(mk, &[]), &[b.cnst(tt, &[])])])));
    for (x, y, eq) in [
        (b.pi(&[b.mdata(b.s0())], b.mdata(b.bv(0))), b.pi(&[b.s0()], b.bv(0)), true), // `MData` is transparent under binders
        (b.pi(&[b.s0()], b.bv(0)), b.pi(&[b.s0()], b.bv(1)), false), // other de Bruijn index
        (b.pi(&[b.s0()], b.bv(0)), b.lam(b.s0(), b.bv(0)), false), // `∀` is not `fun`
        (b.cnst(f, &[ul]), b.cnst(f, &[one]), false), // universe level of the constant differs
        (b.sort(b.level(LevelNode::Max(ul, one))), b.sort(b.level(LevelNode::Max(one, ul))), false), // levels are compared structurally only
        (b.sort(b.level(LevelNode::IMax(ul, LevelId::ZERO))), b.s0(), false), // `imax u 0` is not the atom `0`
        (poison, b.lam(b.s0(), b.bv(0)), false), // proof-irrelevance poisoning hidden under `MData`
        (b.bv(0), ExprId(u32::MAX), false), // a dangling id is unequal rather than a panic
    ] {
        assert_eq!(expr_strict_alpha_eq(&b.0.borrow(), x, y), eq, "{x:?} vs {y:?}");
    }
}

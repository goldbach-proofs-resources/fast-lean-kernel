//! Parallel DAG Kernel Integration & Soundness Tests (M3 Demo 2.0).
//!
//! Covers:
//! 1. 1 vs 4 vs 8 thread equivalence on rich valid arenas (inductives, nested inductives,
//!    `outParam`, `Eq`, `Quot` + `Quot.lift` reduction, `Nat` + `LitNat`, `Bool` + `Nat.beq`,
//!    `String` + `LitStr`, wide parallel theorem fan-out).
//! 2. Adversarial soundness under 1, 4, and 8 threads: self-reference (`014_selfProof`-style),
//!    forward reference under concurrent race, duplicate declaration names, `unsafe`/`partial`
//!    in `StrictArena`, `Lean.trustCompiler` / `ofReduceBool` / `ofReduceNat` (`Declined`),
//!    ill-typed / non-Prop theorems, `Quot` before `Eq` under concurrent race, orphan inductives.
//! 3. `CheckPolicy::OleanLibrary` semantics: `Partial` typechecked & opaque (never unfolded),
//!    `Unsafe` skipped & invisible to safe decls, `trust_axioms` counted & typechecked,
//!    bad safe theorems still `Rejected`.

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::decl::{
    check_arena, check_arena_parallel, check_arena_with_config, CheckConfig,
};
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
    LevelId, LevelNode, NameId, QuotKind, RecursorInfo, RecursorRule, ReducibilityHints,
};

struct Builder {
    arena: GlobalArena,
}

impl Builder {
    fn new() -> Self {
        Self {
            arena: GlobalArena::new(),
        }
    }

    fn name(&mut self, path: &[&str]) -> NameId {
        let mut cur = NameId::ANONYMOUS;
        for &seg in path {
            cur = self.arena.intern_name_str(cur, seg);
        }
        cur
    }

    fn l_param(&mut self, n: NameId) -> LevelId {
        self.arena.intern_level(LevelNode::Param(n))
    }

    fn l_succ(&mut self, l: LevelId) -> LevelId {
        self.arena.intern_level(LevelNode::Succ(l))
    }

    fn sort(&mut self, l: LevelId) -> ExprId {
        self.arena.intern_sort(l)
    }

    fn prop(&mut self) -> ExprId {
        self.sort(LevelId::ZERO)
    }

    fn type0(&mut self) -> ExprId {
        let l1 = self.l_succ(LevelId::ZERO);
        self.sort(l1)
    }

    fn bvar(&mut self, idx: u32) -> ExprId {
        self.arena.intern_bvar(idx)
    }

    fn cnst(&mut self, n: NameId, ls: &[LevelId]) -> ExprId {
        self.arena.intern_const(n, ls)
    }

    fn app(&mut self, f: ExprId, args: &[ExprId]) -> ExprId {
        let mut cur = f;
        for &a in args {
            cur = self.arena.intern_app(cur, a);
        }
        cur
    }

    fn pi(&mut self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = self
                .arena
                .intern_forall(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    fn lam(&mut self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = self
                .arena
                .intern_lam(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    fn add_false(&mut self) -> NameId {
        let false_n = self.name(&["False"]);
        let false_rec = self.name(&["False", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let prop = self.prop();
        let fc = self.cnst(false_n, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let mot = self.pi(&[fc], sort_u);
        let ret = self.app(b1, &[b0]);
        let rec_ty = self.pi(&[mot, fc], ret);
        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: false_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([false_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: false_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([false_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        false_n
    }

    fn add_true(&mut self) -> (NameId, NameId) {
        let true_n = self.name(&["True"]);
        let intro_n = self.name(&["True", "intro"]);
        let rec_n = self.name(&["True", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let prop = self.prop();
        let tc = self.cnst(true_n, &[]);
        let ic = self.cnst(intro_n, &[]);
        let b0 = self.bvar(0);
        let b2 = self.bvar(2);
        let mot_ty = self.pi(&[tc], sort_u);
        let minor_ty = self.app(b0, &[ic]);
        let ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[mot_ty, minor_ty, tc], ret);
        let rhs = self.lam(&[mot_ty, minor_ty], b0);
        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: true_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([true_n]),
                ctors: Box::new([intro_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: intro_n,
                level_params: Box::new([]),
                ty: tc,
                indep_ind: true_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([true_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: intro_n,
                    nfields: 0,
                    rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        (true_n, intro_n)
    }

    fn add_eq(&mut self) -> (NameId, NameId) {
        let eq_n = self.name(&["Eq"]);
        let refl_n = self.name(&["Eq", "refl"]);
        let rec_n = self.name(&["Eq", "rec"]);
        let u = self.name(&["u"]);
        let u1 = self.name(&["u_1"]);
        let lu = self.l_param(u);
        let lu1 = self.l_param(u1);
        let sort_u = self.sort(lu);
        let sort_u1 = self.sort(lu1);
        let prop = self.prop();
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let b5 = self.bvar(5);

        let eq_u = self.cnst(eq_n, &[lu]);
        let refl_u = self.cnst(refl_n, &[lu]);

        // Eq.{u} : ∀ (α : Sort u) (a : #0) (b : #1), Prop
        let eq_ty = self.pi(&[sort_u, b0, b1], prop);
        // Eq.refl.{u} : ∀ (α : Sort u) (a : #0), Eq.{u} #1 #0 #0
        let refl_ret = self.app(eq_u, &[b1, b0, b0]);
        let refl_ty = self.pi(&[sort_u, b0], refl_ret);

        // Eq.rec.{u_1, u} :
        //   ∀ (α : Sort u) (a : #0)
        //     (motive : ∀ (b : #1) (_ : Eq.{u} #2 #1 #0), Sort u_1)
        //     (minor : #0 #1 (Eq.refl.{u} #2 #1))
        //     (b : #3) (t : Eq.{u} #4 #3 #0),
        //     #3 #1 #0
        let eq_in_mot = self.app(eq_u, &[b2, b1, b0]);
        let mot_ty = self.pi(&[b1, eq_in_mot], sort_u1);
        let refl_in_minor = self.app(refl_u, &[b2, b1]);
        let minor_ty = self.app(b0, &[b1, refl_in_minor]);
        let eq_major = self.app(eq_u, &[b4, b3, b0]);
        let rec_ret = self.app(b3, &[b1, b0]);
        let rec_ty = self.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], rec_ret);
        let _ = b5;
        let rhs = self.lam(&[sort_u, b0, mot_ty, minor_ty], b0);

        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: eq_n,
                level_params: Box::new([u]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([eq_n]),
                ctors: Box::new([refl_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: refl_n,
                level_params: Box::new([u]),
                ty: refl_ty,
                indep_ind: eq_n,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u1, u]),
                ty: rec_ty,
                all: Box::new([eq_n]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: refl_n,
                    nfields: 0,
                    rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        (eq_n, refl_n)
    }

    fn add_quot_suite(&mut self, eq_n: NameId) -> (NameId, NameId, NameId, NameId) {
        let q_n = self.name(&["Quot"]);
        let mk_n = self.name(&["Quot", "mk"]);
        let lift_n = self.name(&["Quot", "lift"]);
        let ind_n = self.name(&["Quot", "ind"]);
        let u = self.name(&["u"]);
        let v = self.name(&["v"]);
        let lu = self.l_param(u);
        let lv = self.l_param(v);
        let sort_u = self.sort(lu);
        let sort_v = self.sort(lv);
        let prop = self.prop();
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);

        let rel = self.pi(&[b0, b1], prop);
        let qc = self.cnst(q_n, &[lu]);
        let mkc = self.cnst(mk_n, &[lu]);
        let eqv = self.cnst(eq_n, &[lv]);

        // Quot
        let q_ty = self.pi(&[sort_u, rel], sort_u);
        self.arena.push_decl(Decl::Quot {
            name: q_n,
            level_params: Box::new([u]),
            ty: q_ty,
            kind: QuotKind::Type,
        });

        // Quot.mk
        let q_2_1 = self.app(qc, &[b2, b1]);
        let mk_ty = self.pi(&[sort_u, rel, b1], q_2_1);
        self.arena.push_decl(Decl::Quot {
            name: mk_n,
            level_params: Box::new([u]),
            ty: mk_ty,
            kind: QuotKind::Ctor,
        });

        // Quot.lift
        let f_ty = self.pi(&[b2], b1);
        let r_ab = self.app(b4, &[b1, b0]);
        let fa = self.app(b3, &[b2]);
        let fb = self.app(b3, &[b1]);
        let eq_fafb = self.app(eqv, &[b4, fa, fb]);
        let h_ty = self.pi(&[b3, b4, r_ab], eq_fafb);
        let q_4_3 = self.app(qc, &[b4, b3]);
        let lift_ty = self.pi(&[sort_u, rel, sort_v, f_ty, h_ty, q_4_3], b3);
        self.arena.push_decl(Decl::Quot {
            name: lift_n,
            level_params: Box::new([u, v]),
            ty: lift_ty,
            kind: QuotKind::Lift,
        });

        // Quot.ind
        let q_1_0 = self.app(qc, &[b1, b0]);
        let beta_ty = self.pi(&[q_1_0], prop);
        let qmk_320 = self.app(mkc, &[b3, b2, b0]);
        let beta_qmk = self.app(b1, &[qmk_320]);
        let ind_mk_ty = self.pi(&[b2], beta_qmk);
        let q_3_2 = self.app(qc, &[b3, b2]);
        let ind_ret = self.app(b2, &[b0]);
        let ind_ty = self.pi(&[sort_u, rel, beta_ty, ind_mk_ty, q_3_2], ind_ret);
        self.arena.push_decl(Decl::Quot {
            name: ind_n,
            level_params: Box::new([u]),
            ty: ind_ty,
            kind: QuotKind::Ind,
        });

        (q_n, mk_n, lift_n, ind_n)
    }

    fn add_bool(&mut self) -> (NameId, NameId, NameId) {
        let bool_n = self.name(&["Bool"]);
        let false_n = self.name(&["Bool", "false"]);
        let true_n = self.name(&["Bool", "true"]);
        let rec_n = self.name(&["Bool", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let type0 = self.type0();
        let bc = self.cnst(bool_n, &[]);
        let fc = self.cnst(false_n, &[]);
        let tc = self.cnst(true_n, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b3 = self.bvar(3);

        let mot = self.pi(&[bc], sort_u);
        let m_false = self.app(b0, &[fc]);
        let m_true = self.app(b1, &[tc]);
        let ret = self.app(b3, &[b0]);
        let rec_ty = self.pi(&[mot, m_false, m_true, bc], ret);
        let rhs_false = self.lam(&[mot, m_false, m_true], b1);
        let rhs_true = self.lam(&[mot, m_false, m_true], b0);

        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: bool_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bool_n]),
                ctors: Box::new([false_n, true_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: false_n,
                    level_params: Box::new([]),
                    ty: bc,
                    indep_ind: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: true_n,
                    level_params: Box::new([]),
                    ty: bc,
                    indep_ind: bool_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([bool_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: false_n,
                        nfields: 0,
                        rhs: rhs_false,
                    },
                    RecursorRule {
                        ctor: true_n,
                        nfields: 0,
                        rhs: rhs_true,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        (bool_n, false_n, true_n)
    }

    fn add_nat(&mut self) -> (NameId, NameId, NameId, NameId) {
        let nat_n = self.name(&["Nat"]);
        let zero_n = self.name(&["Nat", "zero"]);
        let succ_n = self.name(&["Nat", "succ"]);
        let rec_n = self.name(&["Nat", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let type0 = self.type0();
        let nc = self.cnst(nat_n, &[]);
        let zc = self.cnst(zero_n, &[]);
        let sc = self.cnst(succ_n, &[]);
        let rec_c = self.cnst(rec_n, &[lu]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);

        let succ_ty = self.pi(&[nc], nc);
        let mot = self.pi(&[nc], sort_u);
        let m_zero = self.app(b0, &[zc]);
        let ih_ty = self.app(b2, &[b0]);
        let succ_b1 = self.app(sc, &[b1]);
        let m_succ_ret = self.app(b3, &[succ_b1]);
        let m_succ = self.pi(&[nc, ih_ty], m_succ_ret);
        let rec_ret = self.app(b3, &[b0]);
        let rec_ty = self.pi(&[mot, m_zero, m_succ, nc], rec_ret);

        let rhs_zero = self.lam(&[mot, m_zero, m_succ], b1);
        let rec_call = self.app(rec_c, &[b3, b2, b1, b0]);
        let rhs_succ_body = self.app(b1, &[b0, rec_call]);
        let rhs_succ = self.lam(&[mot, m_zero, m_succ, nc], rhs_succ_body);

        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: nat_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nat_n]),
                ctors: Box::new([zero_n, succ_n]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: zero_n,
                    level_params: Box::new([]),
                    ty: nc,
                    indep_ind: nat_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ_n,
                    level_params: Box::new([]),
                    ty: succ_ty,
                    indep_ind: nat_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([nat_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: zero_n,
                        nfields: 0,
                        rhs: rhs_zero,
                    },
                    RecursorRule {
                        ctor: succ_n,
                        nfields: 1,
                        rhs: rhs_succ,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        (nat_n, zero_n, succ_n, rec_n)
    }

    fn add_out_param(&mut self) -> NameId {
        let out_n = self.name(&["outParam"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let b0 = self.bvar(0);
        let ty = self.pi(&[sort_u], sort_u);
        let val = self.lam(&[sort_u], b0);
        self.arena.push_decl(Decl::Definition {
            name: out_n,
            level_params: Box::new([u]),
            ty,
            val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([out_n]),
        });
        out_n
    }

    /// Polymorphic `Box.{u} (α : Type u) : Type u | mk (val : α) : Box.{u} α` (non-recursive).
    fn add_box_inductive(&mut self) -> (NameId, NameId) {
        let box_n = self.name(&["Box"]);
        let mk_n = self.name(&["Box", "mk"]);
        let rec_n = self.name(&["Box", "rec"]);
        let u = self.name(&["u"]);
        let u1 = self.name(&["u_1"]);
        let lu = self.l_param(u);
        let lu1 = self.l_param(u1);
        let type_u = self.l_succ(lu);
        let sort_type_u = self.sort(type_u);
        let sort_u1 = self.sort(lu1);
        let box_u = self.cnst(box_n, &[lu]);
        let mk_u = self.cnst(mk_n, &[lu]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);

        let ind_ty = self.pi(&[sort_type_u], sort_type_u);
        let box_b1 = self.app(box_u, &[b1]);
        let mk_ty = self.pi(&[sort_type_u, b0], box_b1);

        let box_b0 = self.app(box_u, &[b0]);
        let mot_ty = self.pi(&[box_b0], sort_u1);
        let mk_app = self.app(mk_u, &[b2, b0]);
        let minor_ret = self.app(b1, &[mk_app]);
        let minor_ty = self.pi(&[b1], minor_ret);
        let box_b2 = self.app(box_u, &[b2]);
        let rec_ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[sort_type_u, mot_ty, minor_ty, box_b2], rec_ret);

        let rhs_body = self.app(b1, &[b0]);
        let rhs = self.lam(&[sort_type_u, mot_ty, minor_ty, b2], rhs_body);
        let _ = b3;

        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::new([u]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([box_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([u]),
                ty: mk_ty,
                indep_ind: box_n,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u1, u]),
                ty: rec_ty,
                all: Box::new([box_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: mk_n,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        (box_n, mk_n)
    }

    /// Nested inductive: `Rose : Type 0 | leaf : Nat → Rose | node : Box.{0} Rose → Rose`
    /// Exercises nested expansion, `persist_level`, `get_ind_meta`, `get_external_view`, `get_ctor`.
    fn add_nested_rose(&mut self, nat_n: NameId, box_n: NameId, box_mk: NameId) -> (NameId, NameId, NameId, NameId) {
        let rose_n = self.name(&["Rose"]);
        let leaf_n = self.name(&["Rose", "leaf"]);
        let node_n = self.name(&["Rose", "node"]);
        let rec_n = self.name(&["Rose", "rec"]);
        let u1 = self.name(&["u_1"]);
        let lu1 = self.l_param(u1);
        let sort_u1 = self.sort(lu1);
        let type0 = self.type0();

        let nat_c = self.cnst(nat_n, &[]);
        let rose_c = self.cnst(rose_n, &[]);
        let leaf_c = self.cnst(leaf_n, &[]);
        let node_c = self.cnst(node_n, &[]);
        let box0_c = self.cnst(box_n, &[LevelId::ZERO]);
        let box_mk0_c = self.cnst(box_mk, &[LevelId::ZERO]);
        let box_rose = self.app(box0_c, &[rose_c]);
        let rec_c = self.cnst(rec_n, &[lu1]);
        let rec1_n = self.name(&["Rose", "rec_1"]);
        let rec1_c = self.cnst(rec1_n, &[lu1]);

        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let b5 = self.bvar(5);

        let leaf_ty = self.pi(&[nat_c], rose_c);
        let node_ty = self.pi(&[box_rose], rose_c);

        // Motives:
        //   motive_1 : Rose → Sort u_1        (at depth 0 -> bvar shifts)
        //   motive_2 : Box.{0} Rose → Sort u_1
        // Minors (order: leaf, node, Box.mk):
        //   m_leaf : ∀ (n : Nat), motive_1 (Rose.leaf n)
        //   m_node : ∀ (a : Box.{0} Rose), motive_2 a → motive_1 (Rose.node a)
        //   m_bmk  : ∀ (val : Rose), motive_1 val → motive_2 (Box.mk.{0} Rose val)
        // Major for Rose.rec: (t : Rose) → motive_1 t
        // Major for Rose.rec_1: (t : Box.{0} Rose) → motive_2 t
        let mot1 = self.pi(&[rose_c], sort_u1);
        let mot2 = self.pi(&[box_rose], sort_u1);

        // Under [mot1(#1), mot2(#0)]:
        let leaf_b0 = self.app(leaf_c, &[b0]);
        let m_leaf_ret = self.app(b2, &[leaf_b0]);
        let m_leaf = self.pi(&[nat_c], m_leaf_ret);

        // Under [mot1(#2), mot2(#1), m_leaf(#0)]:
        let m_node_ih = self.app(b2, &[b0]);
        let node_b1 = self.app(node_c, &[b1]);
        let m_node_ret = self.app(b4, &[node_b1]);
        let m_node = self.pi(&[box_rose, m_node_ih], m_node_ret);

        // Under [mot1(#3), mot2(#2), m_leaf(#1), m_node(#0)]:
        let m_bmk_ih = self.app(b4, &[b0]);
        let bmk_b1 = self.app(box_mk0_c, &[rose_c, b1]);
        let m_bmk_ret = self.app(b4, &[bmk_b1]);
        let m_bmk = self.pi(&[rose_c, m_bmk_ih], m_bmk_ret);

        // Rose.rec type: under [mot1(#4), mot2(#3), m_leaf(#2), m_node(#1), m_bmk(#0), t(#0 -> shifts +1)]
        let rec_ret = self.app(b5, &[b0]);
        let rec_ty = self.pi(&[mot1, mot2, m_leaf, m_node, m_bmk, rose_c], rec_ret);

        // Rose.rec rules:
        // leaf: fun mot1 mot2 m_leaf m_node m_bmk n => m_leaf n  (m_leaf is #3, n is #0)
        let rhs_leaf_body = self.app(b3, &[b0]);
        let rhs_leaf = self.lam(&[mot1, mot2, m_leaf, m_node, m_bmk, nat_c], rhs_leaf_body);

        // node: fun mot1 mot2 m_leaf m_node m_bmk a => m_node a (Rose.rec_1 mot1 mot2 m_leaf m_node m_bmk a)
        // vars: mot1=#5, mot2=#4, m_leaf=#3, m_node=#2, m_bmk=#1, a=#0
        let rec1_call = self.app(rec1_c, &[b5, b4, b3, b2, b1, b0]);
        let rhs_node_body = self.app(b2, &[b0, rec1_call]);
        let rhs_node = self.lam(&[mot1, mot2, m_leaf, m_node, m_bmk, box_rose], rhs_node_body);

        // Rose.rec_1 type & rule:
        // under [mot1(#4), mot2(#3), m_leaf(#2), m_node(#1), m_bmk(#0), t:Box Rose(#0)] -> mot2(#4) #0
        let rec1_ret = self.app(b4, &[b0]);
        let rec1_ty = self.pi(&[mot1, mot2, m_leaf, m_node, m_bmk, box_rose], rec1_ret);
        // Box.mk rule: fun mot1 mot2 m_leaf m_node m_bmk val => m_bmk val (Rose.rec mot1 mot2 m_leaf m_node m_bmk val)
        let rec_call = self.app(rec_c, &[b5, b4, b3, b2, b1, b0]);
        let rhs_bmk_body = self.app(b1, &[b0, rec_call]);
        let rhs_bmk = self.lam(&[mot1, mot2, m_leaf, m_node, m_bmk, rose_c], rhs_bmk_body);

        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: rose_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([rose_n]),
                ctors: Box::new([leaf_n, node_n]),
                num_nested: 1,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: leaf_n,
                    level_params: Box::new([]),
                    ty: leaf_ty,
                    indep_ind: rose_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: node_n,
                    level_params: Box::new([]),
                    ty: node_ty,
                    indep_ind: rose_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![
                RecursorInfo {
                    name: rec_n,
                    level_params: Box::new([u1]),
                    ty: rec_ty,
                    all: Box::new([rose_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 3,
                    rules: Box::new([
                        RecursorRule {
                            ctor: leaf_n,
                            nfields: 1,
                            rhs: rhs_leaf,
                        },
                        RecursorRule {
                            ctor: node_n,
                            nfields: 1,
                            rhs: rhs_node,
                        },
                    ]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: rec1_n,
                    level_params: Box::new([u1]),
                    ty: rec1_ty,
                    all: Box::new([rose_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 3,
                    rules: Box::new([RecursorRule {
                        ctor: box_mk,
                        nfields: 1,
                        rhs: rhs_bmk,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );
        (rose_n, leaf_n, node_n, rec_n)
    }

    fn add_string_prereqs(&mut self, nat_n: NameId) -> (NameId, NameId, NameId, NameId, NameId, NameId) {
        let type0 = self.type0();
        let nat_c = self.cnst(nat_n, &[]);

        // Minimal Char + Char.ofNat
        let char_n = self.name(&["Char"]);
        let char_of_nat = self.name(&["Char", "ofNat"]);
        self.arena.push_decl(Decl::Axiom {
            name: char_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let char_c = self.cnst(char_n, &[]);
        let of_nat_ty = self.pi(&[nat_c], char_c);
        self.arena.push_decl(Decl::Axiom {
            name: char_of_nat,
            level_params: Box::new([]),
            ty: of_nat_ty,
            is_unsafe: false,
        });

        // Minimal List.{u}, List.nil.{u}, List.cons.{u}
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let type_u = self.l_succ(lu);
        let sort_type_u = self.sort(type_u);
        let list_n = self.name(&["List"]);
        let nil_n = self.name(&["List", "nil"]);
        let cons_n = self.name(&["List", "cons"]);
        let list_ty = self.pi(&[sort_type_u], sort_type_u);
        self.arena.push_decl(Decl::Axiom {
            name: list_n,
            level_params: Box::new([u]),
            ty: list_ty,
            is_unsafe: false,
        });
        let list_u = self.cnst(list_n, &[lu]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let list_b0 = self.app(list_u, &[b0]);
        let nil_ty = self.pi(&[sort_type_u], list_b0);
        self.arena.push_decl(Decl::Axiom {
            name: nil_n,
            level_params: Box::new([u]),
            ty: nil_ty,
            is_unsafe: false,
        });
        let list_b1 = self.app(list_u, &[b1]);
        let list_b2 = self.app(list_u, &[b2]);
        let cons_ty = self.pi(&[sort_type_u, b0, list_b1], list_b2);
        self.arena.push_decl(Decl::Axiom {
            name: cons_n,
            level_params: Box::new([u]),
            ty: cons_ty,
            is_unsafe: false,
        });

        // String + String.ofList
        let str_n = self.name(&["String"]);
        let str_of_list = self.name(&["String", "ofList"]);
        self.arena.push_decl(Decl::Axiom {
            name: str_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let str_c = self.cnst(str_n, &[]);
        let list0 = self.cnst(list_n, &[LevelId::ZERO]);
        let list_char = self.app(list0, &[char_c]);
        let str_of_list_ty = self.pi(&[list_char], str_c);
        self.arena.push_decl(Decl::Axiom {
            name: str_of_list,
            level_params: Box::new([]),
            ty: str_of_list_ty,
            is_unsafe: false,
        });

        (str_n, str_of_list, list_n, nil_n, cons_n, char_of_nat)
    }

    fn finish(self) -> GlobalArena {
        self.arena
    }
}

/// Builds a rich valid arena containing inductives, nested inductives, `outParam`,
/// `Eq`, `Quot` + `Quot.lift` beta-reduction, `Nat` + `LitNat`, `Bool`, `String` + `LitStr`,
/// and a wide fan-out of 64 independent definitions and theorems.
fn build_rich_valid_arena() -> GlobalArena {
    let mut b = Builder::new();
    let _false_n = b.add_false();
    let (_true_n, _true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (quot_n, quot_mk, quot_lift, _quot_ind) = b.add_quot_suite(eq_n);
    let (_bool_n, _bool_false, _bool_true) = b.add_bool();
    let (nat_n, nat_zero, nat_succ, _nat_rec) = b.add_nat();
    let out_param = b.add_out_param();
    let (box_n, box_mk) = b.add_box_inductive();
    let (rose_n, rose_leaf, rose_node, _rose_rec) = b.add_nested_rose(nat_n, box_n, box_mk);
    let (str_n, str_of_list, _list_n, list_nil, list_cons, char_of_nat) =
        b.add_string_prereqs(nat_n);

    // An inductive using `outParam` to exercise `verify_identity_annotation` under parallel cutoffs.
    {
        let tag_n = b.name(&["Tagged"]);
        let tag_mk = b.name(&["Tagged", "mk"]);
        let tag_rec = b.name(&["Tagged", "rec"]);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let out_1 = b.cnst(out_param, &[l1]);
        let nat_c = b.cnst(nat_n, &[]);
        let out_nat = b.app(out_1, &[nat_c]);
        let tag_c = b.cnst(tag_n, &[]);
        let tag_mk_c = b.cnst(tag_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[out_nat], tag_c);
        let mot = b.pi(&[tag_c], sort_u);
        let mk_b0 = b.app(tag_mk_c, &[b0]);
        let minor_ret = b.app(b1, &[mk_b0]);
        // Synthesized recursor strips `outParam`, so minor binder domain is `Nat`!
        let minor = b.pi(&[nat_c], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor, tag_c], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[mot, minor, nat_c], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: tag_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([tag_n]),
                ctors: Box::new([tag_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: tag_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: tag_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: tag_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([tag_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: tag_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let str_c = b.cnst(str_n, &[]);
    let char_n = b.name(&["Char"]);
    let char_c = b.cnst(char_n, &[]);

    // 1. LitNat def + theorem (`2 = succ (succ zero)`)
    let lit2 = b.arena.intern_nat_u64(2);
    let s0 = b.app(succ_c, &[zero_c]);
    let s1 = b.app(succ_c, &[s0]);
    let nat_lit_thm = b.name(&["lit_nat_eq"]);
    let nat_lit_ty = b.app(eq1, &[nat_c, lit2, s1]);
    let nat_lit_val = b.app(refl1, &[nat_c, lit2]);
    b.arena.push_decl(Decl::Theorem {
        name: nat_lit_thm,
        level_params: Box::new([]),
        ty: nat_lit_ty,
        val: nat_lit_val,
        all: Box::new([nat_lit_thm]),
    });

    // 2. LitStr def + theorem (`"hi" = String.ofList [Char.ofNat 104, Char.ofNat 105]`)
    let lit_hi = b.arena.intern_str("hi");
    let lit_104 = b.arena.intern_nat_u64(104);
    let lit_105 = b.arena.intern_nat_u64(105);
    let of_nat_c = b.cnst(char_of_nat, &[]);
    let c_h = b.app(of_nat_c, &[lit_104]);
    let c_i = b.app(of_nat_c, &[lit_105]);
    let nil0 = b.cnst(list_nil, &[LevelId::ZERO]);
    let cons0 = b.cnst(list_cons, &[LevelId::ZERO]);
    let nil_char = b.app(nil0, &[char_c]);
    let lst1 = b.app(cons0, &[char_c, c_i, nil_char]);
    let lst2 = b.app(cons0, &[char_c, c_h, lst1]);
    let of_list_c = b.cnst(str_of_list, &[]);
    let hi_expanded = b.app(of_list_c, &[lst2]);
    let str_lit_thm = b.name(&["lit_str_eq"]);
    let str_lit_ty = b.app(eq1, &[str_c, lit_hi, hi_expanded]);
    let str_lit_val = b.app(refl1, &[str_c, lit_hi]);
    b.arena.push_decl(Decl::Theorem {
        name: str_lit_thm,
        level_params: Box::new([]),
        ty: str_lit_ty,
        val: str_lit_val,
        all: Box::new([str_lit_thm]),
    });

    // 3. Quot.lift reduction theorem:
    //    `Quot.lift (fun x => x) (fun a b h => h) (Quot.mk Eq 7) = 7`
    {
        let b0 = b.bvar(0);
        let eq_nat = b.app(eq1, &[nat_c]);
        let id_nat = b.lam(&[nat_c], b0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let h_rel = b.app(eq1, &[nat_c, b1, b0]);
        let h_proof = b.lam(&[nat_c, nat_c, h_rel], b0);
        let _ = b2;
        let qmk1 = b.cnst(quot_mk, &[l1]);
        let qlift11 = b.cnst(quot_lift, &[l1, l1]);
        let lit7 = b.arena.intern_nat_u64(7);
        let q7 = b.app(qmk1, &[nat_c, eq_nat, lit7]);
        let lifted = b.app(qlift11, &[nat_c, eq_nat, nat_c, id_nat, h_proof, q7]);
        let thm_n = b.name(&["quot_lift_beta"]);
        let thm_ty = b.app(eq1, &[nat_c, lifted, lit7]);
        let thm_val = b.app(refl1, &[nat_c, lit7]);
        let _ = quot_n;
        b.arena.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: thm_ty,
            val: thm_val,
            all: Box::new([thm_n]),
        });
    }

    // 4. Nested inductive value + theorem
    {
        let rose_c = b.cnst(rose_n, &[]);
        let leaf_c = b.cnst(rose_leaf, &[]);
        let node_c = b.cnst(rose_node, &[]);
        let box_mk0 = b.cnst(box_mk, &[LevelId::ZERO]);
        let lit3 = b.arena.intern_nat_u64(3);
        let r0 = b.app(leaf_c, &[lit3]);
        let br0 = b.app(box_mk0, &[rose_c, r0]);
        let r1 = b.app(node_c, &[br0]);
        let def_n = b.name(&["sample_rose"]);
        b.arena.push_decl(Decl::Definition {
            name: def_n,
            level_params: Box::new([]),
            ty: rose_c,
            val: r1,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([def_n]),
        });
    }

    // 5. Wide fan-out of 64 independent defs + theorems to saturate 4 & 8 worker threads.
    for i in 0u64..64 {
        let def_name = b.name(&["Fan", &format!("d_{i}")]);
        let lit = b.arena.intern_nat_u64(i);
        let val = b.app(succ_c, &[lit]);
        b.arena.push_decl(Decl::Definition {
            name: def_name,
            level_params: Box::new([]),
            ty: nat_c,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([def_name]),
        });

        let thm_name = b.name(&["Fan", &format!("t_{i}")]);
        let dc = b.cnst(def_name, &[]);
        let lit_next = b.arena.intern_nat_u64(i + 1);
        let thm_ty = b.app(eq1, &[nat_c, dc, lit_next]);
        let thm_val = b.app(refl1, &[nat_c, lit_next]);
        b.arena.push_decl(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: thm_ty,
            val: thm_val,
            all: Box::new([thm_name]),
        });
    }

    b.finish()
}

#[test]
fn valid_rich_arena_equivalent_across_1_4_8_threads() {
    let arena = build_rich_valid_arena();

    // Sequential fast path
    let seq = check_arena(&arena);
    assert!(
        matches!(seq, KernelOutcome::Accepted),
        "rich arena must be Accepted sequentially, got {seq:?}"
    );

    for threads in [1usize, 4, 8] {
        let (outcome, stats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "rich arena must be Accepted on {threads} thread(s), got {outcome:?}"
        );
        assert_eq!(stats.total_decls, arena.decls.len());
        assert_eq!(stats.safe_checked, arena.decls.len());
        assert_eq!(stats.unsafe_skipped, 0);
        assert_eq!(stats.trust_axioms, 0);
        assert_eq!(stats.inductive_blocks, 8);
        if threads > 1 {
            assert!(stats.dag_nodes > 0);
            assert!(stats.dag_edges > 0);
            assert!(stats.ideal_weighted_speedup > 1.0);
        }
    }

    // Convenience helper
    assert!(matches!(
        check_arena_parallel(&arena, 4),
        KernelOutcome::Accepted
    ));
    assert!(matches!(
        check_arena_parallel(&arena, 8),
        KernelOutcome::Accepted
    ));
}

#[test]
fn adversarial_self_reference_rejected_parallel() {
    // Mirrors `014_selfProof`: `theorem loop : False := loop`
    let mut b = Builder::new();
    let false_n = b.add_false();
    let false_c = b.cnst(false_n, &[]);
    let loop_n = b.name(&["loop"]);
    let loop_c = b.cnst(loop_n, &[]);
    b.arena.push_decl(Decl::Theorem {
        name: loop_n,
        level_params: Box::new([]),
        ty: false_c,
        val: loop_c,
        all: Box::new([loop_n]),
    });
    let arena = b.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
            "self-reference must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
        );
    }
}

#[test]
fn adversarial_forward_reference_rejected_under_concurrent_race() {
    // Place `use_future` BEFORE `future_proof`, surrounded by independent valid work so
    // parallel workers may visit `future_proof` concurrently — prefix cutoff MUST still reject.
    let mut b = Builder::new();
    let false_n = b.add_false();
    let false_c = b.cnst(false_n, &[]);
    let prop = b.prop();

    for i in 0..16 {
        let ax = b.name(&["PadBefore", &format!("p{i}")]);
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
    }

    let future_n = b.name(&["future_proof"]);
    let future_c = b.cnst(future_n, &[]);
    let use_future_n = b.name(&["use_future"]);
    b.arena.push_decl(Decl::Theorem {
        name: use_future_n,
        level_params: Box::new([]),
        ty: false_c,
        val: future_c,
        all: Box::new([use_future_n]),
    });

    for i in 0..16 {
        let ax = b.name(&["PadMid", &format!("m{i}")]);
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
    }

    b.arena.push_decl(Decl::Axiom {
        name: future_n,
        level_params: Box::new([]),
        ty: false_c,
        is_unsafe: false,
    });

    let arena = b.finish();
    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
            "forward reference must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
        );
    }
}

#[test]
fn adversarial_duplicate_name_and_decline_precedence() {
    // Case 1: duplicate declaration name -> Rejected(DUP_DECL)
    let mut b = Builder::new();
    let p = b.name(&["P"]);
    let prop = b.prop();
    b.arena.push_decl(Decl::Axiom {
        name: p,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    b.arena.push_decl(Decl::Axiom {
        name: p,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    let dup_arena = b.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&dup_arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "DUP_DECL"),
            "duplicate decl must be Rejected(DUP_DECL) on {threads} threads, got {outcome:?}"
        );
    }

    // Case 2: `Lean.trustCompiler` BEFORE duplicate in `StrictArena` -> Declined (matches sequential)
    let mut b2 = Builder::new();
    let tc_n = b2.name(&["Lean", "trustCompiler"]);
    let p2 = b2.name(&["P"]);
    let prop2 = b2.prop();
    b2.arena.push_decl(Decl::Axiom {
        name: tc_n,
        level_params: Box::new([]),
        ty: prop2,
        is_unsafe: false,
    });
    b2.arena.push_decl(Decl::Axiom {
        name: p2,
        level_params: Box::new([]),
        ty: prop2,
        is_unsafe: false,
    });
    b2.arena.push_decl(Decl::Axiom {
        name: p2,
        level_params: Box::new([]),
        ty: prop2,
        is_unsafe: false,
    });
    let tc_before_dup = b2.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&tc_before_dup, threads);
        assert!(
            matches!(outcome, KernelOutcome::Declined(_)),
            "trustCompiler before duplicate must be Declined on {threads} threads, got {outcome:?}"
        );
    }
}

#[test]
fn adversarial_unsafe_partial_and_trust_axioms_strict_arena() {
    // Unsafe / Partial defs, unsafe axiom, unsafe opaque, unsafe inductive -> Rejected in StrictArena
    for safety in [DefinitionSafety::Unsafe, DefinitionSafety::Partial] {
        let mut b = Builder::new();
        let d = b.name(&["badDef"]);
        let prop = b.prop();
        b.arena.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: prop,
            val: prop,
            hints: ReducibilityHints::Opaque,
            safety,
            all: Box::new([d]),
        });
        let arena = b.finish();
        for threads in [1usize, 4, 8] {
            assert!(
                matches!(check_arena_parallel(&arena, threads), KernelOutcome::Rejected(_)),
                "{safety:?} def must be Rejected in StrictArena on {threads} threads"
            );
        }
    }

    // Unsafe axiom
    {
        let mut b = Builder::new();
        let ax = b.name(&["badAx"]);
        let prop = b.prop();
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: true,
        });
        let arena = b.finish();
        for threads in [1usize, 4, 8] {
            assert!(matches!(
                check_arena_parallel(&arena, threads),
                KernelOutcome::Rejected(_)
            ));
        }
    }

    // Unsafe inductive
    {
        let mut b = Builder::new();
        let ind_n = b.name(&["UnsafeInd"]);
        let prop = b.prop();
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: ind_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ind_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: true,
                is_reflexive: false,
            }],
            vec![],
            vec![],
        );
        let arena = b.finish();
        for threads in [1usize, 4, 8] {
            assert!(matches!(
                check_arena_parallel(&arena, threads),
                KernelOutcome::Rejected(_)
            ));
        }
    }

    // Compiler trust axioms -> Declined in StrictArena
    for ax_path in [
        &["Lean", "trustCompiler"][..],
        &["Lean", "ofReduceBool"][..],
        &["Lean", "ofReduceNat"][..],
    ] {
        let mut b = Builder::new();
        let ax = b.name(ax_path);
        let prop = b.prop();
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let arena = b.finish();
        for threads in [1usize, 4, 8] {
            let outcome = check_arena_parallel(&arena, threads);
            assert!(
                matches!(outcome, KernelOutcome::Declined(_)),
                "{ax_path:?} must be Declined on {threads} threads, got {outcome:?}"
            );
        }
    }
}

#[test]
fn adversarial_ill_typed_and_non_prop_theorems_rejected_parallel() {
    // 1. Ill-typed theorem: `theorem bad : False := True.intro`
    let mut b = Builder::new();
    let false_n = b.add_false();
    let (_true_n, true_intro) = b.add_true();
    let false_c = b.cnst(false_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let bad_n = b.name(&["bad_thm"]);
    b.arena.push_decl(Decl::Theorem {
        name: bad_n,
        level_params: Box::new([]),
        ty: false_c,
        val: intro_c,
        all: Box::new([bad_n]),
    });
    let bad_arena = b.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "ill-typed theorem must be Rejected(TYPE_MISMATCH) on {threads} threads, got {outcome:?}"
        );
    }

    // 2. Non-Prop theorem: `theorem not_prop : Nat := Nat.zero`
    let mut b2 = Builder::new();
    let (nat_n, nat_zero, _, _) = b2.add_nat();
    let nat_c = b2.cnst(nat_n, &[]);
    let zero_c = b2.cnst(nat_zero, &[]);
    let np_n = b2.name(&["not_prop"]);
    b2.arena.push_decl(Decl::Theorem {
        name: np_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: zero_c,
        all: Box::new([np_n]),
    });
    let np_arena = b2.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&np_arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "NON_PROP_THEOREM"),
            "non-Prop theorem must be Rejected(NON_PROP_THEOREM) on {threads} threads, got {outcome:?}"
        );
    }
}

#[test]
fn adversarial_quot_before_eq_rejected_even_when_eq_follows_later() {
    let mut b = Builder::new();
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let prop = b.prop();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let rel = b.pi(&[b0, b1], prop);
    let q_n = b.name(&["Quot"]);
    let q_ty = b.pi(&[sort_u, rel], sort_u);

    // Put `Quot` BEFORE `Eq`, then add `Eq` afterwards so concurrent threads race on both.
    b.arena.push_decl(Decl::Quot {
        name: q_n,
        level_params: Box::new([u]),
        ty: q_ty,
        kind: QuotKind::Type,
    });
    let _ = b.add_eq();
    let arena = b.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "QUOT_MISSING_EQ"),
            "Quot before Eq must be Rejected(QUOT_MISSING_EQ) on {threads} threads, got {outcome:?}"
        );
    }
}

struct OleanFixture {
    arena: GlobalArena,
    eq1: ExprId,
    refl1: ExprId,
    nat_c: ExprId,
    zero_c: ExprId,
    false_c: ExprId,
    intro_c: ExprId,
    p_nat_c: ExprId,
    u_def: NameId,
}

fn build_olean_policy_fixture() -> OleanFixture {
    // Valid OleanLibrary arena with:
    // - Eq, Nat, True, False
    // - trustCompiler + ofReduceBool + ofReduceNat (all 3 counted in trust_axioms)
    // - unsafe axiom, unsafe def, unsafe opaque, unsafe inductive (all skipped & counted)
    // - partial def `p_nat : Nat := Nat.zero` (typechecked, accepted, usable by type, opaque)
    // - safe theorem `Eq p_nat p_nat := Eq.refl p_nat` (Accepted!)
    let mut b = Builder::new();
    let false_n = b.add_false();
    let (_true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, nat_zero, _, _) = b.add_nat();

    let prop = b.prop();
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let false_c = b.cnst(false_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    // 3 compiler-trust axioms (valid Sort types)
    for path in [
        &["Lean", "trustCompiler"][..],
        &["Lean", "ofReduceBool"][..],
        &["Lean", "ofReduceNat"][..],
    ] {
        let ax = b.name(path);
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
    }

    // 4 unsafe declarations (axiom + def + opaque + 1-decl inductive block)
    let u_ax = b.name(&["unsafe_ax"]);
    b.arena.push_decl(Decl::Axiom {
        name: u_ax,
        level_params: Box::new([]),
        ty: false_c,
        is_unsafe: true,
    });
    let u_def = b.name(&["unsafe_def"]);
    b.arena.push_decl(Decl::Definition {
        name: u_def,
        level_params: Box::new([]),
        ty: false_c,
        val: intro_c, // intentionally bogus body — skipped!
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Unsafe,
        all: Box::new([u_def]),
    });
    let u_opq = b.name(&["unsafe_opq"]);
    b.arena.push_decl(Decl::Opaque {
        name: u_opq,
        level_params: Box::new([]),
        ty: false_c,
        val: intro_c,
        is_unsafe: true,
        all: Box::new([u_opq]),
    });
    let u_ind = b.name(&["UnsafeInd"]);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: u_ind,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([u_ind]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: true,
            is_reflexive: false,
        }],
        vec![],
        vec![],
    );

    // Partial def `p_nat : Nat := Nat.zero` (kernel verifies the type and body, never unfolds)
    let p_nat = b.name(&["p_nat"]);
    b.arena.push_decl(Decl::Definition {
        name: p_nat,
        level_params: Box::new([]),
        ty: nat_c,
        val: zero_c,
        hints: ReducibilityHints::Abbrev, // even with Abbrev hint, Partial MUST NOT unfold!
        safety: DefinitionSafety::Partial,
        all: Box::new([p_nat]),
    });
    let p_nat_c = b.cnst(p_nat, &[]);

    // Safe theorem using `p_nat` by reflexivity (does not unfold `p_nat`) -> Accepted
    let ok_thm = b.name(&["p_nat_refl"]);
    let ok_ty = b.app(eq1, &[nat_c, p_nat_c, p_nat_c]);
    let ok_val = b.app(refl1, &[nat_c, p_nat_c]);
    b.arena.push_decl(Decl::Theorem {
        name: ok_thm,
        level_params: Box::new([]),
        ty: ok_ty,
        val: ok_val,
        all: Box::new([ok_thm]),
    });

    OleanFixture {
        arena: b.finish(),
        eq1,
        refl1,
        nat_c,
        zero_c,
        false_c,
        intro_c,
        p_nat_c,
        u_def,
    }
}

#[test]
fn olean_library_policy_partial_opaque_unsafe_skipped_and_trust_axioms() {
    // 1. Valid OleanLibrary fixture
    let base = build_olean_policy_fixture();
    for threads in [1usize, 4, 8] {
        let (outcome, stats) = check_arena_with_config(
            &base.arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "valid OleanLibrary arena must be Accepted on {threads} threads, got {outcome:?}"
        );
        assert_eq!(stats.trust_axioms, 3);
        assert_eq!(stats.unsafe_skipped, 4);
        assert_eq!(
            stats.safe_checked + stats.unsafe_skipped,
            base.arena.decls.len()
        );
    }

    // 2. Partial def MUST remain opaque (attempting to unfold `p_nat = Nat.zero` MUST be Rejected!)
    {
        let mut f = build_olean_policy_fixture();
        let unfold_thm = f
            .arena
            .intern_name_str(NameId::ANONYMOUS, "unfold_partial_bad");
        let ty = f.arena.intern_app(f.eq1, f.nat_c);
        let ty = f.arena.intern_app(ty, f.p_nat_c);
        let ty = f.arena.intern_app(ty, f.zero_c);
        let val = f.arena.intern_app(f.refl1, f.nat_c);
        let val = f.arena.intern_app(val, f.zero_c);
        f.arena.push_decl(Decl::Theorem {
            name: unfold_thm,
            level_params: Box::new([]),
            ty,
            val,
            all: Box::new([unfold_thm]),
        });
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &f.arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                "unfolding Partial def must be Rejected(TYPE_MISMATCH) on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 3. Partial def with ill-typed declared `ty` MUST be Rejected!
    {
        let mut f = build_olean_policy_fixture();
        let bad_p = f.arena.intern_name_str(NameId::ANONYMOUS, "bad_partial_ty");
        f.arena.push_decl(Decl::Definition {
            name: bad_p,
            level_params: Box::new([]),
            ty: f.zero_c, // Nat.zero is NOT a Sort!
            val: f.zero_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Partial,
            all: Box::new([bad_p]),
        });
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &f.arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "Partial def with non-Sort type must be Rejected on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 4. Safe theorem referencing an `unsafe` def MUST be Rejected (`unsafe` stays invisible!)
    {
        let mut f = build_olean_policy_fixture();
        let u_def_c = f.arena.intern_const(f.u_def, &[]);
        let boom = f
            .arena
            .intern_name_str(NameId::ANONYMOUS, "boom_from_unsafe");
        f.arena.push_decl(Decl::Theorem {
            name: boom,
            level_params: Box::new([]),
            ty: f.false_c,
            val: u_def_c,
            all: Box::new([boom]),
        });
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &f.arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "safe theorem using unsafe def must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 5. Bad safe theorem in `OleanLibrary` mode is still Rejected!
    {
        let mut f = build_olean_policy_fixture();
        let bad_safe = f.arena.intern_name_str(NameId::ANONYMOUS, "bad_safe_thm");
        f.arena.push_decl(Decl::Theorem {
            name: bad_safe,
            level_params: Box::new([]),
            ty: f.false_c,
            val: f.intro_c,
            all: Box::new([bad_safe]),
        });
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &f.arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                "bad safe theorem must still be Rejected in OleanLibrary on {threads} threads, got {outcome:?}"
            );
        }
    }
}

#[test]
fn topo_sort_olean_auto_param_and_inductive_avoids_artificial_cycle() {
    // Reproduces the `Init.Core` topological-sort hazard:
    // `autoParam` (a Definition depending on `Unit`) and `Unit.unit_alias` appear BEFORE `Unit`
    // in raw `.olean` SMap order, while a later inductive `TaggedAuto` actually uses `autoParam`.
    // `topo_sort_olean_arena` MUST NOT add an unconditional `Unit -> autoParam` edge (which would
    // form a cycle and stall Kahn's algorithm, leaving `Unit.unit_alias` before `Unit`).
    let mut b = Builder::new();
    let unit_n = b.name(&["Unit"]);
    let unit_ctor_n = b.name(&["Unit", "unit"]);
    let unit_rec_n = b.name(&["Unit", "rec"]);
    let auto_n = b.name(&["autoParam"]);
    let alias_n = b.name(&["Unit", "unit_alias"]);

    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let type0 = b.type0();
    let unit_c = b.cnst(unit_n, &[]);
    let unit_ctor_c = b.cnst(unit_ctor_n, &[]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);

    // 1. Place `autoParam.{u} (α : Sort u) (_ : Unit) : Sort u := α` FIRST (depends on `Unit`!)
    let auto_ty = b.pi(&[sort_u, unit_c], sort_u);
    let auto_val = b.lam(&[sort_u, unit_c], b1);
    b.arena.push_decl(Decl::Definition {
        name: auto_n,
        level_params: Box::new([u]),
        ty: auto_ty,
        val: auto_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([auto_n]),
    });

    // 2. Place `Unit.unit_alias : Unit := Unit.unit` SECOND (depends on `Unit`!)
    b.arena.push_decl(Decl::Definition {
        name: alias_n,
        level_params: Box::new([]),
        ty: unit_c,
        val: unit_ctor_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([alias_n]),
    });

    // 3. Place `inductive Unit : Type 0 | unit : Unit` THIRD (after both `autoParam` and `Unit.unit_alias`!)
    {
        let mot = b.pi(&[unit_c], sort_u);
        let minor_ret = b.app(b0, &[unit_ctor_c]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor_ret, unit_c], rec_ret);
        let rhs = b.lam(&[mot, minor_ret], b0);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: unit_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([unit_n]),
                ctors: Box::new([unit_ctor_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: unit_ctor_n,
                level_params: Box::new([]),
                ty: unit_c,
                indep_ind: unit_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: unit_rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([unit_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: unit_ctor_n,
                    nfields: 0,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    // 4. Place `TaggedAuto : Type 0 | mk : autoParam.{1} Unit Unit.unit → TaggedAuto` FOURTH
    {
        let tag_n = b.name(&["TaggedAuto"]);
        let tag_mk = b.name(&["TaggedAuto", "mk"]);
        let tag_rec = b.name(&["TaggedAuto", "rec"]);
        let l1 = b.l_succ(LevelId::ZERO);
        let auto_1 = b.cnst(auto_n, &[l1]);
        let auto_unit = b.app(auto_1, &[unit_c, unit_ctor_c]);
        let tag_c = b.cnst(tag_n, &[]);
        let tag_mk_c = b.cnst(tag_mk, &[]);

        let mk_ty = b.pi(&[auto_unit], tag_c);
        let mot = b.pi(&[tag_c], sort_u);
        let mk_b0 = b.app(tag_mk_c, &[b0]);
        let minor_ret = b.app(b1, &[mk_b0]);
        let minor = b.pi(&[unit_c], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor, tag_c], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[mot, minor, unit_c], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: tag_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([tag_n]),
                ctors: Box::new([tag_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: tag_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: tag_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: tag_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([tag_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: tag_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    let mut arena = b.finish();

    // Unsorted arena must fail because `autoParam` and `Unit.unit_alias` precede `Unit`.
    let pre_sort = check_arena_with_config(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::OleanLibrary,
            cache_shard_limit: 4096,
        },
    )
    .0;
    assert!(
        matches!(pre_sort, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
        "unsorted arena must fail with UNKNOWN_CONST before topo_sort, got {pre_sort:?}"
    );

    fast_lean_kernel::kernel::decl::topo_sort_olean_arena(&mut arena)
        .expect("topo_sort_olean_arena must succeed");

    // Verify `Unit` now precedes both `autoParam` and `Unit.unit_alias`.
    assert!(
        arena.decl_by_name[&unit_n].0 < arena.decl_by_name[&auto_n].0,
        "Unit must precede autoParam after topo_sort"
    );
    assert!(
        arena.decl_by_name[&unit_n].0 < arena.decl_by_name[&alias_n].0,
        "Unit must precede Unit.unit_alias after topo_sort"
    );

    for threads in [1usize, 4, 8] {
        let (outcome, stats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "topo-sorted autoParam + Unit arena must be Accepted on {threads} thread(s), got {outcome:?}"
        );
        assert_eq!(stats.unsafe_skipped, 0);
        assert_eq!(stats.safe_checked, arena.decls.len());
    }
}

#[test]
fn topo_sort_olean_truly_cyclic_arena_still_rejected() {
    // 1. Mutual cycle between two safe definitions: `cyc_a : Prop := cyc_b` and `cyc_b : Prop := cyc_a`
    {
        let mut b = Builder::new();
        let prop = b.prop();
        let a_n = b.name(&["cyc_a"]);
        let b_n = b.name(&["cyc_b"]);
        let a_c = b.cnst(a_n, &[]);
        let b_c = b.cnst(b_n, &[]);
        b.arena.push_decl(Decl::Definition {
            name: a_n,
            level_params: Box::new([]),
            ty: prop,
            val: b_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([a_n]),
        });
        b.arena.push_decl(Decl::Definition {
            name: b_n,
            level_params: Box::new([]),
            ty: prop,
            val: a_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([b_n]),
        });
        let mut arena = b.finish();
        fast_lean_kernel::kernel::decl::topo_sort_olean_arena(&mut arena)
            .expect("topo_sort_olean_arena returns Ok and leaves cycle check to kernel");

        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "truly cyclic mutual defs must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 2. Real cycle involving an inductive block and `autoParam`:
    //    `autoParam` references `EvilCyc`, AND `EvilCyc.mk`'s field uses `autoParam`!
    {
        let mut b = Builder::new();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let type0 = b.type0();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let auto_n = b.name(&["autoParam"]);
        let evil_n = b.name(&["EvilCyc"]);
        let evil_mk = b.name(&["EvilCyc", "mk"]);
        let evil_rec = b.name(&["EvilCyc", "rec"]);
        let evil_c = b.cnst(evil_n, &[]);
        let evil_mk_c = b.cnst(evil_mk, &[]);

        // `autoParam` depends on `EvilCyc`
        let auto_ty = b.pi(&[sort_u, evil_c], sort_u);
        let auto_val = b.lam(&[sort_u, evil_c], b1);
        b.arena.push_decl(Decl::Definition {
            name: auto_n,
            level_params: Box::new([u]),
            ty: auto_ty,
            val: auto_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([auto_n]),
        });

        // `EvilCyc` ALSO references `autoParam` -> true cycle!
        let l1 = b.l_succ(LevelId::ZERO);
        let auto_1 = b.cnst(auto_n, &[l1]);
        let dummy_val = b.app(auto_1, &[type0, evil_c]);
        let mk_ty = b.pi(&[dummy_val], evil_c);
        let mot = b.pi(&[evil_c], sort_u);
        let mk_b0 = b.app(evil_mk_c, &[b0]);
        let minor_ret = b.app(b1, &[mk_b0]);
        let minor = b.pi(&[type0], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor, evil_c], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[mot, minor, type0], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: evil_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([evil_n]),
                ctors: Box::new([evil_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: evil_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: evil_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: evil_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([evil_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: evil_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let mut arena = b.finish();
        fast_lean_kernel::kernel::decl::topo_sort_olean_arena(&mut arena)
            .expect("topo_sort_olean_arena returns Ok");

        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "true inductive/autoParam cycle must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 3. Self-referential theorem (`loop : False := loop`) after `topo_sort_olean_arena`
    {
        let mut b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let loop_n = b.name(&["loop"]);
        let loop_c = b.cnst(loop_n, &[]);
        b.arena.push_decl(Decl::Theorem {
            name: loop_n,
            level_params: Box::new([]),
            ty: false_c,
            val: loop_c,
            all: Box::new([loop_n]),
        });
        let mut arena = b.finish();
        fast_lean_kernel::kernel::decl::topo_sort_olean_arena(&mut arena).unwrap();
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "self-referential theorem must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
            );
        }
    }
}

#[test]
fn strict_arena_vs_olean_library_same_arena_and_mixed_unsafe_block() {
    // 1. Same arena with `Lean.trustCompiler`, `Partial` def, and safe-marked `Inductive` +
    //    `is_unsafe: true` constructor: StrictArena rejects/declines, OleanLibrary accepts & skips.
    let mut b = Builder::new();
    let (_nat_n, nat_zero, _, _) = b.add_nat();
    let nat_c = b.cnst(_nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let prop = b.prop();

    let tc_n = b.name(&["Lean", "trustCompiler"]);
    b.arena.push_decl(Decl::Axiom {
        name: tc_n,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });

    let p_n = b.name(&["p_def"]);
    b.arena.push_decl(Decl::Definition {
        name: p_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: zero_c,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Partial,
        all: Box::new([p_n]),
    });

    // Safe-looking InductiveInfo with an unsafe ConstructorInfo inside the same block!
    let mix_ind = b.name(&["MixUnsafeInd"]);
    let mix_ctor = b.name(&["MixUnsafeInd", "mk"]);
    let mix_ind_c = b.cnst(mix_ind, &[]);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: mix_ind,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([mix_ind]),
            ctors: Box::new([mix_ctor]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: mix_ctor,
            level_params: Box::new([]),
            ty: mix_ind_c,
            indep_ind: mix_ind,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: true,
        }],
        vec![],
    );

    let arena = b.finish();
    for threads in [1usize, 4, 8] {
        let (strict_out, _) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            !matches!(strict_out, KernelOutcome::Accepted),
            "StrictArena must never Accept trustCompiler/partial/unsafe on {threads} threads, got {strict_out:?}"
        );

        let (olean_out, stats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(olean_out, KernelOutcome::Accepted),
            "OleanLibrary must Accept valid trustCompiler/partial/skipped-unsafe on {threads} threads, got {olean_out:?}"
        );
        assert_eq!(stats.trust_axioms, 1);
        assert_eq!(stats.unsafe_skipped, 2);
    }

    // 2. Safe theorem trying to reference the skipped `MixUnsafeInd` MUST be Rejected(UNKNOWN_CONST)!
    let mut b2 = Builder::new();
    let mix_ind2 = b2.name(&["MixUnsafeInd"]);
    let mix_ctor2 = b2.name(&["MixUnsafeInd", "mk"]);
    let mix_ind2_c = b2.cnst(mix_ind2, &[]);
    let mix_ctor2_c = b2.cnst(mix_ctor2, &[]);
    let prop2 = b2.prop();
    b2.arena.push_inductive_block(
        vec![InductiveInfo {
            name: mix_ind2,
            level_params: Box::new([]),
            ty: prop2,
            num_params: 0,
            num_indices: 0,
            all: Box::new([mix_ind2]),
            ctors: Box::new([mix_ctor2]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: mix_ctor2,
            level_params: Box::new([]),
            ty: mix_ind2_c,
            indep_ind: mix_ind2,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: true,
        }],
        vec![],
    );
    let leak_thm = b2.name(&["leak_mix"]);
    b2.arena.push_decl(Decl::Theorem {
        name: leak_thm,
        level_params: Box::new([]),
        ty: mix_ind2_c,
        val: mix_ctor2_c,
        all: Box::new([leak_thm]),
    });
    let leak_arena = b2.finish();
    for threads in [1usize, 4, 8] {
        let (out, _) = check_arena_with_config(
            &leak_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
            "safe theorem referencing partially-unsafe inductive block must be Rejected(UNKNOWN_CONST) on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn shrink_if_bloated_across_consecutive_declarations_remains_sound() {
    use fast_lean_kernel::kernel::inductive::{check_inductive_block, InductiveBlockRef};
    use fast_lean_kernel::kernel::{defeq, infer, whnf, ExprStore, KernelEnv, TcState};

    let mut b = Builder::new();
    let false_n = b.add_false();
    let (_true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, nat_zero, nat_succ, _nat_rec) = b.add_nat();
    let (box_n, box_mk) = b.add_box_inductive();

    let false_c = b.cnst(false_n, &[]);
    let true_c = b.cnst(_true_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let box_rec_n = b.name(&["Box", "rec"]);
    let box_mk_0 = b.cnst(box_mk, &[LevelId::ZERO]);
    let box_0 = b.cnst(box_n, &[LevelId::ZERO]);
    let box_rec_10 = b.cnst(box_rec_n, &[l1, LevelId::ZERO]);
    let prop = b.prop();

    let arena = b.finish();
    let mut env = KernelEnv::new(&arena);
    let mut tc = TcState::new(&arena);

    // Check `False`, `True`, `Eq`, `Nat`, `Box` (persisting `Box`'s `result_level` into `env.persistent_levels`).
    for (idx, span) in arena.inductive_blocks.iter().enumerate() {
        tc.reset_for_decl(&env, &[]);
        let types: Vec<_> = (span.types_start..span.types_end)
            .map(|i| match &arena.decls[i as usize] {
                Decl::Inductive(info) => info.clone(),
                _ => unreachable!(),
            })
            .collect();
        let ctors: Vec<_> = (span.ctors_start..span.ctors_end)
            .map(|i| match &arena.decls[i as usize] {
                Decl::Constructor(info) => info.clone(),
                _ => unreachable!(),
            })
            .collect();
        let recs: Vec<_> = (span.recs_start..span.recs_end)
            .map(|i| match &arena.decls[i as usize] {
                Decl::Recursor(info) => info.clone(),
                _ => unreachable!(),
            })
            .collect();
        let block_ref = InductiveBlockRef {
            types: &types,
            ctors: &ctors,
            recs: &recs,
        };
        let mut summary = check_inductive_block(&env, &mut tc, &block_ref)
            .unwrap_or_else(|e| panic!("inductive block {idx} failed: {e:?}"));
        let persisted = env.persist_level(&tc.pool.levels, summary.raw_result_level);
        for meta in &mut summary.ind_metas {
            meta.result_level = persisted;
        }
        for (i, ind) in types.iter().enumerate() {
            env.registered.insert(
                ind.name,
                fast_lean_kernel::types::DeclId(span.types_start + i as u32),
            );
            env.ind_metas.insert(ind.name, summary.ind_metas[i].clone());
            env.external_views
                .insert(ind.name, summary.external_views[i].clone());
        }
        for (i, ctor) in ctors.into_iter().enumerate() {
            env.registered.insert(
                ctor.name,
                fast_lean_kernel::types::DeclId(span.ctors_start + i as u32),
            );
            env.ctors.insert(ctor.name, ctor);
        }
        for (i, rec) in recs.into_iter().enumerate() {
            env.registered.insert(
                rec.name,
                fast_lean_kernel::types::DeclId(span.recs_start + i as u32),
            );
            env.recs.insert(rec.name, rec);
        }
    }

    // Extreme declaration #1: bloat ALL pools (`ExprPool`, `ScratchInternTable`, `LevelPool`,
    // `LocalCtx`, `ScratchArena` buffers & `GenMap` caches, and `TypedBumpArena` NbE buffers)
    // past their `shrink_if_bloated()` thresholds, and seed stale cache entries.
    tc.reset_for_decl(&env, &[]);
    for i in 0..70_000u32 {
        let e = tc.pool.mk_bvar(i + 100);
        tc.scratch.expr_buf.push(e);
        tc.scratch.whnf_cache.insert(e.0, true_c.0);
        tc.scratch.infer_cache.insert(e.0, false_c.0);
        tc.scratch.defeq_cache.insert((e.0, false_c.0), true);
        let n_val = tc.nbe.alloc_val(whnf::NbeVal::Sort(LevelId::ZERO));
        tc.nbe.alloc_env(whnf::NbeEnvFrame {
            val: n_val,
            prev: fast_lean_kernel::types::EnvId(u32::MAX),
            len: i + 1,
        });
        tc.nbe.alloc_spine(whnf::NbeSpine {
            arg: n_val,
            prev: fast_lean_kernel::types::SpineId(u32::MAX),
        });
    }
    // Also seed a poison key `(true_c.0, false_c.0) -> true` before reset!
    tc.scratch.defeq_cache.insert((true_c.0, false_c.0), true);
    tc.scratch.defeq_cache.insert((false_c.0, true_c.0), true);
    tc.scratch.whnf_cache.insert(false_c.0, true_c.0);
    tc.scratch.infer_cache.insert(intro_c.0, false_c.0);

    let mut cur_lvl = LevelId::ZERO;
    for i in 0..17_000u32 {
        cur_lvl = tc.pool.levels.mk_succ(cur_lvl);
        tc.scratch.level_buf.push(cur_lvl);
        tc.scratch.bytes.push((i & 0xff) as u8);
        let fv = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let fv_e = tc.pool.mk_fvar(fv);
        let v = tc.nbe.alloc_val(whnf::NbeVal::NeutralFVar {
            fvar: fv,
            spine: fast_lean_kernel::types::SpineId(u32::MAX),
        });
        tc.scratch.val_buf.push(v);
        let _ = fv_e;
    }
    let fvar_id_before_shrink = tc.local_ctx.next_fvar_id();
    assert!(fvar_id_before_shrink >= 17_000);
    assert!(tc.pool.scratch_len() > 65_536);
    assert!(tc.scratch.defeq_cache.capacity() > (1 << 17));
    assert!(tc.scratch.whnf_cache.capacity() > (1 << 17));
    assert!(tc.scratch.infer_cache.capacity() > (1 << 17));

    // Trigger `reset_for_decl` -> `shrink_if_bloated()` across every component!
    tc.reset_for_decl(&env, &[]);

    assert_eq!(tc.pool.scratch_len(), 0);
    assert!(tc.local_ctx.is_empty());
    assert_eq!(
        tc.local_ctx.next_fvar_id(),
        fvar_id_before_shrink,
        "LocalCtx FVarId monotonicity MUST survive shrink_if_bloated"
    );
    assert!(tc.scratch.defeq_cache.capacity() <= (1 << 14));
    assert!(tc.scratch.whnf_cache.capacity() <= (1 << 13));
    assert!(tc.scratch.infer_cache.capacity() <= (1 << 14));
    assert_eq!(tc.scratch.defeq_cache.get(&(true_c.0, false_c.0)), None);
    assert_eq!(tc.scratch.whnf_cache.get(&false_c.0), None);
    assert_eq!(tc.scratch.infer_cache.get(&intro_c.0), None);

    // Consecutive declaration #2 (post-shrink): polymorphic inductive `Box.rec` reduction + `Eq`
    // verifies `persistent_levels`, `ExprPool`, `LevelPool`, `GenMap`, and `TypedBumpArena` all re-grow cleanly.
    {
        let box_nat = tc.pool.mk_app(box_0, nat_c);
        let boxed_zero = tc.pool.mk_app(box_mk_0, nat_c);
        let boxed_zero = tc.pool.mk_app(boxed_zero, zero_c);
        let mot = tc
            .pool
            .mk_lam(NameId::ANONYMOUS, box_nat, nat_c, BinderInfo::Default);
        let b0 = tc.pool.mk_bvar(0);
        let minor = tc.pool.mk_lam(NameId::ANONYMOUS, nat_c, b0, BinderInfo::Default);
        let rec_app = tc.pool.mk_app(box_rec_10, nat_c);
        let rec_app = tc.pool.mk_app(rec_app, mot);
        let rec_app = tc.pool.mk_app(rec_app, minor);
        let rec_app = tc.pool.mk_app(rec_app, boxed_zero);
        let ty = infer::infer_type(&env, &mut tc, rec_app).expect("infer Box.rec post-shrink");
        assert!(defeq::is_def_eq(&env, &mut tc, ty, nat_c).unwrap());
        let w = whnf::whnf(&env, &mut tc, rec_app).expect("whnf Box.rec post-shrink");
        let w_hot = tc.pool.get_expr(tc.pool.strip_mdata(w)).unwrap();
        assert_eq!(w_hot.tag, fast_lean_kernel::types::ExprTag::Const);
        assert_eq!(
            fast_lean_kernel::types::NameId(w_hot.a),
            nat_zero,
            "Box.rec must reduce to Nat.zero post-shrink"
        );
        assert!(defeq::is_def_eq(&env, &mut tc, w, zero_c).unwrap());
        assert!(defeq::is_def_eq(&env, &mut tc, rec_app, zero_c).unwrap());
    }

    // Consecutive declaration #3 (post-shrink): open term under fresh `LocalCtx` binders
    // and soundness negative checks (must NOT reuse pre-shrink poisoned cache or confuse FVars).
    tc.reset_for_decl(&env, &[]);
    {
        let fv1 = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let fv2 = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        assert!(fv1.0 >= fvar_id_before_shrink && fv2.0 > fv1.0);
        let fv1_e = tc.pool.mk_fvar(fv1);
        let fv2_e = tc.pool.mk_fvar(fv2);
        let s1 = tc.pool.mk_app(succ_c, fv1_e);
        let s2 = tc.pool.mk_app(succ_c, fv2_e);
        assert!(
            !defeq::is_def_eq(&env, &mut tc, s1, s2).unwrap(),
            "distinct post-shrink FVars must NOT be defeq"
        );
        assert!(
            !defeq::is_def_eq(&env, &mut tc, true_c, false_c).unwrap(),
            "True and False must NOT be defeq post-shrink"
        );
        let intro_ty = infer::infer_type(&env, &mut tc, intro_c).unwrap();
        assert!(defeq::is_def_eq(&env, &mut tc, intro_ty, true_c).unwrap());
        assert!(!defeq::is_def_eq(&env, &mut tc, intro_ty, false_c).unwrap());
    }

    // Consecutive declaration #4 (post-shrink): valid `Eq.refl` + invalid `Eq.refl` after re-shrink.
    tc.reset_for_decl(&env, &[]);
    {
        let eq_1 = tc.pool.mk_app(eq1, nat_c);
        let eq_1 = tc.pool.mk_app(eq_1, zero_c);
        let eq_1 = tc.pool.mk_app(eq_1, zero_c);
        let refl_zero = tc.pool.mk_app(refl1, nat_c);
        let refl_zero = tc.pool.mk_app(refl_zero, zero_c);
        let refl_ty = infer::infer_type(&env, &mut tc, refl_zero).unwrap();
        assert!(defeq::is_def_eq(&env, &mut tc, refl_ty, eq_1).unwrap());

        let one_c = tc.pool.mk_app(succ_c, zero_c);
        let bad_eq = tc.pool.mk_app(eq1, nat_c);
        let bad_eq = tc.pool.mk_app(bad_eq, one_c);
        let bad_eq = tc.pool.mk_app(bad_eq, zero_c);
        assert!(!defeq::is_def_eq(&env, &mut tc, refl_ty, bad_eq).unwrap());
        let _ = prop;
    }
}

#[test]
fn wave1_p3_nat_binop_arg1_first_operand_order_and_stuck_arg1() {
    use fast_lean_kernel::kernel::{defeq, whnf, KernelEnv, TcState};

    let mut b = Builder::new();
    let (_true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, _nat_zero, _nat_succ, _nat_rec) = b.add_nat();

    let nat_c = b.cnst(nat_n, &[]);
    let nat_to_nat = b.pi(&[nat_c], nat_c);
    let nat2_to_nat = b.pi(&[nat_c, nat_c], nat_c);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    // Register Nat.sub and Nat.pow as Safe Regular(0) Definitions (matching Lean 4),
    // backed by opaque impl axioms, plus an opaque Nat -> Nat axiom.
    let sub_n = b.name(&["Nat", "sub"]);
    let pow_n = b.name(&["Nat", "pow"]);
    let sub_impl_n = b.name(&["subImpl"]);
    let pow_impl_n = b.name(&["powImpl"]);
    let fn_ax_n = b.name(&["fn_ax"]);
    for n in [sub_impl_n, pow_impl_n] {
        b.arena.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        });
    }
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    for (n, impl_n) in [(sub_n, sub_impl_n), (pow_n, pow_impl_n)] {
        let impl_c = b.cnst(impl_n, &[]);
        let body = b.app(impl_c, &[b1, b0]);
        let val = b.lam(&[nat_c, nat_c], body);
        b.arena.push_decl(Decl::Definition {
            name: n,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n]),
        });
    }
    b.arena.push_decl(Decl::Axiom {
        name: fn_ax_n,
        level_params: Box::new([]),
        ty: nat_to_nat,
        is_unsafe: false,
    });

    // Unfoldable `Regular(0)` definitions (NOT `LitNat`, forcing `arg1_first = true`!)
    let lit0 = b.arena.intern_nat_u64(0);
    let lit2 = b.arena.intern_nat_u64(2);
    let lit3 = b.arena.intern_nat_u64(3);
    let lit7 = b.arena.intern_nat_u64(7);
    let lit8 = b.arena.intern_nat_u64(8);
    let lit9 = b.arena.intern_nat_u64(9);
    let lit10 = b.arena.intern_nat_u64(10);

    let d2_n = b.name(&["d2"]);
    let d3_n = b.name(&["d3"]);
    let d10_n = b.name(&["d10"]);
    for (n, v) in [(d2_n, lit2), (d3_n, lit3), (d10_n, lit10)] {
        b.arena.push_decl(Decl::Definition {
            name: n,
            level_params: Box::new([]),
            ty: nat_c,
            val: v,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n]),
        });
    }

    let sub_c = b.cnst(sub_n, &[]);
    let pow_c = b.cnst(pow_n, &[]);
    let fn_ax_c = b.cnst(fn_ax_n, &[]);
    let d2_c = b.cnst(d2_n, &[]);
    let d3_c = b.cnst(d3_n, &[]);
    let d10_c = b.cnst(d10_n, &[]);

    let sub_d3_10 = b.app(sub_c, &[d3_c, lit10]);
    let sub_d10_3 = b.app(sub_c, &[d10_c, lit3]);
    let pow_d2_3 = b.app(pow_c, &[d2_c, lit3]);
    let pow_d3_2 = b.app(pow_c, &[d3_c, lit2]);
    let stuck_arg1 = b.app(fn_ax_c, &[lit0]);
    let sub_d10_stuck = b.app(sub_c, &[d10_c, stuck_arg1]);

    // Positive equality theorems checked across 1, 4, 8 threads
    for (tname, lhs, rhs) in [
        ("sub_underflow", sub_d3_10, lit0),
        ("sub_ok", sub_d10_3, lit7),
        ("pow_2_3", pow_d2_3, lit8),
        ("pow_3_2", pow_d3_2, lit9),
    ] {
        let thm_n = b.name(&[tname]);
        let ty = b.app(eq1, &[nat_c, lhs, rhs]);
        let val = b.app(refl1, &[nat_c, rhs]);
        b.arena.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty,
            val,
            all: Box::new([thm_n]),
        });
    }

    let arena = b.finish();
    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "NatBinOp arg1-first theorems must pass on {threads} threads, got {outcome:?}"
        );
    }

    // Direct WHNF / DefEq adversarial checks (operand order, underflow, stuck arg1)
    let mut env = KernelEnv::new(&arena);
    // Register everything sequentially by checking via sequential env? Build a quick env via check_arena_with_config?
    // Register all decls in `env` by running `whnf` after populating `registered` from `arena`:
    for (i, d) in arena.decls.iter().enumerate() {
        env.registered
            .insert(d.name(), fast_lean_kernel::types::DeclId(i as u32));
    }
    let mut tc = TcState::new(&arena);
    assert_eq!(whnf::whnf(&env, &mut tc, sub_d3_10).unwrap(), lit0);
    assert_eq!(whnf::whnf(&env, &mut tc, sub_d10_3).unwrap(), lit7);
    assert_eq!(whnf::whnf(&env, &mut tc, pow_d2_3).unwrap(), lit8);
    assert_eq!(whnf::whnf(&env, &mut tc, pow_d3_2).unwrap(), lit9);
    assert!(!defeq::is_def_eq(&env, &mut tc, sub_d3_10, lit7).unwrap());
    assert!(!defeq::is_def_eq(&env, &mut tc, sub_d10_3, lit0).unwrap());
    assert!(!defeq::is_def_eq(&env, &mut tc, pow_d2_3, lit9).unwrap());
    assert!(!defeq::is_def_eq(&env, &mut tc, pow_d3_2, lit8).unwrap());
    // With stuck `arg1` (`fn_ax 0`), `whnf_core` must NOT unfold `d10` and must preserve `(d10, fn_ax 0)`.
    assert_eq!(whnf::whnf_core(&env, &mut tc, sub_d10_stuck).unwrap(), sub_d10_stuck);
    let _ = true_intro;

    // Swapped-operand false theorem MUST be Rejected!
    let mut bad_arena = arena;
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "bad_sub_swapped");
    let bad_ty = bad_arena.intern_app(eq1, nat_c);
    let bad_ty = bad_arena.intern_app(bad_ty, sub_d3_10);
    let bad_ty = bad_arena.intern_app(bad_ty, lit7);
    let bad_val = bad_arena.intern_app(refl1, nat_c);
    let bad_val = bad_arena.intern_app(bad_val, lit7);
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: bad_ty,
        val: bad_val,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "swapped Nat.sub(3, 10) = 7 must be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn wave1_p4_proj_shortcut_soundness_and_delta_struct_expr() {
    use fast_lean_kernel::kernel::inductive::{check_inductive_block, InductiveBlockRef};
    use fast_lean_kernel::kernel::{defeq, KernelEnv, TcState};

    let mut b = Builder::new();
    let (nat_n, _nat_zero, _nat_succ, _nat_rec) = b.add_nat();
    let nat_c = b.cnst(nat_n, &[]);
    let nat_to_nat = b.pi(&[nat_c], nat_c);
    let type0 = b.type0();
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);

    // `FnPair : Type 0 | mk : (Nat -> Nat) -> Nat -> FnPair`
    let fp_n = b.name(&["FnPair"]);
    let fp_mk = b.name(&["FnPair", "mk"]);
    let fp_rec = b.name(&["FnPair", "rec"]);
    let fp_c = b.cnst(fp_n, &[]);
    let fp_mk_c = b.cnst(fp_mk, &[]);
    let mk_ty = b.pi(&[nat_to_nat, nat_c], fp_c);
    let mot = b.pi(&[fp_c], sort_u);
    let mk_10 = b.app(fp_mk_c, &[b1, b0]);
    let minor_ret = b.app(b2, &[mk_10]);
    let minor = b.pi(&[nat_to_nat, nat_c], minor_ret);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(&[mot, minor, fp_c], rec_ret);
    let rhs_body = b.app(b2, &[b1, b0]);
    let rhs = b.lam(&[mot, minor, nat_to_nat, nat_c], rhs_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: fp_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([fp_n]),
            ctors: Box::new([fp_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: fp_mk,
            level_params: Box::new([]),
            ty: mk_ty,
            indep_ind: fp_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: fp_rec,
            level_params: Box::new([u]),
            ty: rec_ty,
            all: Box::new([fp_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: fp_mk,
                nfields: 2,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let lit1 = b.arena.intern_nat_u64(1);
    let lit5 = b.arena.intern_nat_u64(5);
    let lit6 = b.arena.intern_nat_u64(6);
    let lit7 = b.arena.intern_nat_u64(7);

    let ax_pair_n = b.name(&["ax_pair"]);
    b.arena.push_decl(Decl::Axiom {
        name: ax_pair_n,
        level_params: Box::new([]),
        ty: fp_c,
        is_unsafe: false,
    });
    let ax_pair_c = b.cnst(ax_pair_n, &[]);

    let y_pair_n = b.name(&["y_pair"]);
    b.arena.push_decl(Decl::Definition {
        name: y_pair_n,
        level_params: Box::new([]),
        ty: fp_c,
        val: ax_pair_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([y_pair_n]),
    });

    let const7_fn = b.lam(&[nat_c], lit7);
    let const7_val = b.app(fp_mk_c, &[const7_fn, lit1]);
    let const7_n = b.name(&["const7_pair"]);
    b.arena.push_decl(Decl::Definition {
        name: const7_n,
        level_params: Box::new([]),
        ty: fp_c,
        val: const7_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([const7_n]),
    });

    let id_fn = b.lam(&[nat_c], b0);
    let id_val = b.app(fp_mk_c, &[id_fn, lit1]);
    let id_n = b.name(&["id_pair"]);
    b.arena.push_decl(Decl::Definition {
        name: id_n,
        level_params: Box::new([]),
        ty: fp_c,
        val: id_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([id_n]),
    });

    let arena = b.finish();
    assert!(matches!(check_arena(&arena), KernelOutcome::Accepted));

    let mut env = KernelEnv::new(&arena);
    let mut tc = TcState::new(&arena);
    for span in &arena.inductive_blocks {
        tc.reset_for_decl(&env, &[]);
        let types: Vec<_> = (span.types_start..span.types_end)
            .map(|i| match &arena.decls[i as usize] {
                Decl::Inductive(info) => info.clone(),
                _ => unreachable!(),
            })
            .collect();
        let ctors: Vec<_> = (span.ctors_start..span.ctors_end)
            .map(|i| match &arena.decls[i as usize] {
                Decl::Constructor(info) => info.clone(),
                _ => unreachable!(),
            })
            .collect();
        let recs: Vec<_> = (span.recs_start..span.recs_end)
            .map(|i| match &arena.decls[i as usize] {
                Decl::Recursor(info) => info.clone(),
                _ => unreachable!(),
            })
            .collect();
        let block_ref = InductiveBlockRef {
            types: &types,
            ctors: &ctors,
            recs: &recs,
        };
        let summary = check_inductive_block(&env, &mut tc, &block_ref).unwrap();
        for (i, ind) in types.iter().enumerate() {
            env.registered.insert(
                ind.name,
                fast_lean_kernel::types::DeclId(span.types_start + i as u32),
            );
            env.ind_metas.insert(ind.name, summary.ind_metas[i].clone());
            env.external_views
                .insert(ind.name, summary.external_views[i].clone());
        }
        for (i, c) in ctors.into_iter().enumerate() {
            env.registered.insert(
                c.name,
                fast_lean_kernel::types::DeclId(span.ctors_start + i as u32),
            );
            env.ctors.insert(c.name, c);
        }
        for (i, r) in recs.into_iter().enumerate() {
            env.registered.insert(
                r.name,
                fast_lean_kernel::types::DeclId(span.recs_start + i as u32),
            );
            env.recs.insert(r.name, r);
        }
    }
    for (i, d) in arena.decls.iter().enumerate() {
        env.registered
            .entry(d.name())
            .or_insert(fast_lean_kernel::types::DeclId(i as u32));
    }

    tc.reset_for_decl(&env, &[]);
    let y_pair_c = tc.pool.mk_const(y_pair_n, &[]);
    let const7_c = tc.pool.mk_const(const7_n, &[]);
    let id_c = tc.pool.mk_const(id_n, &[]);

    let proj_ax = tc.pool.mk_proj(fp_n, 0, ax_pair_c);
    let proj_y = tc.pool.mk_proj(fp_n, 0, y_pair_c);
    let app_ax_5 = tc.pool.mk_app(proj_ax, lit5);
    let app_y_5 = tc.pool.mk_app(proj_y, lit5);
    let app_y_6 = tc.pool.mk_app(proj_y, lit6);

    // 1. Positive shortcut when `ax_pair` and `y_pair` are delta-equal (and `ax_pair` is an Axiom!):
    //    succeeds WITHOUT reducing `Proj`.
    assert!(defeq::is_def_eq(&env, &mut tc, app_ax_5, app_y_5).unwrap());
    assert!(tc.scratch.whnf_cache.get(&proj_ax.0).is_none());
    assert!(tc.scratch.whnf_cache.get(&proj_y.0).is_none());

    // 2. Delta-equal `struct_expr`s with differing `args` MUST NOT falsely accept!
    assert!(!defeq::is_def_eq(&env, &mut tc, app_ax_5, app_y_6).unwrap());

    // 3. Identical `struct_expr` with differing `args` falls back to `Proj` reduction:
    //    - `const7_pair.0 5 == const7_pair.0 6` -> `7 == 7` -> `true`
    //    - `id_pair.0 5 == id_pair.0 6` -> `5 == 6` -> `false`
    let proj_c7 = tc.pool.mk_proj(fp_n, 0, const7_c);
    let c7_5 = tc.pool.mk_app(proj_c7, lit5);
    let c7_6 = tc.pool.mk_app(proj_c7, lit6);
    assert!(defeq::is_def_eq(&env, &mut tc, c7_5, c7_6).unwrap());

    let proj_id = tc.pool.mk_proj(fp_n, 0, id_c);
    let id_5 = tc.pool.mk_app(proj_id, lit5);
    let id_6 = tc.pool.mk_app(proj_id, lit6);
    assert!(!defeq::is_def_eq(&env, &mut tc, id_5, id_6).unwrap());

    // 4. Differing `struct_expr`s (`const7_pair` vs `id_pair`) with same arg `5`: `7 != 5` -> `false`.
    assert!(!defeq::is_def_eq(&env, &mut tc, c7_5, id_5).unwrap());
}

#[test]
fn wave1_p5_elim_wrapper_and_p2_whnf_fast_path_exclusions() {
    use fast_lean_kernel::kernel::{defeq, whnf, KernelEnv, TcState};
    use fast_lean_kernel::kernel::SCRATCH_EXPR_BIT;

    let mut b = Builder::new();
    let (bool_n, bool_false, bool_true) = b.add_bool();
    let (nat_n, _nat_zero, _nat_succ, nat_rec) = b.add_nat();
    let (eq_n, eq_refl) = b.add_eq();
    let bool_rec = b.name(&["Bool", "rec"]);
    let nat_add = b.name(&["Nat", "add"]);
    let nat_c = b.cnst(nat_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let true_c = b.cnst(bool_true, &[]);
    let false_c = b.cnst(bool_false, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let sort1 = b.sort(l1);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let nat_to_nat = b.pi(&[nat_c], nat_c);
    let nat2_to_nat = b.pi(&[nat_c, nat_c], nat_c);
    let add_impl = b.name(&["addImpl"]);
    b.arena.push_decl(Decl::Axiom {
        name: add_impl,
        level_params: Box::new([]),
        ty: nat2_to_nat,
        is_unsafe: false,
    });
    let add_impl_c = b.cnst(add_impl, &[]);
    let b0_init = b.bvar(0);
    let b1_init = b.bvar(1);
    let add_body = b.app(add_impl_c, &[b1_init, b0_init]);
    let add_val = b.lam(&[nat_c, nat_c], add_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_add,
        level_params: Box::new([]),
        ty: nat2_to_nat,
        val: add_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_add]),
    });

    // `Pair : Type 0 | mk : (Nat -> Nat) -> Nat -> Pair`
    let pair_n = b.name(&["Pair"]);
    let pair_mk = b.name(&["Pair", "mk"]);
    let pair_rec = b.name(&["Pair", "rec"]);
    let pair_c = b.cnst(pair_n, &[]);
    let pair_mk_c = b.cnst(pair_mk, &[]);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    {
        let mk_ty = b.pi(&[nat_to_nat, nat_c], pair_c);
        let mot = b.pi(&[pair_c], sort_u);
        let mk_10 = b.app(pair_mk_c, &[b1, b0]);
        let minor_ret = b.app(b2, &[mk_10]);
        let minor = b.pi(&[nat_to_nat, nat_c], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor, pair_c], rec_ret);
        let rhs_body = b.app(b2, &[b1, b0]);
        let rhs = b.lam(&[mot, minor, nat_to_nat, nat_c], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: pair_n,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([pair_n]),
                ctors: Box::new([pair_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pair_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: pair_n,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: pair_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([pair_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: pair_mk,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    // P5: `safeRegularBoolWrap` (Regular(0) wrapping `Bool.rec`), `opaqueBoolWrap` (Opaque),
    // and `reg1000` (Regular(1000) == 7).
    let bool_motive_ty = b.pi(&[bool_c], sort1);
    let brec1 = b.cnst(bool_rec, &[l1]);
    let m_false_ty = b.app(b0, &[false_c]);
    let m_true_ty = b.app(b1, &[true_c]);
    let wrap_ret = b.app(b3, &[b0]);
    let wrap_ty = b.pi(&[bool_motive_ty, m_false_ty, m_true_ty, bool_c], wrap_ret);
    let wrap_body = b.app(brec1, &[b3, b2, b1, b0]);
    let wrap_val = b.lam(&[bool_motive_ty, m_false_ty, m_true_ty, bool_c], wrap_body);

    let reg_wrap_n = b.name(&["safeRegularBoolWrap"]);
    let opq_wrap_n = b.name(&["opaqueBoolWrap"]);
    let reg1000_n = b.name(&["reg1000"]);
    let lit1 = b.arena.intern_nat_u64(1);
    let lit2 = b.arena.intern_nat_u64(2);
    let lit3 = b.arena.intern_nat_u64(3);
    let lit7 = b.arena.intern_nat_u64(7);
    let lit9 = b.arena.intern_nat_u64(9);
    let lit41 = b.arena.intern_nat_u64(41);
    let lit42 = b.arena.intern_nat_u64(42);

    b.arena.push_decl(Decl::Definition {
        name: reg_wrap_n,
        level_params: Box::new([]),
        ty: wrap_ty,
        val: wrap_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([reg_wrap_n]),
    });
    b.arena.push_decl(Decl::Definition {
        name: opq_wrap_n,
        level_params: Box::new([]),
        ty: wrap_ty,
        val: wrap_val,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Safe,
        all: Box::new([opq_wrap_n]),
    });

    let const_bool_motive = b.lam(&[bool_c], nat_c);
    let reg_wrap_c = b.cnst(reg_wrap_n, &[]);
    let opq_wrap_c = b.cnst(opq_wrap_n, &[]);
    let sat_reg_true = b.app(reg_wrap_c, &[const_bool_motive, lit9, lit7, true_c]);
    let sat_reg_false = b.app(reg_wrap_c, &[const_bool_motive, lit9, lit7, false_c]);
    let sat_opq_true = b.app(opq_wrap_c, &[const_bool_motive, lit9, lit7, true_c]);

    b.arena.push_decl(Decl::Definition {
        name: reg1000_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: lit7,
        hints: ReducibilityHints::Regular(1000),
        safety: DefinitionSafety::Safe,
        all: Box::new([reg1000_n]),
    });
    let reg1000_c = b.cnst(reg1000_n, &[]);

    // P2a terms to verify NOT fast-pathed in `whnf` / `whnf_core`
    let add_c = b.cnst(nat_add, &[]);
    let add_x_y = b.app(add_c, &[b1, b0]);
    let add_let_lam = b.lam(&[nat_c], add_x_y);
    let let_fn = b.arena.intern_let(NameId::ANONYMOUS, nat_c, lit2, add_let_lam, false);
    let app_let = b.app(let_fn, &[lit3]); // (let x := 2; fun y => x + y) 3 -> 5!
    let lit5 = b.arena.intern_nat_u64(5);

    let add_1_2 = b.app(add_c, &[lit1, lit2]);
    let mdata_add = b.arena.intern_mdata(add_1_2); // MData(App(Nat.add, 1, 2)) -> 3!

    // Recursor with extra arg (`spine_len = 5 > major_idx = 3` for `Bool.rec`)
    let brec1_nat_to_nat = b.cnst(bool_rec, &[l1]);
    let bool_motive_fn = b.lam(&[bool_c], nat_to_nat);
    let add_b0_1 = b.app(add_c, &[b0, lit1]);
    let fn_add_1 = b.lam(&[nat_c], add_b0_1);
    let fn_id = b.lam(&[nat_c], b0);
    let rec_extra = b.app(brec1_nat_to_nat, &[bool_motive_fn, fn_id, fn_add_1, true_c, lit41]); // -> 42!

    // `App(Proj(Pair, 0, Pair.mk (fun x => x + 1) 7), 41)` -> 42!
    let pair_val = b.app(pair_mk_c, &[fn_add_1, lit7]);
    let proj_pair_0 = b.arena.intern_proj(pair_n, 0, pair_val);
    let proj_pair_1 = b.arena.intern_proj(pair_n, 1, pair_val);
    let app_proj = b.app(proj_pair_0, &[lit41]);

    // Check `check_arena_parallel` accepts the full arena with theorems exercising all cases
    for (tname, lhs, rhs) in [
        ("thm_p5_reg", sat_reg_true, reg1000_c),
        ("thm_p5_opq", sat_opq_true, reg1000_c),
        ("thm_p2_app_let", app_let, lit5),
        ("thm_p2_mdata_add", mdata_add, lit3),
        ("thm_p2_rec_extra", rec_extra, lit42),
        ("thm_p2_app_proj", app_proj, lit42),
    ] {
        let tn = b.name(&[tname]);
        let ty = b.app(eq1, &[nat_c, lhs, rhs]);
        let val = b.app(refl1, &[nat_c, rhs]);
        b.arena.push_decl(Decl::Theorem {
            name: tn,
            level_params: Box::new([]),
            ty,
            val,
            all: Box::new([tn]),
        });
    }

    let arena = b.finish();
    for threads in [1usize, 4, 8] {
        assert!(matches!(
            check_arena_parallel(&arena, threads),
            KernelOutcome::Accepted
        ));
    }

    let mut env = KernelEnv::new(&arena);
    for (i, d) in arena.decls.iter().enumerate() {
        env.registered
            .insert(d.name(), fast_lean_kernel::types::DeclId(i as u32));
        if let Decl::Recursor(r) = d {
            env.recs.insert(r.name, r.clone());
        } else if let Decl::Constructor(c) = d {
            env.ctors.insert(c.name, c.clone());
        }
    }
    let mut tc = TcState::new(&arena);

    assert_eq!(whnf::whnf_core(&env, &mut tc, app_let).unwrap(), lit5);
    assert_eq!(whnf::whnf_core(&env, &mut tc, mdata_add).unwrap(), lit3);
    assert_eq!(whnf::whnf_core(&env, &mut tc, rec_extra).unwrap(), lit42);
    assert_eq!(whnf::whnf_core(&env, &mut tc, app_proj).unwrap(), lit42);

    // P2b global ID preservation through `whnf_core`: reducing `Proj(Pair, 1, pair_val)` returns `lit7` directly!
    let proj_res = whnf::whnf_core(&env, &mut tc, proj_pair_1).unwrap();
    assert_eq!(proj_res, lit7);
    assert_eq!(proj_res.0 & SCRATCH_EXPR_BIT, 0);

    // P5 negative check
    assert!(!defeq::is_def_eq(&env, &mut tc, sat_reg_false, reg1000_c).unwrap());
    let _ = nat_rec;
}

#[test]
fn wave1_p6_prop_proj_mdata_preceding_dataty_rejected_end_to_end() {
    // Black-box end-to-end test via real `EnvProjOracle` (`check_arena_parallel` across 1/4/8 threads):
    // `PropStruct : Prop | mk : MData(Nat) -> MData(Nat) -> MData(Eq.{1} Nat #0 #0) -> MData(True) -> PropStruct`
    // Field 0 is non-dep `DataTy` (`Nat`), field 1 is non-Prop `Nat` depended on by field 2 (`MData`-wrapped).
    // Projecting field 3 (or 2) MUST be Rejected!
    let mut b = Builder::new();
    let (_true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, nat_zero, _, _) = b.add_nat();

    let true_c = b.cnst(_true_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let prop = b.prop();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    let ps_n = b.name(&["PropStruct"]);
    let ps_mk = b.name(&["PropStruct", "mk"]);
    let ps_rec = b.name(&["PropStruct", "rec"]);
    let ps_c = b.cnst(ps_n, &[]);
    let ps_mk_c = b.cnst(ps_mk, &[]);

    let eq_0_0 = b.app(eq1, &[nat_c, b0, b0]);
    let md_nat = b.arena.intern_mdata(nat_c);
    let md_eq = b.arena.intern_mdata(eq_0_0);
    let md_true = b.arena.intern_mdata(true_c);

    let f3 = b.arena.intern_forall(NameId::ANONYMOUS, md_true, ps_c, BinderInfo::Default);
    let f3_m = b.arena.intern_mdata(f3);
    let f2 = b.arena.intern_forall(NameId::ANONYMOUS, md_eq, f3_m, BinderInfo::Default);
    let f2_m = b.arena.intern_mdata(f2);
    let f1 = b.arena.intern_forall(NameId::ANONYMOUS, md_nat, f2_m, BinderInfo::Default);
    let f1_m = b.arena.intern_mdata(f1);
    let mk_ty = b.arena.intern_forall(NameId::ANONYMOUS, md_nat, f1_m, BinderInfo::Default);

    // `PropStruct.rec` (Prop-only elimination: motive : PropStruct -> Prop)
    let mot = b.pi(&[ps_c], prop);
    let mk_app = b.app(ps_mk_c, &[b3, b2, b1, b0]);
    let minor_ret = b.app(b4, &[mk_app]);
    let minor = b.pi(&[nat_c, nat_c, eq_0_0, true_c], minor_ret);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(&[mot, minor, ps_c], rec_ret);
    let rhs_body = b.app(b4, &[b3, b2, b1, b0]);
    let rhs = b.lam(&[mot, minor, nat_c, nat_c, eq_0_0, true_c], rhs_body);

    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: ps_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([ps_n]),
            ctors: Box::new([ps_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ps_mk,
            level_params: Box::new([]),
            ty: mk_ty,
            indep_ind: ps_n,
            cidx: 0,
            num_params: 0,
            num_fields: 4,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: ps_rec,
            level_params: Box::new([]),
            ty: rec_ty,
            all: Box::new([ps_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ps_mk,
                nfields: 4,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Valid `PropStructGood : Prop | mk : MData(Nat) -> MData(True) -> MData(True) -> PropStructGood`
    // (field 0 is unused `DataTy` `Nat`, fields 1 & 2 are `True` -> projecting field 2 is Accepted!)
    let psg_n = b.name(&["PropStructGood"]);
    let psg_mk = b.name(&["PropStructGood", "mk"]);
    let psg_rec = b.name(&["PropStructGood", "rec"]);
    let psg_c = b.cnst(psg_n, &[]);
    let psg_mk_c = b.cnst(psg_mk, &[]);
    let gf2 = b.arena.intern_forall(NameId::ANONYMOUS, md_true, psg_c, BinderInfo::Default);
    let gf2_m = b.arena.intern_mdata(gf2);
    let gf1 = b.arena.intern_forall(NameId::ANONYMOUS, md_true, gf2_m, BinderInfo::Default);
    let gf1_m = b.arena.intern_mdata(gf1);
    let g_mk_ty = b.arena.intern_forall(NameId::ANONYMOUS, md_nat, gf1_m, BinderInfo::Default);
    let g_mot = b.pi(&[psg_c], prop);
    let g_mk_app = b.app(psg_mk_c, &[b2, b1, b0]);
    let g_minor_ret = b.app(b3, &[g_mk_app]);
    let g_minor = b.pi(&[nat_c, true_c, true_c], g_minor_ret);
    let g_rec_ret = b.app(b2, &[b0]);
    let g_rec_ty = b.pi(&[g_mot, g_minor, psg_c], g_rec_ret);
    let g_rhs_body = b.app(b3, &[b2, b1, b0]);
    let g_rhs = b.lam(&[g_mot, g_minor, nat_c, true_c, true_c], g_rhs_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: psg_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([psg_n]),
            ctors: Box::new([psg_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: psg_mk,
            level_params: Box::new([]),
            ty: g_mk_ty,
            indep_ind: psg_n,
            cidx: 0,
            num_params: 0,
            num_fields: 3,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: psg_rec,
            level_params: Box::new([]),
            ty: g_rec_ty,
            all: Box::new([psg_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: psg_mk,
                nfields: 3,
                rhs: g_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let eq_zero = b.app(refl1, &[nat_c, zero_c]);
    let ps_witness = b.app(ps_mk_c, &[zero_c, zero_c, eq_zero, intro_c]);
    let psg_witness = b.app(psg_mk_c, &[zero_c, intro_c, intro_c]);

    let good_thm = b.name(&["good_prop_proj"]);
    let good_proj = b.arena.intern_proj(psg_n, 2, psg_witness);
    b.arena.push_decl(Decl::Theorem {
        name: good_thm,
        level_params: Box::new([]),
        ty: true_c,
        val: good_proj,
        all: Box::new([good_thm]),
    });

    let good_arena = b.finish();
    for threads in [1usize, 4, 8] {
        assert!(matches!(
            check_arena_parallel(&good_arena, threads),
            KernelOutcome::Accepted
        ));
    }

    // Now project field 3 of `PropStruct` (which follows `MData`-wrapped field 2 depending on non-Prop field 1):
    // MUST be Rejected across 1, 4, 8 threads!
    let mut bad_arena = good_arena;
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "bad_prop_proj_dep_data");
    let bad_proj = bad_arena.intern_proj(ps_n, 3, ps_witness);
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: true_c,
        val: bad_proj,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "Prop proj depending on non-Prop field (MData-wrapped, preceded by DataTy) MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn wave1_fix_ofnat_lit_add_accept_and_bad_reject() {
    let mut b = Builder::new();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let sort1 = b.sort(l1);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    // `OfNat.{u} (α : Type u) (n : Nat) : Type u | mk (ofNat : α) : OfNat α n`
    let ofnat_n = b.name(&["OfNat"]);
    let ofnat_mk = b.name(&["OfNat", "mk"]);
    let ofnat_rec = b.name(&["OfNat", "rec"]);
    let ofnat_ofnat = b.name(&["OfNat", "ofNat"]);
    let inst_ofnat_nat = b.name(&["instOfNatNat"]);

    let type_u = b.l_succ(lu);
    let sort_type_u = b.sort(type_u);
    let ofnat_u = b.cnst(ofnat_n, &[lu]);
    let ofnat_mk_u = b.cnst(ofnat_mk, &[lu]);

    let ofnat_ind_ty = b.pi(&[sort_type_u, nat_c], sort_type_u);
    let ofnat_b2_b1 = b.app(ofnat_u, &[b2, b1]);
    let ofnat_mk_ty = b.pi(&[sort_type_u, nat_c, b1], ofnat_b2_b1);

    let v = b.name(&["v"]);
    let lv = b.l_param(v);
    let sort_v = b.sort(lv);
    let ofnat_b1_b0 = b.app(ofnat_u, &[b1, b0]);
    let mot_ty = b.pi(&[ofnat_b1_b0], sort_v);
    let mk_b210 = b.app(ofnat_mk_u, &[b3, b2, b0]);
    let minor_ret = b.app(b1, &[mk_b210]);
    let minor_ty = b.pi(&[b2], minor_ret);
    let ofnat_b3_b2 = b.app(ofnat_u, &[b3, b2]);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(&[sort_type_u, nat_c, mot_ty, minor_ty, ofnat_b3_b2], rec_ret);
    let rhs_body = b.app(b1, &[b0]);
    let rhs = b.lam(&[sort_type_u, nat_c, mot_ty, minor_ty, b3], rhs_body);

    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: ofnat_n,
            level_params: Box::new([u]),
            ty: ofnat_ind_ty,
            num_params: 2,
            num_indices: 0,
            all: Box::new([ofnat_n]),
            ctors: Box::new([ofnat_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ofnat_mk,
            level_params: Box::new([u]),
            ty: ofnat_mk_ty,
            indep_ind: ofnat_n,
            cidx: 0,
            num_params: 2,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: ofnat_rec,
            level_params: Box::new([v, u]),
            ty: rec_ty,
            all: Box::new([ofnat_n]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ofnat_mk,
                nfields: 1,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `OfNat.ofNat.{u} (α : Type u) (n : Nat) (self : OfNat α n) : α := Proj(OfNat, 0, self)` (`Abbrev`)
    let ofnat_proj_ty = b.pi(&[sort_type_u, nat_c, ofnat_b1_b0], b2);
    let proj_self = b.arena.intern_proj(ofnat_n, 0, b0);
    let ofnat_proj_val = b.lam(&[sort_type_u, nat_c, ofnat_b1_b0], proj_self);
    b.arena.push_decl(Decl::Definition {
        name: ofnat_ofnat,
        level_params: Box::new([u]),
        ty: ofnat_proj_ty,
        val: ofnat_proj_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([ofnat_ofnat]),
    });

    // `instOfNatNat (n : Nat) : OfNat Nat n := OfNat.mk Nat n n` (`Regular(1)`)
    let ofnat_0 = b.cnst(ofnat_n, &[LevelId::ZERO]);
    let ofnat_mk_0 = b.cnst(ofnat_mk, &[LevelId::ZERO]);
    let ofnat_nat_b0 = b.app(ofnat_0, &[nat_c, b0]);
    let inst_ty = b.pi(&[nat_c], ofnat_nat_b0);
    let inst_body = b.app(ofnat_mk_0, &[nat_c, b0, b0]);
    let inst_val = b.lam(&[nat_c], inst_body);
    b.arena.push_decl(Decl::Definition {
        name: inst_ofnat_nat,
        level_params: Box::new([]),
        ty: inst_ty,
        val: inst_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([inst_ofnat_nat]),
    });

    // Real `Nat.add (a b : Nat) : Nat := Nat.rec (fun _ => Nat) a (fun _ ih => Nat.succ ih) b`
    // (if ever unfolded on 987,654,321, it would explode — must be handled natively!)
    let nat_add = b.name(&["Nat", "add"]);
    let nat_rec_1 = b.cnst(nat_rec, &[l1]);
    let add_mot = b.lam(&[nat_c], nat_c);
    let succ_b0 = b.app(succ_c, &[b0]);
    let add_step = b.lam(&[nat_c, nat_c], succ_b0);
    let add_rec = b.app(nat_rec_1, &[add_mot, b1, add_step, b0]);
    let add_ty = b.pi(&[nat_c, nat_c], nat_c);
    let add_val = b.lam(&[nat_c, nat_c], add_rec);
    b.arena.push_decl(Decl::Definition {
        name: nat_add,
        level_params: Box::new([]),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_add]),
    });

    let ofnat_fn_0 = b.cnst(ofnat_ofnat, &[LevelId::ZERO]);
    let inst_c = b.cnst(inst_ofnat_nat, &[]);
    let mk_ofnat = |b: &mut Builder, n: u64| {
        let lit = b.arena.intern_nat_u64(n);
        let inst = b.app(inst_c, &[lit]);
        b.app(ofnat_fn_0, &[nat_c, lit, inst])
    };
    let lhs_a = mk_ofnat(&mut b, 123_456_789);
    let lhs_b = mk_ofnat(&mut b, 987_654_321);
    let rhs_ok = mk_ofnat(&mut b, 1_111_111_110);
    let rhs_bad = mk_ofnat(&mut b, 1_111_111_111);

    let add_c = b.cnst(nat_add, &[]);
    let sum_expr = b.app(add_c, &[lhs_a, lhs_b]);
    let _ = (sort1, sort_u, sort_v, b4);

    let good_thm = b.name(&["nat_lit_add_good"]);
    let good_ty = b.app(eq1, &[nat_c, sum_expr, rhs_ok]);
    let good_val = b.app(refl1, &[nat_c, rhs_ok]);
    b.arena.push_decl(Decl::Theorem {
        name: good_thm,
        level_params: Box::new([]),
        ty: good_ty,
        val: good_val,
        all: Box::new([good_thm]),
    });

    let good_arena = b.finish();
    for threads in [1usize, 4, 8] {
        let (out, _) = check_arena_with_config(
            &good_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "OfNat literal add must be Accepted fast on {threads} threads, got {out:?}"
        );
        let (out_ol, _) = check_arena_with_config(
            &good_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(out_ol, KernelOutcome::Accepted),
            "OfNat literal add (OleanLibrary) must be Accepted on {threads} threads, got {out_ol:?}"
        );
    }

    // Mismatched `1111111111` MUST be Rejected (`TYPE_MISMATCH`, 0 false accepts)!
    let mut bad_arena = good_arena;
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "nat_lit_add_bad");
    let bad_ty = bad_arena.intern_app(eq1, nat_c);
    let bad_ty = bad_arena.intern_app(bad_ty, sum_expr);
    let bad_ty = bad_arena.intern_app(bad_ty, rhs_bad);
    let bad_val = bad_arena.intern_app(refl1, nat_c);
    let bad_val = bad_arena.intern_app(bad_val, rhs_bad);
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: bad_ty,
        val: bad_val,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "mismatched OfNat add (1111111111) MUST be Rejected(TYPE_MISMATCH) on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn wave1_fix_proj_lazy_struct_and_applied_struct() {
    let mut b = Builder::new();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let w = b.name(&["w"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let lw = b.l_param(w);
    let type_u = b.l_succ(lu);
    let type_v = b.l_succ(lv);
    let sort_type_u = b.sort(type_u);
    let sort_type_v = b.sort(type_v);
    let max_uv = b.arena.intern_level(LevelNode::Max(lu, lv));
    let type_max_uv = b.l_succ(max_uv);
    let sort_max_uv = b.sort(type_max_uv);
    let sort_w = b.sort(lw);

    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    // `Prod.{u, v} (α : Type u) (β : Type v) : Type (max u v) | mk (fst : α) (snd : β) : Prod α β`
    let prod_n = b.name(&["Prod"]);
    let prod_mk = b.name(&["Prod", "mk"]);
    let prod_rec = b.name(&["Prod", "rec"]);
    let prod_fst = b.name(&["Prod", "fst"]);
    let prod_uv = b.cnst(prod_n, &[lu, lv]);
    let prod_mk_uv = b.cnst(prod_mk, &[lu, lv]);

    let prod_ind_ty = b.pi(&[sort_type_u, sort_type_v], sort_max_uv);
    let prod_b3_b2 = b.app(prod_uv, &[b3, b2]);
    let prod_mk_ty = b.pi(&[sort_type_u, sort_type_v, b1, b1], prod_b3_b2);

    let prod_b1_b0 = b.app(prod_uv, &[b1, b0]);
    let mot_ty = b.pi(&[prod_b1_b0], sort_w);
    let mk_3210 = b.app(prod_mk_uv, &[b4, b3, b1, b0]);
    let minor_ret = b.app(b2, &[mk_3210]);
    let minor_ty = b.pi(&[b2, b2], minor_ret);
    let prod_b3_b2_rec = b.app(prod_uv, &[b3, b2]);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(&[sort_type_u, sort_type_v, mot_ty, minor_ty, prod_b3_b2_rec], rec_ret);
    let rhs_body = b.app(b2, &[b1, b0]);
    let rhs = b.lam(&[sort_type_u, sort_type_v, mot_ty, minor_ty, b3, b3], rhs_body);

    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: prod_n,
            level_params: Box::new([u, v]),
            ty: prod_ind_ty,
            num_params: 2,
            num_indices: 0,
            all: Box::new([prod_n]),
            ctors: Box::new([prod_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: prod_mk,
            level_params: Box::new([u, v]),
            ty: prod_mk_ty,
            indep_ind: prod_n,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: prod_rec,
            level_params: Box::new([w, u, v]),
            ty: rec_ty,
            all: Box::new([prod_n]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: prod_mk,
                nfields: 2,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `Prod.fst.{u, v} (α : Type u) (β : Type v) (self : Prod α β) : α := Proj(Prod, 0, self)`
    let fst_ty = b.pi(&[sort_type_u, sort_type_v, prod_b1_b0], b2);
    let proj_fst = b.arena.intern_proj(prod_n, 0, b0);
    let fst_val = b.lam(&[sort_type_u, sort_type_v, prod_b1_b0], proj_fst);
    b.arena.push_decl(Decl::Definition {
        name: prod_fst,
        level_params: Box::new([u, v]),
        ty: fst_ty,
        val: fst_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([prod_fst]),
    });

    // Huge `Nat.rec` helper `spin (n : Nat) : Nat := Nat.rec (fun _ => Nat) 0 (fun _ ih => Nat.succ ih) n`
    let spin_n = b.name(&["spin"]);
    let nat_rec_1 = b.cnst(nat_rec, &[l1]);
    let lit0 = b.arena.intern_nat_u64(0);
    let lit5 = b.arena.intern_nat_u64(5);
    let lit10m = b.arena.intern_nat_u64(10_000_000);
    let lit10m_1 = b.arena.intern_nat_u64(10_000_001);
    let spin_mot = b.lam(&[nat_c], nat_c);
    let succ_b0 = b.app(succ_c, &[b0]);
    let spin_step = b.lam(&[nat_c, nat_c], succ_b0);
    let spin_body = b.app(nat_rec_1, &[spin_mot, lit0, spin_step, b0]);
    let nat_to_nat = b.pi(&[nat_c], nat_c);
    let spin_val = b.lam(&[nat_c], spin_body);
    b.arena.push_decl(Decl::Definition {
        name: spin_n,
        level_params: Box::new([]),
        ty: nat_to_nat,
        val: spin_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([spin_n]),
    });

    let prod_mk_00 = b.cnst(prod_mk, &[LevelId::ZERO, LevelId::ZERO]);
    let prod_00 = b.cnst(prod_n, &[LevelId::ZERO, LevelId::ZERO]);
    let prod_nat_nat = b.app(prod_00, &[nat_c, nat_c]);
    let nat_to_prod = b.pi(&[nat_c], prod_nat_nat);
    let spin_c = b.cnst(spin_n, &[]);
    let exp1 = b.app(spin_c, &[lit10m]);
    let exp2 = b.app(spin_c, &[lit10m_1]);

    // `P (x : Nat) : Prod Nat Nat := Prod.mk Nat Nat 0 (spin x)`
    // `Q (x : Nat) : Prod Nat Nat := Prod.mk Nat Nat 0 (spin (Nat.succ x))`
    let p_n = b.name(&["P"]);
    let q_n = b.name(&["Q"]);
    let spin_b0 = b.app(spin_c, &[b0]);
    let p_body = b.app(prod_mk_00, &[nat_c, nat_c, lit0, spin_b0]);
    let p_val = b.lam(&[nat_c], p_body);
    let succ_b0_2 = b.app(succ_c, &[b0]);
    let spin_sb0 = b.app(spin_c, &[succ_b0_2]);
    let q_body = b.app(prod_mk_00, &[nat_c, nat_c, lit0, spin_sb0]);
    let q_val = b.lam(&[nat_c], q_body);
    for (n, val) in [(p_n, p_val), (q_n, q_val)] {
        b.arena.push_decl(Decl::Definition {
            name: n,
            level_params: Box::new([]),
            ty: nat_to_prod,
            val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n]),
        });
    }

    // Part 2: `FnStruct : Type 0 | mk : (Nat -> Nat) -> Nat -> FnStruct` with `Axiom gC` and `gC' := gC`.
    let fs_n = b.name(&["FnStruct"]);
    let fs_mk = b.name(&["FnStruct", "mk"]);
    let fs_rec = b.name(&["FnStruct", "rec"]);
    let fs_c = b.cnst(fs_n, &[]);
    let fs_mk_c = b.cnst(fs_mk, &[]);
    let type0 = b.type0();
    let sort_u = b.sort(lu);
    let fs_mk_ty = b.pi(&[nat_to_nat, nat_c], fs_c);
    let fs_mot = b.pi(&[fs_c], sort_u);
    let fs_mk_10 = b.app(fs_mk_c, &[b1, b0]);
    let fs_minor_ret = b.app(b2, &[fs_mk_10]);
    let fs_minor = b.pi(&[nat_to_nat, nat_c], fs_minor_ret);
    let fs_rec_ret = b.app(b2, &[b0]);
    let fs_rec_ty = b.pi(&[fs_mot, fs_minor, fs_c], fs_rec_ret);
    let fs_rhs_body = b.app(b2, &[b1, b0]);
    let fs_rhs = b.lam(&[fs_mot, fs_minor, nat_to_nat, nat_c], fs_rhs_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: fs_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([fs_n]),
            ctors: Box::new([fs_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: fs_mk,
            level_params: Box::new([]),
            ty: fs_mk_ty,
            indep_ind: fs_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: fs_rec,
            level_params: Box::new([u]),
            ty: fs_rec_ty,
            all: Box::new([fs_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: fs_mk,
                nfields: 2,
                rhs: fs_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let gc_n = b.name(&["gC"]);
    let gc_p_n = b.name(&["gC_prime"]);
    let nat_to_fs = b.pi(&[nat_c], fs_c);
    b.arena.push_decl(Decl::Axiom {
        name: gc_n,
        level_params: Box::new([]),
        ty: nat_to_fs,
        is_unsafe: false,
    });
    let gc_c = b.cnst(gc_n, &[]);
    b.arena.push_decl(Decl::Definition {
        name: gc_p_n,
        level_params: Box::new([]),
        ty: nat_to_fs,
        val: gc_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([gc_p_n]),
    });
    let gc_p_c = b.cnst(gc_p_n, &[]);

    // Theorem 1 (`proj-lazy-struct`): `Prod.fst (P exp1) = Prod.fst (Q exp2)`
    let fst_00 = b.cnst(prod_fst, &[LevelId::ZERO, LevelId::ZERO]);
    let p_c = b.cnst(p_n, &[]);
    let q_c = b.cnst(q_n, &[]);
    let p_exp1 = b.app(p_c, &[exp1]);
    let q_exp2 = b.app(q_c, &[exp2]);
    let fst_p = b.app(fst_00, &[nat_c, nat_c, p_exp1]);
    let fst_q = b.app(fst_00, &[nat_c, nat_c, q_exp2]);
    let lazy_thm = b.name(&["proj_lazy_struct_good"]);
    let lazy_ty = b.app(eq1, &[nat_c, fst_p, fst_q]);
    let lazy_val = b.app(refl1, &[nat_c, lit0]);
    b.arena.push_decl(Decl::Theorem {
        name: lazy_thm,
        level_params: Box::new([]),
        ty: lazy_ty,
        val: lazy_val,
        all: Box::new([lazy_thm]),
    });

    // Theorem 2 (`proj-applied-struct`): `Proj(FnStruct, 0, gC exp1) 5 = Proj(FnStruct, 0, gC' exp1) 5`
    let gc_exp1 = b.app(gc_c, &[exp1]);
    let gcp_exp1 = b.app(gc_p_c, &[exp1]);
    let proj_gc = b.arena.intern_proj(fs_n, 0, gc_exp1);
    let proj_gcp = b.arena.intern_proj(fs_n, 0, gcp_exp1);
    let app_gc = b.app(proj_gc, &[lit5]);
    let app_gcp = b.app(proj_gcp, &[lit5]);
    let applied_thm = b.name(&["proj_applied_struct_good"]);
    let applied_ty = b.app(eq1, &[nat_c, app_gc, app_gcp]);
    let applied_val = b.app(refl1, &[nat_c, app_gc]);
    b.arena.push_decl(Decl::Theorem {
        name: applied_thm,
        level_params: Box::new([]),
        ty: applied_ty,
        val: applied_val,
        all: Box::new([applied_thm]),
    });

    let good_arena = b.finish();
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "proj-lazy-struct and proj-applied-struct must pass fast on {threads} threads, got {out:?}"
        );
    }

    // Negative check: `Proj(FnStruct, 0, gC 5) 5 = Proj(FnStruct, 0, gC' 6) 5` MUST be Rejected!
    let mut bad_arena = good_arena;
    let lit6 = bad_arena.intern_nat_u64(6);
    let gc_5 = bad_arena.intern_app(gc_c, lit5);
    let gcp_6 = bad_arena.intern_app(gc_p_c, lit6);
    let proj_gc_5 = bad_arena.intern_proj(fs_n, 0, gc_5);
    let proj_gcp_6 = bad_arena.intern_proj(fs_n, 0, gcp_6);
    let app_gc_5 = bad_arena.intern_app(proj_gc_5, lit5);
    let app_gcp_6 = bad_arena.intern_app(proj_gcp_6, lit5);
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "proj_applied_struct_bad");
    let bad_ty = bad_arena.intern_app(eq1, nat_c);
    let bad_ty = bad_arena.intern_app(bad_ty, app_gc_5);
    let bad_ty = bad_arena.intern_app(bad_ty, app_gcp_6);
    let bad_val = bad_arena.intern_app(refl1, nat_c);
    let bad_val = bad_arena.intern_app(bad_val, app_gc_5);
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: bad_ty,
        val: bad_val,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "unequal proj-applied-struct MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn wave1_fix_let_fold_hadd_vs_nat_add_without_brecon_explosion() {
    let mut b = Builder::new();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let w = b.name(&["w"]);
    let x_name = b.name(&["x"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let lw = b.l_param(w);
    let type_u = b.l_succ(lu);
    let type_v = b.l_succ(lv);
    let type_w = b.l_succ(lw);
    let sort_type_u = b.sort(type_u);
    let sort_type_v = b.sort(type_v);
    let sort_type_w = b.sort(type_w);
    let sort_u = b.sort(lu);
    let sort_v = b.sort(lv);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    // 1. `OfNat` + `OfNat.ofNat` (`Abbrev`) + `instOfNatNat` (`Regular(1)`)
    let ofnat_n = b.name(&["OfNat"]);
    let ofnat_mk = b.name(&["OfNat", "mk"]);
    let ofnat_rec = b.name(&["OfNat", "rec"]);
    let ofnat_ofnat = b.name(&["OfNat", "ofNat"]);
    let inst_ofnat_nat = b.name(&["instOfNatNat"]);
    {
        let ofnat_u = b.cnst(ofnat_n, &[lu]);
        let ofnat_mk_u = b.cnst(ofnat_mk, &[lu]);
        let ind_ty = b.pi(&[sort_type_u, nat_c], sort_type_u);
        let ofnat_b2_b1 = b.app(ofnat_u, &[b2, b1]);
        let mk_ty = b.pi(&[sort_type_u, nat_c, b1], ofnat_b2_b1);
        let ofnat_b1_b0 = b.app(ofnat_u, &[b1, b0]);
        let mot_ty = b.pi(&[ofnat_b1_b0], sort_v);
        let mk_b210 = b.app(ofnat_mk_u, &[b3, b2, b0]);
        let minor_ret = b.app(b1, &[mk_b210]);
        let minor_ty = b.pi(&[b2], minor_ret);
        let ofnat_b3_b2 = b.app(ofnat_u, &[b3, b2]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[sort_type_u, nat_c, mot_ty, minor_ty, ofnat_b3_b2], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[sort_type_u, nat_c, mot_ty, minor_ty, b3], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: ofnat_n,
                level_params: Box::new([u]),
                ty: ind_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([ofnat_n]),
                ctors: Box::new([ofnat_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ofnat_mk,
                level_params: Box::new([u]),
                ty: mk_ty,
                indep_ind: ofnat_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ofnat_rec,
                level_params: Box::new([v, u]),
                ty: rec_ty,
                all: Box::new([ofnat_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ofnat_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let ofnat_proj_ty = b.pi(&[sort_type_u, nat_c, ofnat_b1_b0], b2);
        let proj_self = b.arena.intern_proj(ofnat_n, 0, b0);
        let ofnat_proj_val = b.lam(&[sort_type_u, nat_c, ofnat_b1_b0], proj_self);
        b.arena.push_decl(Decl::Definition {
            name: ofnat_ofnat,
            level_params: Box::new([u]),
            ty: ofnat_proj_ty,
            val: ofnat_proj_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([ofnat_ofnat]),
        });
        let ofnat_0 = b.cnst(ofnat_n, &[LevelId::ZERO]);
        let ofnat_mk_0 = b.cnst(ofnat_mk, &[LevelId::ZERO]);
        let ofnat_nat_b0 = b.app(ofnat_0, &[nat_c, b0]);
        let inst_ty = b.pi(&[nat_c], ofnat_nat_b0);
        let inst_body = b.app(ofnat_mk_0, &[nat_c, b0, b0]);
        let inst_val = b.lam(&[nat_c], inst_body);
        b.arena.push_decl(Decl::Definition {
            name: inst_ofnat_nat,
            level_params: Box::new([]),
            ty: inst_ty,
            val: inst_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([inst_ofnat_nat]),
        });
    }

    // 2. `Add.{u} (α : Type u) : Type u | mk (add : α -> α -> α) : Add α` + `Add.add` (`Abbrev`)
    let add_cls = b.name(&["Add"]);
    let add_mk = b.name(&["Add", "mk"]);
    let add_rec = b.name(&["Add", "rec"]);
    let add_add = b.name(&["Add", "add"]);
    {
        let add_u = b.cnst(add_cls, &[lu]);
        let add_mk_u = b.cnst(add_mk, &[lu]);
        let ind_ty = b.pi(&[sort_type_u], sort_type_u);
        let fn_aa = b.pi(&[b0, b1], b2);
        let add_b1 = b.app(add_u, &[b1]);
        let mk_ty = b.pi(&[sort_type_u, fn_aa], add_b1);
        let add_b0 = b.app(add_u, &[b0]);
        let mot_ty = b.pi(&[add_b0], sort_v);
        let mk_b20 = b.app(add_mk_u, &[b2, b0]);
        let minor_ret = b.app(b1, &[mk_b20]);
        let fn_aa_at1 = b.pi(&[b1, b2], b3);
        let minor_ty = b.pi(&[fn_aa_at1], minor_ret);
        let add_b2 = b.app(add_u, &[b2]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[sort_type_u, mot_ty, minor_ty, add_b2], rec_ret);
        let fn_aa_at2 = b.pi(&[b2, b3], b4);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[sort_type_u, mot_ty, minor_ty, fn_aa_at2], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: add_cls,
                level_params: Box::new([u]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([add_cls]),
                ctors: Box::new([add_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: add_mk,
                level_params: Box::new([u]),
                ty: mk_ty,
                indep_ind: add_cls,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: add_rec,
                level_params: Box::new([v, u]),
                ty: rec_ty,
                all: Box::new([add_cls]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: add_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let proj_ty = b.pi(&[sort_type_u, add_b0], fn_aa_at1);
        let proj_self = b.arena.intern_proj(add_cls, 0, b0);
        let proj_val = b.lam(&[sort_type_u, add_b0], proj_self);
        b.arena.push_decl(Decl::Definition {
            name: add_add,
            level_params: Box::new([u]),
            ty: proj_ty,
            val: proj_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([add_add]),
        });
    }

    // 3. `HAdd.{u, v, w} (α : Type u) (β : Type v) (γ : Type w) : Type (max u v w) | mk (hAdd : α -> β -> γ) : HAdd α β γ`
    //    + `HAdd.hAdd` (`Abbrev`)
    let hadd_cls = b.name(&["HAdd"]);
    let hadd_mk = b.name(&["HAdd", "mk"]);
    let hadd_rec = b.name(&["HAdd", "rec"]);
    let hadd_hadd = b.name(&["HAdd", "hAdd"]);
    {
        let hadd_uvw = b.cnst(hadd_cls, &[lu, lv, lw]);
        let hadd_mk_uvw = b.cnst(hadd_mk, &[lu, lv, lw]);
        let max_vw = b.arena.intern_level(LevelNode::Max(lv, lw));
        let max_uvw = b.arena.intern_level(LevelNode::Max(lu, max_vw));
        let type_max_uvw = b.l_succ(max_uvw);
        let sort_max_uvw = b.sort(type_max_uvw);
        let z = b.name(&["z"]);
        let lz = b.l_param(z);
        let sort_z = b.sort(lz);

        let ind_ty = b.pi(&[sort_type_u, sort_type_v, sort_type_w], sort_max_uvw);
        let fn_abc = b.pi(&[b2, b2], b2); // under [α=#2, β=#1, γ=#0] -> α=#2, β=#2, γ=#2!
        let hadd_321 = b.app(hadd_uvw, &[b3, b2, b1]);
        let mk_ty = b.pi(&[sort_type_u, sort_type_v, sort_type_w, fn_abc], hadd_321);

        let hadd_210 = b.app(hadd_uvw, &[b2, b1, b0]);
        let mot_ty = b.pi(&[hadd_210], sort_z);
        let mk_4320 = b.app(hadd_mk_uvw, &[b4, b3, b2, b0]);
        let minor_ret = b.app(b1, &[mk_4320]);
        let fn_abc_at3 = b.pi(&[b3, b3], b3);
        let minor_ty = b.pi(&[fn_abc_at3], minor_ret);
        let hadd_432 = b.app(hadd_uvw, &[b4, b3, b2]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(
            &[sort_type_u, sort_type_v, sort_type_w, mot_ty, minor_ty, hadd_432],
            rec_ret,
        );
        let fn_abc_at4 = b.pi(&[b4, b4], b4);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(
            &[sort_type_u, sort_type_v, sort_type_w, mot_ty, minor_ty, fn_abc_at4],
            rhs_body,
        );
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: hadd_cls,
                level_params: Box::new([u, v, w]),
                ty: ind_ty,
                num_params: 3,
                num_indices: 0,
                all: Box::new([hadd_cls]),
                ctors: Box::new([hadd_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: hadd_mk,
                level_params: Box::new([u, v, w]),
                ty: mk_ty,
                indep_ind: hadd_cls,
                cidx: 0,
                num_params: 3,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: hadd_rec,
                level_params: Box::new([z, u, v, w]),
                ty: rec_ty,
                all: Box::new([hadd_cls]),
                num_params: 3,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: hadd_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let proj_ty = b.pi(&[sort_type_u, sort_type_v, sort_type_w, hadd_210], fn_abc_at3);
        let proj_self = b.arena.intern_proj(hadd_cls, 0, b0);
        let proj_val = b.lam(&[sort_type_u, sort_type_v, sort_type_w, hadd_210], proj_self);
        b.arena.push_decl(Decl::Definition {
            name: hadd_hadd,
            level_params: Box::new([u, v, w]),
            ty: proj_ty,
            val: proj_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([hadd_hadd]),
        });
    }

    // 4. `Nat.add` with real `Nat.rec` body, `instAddNat`, `instHAdd`, and `expensiveNat` (`Regular(0)`).
    let nat_add = b.name(&["Nat", "add"]);
    let nat_rec_1 = b.cnst(nat_rec, &[l1]);
    let add_mot = b.lam(&[nat_c], nat_c);
    let succ_b0 = b.app(succ_c, &[b0]);
    let add_step = b.lam(&[nat_c, nat_c], succ_b0);
    let add_rec = b.app(nat_rec_1, &[add_mot, b1, add_step, b0]);
    let add_ty = b.pi(&[nat_c, nat_c], nat_c);
    let add_val = b.lam(&[nat_c, nat_c], add_rec);
    b.arena.push_decl(Decl::Definition {
        name: nat_add,
        level_params: Box::new([]),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_add]),
    });

    let inst_add_nat = b.name(&["instAddNat"]);
    let add_cls_0 = b.cnst(add_cls, &[LevelId::ZERO]);
    let add_mk_0 = b.cnst(add_mk, &[LevelId::ZERO]);
    let nat_add_c = b.cnst(nat_add, &[]);
    let inst_add_ty = b.app(add_cls_0, &[nat_c]);
    let inst_add_val = b.app(add_mk_0, &[nat_c, nat_add_c]);
    b.arena.push_decl(Decl::Definition {
        name: inst_add_nat,
        level_params: Box::new([]),
        ty: inst_add_ty,
        val: inst_add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([inst_add_nat]),
    });

    let inst_hadd = b.name(&["instHAdd"]);
    let add_u_c = b.cnst(add_cls, &[lu]);
    let add_add_u = b.cnst(add_add, &[lu]);
    let hadd_uuu = b.cnst(hadd_cls, &[lu, lu, lu]);
    let hadd_mk_uuu = b.cnst(hadd_mk, &[lu, lu, lu]);
    let add_u_b0 = b.app(add_u_c, &[b0]);
    let hadd_u_b1 = b.app(hadd_uuu, &[b1, b1, b1]);
    let inst_hadd_ty = b.pi(&[sort_type_u, add_u_b0], hadd_u_b1);
    let add_call = b.app(add_add_u, &[b3, b2, b1, b0]);
    let hadd_fn = b.lam(&[b1, b2], add_call);
    let inst_hadd_body = b.app(hadd_mk_uuu, &[b1, b1, b1, hadd_fn]);
    let inst_hadd_val = b.lam(&[sort_type_u, add_u_b0], inst_hadd_body);
    b.arena.push_decl(Decl::Definition {
        name: inst_hadd,
        level_params: Box::new([u]),
        ty: inst_hadd_ty,
        val: inst_hadd_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([inst_hadd]),
    });

    // `expensiveNat : Nat := Nat.rec (fun _ => Nat) 0 (fun _ ih => Nat.succ ih) 10_000_000`
    let exp_nat_n = b.name(&["expensiveNat"]);
    let lit0 = b.arena.intern_nat_u64(0);
    let lit1 = b.arena.intern_nat_u64(1);
    let lit10m = b.arena.intern_nat_u64(10_000_000);
    let exp_val = b.app(nat_rec_1, &[add_mot, lit0, add_step, lit10m]);
    b.arena.push_decl(Decl::Definition {
        name: exp_nat_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: exp_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([exp_nat_n]),
    });

    // 5. `let x := expensiveNat in Eq Nat (HAdd.hAdd Nat Nat Nat (instHAdd Nat instAddNat) x (OfNat.ofNat Nat 0 (instOfNatNat 0))) (Nat.add x (OfNat.ofNat Nat 0 (instOfNatNat 0)))`
    let ofnat_fn_0 = b.cnst(ofnat_ofnat, &[LevelId::ZERO]);
    let inst_ofnat_c = b.cnst(inst_ofnat_nat, &[]);
    let inst0 = b.app(inst_ofnat_c, &[lit0]);
    let ofnat_0 = b.app(ofnat_fn_0, &[nat_c, lit0, inst0]);
    let inst1 = b.app(inst_ofnat_c, &[lit1]);
    let ofnat_1 = b.app(ofnat_fn_0, &[nat_c, lit1, inst1]);

    let hadd_fn_0 = b.cnst(hadd_hadd, &[LevelId::ZERO, LevelId::ZERO, LevelId::ZERO]);
    let inst_hadd_0 = b.cnst(inst_hadd, &[LevelId::ZERO]);
    let inst_add_c = b.cnst(inst_add_nat, &[]);
    let inst_hadd_nat = b.app(inst_hadd_0, &[nat_c, inst_add_c]);
    let lhs_in = b.app(hadd_fn_0, &[nat_c, nat_c, nat_c, inst_hadd_nat, b0, ofnat_0]);
    let rhs_in = b.app(nat_add_c, &[b0, ofnat_0]);
    let rhs_bad_in = b.app(nat_add_c, &[b0, ofnat_1]);

    let exp_nat_c = b.cnst(exp_nat_n, &[]);
    let eq_in = b.app(eq1, &[nat_c, lhs_in, rhs_in]);
    let refl_in = b.app(refl1, &[nat_c, rhs_in]);
    let let_ty = b.arena.intern_let(x_name, nat_c, exp_nat_c, eq_in, false);
    let let_val = b.arena.intern_let(x_name, nat_c, exp_nat_c, refl_in, false);

    let thm_n = b.name(&["let_fold_good"]);
    b.arena.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([]),
        ty: let_ty,
        val: let_val,
        all: Box::new([thm_n]),
    });

    let _ = (sort_u, sort_v);
    let good_arena = b.finish();
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "let-fold HAdd vs Nat.add MUST be Accepted fast on {threads} threads, got {out:?}"
        );
    }

    // Negative check: `let x := 10 in HAdd ... x 0 =?= Nat.add x 1` MUST be Rejected!
    let mut bad_arena = good_arena;
    let lit10 = bad_arena.intern_nat_u64(10);
    let eq_bad_in = bad_arena.intern_app(eq1, nat_c);
    let eq_bad_in = bad_arena.intern_app(eq_bad_in, lhs_in);
    let eq_bad_in = bad_arena.intern_app(eq_bad_in, rhs_bad_in);
    let refl_bad_in = bad_arena.intern_app(refl1, nat_c);
    let refl_bad_in = bad_arena.intern_app(refl_bad_in, rhs_bad_in);
    let bad_let_ty = bad_arena.intern_let(x_name, nat_c, lit10, eq_bad_in, false);
    let bad_let_val = bad_arena.intern_let(x_name, nat_c, lit10, refl_bad_in, false);
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "let_fold_bad");
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: bad_let_ty,
        val: bad_let_val,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "mismatched let-fold HAdd x 0 vs Nat.add x 1 MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn issue158_pending_spine_sub_and_partial_nat_memo() {
    fn build_base_sub_arena(variant: u8) -> GlobalArena {
        let mut b = Builder::new();
        let (eq_n, eq_refl) = b.add_eq();
        let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

        let nat_c = b.cnst(nat_n, &[]);
        let succ_c = b.cnst(nat_succ, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let type_u = b.l_succ(lu);
        let sort_type_u = b.sort(type_u);
        let sort_v = b.sort(lv);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        // 1. `Sub.{u} (α : Type u) : Type u | mk (sub : α -> α -> α) : Sub α` + `Sub.sub` (`Abbrev`)
        let sub_cls = b.name(&["Sub"]);
        let sub_mk = b.name(&["Sub", "mk"]);
        let sub_rec = b.name(&["Sub", "rec"]);
        let sub_sub = b.name(&["Sub", "sub"]);
        {
            let sub_u = b.cnst(sub_cls, &[lu]);
            let sub_mk_u = b.cnst(sub_mk, &[lu]);
            let ind_ty = b.pi(&[sort_type_u], sort_type_u);
            let fn_aa = b.pi(&[b0, b1], b2);
            let sub_b1 = b.app(sub_u, &[b1]);
            let mk_ty = b.pi(&[sort_type_u, fn_aa], sub_b1);
            let sub_b0 = b.app(sub_u, &[b0]);
            let mot_ty = b.pi(&[sub_b0], sort_v);
            let mk_b20 = b.app(sub_mk_u, &[b2, b0]);
            let minor_ret = b.app(b1, &[mk_b20]);
            let fn_aa_at1 = b.pi(&[b1, b2], b3);
            let minor_ty = b.pi(&[fn_aa_at1], minor_ret);
            let sub_b2 = b.app(sub_u, &[b2]);
            let rec_ret = b.app(b2, &[b0]);
            let rec_ty = b.pi(&[sort_type_u, mot_ty, minor_ty, sub_b2], rec_ret);
            let fn_aa_at2 = b.pi(&[b2, b3], b4);
            let rhs_body = b.app(b1, &[b0]);
            let rhs = b.lam(&[sort_type_u, mot_ty, minor_ty, fn_aa_at2], rhs_body);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: sub_cls,
                    level_params: Box::new([u]),
                    ty: ind_ty,
                    num_params: 1,
                    num_indices: 0,
                    all: Box::new([sub_cls]),
                    ctors: Box::new([sub_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: sub_mk,
                    level_params: Box::new([u]),
                    ty: mk_ty,
                    indep_ind: sub_cls,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: sub_rec,
                    level_params: Box::new([v, u]),
                    ty: rec_ty,
                    all: Box::new([sub_cls]),
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: sub_mk,
                        nfields: 1,
                        rhs,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            let proj_ty = b.pi(&[sort_type_u, sub_b0], fn_aa_at1);
            let proj_self = b.arena.intern_proj(sub_cls, 0, b0);
            let proj_val = b.lam(&[sort_type_u, sub_b0], proj_self);
            b.arena.push_decl(Decl::Definition {
                name: sub_sub,
                level_params: Box::new([u]),
                ty: proj_ty,
                val: proj_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([sub_sub]),
            });
        }

        // 2. `Nat.add`, `Nat.pred`, and `Nat.sub` with real Peano `Nat.rec` fallback body + `instSubNat`.
        let nat_rec_1 = b.cnst(nat_rec, &[l1]);
        let nat_mot = b.lam(&[nat_c], nat_c);
        let lit0 = b.arena.intern_nat_u64(0);
        let lit32 = b.arena.intern_nat_u64(32);
        let lit1500 = b.arena.intern_nat_u64(1500);
        let lit_big = b.arena.intern_nat_u64(4_294_967_264);
        let lit_big_m1 = b.arena.intern_nat_u64(4_294_967_263);
        let lit_2p32 = b.arena.intern_nat_u64(4_294_967_296);

        let nat_add = b.name(&["Nat", "add"]);
        let succ_b0 = b.app(succ_c, &[b0]);
        let add_step = b.lam(&[nat_c, nat_c], succ_b0);
        let add_rec = b.app(nat_rec_1, &[nat_mot, b1, add_step, b0]);
        let fn_nat2 = b.pi(&[nat_c, nat_c], nat_c);
        let add_val = b.lam(&[nat_c, nat_c], add_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_add,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_add]),
        });
        let nat_add_c = b.cnst(nat_add, &[]);

        let nat_pred = b.name(&["Nat", "pred"]);
        let pred_step = b.lam(&[nat_c, nat_c], b1);
        let pred_rec = b.app(nat_rec_1, &[nat_mot, lit0, pred_step, b0]);
        let pred_ty = b.pi(&[nat_c], nat_c);
        let pred_val = b.lam(&[nat_c], pred_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_pred,
            level_params: Box::new([]),
            ty: pred_ty,
            val: pred_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_pred]),
        });
        let nat_pred_c = b.cnst(nat_pred, &[]);

        let nat_sub = b.name(&["Nat", "sub"]);
        let pred_ih = b.app(nat_pred_c, &[b0]);
        let sub_step = b.lam(&[nat_c, nat_c], pred_ih);
        let sub_rec = b.app(nat_rec_1, &[nat_mot, b1, sub_step, b0]);
        let sub_val = b.lam(&[nat_c, nat_c], sub_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_sub,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: sub_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_sub]),
        });
        let nat_sub_c = b.cnst(nat_sub, &[]);

        let inst_sub_nat = b.name(&["instSubNat"]);
        let sub_cls_0 = b.cnst(sub_cls, &[LevelId::ZERO]);
        let sub_mk_0 = b.cnst(sub_mk, &[LevelId::ZERO]);
        let inst_sub_ty = b.app(sub_cls_0, &[nat_c]);
        let inst_sub_val = b.app(sub_mk_0, &[nat_c, nat_sub_c]);
        b.arena.push_decl(Decl::Definition {
            name: inst_sub_nat,
            level_params: Box::new([]),
            ty: inst_sub_ty,
            val: inst_sub_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([inst_sub_nat]),
        });

        let sub_fn_0 = b.cnst(sub_sub, &[LevelId::ZERO]);
        let inst_sub_c = b.cnst(inst_sub_nat, &[]);
        let proj_sub_nat = b.app(sub_fn_0, &[nat_c, inst_sub_c]);
        let app_b0_x_big = b.app(b0, &[b1, lit_big]);
        let caller_lam = b.lam(&[fn_nat2], app_b0_x_big);
        let lhs_sym = b.app(caller_lam, &[proj_sub_nat]);

        let sub_name = b.name(&["subFn"]);
        let partial_name = b.name(&["subPartial"]);
        let fn_nat1 = b.pi(&[nat_c], nat_c);
        let app_partial = b.app(b0, &[lit32]);
        let partial_rhs = b.app(b0, &[lit_2p32]);

        match variant {
            0 => {
                // Good 1: thunked `Sub.sub Nat instSubNat` with pending spine
                let rhs_sym = b.app(nat_sub_c, &[b0, lit_big]);
                let sym_thm = b.name(&["pending_spine_sub_sym_good"]);
                let sym_eq = b.app(eq1, &[nat_c, lhs_sym, rhs_sym]);
                let sym_refl = b.app(refl1, &[nat_c, rhs_sym]);
                let sym_ty = b.pi(&[nat_c], sym_eq);
                let sym_val = b.lam(&[nat_c], sym_refl);
                b.arena.push_decl(Decl::Theorem {
                    name: sym_thm,
                    level_params: Box::new([]),
                    ty: sym_ty,
                    val: sym_val,
                    all: Box::new([sym_thm]),
                });

                // Good 2: partially-applied `let` thunk + `Sub.sub` thunk
                let let_eq = b.app(eq1, &[nat_c, app_partial, lit_big]);
                let let_refl = b.app(refl1, &[nat_c, lit_big]);
                let inner_let_ty = b.arena.intern_let(partial_name, fn_nat1, partial_rhs, let_eq, false);
                let inner_let_val = b.arena.intern_let(partial_name, fn_nat1, partial_rhs, let_refl, false);
                let outer_let_ty = b.arena.intern_let(sub_name, fn_nat2, proj_sub_nat, inner_let_ty, false);
                let outer_let_val = b.arena.intern_let(sub_name, fn_nat2, proj_sub_nat, inner_let_val, false);
                let closed_thm = b.name(&["pending_spine_sub_closed_good"]);
                b.arena.push_decl(Decl::Theorem {
                    name: closed_thm,
                    level_params: Box::new([]),
                    ty: outer_let_ty,
                    val: outer_let_val,
                    all: Box::new([closed_thm]),
                });

                // Good 3: 1500-deep `Nat.succ` let-chain vs `Nat.add x 1500` (linear `ReturnVal`)
                let x_var = b.bvar(1500);
                let add_x_1500 = b.app(nat_add_c, &[x_var, lit1500]);
                let mut f_eq_inner = b.app(eq1, &[nat_c, b0, add_x_1500]);
                let mut f_refl_inner = b.app(refl1, &[nat_c, b0]);
                for i in (0..1500u32).rev() {
                    let cname = b.name(&[&format!("s{i}")]);
                    let step_val = b.app(succ_c, &[b0]);
                    f_eq_inner = b.arena.intern_let(cname, nat_c, step_val, f_eq_inner, false);
                    f_refl_inner = b.arena.intern_let(cname, nat_c, step_val, f_refl_inner, false);
                }
                let chain_thm = b.name(&["nat_succ_let_chain_good"]);
                let chain_ty = b.pi(&[nat_c], f_eq_inner);
                let chain_val = b.lam(&[nat_c], f_refl_inner);
                b.arena.push_decl(Decl::Theorem {
                    name: chain_thm,
                    level_params: Box::new([]),
                    ty: chain_ty,
                    val: chain_val,
                    all: Box::new([chain_thm]),
                });
            }
            1 => {
                // Bad 1: `(fun f => f x 5) (Sub.sub Nat instSubNat) = Nat.sub x 4` (mismatch unfolds safely and rejects)
                let lit4 = b.arena.intern_nat_u64(4);
                let lit5 = b.arena.intern_nat_u64(5);
                let app_b0_x_5 = b.app(b0, &[b1, lit5]);
                let lam_5 = b.lam(&[fn_nat2], app_b0_x_5);
                let lhs_bad1 = b.app(lam_5, &[proj_sub_nat]);
                let rhs_bad = b.app(nat_sub_c, &[b0, lit4]);
                let bad_thm1 = b.name(&["pending_spine_sub_sym_bad"]);
                let bad_eq1 = b.app(eq1, &[nat_c, lhs_bad1, rhs_bad]);
                let bad_refl1 = b.app(refl1, &[nat_c, rhs_bad]);
                let bad_ty1 = b.pi(&[nat_c], bad_eq1);
                let bad_val1 = b.lam(&[nat_c], bad_refl1);
                b.arena.push_decl(Decl::Theorem {
                    name: bad_thm1,
                    level_params: Box::new([]),
                    ty: bad_ty1,
                    val: bad_val1,
                    all: Box::new([bad_thm1]),
                });
            }
            _ => {
                // Bad 2: `(4_294_967_296 - 32) = 4_294_967_263`
                let let_eq = b.app(eq1, &[nat_c, app_partial, lit_big_m1]);
                let let_refl = b.app(refl1, &[nat_c, lit_big_m1]);
                let inner_bad_ty = b.arena.intern_let(partial_name, fn_nat1, partial_rhs, let_eq, false);
                let inner_bad_val = b.arena.intern_let(partial_name, fn_nat1, partial_rhs, let_refl, false);
                let outer_bad_ty = b.arena.intern_let(sub_name, fn_nat2, proj_sub_nat, inner_bad_ty, false);
                let outer_bad_val = b.arena.intern_let(sub_name, fn_nat2, proj_sub_nat, inner_bad_val, false);
                let bad_thm2 = b.name(&["pending_spine_sub_closed_bad"]);
                b.arena.push_decl(Decl::Theorem {
                    name: bad_thm2,
                    level_params: Box::new([]),
                    ty: outer_bad_ty,
                    val: outer_bad_val,
                    all: Box::new([bad_thm2]),
                });
            }
        }
        b.finish()
    }

    let good_arena = build_base_sub_arena(0);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "pending-spine Nat.sub + Nat.succ chain MUST pass quickly on {threads} threads, got {out:?}"
        );
    }

    let bad_arena1 = build_base_sub_arena(1);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena1, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "mismatched thunked Nat.sub x 5 vs 4 MUST be Rejected on {threads} threads, got {out:?}"
        );
    }

    let bad_arena2 = build_base_sub_arena(2);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena2, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "wrong closed subtraction 4294967296 - 32 = 4294967263 MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn issue158_ground_nat_div_before_unfold_and_regular_arg_shortcut() {
    fn build_div_arena(variant: u8) -> GlobalArena {
        let mut b = Builder::new();
        let (true_n, true_intro) = b.add_true();
        let (eq_n, eq_refl) = b.add_eq();
        let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

        let true_c = b.cnst(true_n, &[]);
        let true_intro_c = b.cnst(true_intro, &[]);
        let nat_c = b.cnst(nat_n, &[]);
        let succ_c = b.cnst(nat_succ, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_rec_1 = b.cnst(nat_rec, &[l1]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let type0 = b.type0();

        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        // Proof theorem inside struct field (exercises `Decl::Theorem` handling in `is_pure_nat_lit_expr`).
        let trivial_proof = b.name(&["trivialProof"]);
        b.arena.push_decl(Decl::Theorem {
            name: trivial_proof,
            level_params: Box::new([]),
            ty: true_c,
            val: true_intro_c,
            all: Box::new([trivial_proof]),
        });
        let trivial_proof_c = b.cnst(trivial_proof, &[]);

        // Non-recursive struct `WrappedNat | mk (val : Nat) (ok : True) : WrappedNat` + `WrappedNat.toNat`.
        let wn_n = b.name(&["WrappedNat"]);
        let wn_mk = b.name(&["WrappedNat", "mk"]);
        let wn_rec = b.name(&["WrappedNat", "rec"]);
        let wn_tonat = b.name(&["WrappedNat", "toNat"]);
        {
            let u = b.name(&["u"]);
            let lu = b.l_param(u);
            let sort_u = b.sort(lu);
            let wn_c = b.cnst(wn_n, &[]);
            let mk_c = b.cnst(wn_mk, &[]);
            let mk_ty = b.pi(&[nat_c, true_c], wn_c);
            let mot_ty = b.pi(&[wn_c], sort_u);
            let mk_10 = b.app(mk_c, &[b1, b0]);
            let minor_ret = b.app(b2, &[mk_10]);
            let minor_ty = b.pi(&[nat_c, true_c], minor_ret);
            let rec_ret = b.app(b2, &[b0]);
            let rec_ty = b.pi(&[mot_ty, minor_ty, wn_c], rec_ret);
            let rhs_body = b.app(b2, &[b1, b0]);
            let rhs = b.lam(&[mot_ty, minor_ty, nat_c, true_c], rhs_body);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: wn_n,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([wn_n]),
                    ctors: Box::new([wn_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: wn_mk,
                    level_params: Box::new([]),
                    ty: mk_ty,
                    indep_ind: wn_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 2,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: wn_rec,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([wn_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: wn_mk,
                        nfields: 2,
                        rhs,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            let proj_0 = b.arena.intern_proj(wn_n, 0, b0);
            let wn_tonat_ty = b.pi(&[wn_c], nat_c);
            let wn_tonat_val = b.lam(&[wn_c], proj_0);
            b.arena.push_decl(Decl::Definition {
                name: wn_tonat,
                level_params: Box::new([]),
                ty: wn_tonat_ty,
                val: wn_tonat_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([wn_tonat]),
            });
        }
        let wn_mk_c = b.cnst(wn_mk, &[]);
        let wn_tonat_c = b.cnst(wn_tonat, &[]);

        let lit0 = b.arena.intern_nat_u64(0);
        let lit1 = b.arena.intern_nat_u64(1);
        let lit2 = b.arena.intern_nat_u64(2);
        let lit31 = b.arena.intern_nat_u64(31);
        let lit32 = b.arena.intern_nat_u64(32);
        let lit_2p30 = b.arena.intern_nat_u64(1_073_741_824);
        let lit_2p30_m1 = b.arena.intern_nat_u64(1_073_741_823);
        let lit_2p32 = b.arena.intern_nat_u64(4_294_967_296);
        let lit_2p32_m1 = b.arena.intern_nat_u64(4_294_967_295);
        let lit_20m = b.arena.intern_nat_u64(20_000_000);

        let fn_nat2 = b.pi(&[nat_c, nat_c], nat_c);
        let nat_mot = b.lam(&[nat_c], nat_c);
        let nat_add = b.name(&["Nat", "add"]);
        let succ_b0 = b.app(succ_c, &[b0]);
        let add_step = b.lam(&[nat_c, nat_c], succ_b0);
        let add_rec = b.app(nat_rec_1, &[nat_mot, b1, add_step, b0]);
        let nat_add_val = b.lam(&[nat_c, nat_c], add_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_add,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: nat_add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_add]),
        });
        let nat_add_c = b.cnst(nat_add, &[]);

        let nat_pow = b.name(&["Nat", "pow"]);
        let add_ih = b.app(nat_add_c, &[b0, b0]);
        let pow_step = b.lam(&[nat_c, nat_c], add_ih);
        let pow_rec = b.app(nat_rec_1, &[nat_mot, lit1, pow_step, b0]);
        let nat_pow_val = b.lam(&[nat_c, nat_c], pow_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_pow,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: nat_pow_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_pow]),
        });
        let nat_pow_c = b.cnst(nat_pow, &[]);

        let nat_div = b.name(&["Nat", "div"]);
        let keep_ih = b.lam(&[nat_c, nat_c], b0);
        let div_rec = b.app(nat_rec_1, &[nat_mot, lit0, keep_ih, b1]);
        let nat_div_val = b.lam(&[nat_c, nat_c], div_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_div,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: nat_div_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_div]),
        });
        let nat_div_c = b.cnst(nat_div, &[]);

        let wrap_big = b.name(&["wrapOpBig"]);
        let big_unused_rec = b.app(nat_rec_1, &[nat_mot, b0, keep_ih, lit_20m]);
        let wrap_big_body = b.app(nat_add_c, &[big_unused_rec, b1]);
        let wrap_big_val = b.lam(&[nat_c, nat_c], wrap_big_body);
        b.arena.push_decl(Decl::Definition {
            name: wrap_big,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: wrap_big_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([wrap_big]),
        });
        let wrap_big_c = b.cnst(wrap_big, &[]);

        let wrap_exact = b.name(&["wrapOpExact"]);
        let wrap_exact_body = b.app(nat_add_c, &[b0, b1]);
        let wrap_exact_val = b.lam(&[nat_c, nat_c], wrap_exact_body);
        b.arena.push_decl(Decl::Definition {
            name: wrap_exact,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: wrap_exact_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([wrap_exact]),
        });
        let wrap_exact_c = b.cnst(wrap_exact, &[]);

        let pow_2_31 = b.app(nat_pow_c, &[lit2, lit31]);
        let wn_expr = b.app(wn_mk_c, &[pow_2_31, trivial_proof_c]);
        let wn_nat = b.app(wn_tonat_c, &[wn_expr]);
        let div_expr = b.app(nat_div_c, &[wn_nat, lit2]);
        let pow_2_32 = b.app(nat_pow_c, &[lit2, lit32]);

        match variant {
            0 => {
                // Positive 1: ground `Nat.div` through `WrappedNat` (with `Theorem` proof field)
                let ground_thm = b.name(&["ground_nat_div_wrapped_good"]);
                let g_ty = b.app(eq1, &[nat_c, div_expr, lit_2p30]);
                let g_val = b.app(refl1, &[nat_c, lit_2p30]);
                b.arena.push_decl(Decl::Theorem {
                    name: ground_thm,
                    level_params: Box::new([]),
                    ty: g_ty,
                    val: g_val,
                    all: Box::new([ground_thm]),
                });

                // Positive 2: symbolic `Regular(0)` arg shortcut + head beta-redex proof (`try_fast_beta_whnf`)
                let wrap_lhs = b.app(wrap_big_c, &[b0, pow_2_32]);
                let wrap_rhs = b.app(wrap_big_c, &[b0, lit_2p32]);
                let eq_wrap = b.app(eq1, &[nat_c, wrap_lhs, wrap_rhs]);
                let wrap_rhs_shifted = b.app(wrap_big_c, &[b1, lit_2p32]);
                let refl_shifted = b.app(refl1, &[nat_c, wrap_rhs_shifted]);
                let beta_lam = b.lam(&[nat_c], refl_shifted);
                let beta_refl = b.app(beta_lam, &[lit0]);
                let regular_thm = b.name(&["regular_arg_shortcut_pow_good"]);
                let r_ty = b.pi(&[nat_c], eq_wrap);
                let r_val = b.lam(&[nat_c], beta_refl);
                b.arena.push_decl(Decl::Theorem {
                    name: regular_thm,
                    level_params: Box::new([]),
                    ty: r_ty,
                    val: r_val,
                    all: Box::new([regular_thm]),
                });
            }
            1 => {
                // Negative 1: wrong `Nat.div` result
                let bad_thm1 = b.name(&["ground_nat_div_wrapped_bad"]);
                let bad_ty1 = b.app(eq1, &[nat_c, div_expr, lit_2p30_m1]);
                let bad_val1 = b.app(refl1, &[nat_c, lit_2p30_m1]);
                b.arena.push_decl(Decl::Theorem {
                    name: bad_thm1,
                    level_params: Box::new([]),
                    ty: bad_ty1,
                    val: bad_val1,
                    all: Box::new([bad_thm1]),
                });
            }
            _ => {
                // Negative 2: mismatched `Regular` args `(x, 2^32) vs (x, 2^32 - 1)`
                let w_lhs = b.app(wrap_exact_c, &[b0, pow_2_32]);
                let w_rhs = b.app(wrap_exact_c, &[b0, lit_2p32_m1]);
                let bad_thm2 = b.name(&["regular_arg_shortcut_pow_bad"]);
                let bad_eq2 = b.app(eq1, &[nat_c, w_lhs, w_rhs]);
                let bad_refl2 = b.app(refl1, &[nat_c, w_rhs]);
                let bad_ty2 = b.pi(&[nat_c], bad_eq2);
                let bad_val2 = b.lam(&[nat_c], bad_refl2);
                b.arena.push_decl(Decl::Theorem {
                    name: bad_thm2,
                    level_params: Box::new([]),
                    ty: bad_ty2,
                    val: bad_val2,
                    all: Box::new([bad_thm2]),
                });
            }
        }
        b.finish()
    }

    let good_arena = build_div_arena(0);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "ground Nat.div + Regular arg shortcut MUST pass fast on {threads} threads, got {out:?}"
        );
    }

    let bad_arena1 = build_div_arena(1);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena1, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "wrong ground Nat.div result MUST be Rejected on {threads} threads, got {out:?}"
        );
    }

    let bad_arena2 = build_div_arena(2);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena2, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "mismatched Regular def args (2^32 vs 2^32-1) MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn issue203_nested_wrapper_constant_lambda_positive_and_negative_end_to_end() {
    fn build_arena(negative_wrapper: bool) -> GlobalArena {
        let mut b = Builder::new();
        let _false_n = b.add_false();
        let (_nat_n, _nat_zero, _nat_succ, _nat_rec) = b.add_nat();
        let nat_c = b.cnst(_nat_n, &[]);
        let type0 = b.type0();
        let u_1 = b.name(&["u_1"]);
        let lu_1 = b.l_param(u_1);
        let sort_u1 = b.sort(lu_1);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);
        let b5 = b.bvar(5);
        let b6 = b.bvar(6);
        let b7 = b.bvar(7);

        // 1. `Impl (α : Type) (β : α → Type) : Type`
        //    | leaf : Impl α β
        //    | node (k : α) (v : β k) (sub : Impl α β) : Impl α β
        let impl_n = b.name(&["Impl"]);
        let impl_leaf = b.name(&["Impl", "leaf"]);
        let impl_node = b.name(&["Impl", "node"]);
        let impl_rec = b.name(&["Impl", "rec"]);
        let impl_c = b.cnst(impl_n, &[]);
        let impl_leaf_c = b.cnst(impl_leaf, &[]);
        let impl_node_c = b.cnst(impl_node, &[]);
        let impl_rec_c = b.cnst(impl_rec, &[lu_1]);

        let alpha_to_type = b.pi(&[b0], type0);
        let impl_ty = b.pi(&[type0, alpha_to_type], type0);
        let impl_10 = b.app(impl_c, &[b1, b0]);
        let impl_leaf_ty = b.pi(&[type0, alpha_to_type], impl_10);
        // under (α, β, k, v, sub): α=#4, β=#3, k=#2, v=#1, sub=#0
        let impl_32 = b.app(impl_c, &[b3, b2]);
        let impl_43 = b.app(impl_c, &[b4, b3]);
        let v_ty = b.app(b1, &[b0]);
        let impl_node_ty = b.pi(&[type0, alpha_to_type, b1, v_ty, impl_32], impl_43);

        // Impl.rec.{u_1}
        let impl_mot = b.pi(&[impl_10], sort_u1);
        let impl_leaf_21 = b.app(impl_leaf_c, &[b2, b1]);
        let impl_m_leaf = b.app(b0, &[impl_leaf_21]);
        // under (α=#3, β=#2, mot=#1, leaf=#0):
        //   k : α=#3
        //   v : (depth +1: α=#4, β=#3, mot=#2, leaf=#1, k=#0) -> β k = b3 b0
        //   sub : (depth +2: α=#5, β=#4, ...) -> Impl b5 b4
        //   sub_ih : (depth +3: α=#6, β=#5, mot=#4, ..., sub=#0) -> b4 b0
        //   ret : (depth +4: α=#7, β=#6, mot=#5, leaf=#4, k=#3, v=#2, sub=#1, sub_ih=#0) -> b5 (Impl.node b7 b6 b3 b2 b1)
        let impl_m_node_v_ty = b.app(b3, &[b0]);
        let impl_54 = b.app(impl_c, &[b5, b4]);
        let impl_m_node_ih = b.app(b4, &[b0]);
        let impl_node_args = b.app(impl_node_c, &[b7, b6, b3, b2, b1]);
        let impl_m_node_ret = b.app(b5, &[impl_node_args]);
        let impl_m_node = b.pi(&[b3, impl_m_node_v_ty, impl_54, impl_m_node_ih], impl_m_node_ret);
        // major at depth (α=#4, β=#3, mot=#2, leaf=#1, node=#0)
        let impl_rec_ret = b.app(b3, &[b0]);
        let impl_rec_ty = b.pi(
            &[type0, alpha_to_type, impl_mot, impl_m_leaf, impl_m_node, impl_43],
            impl_rec_ret,
        );
        let impl_rhs_leaf = b.lam(&[type0, alpha_to_type, impl_mot, impl_m_leaf, impl_m_node], b1);
        let impl_rhs_v_ty = b.app(b4, &[b0]);
        let impl_65 = b.app(impl_c, &[b6, b5]);
        let impl_rec_call = b.app(impl_rec_c, &[b7, b6, b5, b4, b3, b0]);
        let impl_rhs_node_body = b.app(b3, &[b2, b1, b0, impl_rec_call]);
        let impl_rhs_node = b.lam(
            &[
                type0,
                alpha_to_type,
                impl_mot,
                impl_m_leaf,
                impl_m_node,
                b4,
                impl_rhs_v_ty,
                impl_65,
            ],
            impl_rhs_node_body,
        );
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: impl_n,
                level_params: Box::new([]),
                ty: impl_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([impl_n]),
                ctors: Box::new([impl_leaf, impl_node]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: impl_leaf,
                    level_params: Box::new([]),
                    ty: impl_leaf_ty,
                    indep_ind: impl_n,
                    cidx: 0,
                    num_params: 2,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: impl_node,
                    level_params: Box::new([]),
                    ty: impl_node_ty,
                    indep_ind: impl_n,
                    cidx: 1,
                    num_params: 2,
                    num_fields: 3,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: impl_rec,
                level_params: Box::new([u_1]),
                ty: impl_rec_ty,
                all: Box::new([impl_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: impl_leaf,
                        nfields: 0,
                        rhs: impl_rhs_leaf,
                    },
                    RecursorRule {
                        ctor: impl_node,
                        nfields: 3,
                        rhs: impl_rhs_node,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 2. `Wrap (α : Type) (β : Type) : Type`
        //    Positive: `mk (inner : Impl α (fun _ : α => β)) : Wrap α β`
        //    Negative: `mk (inner : Impl α (fun _ : α => (β → Nat))) : Wrap α β`
        let wrap_n = b.name(&["Wrap"]);
        let wrap_mk = b.name(&["Wrap", "mk"]);
        let wrap_rec = b.name(&["Wrap", "rec"]);
        let wrap_c = b.cnst(wrap_n, &[]);
        let wrap_mk_c = b.cnst(wrap_mk, &[]);

        let wrap_ty = b.pi(&[type0, type0], type0);
        // Under (α=#1, β=#0) and inside `fun (_ : α) => ...`: α=#2, β=#1
        let lam_body_pos = b1;
        let lam_body_neg = b.pi(&[b1], nat_c);
        let lam_family_pos = b.lam(&[b1], lam_body_pos);
        let lam_family_neg = b.lam(&[b1], lam_body_neg);
        let lam_family = if negative_wrapper {
            lam_family_neg
        } else {
            lam_family_pos
        };
        let wrap_inner_ty = b.app(impl_c, &[b1, lam_family]);
        let wrap_21 = b.app(wrap_c, &[b2, b1]);
        let wrap_mk_ty = b.pi(&[type0, type0, wrap_inner_ty], wrap_21);

        let wrap_10 = b.app(wrap_c, &[b1, b0]);
        let wrap_mot = b.pi(&[wrap_10], sort_u1);
        // under (α=#2, β=#1, mot=#0) -> inner_ty uses α=#2, β=#1
        let lam_body_at_mot = if negative_wrapper { b.pi(&[b2], nat_c) } else { b2 };
        let lam_at_mot = b.lam(&[b2], lam_body_at_mot);
        let wrap_inner_at_mot = b.app(impl_c, &[b2, lam_at_mot]);
        let wrap_mk_320 = b.app(wrap_mk_c, &[b3, b2, b0]);
        let wrap_m_mk_ret = b.app(b1, &[wrap_mk_320]);
        let wrap_m_mk = b.pi(&[wrap_inner_at_mot], wrap_m_mk_ret);
        let wrap_32 = b.app(wrap_c, &[b3, b2]);
        let wrap_rec_ret = b.app(b2, &[b0]);
        let wrap_rec_ty = b.pi(
            &[type0, type0, wrap_mot, wrap_m_mk, wrap_32],
            wrap_rec_ret,
        );
        let wrap_rhs_lam_body = if negative_wrapper { b.pi(&[b3], nat_c) } else { b3 };
        let wrap_rhs_lam = b.lam(&[b3], wrap_rhs_lam_body);
        let wrap_inner_at_rhs = b.app(impl_c, &[b3, wrap_rhs_lam]);
        let wrap_rhs_body = b.app(b1, &[b0]);
        let wrap_rhs = b.lam(&[type0, type0, wrap_mot, wrap_m_mk, wrap_inner_at_rhs], wrap_rhs_body);

        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: wrap_n,
                level_params: Box::new([]),
                ty: wrap_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([wrap_n]),
                ctors: Box::new([wrap_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: wrap_mk,
                level_params: Box::new([]),
                ty: wrap_mk_ty,
                indep_ind: wrap_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: wrap_rec,
                level_params: Box::new([u_1]),
                ty: wrap_rec_ty,
                all: Box::new([wrap_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: wrap_mk,
                    nfields: 1,
                    rhs: wrap_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 3. `PrefixNode (α : Type) (β : Type) : Type | node (m : Wrap α (PrefixNode α β)) : PrefixNode α β`
        let pnode_n = b.name(&["PrefixNode"]);
        let pnode_mk = b.name(&["PrefixNode", "node"]);
        let pnode_rec = b.name(&["PrefixNode", "rec"]);
        let pnode_rec1 = b.name(&["PrefixNode", "rec_1"]);
        let pnode_rec2 = b.name(&["PrefixNode", "rec_2"]);
        let pnode_c = b.cnst(pnode_n, &[]);
        let pnode_mk_c = b.cnst(pnode_mk, &[]);
        let pnode_rec_c = b.cnst(pnode_rec, &[lu_1]);
        let pnode_rec1_c = b.cnst(pnode_rec1, &[lu_1]);
        let pnode_rec2_c = b.cnst(pnode_rec2, &[lu_1]);

        let pnode_ty = b.pi(&[type0, type0], type0);
        // At depth (α=#1, β=#0):
        let pnode_10 = b.app(pnode_c, &[b1, b0]);
        let wrap_pnode_10 = b.app(wrap_c, &[b1, pnode_10]);
        let pnode_21 = b.app(pnode_c, &[b2, b1]);
        let pnode_mk_ty = b.pi(&[type0, type0, wrap_pnode_10], pnode_21);

        // Motives at param depth 2 (α=#1, β=#0):
        //   mot1 : PrefixNode α β → Sort u_1        (depth 2: α=#1, β=#0)
        //   mot2 : Wrap α (PrefixNode α β) → Sort u_1 (depth 3: α=#2, β=#1)
        //   mot3 : Impl α (fun _ => PrefixNode α β) → Sort u_1 (depth 4: α=#3, β=#2)
        let mot1 = b.pi(&[pnode_10], sort_u1);
        let wrap_pnode_21 = b.app(wrap_c, &[b2, pnode_21]);
        let mot2 = b.pi(&[wrap_pnode_21], sort_u1);
        let pnode_43 = b.app(pnode_c, &[b4, b3]);
        let lam_pnode_43 = b.lam(&[b3], pnode_43);
        let impl_pnode_32 = b.app(impl_c, &[b3, lam_pnode_43]);
        let mot3 = b.pi(&[impl_pnode_32], sort_u1);

        // Minors (total motives m=3):
        // m0 (`PrefixNode.node`), at depth 5 (α=#4, β=#3, mot1=#2, mot2=#1, mot3=#0):
        //   fields: (m : Wrap α (PrefixNode α β)) [depth 6: α=#5,β=#4,m1=#3,m2=#2,m3=#1,m=#0]
        //   ih: (m_ih : mot2 m) [depth 7: α=#6,β=#5,m1=#4,m2=#3,m3=#2,m=#1,m_ih=#0]
        let wrap_pnode_43 = b.app(wrap_c, &[b4, pnode_43]);
        let m0_ih = b.app(b2, &[b0]);
        let pnode_mk_651 = b.app(pnode_mk_c, &[b6, b5, b1]);
        let m0_ret = b.app(b4, &[pnode_mk_651]);
        let m0 = b.pi(&[wrap_pnode_43, m0_ih], m0_ret);

        // m1 (`Wrap.mk`), at depth 6 (α=#5, β=#4, mot1=#3, mot2=#2, mot3=#1, m0=#0):
        //   fields: (inner : Impl α (fun _ => PrefixNode α β))
        //   ih: (inner_ih : mot3 inner)
        let pnode_65 = b.app(pnode_c, &[b6, b5]);
        let lam_pnode_65 = b.lam(&[b5], pnode_65);
        let impl_pnode_54 = b.app(impl_c, &[b5, lam_pnode_65]);
        let m1_ih = b.app(b2, &[b0]);
        let pnode_76 = b.app(pnode_c, &[b7, b6]);
        let wrap_mk_7_pnode = b.app(wrap_mk_c, &[b7, pnode_76, b1]);
        let m1_ret = b.app(b4, &[wrap_mk_7_pnode]);
        let m1 = b.pi(&[impl_pnode_54, m1_ih], m1_ret);

        // m2 (`Impl.leaf`), at depth 7 (α=#6, β=#5, mot1=#4, mot2=#3, mot3=#2, m0=#1, m1=#0):
        let lam_pnode_76 = b.lam(&[b6], pnode_76);
        let impl_leaf_6 = b.app(impl_leaf_c, &[b6, lam_pnode_76]);
        let m2 = b.app(b2, &[impl_leaf_6]);

        // m3 (`Impl.node`), at depth 8 (α=#7, β=#6, mot1=#5, mot2=#4, mot3=#3, m0=#2, m1=#1, m2=#0):
        let b8 = b.bvar(8);
        let b9 = b.bvar(9);
        let b10 = b.bvar(10);
        let b12 = b.bvar(12);
        let b13 = b.bvar(13);
        let pnode_98 = b.app(pnode_c, &[b9, b8]);
        let lam_pnode_98 = b.lam(&[b8], pnode_98);
        let m3_v_ty = b.app(lam_pnode_98, &[b0]);
        let pnode_109 = b.app(pnode_c, &[b10, b9]);
        let lam_pnode_109 = b.lam(&[b9], pnode_109);
        let m3_sub_ty = b.app(impl_c, &[b9, lam_pnode_109]);
        let m3_v_ih = b.app(b8, &[b1]); // at depth +3: mot1=#5+3=8, v=#1
        let m3_sub_ih = b.app(b7, &[b1]); // at depth +4: mot3=#3+4=7, sub=#1
        let pnode_1312 = b.app(pnode_c, &[b13, b12]);
        let lam_pnode_1312 = b.lam(&[b12], pnode_1312);
        let impl_node_m3 = b.app(impl_node_c, &[b12, lam_pnode_1312, b4, b3, b2]);
        let m3_ret = b.app(b8, &[impl_node_m3]);
        let m3 = b.pi(&[b7, m3_v_ty, m3_sub_ty, m3_v_ih, m3_sub_ih], m3_ret);

        // Majors at depth 9 (α=#8, β=#7, mot1=#6, mot2=#5, mot3=#4, m0=#3, m1=#2, m2=#1, m3=#0):
        let pnode_87 = b.app(pnode_c, &[b8, b7]);
        let wrap_pnode_87 = b.app(wrap_c, &[b8, pnode_87]);
        let lam_pnode_98_maj = b.lam(&[b8], pnode_98);
        let impl_pnode_87 = b.app(impl_c, &[b8, lam_pnode_98_maj]);

        let rec0_ret = b.app(b7, &[b0]);
        let rec1_ret = b.app(b6, &[b0]);
        let rec2_ret = b.app(b5, &[b0]);
        let rec0_ty = b.pi(&[type0, type0, mot1, mot2, mot3, m0, m1, m2, m3, pnode_87], rec0_ret);
        let rec1_ty = b.pi(&[type0, type0, mot1, mot2, mot3, m0, m1, m2, m3, wrap_pnode_87], rec1_ret);
        let rec2_ty = b.pi(&[type0, type0, mot1, mot2, mot3, m0, m1, m2, m3, impl_pnode_87], rec2_ret);

        // Rules:
        // rec0 (`PrefixNode.node`): fun α β mot1 mot2 mot3 m0 m1 m2 m3 m => m0 m (PrefixNode.rec_1 ...)
        //   major binder at depth 9: α=#8, β=#7 -> wrap_pnode_87
        //   body at depth 10: α=#9, β=#8, mot1=#7, mot2=#6, mot3=#5, m0=#4, m1=#3, m2=#2, m3=#1, m=#0
        let rec1_call = b.app(pnode_rec1_c, &[b9, b8, b7, b6, b5, b4, b3, b2, b1, b0]);
        let rhs0_body = b.app(b4, &[b0, rec1_call]);
        let rhs0 = b.lam(
            &[type0, type0, mot1, mot2, mot3, m0, m1, m2, m3, wrap_pnode_87],
            rhs0_body,
        );

        // rec1 (`Wrap.mk`): fun α β mot1 mot2 mot3 m0 m1 m2 m3 inner => m1 inner (PrefixNode.rec_2 ...)
        //   major binder at depth 9: α=#8, β=#7 -> impl_pnode_87
        let rec2_call_1 = b.app(pnode_rec2_c, &[b9, b8, b7, b6, b5, b4, b3, b2, b1, b0]);
        let rhs1_body = b.app(b3, &[b0, rec2_call_1]);
        let rhs1 = b.lam(
            &[type0, type0, mot1, mot2, mot3, m0, m1, m2, m3, impl_pnode_87],
            rhs1_body,
        );

        // rec2 (`Impl.leaf`): fun α β mot1 mot2 mot3 m0 m1 m2 m3 => m2
        let rhs2_leaf = b.lam(&[type0, type0, mot1, mot2, mot3, m0, m1, m2, m3], b1);

        // rec2 (`Impl.node`): fun α β mot1 mot2 mot3 m0 m1 m2 m3 k v sub => m3 k v sub (rec v) (rec_2 sub)
        //   at depth 9 (before k): α=#8, β=#7, mot1=#6, mot2=#5, mot3=#4, m0=#3, m1=#2, m2=#1, m3=#0
        //   at v (depth 10): α=#9, β=#8, ..., k=#0 -> (fun _ : #9 => PrefixNode #10 #9) #0
        //   at sub (depth 11): α=#10, β=#9, ..., k=#1, v=#0 -> Impl #10 (fun _ : #10 => PrefixNode #11 #10)
        //   at body (depth 12): α=#11, β=#10, mot1=#9, mot2=#8, mot3=#7, m0=#6, m1=#5, m2=#4, m3=#3, k=#2, v=#1, sub=#0
        let b11 = b.bvar(11);
        let pnode_109_r2 = b.app(pnode_c, &[b10, b9]);
        let lam_pnode_109_r2 = b.lam(&[b9], pnode_109_r2);
        let rhs2_v_ty = b.app(lam_pnode_109_r2, &[b0]);
        let pnode_1110 = b.app(pnode_c, &[b11, b10]);
        let lam_pnode_1110 = b.lam(&[b10], pnode_1110);
        let rhs2_sub_ty = b.app(impl_c, &[b10, lam_pnode_1110]);
        let rec_v_call = b.app(pnode_rec_c, &[b11, b10, b9, b8, b7, b6, b5, b4, b3, b1]);
        let rec2_sub_call = b.app(pnode_rec2_c, &[b11, b10, b9, b8, b7, b6, b5, b4, b3, b0]);
        let rhs2_node_body = b.app(b3, &[b2, b1, b0, rec_v_call, rec2_sub_call]);
        let rhs2_node = b.lam(
            &[
                type0,
                type0,
                mot1,
                mot2,
                mot3,
                m0,
                m1,
                m2,
                m3,
                b8,
                rhs2_v_ty,
                rhs2_sub_ty,
            ],
            rhs2_node_body,
        );

        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: pnode_n,
                level_params: Box::new([]),
                ty: pnode_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([pnode_n]),
                ctors: Box::new([pnode_mk]),
                num_nested: 2,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pnode_mk,
                level_params: Box::new([]),
                ty: pnode_mk_ty,
                indep_ind: pnode_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![
                RecursorInfo {
                    name: pnode_rec,
                    level_params: Box::new([u_1]),
                    ty: rec0_ty,
                    all: Box::new([pnode_n]),
                    num_params: 2,
                    num_indices: 0,
                    num_motives: 3,
                    num_minors: 4,
                    rules: Box::new([RecursorRule {
                        ctor: pnode_mk,
                        nfields: 1,
                        rhs: rhs0,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: pnode_rec1,
                    level_params: Box::new([u_1]),
                    ty: rec1_ty,
                    all: Box::new([pnode_n]),
                    num_params: 2,
                    num_indices: 0,
                    num_motives: 3,
                    num_minors: 4,
                    rules: Box::new([RecursorRule {
                        ctor: wrap_mk,
                        nfields: 1,
                        rhs: rhs1,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: pnode_rec2,
                    level_params: Box::new([u_1]),
                    ty: rec2_ty,
                    all: Box::new([pnode_n]),
                    num_params: 2,
                    num_indices: 0,
                    num_motives: 3,
                    num_minors: 4,
                    rules: Box::new([
                        RecursorRule {
                            ctor: impl_leaf,
                            nfields: 0,
                            rhs: rhs2_leaf,
                        },
                        RecursorRule {
                            ctor: impl_node,
                            nfields: 3,
                            rhs: rhs2_node,
                        },
                    ]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );
        b.finish()
    }

    let good_arena = build_arena(false);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "PrefixNode-style nested constant-domain lambda MUST pass on {threads} threads, got {out:?}"
        );
    }

    let bad_arena = build_arena(true);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "IND_BAD_NESTED"),
            "negative lambda wrapper MUST reject with IND_BAD_NESTED on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn issue197_lazy_type_annotations_and_lazy_persistent_levels_parallel_parity() {
    fn build_arena(poisoned_out_param: bool, use_out_param_in_ind: bool) -> GlobalArena {
        let mut b = Builder::new();
        let _false_n = b.add_false();
        let (true_n, true_intro) = b.add_true();
        let (nat_n, nat_zero, nat_succ, _nat_rec) = b.add_nat();
        let (box_n, box_mk) = b.add_box_inductive();
        // `Rose` nests inside `Box.{0}` whose `result_level` (`Succ(u)`) is persisted at `>= base_levels_len`
        let _rose = b.add_nested_rose(nat_n, box_n, box_mk);

        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let nat_c = b.cnst(nat_n, &[]);
        let zero_c = b.cnst(nat_zero, &[]);
        let succ_c = b.cnst(nat_succ, &[]);

        // `outParam` (genuine vs poisoned) placed concurrently alongside independent inductives & theorems.
        let out_n = b.name(&["outParam"]);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let out_ty = b.pi(&[sort_u], sort_u);
        let out_val_bad_body = b.pi(&[true_c], b1);
        let out_val = if poisoned_out_param {
            b.lam(&[sort_u], out_val_bad_body)
        } else {
            b.lam(&[sort_u], b0)
        };
        b.arena.push_decl(Decl::Definition {
            name: out_n,
            level_params: Box::new([u]),
            ty: out_ty,
            val: out_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([out_n]),
        });

        // Fan-out of independent inductives (none touch `outParam` -> lazy check skips `outParam`!)
        let prop = b.prop();
        for idx in 0..16usize {
            let ind_n = b.name(&[&format!("Indep{idx}")]);
            let ctor_n = b.name(&[&format!("Indep{idx}"), "mk"]);
            let rec_n = b.name(&[&format!("Indep{idx}"), "rec"]);
            let ind_c = b.cnst(ind_n, &[]);
            let ctor_c = b.cnst(ctor_n, &[]);
            let mot = b.pi(&[ind_c], sort_u);
            let min = b.app(b0, &[ctor_c]);
            let rec_ret = b.app(b2, &[b0]);
            let rec_ty = b.pi(&[mot, min, ind_c], rec_ret);
            let rhs = b.lam(&[mot, min], b0);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: ind_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([ind_n]),
                    ctors: Box::new([ctor_n]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: ctor_n,
                    level_params: Box::new([]),
                    ty: ind_c,
                    indep_ind: ind_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: rec_n,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([ind_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: ctor_n,
                        nfields: 0,
                        rhs,
                    }]),
                    k: true,
                    is_unsafe: false,
                }],
            );
        }

        // Fan-out of independent theorems after `Box` persisted `result_level`
        let mut cur_nat = zero_c;
        for idx in 0..32usize {
            let thm_n = b.name(&[&format!("thm_{idx}")]);
            let id_n = b.name(&[&format!("id_{idx}")]);
            cur_nat = b.app(succ_c, &[cur_nat]);
            b.arena.push_decl(Decl::Definition {
                name: id_n,
                level_params: Box::new([]),
                ty: nat_c,
                val: cur_nat,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([id_n]),
            });
            b.arena.push_decl(Decl::Theorem {
                name: thm_n,
                level_params: Box::new([]),
                ty: true_c,
                val: intro_c,
                all: Box::new([thm_n]),
            });
        }

        if use_out_param_in_ind {
            let ann_n = b.name(&["AnnInd"]);
            let ann_mk = b.name(&["AnnInd", "mk"]);
            let ann_rec = b.name(&["AnnInd", "rec"]);
            let ann_c = b.cnst(ann_n, &[]);
            let ann_mk_c = b.cnst(ann_mk, &[]);
            let out_0 = b.cnst(out_n, &[LevelId::ZERO]);
            let wrapped_true = b.app(out_0, &[true_c]);
            let mk_ty = b.pi(&[wrapped_true], ann_c);
            let mot = b.pi(&[ann_c], sort_u);
            let ann_mk_0 = b.app(ann_mk_c, &[b0]);
            let min_ret = b.app(b1, &[ann_mk_0]);
            let min = b.pi(&[true_c], min_ret);
            let rec_ret = b.app(b2, &[b0]);
            let rec_ty = b.pi(&[mot, min, ann_c], rec_ret);
            let rhs_body = b.app(b1, &[b0]);
            let rhs = b.lam(&[mot, min, true_c], rhs_body);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: ann_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([ann_n]),
                    ctors: Box::new([ann_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: ann_mk,
                    level_params: Box::new([]),
                    ty: mk_ty,
                    indep_ind: ann_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: ann_rec,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([ann_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: ann_mk,
                        nfields: 1,
                        rhs,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );
        }

        b.finish()
    }

    // 1. Genuine `outParam` + `Rose` (reads persisted `Box.result_level`) + unrelated fan-out
    let good_arena = build_arena(false, true);
    let mut baseline: Option<(usize, usize, usize, usize, usize)> = None;
    for threads in [1usize, 4, 8] {
        let cfg = CheckConfig {
            num_threads: threads,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
        };
        let (out, stats) = check_arena_with_config(&good_arena, cfg);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "genuine lazy outParam + persisted Rose MUST accept on {threads} threads, got {out:?}"
        );
        let summary = (
            stats.total_decls,
            stats.safe_checked,
            stats.inductive_blocks,
            stats.unsafe_skipped,
            stats.trust_axioms,
        );
        if let Some(exp) = baseline {
            assert_eq!(summary, exp, "stats mismatch across threads={threads}");
        } else {
            baseline = Some(summary);
        }
    }

    // 2. Poisoned `outParam` NOT referenced by any inductive -> still Accepted (outParam itself is a valid def!)
    let unused_poison_arena = build_arena(true, false);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&unused_poison_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "unused poisoned outParam with independent inductives MUST accept on {threads} threads, got {out:?}"
        );
    }

    // 3. Poisoned `outParam` actually referenced by `AnnInd` -> MUST Reject across 1/4/8 threads!
    let used_poison_arena = build_arena(true, true);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&used_poison_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "IND_BAD_RECURSOR"),
            "used poisoned outParam MUST reject with IND_BAD_RECURSOR on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn incremental_axiom_upgrade_referencing_nat_rec_matches_full_check() {
    use fast_lean_kernel::kernel::decl::{topo_sort_olean_arena, IncrementalCheckSession};

    let build_base_and_upgrade = || {
        let mut b = Builder::new();
        let (true_n, intro_n) = b.add_true();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(intro_n, &[]);
        let review_truth_n = b.name(&["ReviewTruth"]);

        // Declare `ReviewTruth.{u} : True` BEFORE the `Nat` inductive block.
        let review_truth_idx = b.arena.decls.len();
        b.arena.push_decl(Decl::Axiom {
            name: review_truth_n,
            level_params: Box::new([u]),
            ty: true_c,
            is_unsafe: false,
        });

        let (_nat_n, _zero_n, _succ_n, rec_n) = b.add_nat();
        let rec_did = b.arena.get_decl_id(rec_n).expect("Nat.rec registered");
        let rec_ty = match b.arena.get_decl(rec_did) {
            Decl::Recursor(info) => info.ty,
            other => panic!("expected Nat.rec recursor, got {other:?}"),
        };
        let rec_c = b.cnst(rec_n, &[lu]);
        let ignore_fn = b.lam(&[rec_ty], intro_c);
        let upgrade_val = b.app(ignore_fn, &[rec_c]);
        let upgrade_decl = Decl::Theorem {
            name: review_truth_n,
            level_params: Box::new([u]),
            ty: true_c,
            val: upgrade_val,
            all: Box::new([review_truth_n]),
        };
        (b.arena, review_truth_idx, upgrade_decl)
    };

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 64,
    };

    // 1. Full check (`topo_sort_olean_arena` + `check_arena_with_config`) -> Accepted.
    let (mut full_arena, review_idx_full, upgrade_full) = build_base_and_upgrade();
    full_arena.decls[review_idx_full] = upgrade_full;
    topo_sort_olean_arena(&mut full_arena).expect("full topo sort succeeds");
    let (full_out, _) = check_arena_with_config(&full_arena, cfg);
    assert!(
        matches!(full_out, KernelOutcome::Accepted),
        "full check must accept ReviewTruth upgraded with Nat.rec, got {full_out:?}"
    );

    // 2. Incremental check (`IncrementalCheckSession::check_delta`) -> Accepted (parity!).
    let (mut inc_arena, review_idx, upgrade_inc) = build_base_and_upgrade();
    let base_ckpt = inc_arena.checkpoint();
    let (session_res, _) = IncrementalCheckSession::new(&inc_arena, cfg);
    let mut session = session_res.expect("base arena verifies");

    let saved_decl = inc_arena.decls[review_idx].clone();
    inc_arena.decls[review_idx] = upgrade_inc;
    let (inc_out, _) = session.check_delta(&inc_arena, 2, &[], &[review_idx]);
    assert!(
        matches!(inc_out, KernelOutcome::Accepted),
        "incremental check_delta must accept ReviewTruth upgraded with Nat.rec, got {inc_out:?}"
    );

    inc_arena.decls[review_idx] = saved_decl;
    session.rollback_delta(None);
    inc_arena.rollback(base_ckpt);

    // 3. Genuine external cycle through an inductive block (`ReviewTruth -> CycleInd.mk -> ReviewTruth`)
    //    must still be rejected with CYCLIC_DECL.
    let mut cyc_builder = Builder::new();
    let (true_n, intro_n) = cyc_builder.add_true();
    let true_c = cyc_builder.cnst(true_n, &[]);
    let intro_c = cyc_builder.cnst(intro_n, &[]);
    let review_n = cyc_builder.name(&["ReviewTruthMono"]);
    let review_c = cyc_builder.cnst(review_n, &[]);
    let rev_idx = cyc_builder.arena.decls.len();
    cyc_builder.arena.push_decl(Decl::Axiom {
        name: review_n,
        level_params: Box::new([]),
        ty: true_c,
        is_unsafe: false,
    });
    // Inductive `CycInd : Prop` whose constructor takes `_ : Eq` / references `ReviewTruthMono`
    // in a type-level application `P ReviewTruthMono -> CycInd`.
    let pred_n = cyc_builder.name(&["PredOnTrue"]);
    let prop = cyc_builder.prop();
    let pred_ty = cyc_builder.pi(&[true_c], prop);
    cyc_builder.arena.push_decl(Decl::Axiom {
        name: pred_n,
        level_params: Box::new([]),
        ty: pred_ty,
        is_unsafe: false,
    });
    let pred_c = cyc_builder.cnst(pred_n, &[]);
    let pred_rev = cyc_builder.app(pred_c, &[review_c]);
    let u = cyc_builder.name(&["u"]);
    let lu = cyc_builder.l_param(u);
    let sort_u = cyc_builder.sort(lu);
    let ind_n = cyc_builder.name(&["CycInd"]);
    let ctor_n = cyc_builder.name(&["CycInd", "mk"]);
    let rec_n = cyc_builder.name(&["CycInd", "rec"]);
    let ind_c = cyc_builder.cnst(ind_n, &[]);
    let ctor_ty = cyc_builder.pi(&[pred_rev], ind_c);
    let mot_ty = cyc_builder.pi(&[ind_c], sort_u);
    let b0 = cyc_builder.bvar(0);
    let b1 = cyc_builder.bvar(1);
    let b2 = cyc_builder.bvar(2);
    let ctor_c = cyc_builder.cnst(ctor_n, &[]);
    let ctor_app = cyc_builder.app(ctor_c, &[b0]);
    let minor_ret = cyc_builder.app(b1, &[ctor_app]);
    let minor_ty = cyc_builder.pi(&[pred_rev], minor_ret);
    let rec_ret = cyc_builder.app(b2, &[b0]);
    let rec_ty = cyc_builder.pi(&[mot_ty, minor_ty, ind_c], rec_ret);
    let rhs_body = cyc_builder.app(b1, &[b0]);
    let rhs = cyc_builder.lam(&[mot_ty, minor_ty, pred_rev], rhs_body);
    cyc_builder.arena.push_inductive_block(
        vec![InductiveInfo {
            name: ind_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([ind_n]),
            ctors: Box::new([ctor_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ctor_n,
            level_params: Box::new([]),
            ty: ctor_ty,
            indep_ind: ind_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([u]),
            ty: rec_ty,
            all: Box::new([ind_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ctor_n,
                nfields: 1,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let (cyc_sess_res, _) = IncrementalCheckSession::new(&cyc_builder.arena, cfg);
    let mut cyc_sess = cyc_sess_res.expect("acyclic base with CycInd verifies");

    // Upgrade `ReviewTruthMono` to reference `CycInd`, closing `ReviewTruthMono -> CycInd (unit) -> ReviewTruthMono`.
    let ignore_ind = cyc_builder.lam(&[prop], intro_c);
    let cyc_upgrade_val = cyc_builder.app(ignore_ind, &[ind_c]);
    cyc_builder.arena.decls[rev_idx] = Decl::Theorem {
        name: review_n,
        level_params: Box::new([]),
        ty: true_c,
        val: cyc_upgrade_val,
        all: Box::new([review_n]),
    };
    let (cyc_out, _) = cyc_sess.check_delta(&cyc_builder.arena, 2, &[], &[rev_idx]);
    assert!(
        matches!(cyc_out, KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_DECL"),
        "external cycle through inductive constructor must be rejected with CYCLIC_DECL, got {cyc_out:?}"
    );
}

#[test]
fn incremental_upgraded_base_theorem_unfolded_by_delta_and_ordering_parity() {
    use fast_lean_kernel::kernel::decl::{
        topo_sort_arena_range_with_upgrades, topo_sort_olean_arena, IncrementalCheckSession,
    };

    let mut b = Builder::new();
    let prop = b.sort(LevelId::ZERO);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);

    let (true_n, intro_n) = b.add_true();
    let true_c = b.cnst(true_n, &[]);
    let intro_c = b.cnst(intro_n, &[]);

    // Base Prop-structure `Box : Prop` with single ctor `Box.mk : True -> Box`.
    let box_n = b.name(&["Box"]);
    let box_mk_n = b.name(&["Box", "mk"]);
    let box_rec_n = b.name(&["Box", "rec"]);
    let box_c = b.cnst(box_n, &[]);
    let box_mk_c = b.cnst(box_mk_n, &[]);
    let box_mk_ty = b.pi(&[true_c], box_c);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let mot_ty = b.pi(&[box_c], sort_u);
    let mk_b0 = b.app(box_mk_c, &[b0]);
    let minor_ret = b.app(b1, &[mk_b0]);
    let minor_ty = b.pi(&[true_c], minor_ret);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(&[mot_ty, minor_ty, box_c], rec_ret);
    let rhs_body = b.app(b1, &[b0]);
    let rhs = b.lam(&[mot_ty, minor_ty, true_c], rhs_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: box_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([box_n]),
            ctors: Box::new([box_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: box_mk_n,
            level_params: Box::new([]),
            ty: box_mk_ty,
            indep_ind: box_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: box_rec_n,
            level_params: Box::new([u]),
            ty: rec_ty,
            all: Box::new([box_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: box_mk_n,
                nfields: 1,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Base axiom `h_base : Box` and non-upgraded base wrapper `def wrap_h : Box := h_base`.
    let h_base_n = b.name(&["h_base"]);
    let h_base_c = b.cnst(h_base_n, &[]);
    let h_base_did = b.arena.push_decl(Decl::Axiom {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        is_unsafe: false,
    });
    let h_base_idx = h_base_did.0 as usize;

    let wrap_h_n = b.name(&["wrap_h"]);
    let wrap_h_c = b.cnst(wrap_h_n, &[]);
    b.arena.push_decl(Decl::Definition {
        name: wrap_h_n,
        level_params: Box::new([]),
        ty: box_c,
        val: h_base_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrap_h_n]),
    });

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 64,
    };
    let (sess_res, _) = IncrementalCheckSession::new(&b.arena, cfg);
    let mut session = sess_res.expect("base with Box + h_base + wrap_h verifies");
    let base_ckpt = b.arena.checkpoint();
    let orig_h_base = b.arena.decls[h_base_idx].clone();
    let orig_h_meta = b.arena.decl_meta[h_base_idx];

    // Delta in REVERSE order:
    //   base+0: `delta_use` projects `Box` through `wrap_h -> h_base -> Box.mk delta_dep`
    //   base+1: `delta_dep : True := True.intro`
    let delta_dep_n = b.name(&["delta_dep"]);
    let delta_dep_c = b.cnst(delta_dep_n, &[]);
    let delta_use_n = b.name(&["delta_use"]);
    let proj_wrap = b.arena.intern_proj(box_n, 0, wrap_h_c);
    b.arena.push_decl(Decl::Theorem {
        name: delta_use_n,
        level_params: Box::new([]),
        ty: true_c,
        val: proj_wrap,
        all: Box::new([delta_use_n]),
    });
    b.arena.push_decl(Decl::Theorem {
        name: delta_dep_n,
        level_params: Box::new([]),
        ty: true_c,
        val: intro_c,
        all: Box::new([delta_dep_n]),
    });

    // Upgrade `h_base` in-place to `theorem h_base : Box := Box.mk delta_dep`.
    let upgraded_val = b.app(box_mk_c, &[delta_dep_c]);
    b.arena.decls[h_base_idx] = Decl::Theorem {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        val: upgraded_val,
        all: Box::new([h_base_n]),
    };

    // Upgrade-aware range topo-sort must reorder `delta_dep` BEFORE `delta_use` despite the
    // dependency flowing through base `wrap_h -> upgraded h_base -> delta_dep`.
    topo_sort_arena_range_with_upgrades(&mut b.arena, base_ckpt.decls_len, &[h_base_idx])
        .expect("topo_sort_arena_range_with_upgrades succeeds");
    assert_eq!(
        b.arena.decls[base_ckpt.decls_len].name(),
        delta_dep_n,
        "delta_dep must be ordered before delta_use through wrap_h -> h_base"
    );
    assert_eq!(
        b.arena.decls[base_ckpt.decls_len + 1].name(),
        delta_use_n
    );

    let (inc_out, _) = session.check_delta(&b.arena, 2, &[], &[h_base_idx]);
    assert!(
        matches!(inc_out, KernelOutcome::Accepted),
        "incremental check_delta must accept delta unfolding upgraded base theorem, got {inc_out:?}"
    );

    // Roll back and verify an ill-typed upgraded base theorem is rejected BEFORE any dependent
    // delta declaration executes or unfolds it.
    session.rollback_delta(None);
    b.arena.decls[h_base_idx] = orig_h_base;
    b.arena.decl_meta[h_base_idx] = orig_h_meta;
    b.arena.rollback(base_ckpt);

    let bad_delta_n = b.name(&["bad_delta_consumer"]);
    let proj_wrap2 = b.arena.intern_proj(box_n, 0, wrap_h_c);
    // Consumer references `wrap_h` (hence `h_base`) and also has an intentional type mismatch (`prop`).
    b.arena.push_decl(Decl::Theorem {
        name: bad_delta_n,
        level_params: Box::new([]),
        ty: prop,
        val: proj_wrap2,
        all: Box::new([bad_delta_n]),
    });
    // Upgrade `h_base` with a well-scoped but ill-typed proof (`val = prop : Type 0`, expected `Box`).
    b.arena.decls[h_base_idx] = Decl::Theorem {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        val: prop,
        all: Box::new([h_base_n]),
    };
    let (bad_out, _) = session.check_delta(&b.arena, 2, &[], &[h_base_idx]);
    assert!(
        matches!(bad_out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH" && e.detail.contains("h_base")),
        "ill-typed upgraded base theorem must fail before dependent delta runs, got {bad_out:?}"
    );

    // Full-arena parity check on the valid upgraded arena (`topo_sort_olean_arena + check_arena_with_config`).
    session.rollback_delta(None);
    b.arena.decls[h_base_idx] = Decl::Theorem {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        val: b.app(box_mk_c, &[intro_c]),
        all: Box::new([h_base_n]),
    };
    b.arena.rollback(base_ckpt);
    let delta_dep_n2 = b.name(&["delta_dep_full"]);
    let delta_dep_c2 = b.cnst(delta_dep_n2, &[]);
    let delta_use_n2 = b.name(&["delta_use_full"]);
    let proj_wrap_full = b.arena.intern_proj(box_n, 0, wrap_h_c);
    b.arena.push_decl(Decl::Theorem {
        name: delta_use_n2,
        level_params: Box::new([]),
        ty: true_c,
        val: proj_wrap_full,
        all: Box::new([delta_use_n2]),
    });
    b.arena.push_decl(Decl::Theorem {
        name: delta_dep_n2,
        level_params: Box::new([]),
        ty: true_c,
        val: intro_c,
        all: Box::new([delta_dep_n2]),
    });
    let full_upgraded_val = b.app(box_mk_c, &[delta_dep_c2]);
    b.arena.decls[h_base_idx] = Decl::Theorem {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        val: full_upgraded_val,
        all: Box::new([h_base_n]),
    };
    topo_sort_olean_arena(&mut b.arena).expect("full topo sort succeeds");
    let (full_out, _) = check_arena_with_config(&b.arena, cfg);
    assert!(
        matches!(full_out, KernelOutcome::Accepted),
        "full check must accept upgraded arena, got {full_out:?}"
    );
}

// ============================================================================
// Issue #270: NbE / DefEq / Level Stability, No-Theorem-Unfold & GC Regressions
// ============================================================================

fn build_registered_env<'a>(arena: &'a GlobalArena) -> (fast_lean_kernel::kernel::KernelEnv<'a>, fast_lean_kernel::kernel::TcState<'a>) {
    use fast_lean_kernel::kernel::{KernelEnv, TcState};
    use fast_lean_kernel::types::DeclId;
    let mut env = KernelEnv::new(arena);
    for (i, d) in arena.decls.iter().enumerate() {
        env.registered.insert(d.name(), DeclId(i as u32));
        match d {
            Decl::Constructor(c) => {
                env.ctors.insert(c.name, c.clone());
            }
            Decl::Recursor(r) => {
                env.recs.insert(r.name, r.clone());
            }
            _ => {}
        }
    }
    let tc = TcState::new(arena);
    (env, tc)
}

#[test]
fn issue270_forbid_whnf_delta_unfold_of_theorem_and_omega_no_hang() {
    use fast_lean_kernel::kernel::{defeq, whnf};

    let mut b = Builder::new();
    let prop = b.prop();
    let p_n = b.name(&["P"]);
    let q_n = b.name(&["Q"]);
    let p_c = b.cnst(p_n, &[]);
    let q_c = b.cnst(q_n, &[]);
    let thm_omega1_n = b.name(&["thm_omega_1"]);
    let thm_omega2_n = b.name(&["thm_omega_2"]);
    let thm_other_n = b.name(&["thm_other"]);
    let thm_omega1_c = b.cnst(thm_omega1_n, &[]);
    let thm_omega2_c = b.cnst(thm_omega2_n, &[]);
    let thm_other_c = b.cnst(thm_other_n, &[]);

    // Self-referential / non-terminating omega-style proof bodies: if `whnf` or `unfold_definition_step`
    // ever delta-unfolded `Decl::Theorem`, evaluating these would diverge indefinitely.
    b.arena.push_decl(Decl::Axiom {
        name: p_n,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    b.arena.push_decl(Decl::Axiom {
        name: q_n,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    b.arena.push_decl(Decl::Theorem {
        name: thm_omega1_n,
        level_params: Box::new([]),
        ty: p_c,
        val: thm_omega1_c,
        all: Box::new([thm_omega1_n]),
    });
    b.arena.push_decl(Decl::Theorem {
        name: thm_omega2_n,
        level_params: Box::new([]),
        ty: p_c,
        val: thm_omega2_c,
        all: Box::new([thm_omega2_n]),
    });
    b.arena.push_decl(Decl::Theorem {
        name: thm_other_n,
        level_params: Box::new([]),
        ty: q_c,
        val: thm_other_c,
        all: Box::new([thm_other_n]),
    });

    let (env, mut tc) = build_registered_env(&b.arena);

    // 1. `whnf`, `whnf_core`, `whnf_abbrev`, and `unfold_definition_step` NEVER unfold `Decl::Theorem`.
    assert_eq!(whnf::whnf(&env, &mut tc, thm_omega1_c).unwrap(), thm_omega1_c);
    assert_eq!(whnf::whnf_core(&env, &mut tc, thm_omega1_c).unwrap(), thm_omega1_c);
    assert_eq!(whnf::whnf_abbrev(&env, &mut tc, thm_omega1_c).unwrap(), thm_omega1_c);
    assert_eq!(whnf::unfold_definition_step(&env, &mut tc, thm_omega1_c).unwrap(), None);

    // 2. Two distinct `Decl::Theorem`s with the same `Prop` type are def-eq via Proof Irrelevance
    // without ever unfolding their proof bodies.
    assert!(defeq::is_def_eq(&env, &mut tc, thm_omega1_c, thm_omega2_c).unwrap());

    // 3. Two `Decl::Theorem`s with distinct `Prop` types are NOT def-eq and do not hang.
    assert!(!defeq::is_def_eq(&env, &mut tc, thm_omega1_c, thm_other_c).unwrap());
}

#[test]
fn issue270_cross_module_reentry_depth_guardrail_protects_os_stack() {
    use fast_lean_kernel::kernel::{defeq, whnf, TcState};

    let handle = std::thread::Builder::new()
        .name("issue270-reentry-2mb".into())
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let mut b = Builder::new();
            let l1 = b.l_succ(LevelId::ZERO);
            let (nat_n, _zero_n, _succ_n, _nat_rec_n) = b.add_nat();
            let (eq_n, _refl_n) = b.add_eq();
            let eq_rec_n = b.name(&["Eq", "rec"]);

            let nat_c = b.cnst(nat_n, &[]);
            let zero_lit = b.arena.intern_nat_u64(0);
            let eq_1 = b.cnst(eq_n, &[l1]);
            let eq_rec_1_1 = b.cnst(eq_rec_n, &[l1, l1]);
            let b0 = b.bvar(0);

            // Build nested dependent K-like `Eq.rec` tower:
            //   rec_0 = 0
            //   ax_k  : Eq Nat rec_{k-1} 0
            //   rec_k = Eq.rec Nat rec_{k-1} (fun x _ => Nat) 0 0 ax_k
            // Reducing `rec_k` invokes `whnf -> try_k_like_reduction -> defeq::is_def_eq(0, rec_{k-1}) -> whnf_core(rec_{k-1})`.
            let depth = (TcState::MAX_REENTRY_DEPTH as usize) + 8;
            let mut tower = Vec::with_capacity(depth + 1);
            tower.push(zero_lit);
            for k in 1..=depth {
                let prev = tower[k - 1];
                let eq_prev_0 = b.app(eq_1, &[nat_c, prev, zero_lit]);
                let ax_n = b.name(&[&format!("ax_reentry_{k}")]);
                b.arena.push_decl(Decl::Axiom {
                    name: ax_n,
                    level_params: Box::new([]),
                    ty: eq_prev_0,
                    is_unsafe: false,
                });
                let ax_c = b.cnst(ax_n, &[]);
                let eq_prev_b0 = b.app(eq_1, &[nat_c, prev, b0]);
                let mot = b.lam(&[nat_c, eq_prev_b0], nat_c);
                let rec_k = b.app(eq_rec_1_1, &[nat_c, prev, mot, zero_lit, zero_lit, ax_c]);
                tower.push(rec_k);
            }

            let (env, mut tc) = build_registered_env(&b.arena);

            // Shallow tower succeeds cleanly and leaves `reentry_depth == 0`.
            assert_eq!(whnf::whnf(&env, &mut tc, tower[4]).unwrap(), zero_lit);
            assert_eq!(tc.reentry_depth, 0);

            // Deep tower exceeds `TcState::MAX_REENTRY_DEPTH` and returns structured error
            // without overflowing the 2 MiB thread stack, restoring `reentry_depth == 0`.
            tc.scratch.clear_caches_o1();
            let err = whnf::whnf(&env, &mut tc, tower[depth])
                .expect_err("deep cross-module reentry must return REENTRY_DEPTH_EXCEEDED");
            assert_eq!(err.code, "REENTRY_DEPTH_EXCEEDED", "err={err:?}");
            assert_eq!(tc.reentry_depth, 0);

            // Direct `is_def_eq` reentry check when already at limit.
            tc.reentry_depth = TcState::MAX_REENTRY_DEPTH;
            let defeq_err = defeq::is_def_eq(&env, &mut tc, tower[1], zero_lit)
                .expect_err("is_def_eq at MAX_REENTRY_DEPTH must return REENTRY_DEPTH_EXCEEDED");
            assert_eq!(defeq_err.code, "REENTRY_DEPTH_EXCEEDED");
            assert_eq!(tc.reentry_depth, TcState::MAX_REENTRY_DEPTH);
            tc.reentry_depth = 0;
        })
        .expect("spawn 2 MiB reentry test thread");
    handle.join().expect("2 MiB reentry thread must not stack-overflow");
}

#[test]
fn issue270_try_fast_beta_whnf_invalid_expr_returns_error_not_panic() {
    use fast_lean_kernel::kernel::whnf;
    use fast_lean_kernel::types::{ExprHot, ExprTag};

    let mut b = Builder::new();
    let prop = b.prop();
    let n_x = b.name(&["x"]);
    let n_f = b.name(&["f"]);
    let f_c = b.cnst(n_f, &[]);
    let b0 = b.bvar(0);
    let f_b0 = b.app(f_c, &[b0]);
    let lam_use = b.lam(&[prop], f_b0);
    let lam_const = b.lam(&[prop], prop);
    let lam_f = b.lam(&[prop], f_c);

    // 1. `(fun x => f x) ExprId(999_999)` (`App.b` out-of-bounds, used in body).
    let bad_app_used = ExprId(b.arena.expr_hot.len() as u32);
    b.arena.expr_hot.push(ExprHot {
        tag: ExprTag::App,
        flags: 0,
        loose_bvar_range: 0,
        a: lam_use.0,
        b: 999_999,
        c: 0,
    });
    // 2. `(fun _ => Prop) ExprId(999_999)` (`App.b` out-of-bounds, dead in body).
    let bad_app_dead = ExprId(b.arena.expr_hot.len() as u32);
    b.arena.expr_hot.push(ExprHot {
        tag: ExprTag::App,
        flags: 0,
        loose_bvar_range: 0,
        a: lam_const.0,
        b: 999_999,
        c: 0,
    });
    // 3. `(fun _ => f) Prop ExprId(999_999)` (trailing `App.b` out-of-bounds).
    let inner_ok = b.app(lam_f, &[prop]);
    let bad_app_trailing = ExprId(b.arena.expr_hot.len() as u32);
    b.arena.expr_hot.push(ExprHot {
        tag: ExprTag::App,
        flags: 0,
        loose_bvar_range: 0,
        a: inner_ok.0,
        b: 999_999,
        c: 0,
    });
    // 4. `let x : Prop := ExprId(999_999) in f x` (`LetE.b` out-of-bounds).
    let bad_let_val = ExprId(b.arena.expr_hot.len() as u32);
    b.arena.expr_hot.push(ExprHot {
        tag: ExprTag::LetE,
        flags: 0,
        loose_bvar_range: 0,
        a: prop.0,
        b: 999_999,
        c: f_b0.0,
    });
    // 5. `(fun x => f (App(x, ExprId(999_999)))) Prop` (malformed child inside body).
    let bad_inner_app = ExprId(b.arena.expr_hot.len() as u32);
    b.arena.expr_hot.push(ExprHot {
        tag: ExprTag::App,
        flags: 0,
        loose_bvar_range: 1,
        a: b0.0,
        b: 999_999,
        c: 0,
    });
    let f_bad_inner = b.app(f_c, &[bad_inner_app]);
    let lam_bad_body = b.arena.intern_lam(n_x, prop, f_bad_inner, BinderInfo::Default);
    let bad_body_redex = b.app(lam_bad_body, &[prop]);

    let (env, mut tc) = build_registered_env(&b.arena);
    for (label, expr) in [
        ("bad_app_used", bad_app_used),
        ("bad_app_dead", bad_app_dead),
        ("bad_app_trailing", bad_app_trailing),
        ("bad_let_val", bad_let_val),
        ("bad_body_redex", bad_body_redex),
    ] {
        let err_full = whnf::whnf(&env, &mut tc, expr)
            .expect_err(&format!("whnf({label}) must return Err(INVALID_EXPR), not panic"));
        assert_eq!(err_full.code, "INVALID_EXPR", "{label}: {err_full:?}");
        let err_core = whnf::whnf_core(&env, &mut tc, expr)
            .expect_err(&format!("whnf_core({label}) must return Err(INVALID_EXPR), not panic"));
        assert_eq!(err_core.code, "INVALID_EXPR", "{label}: {err_core:?}");
    }
}

#[test]
fn issue270_nbe_gc_bounds_level_buf_in_long_polymorphic_loop() {
    use fast_lean_kernel::kernel::whnf;

    let mut b = Builder::new();
    let (nat_n, _zero_n, _succ_n, nat_rec_n) = b.add_nat();
    let nat_c = b.cnst(nat_n, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let l2 = b.l_succ(l1);
    let l3 = b.l_succ(l2);
    let u1 = b.name(&["u1"]);
    let u2 = b.name(&["u2"]);
    let u3 = b.name(&["u3"]);
    let u4 = b.name(&["u4"]);
    let lu1 = b.l_param(u1);
    let lu2 = b.l_param(u2);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);

    // Universe-polymorphic helper `polyStep.{u1,u2,u3,u4} (x : Nat) : Nat := (fun (_ : Sort u1) => x) (Sort u2)`
    // so `HAS_LEVEL_PARAM` is set on the body and every call pushes both `level_params` (4) and `const_ls` (4).
    let poly_n = b.name(&["polyStep"]);
    let sort_u1 = b.sort(lu1);
    let sort_u2 = b.sort(lu2);
    let poly_inner = b.lam(&[sort_u1], b1);
    let poly_body = b.app(poly_inner, &[sort_u2]);
    let poly_val = b.lam(&[nat_c], poly_body);
    let poly_ty = b.pi(&[nat_c], nat_c);
    b.arena.push_decl(Decl::Definition {
        name: poly_n,
        level_params: Box::new([u1, u2, u3, u4]),
        ty: poly_ty,
        val: poly_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([poly_n]),
    });

    // `Nat.rec.{1} (fun _ => Nat) 42 (fun _ ih => polyStep.{0,1,2,3} ih) 60_000`
    // Without `level_buf` compaction, 60_000 steps push > 600_000 `LevelId`s into `level_buf`.
    let mot = b.lam(&[nat_c], nat_c);
    let lit42 = b.arena.intern_nat_u64(42);
    let poly_inst = b.cnst(poly_n, &[LevelId::ZERO, l1, l2, l3]);
    let step_body = b.app(poly_inst, &[b0]);
    let m_succ = b.lam(&[nat_c, nat_c], step_body);
    let n_iters = b.arena.intern_nat_u64(60_000);
    let nat_rec_1 = b.cnst(nat_rec_n, &[l1]);
    let expr = b.app(nat_rec_1, &[mot, lit42, m_succ, n_iters]);

    let (env, mut tc) = build_registered_env(&b.arena);
    let res = whnf::whnf(&env, &mut tc, expr).expect("long polymorphic reduction must succeed");
    assert_eq!(res, lit42);
    // `level_buf` is truncated on return, so `capacity()` reflects the true peak high-water mark.
    // With GC compaction every 65,536 `LevelId`s, peak capacity stays strictly <= 131,072
    // instead of ballooning to >= 524,288.
    assert!(
        tc.scratch.level_buf.capacity() <= 131_072,
        "expected bounded level_buf peak capacity <= 131_072, got {}",
        tc.scratch.level_buf.capacity()
    );
}

#[test]
fn issue270_temp_inds_blocks_session_cache_writes_in_whnf_and_defeq() {
    use fast_lean_kernel::kernel::{defeq, whnf};
    use fast_lean_kernel::sched::{ClosedExprId, MonotonicSessionCache};
    use fast_lean_kernel::types::DeclId;

    let mut b = Builder::new();
    let prop = b.prop();
    let target_n = b.name(&["Target"]);
    let alias_n = b.name(&["Alias"]);
    let tmp_n = b.name(&["TempInd"]);
    let target_c = b.cnst(target_n, &[]);
    let alias_c = b.cnst(alias_n, &[]);

    b.arena.push_decl(Decl::Axiom {
        name: target_n,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    b.arena.push_decl(Decl::Definition {
        name: alias_n,
        level_params: Box::new([]),
        ty: prop,
        val: target_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([alias_n]),
    });

    let cache = MonotonicSessionCache::new(&b.arena, 1024);
    let (mut env, mut tc) = build_registered_env(&b.arena);
    env.session_cache = Some(&cache);
    tc.set_decl_context(u32::MAX, DeclId(2));

    let ce_alias = ClosedExprId::try_from_arena(&b.arena, alias_c).unwrap();
    let ce_target = ClosedExprId::try_from_arena(&b.arena, target_c).unwrap();

    // Populate speculative `temp_inds`: neither `whnf` nor `is_def_eq` may write to `session_cache`.
    tc.temp_inds.insert(
        tmp_n,
        InductiveInfo {
            name: tmp_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([tmp_n]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        },
    );

    assert_eq!(whnf::whnf(&env, &mut tc, alias_c).unwrap(), target_c);
    assert!(
        cache.get_whnf(ce_alias, DeclId(3)).is_none(),
        "whnf must not write MonotonicSessionCache while tc.temp_inds is non-empty"
    );
    assert!(defeq::is_def_eq(&env, &mut tc, alias_c, target_c).unwrap());
    assert!(
        !cache.get_defeq_true(ce_alias, ce_target, DeclId(3)),
        "is_def_eq must not write MonotonicSessionCache while tc.temp_inds is non-empty"
    );

    // Once `temp_inds` is empty, both `whnf` and `is_def_eq` populate `session_cache`.
    tc.temp_inds.clear();
    tc.scratch.clear_caches_o1();
    assert_eq!(whnf::whnf(&env, &mut tc, alias_c).unwrap(), target_c);
    assert!(cache.get_whnf(ce_alias, DeclId(3)).is_some());
    assert!(defeq::is_def_eq(&env, &mut tc, alias_c, target_c).unwrap());
    assert!(cache.get_defeq_true(ce_alias, ce_target, DeclId(3)));
}

#[test]
fn issue270_level_is_geq_common_offset_and_imax_budget_public() {
    use fast_lean_kernel::kernel::level::LevelPool;

    let mut lp = LevelPool::new();
    let u = lp.mk_param(NameId(1));
    let v = lp.mk_param(NameId(2));
    let w = lp.mk_param(NameId(3));

    // `succ(max(u, max(v, w))) >= max(imax(u, v), imax(w, v))` holds with `common > 0` sub-obligations.
    let max_vw = lp.mk_max_raw(v, w);
    let max_uvw = lp.mk_max_raw(u, max_vw);
    let lhs = lp.mk_succ(max_uvw);
    let im_uv = lp.mk_imax_raw(u, v);
    let im_wv = lp.mk_imax_raw(w, v);
    let rhs = lp.mk_max_raw(im_uv, im_wv);
    assert!(lp.is_geq(lhs, rhs));
    assert!(!lp.is_geq(rhs, lhs));

    // 16-parameter `imax` blowup tautology:
    // `max(imax(v_hi, p_0), ..., imax(v_hi, p_15), max(1, imax(succ(u_hi), u_hi))) >= succ(u_hi)`
    // requires 2^16 = 65,536 splits before reaching `u_hi`; `MAX_IMAX_SPLITS` stops it cleanly.
    let u_hi = lp.mk_param(NameId(200));
    let v_hi = lp.mk_param(NameId(201));
    let su_hi = lp.mk_succ(u_hi);
    let one = lp.mk_const(1);
    let im_su_u = lp.mk_imax_raw(su_hi, u_hi);
    let mut big_lhs = lp.mk_max_raw(one, im_su_u);
    for i in 10..26u32 {
        let pk = lp.mk_param(NameId(i));
        let im = lp.mk_imax_raw(v_hi, pk);
        big_lhs = lp.mk_max_raw(im, big_lhs);
    }
    assert!(!lp.is_geq(big_lhs, su_hi));
}

#[test]
fn issue270_nat_cap_bool_fallback_whnf_core_isolation_and_partial_nat_memo() {
    use fast_lean_kernel::kernel::nat_fast::NatVal;
    use fast_lean_kernel::kernel::whnf;

    // 1. `pow_odd_u64_finish_limbs` early `max_limbs` stop + `CapExceeded` in `whnf` (no Peano unfold).
    // `7 ^ 8_000_000`: lower bound `(3 - 1) * 8M = 16M < 16.77M`, actual bits ~22.46M > 16.77M.
    assert!(NatVal::Small(7).checked_pow(&NatVal::Small(8_000_000)).is_none());

    let mut b = Builder::new();
    let (nat_n, _zero_n, _succ_n, _rec_n) = b.add_nat();
    let nat_c = b.cnst(nat_n, &[]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let nat_pow_n = b.name(&["Nat", "pow"]);
    let nat_beq_n = b.name(&["Nat", "beq"]);
    let nat_add_n = b.name(&["Nat", "add"]);
    let custom_true_n = b.name(&["CustomTrue"]);
    let custom_true_c = b.cnst(custom_true_n, &[]);

    b.arena.push_decl(Decl::Axiom {
        name: custom_true_n,
        level_params: Box::new([]),
        ty: nat_c,
        is_unsafe: false,
    });
    // Define `Nat.pow := fun a b => a` as a sentinel: if `CapExceeded` erroneously fell back
    // to `DeltaUnfold`, `whnf(Nat.pow 7 8_000_000)` would return `7` instead of staying stuck!
    let pow_ty = b.pi(&[nat_c, nat_c], nat_c);
    let pow_val = b.lam(&[nat_c, nat_c], b1);
    b.arena.push_decl(Decl::Definition {
        name: nat_pow_n,
        level_params: Box::new([]),
        ty: pow_ty,
        val: pow_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_pow_n]),
    });
    // Define `Nat.beq := fun _ _ => CustomTrue` WITHOUT registering `Bool`:
    // in `DeltaMode::Full`, `CannotEval` must fall back to `DeltaUnfold` -> `CustomTrue`!
    let beq_ty = b.pi(&[nat_c, nat_c], nat_c);
    let beq_val = b.lam(&[nat_c, nat_c], custom_true_c);
    b.arena.push_decl(Decl::Definition {
        name: nat_beq_n,
        level_params: Box::new([]),
        ty: beq_ty,
        val: beq_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_beq_n]),
    });
    // Register `Nat.add` for partial-application DAG thunk memoization under `whnf_core`.
    let add_ty = b.pi(&[nat_c, nat_c], nat_c);
    let add_val = b.lam(&[nat_c, nat_c], b0);
    b.arena.push_decl(Decl::Definition {
        name: nat_add_n,
        level_params: Box::new([]),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_add_n]),
    });

    // Build `Box` and `idBox` so `whnf_core` on `Box.rec` evaluates 24 closed `App` redexes
    // under `DeltaMode::Full` inside `RecursorMajor`, returning a non-trivial `ConstLazy` spine
    // (`Box.mk.{0} Nat 7`) that would trigger `readback_val_with_closed_harvest` without the
    // `mode == DeltaMode::Full` guard at `whnf.rs:142`.
    let (box_n, box_mk_n) = b.add_box_inductive();
    let box_rec_n = b.name(&["Box", "rec"]);
    let id_n = b.name(&["idBox"]);
    let box_c = b.cnst(box_n, &[LevelId::ZERO]);
    let box_mk_c = b.cnst(box_mk_n, &[LevelId::ZERO]);
    let l1 = b.l_succ(LevelId::ZERO);
    let box_rec_c = b.cnst(box_rec_n, &[l1, LevelId::ZERO]);
    let box_nat = b.app(box_c, &[nat_c]);
    let id_ty = b.pi(&[box_nat], box_nat);
    let id_val = b.lam(&[box_nat], b0);
    b.arena.push_decl(Decl::Definition {
        name: id_n,
        level_params: Box::new([]),
        ty: id_ty,
        val: id_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([id_n]),
    });

    // Construct all test expressions BEFORE borrowing `&b.arena` for `KernelEnv`.
    let pow_c = b.cnst(nat_pow_n, &[]);
    let lit7 = b.arena.intern_nat_u64(7);
    let lit8m = b.arena.intern_nat_u64(8_000_000);
    let pow_over_cap = b.app(pow_c, &[lit7, lit8m]);

    let beq_c = b.cnst(nat_beq_n, &[]);
    let lit1 = b.arena.intern_nat_u64(1);
    let beq_1_1 = b.app(beq_c, &[lit1, lit1]);

    let id_c = b.cnst(id_n, &[]);
    let mk_7 = b.app(box_mk_c, &[nat_c, lit7]);
    let mut wrapped = mk_7;
    for _ in 0..24 {
        wrapped = b.app(id_c, &[wrapped]);
    }
    let rec_mot = b.lam(&[box_nat], box_nat);
    let rec_minor_body = b.app(box_mk_c, &[nat_c, b0]);
    let rec_minor = b.lam(&[nat_c], rec_minor_body);
    let rec_wrapped = b.app(box_rec_c, &[nat_c, rec_mot, rec_minor, wrapped]);

    let add_c = b.cnst(nat_add_n, &[]);
    let nat_to_nat = b.pi(&[nat_c], nat_c);
    let lit0 = b.arena.intern_nat_u64(0);
    let step_fn = {
        // `fun (g : Nat -> Nat) => (fun (_ : Nat) => g) (g 0)`
        let inner_lam = b.lam(&[nat_c], b1);
        let g_0 = b.app(b0, &[lit0]);
        let body = b.app(inner_lam, &[g_0]);
        b.lam(&[nat_to_nat], body)
    };
    // Build `let f0 := Nat.add 1 in let f1 := step_fn f0 in ... in f26 41`.
    let lit41 = b.arena.intern_nat_u64(41);
    let lit42 = b.arena.intern_nat_u64(42);
    let mut body = b.app(b0, &[lit41]);
    for _ in 0..26 {
        let next_val = b.app(step_fn, &[b0]);
        body = b
            .arena
            .intern_let(NameId::ANONYMOUS, nat_to_nat, next_val, body, false);
    }
    let f0_val = b.app(add_c, &[lit1]);
    let dag_expr = b
        .arena
        .intern_let(NameId::ANONYMOUS, nat_to_nat, f0_val, body, false);

    let (env, mut tc) = build_registered_env(&b.arena);

    // 1a. `CapExceeded` keeps `Nat.pow 7 8_000_000` stuck without unfolding to `7`.
    assert_eq!(whnf::whnf(&env, &mut tc, pow_over_cap).unwrap(), pow_over_cap);

    // 2. Unregistered `Bool`: `whnf(Nat.beq 1 1)` falls back to `DeltaUnfold` -> `CustomTrue`,
    // while `whnf_core(Nat.beq 1 1)` stays stuck.
    assert_eq!(whnf::whnf(&env, &mut tc, beq_1_1).unwrap(), custom_true_c);
    assert_eq!(whnf::whnf_core(&env, &mut tc, beq_1_1).unwrap(), beq_1_1);

    // 3. `whnf_core` cache isolation (`whnf.rs:142`): even with >= 24 closed `DeltaMode::Full`
    // sub-evaluations inside `RecursorMajor` returning a non-trivial `ConstLazy` spine,
    // `whnf_core` must NEVER write `tc.scratch.whnf_cache`.
    tc.scratch.clear_caches_o1();
    let rec_res = whnf::whnf_core(&env, &mut tc, rec_wrapped).unwrap();
    assert_eq!(rec_res, mk_7);
    assert!(
        tc.scratch.whnf_cache.is_empty(),
        "whnf_core must never populate tc.scratch.whnf_cache (len={})",
        tc.scratch.whnf_cache.len()
    );

    // 4. Partially applied native `Nat` DAG thunk memoization under `whnf_core`:
    // Without `MemoThunk`/`MemoClosedExpr` memoization under `DeltaMode::Off`, this performs
    // 2^26 (~67M) re-evaluations; with memoization it runs in <5ms.
    let dag_res = whnf::whnf_core(&env, &mut tc, dag_expr).unwrap();
    assert_eq!(dag_res, lit42);
}

#[test]
fn issue270_public_boundaries_expr_mentions_const_dag_and_lit_nat_defeq() {
    use fast_lean_kernel::arena::intern::InductiveBlockSpan;
    use fast_lean_kernel::kernel::{defeq, ParallelEnv};
    use fast_lean_kernel::sched::DeclDag;
    use fast_lean_kernel::types::DeclId;

    // 1. `expr_mentions_const` via `ParallelEnv::new`: out-of-bounds `Partial` val must NOT panic.
    {
        let mut b = Builder::new();
        let prop = b.prop();
        let bad_partial_n = b.name(&["badPartial"]);
        b.arena.push_decl(Decl::Definition {
            name: bad_partial_n,
            level_params: Box::new([]),
            ty: prop,
            val: ExprId(999_999),
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Partial,
            all: Box::new([bad_partial_n]),
        });
        let _penv = ParallelEnv::new(&b.arena);
        let dag_err = DeclDag::from_arena_range(&b.arena, 0)
            .expect_err("malformed Partial decl val must fail DAG build with INVALID_EXPR");
        assert_eq!(dag_err.code, "INVALID_EXPR", "err={dag_err:?}");
        let out = check_arena(&b.arena);
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "malformed Partial decl must be Rejected, got {out:?}"
        );
    }

    // 2. `DeclDag::from_arena_range`: out-of-bounds `ExprId` returns `Err(INVALID_EXPR)` (both Dense & Sparse).
    {
        let mut b = Builder::new();
        let prop = b.prop();
        for i in 0..8u32 {
            let n = b.name(&[&format!("base_{i}")]);
            b.arena.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
        let bad_n = b.name(&["badExprDecl"]);
        b.arena.push_decl(Decl::Axiom {
            name: bad_n,
            level_params: Box::new([]),
            ty: ExprId(999_999),
            is_unsafe: false,
        });
        let err_dense = DeclDag::from_arena_range(&b.arena, 0)
            .expect_err("out-of-bounds ExprId in Dense VisitSet must return Err(INVALID_EXPR)");
        assert_eq!(err_dense.code, "INVALID_EXPR", "err={err_dense:?}");

        // Trigger Sparse VisitSet by padding arena expressions above `delta_decls * 32`.
        let mut e = prop;
        for _ in 0..100 {
            e = b.arena.intern_app(e, prop);
        }
        let err_sparse = DeclDag::from_arena_range(&b.arena, 8)
            .expect_err("out-of-bounds ExprId in Sparse VisitSet must return Err(INVALID_EXPR)");
        assert_eq!(err_sparse.code, "INVALID_EXPR", "err={err_sparse:?}");
    }

    // 3. `DeclDag::from_arena_range`: out-of-order / overlapping / inverted `inductive_blocks` -> `Err(INVALID_IND_BLOCK_SPAN)`.
    {
        let mut b = Builder::new();
        let prop = b.prop();
        for i in 0..6u32 {
            let n = b.name(&[&format!("d_{i}")]);
            b.arena.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
        // Out-of-order spans: [3..5, 0..2].
        b.arena.inductive_blocks.push(InductiveBlockSpan {
            types_start: 3,
            types_end: 4,
            ctors_start: 4,
            ctors_end: 5,
            recs_start: 5,
            recs_end: 5,
        });
        b.arena.inductive_blocks.push(InductiveBlockSpan {
            types_start: 0,
            types_end: 1,
            ctors_start: 1,
            ctors_end: 2,
            recs_start: 2,
            recs_end: 2,
        });
        let err_order = DeclDag::from_arena_range(&b.arena, 0)
            .expect_err("out-of-order inductive_blocks must return Err(INVALID_IND_BLOCK_SPAN)");
        assert_eq!(err_order.code, "INVALID_IND_BLOCK_SPAN", "err={err_order:?}");

        // Inverted span: types_start > recs_end.
        b.arena.inductive_blocks.clear();
        b.arena.inductive_blocks.push(InductiveBlockSpan {
            types_start: 4,
            types_end: 4,
            ctors_start: 4,
            ctors_end: 4,
            recs_start: 2,
            recs_end: 2,
        });
        let err_inv = DeclDag::from_arena_range(&b.arena, 0)
            .expect_err("inverted inductive_blocks must return Err(INVALID_IND_BLOCK_SPAN)");
        assert_eq!(err_inv.code, "INVALID_IND_BLOCK_SPAN", "err={err_inv:?}");
    }

    // 4. `try_lit_nat_vs_expr`: requires `is_registered` AND empty universe args.
    {
        let mut b = Builder::new();
        let (_nat_n, zero_n, succ_n, _rec_n) = b.add_nat();
        let lit0 = b.arena.intern_nat_u64(0);
        let lit1 = b.arena.intern_nat_u64(1);
        let zero_ok = b.cnst(zero_n, &[]);
        let zero_bad_lvl = b.cnst(zero_n, &[LevelId::ZERO]);
        let succ_ok = b.cnst(succ_n, &[]);
        let succ_bad_lvl = b.cnst(succ_n, &[LevelId::ZERO]);
        let succ_0_ok = b.app(succ_ok, &[lit0]);
        let succ_0_bad_lvl = b.app(succ_bad_lvl, &[lit0]);

        let (env, mut tc) = build_registered_env(&b.arena);
        // Valid registered monomorphic `Nat.zero` / `Nat.succ 0` match literals.
        assert!(defeq::is_def_eq(&env, &mut tc, lit0, zero_ok).unwrap());
        assert!(defeq::is_def_eq(&env, &mut tc, lit1, succ_0_ok).unwrap());
        // Spurious universe argument must NOT match `LitNat`!
        assert!(!defeq::is_def_eq(&env, &mut tc, lit0, zero_bad_lvl).unwrap());
        assert!(!defeq::is_def_eq(&env, &mut tc, lit1, succ_0_bad_lvl).unwrap());

        // Unregistered `Nat.zero` / `Nat.succ` in parallel env: must NOT match `LitNat`!
        let penv = ParallelEnv::new(&b.arena);
        let env_unreg = fast_lean_kernel::kernel::KernelEnv::new_parallel(
            &b.arena,
            &penv,
            None,
            CheckPolicy::StrictArena,
        );
        let mut tc_unreg = fast_lean_kernel::kernel::TcState::new(&b.arena);
        // Cutoff = 1: `Nat` (DeclId 0) is registered, while `Nat.zero` (1) & `Nat.succ` (2) are NOT.
        tc_unreg.set_decl_context(1, DeclId(1));
        assert!(!defeq::is_def_eq(&env_unreg, &mut tc_unreg, lit0, zero_ok).unwrap());
        assert!(!defeq::is_def_eq(&env_unreg, &mut tc_unreg, lit1, succ_0_ok).unwrap());
        // Cutoff = 0: even `Nat` is unregistered — must NOT short-circuit to `Ok(true)`.
        tc_unreg.scratch.clear_caches_o1();
        tc_unreg.set_decl_context(0, DeclId(0));
        let err0 = defeq::is_def_eq(&env_unreg, &mut tc_unreg, lit0, zero_ok)
            .expect_err("unregistered Nat + Nat.zero must not equate LitNat(0) with Nat.zero");
        assert_eq!(err0.code, "UNKNOWN_CONST", "err={err0:?}");
        let err1 = defeq::is_def_eq(&env_unreg, &mut tc_unreg, lit1, succ_0_ok)
            .expect_err("unregistered Nat + Nat.succ must not equate LitNat(1) with Nat.succ 0");
        assert_eq!(err1.code, "UNKNOWN_CONST", "err={err1:?}");
    }
}

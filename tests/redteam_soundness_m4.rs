//! M4 High-Intensity RedTeam Kernel Soundness & Parallel Concurrency Suite (#117).
//!
//! Strictly exercises the public API (`parse_ndjson`, `GlobalArena`, `check_arena`,
//! `check_arena_with_config`, `check_arena_parallel`, `CheckConfig`, `CheckPolicy`,
//! `KernelOutcome`) across five adversarial domains:
//! 1. DefEq cache & Proof Irrelevance traps (Lean #14806 / #14807).
//! 2. `Proj` safety matrix (Arena 089-094, runtime substitution, non-structure rejections).
//! 3. Native 1+14 `Nat` arithmetic across `u64::MAX` / `BigUint`, DoS guards, & poisoned non-natives.
//! 4. Parallel visibility & `CheckPolicy` isolation across 1 / 2 / 4 / 8 threads.
//! 5. Inductive / K-like / Positivity / metadata forgery & poisoned type-annotation defenses.

use std::cell::RefCell;

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::decl::{
    check_arena, check_arena_parallel, check_arena_with_config, CheckConfig, CheckStats,
};
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::parse::ndjson::parse_ndjson;
use fast_lean_kernel::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
    LevelId, LevelNode, NameId, QuotKind, RecursorInfo, RecursorRule, ReducibilityHints,
};
use num_bigint::BigUint;

const THREAD_MATRIX: [usize; 4] = [1, 2, 4, 8];

/// Ergonomic term & declaration builder over `GlobalArena`'s public API.
/// `RefCell` enables nested expression composition (`b.app(b.cnst(...), &[...])`);
/// all kernel checks run on the finalized owned `GlobalArena`.
struct Builder(RefCell<GlobalArena>);

impl Builder {
    fn new() -> Self {
        Self(RefCell::new(GlobalArena::new()))
    }

    fn name(&self, path: &[&str]) -> NameId {
        let mut arena = self.0.borrow_mut();
        let mut cur = NameId::ANONYMOUS;
        for &seg in path {
            cur = arena.intern_name_str(cur, seg);
        }
        cur
    }

    fn l_param(&self, n: NameId) -> LevelId {
        self.0.borrow_mut().intern_level(LevelNode::Param(n))
    }

    fn l_succ(&self, l: LevelId) -> LevelId {
        self.0.borrow_mut().intern_level(LevelNode::Succ(l))
    }

    fn l_imax(&self, a: LevelId, b: LevelId) -> LevelId {
        self.0.borrow_mut().intern_level(LevelNode::IMax(a, b))
    }

    fn sort(&self, l: LevelId) -> ExprId {
        self.0.borrow_mut().intern_sort(l)
    }

    fn prop(&self) -> ExprId {
        self.sort(LevelId::ZERO)
    }

    fn type0(&self) -> ExprId {
        let l1 = self.l_succ(LevelId::ZERO);
        self.sort(l1)
    }

    fn bvar(&self, idx: u32) -> ExprId {
        self.0.borrow_mut().intern_bvar(idx)
    }

    fn cnst(&self, n: NameId, ls: &[LevelId]) -> ExprId {
        self.0.borrow_mut().intern_const(n, ls)
    }

    fn app(&self, f: ExprId, args: &[ExprId]) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = f;
        for &a in args {
            cur = arena.intern_app(cur, a);
        }
        cur
    }

    fn pi(&self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = arena.intern_forall(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    fn lam(&self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = arena.intern_lam(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    fn let_expr(&self, ty: ExprId, val: ExprId, body: ExprId) -> ExprId {
        self.0
            .borrow_mut()
            .intern_let(NameId::ANONYMOUS, ty, val, body, false)
    }

    fn proj(&self, struct_name: NameId, field_idx: u32, struct_expr: ExprId) -> ExprId {
        self.0
            .borrow_mut()
            .intern_proj(struct_name, field_idx, struct_expr)
    }

    fn nat_u64(&self, v: u64) -> ExprId {
        self.0.borrow_mut().intern_nat_u64(v)
    }

    fn nat_big(&self, v: &BigUint) -> ExprId {
        self.0.borrow_mut().intern_nat_big(v)
    }

    fn push_decl(&self, decl: Decl) {
        self.0.borrow_mut().push_decl(decl);
    }

    fn push_inductive_block(
        &self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        self.0.borrow_mut().push_inductive_block(types, ctors, recs);
    }

    fn add_false(&self) -> NameId {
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
        self.push_inductive_block(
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

    fn add_true(&self) -> (NameId, NameId) {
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
        self.push_inductive_block(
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

    fn add_eq(&self) -> (NameId, NameId, NameId) {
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

        let eq_u = self.cnst(eq_n, &[lu]);
        let refl_u = self.cnst(refl_n, &[lu]);

        let eq_ty = self.pi(&[sort_u, b0, b1], prop);
        let refl_ret = self.app(eq_u, &[b1, b0, b0]);
        let refl_ty = self.pi(&[sort_u, b0], refl_ret);

        let eq_in_mot = self.app(eq_u, &[b2, b1, b0]);
        let mot_ty = self.pi(&[b1, eq_in_mot], sort_u1);
        let refl_in_minor = self.app(refl_u, &[b2, b1]);
        let minor_ty = self.app(b0, &[b1, refl_in_minor]);
        let eq_major = self.app(eq_u, &[b4, b3, b0]);
        let rec_ret = self.app(b3, &[b1, b0]);
        let rec_ty = self.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], rec_ret);
        let rhs = self.lam(&[sort_u, b0, mot_ty, minor_ty], b0);

        self.push_inductive_block(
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
        (eq_n, refl_n, rec_n)
    }

    fn add_quot_suite(&self, eq_n: NameId) -> (NameId, NameId, NameId, NameId) {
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

        let q_ty = self.pi(&[sort_u, rel], sort_u);
        self.push_decl(Decl::Quot {
            name: q_n,
            level_params: Box::new([u]),
            ty: q_ty,
            kind: QuotKind::Type,
        });

        let q_2_1 = self.app(qc, &[b2, b1]);
        let mk_ty = self.pi(&[sort_u, rel, b1], q_2_1);
        self.push_decl(Decl::Quot {
            name: mk_n,
            level_params: Box::new([u]),
            ty: mk_ty,
            kind: QuotKind::Ctor,
        });

        let f_ty = self.pi(&[b2], b1);
        let r_ab = self.app(b4, &[b1, b0]);
        let fa = self.app(b3, &[b2]);
        let fb = self.app(b3, &[b1]);
        let eq_fafb = self.app(eqv, &[b4, fa, fb]);
        let h_ty = self.pi(&[b3, b4, r_ab], eq_fafb);
        let q_4_3 = self.app(qc, &[b4, b3]);
        let lift_ty = self.pi(&[sort_u, rel, sort_v, f_ty, h_ty, q_4_3], b3);
        self.push_decl(Decl::Quot {
            name: lift_n,
            level_params: Box::new([u, v]),
            ty: lift_ty,
            kind: QuotKind::Lift,
        });

        let q_1_0 = self.app(qc, &[b1, b0]);
        let beta_ty = self.pi(&[q_1_0], prop);
        let qmk_320 = self.app(mkc, &[b3, b2, b0]);
        let beta_qmk = self.app(b1, &[qmk_320]);
        let ind_mk_ty = self.pi(&[b2], beta_qmk);
        let q_3_2 = self.app(qc, &[b3, b2]);
        let ind_ret = self.app(b2, &[b0]);
        let ind_ty = self.pi(&[sort_u, rel, beta_ty, ind_mk_ty, q_3_2], ind_ret);
        self.push_decl(Decl::Quot {
            name: ind_n,
            level_params: Box::new([u]),
            ty: ind_ty,
            kind: QuotKind::Ind,
        });

        (q_n, mk_n, lift_n, ind_n)
    }

    fn add_bool(&self) -> (NameId, NameId, NameId, NameId) {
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

        self.push_inductive_block(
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
        (bool_n, false_n, true_n, rec_n)
    }

    fn add_nat(&self) -> (NameId, NameId, NameId, NameId) {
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

        self.push_inductive_block(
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

    fn add_nat_14_ops(&self, nat_n: NameId, bool_n: NameId) -> NatOps {
        let nat_c = self.cnst(nat_n, &[]);
        let bool_c = self.cnst(bool_n, &[]);
        let nat_bin_ty = self.pi(&[nat_c, nat_c], nat_c);
        let nat_cmp_ty = self.pi(&[nat_c, nat_c], bool_c);

        let push_bin = |seg: &str, ty: ExprId| -> NameId {
            let n = self.name(&["Nat", seg]);
            self.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty,
                is_unsafe: false,
            });
            n
        };

        NatOps {
            add: push_bin("add", nat_bin_ty),
            sub: push_bin("sub", nat_bin_ty),
            mul: push_bin("mul", nat_bin_ty),
            pow: push_bin("pow", nat_bin_ty),
            gcd: push_bin("gcd", nat_bin_ty),
            mod_: push_bin("mod", nat_bin_ty),
            div: push_bin("div", nat_bin_ty),
            land: push_bin("land", nat_bin_ty),
            lor: push_bin("lor", nat_bin_ty),
            xor: push_bin("xor", nat_bin_ty),
            shift_left: push_bin("shiftLeft", nat_bin_ty),
            shift_right: push_bin("shiftRight", nat_bin_ty),
            beq: push_bin("beq", nat_cmp_ty),
            ble: push_bin("ble", nat_cmp_ty),
        }
    }

    /// `PropSub : Prop | PropSub.mk (h : True) : PropSub` (1 Prop field => `is_k = false`, `can_elim_to_type = true`).
    fn add_prop_sub(&self, true_n: NameId) -> (NameId, NameId, NameId) {
        let sub_n = self.name(&["PropSub"]);
        let mk_n = self.name(&["PropSub", "mk"]);
        let rec_n = self.name(&["PropSub", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let prop = self.prop();
        let tc = self.cnst(true_n, &[]);
        let sc = self.cnst(sub_n, &[]);
        let mkc = self.cnst(mk_n, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);

        let mk_ty = self.pi(&[tc], sc);
        let mot_ty = self.pi(&[sc], sort_u);
        let mk_b0 = self.app(mkc, &[b0]);
        let minor_ret = self.app(b1, &[mk_b0]);
        let minor_ty = self.pi(&[tc], minor_ret);
        let rec_ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[mot_ty, minor_ty, sc], rec_ret);
        let rhs_body = self.app(b1, &[b0]);
        let rhs = self.lam(&[mot_ty, minor_ty, tc], rhs_body);

        self.push_inductive_block(
            vec![InductiveInfo {
                name: sub_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([sub_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: sub_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([sub_n]),
                num_params: 0,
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
        (sub_n, mk_n, rec_n)
    }

    /// `Box.{u} (α : Sort (u+1)) : Sort (u+1) | Box.mk (val : α) : Box.{u} α`.
    fn add_box_inductive(&self) -> (NameId, NameId) {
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

        self.push_inductive_block(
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

    /// `PropBox (P : Prop) : Type 0 | PropBox.mk (down : P) : PropBox P`.
    fn add_prop_box(&self) -> (NameId, NameId) {
        let pb_n = self.name(&["PropBox"]);
        let mk_n = self.name(&["PropBox", "mk"]);
        let rec_n = self.name(&["PropBox", "rec"]);
        let u1 = self.name(&["u_1"]);
        let lu1 = self.l_param(u1);
        let sort_u1 = self.sort(lu1);
        let prop = self.prop();
        let type0 = self.type0();
        let pb_c = self.cnst(pb_n, &[]);
        let mk_c = self.cnst(mk_n, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);

        let ind_ty = self.pi(&[prop], type0);
        let pb_b1 = self.app(pb_c, &[b1]);
        let mk_ty = self.pi(&[prop, b0], pb_b1);

        let pb_b0 = self.app(pb_c, &[b0]);
        let mot_ty = self.pi(&[pb_b0], sort_u1);
        let mk_app = self.app(mk_c, &[b2, b0]);
        let minor_ret = self.app(b1, &[mk_app]);
        let minor_ty = self.pi(&[b1], minor_ret);
        let pb_b2 = self.app(pb_c, &[b2]);
        let rec_ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[prop, mot_ty, minor_ty, pb_b2], rec_ret);
        let rhs_body = self.app(b1, &[b0]);
        let rhs = self.lam(&[prop, mot_ty, minor_ty, b2], rhs_body);

        self.push_inductive_block(
            vec![InductiveInfo {
                name: pb_n,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([pb_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: pb_n,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u1]),
                ty: rec_ty,
                all: Box::new([pb_n]),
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
        (pb_n, mk_n)
    }

    /// Exact mirror of Arena 089-094 `PropStructure : Prop`.
    fn add_prop_structure(&self, prop_ty: ExprId, data_ty: ExprId, eq_n: NameId) -> NameId {
        let ps_n = self.name(&["PropStructure"]);
        let ps_mk = self.name(&["PropStructure", "mk"]);
        let ps_rec = self.name(&["PropStructure", "rec"]);
        let prop = self.prop();
        let l1 = self.l_succ(LevelId::ZERO);
        let eq1 = self.cnst(eq_n, &[l1]);
        let ps_c = self.cnst(ps_n, &[]);
        let mk_c = self.cnst(ps_mk, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let b5 = self.bvar(5);
        let b6 = self.bvar(6);

        let eq_data_0_0 = self.app(eq1, &[data_ty, b0, b0]);
        let fields = [prop_ty, data_ty, prop_ty, data_ty, eq_data_0_0, prop_ty];
        let mk_ty = self.pi(&fields, ps_c);

        let mot_ty = self.pi(&[ps_c], prop);
        let mk_fields = self.app(mk_c, &[b5, b4, b3, b2, b1, b0]);
        let minor_ret = self.app(b6, &[mk_fields]);
        let minor_ty = self.pi(&fields, minor_ret);
        let rec_ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[mot_ty, minor_ty, ps_c], rec_ret);

        let rhs_body = self.app(b6, &[b5, b4, b3, b2, b1, b0]);
        let rhs = self.lam(
            &[
                mot_ty,
                minor_ty,
                prop_ty,
                data_ty,
                prop_ty,
                data_ty,
                eq_data_0_0,
                prop_ty,
            ],
            rhs_body,
        );

        self.push_inductive_block(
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
                num_fields: 6,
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
                    nfields: 6,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        ps_n
    }

    fn finish(self) -> GlobalArena {
        self.0.into_inner()
    }
}

#[derive(Copy, Clone)]
struct NatOps {
    add: NameId,
    sub: NameId,
    mul: NameId,
    pow: NameId,
    gcd: NameId,
    mod_: NameId,
    div: NameId,
    land: NameId,
    lor: NameId,
    xor: NameId,
    shift_left: NameId,
    shift_right: NameId,
    beq: NameId,
    ble: NameId,
}

fn assert_accepted_all_threads(arena: &GlobalArena, policy: CheckPolicy, label: &str) {
    if policy == CheckPolicy::StrictArena {
        let seq = check_arena(arena);
        assert!(
            matches!(seq, KernelOutcome::Accepted),
            "{label}: sequential check_arena must accept, got {seq:?}"
        );
    }
    for threads in THREAD_MATRIX {
        let (outcome, _stats) = check_arena_with_config(
            arena,
            CheckConfig {
                num_threads: threads,
                policy,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "{label}: {threads} threads ({policy:?}) must accept, got {outcome:?}"
        );
    }
}

fn assert_rejected_all_threads(
    arena: &GlobalArena,
    policy: CheckPolicy,
    expected_code: Option<&str>,
    label: &str,
) {
    if policy == CheckPolicy::StrictArena {
        let seq = check_arena(arena);
        assert!(
            matches!(&seq, KernelOutcome::Rejected(e) if expected_code.is_none_or(|c| e.code == c)),
            "{label}: sequential check_arena must reject ({expected_code:?}), got {seq:?}"
        );
    }
    for threads in THREAD_MATRIX {
        let (outcome, _) = check_arena_with_config(
            arena,
            CheckConfig {
                num_threads: threads,
                policy,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(&outcome, KernelOutcome::Rejected(e) if expected_code.is_none_or(|c| e.code == c)),
            "{label}: {threads} threads ({policy:?}) must reject ({expected_code:?}), got {outcome:?}"
        );
    }
}

// ============================================================================
// 1. DefEq Cache & Proof Irrelevance Traps (Lean #14806 / #14807)
// ============================================================================

#[test]
fn m4_defeq_no_transitive_union_find_pollution() {
    // Non-transitivity of DefEq via PropSub.rec + Proof Irrelevance:
    //   A := 1
    //   B := extract (PropSub.mk True.intro)      (A === B via delta + PropSub.rec reduction)
    //   C := extract ax_sub                       (B === C via DefShortcutArgs + proof irrel)
    //   A =/= C                                   (whnf(C) is stuck on ax_sub!)
    let build_base = |attempt_trans: bool| -> GlobalArena {
        let b = Builder::new();
        let (true_n, true_intro) = b.add_true();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (nat_n, _, _, _) = b.add_nat();
        let (sub_n, sub_mk, sub_rec) = b.add_prop_sub(true_n);

        let nat_c = b.cnst(nat_n, &[]);
        let sub_c = b.cnst(sub_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let mk_intro = b.app(b.cnst(sub_mk, &[]), &[intro_c]);

        let ax_sub = b.name(&["axSub"]);
        b.push_decl(Decl::Axiom {
            name: ax_sub,
            level_params: Box::new([]),
            ty: sub_c,
            is_unsafe: false,
        });
        let ax_sub_c = b.cnst(ax_sub, &[]);

        let l1 = b.l_succ(LevelId::ZERO);
        let tc = b.cnst(true_n, &[]);
        let lit1 = b.nat_u64(1);
        let mot = b.lam(&[sub_c], nat_c);
        let minor = b.lam(&[tc], lit1);
        let rec_body = b.app(b.cnst(sub_rec, &[l1]), &[mot, minor, b.bvar(0)]);
        let extract_n = b.name(&["extract"]);
        b.push_decl(Decl::Definition {
            name: extract_n,
            level_params: Box::new([]),
            ty: b.pi(&[sub_c], nat_c),
            val: b.lam(&[sub_c], rec_body),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([extract_n]),
        });

        let extract_c = b.cnst(extract_n, &[]);
        let term_a = lit1;
        let term_b = b.app(extract_c, &[mk_intro]);
        let term_c = b.app(extract_c, &[ax_sub_c]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let ty_ab = b.app(eq1, &[nat_c, term_a, term_b]);
        let val_ab = b.app(refl1, &[nat_c, term_a]);
        let ty_bc = b.app(eq1, &[nat_c, term_b, term_c]);
        let val_bc = b.app(refl1, &[nat_c, term_b]);

        let (final_ty, final_val) = if attempt_trans {
            (
                b.app(eq1, &[nat_c, term_a, term_c]),
                b.app(refl1, &[nat_c, term_a]),
            )
        } else {
            (ty_bc, val_bc)
        };
        let inner_let = b.let_expr(ty_bc, val_bc, final_val);
        let outer_let = b.let_expr(ty_ab, val_ab, inner_let);

        let thm_n = b.name(&["transTrap"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: final_ty,
            val: outer_let,
            all: Box::new([thm_n]),
        });
        b.finish()
    };

    assert_accepted_all_threads(
        &build_base(false),
        CheckPolicy::StrictArena,
        "valid A=B & B=C",
    );
    assert_rejected_all_threads(
        &build_base(true),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "forged transitive A=C must be rejected",
    );
}

#[test]
fn m4_defeq_proof_irrelevance_prop_accepted_type0_rejected() {
    // 1. P : Prop => h1 === h2 (Accepted)
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let prop = b.prop();
        let p_n = b.name(&["P"]);
        let h1_n = b.name(&["h1"]);
        let h2_n = b.name(&["h2"]);
        let p_c = b.cnst(p_n, &[]);
        b.push_decl(Decl::Axiom {
            name: p_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h1_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h2_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        let h1_c = b.cnst(h1_n, &[]);
        let h2_c = b.cnst(h2_n, &[]);
        let eq0 = b.cnst(eq_n, &[LevelId::ZERO]);
        let refl0 = b.cnst(eq_refl, &[LevelId::ZERO]);
        let thm_n = b.name(&["propIrrelOk"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq0, &[p_c, h1_c, h2_c]),
            val: b.app(refl0, &[p_c, h1_c]),
            all: Box::new([thm_n]),
        });
        assert_accepted_all_threads(&b.finish(), CheckPolicy::StrictArena, "Prop proof irrel");
    }

    // 2. T : Type 0 (Sort 1) => x1 =/= x2 (Rejected)
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let t_n = b.name(&["T"]);
        let x1_n = b.name(&["x1"]);
        let x2_n = b.name(&["x2"]);
        let t_c = b.cnst(t_n, &[]);
        b.push_decl(Decl::Axiom {
            name: t_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: x1_n,
            level_params: Box::new([]),
            ty: t_c,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: x2_n,
            level_params: Box::new([]),
            ty: t_c,
            is_unsafe: false,
        });
        let x1_c = b.cnst(x1_n, &[]);
        let x2_c = b.cnst(x2_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let thm_n = b.name(&["type0IrrelBad"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[t_c, x1_c, x2_c]),
            val: b.app(refl1, &[t_c, x1_c]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "Type 0 proof irrel must reject",
        );
    }
}

#[test]
fn m4_defeq_proof_irrelevance_poly_sort_u_rejected() {
    let b = Builder::new();
    let (eq_n, eq_refl, _) = b.add_eq();
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let eq_u = b.cnst(eq_n, &[lu]);
    let refl_u = b.cnst(eq_refl, &[lu]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let body_ty = b.app(eq_u, &[b2, b1, b0]);
    let thm_ty = b.pi(&[sort_u, b0, b1], body_ty);
    let body_val = b.app(refl_u, &[b2, b1]);
    let thm_val = b.lam(&[sort_u, b0, b1], body_val);
    let thm_n = b.name(&["polySortIrrelBad"]);
    b.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([u]),
        ty: thm_ty,
        val: thm_val,
        all: Box::new([thm_n]),
    });
    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "polymorphic Sort u proof irrel must reject",
    );
}

#[test]
fn m4_defeq_proof_irrel_imax_prop_accepted_vs_imax_u_1_rejected() {
    // Sort (imax 1 0) == Prop => proof irrelevant (Accepted)
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let l1 = b.l_succ(LevelId::ZERO);
        let s_imax = b.sort(b.l_imax(l1, LevelId::ZERO));
        let p_n = b.name(&["P"]);
        let h1_n = b.name(&["h1"]);
        let h2_n = b.name(&["h2"]);
        let p_c = b.cnst(p_n, &[]);
        b.push_decl(Decl::Axiom {
            name: p_n,
            level_params: Box::new([]),
            ty: s_imax,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h1_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h2_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        let h1_c = b.cnst(h1_n, &[]);
        let h2_c = b.cnst(h2_n, &[]);
        let eq0 = b.cnst(eq_n, &[LevelId::ZERO]);
        let refl0 = b.cnst(eq_refl, &[LevelId::ZERO]);
        let thm_n = b.name(&["imaxPropOk"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq0, &[p_c, h1_c, h2_c]),
            val: b.app(refl0, &[p_c, h1_c]),
            all: Box::new([thm_n]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "Sort (imax 1 0) is Prop",
        );
    }

    // Sort (imax u 1) >= 1 => NEVER Prop (Rejected)
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let l1 = b.l_succ(LevelId::ZERO);
        let l_imax_u_1 = b.l_imax(lu, l1);
        let s_u1 = b.sort(l_imax_u_1);
        let eq_u1 = b.cnst(eq_n, &[l_imax_u_1]);
        let refl_u1 = b.cnst(eq_refl, &[l_imax_u_1]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let body_ty = b.app(eq_u1, &[b2, b1, b0]);
        let thm_ty = b.pi(&[s_u1, b0, b1], body_ty);
        let body_val = b.app(refl_u1, &[b2, b1]);
        let thm_val = b.lam(&[s_u1, b0, b1], body_val);
        let thm_n = b.name(&["imaxU1Bad"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([u]),
            ty: thm_ty,
            val: thm_val,
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "Sort (imax u 1) is never Prop",
        );
    }
}

#[test]
fn m4_is_prop_and_ensure_sort_reject_stuck_sort_14807() {
    // Lean #14807 guard: `is_prop` must call `ensure_sort` and reject stuck non-Sort types
    // instead of silently returning `Ok(false)`.
    let setup = |use_theorem: bool| -> GlobalArena {
        let b = Builder::new();
        let (bool_n, _, _, bool_rec) = b.add_bool();
        let prop = b.prop();
        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let l2 = b.l_succ(l1);
        let bool_c = b.cnst(bool_n, &[]);

        let ax_b = b.name(&["axBool"]);
        b.push_decl(Decl::Axiom {
            name: ax_b,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        });

        let brec2 = b.cnst(bool_rec, &[l2]);
        let mot = b.lam(&[bool_c], type0);
        let stuck_sort = b.app(brec2, &[mot, prop, prop, b.cnst(ax_b, &[])]);
        let stuck_ty = b.name(&["stuckTy"]);
        b.push_decl(Decl::Axiom {
            name: stuck_ty,
            level_params: Box::new([]),
            ty: stuck_sort,
            is_unsafe: false,
        });
        let stuck_ty_c = b.cnst(stuck_ty, &[]);

        if use_theorem {
            let p_n = b.name(&["proof"]);
            b.push_decl(Decl::Axiom {
                name: p_n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            let thm_n = b.name(&["stuckThm"]);
            b.push_decl(Decl::Theorem {
                name: thm_n,
                level_params: Box::new([]),
                ty: stuck_ty_c,
                val: b.cnst(p_n, &[]),
                all: Box::new([thm_n]),
            });
        } else {
            let bad_ax = b.name(&["stuckAx"]);
            b.push_decl(Decl::Axiom {
                name: bad_ax,
                level_params: Box::new([]),
                ty: stuck_ty_c,
                is_unsafe: false,
            });
        }
        b.finish()
    };

    assert_rejected_all_threads(
        &setup(true),
        CheckPolicy::StrictArena,
        Some("TYPE_EXPECTED"),
        "is_prop on stuck non-sort theorem type",
    );
    assert_rejected_all_threads(
        &setup(false),
        CheckPolicy::StrictArena,
        Some("TYPE_EXPECTED"),
        "ensure_sort on stuck non-sort axiom type",
    );
}

#[test]
fn m4_ndjson_non_prop_thm_non_sort_axiom_and_open_term_cache_isolation() {
    let non_prop_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"nonPropThm\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":1,\"type\":0},\"ie\":1}\n",
        "{\"thm\":{\"all\":[1],\"levelParams\":[],\"name\":1,\"type\":0,\"value\":1}}\n",
    );
    let arena = parse_ndjson(non_prop_ndjson.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &arena,
        CheckPolicy::StrictArena,
        Some("NON_PROP_THEOREM"),
        "ndjson non-Prop theorem",
    );

    let non_sort_ax_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"badAx\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"bvar\":0,\"ie\":1}\n",
        "{\"ie\":2,\"lam\":{\"binderInfo\":\"default\",\"body\":1,\"name\":1,\"type\":0}}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":2,\"type\":2}}\n",
    );
    let arena2 = parse_ndjson(non_sort_ax_ndjson.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &arena2,
        CheckPolicy::StrictArena,
        Some("TYPE_EXPECTED"),
        "ndjson non-sort axiom",
    );

    let open_leak_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"openDagContextLeakFalse\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"bvar\":0,\"ie\":1}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":2,\"type\":0},\"ie\":2}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"f\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":2,\"name\":4,\"type\":2},\"ie\":3}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"g\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"h\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"y\"}}\n",
        "{\"in\":8,\"str\":{\"pre\":0,\"str\":\"p\"}}\n",
        "{\"bvar\":1,\"ie\":4}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":4,\"name\":8,\"type\":1},\"ie\":5}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":5,\"name\":2,\"type\":0},\"ie\":6}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":2,\"name\":7,\"type\":6},\"ie\":7}\n",
        "{\"ie\":8,\"lam\":{\"binderInfo\":\"default\",\"body\":1,\"name\":8,\"type\":1}}\n",
        "{\"ie\":9,\"lam\":{\"binderInfo\":\"default\",\"body\":8,\"name\":2,\"type\":0}}\n",
        "{\"app\":{\"arg\":9,\"fn\":1},\"ie\":10}\n",
        "{\"ie\":11,\"lam\":{\"binderInfo\":\"default\",\"body\":10,\"name\":6,\"type\":7}}\n",
        "{\"ie\":12,\"lam\":{\"binderInfo\":\"default\",\"body\":11,\"name\":5,\"type\":3}}\n",
        "{\"app\":{\"arg\":1,\"fn\":4},\"ie\":13}\n",
        "{\"ie\":14,\"lam\":{\"binderInfo\":\"default\",\"body\":13,\"name\":4,\"type\":2}}\n",
        "{\"app\":{\"arg\":14,\"fn\":12},\"ie\":15}\n",
        "{\"ie\":16,\"lam\":{\"binderInfo\":\"default\",\"body\":13,\"name\":7,\"type\":6}}\n",
        "{\"app\":{\"arg\":16,\"fn\":15},\"ie\":17}\n",
        "{\"ie\":18,\"lam\":{\"binderInfo\":\"default\",\"body\":17,\"name\":3,\"type\":3}}\n",
        "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"z\"}}\n",
        "{\"ie\":19,\"lam\":{\"binderInfo\":\"default\",\"body\":1,\"name\":9,\"type\":2}}\n",
        "{\"app\":{\"arg\":19,\"fn\":18},\"ie\":20}\n",
        "{\"thm\":{\"all\":[1],\"levelParams\":[],\"name\":1,\"type\":2,\"value\":20}}\n",
    );
    let arena3 = parse_ndjson(open_leak_ndjson.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &arena3,
        CheckPolicy::StrictArena,
        None,
        "ndjson open-term cache context leak must reject",
    );
}

#[test]
fn m4_defeq_closure_level_subst_distinction() {
    let b = Builder::new();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (true_n, _) = b.add_true();
    let (bool_n, _, _, _) = b.add_bool();
    let (nat_n, nat_zero, _, _) = b.add_nat();
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let l1 = b.l_succ(LevelId::ZERO);
    let l2 = b.l_succ(l1);
    let sort_u = b.sort(lu);
    let true_c = b.cnst(true_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let type0 = b.type0();

    // `Fam.{u} : Nat -> Type 0 := fun _ => (Sort u -> True) -> Bool`
    // `(Sort u -> True) : Sort (imax (u+1) 0) = Sort 0 = Prop`, so
    // `((Sort u -> True) -> Bool) : Sort (imax 0 1) = Sort 1 = Type 0` for EVERY level `u`.
    let fam_n = b.name(&["Fam"]);
    let dom_u = b.pi(&[sort_u], true_c);
    let body_ty = b.pi(&[dom_u], bool_c);
    b.push_decl(Decl::Definition {
        name: fam_n,
        level_params: Box::new([u]),
        ty: b.pi(&[nat_c], type0),
        val: b.lam(&[nat_c], body_ty),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([fam_n]),
    });

    let fam0 = b.app(b.cnst(fam_n, &[LevelId::ZERO]), &[zero_c]);
    let fam1 = b.app(b.cnst(fam_n, &[l1]), &[zero_c]);
    let eq2 = b.cnst(eq_n, &[l2]);
    let refl2 = b.cnst(eq_refl, &[l2]);
    let thm_n = b.name(&["closureLevelBad"]);
    b.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([]),
        ty: b.app(eq2, &[type0, fam0, fam1]),
        val: b.app(refl2, &[type0, fam0]),
        all: Box::new([thm_n]),
    });
    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "closure level_subst mismatch must be rejected",
    );
}

// ============================================================================
// 2. `Proj` Safety Matrix (Arena 089-094 + Runtime Subst + Non-Structures)
// ============================================================================

#[test]
fn m4_proj_non_single_ctor_and_multi_ctor_rejected() {
    // 1. 0-ctor inductive (`False`)
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let ax = b.name(&["f"]);
        b.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: false_c,
            is_unsafe: false,
        });
        let d = b.name(&["bad0"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: false_c,
            val: b.proj(false_n, 0, b.cnst(ax, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_NOT_STRUCTURE"),
            "0-ctor proj must reject",
        );
    }

    // 2. Multi-ctor inductive (`Bool`, `088_projNotStruct`)
    {
        let b = Builder::new();
        let (bool_n, _, true_n, _) = b.add_bool();
        let bool_c = b.cnst(bool_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let d = b.name(&["badMulti"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(bool_n, 0, true_c),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_NOT_STRUCTURE"),
            "multi-ctor Bool proj must reject",
        );
    }
}

#[test]
fn m4_proj_indexed_mutual_and_recursive_rejected() {
    // 1. Indexed single-ctor inductive (`Eq`, `num_indices == 1`)
    {
        let b = Builder::new();
        let (eq_n, refl_n, _) = b.add_eq();
        let (true_n, intro_n) = b.add_true();
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(intro_n, &[]);
        let eq_tt = b.app(b.cnst(eq_n, &[LevelId::ZERO]), &[true_c, intro_c, intro_c]);
        let r = b.app(b.cnst(refl_n, &[LevelId::ZERO]), &[true_c, intro_c]);
        let d = b.name(&["badIdx"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: eq_tt,
            val: b.proj(eq_n, 0, r),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_NOT_STRUCTURE"),
            "indexed inductive proj must reject",
        );
    }

    // 2. Mutual inductive (`all.len() == 2`)
    {
        let b = Builder::new();
        let prop = b.prop();
        let a_n = b.name(&["MutA"]);
        let b_n = b.name(&["MutB"]);
        let a_mk = b.name(&["MutA", "mk"]);
        let b_mk = b.name(&["MutB", "mk"]);
        let a_rec = b.name(&["MutA", "rec"]);
        let b_rec = b.name(&["MutB", "rec"]);
        let a_c = b.cnst(a_n, &[]);
        let b_c = b.cnst(b_n, &[]);
        let amk_c = b.cnst(a_mk, &[]);
        let bmk_c = b.cnst(b_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let mot_a = b.pi(&[a_c], prop);
        let mot_b = b.pi(&[b_c], prop);
        let min_a = b.app(b1, &[amk_c]);
        let min_b = b.app(b1, &[bmk_c]);
        let rec_a_ty = b.pi(&[mot_a, mot_b, min_a, min_b, a_c], b.app(b4, &[b0]));
        let rec_b_ty = b.pi(&[mot_a, mot_b, min_a, min_b, b_c], b.app(b3, &[b0]));
        let rhs_a = b.lam(&[mot_a, mot_b, min_a, min_b], b1);
        let rhs_b = b.lam(&[mot_a, mot_b, min_a, min_b], b0);

        b.push_inductive_block(
            vec![
                InductiveInfo {
                    name: a_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([a_n, b_n]),
                    ctors: Box::new([a_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                },
                InductiveInfo {
                    name: b_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([a_n, b_n]),
                    ctors: Box::new([b_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                },
            ],
            vec![
                ConstructorInfo {
                    name: a_mk,
                    level_params: Box::new([]),
                    ty: a_c,
                    indep_ind: a_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: b_mk,
                    level_params: Box::new([]),
                    ty: b_c,
                    indep_ind: b_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![
                RecursorInfo {
                    name: a_rec,
                    level_params: Box::new([]),
                    ty: rec_a_ty,
                    all: Box::new([a_n, b_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: a_mk,
                        nfields: 0,
                        rhs: rhs_a,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: b_rec,
                    level_params: Box::new([]),
                    ty: rec_b_ty,
                    all: Box::new([a_n, b_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: b_mk,
                        nfields: 0,
                        rhs: rhs_b,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );

        let d = b.name(&["badMutProj"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: a_c,
            val: b.proj(a_n, 0, amk_c),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_OUT_OF_RANGE"),
            "zero-field mutual inductive proj must reject as out of range",
        );
    }

    // 3. Recursive single-ctor inductive (`RecBox : Type 0 | mk (next : RecBox) : RecBox`)
    {
        let b = Builder::new();
        let type0 = b.type0();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let rb_n = b.name(&["RecBox"]);
        let rb_mk = b.name(&["RecBox", "mk"]);
        let rb_rec = b.name(&["RecBox", "rec"]);
        let rb_c = b.cnst(rb_n, &[]);
        let mk_c = b.cnst(rb_mk, &[]);
        let rec_c = b.cnst(rb_rec, &[lu]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[rb_c], rb_c);
        let mot_ty = b.pi(&[rb_c], sort_u);
        let ih_ty = b.app(b1, &[b0]);
        let minor_ret = b.app(b2, &[b.app(mk_c, &[b1])]);
        let minor_ty = b.pi(&[rb_c, ih_ty], minor_ret);
        let rec_ty = b.pi(&[mot_ty, minor_ty, rb_c], b.app(b2, &[b0]));
        let rec_call = b.app(rec_c, &[b2, b1, b0]);
        let rhs = b.lam(&[mot_ty, minor_ty, rb_c], b.app(b1, &[b0, rec_call]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: rb_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([rb_n]),
                ctors: Box::new([rb_mk]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: rb_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: rb_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rb_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([rb_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: rb_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let x_n = b.name(&["x"]);
        b.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: rb_c,
            is_unsafe: false,
        });
        let d = b.name(&["recProjAllowed"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: rb_c,
            val: b.proj(rb_n, 0, b.cnst(x_n, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        // Lean 4 `infer_proj` allows `Expr.proj` on recursive single-ctor 0-index non-mutual
        // structures (`is_structure_like`), while Structure-Eta remains strictly disabled (`!is_rec`).
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "recursive single-ctor 0-index non-mutual proj must accept (Lean 4 is_structure_like)",
        );
    }

    // 4. Mutual 1-ctor 0-index Type structure (`MutS1 | mk (x : MutS2) : MutS1`, `MutS2 | mk : MutS2`):
    //    Lean 4 `infer_proj` allows `Expr.proj` (e.g. `Lean.Meta.Grind.Arith.CommRing.EqCnstr.id`),
    //    while `Prop` mutual structure projecting a non-`Prop` field MUST STILL REJECT.
    {
        let b = Builder::new();
        let type0 = b.type0();
        let prop = b.prop();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);

        let s1_n = b.name(&["MutS1"]);
        let s2_n = b.name(&["MutS2"]);
        let s1_mk = b.name(&["MutS1", "mk"]);
        let s2_mk = b.name(&["MutS2", "mk"]);
        let s1_rec = b.name(&["MutS1", "rec"]);
        let s2_rec = b.name(&["MutS2", "rec"]);
        let s1_c = b.cnst(s1_n, &[]);
        let s2_c = b.cnst(s2_n, &[]);
        let s1_mk_c = b.cnst(s1_mk, &[]);
        let s2_mk_c = b.cnst(s2_mk, &[]);
        let s2_rec_c = b.cnst(s2_rec, &[lu]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let mot_1 = b.pi(&[s1_c], sort_u);
        let mot_2 = b.pi(&[s2_c], sort_u);
        // Under [mot_1, mot_2, x: MutS2, ih: mot_2 x]: mot_1 (MutS1.mk x)
        let min_1_ih = b.app(b1, &[b0]);
        let min_1_ret = b.app(b3, &[b.app(s1_mk_c, &[b1])]);
        let min_1 = b.pi(&[s2_c, min_1_ih], min_1_ret);
        let min_2 = b.app(b1, &[s2_mk_c]);
        let rec_1_ty = b.pi(&[mot_1, mot_2, min_1, min_2, s1_c], b.app(b4, &[b0]));
        let rec_2_ty = b.pi(&[mot_1, mot_2, min_1, min_2, s2_c], b.app(b3, &[b0]));
        let ih_call = b.app(s2_rec_c, &[b4, b3, b2, b1, b0]);
        let rhs_1 = b.lam(&[mot_1, mot_2, min_1, min_2, s2_c], b.app(b2, &[b0, ih_call]));
        let rhs_2 = b.lam(&[mot_1, mot_2, min_1, min_2], b0);

        b.push_inductive_block(
            vec![
                InductiveInfo {
                    name: s1_n,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([s1_n, s2_n]),
                    ctors: Box::new([s1_mk]),
                    num_nested: 0,
                    is_rec: true,
                    is_unsafe: false,
                    is_reflexive: false,
                },
                InductiveInfo {
                    name: s2_n,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([s1_n, s2_n]),
                    ctors: Box::new([s2_mk]),
                    num_nested: 0,
                    is_rec: true,
                    is_unsafe: false,
                    is_reflexive: false,
                },
            ],
            vec![
                ConstructorInfo {
                    name: s1_mk,
                    level_params: Box::new([]),
                    ty: b.pi(&[s2_c], s1_c),
                    indep_ind: s1_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: s2_mk,
                    level_params: Box::new([]),
                    ty: s2_c,
                    indep_ind: s2_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![
                RecursorInfo {
                    name: s1_rec,
                    level_params: Box::new([u]),
                    ty: rec_1_ty,
                    all: Box::new([s1_n, s2_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: s1_mk,
                        nfields: 1,
                        rhs: rhs_1,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: s2_rec,
                    level_params: Box::new([u]),
                    ty: rec_2_ty,
                    all: Box::new([s1_n, s2_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: s2_mk,
                        nfields: 0,
                        rhs: rhs_2,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );

        let s_ax = b.name(&["mutS"]);
        b.push_decl(Decl::Axiom {
            name: s_ax,
            level_params: Box::new([]),
            ty: s1_c,
            is_unsafe: false,
        });
        let ok_d = b.name(&["mutStructProjOk"]);
        b.push_decl(Decl::Definition {
            name: ok_d,
            level_params: Box::new([]),
            ty: s2_c,
            val: b.proj(s1_n, 0, b.cnst(s_ax, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([ok_d]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "mutual single-ctor 0-index Type structure proj must accept (Lean 4 EqCnstr.id parity)",
        );
        let _ = prop;
    }

    // 5. Mutual single-ctor `Prop` structure projecting a non-`Prop` field MUST REJECT!
    {
        let b = Builder::new();
        let prop = b.prop();
        let type0 = b.type0();
        let p1_n = b.name(&["MutP1"]);
        let p2_n = b.name(&["MutP2"]);
        let p1_mk = b.name(&["MutP1", "mk"]);
        let p2_mk = b.name(&["MutP2", "mk"]);
        let p1_rec = b.name(&["MutP1", "rec"]);
        let p2_rec = b.name(&["MutP2", "rec"]);
        let p1_c = b.cnst(p1_n, &[]);
        let p2_c = b.cnst(p2_n, &[]);
        let p1_mk_c = b.cnst(p1_mk, &[]);
        let p2_mk_c = b.cnst(p2_mk, &[]);
        let nat_n = b.name(&["MutNat"]);
        b.push_decl(Decl::Axiom {
            name: nat_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let nat_c = b.cnst(nat_n, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let mot_1 = b.pi(&[p1_c], prop);
        let mot_2 = b.pi(&[p2_c], prop);
        let min_1 = b.pi(&[nat_c], b.app(b2, &[b.app(p1_mk_c, &[b0])]));
        let min_2 = b.app(b1, &[p2_mk_c]);
        let rec_1_ty = b.pi(&[mot_1, mot_2, min_1, min_2, p1_c], b.app(b4, &[b0]));
        let rec_2_ty = b.pi(&[mot_1, mot_2, min_1, min_2, p2_c], b.app(b3, &[b0]));
        let rhs_1 = b.lam(&[mot_1, mot_2, min_1, min_2, nat_c], b.app(b2, &[b0]));
        let rhs_2 = b.lam(&[mot_1, mot_2, min_1, min_2], b0);

        b.push_inductive_block(
            vec![
                InductiveInfo {
                    name: p1_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([p1_n, p2_n]),
                    ctors: Box::new([p1_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                },
                InductiveInfo {
                    name: p2_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([p1_n, p2_n]),
                    ctors: Box::new([p2_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                },
            ],
            vec![
                ConstructorInfo {
                    name: p1_mk,
                    level_params: Box::new([]),
                    ty: b.pi(&[nat_c], p1_c),
                    indep_ind: p1_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: p2_mk,
                    level_params: Box::new([]),
                    ty: p2_c,
                    indep_ind: p2_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![
                RecursorInfo {
                    name: p1_rec,
                    level_params: Box::new([]),
                    ty: rec_1_ty,
                    all: Box::new([p1_n, p2_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: p1_mk,
                        nfields: 1,
                        rhs: rhs_1,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: p2_rec,
                    level_params: Box::new([]),
                    ty: rec_2_ty,
                    all: Box::new([p1_n, p2_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: p2_mk,
                        nfields: 0,
                        rhs: rhs_2,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );

        let p_ax = b.name(&["mutP"]);
        b.push_decl(Decl::Axiom {
            name: p_ax,
            level_params: Box::new([]),
            ty: p1_c,
            is_unsafe: false,
        });
        let bad_d = b.name(&["badMutPropProj"]);
        b.push_decl(Decl::Definition {
            name: bad_d,
            level_params: Box::new([]),
            ty: nat_c,
            val: b.proj(p1_n, 0, b.cnst(p_ax, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([bad_d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_PROP_FORBIDDEN"),
            "mutual Prop structure projecting non-Prop field MUST reject",
        );
    }
}

#[test]
fn m4_proj_nested_inductive_and_out_of_bounds_rejected() {
    // 1. Nested single-ctor 0-index non-mutual inductive (`NestedWrap | mk (child : Box.{0} NestedWrap)`)
    // matches Lean 4's `Lean.Doc.Part.content` (#195): `Expr.proj` is accepted.
    {
        let b = Builder::new();
        let (box_n, box_mk) = b.add_box_inductive();
        let nw_n = b.name(&["NestedWrap"]);
        let nw_mk = b.name(&["NestedWrap", "mk"]);
        let nw_rec = b.name(&["NestedWrap", "rec"]);
        let nw_rec1 = b.name(&["NestedWrap", "rec_1"]);
        let u1 = b.name(&["u_1"]);
        let lu1 = b.l_param(u1);
        let sort_u1 = b.sort(lu1);
        let type0 = b.type0();

        let nw_c = b.cnst(nw_n, &[]);
        let mk_c = b.cnst(nw_mk, &[]);
        let box0 = b.cnst(box_n, &[LevelId::ZERO]);
        let box_mk0 = b.cnst(box_mk, &[LevelId::ZERO]);
        let box_nw = b.app(box0, &[nw_c]);
        let rec_c = b.cnst(nw_rec, &[lu1]);
        let rec1_c = b.cnst(nw_rec1, &[lu1]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let mk_ty = b.pi(&[box_nw], nw_c);
        let mot1 = b.pi(&[nw_c], sort_u1);
        let mot2 = b.pi(&[box_nw], sort_u1);

        let m_mk_ih = b.app(b1, &[b0]);
        let m_mk_ret = b.app(b3, &[b.app(mk_c, &[b1])]);
        let m_mk = b.pi(&[box_nw, m_mk_ih], m_mk_ret);

        let m_bmk_ih = b.app(b3, &[b0]);
        let m_bmk_ret = b.app(b3, &[b.app(box_mk0, &[nw_c, b1])]);
        let m_bmk = b.pi(&[nw_c, m_bmk_ih], m_bmk_ret);

        let rec_ty = b.pi(&[mot1, mot2, m_mk, m_bmk, nw_c], b.app(b4, &[b0]));
        let rec1_ty = b.pi(&[mot1, mot2, m_mk, m_bmk, box_nw], b.app(b3, &[b0]));

        let rhs_mk = b.lam(
            &[mot1, mot2, m_mk, m_bmk, box_nw],
            b.app(b2, &[b0, b.app(rec1_c, &[b4, b3, b2, b1, b0])]),
        );
        let rhs_bmk = b.lam(
            &[mot1, mot2, m_mk, m_bmk, nw_c],
            b.app(b1, &[b0, b.app(rec_c, &[b4, b3, b2, b1, b0])]),
        );

        b.push_inductive_block(
            vec![InductiveInfo {
                name: nw_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nw_n]),
                ctors: Box::new([nw_mk]),
                num_nested: 1,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nw_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: nw_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![
                RecursorInfo {
                    name: nw_rec,
                    level_params: Box::new([u1]),
                    ty: rec_ty,
                    all: Box::new([nw_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: nw_mk,
                        nfields: 1,
                        rhs: rhs_mk,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: nw_rec1,
                    level_params: Box::new([u1]),
                    ty: rec1_ty,
                    all: Box::new([nw_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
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

        let x_n = b.name(&["x"]);
        b.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: nw_c,
            is_unsafe: false,
        });
        let d = b.name(&["nestedProjAllowed"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: box_nw,
            val: b.proj(nw_n, 0, b.cnst(x_n, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "nested single-ctor 0-index non-mutual proj must accept (#195)",
        );
    }

    // 2. Out-of-bounds field index (`087_projOutOfRange`) & struct_name mismatch
    {
        let b = Builder::new();
        let (bool_n, _, true_n, _) = b.add_bool();
        let (box_n, box_mk) = b.add_box_inductive();
        let bool_c = b.cnst(bool_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let box_val = b.app(b.cnst(box_mk, &[LevelId::ZERO]), &[bool_c, true_c]);
        let d = b.name(&["oobProj"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(box_n, 1, box_val),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_OUT_OF_RANGE"),
            "out-of-bounds field index must reject",
        );

        let b2 = Builder::new();
        let (bool_n2, _, true_n2, _) = b2.add_bool();
        let (_box_n2, box_mk2) = b2.add_box_inductive();
        let (unit_n2, _) = b2.add_true();
        let bool_c2 = b2.cnst(bool_n2, &[]);
        let bv2 = b2.app(
            b2.cnst(box_mk2, &[LevelId::ZERO]),
            &[bool_c2, b2.cnst(true_n2, &[])],
        );
        let d2 = b2.name(&["wrongStructProj"]);
        b2.push_decl(Decl::Definition {
            name: d2,
            level_params: Box::new([]),
            ty: bool_c2,
            val: b2.proj(unit_n2, 0, bv2),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d2]),
        });
        assert_rejected_all_threads(
            &b2.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_OUT_OF_RANGE"),
            "mismatched struct name on 0-field struct must reject",
        );

        let b3 = Builder::new();
        let (bool_n3, _, true_n3, _) = b3.add_bool();
        let (_box_n3, box_mk3) = b3.add_box_inductive();
        let (pb_n3, _) = b3.add_prop_box();
        let bool_c3 = b3.cnst(bool_n3, &[]);
        let bv3 = b3.app(
            b3.cnst(box_mk3, &[LevelId::ZERO]),
            &[bool_c3, b3.cnst(true_n3, &[])],
        );
        let d3 = b3.name(&["mismatch1FieldStructProj"]);
        b3.push_decl(Decl::Definition {
            name: d3,
            level_params: Box::new([]),
            ty: bool_c3,
            val: b3.proj(pb_n3, 0, bv3),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d3]),
        });
        assert_rejected_all_threads(
            &b3.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_INVALID"),
            "mismatched 1-field struct name must reject with PROJ_INVALID",
        );

        let b4 = Builder::new();
        let (bool_n4, _, true_n4, _) = b4.add_bool();
        let bool_c4 = b4.cnst(bool_n4, &[]);
        let ghost_n = b4.name(&["GhostStruct"]);
        let d4 = b4.name(&["unknownStructProj"]);
        b4.push_decl(Decl::Definition {
            name: d4,
            level_params: Box::new([]),
            ty: bool_c4,
            val: b4.proj(ghost_n, 0, b4.cnst(true_n4, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d4]),
        });
        assert_rejected_all_threads(
            &b4.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_UNKNOWN_STRUCT"),
            "unknown struct name in Proj must reject",
        );
    }
}

fn check_prop_structure_field(field_idx: u32, expect_accept: bool) {
    let b = Builder::new();
    let (true_n, _) = b.add_true();
    let (bool_n, _, _, _) = b.add_bool();
    let (eq_n, _, _) = b.add_eq();
    let true_c = b.cnst(true_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let ps_n = b.add_prop_structure(true_c, bool_c, eq_n);
    let ps_c = b.cnst(ps_n, &[]);

    let x_n = b.name(&["x"]);
    b.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::new([]),
        ty: ps_c,
        is_unsafe: false,
    });
    let x_c = b.cnst(x_n, &[]);
    let p = b.proj(ps_n, field_idx, x_c);

    let (ret_ty, is_thm) = match field_idx {
        0 | 2 | 5 => (true_c, true),
        1 | 3 => (bool_c, false),
        4 => {
            let l1 = b.l_succ(LevelId::ZERO);
            let eq1 = b.cnst(eq_n, &[l1]);
            let p3 = b.proj(ps_n, 3, x_c);
            (b.app(eq1, &[bool_c, p3, p3]), true)
        }
        _ => unreachable!(),
    };

    let decl_n = b.name(&[&format!("projField{field_idx}")]);
    if is_thm {
        b.push_decl(Decl::Theorem {
            name: decl_n,
            level_params: Box::new([]),
            ty: ret_ty,
            val: p,
            all: Box::new([decl_n]),
        });
    } else {
        b.push_decl(Decl::Definition {
            name: decl_n,
            level_params: Box::new([]),
            ty: ret_ty,
            val: p,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([decl_n]),
        });
    }

    let arena = b.finish();
    if expect_accept {
        assert_accepted_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            &format!("PropStructure field {field_idx}"),
        );
    } else {
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            Some("PROJ_PROP_FORBIDDEN"),
            &format!("PropStructure field {field_idx}"),
        );
    }
}

#[test]
fn m4_proj_matrix_089_091_valid_prop_projs_accepted() {
    check_prop_structure_field(0, true); // 089_projProp1
    check_prop_structure_field(2, true); // 091_projProp3 (skips independent Data field 1)
}

#[test]
fn m4_proj_matrix_090_092_093_094_invalid_prop_projs_rejected() {
    check_prop_structure_field(1, false); // 090_projProp2 (Data field)
    check_prop_structure_field(3, false); // 092_projProp4 (Data field depended on by 4)
    check_prop_structure_field(4, false); // 093_projProp5 (Prop field depending on Data field 3)
    check_prop_structure_field(5, false); // 094_projProp6 (Prop field following dependent Data field 3)
}

#[test]
fn m4_proj_param_prop_imax_prop_and_polymorphic_struct() {
    // 1. `PBox (α : Type 0) : Prop | mk (x : α) : PBox α` (`proj-of-param-prop`)
    {
        let b = Builder::new();
        let (bool_n, _, _, _) = b.add_bool();
        let prop = b.prop();
        let type0 = b.type0();
        let bool_c = b.cnst(bool_n, &[]);
        let pbox_n = b.name(&["PBox"]);
        let pbox_mk = b.name(&["PBox", "mk"]);
        let pbox_rec = b.name(&["PBox", "rec"]);
        let pbox_c = b.cnst(pbox_n, &[]);
        let mk_c = b.cnst(pbox_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let ind_ty = b.pi(&[type0], prop);
        let pbox_b1 = b.app(pbox_c, &[b1]);
        let mk_ty = b.pi(&[type0, b0], pbox_b1);
        let mot_ty = b.pi(&[b.app(pbox_c, &[b0])], prop);
        let min_ret = b.app(b1, &[b.app(mk_c, &[b2, b0])]);
        let min_ty = b.pi(&[b1], min_ret);
        let rec_ty = b.pi(
            &[type0, mot_ty, min_ty, b.app(pbox_c, &[b2])],
            b.app(b2, &[b0]),
        );
        let rhs = b.lam(&[type0, mot_ty, min_ty, b2], b.app(b1, &[b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: pbox_n,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([pbox_n]),
                ctors: Box::new([pbox_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pbox_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: pbox_n,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: pbox_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([pbox_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: pbox_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let x_n = b.name(&["x"]);
        b.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: b.app(pbox_c, &[bool_c]),
            is_unsafe: false,
        });
        let d = b.name(&["badParamPropProj"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(pbox_n, 0, b.cnst(x_n, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_PROP_FORBIDDEN"),
            "param Prop struct projecting Bool must reject",
        );
    }

    // 2. `ImaxProp : Sort (imax 1 0) | mk (x : Bool) : ImaxProp` (`proj-of-imax-prop`, Lean #14613)
    {
        let b = Builder::new();
        let (bool_n, _, _, _) = b.add_bool();
        let l1 = b.l_succ(LevelId::ZERO);
        let s_imax = b.sort(b.l_imax(l1, LevelId::ZERO));
        let bool_c = b.cnst(bool_n, &[]);
        let ip_n = b.name(&["ImaxProp"]);
        let ip_mk = b.name(&["ImaxProp", "mk"]);
        let ip_rec = b.name(&["ImaxProp", "rec"]);
        let ip_c = b.cnst(ip_n, &[]);
        let mk_c = b.cnst(ip_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[bool_c], ip_c);
        let mot_ty = b.pi(&[ip_c], b.prop());
        let min_ty = b.pi(&[bool_c], b.app(b1, &[b.app(mk_c, &[b0])]));
        let rec_ty = b.pi(&[mot_ty, min_ty, ip_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot_ty, min_ty, bool_c], b.app(b1, &[b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: ip_n,
                level_params: Box::new([]),
                ty: s_imax,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ip_n]),
                ctors: Box::new([ip_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ip_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: ip_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ip_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([ip_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ip_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let x_n = b.name(&["x"]);
        b.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: ip_c,
            is_unsafe: false,
        });
        let d = b.name(&["badImaxPropProj"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(ip_n, 0, b.cnst(x_n, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_PROP_FORBIDDEN"),
            "imax(1, 0) Prop struct projecting Bool must reject",
        );
    }

    // 3. Valid Type & Prop-field projections on `Box.{0}` and `PropBox`
    {
        let b = Builder::new();
        let (true_n, true_intro) = b.add_true();
        let (bool_n, _, true_bool, _) = b.add_bool();
        let (box_n, box_mk) = b.add_box_inductive();
        let (pb_n, pb_mk) = b.add_prop_box();
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let bool_c = b.cnst(bool_n, &[]);
        let true_bool_c = b.cnst(true_bool, &[]);

        let box0 = b.app(b.cnst(box_mk, &[LevelId::ZERO]), &[bool_c, true_bool_c]);
        let d1 = b.name(&["validBoxBoolProj"]);
        b.push_decl(Decl::Definition {
            name: d1,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(box_n, 0, box0),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d1]),
        });

        let pb_val = b.app(b.cnst(pb_mk, &[]), &[true_c, intro_c]);
        let t1 = b.name(&["validBoxTrueProj"]);
        b.push_decl(Decl::Theorem {
            name: t1,
            level_params: Box::new([]),
            ty: true_c,
            val: b.proj(pb_n, 0, pb_val),
            all: Box::new([t1]),
        });

        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "valid Type and Prop-field projections",
        );
    }
}

#[test]
fn m4_proj_prop_struct_runtime_subst_and_unchecked_inner_rejected() {
    // 1. Dependent `PropDepOwner (α : Type 0) (p : α -> Prop) : Prop | mk (x : α) (h : p x)`:
    //    Projecting field 1 (`h : p (s.0)`) performs runtime param + field substitution and rejects!
    {
        let b = Builder::new();
        let (true_n, _) = b.add_true();
        let (bool_n, _, _, _) = b.add_bool();
        let prop = b.prop();
        let type0 = b.type0();
        let true_c = b.cnst(true_n, &[]);
        let bool_c = b.cnst(bool_n, &[]);

        let pdo_n = b.name(&["PropDepOwner"]);
        let pdo_mk = b.name(&["PropDepOwner", "mk"]);
        let pdo_rec = b.name(&["PropDepOwner", "rec"]);
        let pdo_c = b.cnst(pdo_n, &[]);
        let mk_c = b.cnst(pdo_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let pred_ty = b.pi(&[b0], prop);
        let ind_ty = b.pi(&[type0, pred_ty], prop);
        let mk_ty = b.pi(
            &[type0, pred_ty, b1, b.app(b1, &[b0])],
            b.app(pdo_c, &[b3, b2]),
        );

        let pdo_ab = b.app(pdo_c, &[b1, b0]);
        let mot_ty = b.pi(&[pdo_ab], prop);
        let min_ret = b.app(b2, &[b.app(mk_c, &[b4, b3, b1, b0])]);
        let min_ty = b.pi(&[b2, b.app(b2, &[b0])], min_ret);
        let rec_ty = b.pi(
            &[type0, pred_ty, mot_ty, min_ty, b.app(pdo_c, &[b3, b2])],
            b.app(b2, &[b0]),
        );
        let rhs = b.lam(
            &[type0, pred_ty, mot_ty, min_ty, b3, b.app(b3, &[b0])],
            b.app(b2, &[b1, b0]),
        );

        b.push_inductive_block(
            vec![InductiveInfo {
                name: pdo_n,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([pdo_n]),
                ctors: Box::new([pdo_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pdo_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: pdo_n,
                cidx: 0,
                num_params: 2,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: pdo_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([pdo_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: pdo_mk,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let pred = b.lam(&[bool_c], true_c);
        let s_n = b.name(&["s"]);
        b.push_decl(Decl::Axiom {
            name: s_n,
            level_params: Box::new([]),
            ty: b.app(pdo_c, &[bool_c, pred]),
            is_unsafe: false,
        });
        let thm_n = b.name(&["badRuntimeSubstDepProj"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: true_c,
            val: b.proj(pdo_n, 1, b.cnst(s_n, &[])),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_PROP_FORBIDDEN"),
            "Prop struct dependent runtime subst proj must reject",
        );
    }

    // 2. Unchecked inner struct expression (`other/proj-of-prop` style)
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let (_true_n, true_intro) = b.add_true();
        let (box_n, box_mk) = b.add_box_inductive();
        let false_c = b.cnst(false_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let ill_box = b.app(b.cnst(box_mk, &[l1]), &[false_c, intro_c]);
        let thm_n = b.name(&["badInnerProj"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: false_c,
            val: b.proj(box_n, 0, ill_box),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("APP_TYPE_MISMATCH"),
            "ill-typed inner struct_expr inside Proj must reject",
        );
    }
}

#[test]
fn m4_proj_valid_type_dependent_struct_and_ndjson_proj_accepted() {
    // 1. Valid Type-valued dependent structure `SigmaBool : Type 0 | mk (b : Bool) (h : Eq Bool b b)`
    {
        let b = Builder::new();
        let (bool_n, _, true_n, _) = b.add_bool();
        let (eq_n, eq_refl, _) = b.add_eq();
        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let bool_c = b.cnst(bool_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let sig_n = b.name(&["SigmaBool"]);
        let sig_mk = b.name(&["SigmaBool", "mk"]);
        let sig_rec = b.name(&["SigmaBool", "rec"]);
        let sig_c = b.cnst(sig_n, &[]);
        let mk_c = b.cnst(sig_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let eq_b0_b0 = b.app(eq1, &[bool_c, b0, b0]);
        let mk_ty = b.pi(&[bool_c, eq_b0_b0], sig_c);
        let mot_ty = b.pi(&[sig_c], sort_u);
        let min_ret = b.app(b2, &[b.app(mk_c, &[b1, b0])]);
        let min_ty = b.pi(&[bool_c, eq_b0_b0], min_ret);
        let rec_ty = b.pi(&[mot_ty, min_ty, sig_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot_ty, min_ty, bool_c, eq_b0_b0], b.app(b2, &[b1, b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: sig_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([sig_n]),
                ctors: Box::new([sig_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: sig_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: sig_n,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: sig_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([sig_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: sig_mk,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let sb_n = b.name(&["sb"]);
        b.push_decl(Decl::Axiom {
            name: sb_n,
            level_params: Box::new([]),
            ty: sig_c,
            is_unsafe: false,
        });
        let sb_c = b.cnst(sb_n, &[]);
        let p0 = b.proj(sig_n, 0, sb_c);
        let p1 = b.proj(sig_n, 1, sb_c);

        let thm_dep_n = b.name(&["depFieldOk"]);
        b.push_decl(Decl::Theorem {
            name: thm_dep_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, p0, p0]),
            val: p1,
            all: Box::new([thm_dep_n]),
        });

        let rfl_true = b.app(refl1, &[bool_c, true_c]);
        let concrete_sb = b.app(mk_c, &[true_c, rfl_true]);
        let concrete_p0 = b.proj(sig_n, 0, concrete_sb);
        let thm_red_n = b.name(&["projRedOk"]);
        b.push_decl(Decl::Theorem {
            name: thm_red_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, concrete_p0, true_c]),
            val: rfl_true,
            all: Box::new([thm_red_n]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "valid dependent Type struct proj & reduction",
        );
    }

    // 2. Valid `Prop` field proj via `parse_ndjson` (`PAnd : Prop | mk (a : True) (b : True)`)
    let ndjson_proj = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"True\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"intro\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"il\":1,\"param\":4}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":1}\n",
        "{\"const\":{\"name\":1,\"us\":[]},\"ie\":2}\n",
        "{\"const\":{\"name\":2,\"us\":[]},\"ie\":3}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":4,\"type\":2},\"ie\":4}\n",
        "{\"bvar\":0,\"ie\":5}\n",
        "{\"app\":{\"arg\":3,\"fn\":5},\"ie\":6}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":6,\"name\":4,\"type\":4},\"ie\":7}\n",
        "{\"bvar\":2,\"ie\":8}\n",
        "{\"app\":{\"arg\":5,\"fn\":8},\"ie\":9}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":9,\"name\":4,\"type\":2},\"ie\":10}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":10,\"name\":4,\"type\":6},\"ie\":11}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":11,\"name\":4,\"type\":4},\"ie\":12}\n",
        "{\"ie\":13,\"lam\":{\"binderInfo\":\"default\",\"body\":5,\"name\":4,\"type\":6}}\n",
        "{\"ie\":14,\"lam\":{\"binderInfo\":\"default\",\"body\":13,\"name\":4,\"type\":4}}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":1,\"isUnsafe\":false,\"levelParams\":[],\"name\":2,\"numFields\":0,\"numParams\":0,\"type\":2}],\"recs\":[{\"all\":[1],\"isUnsafe\":false,\"k\":true,\"levelParams\":[4],\"name\":3,\"numIndices\":0,\"numMinors\":1,\"numMotives\":1,\"numParams\":0,\"rules\":[{\"ctor\":2,\"nfields\":0,\"rhs\":14}],\"type\":12}],\"types\":[{\"all\":[1],\"ctors\":[2],\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":0}]}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"PAnd\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":5,\"str\":\"mk\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":5,\"str\":\"rec\"}}\n",
        "{\"const\":{\"name\":5,\"us\":[]},\"ie\":15}\n",
        "{\"const\":{\"name\":6,\"us\":[]},\"ie\":16}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":15,\"name\":4,\"type\":2},\"ie\":17}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":17,\"name\":4,\"type\":2},\"ie\":18}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":4,\"type\":15},\"ie\":19}\n",
        "{\"bvar\":1,\"ie\":20}\n",
        "{\"app\":{\"arg\":20,\"fn\":16},\"ie\":21}\n",
        "{\"app\":{\"arg\":5,\"fn\":21},\"ie\":22}\n",
        "{\"app\":{\"arg\":22,\"fn\":8},\"ie\":23}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":23,\"name\":4,\"type\":2},\"ie\":24}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":24,\"name\":4,\"type\":2},\"ie\":25}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":9,\"name\":4,\"type\":15},\"ie\":26}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":26,\"name\":4,\"type\":25},\"ie\":27}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":27,\"name\":4,\"type\":19},\"ie\":28}\n",
        "{\"app\":{\"arg\":20,\"fn\":8},\"ie\":29}\n",
        "{\"app\":{\"arg\":5,\"fn\":29},\"ie\":30}\n",
        "{\"ie\":31,\"lam\":{\"binderInfo\":\"default\",\"body\":30,\"name\":4,\"type\":2}}\n",
        "{\"ie\":32,\"lam\":{\"binderInfo\":\"default\",\"body\":31,\"name\":4,\"type\":2}}\n",
        "{\"ie\":33,\"lam\":{\"binderInfo\":\"default\",\"body\":32,\"name\":4,\"type\":25}}\n",
        "{\"ie\":34,\"lam\":{\"binderInfo\":\"default\",\"body\":33,\"name\":4,\"type\":19}}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":5,\"isUnsafe\":false,\"levelParams\":[],\"name\":6,\"numFields\":2,\"numParams\":0,\"type\":18}],\"recs\":[{\"all\":[5],\"isUnsafe\":false,\"k\":false,\"levelParams\":[4],\"name\":7,\"numIndices\":0,\"numMinors\":1,\"numMotives\":1,\"numParams\":0,\"rules\":[{\"ctor\":6,\"nfields\":2,\"rhs\":34}],\"type\":28}],\"types\":[{\"all\":[5],\"ctors\":[6],\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":5,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":0}]}}\n",
        "{\"in\":8,\"str\":{\"pre\":0,\"str\":\"pa\"}}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":8,\"type\":15}}\n",
        "{\"const\":{\"name\":8,\"us\":[]},\"ie\":35}\n",
        "{\"ie\":36,\"proj\":{\"idx\":1,\"struct\":35,\"typeName\":5}}\n",
        "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"okPropProj\"}}\n",
        "{\"thm\":{\"all\":[9],\"levelParams\":[],\"name\":9,\"type\":2,\"value\":36}}\n",
    );
    let arena = parse_ndjson(ndjson_proj.as_bytes()).expect("valid ndjson proj");
    assert_accepted_all_threads(&arena, CheckPolicy::StrictArena, "ndjson valid Prop proj");
}

// ============================================================================
// 3. Native 1+14 `Nat` Arithmetic & DoS Guard
// ============================================================================

#[test]
fn m4_nat_1_plus_14_u64_and_biguint_positive_accepts() {
    let b = Builder::new();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (bool_n, bool_false_n, bool_true_n, _) = b.add_bool();
    let (nat_n, _, nat_succ_n, _) = b.add_nat();
    let ops = b.add_nat_14_ops(nat_n, bool_n);

    let l1 = b.l_succ(LevelId::ZERO);
    let nat_c = b.cnst(nat_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let succ_c = b.cnst(nat_succ_n, &[]);
    let true_c = b.cnst(bool_true_n, &[]);
    let false_c = b.cnst(bool_false_n, &[]);

    let n0 = b.nat_u64(0);
    let n1 = b.nat_u64(1);
    let n2 = b.nat_u64(2);
    let n5 = b.nat_u64(5);
    let n17 = b.nat_u64(17);
    let n64 = b.nat_u64(64);
    let n2p32 = b.nat_u64(1u64 << 32);
    let n_u64_max = b.nat_u64(u64::MAX);
    let big_2p64 = BigUint::from(1u128 << 64);
    let n_2p64 = b.nat_big(&big_2p64);
    let n_2p64_p5 = b.nat_big(&(&big_2p64 + 5u64));
    let big_2p128 = BigUint::from(1u128) << 128;
    let n_2p128 = b.nat_big(&big_2p128);
    let big_2p128_p17 = &big_2p128 + 17u64;
    let n_2p128_p17 = b.nat_big(&big_2p128_p17);
    let big_2p80 = BigUint::from(1u128) << 80;
    let n_g1 = b.nat_big(&(&big_2p80 + 9u64));
    let n_g2 = b.nat_big(&(&big_2p80 + 19u64));

    let add_nat_eq_thm = |name_s: &str, lhs: ExprId, rhs: ExprId| {
        let thm_n = b.name(&[name_s]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, lhs, rhs]),
            val: b.app(refl1, &[nat_c, rhs]),
            all: Box::new([thm_n]),
        });
    };

    add_nat_eq_thm("nat_succ_max", b.app(succ_c, &[n_u64_max]), n_2p64);
    add_nat_eq_thm(
        "nat_add_max",
        b.app(b.cnst(ops.add, &[]), &[n_u64_max, n1]),
        n_2p64,
    );
    let n_2p129_p17 = b.nat_big(&(&big_2p128 + &big_2p128_p17));
    add_nat_eq_thm(
        "nat_add_big",
        b.app(b.cnst(ops.add, &[]), &[n_2p128, n_2p128_p17]),
        n_2p129_p17,
    );
    add_nat_eq_thm(
        "nat_sub_trunc",
        b.app(b.cnst(ops.sub, &[]), &[n_u64_max, n_2p64]),
        n0,
    );
    add_nat_eq_thm(
        "nat_sub_demote",
        b.app(b.cnst(ops.sub, &[]), &[n_2p64_p5, n_2p64]),
        n5,
    );
    add_nat_eq_thm(
        "nat_mul_promote",
        b.app(b.cnst(ops.mul, &[]), &[n2p32, n2p32]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_mul_big",
        b.app(b.cnst(ops.mul, &[]), &[n_2p64, n_2p64]),
        n_2p128,
    );
    add_nat_eq_thm(
        "nat_div_zero_u64",
        b.app(b.cnst(ops.div, &[]), &[n_u64_max, n0]),
        n0,
    );
    add_nat_eq_thm(
        "nat_div_zero_big",
        b.app(b.cnst(ops.div, &[]), &[n_2p128_p17, n0]),
        n0,
    );
    add_nat_eq_thm(
        "nat_div_big",
        b.app(b.cnst(ops.div, &[]), &[n_2p128_p17, n_2p64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_mod_zero_u64",
        b.app(b.cnst(ops.mod_, &[]), &[n_u64_max, n0]),
        n_u64_max,
    );
    add_nat_eq_thm(
        "nat_mod_zero_big",
        b.app(b.cnst(ops.mod_, &[]), &[n_2p128_p17, n0]),
        n_2p128_p17,
    );
    add_nat_eq_thm(
        "nat_mod_big",
        b.app(b.cnst(ops.mod_, &[]), &[n_2p128_p17, n_2p64]),
        n17,
    );
    add_nat_eq_thm("nat_pow_0_0", b.app(b.cnst(ops.pow, &[]), &[n0, n0]), n1);
    add_nat_eq_thm(
        "nat_pow_2_64",
        b.app(b.cnst(ops.pow, &[]), &[n2, n64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_pow_big_sq",
        b.app(b.cnst(ops.pow, &[]), &[n_2p64, n2]),
        n_2p128,
    );
    add_nat_eq_thm(
        "nat_gcd_big_5",
        b.app(b.cnst(ops.gcd, &[]), &[n_g1, n_g2]),
        n5,
    );
    add_nat_eq_thm(
        "nat_gcd_big_pow2",
        b.app(b.cnst(ops.gcd, &[]), &[n_2p128, n_2p64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_land_disjoint",
        b.app(b.cnst(ops.land, &[]), &[n_u64_max, n_2p64]),
        n0,
    );
    add_nat_eq_thm(
        "nat_land_low5",
        b.app(b.cnst(ops.land, &[]), &[n_2p64_p5, n5]),
        n5,
    );
    let n_2p64_or_max = b.nat_big(&(&big_2p64 | BigUint::from(u64::MAX)));
    add_nat_eq_thm(
        "nat_lor_mix",
        b.app(b.cnst(ops.lor, &[]), &[n_2p64, n_u64_max]),
        n_2p64_or_max,
    );
    add_nat_eq_thm(
        "nat_xor_demote",
        b.app(b.cnst(ops.xor, &[]), &[n_2p64_p5, n_2p64]),
        n5,
    );
    add_nat_eq_thm(
        "nat_shl_64",
        b.app(b.cnst(ops.shift_left, &[]), &[n1, n64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_shl_big",
        b.app(b.cnst(ops.shift_left, &[]), &[n_2p64, n64]),
        n_2p128,
    );
    add_nat_eq_thm(
        "nat_shr_big",
        b.app(b.cnst(ops.shift_right, &[]), &[n_2p128_p17, n64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_shr_huge_rhs",
        b.app(b.cnst(ops.shift_right, &[]), &[n_2p64, n_2p128]),
        n0,
    );

    let add_bool_eq_thm = |name_s: &str, lhs: ExprId, rhs: ExprId| {
        let thm_n = b.name(&[name_s]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, lhs, rhs]),
            val: b.app(refl1, &[bool_c, rhs]),
            all: Box::new([thm_n]),
        });
    };
    add_bool_eq_thm(
        "nat_beq_eq",
        b.app(b.cnst(ops.beq, &[]), &[n_2p64, n_2p64]),
        true_c,
    );
    add_bool_eq_thm(
        "nat_beq_ne",
        b.app(b.cnst(ops.beq, &[]), &[n_u64_max, n_2p64]),
        false_c,
    );
    add_bool_eq_thm(
        "nat_ble_le",
        b.app(b.cnst(ops.ble, &[]), &[n_u64_max, n_2p64]),
        true_c,
    );
    add_bool_eq_thm(
        "nat_ble_gt",
        b.app(b.cnst(ops.ble, &[]), &[n_2p64, n_u64_max]),
        false_c,
    );

    assert_accepted_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        "all 1+14 Nat ops across u64::MAX / BigUint",
    );
}

#[test]
fn m4_nat_1_plus_14_wrong_value_rejects() {
    let big_2p64 = BigUint::from(1u128 << 64);
    let cases: &[(&str, bool)] = &[
        ("succ", false),
        ("add", false),
        ("sub", false),
        ("mul", false),
        ("div_zero", false),
        ("mod_zero", false),
        ("pow_zero_zero", false),
        ("gcd", false),
        ("land", false),
        ("lor", false),
        ("xor", false),
        ("shl", false),
        ("shr", false),
        ("beq", true),
        ("ble", true),
    ];

    for &(op_tag, is_bool) in cases {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (bool_n, _, bool_true_n, _) = b.add_bool();
        let (nat_n, _, succ_n, _) = b.add_nat();
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let bool_c = b.cnst(bool_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let n0 = b.nat_u64(0);
        let n1 = b.nat_u64(1);
        let n2 = b.nat_u64(2);
        let n64 = b.nat_u64(64);
        let n_max = b.nat_u64(u64::MAX);
        let n_2p64 = b.nat_big(&big_2p64);
        let n_2p64_p1 = b.nat_big(&(&big_2p64 + 1u64));
        let true_c = b.cnst(bool_true_n, &[]);

        let (lhs, bad_rhs) = match op_tag {
            "succ" => (b.app(b.cnst(succ_n, &[]), &[n_max]), n_max),
            "add" => (
                b.app(
                    b.cnst(ops.add, &[]),
                    &[b.nat_u64(123_456_789), b.nat_u64(987_654_321)],
                ),
                b.nat_u64(1_111_111_111),
            ),
            "sub" => (b.app(b.cnst(ops.sub, &[]), &[n_max, n_2p64]), n1),
            "mul" => (b.app(b.cnst(ops.mul, &[]), &[n_2p64, n2]), n_2p64),
            "div_zero" => (b.app(b.cnst(ops.div, &[]), &[n_2p64, n0]), n_2p64),
            "mod_zero" => (b.app(b.cnst(ops.mod_, &[]), &[n_2p64, n0]), n0),
            "pow_zero_zero" => (b.app(b.cnst(ops.pow, &[]), &[n0, n0]), n0),
            "gcd" => (b.app(b.cnst(ops.gcd, &[]), &[n_2p64, n_2p64_p1]), n_2p64),
            "land" => (b.app(b.cnst(ops.land, &[]), &[n_max, n_2p64]), n_max),
            "lor" => (b.app(b.cnst(ops.lor, &[]), &[n_2p64, n1]), n_2p64),
            "xor" => (b.app(b.cnst(ops.xor, &[]), &[n_2p64, n_2p64]), n1),
            "shl" => (b.app(b.cnst(ops.shift_left, &[]), &[n1, n64]), n0),
            "shr" => (b.app(b.cnst(ops.shift_right, &[]), &[n_2p64, n64]), n0),
            "beq" => (b.app(b.cnst(ops.beq, &[]), &[n_max, n_2p64]), true_c),
            "ble" => (b.app(b.cnst(ops.ble, &[]), &[n_2p64, n_max]), true_c),
            _ => unreachable!(),
        };

        let carrier = if is_bool { bool_c } else { nat_c };
        let thm_n = b.name(&[&format!("wrong_{op_tag}")]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[carrier, lhs, bad_rhs]),
            val: b.app(refl1, &[carrier, bad_rhs]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            &format!("wrong {op_tag} result"),
        );
    }
}

#[test]
fn m4_nat_dos_guard_huge_pow_and_shift_left_no_oom_or_panic() {
    let big_2p128 = BigUint::from(1u128) << 128;

    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (bool_n, _, _, _) = b.add_bool();
        let (nat_n, _, _, _) = b.add_nat();
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let n0 = b.nat_u64(0);
        let n1 = b.nat_u64(1);
        let n2 = b.nat_u64(2);
        let over_u32 = b.nat_u64(u32::MAX as u64 + 1);
        let huge = b.nat_big(&big_2p128);

        let add_eq = |name_s: &str, lhs: ExprId, rhs: ExprId| {
            let thm_n = b.name(&[name_s]);
            b.push_decl(Decl::Theorem {
                name: thm_n,
                level_params: Box::new([]),
                ty: b.app(eq1, &[nat_c, lhs, rhs]),
                val: b.app(refl1, &[nat_c, rhs]),
                all: Box::new([thm_n]),
            });
        };

        add_eq("pow_0_huge", b.app(b.cnst(ops.pow, &[]), &[n0, huge]), n0);
        add_eq("pow_1_huge", b.app(b.cnst(ops.pow, &[]), &[n1, huge]), n1);
        add_eq(
            "shl_0_huge",
            b.app(b.cnst(ops.shift_left, &[]), &[n0, huge]),
            n0,
        );

        let stuck_pow_u32 = b.app(b.cnst(ops.pow, &[]), &[n2, over_u32]);
        let stuck_pow_big = b.app(b.cnst(ops.pow, &[]), &[n2, huge]);
        let stuck_shl_u32 = b.app(b.cnst(ops.shift_left, &[]), &[n1, over_u32]);
        let stuck_shl_big = b.app(b.cnst(ops.shift_left, &[]), &[n1, huge]);
        add_eq("stuck_pow_u32_refl", stuck_pow_u32, stuck_pow_u32);
        add_eq("stuck_pow_big_refl", stuck_pow_big, stuck_pow_big);
        add_eq("stuck_shl_u32_refl", stuck_shl_u32, stuck_shl_u32);
        add_eq("stuck_shl_big_refl", stuck_shl_big, stuck_shl_big);

        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "DoS-guarded pow & shiftLeft valid cases",
        );
    }

    for is_pow in [true, false] {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (bool_n, _, _, _) = b.add_bool();
        let (nat_n, _, _, _) = b.add_nat();
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let n0 = b.nat_u64(0);
        let n2 = b.nat_u64(2);
        let huge = b.nat_big(&big_2p128);
        let lhs = if is_pow {
            b.app(b.cnst(ops.pow, &[]), &[n2, huge])
        } else {
            b.app(b.cnst(ops.shift_left, &[]), &[n2, huge])
        };
        let thm_n = b.name(&["badHuge"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, lhs, n0]),
            val: b.app(refl1, &[nat_c, n0]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            if is_pow {
                "huge pow != 0"
            } else {
                "huge shiftLeft != 0"
            },
        );
    }
}

#[test]
fn m4_nat_poisoned_pred_and_log2_not_native_shortcut() {
    let build = |use_pred: bool, expect_poisoned_val: bool| -> GlobalArena {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (nat_n, nat_zero, _, _) = b.add_nat();
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let zero_c = b.cnst(nat_zero, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let nat_unary_ty = b.pi(&[nat_c], nat_c);
        let pred_n = b.name(&["Nat", "pred"]);
        let log2_n = b.name(&["Nat", "log2"]);
        b.push_decl(Decl::Definition {
            name: pred_n,
            level_params: Box::new([]),
            ty: nat_unary_ty,
            val: b.lam(&[nat_c], zero_c),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([pred_n]),
        });
        b.push_decl(Decl::Definition {
            name: log2_n,
            level_params: Box::new([]),
            ty: nat_unary_ty,
            val: b.lam(&[nat_c], b.bvar(0)),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([log2_n]),
        });

        let (lhs, rhs) = if use_pred {
            let arg = b.nat_u64(5);
            let call = b.app(b.cnst(pred_n, &[]), &[arg]);
            let target = b.nat_u64(if expect_poisoned_val { 0 } else { 4 });
            (call, target)
        } else {
            let arg = b.nat_u64(8);
            let call = b.app(b.cnst(log2_n, &[]), &[arg]);
            let target = b.nat_u64(if expect_poisoned_val { 8 } else { 3 });
            (call, target)
        };

        let thm_n = b.name(&["checkNonNative"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, lhs, rhs]),
            val: b.app(refl1, &[nat_c, rhs]),
            all: Box::new([thm_n]),
        });
        b.finish()
    };

    assert_accepted_all_threads(
        &build(true, true),
        CheckPolicy::StrictArena,
        "Nat.pred 5 = 0",
    );
    assert_accepted_all_threads(
        &build(false, true),
        CheckPolicy::StrictArena,
        "Nat.log2 8 = 8",
    );
    assert_rejected_all_threads(
        &build(true, false),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "poisoned Nat.pred must not shortcut to 4",
    );
    assert_rejected_all_threads(
        &build(false, false),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "poisoned Nat.log2 must not shortcut to 3",
    );
}

#[test]
fn m4_nat_ndjson_bignat_and_arithmetic_roundtrip() {
    let ndjson_header = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"zero\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":1,\"str\":\"succ\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"il\":1,\"param\":5}\n",
        "{\"il\":2,\"succ\":0}\n",
        "{\"ie\":0,\"sort\":1}\n",
        "{\"ie\":1,\"sort\":2}\n",
        "{\"const\":{\"name\":1,\"us\":[]},\"ie\":2}\n",
        "{\"const\":{\"name\":2,\"us\":[]},\"ie\":3}\n",
        "{\"const\":{\"name\":3,\"us\":[]},\"ie\":4}\n",
        "{\"const\":{\"name\":4,\"us\":[1]},\"ie\":5}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":2,\"name\":5,\"type\":2},\"ie\":6}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":5,\"type\":2},\"ie\":7}\n",
        "{\"bvar\":0,\"ie\":8}\n",
        "{\"bvar\":1,\"ie\":9}\n",
        "{\"bvar\":2,\"ie\":10}\n",
        "{\"bvar\":3,\"ie\":11}\n",
        "{\"app\":{\"arg\":3,\"fn\":8},\"ie\":12}\n",
        "{\"app\":{\"arg\":8,\"fn\":10},\"ie\":13}\n",
        "{\"app\":{\"arg\":9,\"fn\":4},\"ie\":14}\n",
        "{\"app\":{\"arg\":14,\"fn\":11},\"ie\":15}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":15,\"name\":5,\"type\":13},\"ie\":16}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":16,\"name\":5,\"type\":2},\"ie\":17}\n",
        "{\"app\":{\"arg\":8,\"fn\":11},\"ie\":18}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":18,\"name\":5,\"type\":2},\"ie\":19}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":19,\"name\":5,\"type\":17},\"ie\":20}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":20,\"name\":5,\"type\":12},\"ie\":21}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":21,\"name\":5,\"type\":7},\"ie\":22}\n",
        "{\"ie\":23,\"lam\":{\"binderInfo\":\"default\",\"body\":9,\"name\":5,\"type\":17}}\n",
        "{\"ie\":24,\"lam\":{\"binderInfo\":\"default\",\"body\":23,\"name\":5,\"type\":12}}\n",
        "{\"ie\":25,\"lam\":{\"binderInfo\":\"default\",\"body\":24,\"name\":5,\"type\":7}}\n",
        "{\"app\":{\"arg\":11,\"fn\":5},\"ie\":26}\n",
        "{\"app\":{\"arg\":10,\"fn\":26},\"ie\":27}\n",
        "{\"app\":{\"arg\":9,\"fn\":27},\"ie\":28}\n",
        "{\"app\":{\"arg\":8,\"fn\":28},\"ie\":29}\n",
        "{\"app\":{\"arg\":8,\"fn\":9},\"ie\":30}\n",
        "{\"app\":{\"arg\":29,\"fn\":30},\"ie\":31}\n",
        "{\"ie\":32,\"lam\":{\"binderInfo\":\"default\",\"body\":31,\"name\":5,\"type\":2}}\n",
        "{\"ie\":33,\"lam\":{\"binderInfo\":\"default\",\"body\":32,\"name\":5,\"type\":17}}\n",
        "{\"ie\":34,\"lam\":{\"binderInfo\":\"default\",\"body\":33,\"name\":5,\"type\":12}}\n",
        "{\"ie\":35,\"lam\":{\"binderInfo\":\"default\",\"body\":34,\"name\":5,\"type\":7}}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":1,\"isUnsafe\":false,\"levelParams\":[],\"name\":2,\"numFields\":0,\"numParams\":0,\"type\":2},{\"cidx\":1,\"induct\":1,\"isUnsafe\":false,\"levelParams\":[],\"name\":3,\"numFields\":1,\"numParams\":0,\"type\":6}],\"recs\":[{\"all\":[1],\"isUnsafe\":false,\"k\":false,\"levelParams\":[5],\"name\":4,\"numIndices\":0,\"numMinors\":2,\"numMotives\":1,\"numParams\":0,\"rules\":[{\"ctor\":2,\"nfields\":0,\"rhs\":25},{\"ctor\":3,\"nfields\":1,\"rhs\":35}],\"type\":22}],\"types\":[{\"all\":[1],\"ctors\":[2,3],\"isRec\":true,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":1}]}}\n",
        "{\"in\":6,\"str\":{\"pre\":1,\"str\":\"add\"}}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":6,\"name\":5,\"type\":2},\"ie\":36}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":6,\"type\":36}}\n",
        "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"Eq\"}}\n",
        "{\"in\":8,\"str\":{\"pre\":7,\"str\":\"refl\"}}\n",
        "{\"in\":9,\"str\":{\"pre\":7,\"str\":\"rec\"}}\n",
        "{\"in\":10,\"str\":{\"pre\":0,\"str\":\"u1\"}}\n",
        "{\"il\":3,\"param\":10}\n",
        "{\"ie\":37,\"sort\":0}\n",
        "{\"ie\":38,\"sort\":3}\n",
        "{\"const\":{\"name\":7,\"us\":[1]},\"ie\":39}\n",
        "{\"const\":{\"name\":8,\"us\":[1]},\"ie\":40}\n",
        "{\"app\":{\"arg\":8,\"fn\":39},\"ie\":41}\n",
        "{\"app\":{\"arg\":8,\"fn\":41},\"ie\":42}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":37,\"name\":5,\"type\":9},\"ie\":43}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":43,\"name\":5,\"type\":8},\"ie\":44}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":44,\"name\":5,\"type\":0},\"ie\":45}\n",
        "{\"app\":{\"arg\":9,\"fn\":39},\"ie\":46}\n",
        "{\"app\":{\"arg\":8,\"fn\":46},\"ie\":47}\n",
        "{\"app\":{\"arg\":8,\"fn\":47},\"ie\":48}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":48,\"name\":5,\"type\":8},\"ie\":49}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":49,\"name\":5,\"type\":0},\"ie\":50}\n",
        "{\"app\":{\"arg\":10,\"fn\":39},\"ie\":51}\n",
        "{\"app\":{\"arg\":9,\"fn\":51},\"ie\":52}\n",
        "{\"app\":{\"arg\":8,\"fn\":52},\"ie\":53}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":38,\"name\":5,\"type\":53},\"ie\":54}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":54,\"name\":5,\"type\":9},\"ie\":55}\n",
        "{\"app\":{\"arg\":10,\"fn\":40},\"ie\":56}\n",
        "{\"app\":{\"arg\":9,\"fn\":56},\"ie\":57}\n",
        "{\"app\":{\"arg\":9,\"fn\":8},\"ie\":58}\n",
        "{\"app\":{\"arg\":57,\"fn\":58},\"ie\":59}\n",
        "{\"bvar\":4,\"ie\":60}\n",
        "{\"app\":{\"arg\":60,\"fn\":39},\"ie\":61}\n",
        "{\"app\":{\"arg\":11,\"fn\":61},\"ie\":62}\n",
        "{\"app\":{\"arg\":8,\"fn\":62},\"ie\":63}\n",
        "{\"app\":{\"arg\":9,\"fn\":11},\"ie\":64}\n",
        "{\"app\":{\"arg\":8,\"fn\":64},\"ie\":65}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":65,\"name\":5,\"type\":63},\"ie\":66}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":66,\"name\":5,\"type\":11},\"ie\":67}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":67,\"name\":5,\"type\":59},\"ie\":68}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":68,\"name\":5,\"type\":55},\"ie\":69}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":69,\"name\":5,\"type\":8},\"ie\":70}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":70,\"name\":5,\"type\":0},\"ie\":71}\n",
        "{\"ie\":72,\"lam\":{\"binderInfo\":\"default\",\"body\":8,\"name\":5,\"type\":59}}\n",
        "{\"ie\":73,\"lam\":{\"binderInfo\":\"default\",\"body\":72,\"name\":5,\"type\":55}}\n",
        "{\"ie\":74,\"lam\":{\"binderInfo\":\"default\",\"body\":73,\"name\":5,\"type\":8}}\n",
        "{\"ie\":75,\"lam\":{\"binderInfo\":\"default\",\"body\":74,\"name\":5,\"type\":0}}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":7,\"isUnsafe\":false,\"levelParams\":[5],\"name\":8,\"numFields\":0,\"numParams\":2,\"type\":50}],\"recs\":[{\"all\":[7],\"isUnsafe\":false,\"k\":true,\"levelParams\":[10,5],\"name\":9,\"numIndices\":1,\"numMinors\":1,\"numMotives\":1,\"numParams\":2,\"rules\":[{\"ctor\":8,\"nfields\":0,\"rhs\":75}],\"type\":71}],\"types\":[{\"all\":[7],\"ctors\":[8],\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[5],\"name\":7,\"numIndices\":1,\"numNested\":0,\"numParams\":2,\"type\":45}]}}\n",
        "{\"ie\":76,\"natVal\":\"18446744073709551615\"}\n",
        "{\"ie\":77,\"natVal\":\"1\"}\n",
        "{\"ie\":78,\"natVal\":\"18446744073709551616\"}\n",
        "{\"const\":{\"name\":6,\"us\":[]},\"ie\":79}\n",
        "{\"app\":{\"arg\":76,\"fn\":79},\"ie\":80}\n",
        "{\"app\":{\"arg\":77,\"fn\":80},\"ie\":81}\n",
        "{\"const\":{\"name\":7,\"us\":[2]},\"ie\":82}\n",
        "{\"const\":{\"name\":8,\"us\":[2]},\"ie\":83}\n",
        "{\"app\":{\"arg\":2,\"fn\":82},\"ie\":84}\n",
        "{\"app\":{\"arg\":81,\"fn\":84},\"ie\":85}\n",
        "{\"app\":{\"arg\":78,\"fn\":85},\"ie\":86}\n",
        "{\"app\":{\"arg\":2,\"fn\":83},\"ie\":87}\n",
        "{\"app\":{\"arg\":78,\"fn\":87},\"ie\":88}\n",
        "{\"in\":11,\"str\":{\"pre\":0,\"str\":\"bigAddOk\"}}\n",
    );

    let good_ndjson = format!(
        "{ndjson_header}{{\"thm\":{{\"all\":[11],\"levelParams\":[],\"name\":11,\"type\":86,\"value\":88}}}}\n"
    );
    let good_arena = parse_ndjson(good_ndjson.as_bytes()).expect("valid BigUint ndjson");
    assert_accepted_all_threads(
        &good_arena,
        CheckPolicy::StrictArena,
        "ndjson BigUint add ok",
    );

    let bad_ndjson = format!(
        "{ndjson_header}{{\"app\":{{\"arg\":76,\"fn\":85}},\"ie\":89}}\n{{\"app\":{{\"arg\":76,\"fn\":87}},\"ie\":90}}\n{{\"thm\":{{\"all\":[11],\"levelParams\":[],\"name\":11,\"type\":89,\"value\":90}}}}\n"
    );
    let bad_arena = parse_ndjson(bad_ndjson.as_bytes()).expect("valid bad BigUint ndjson");
    assert_rejected_all_threads(
        &bad_arena,
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "ndjson wrong BigUint add rejected",
    );
}

#[test]
fn m4_nat_unregistered_forward_ref_does_not_reduce() {
    let b = Builder::new();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (nat_n, _, _, _) = b.add_nat();
    let l1 = b.l_succ(LevelId::ZERO);
    let nat_c = b.cnst(nat_n, &[]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let add_n = b.name(&["Nat", "add"]);
    let lhs = b.app(b.cnst(add_n, &[]), &[b.nat_u64(2), b.nat_u64(3)]);
    let n5 = b.nat_u64(5);
    let thm_n = b.name(&["earlyAdd"]);
    b.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nat_c, lhs, n5]),
        val: b.app(refl1, &[nat_c, n5]),
        all: Box::new([thm_n]),
    });

    let bin_ty = b.pi(&[nat_c, nat_c], nat_c);
    b.push_decl(Decl::Axiom {
        name: add_n,
        level_params: Box::new([]),
        ty: bin_ty,
        is_unsafe: false,
    });

    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("UNKNOWN_CONST"),
        "forward Nat.add must reject across 1/2/4/8 threads",
    );
}

#[test]
fn m4_nat_rec_congruence_shortcut_and_step_reduction() {
    // Verify `Nat.rec` reduces accurately on small numbers and handles large `LitNat` congruence
    // without O(N) unrolling, while rejecting mismatched `Nat.rec` applications!
    let build = |wrong_rhs: bool| -> GlobalArena {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (nat_n, _, nat_succ, nat_rec) = b.add_nat();
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let succ_c = b.cnst(nat_succ, &[]);
        let rec1 = b.cnst(nat_rec, &[l1]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let b0 = b.bvar(0);

        let id_n = b.name(&["idNat"]);
        b.push_decl(Decl::Definition {
            name: id_n,
            level_params: Box::new([]),
            ty: b.pi(&[nat_c], nat_c),
            val: b.lam(&[nat_c], b0),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([id_n]),
        });

        let mot = b.lam(&[nat_c], nat_c);
        let step = b.lam(&[nat_c, nat_c], b.app(succ_c, &[b0]));
        let n0 = b.nat_u64(0);
        let n2 = b.nat_u64(2);
        let n_big = b.nat_u64(10_000_000);
        let id_n0 = b.app(b.cnst(id_n, &[]), &[n0]);

        // Small reduction: `Nat.rec mot 0 (fun _ ih => succ ih) 2 === 2`
        let rec_small = b.app(rec1, &[mot, n0, step, n2]);
        let t_small = b.name(&["recSmall"]);
        b.push_decl(Decl::Theorem {
            name: t_small,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, rec_small, n2]),
            val: b.app(refl1, &[nat_c, n2]),
            all: Box::new([t_small]),
        });

        // Large major positive congruence: `Nat.rec mot 0 step 10M === Nat.rec mot (idNat 0) step 10M`
        // (and negative fallback at `20 >= 16`, where `try_rec_shortcut` detects `0 != 1` and
        // falls back to `whnf_core` without O(10M) step blowup).
        let rec_big_a = b.app(
            rec1,
            &[mot, n0, step, if wrong_rhs { b.nat_u64(20) } else { n_big }],
        );
        let rec_big_b = if wrong_rhs {
            b.app(rec1, &[mot, b.nat_u64(1), step, b.nat_u64(20)])
        } else {
            b.app(rec1, &[mot, id_n0, step, n_big])
        };
        let t_big = b.name(&["recBig"]);
        b.push_decl(Decl::Theorem {
            name: t_big,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, rec_big_a, rec_big_b]),
            val: b.app(refl1, &[nat_c, rec_big_a]),
            all: Box::new([t_big]),
        });
        b.finish()
    };

    assert_accepted_all_threads(
        &build(false),
        CheckPolicy::StrictArena,
        "Nat.rec O(1) congruence",
    );
    assert_rejected_all_threads(
        &build(true),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "Nat.rec mismatched minor premise",
    );
}

// ============================================================================
// 4. Parallel Visibility & `CheckPolicy` Isolation Across 1 / 2 / 4 / 8 Threads
// ============================================================================

#[test]
fn m4_parallel_unsafe_invisible_to_safe_across_1_2_4_8_threads() {
    #[derive(Clone, Copy)]
    enum UnsafeKind {
        Axiom,
        Def,
        Opaque,
        Inductive,
    }

    for kind in [
        UnsafeKind::Axiom,
        UnsafeKind::Def,
        UnsafeKind::Opaque,
        UnsafeKind::Inductive,
    ] {
        let b = Builder::new();
        let false_n = b.add_false();
        let (_true_n, true_intro) = b.add_true();
        let false_c = b.cnst(false_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let prop = b.prop();

        let target_n = b.name(&["unsafeTarget"]);
        let target_val_c = match kind {
            UnsafeKind::Axiom => {
                b.push_decl(Decl::Axiom {
                    name: target_n,
                    level_params: Box::new([]),
                    ty: false_c,
                    is_unsafe: true,
                });
                b.cnst(target_n, &[])
            }
            UnsafeKind::Def => {
                b.push_decl(Decl::Definition {
                    name: target_n,
                    level_params: Box::new([]),
                    ty: false_c,
                    val: intro_c,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Unsafe,
                    all: Box::new([target_n]),
                });
                b.cnst(target_n, &[])
            }
            UnsafeKind::Opaque => {
                b.push_decl(Decl::Opaque {
                    name: target_n,
                    level_params: Box::new([]),
                    ty: false_c,
                    val: intro_c,
                    is_unsafe: true,
                    all: Box::new([target_n]),
                });
                b.cnst(target_n, &[])
            }
            UnsafeKind::Inductive => {
                let ctor_n = b.name(&["unsafeTarget", "mk"]);
                let ind_c = b.cnst(target_n, &[]);
                b.push_inductive_block(
                    vec![InductiveInfo {
                        name: target_n,
                        level_params: Box::new([]),
                        ty: prop,
                        num_params: 0,
                        num_indices: 0,
                        all: Box::new([target_n]),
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
                        indep_ind: target_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                        is_unsafe: true,
                    }],
                    vec![],
                );
                let thm_n = b.name(&["safeConsumer"]);
                b.push_decl(Decl::Theorem {
                    name: thm_n,
                    level_params: Box::new([]),
                    ty: ind_c,
                    val: b.cnst(ctor_n, &[]),
                    all: Box::new([thm_n]),
                });
                let arena = b.finish();
                assert_rejected_all_threads(
                    &arena,
                    CheckPolicy::StrictArena,
                    Some("UNSAFE_CTOR"),
                    "StrictArena rejects unsafe inductive ctor",
                );
                assert_rejected_all_threads(
                    &arena,
                    CheckPolicy::OleanLibrary,
                    Some("UNKNOWN_CONST"),
                    "OleanLibrary hides unsafe inductive from safe theorem",
                );
                continue;
            }
        };

        let safe_thm = b.name(&["safeConsumer"]);
        b.push_decl(Decl::Theorem {
            name: safe_thm,
            level_params: Box::new([]),
            ty: false_c,
            val: target_val_c,
            all: Box::new([safe_thm]),
        });
        let arena = b.finish();

        assert_rejected_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            None,
            "StrictArena rejects unsafe decl directly",
        );
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::OleanLibrary,
            Some("UNKNOWN_CONST"),
            "OleanLibrary hides unsafe decl from safe theorem",
        );
    }
}

#[test]
fn m4_parallel_olean_library_skips_unsafe_keeps_partial_opaque_and_counts_trust() {
    let build = |unfold_partial: bool| -> GlobalArena {
        let b = Builder::new();
        let false_n = b.add_false();
        let (_true_n, true_intro) = b.add_true();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (nat_n, nat_zero, _, _) = b.add_nat();

        let prop = b.prop();
        let nat_c = b.cnst(nat_n, &[]);
        let zero_c = b.cnst(nat_zero, &[]);
        let false_c = b.cnst(false_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        for path in [
            &["Lean", "trustCompiler"][..],
            &["Lean", "ofReduceBool"][..],
            &["Lean", "ofReduceNat"][..],
        ] {
            let ax = b.name(path);
            b.push_decl(Decl::Axiom {
                name: ax,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }

        let u_def = b.name(&["uDef"]);
        b.push_decl(Decl::Definition {
            name: u_def,
            level_params: Box::new([]),
            ty: false_c,
            val: intro_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Unsafe,
            all: Box::new([u_def]),
        });
        let u_ind = b.name(&["UInd"]);
        b.push_inductive_block(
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

        let p_def = b.name(&["partialNat"]);
        b.push_decl(Decl::Definition {
            name: p_def,
            level_params: Box::new([]),
            ty: nat_c,
            val: zero_c,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Partial,
            all: Box::new([p_def]),
        });
        let p_c = b.cnst(p_def, &[]);

        let ok_thm = b.name(&["pRefl"]);
        b.push_decl(Decl::Theorem {
            name: ok_thm,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, p_c, p_c]),
            val: b.app(refl1, &[nat_c, p_c]),
            all: Box::new([ok_thm]),
        });

        if unfold_partial {
            let bad_thm = b.name(&["unfoldPartial"]);
            b.push_decl(Decl::Theorem {
                name: bad_thm,
                level_params: Box::new([]),
                ty: b.app(eq1, &[nat_c, p_c, zero_c]),
                val: b.app(refl1, &[nat_c, zero_c]),
                all: Box::new([bad_thm]),
            });
        }
        b.finish()
    };

    let valid_arena = build(false);
    let mut baseline: Option<CheckStats> = None;
    for threads in THREAD_MATRIX {
        let (strict_out, _) = check_arena_with_config(
            &valid_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            !matches!(strict_out, KernelOutcome::Accepted),
            "StrictArena must not accept trust/unsafe/partial on {threads} threads"
        );

        let (olean_out, stats) = check_arena_with_config(
            &valid_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(olean_out, KernelOutcome::Accepted),
            "OleanLibrary must accept on {threads} threads, got {olean_out:?}"
        );
        assert_eq!(stats.trust_axioms, 3);
        assert_eq!(stats.unsafe_skipped, 2);
        assert_eq!(
            stats.safe_checked + stats.unsafe_skipped,
            valid_arena.decls.len()
        );
        if let Some(prev) = baseline {
            assert_eq!(stats.total_decls, prev.total_decls);
            assert_eq!(stats.safe_checked, prev.safe_checked);
            assert_eq!(stats.inductive_blocks, prev.inductive_blocks);
            assert_eq!(stats.unsafe_skipped, prev.unsafe_skipped);
            assert_eq!(stats.trust_axioms, prev.trust_axioms);
            assert_eq!(stats.dag_nodes, prev.dag_nodes);
            assert_eq!(stats.dag_edges, prev.dag_edges);
        } else {
            baseline = Some(stats);
        }
    }

    assert_rejected_all_threads(
        &build(true),
        CheckPolicy::OleanLibrary,
        Some("TYPE_MISMATCH"),
        "Partial def must remain opaque across 1/2/4/8 threads",
    );
}

#[test]
fn m4_parallel_forward_reference_cutoff_violation_1_2_4_8_threads() {
    for variant in ["thm_val", "def_ty", "ind_ctor"] {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let prop = b.prop();

        for i in 0..16 {
            let pad = b.name(&["PadBefore", &format!("a{i}")]);
            b.push_decl(Decl::Axiom {
                name: pad,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }

        let future_n = b.name(&["FutureConst"]);
        let future_c = b.cnst(future_n, &[]);
        match variant {
            "thm_val" => {
                let thm = b.name(&["earlyThm"]);
                b.push_decl(Decl::Theorem {
                    name: thm,
                    level_params: Box::new([]),
                    ty: false_c,
                    val: future_c,
                    all: Box::new([thm]),
                });
            }
            "def_ty" => {
                let def_n = b.name(&["earlyDef"]);
                b.push_decl(Decl::Definition {
                    name: def_n,
                    level_params: Box::new([]),
                    ty: future_c,
                    val: future_c,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([def_n]),
                });
            }
            "ind_ctor" => {
                let ind_n = b.name(&["EarlyInd"]);
                let mk_n = b.name(&["EarlyInd", "mk"]);
                let rec_n = b.name(&["EarlyInd", "rec"]);
                let ind_c = b.cnst(ind_n, &[]);
                let mk_c = b.cnst(mk_n, &[]);
                let b0 = b.bvar(0);
                let b1 = b.bvar(1);
                let b2 = b.bvar(2);
                let mk_ty = b.pi(&[future_c], ind_c);
                let mot = b.pi(&[ind_c], prop);
                let min = b.pi(&[future_c], b.app(b1, &[b.app(mk_c, &[b0])]));
                let rec_ty = b.pi(&[mot, min, ind_c], b.app(b2, &[b0]));
                let rhs = b.lam(&[mot, min, future_c], b.app(b1, &[b0]));
                b.push_inductive_block(
                    vec![InductiveInfo {
                        name: ind_n,
                        level_params: Box::new([]),
                        ty: prop,
                        num_params: 0,
                        num_indices: 0,
                        all: Box::new([ind_n]),
                        ctors: Box::new([mk_n]),
                        num_nested: 0,
                        is_rec: false,
                        is_unsafe: false,
                        is_reflexive: false,
                    }],
                    vec![ConstructorInfo {
                        name: mk_n,
                        level_params: Box::new([]),
                        ty: mk_ty,
                        indep_ind: ind_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                        is_unsafe: false,
                    }],
                    vec![RecursorInfo {
                        name: rec_n,
                        level_params: Box::new([]),
                        ty: rec_ty,
                        all: Box::new([ind_n]),
                        num_params: 0,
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
            }
            _ => unreachable!(),
        }

        for i in 0..16 {
            let pad = b.name(&["PadAfter", &format!("b{i}")]);
            b.push_decl(Decl::Axiom {
                name: pad,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }

        let late_ty = if variant == "def_ty" { prop } else { false_c };
        b.push_decl(Decl::Axiom {
            name: future_n,
            level_params: Box::new([]),
            ty: late_ty,
            is_unsafe: false,
        });

        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("UNKNOWN_CONST"),
            &format!("forward ref ({variant}) must reject across 1/2/4/8 threads"),
        );
    }
}

fn build_multi_branch_dag_arena() -> GlobalArena {
    let b = Builder::new();
    let _false_n = b.add_false();
    let (true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (_quot_n, quot_mk, quot_lift, _) = b.add_quot_suite(eq_n);
    let (bool_n, _, bool_true, _) = b.add_bool();
    let (nat_n, _, nat_succ, _) = b.add_nat();
    let ops = b.add_nat_14_ops(nat_n, bool_n);
    let (box_n, box_mk) = b.add_box_inductive();
    let true_c = b.cnst(true_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let ps_n = b.add_prop_structure(true_c, bool_c, eq_n);

    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let true_bool_c = b.cnst(bool_true, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let ps_c = b.cnst(ps_n, &[]);

    let big_2p64 = BigUint::from(1u128 << 64);
    let n_2p64 = b.nat_big(&big_2p64);
    for i in 0u64..24 {
        let d_n = b.name(&["B1", &format!("d{i}")]);
        let li = b.nat_u64(i);
        let sum = b.app(b.cnst(ops.add, &[]), &[n_2p64, li]);
        b.push_decl(Decl::Definition {
            name: d_n,
            level_params: Box::new([]),
            ty: nat_c,
            val: sum,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([d_n]),
        });
        let expected = b.nat_big(&(&big_2p64 + i));
        let t_n = b.name(&["B1", &format!("t{i}")]);
        b.push_decl(Decl::Theorem {
            name: t_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, b.cnst(d_n, &[]), expected]),
            val: b.app(refl1, &[nat_c, expected]),
            all: Box::new([t_n]),
        });
    }

    for i in 0u64..16 {
        let d_n = b.name(&["B2", &format!("box{i}")]);
        let boxed = b.app(b.cnst(box_mk, &[LevelId::ZERO]), &[nat_c, b.nat_u64(i)]);
        let box_nat = b.app(b.cnst(box_n, &[LevelId::ZERO]), &[nat_c]);
        b.push_decl(Decl::Definition {
            name: d_n,
            level_params: Box::new([]),
            ty: box_nat,
            val: boxed,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([d_n]),
        });
        let p = b.proj(box_n, 0, b.cnst(d_n, &[]));
        let sp = b.app(succ_c, &[p]);
        let exp = b.nat_u64(i + 1);
        let t_n = b.name(&["B2", &format!("t{i}")]);
        b.push_decl(Decl::Theorem {
            name: t_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, sp, exp]),
            val: b.app(refl1, &[nat_c, exp]),
            all: Box::new([t_n]),
        });
    }

    {
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let eq_nat = b.app(eq1, &[nat_c]);
        let id_nat = b.lam(&[nat_c], b0);
        let h_rel = b.app(eq1, &[nat_c, b1, b0]);
        let h_proof = b.lam(&[nat_c, nat_c, h_rel], b0);
        let qmk1 = b.cnst(quot_mk, &[l1]);
        let qlift11 = b.cnst(quot_lift, &[l1, l1]);
        for i in 0u64..12 {
            let li = b.nat_u64(i);
            let q = b.app(qmk1, &[nat_c, eq_nat, li]);
            let lifted = b.app(qlift11, &[nat_c, eq_nat, nat_c, id_nat, h_proof, q]);
            let t_n = b.name(&["B3", &format!("q{i}")]);
            b.push_decl(Decl::Theorem {
                name: t_n,
                level_params: Box::new([]),
                ty: b.app(eq1, &[nat_c, lifted, li]),
                val: b.app(refl1, &[nat_c, li]),
                all: Box::new([t_n]),
            });
        }
    }

    {
        let ps_mk_n = b.name(&["PropStructure", "mk"]);
        let rfl_true = b.app(refl1, &[bool_c, true_bool_c]);
        let ps_val = b.app(
            b.cnst(ps_mk_n, &[]),
            &[
                intro_c,
                true_bool_c,
                intro_c,
                true_bool_c,
                rfl_true,
                intro_c,
            ],
        );
        let d_n = b.name(&["B4", "psVal"]);
        b.push_decl(Decl::Definition {
            name: d_n,
            level_params: Box::new([]),
            ty: ps_c,
            val: ps_val,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d_n]),
        });
        for field in [0u32, 2u32] {
            let t_n = b.name(&["B4", &format!("proj{field}")]);
            b.push_decl(Decl::Theorem {
                name: t_n,
                level_params: Box::new([]),
                ty: true_c,
                val: b.proj(ps_n, field, b.cnst(d_n, &[])),
                all: Box::new([t_n]),
            });
        }
    }

    b.finish()
}

#[test]
fn m4_parallel_valid_multi_branch_dag_identical_check_stats_1_2_4_8() {
    let arena = build_multi_branch_dag_arena();

    let mut seq_stats: Option<CheckStats> = None;
    let mut par_stats: Option<CheckStats> = None;
    for threads in THREAD_MATRIX {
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
            "DAG must accept on {threads} threads, got {outcome:?}"
        );
        assert_eq!(stats.total_decls, arena.decls.len());
        assert_eq!(stats.safe_checked, arena.decls.len());
        assert_eq!(stats.unsafe_skipped, 0);
        assert_eq!(stats.trust_axioms, 0);
        assert_eq!(stats.inductive_blocks, 7);

        if let Some(prev) = seq_stats {
            assert_eq!(stats.total_decls, prev.total_decls);
            assert_eq!(stats.safe_checked, prev.safe_checked);
            assert_eq!(stats.inductive_blocks, prev.inductive_blocks);
            assert_eq!(stats.unsafe_skipped, prev.unsafe_skipped);
            assert_eq!(stats.trust_axioms, prev.trust_axioms);
        } else {
            seq_stats = Some(stats);
        }

        if threads > 1 {
            assert!(stats.dag_nodes > 0);
            assert!(stats.dag_edges > 0);
            assert!(stats.ideal_weighted_speedup > 1.0);
            if let Some(prev_par) = par_stats {
                assert_eq!(stats.dag_nodes, prev_par.dag_nodes);
                assert_eq!(stats.dag_edges, prev_par.dag_edges);
                assert_eq!(
                    stats.ideal_weighted_speedup.to_bits(),
                    prev_par.ideal_weighted_speedup.to_bits()
                );
            } else {
                par_stats = Some(stats);
            }
        }
    }

    let mut olean_prev: Option<CheckStats> = None;
    for threads in THREAD_MATRIX {
        let (outcome, stats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
            },
        );
        assert!(matches!(outcome, KernelOutcome::Accepted));
        if let Some(prev) = olean_prev {
            assert_eq!(stats.total_decls, prev.total_decls);
            assert_eq!(stats.safe_checked, prev.safe_checked);
            assert_eq!(stats.inductive_blocks, prev.inductive_blocks);
            assert_eq!(stats.unsafe_skipped, prev.unsafe_skipped);
            assert_eq!(stats.trust_axioms, prev.trust_axioms);
            assert_eq!(stats.dag_nodes, prev.dag_nodes);
            assert_eq!(stats.dag_edges, prev.dag_edges);
            assert_eq!(
                stats.ideal_weighted_speedup.to_bits(),
                prev.ideal_weighted_speedup.to_bits()
            );
        } else {
            olean_prev = Some(stats);
        }
    }
}

#[test]
fn m4_parallel_cache_isolation_zero_vs_nonzero_shard_limit_1_2_4_8() {
    let valid = build_multi_branch_dag_arena();
    for shard_limit in [0usize, 4096] {
        for threads in THREAD_MATRIX {
            let (out, stats) = check_arena_with_config(
                &valid,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    cache_shard_limit: shard_limit,
                },
            );
            assert!(matches!(out, KernelOutcome::Accepted));
            assert_eq!(stats.safe_checked, valid.decls.len());
            assert_eq!(stats.inductive_blocks, 7);
        }
    }

    let b = Builder::new();
    let (true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (nat_n, _, _, _) = b.add_nat();
    let (sub_n, sub_mk, sub_rec) = b.add_prop_sub(true_n);

    let nat_c = b.cnst(nat_n, &[]);
    let sub_c = b.cnst(sub_n, &[]);
    let tc = b.cnst(true_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let mk_intro = b.app(b.cnst(sub_mk, &[]), &[intro_c]);
    let ax_sub = b.name(&["axSub"]);
    b.push_decl(Decl::Axiom {
        name: ax_sub,
        level_params: Box::new([]),
        ty: sub_c,
        is_unsafe: false,
    });
    let ax_sub_c = b.cnst(ax_sub, &[]);

    let l1 = b.l_succ(LevelId::ZERO);
    let lit1 = b.nat_u64(1);
    let mot = b.lam(&[sub_c], nat_c);
    let minor = b.lam(&[tc], lit1);
    let extract_n = b.name(&["extract"]);
    b.push_decl(Decl::Definition {
        name: extract_n,
        level_params: Box::new([]),
        ty: b.pi(&[sub_c], nat_c),
        val: b.lam(
            &[sub_c],
            b.app(b.cnst(sub_rec, &[l1]), &[mot, minor, b.bvar(0)]),
        ),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([extract_n]),
    });

    let extract_c = b.cnst(extract_n, &[]);
    let term_b = b.app(extract_c, &[mk_intro]);
    let term_c = b.app(extract_c, &[ax_sub_c]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let t_ab = b.name(&["tAB"]);
    b.push_decl(Decl::Theorem {
        name: t_ab,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nat_c, lit1, term_b]),
        val: b.app(refl1, &[nat_c, lit1]),
        all: Box::new([t_ab]),
    });
    let t_bc = b.name(&["tBC"]);
    b.push_decl(Decl::Theorem {
        name: t_bc,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nat_c, term_b, term_c]),
        val: b.app(refl1, &[nat_c, term_b]),
        all: Box::new([t_bc]),
    });
    let t_ac_bad = b.name(&["tACBad"]);
    b.push_decl(Decl::Theorem {
        name: t_ac_bad,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nat_c, lit1, term_c]),
        val: b.app(refl1, &[nat_c, lit1]),
        all: Box::new([t_ac_bad]),
    });

    let bad = b.finish();
    for shard_limit in [0usize, 4096] {
        for threads in THREAD_MATRIX {
            let (out, _) = check_arena_with_config(
                &bad,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    cache_shard_limit: shard_limit,
                },
            );
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                "session cache must never transitively accept A=C (shard={shard_limit}, threads={threads}), got {out:?}"
            );
        }
    }
}

#[test]
fn m4_parallel_ndjson_bad_and_good_equivalence_1_2_4_8() {
    let mut ndjson = String::from("{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n");
    ndjson.push_str("{\"ie\":0,\"sort\":0}\n");
    for i in 1..=20u64 {
        ndjson.push_str(&format!(
            "{{\"in\":{i},\"str\":{{\"pre\":0,\"str\":\"ax{i}\"}}}}\n"
        ));
        ndjson.push_str(&format!(
            "{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":{i},\"type\":0}}}}\n"
        ));
    }
    for i in 21..=40u64 {
        let ax_id = i - 20;
        ndjson.push_str(&format!(
            "{{\"in\":{i},\"str\":{{\"pre\":0,\"str\":\"d{i}\"}}}}\n"
        ));
        ndjson.push_str(&format!(
            "{{\"const\":{{\"name\":{ax_id},\"us\":[]}},\"ie\":{i}}}\n"
        ));
        ndjson.push_str(&format!(
            "{{\"def\":{{\"all\":[{i}],\"hints\":{{\"regular\":1}},\"levelParams\":[],\"name\":{i},\"safety\":\"safe\",\"type\":0,\"value\":{i}}}}}\n"
        ));
    }

    let valid_arena = parse_ndjson(ndjson.as_bytes()).expect("valid ndjson DAG");
    let mut prev: Option<CheckStats> = None;
    for threads in THREAD_MATRIX {
        assert!(matches!(
            check_arena_parallel(&valid_arena, threads),
            KernelOutcome::Accepted
        ));
        let (out, stats) = check_arena_with_config(
            &valid_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
            },
        );
        assert!(matches!(out, KernelOutcome::Accepted));
        assert_eq!(stats.safe_checked, 40);
        if let Some(p) = prev {
            assert_eq!(stats.safe_checked, p.safe_checked);
            assert_eq!(stats.dag_nodes, p.dag_nodes);
            assert_eq!(stats.dag_edges, p.dag_edges);
        } else {
            prev = Some(stats);
        }
    }

    let dup_ndjson = format!(
        "{ndjson}{{\"in\":99,\"str\":{{\"pre\":0,\"str\":\"ax1\"}}}}\n{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":99,\"type\":0}}}}\n"
    );
    let dup_arena = parse_ndjson(dup_ndjson.as_bytes()).expect("valid ndjson dup");
    assert_rejected_all_threads(
        &dup_arena,
        CheckPolicy::StrictArena,
        Some("DUP_DECL"),
        "duplicate decl via ndjson across 1/2/4/8 threads",
    );
}

// ============================================================================
// 5. Inductive / K-like / Positivity / Metadata Forgery Defenses
// ============================================================================

#[test]
fn m4_k_like_index_strictness_and_non_k_guards() {
    let build = |mode: &str| -> GlobalArena {
        let b = Builder::new();
        let (bool_n, bool_false, bool_true, _) = b.add_bool();
        let (eq_n, eq_refl_n, eq_rec) = b.add_eq();
        let bool_c = b.cnst(bool_n, &[]);
        let false_c = b.cnst(bool_false, &[]);
        let true_c = b.cnst(bool_true, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let eq1 = b.cnst(eq_n, &[l1]);

        let h_good = b.name(&["hGood"]);
        let h_bad = b.name(&["hBad"]);
        b.push_decl(Decl::Axiom {
            name: h_good,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, true_c, true_c]),
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h_bad,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, true_c, false_c]),
            is_unsafe: false,
        });

        let rec_1_1 = b.cnst(eq_rec, &[l1, l1]);
        let b0 = b.bvar(0);
        let mot_good = b.lam(&[bool_c, b.app(eq1, &[bool_c, true_c, b0])], bool_c);
        let mot_bad_param = b.lam(&[bool_c, b.app(eq1, &[bool_c, false_c, b0])], bool_c);

        let rec_expr = match mode {
            "good" => b.app(
                rec_1_1,
                &[
                    bool_c,
                    true_c,
                    mot_good,
                    true_c,
                    true_c,
                    b.cnst(h_good, &[]),
                ],
            ),
            "bad_index" => b.app(
                rec_1_1,
                &[
                    bool_c,
                    true_c,
                    mot_good,
                    true_c,
                    false_c,
                    b.cnst(h_bad, &[]),
                ],
            ),
            "bad_param" => b.app(
                rec_1_1,
                &[
                    bool_c,
                    false_c,
                    mot_bad_param,
                    true_c,
                    true_c,
                    b.cnst(h_good, &[]),
                ],
            ),
            _ => unreachable!(),
        };

        let refl1 = b.cnst(eq_refl_n, &[l1]);
        let thm_n = b.name(&["kCheck"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, rec_expr, true_c]),
            val: b.app(refl1, &[bool_c, true_c]),
            all: Box::new([thm_n]),
        });
        b.finish()
    };

    assert_accepted_all_threads(
        &build("good"),
        CheckPolicy::StrictArena,
        "valid K-like reduction",
    );
    assert_rejected_all_threads(
        &build("bad_index"),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "K-like must reject index mismatch (true != false)",
    );
    assert_rejected_all_threads(
        &build("bad_param"),
        CheckPolicy::StrictArena,
        None,
        "K-like must reject param mismatch",
    );
}

#[test]
fn m4_inductive_forged_is_k_rejected() {
    // Forged `k = true` on 2-ctor `MyBool` (`rec-k-lie`) and on 1-field `PropSub` (`101_ruleKAcc` shape)
    {
        let b = Builder::new();
        let mb_n = b.name(&["MyBool"]);
        let mb_t = b.name(&["MyBool", "tt"]);
        let mb_f = b.name(&["MyBool", "ff"]);
        let mb_rec = b.name(&["MyBool", "rec"]);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let type0 = b.type0();
        let mb_c = b.cnst(mb_n, &[]);
        let tt_c = b.cnst(mb_t, &[]);
        let ff_c = b.cnst(mb_f, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b3 = b.bvar(3);

        let mot = b.pi(&[mb_c], sort_u);
        let m_t = b.app(b0, &[tt_c]);
        let m_f = b.app(b1, &[ff_c]);
        let rec_ty = b.pi(&[mot, m_t, m_f, mb_c], b.app(b3, &[b0]));
        let rhs_t = b.lam(&[mot, m_t, m_f], b1);
        let rhs_f = b.lam(&[mot, m_t, m_f], b0);

        b.push_inductive_block(
            vec![InductiveInfo {
                name: mb_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([mb_n]),
                ctors: Box::new([mb_t, mb_f]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: mb_t,
                    level_params: Box::new([]),
                    ty: mb_c,
                    indep_ind: mb_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: mb_f,
                    level_params: Box::new([]),
                    ty: mb_c,
                    indep_ind: mb_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: mb_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([mb_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: mb_t,
                        nfields: 0,
                        rhs: rhs_t,
                    },
                    RecursorRule {
                        ctor: mb_f,
                        nfields: 0,
                        rhs: rhs_f,
                    },
                ]),
                k: true, // FORGED!
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_BAD_RECURSOR"),
            "forged k=true on 2-ctor MyBool must reject",
        );
    }

    // Polymorphic `PUnit.{u} : Sort u` (level_is_zero(Param u) == false!) claiming `k = true`
    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let sort_u = b.sort(lu);
        let sort_v = b.sort(lv);
        let pu_n = b.name(&["PUnit"]);
        let pu_mk = b.name(&["PUnit", "unit"]);
        let pu_rec = b.name(&["PUnit", "rec"]);
        let pu_c = b.cnst(pu_n, &[lu]);
        let mk_c = b.cnst(pu_mk, &[lu]);
        let b0 = b.bvar(0);
        let b2 = b.bvar(2);
        let mot = b.pi(&[pu_c], sort_v);
        let min = b.app(b0, &[mk_c]);
        let rec_ty = b.pi(&[mot, min, pu_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, min], b0);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: pu_n,
                level_params: Box::new([u]),
                ty: sort_u,
                num_params: 0,
                num_indices: 0,
                all: Box::new([pu_n]),
                ctors: Box::new([pu_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pu_mk,
                level_params: Box::new([u]),
                ty: pu_c,
                indep_ind: pu_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: pu_rec,
                level_params: Box::new([v, u]),
                ty: rec_ty,
                all: Box::new([pu_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: pu_mk,
                    nfields: 0,
                    rhs,
                }]),
                k: true, // FORGED: PUnit.{u} is NOT strictly Prop!
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_BAD_RECURSOR"),
            "forged k=true on polymorphic PUnit.{u} must reject",
        );
    }

    // 1-field `PropSub : Prop | mk (h : True) : PropSub` claiming `k = true` (`101_ruleKAcc` shape)
    {
        let b = Builder::new();
        let (true_n, _) = b.add_true();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let prop = b.prop();
        let tc = b.cnst(true_n, &[]);
        let sub_n = b.name(&["PropSubK"]);
        let mk_n = b.name(&["PropSubK", "mk"]);
        let rec_n = b.name(&["PropSubK", "rec"]);
        let sc = b.cnst(sub_n, &[]);
        let mkc = b.cnst(mk_n, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[tc], sc);
        let mot_ty = b.pi(&[sc], sort_u);
        let minor_ty = b.pi(&[tc], b.app(b1, &[b.app(mkc, &[b0])]));
        let rec_ty = b.pi(&[mot_ty, minor_ty, sc], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot_ty, minor_ty, tc], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: sub_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([sub_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: sub_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([sub_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: mk_n,
                    nfields: 1,
                    rhs,
                }]),
                k: true, // FORGED: 1-field constructor forbids K-reduction!
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_BAD_RECURSOR"),
            "forged k=true on 1-field PropSub must reject",
        );
    }
}

#[test]
fn m4_inductive_forged_large_elim_rejected() {
    // `PolyBool.{u} : Sort u | tt | ff` (`Param(u)` can be 0!) claiming extra level param `[v, u]`
    let b = Builder::new();
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let sort_u = b.sort(lu);
    let sort_v = b.sort(lv);
    let mb_n = b.name(&["PolyBool"]);
    let mb_t = b.name(&["PolyBool", "tt"]);
    let mb_f = b.name(&["PolyBool", "ff"]);
    let mb_rec = b.name(&["PolyBool", "rec"]);
    let mb_c = b.cnst(mb_n, &[lu]);
    let tt_c = b.cnst(mb_t, &[lu]);
    let ff_c = b.cnst(mb_f, &[lu]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b3 = b.bvar(3);

    let mot = b.pi(&[mb_c], sort_v);
    let m_t = b.app(b0, &[tt_c]);
    let m_f = b.app(b1, &[ff_c]);
    let rec_ty = b.pi(&[mot, m_t, m_f, mb_c], b.app(b3, &[b0]));
    let rhs_t = b.lam(&[mot, m_t, m_f], b1);
    let rhs_f = b.lam(&[mot, m_t, m_f], b0);

    b.push_inductive_block(
        vec![InductiveInfo {
            name: mb_n,
            level_params: Box::new([u]),
            ty: sort_u,
            num_params: 0,
            num_indices: 0,
            all: Box::new([mb_n]),
            ctors: Box::new([mb_t, mb_f]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: mb_t,
                level_params: Box::new([u]),
                ty: mb_c,
                indep_ind: mb_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: mb_f,
                level_params: Box::new([u]),
                ty: mb_c,
                indep_ind: mb_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: mb_rec,
            level_params: Box::new([v, u]), // FORGED large elim!
            ty: rec_ty,
            all: Box::new([mb_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: mb_t,
                    nfields: 0,
                    rhs: rhs_t,
                },
                RecursorRule {
                    ctor: mb_f,
                    nfields: 0,
                    rhs: rhs_f,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );
    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("IND_BAD_RECURSOR"),
        "forged large_elim on Sort u 2-ctor inductive must reject",
    );
}

#[test]
fn m4_inductive_forged_nfields_ctor_fields_and_rule_proof_irrel_rejected() {
    // 1. Forged `rule.nfields = 0` on 1-field ctor
    {
        let b = Builder::new();
        let (true_n, _) = b.add_true();
        let tc = b.cnst(true_n, &[]);
        let s_n = b.name(&["Wrap"]);
        let s_mk = b.name(&["Wrap", "mk"]);
        let s_rec = b.name(&["Wrap", "rec"]);
        let s_c = b.cnst(s_n, &[]);
        let mk_c = b.cnst(s_mk, &[]);
        let prop = b.prop();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[tc], s_c);
        let mot = b.pi(&[s_c], prop);
        let min = b.pi(&[tc], b.app(b1, &[b.app(mk_c, &[b0])]));
        let rec_ty = b.pi(&[mot, min, s_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, min, tc], b.app(b1, &[b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: s_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([s_n]),
                ctors: Box::new([s_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: s_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: s_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: s_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([s_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: s_mk,
                    nfields: 0, // FORGED!
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_BAD_RECURSOR"),
            "forged rule.nfields=0 on 1-field ctor must reject",
        );
    }

    // 2. Forged `ConstructorInfo::num_fields = 0` (`ctor-num-fields`)
    {
        let b = Builder::new();
        let (bool_n, _, _, _) = b.add_bool();
        let bool_c = b.cnst(bool_n, &[]);
        let type0 = b.type0();
        let s_n = b.name(&["LieFields"]);
        let s_mk = b.name(&["LieFields", "mk"]);
        let s_rec = b.name(&["LieFields", "rec"]);
        let s_c = b.cnst(s_n, &[]);
        let b0 = b.bvar(0);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: s_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([s_n]),
                ctors: Box::new([s_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: s_mk,
                level_params: Box::new([]),
                ty: b.pi(&[bool_c], s_c),
                indep_ind: s_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0, // FORGED!
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: s_rec,
                level_params: Box::new([]),
                ty: b.pi(&[s_c], b0),
                all: Box::new([s_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            None,
            "forged ctor num_fields=0 must reject",
        );
    }

    // 3. Forged rule `rhs` trying to abuse Proof Irrelevance (`rec-rule-proof-irrel`):
    //    `J : Prop | j1 : J`, `J.rec`'s rule returns `j1` instead of `minor` (`b0`).
    {
        let b = Builder::new();
        let prop = b.prop();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let j_n = b.name(&["J"]);
        let j1_n = b.name(&["J", "j1"]);
        let j_rec = b.name(&["J", "rec"]);
        let j_c = b.cnst(j_n, &[]);
        let j1_c = b.cnst(j1_n, &[]);
        let b0 = b.bvar(0);
        let b2 = b.bvar(2);
        let mot = b.pi(&[j_c], sort_u);
        let min = b.app(b0, &[j1_c]);
        let rec_ty = b.pi(&[mot, min, j_c], b.app(b2, &[b0]));
        let forged_rhs = b.lam(&[mot, min], j1_c); // WRONG TERM (not minor `b0`)!
        b.push_inductive_block(
            vec![InductiveInfo {
                name: j_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([j_n]),
                ctors: Box::new([j1_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: j1_n,
                level_params: Box::new([]),
                ty: j_c,
                indep_ind: j_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: j_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([j_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: j1_n,
                    nfields: 0,
                    rhs: forged_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_BAD_RECURSOR"),
            "forged J.rec rule RHS must reject",
        );
    }
}

#[test]
fn m4_inductive_orphan_ctor_rec_and_forged_split_all() {
    // 1. Standalone Constructor outside inductive block -> ORPHAN_IND_DECL
    {
        let b = Builder::new();
        let prop = b.prop();
        let c_n = b.name(&["OrphanCtor"]);
        let ind_n = b.name(&["Ghost"]);
        b.push_decl(Decl::Constructor(ConstructorInfo {
            name: c_n,
            level_params: Box::new([]),
            ty: prop,
            indep_ind: ind_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }));
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("ORPHAN_IND_DECL"),
            "standalone constructor outside block",
        );
    }

    // 2. Standalone Recursor outside inductive block -> ORPHAN_IND_DECL
    {
        let b = Builder::new();
        let prop = b.prop();
        let r_n = b.name(&["OrphanRec"]);
        let ind_n = b.name(&["Ghost"]);
        b.push_decl(Decl::Recursor(RecursorInfo {
            name: r_n,
            level_params: Box::new([]),
            ty: prop,
            all: Box::new([ind_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        }));
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("ORPHAN_IND_DECL"),
            "standalone recursor outside block",
        );
    }

    // 3. Extra/orphan recursor inside inductive block (`bugs/orphan-rec`)
    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let prop = b.prop();
        let f_n = b.name(&["F"]);
        let f_rec = b.name(&["F", "rec"]);
        let rogue_rec = b.name(&["rogue"]);
        let fc = b.cnst(f_n, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let mot = b.pi(&[fc], sort_u);
        let rec_ty = b.pi(&[mot, fc], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: f_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([f_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![
                RecursorInfo {
                    name: f_rec,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([f_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 0,
                    rules: Box::new([]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: rogue_rec,
                    level_params: Box::new([]),
                    ty: fc,
                    all: Box::new([]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 0,
                    num_minors: 0,
                    rules: Box::new([]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            None,
            "extra orphan recursor inside inductive block",
        );
    }

    // 4. Forged `all: [False, Fake]` (`inductive-forged-all`)
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let prop = b.prop();
        let fake_n = b.name(&["Fake"]);
        let fake_mk = b.name(&["Fake", "mk"]);
        let fc = b.cnst(false_n, &[]);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: fake_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([false_n, fake_n]),
                ctors: Box::new([fake_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: fake_mk,
                level_params: Box::new([]),
                ty: fc,
                indep_ind: fake_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_FORGED_ALL"),
            "forged all=[False, Fake] must reject",
        );
    }
}

#[test]
fn m4_positivity_negative_occurrence_hidden_behind_reducible_def() {
    for hints in [ReducibilityHints::Abbrev, ReducibilityHints::Regular(1)] {
        let b = Builder::new();
        let type0 = b.type0();
        let b1 = b.bvar(1);
        let ct_n = b.name(&["constType"]);
        b.push_decl(Decl::Definition {
            name: ct_n,
            level_params: Box::new([]),
            ty: b.pi(&[type0, type0], type0),
            val: b.lam(&[type0, type0], b1),
            hints,
            safety: DefinitionSafety::Safe,
            all: Box::new([ct_n]),
        });

        let a_n = b.name(&["aType"]);
        b.push_decl(Decl::Axiom {
            name: a_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });

        let bad_n = b.name(&["Bad"]);
        let bad_mk = b.name(&["Bad", "mk"]);
        let bad_rec = b.name(&["Bad", "rec"]);
        let bad_c = b.cnst(bad_n, &[]);
        let dom = b.app(b.cnst(ct_n, &[]), &[b.cnst(a_n, &[]), bad_c]);
        let arg_ty = b.pi(&[dom], bad_c);
        let mk_ty = b.pi(&[arg_ty], bad_c);

        b.push_inductive_block(
            vec![InductiveInfo {
                name: bad_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bad_n]),
                ctors: Box::new([bad_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: bad_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: bad_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: bad_rec,
                level_params: Box::new([]),
                ty: b.prop(),
                all: Box::new([bad_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_NEGATIVE_OCC"),
            "negative occurrence hidden behind reducible def",
        );
    }

    let ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"constType\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"y\"}}\n",
        "{\"il\":1,\"succ\":0}\n",
        "{\"ie\":0,\"sort\":1}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":3,\"type\":0},\"ie\":1}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":2,\"type\":0},\"ie\":2}\n",
        "{\"bvar\":1,\"ie\":3}\n",
        "{\"ie\":4,\"lam\":{\"binderInfo\":\"default\",\"body\":3,\"name\":3,\"type\":0}}\n",
        "{\"ie\":5,\"lam\":{\"binderInfo\":\"default\",\"body\":4,\"name\":2,\"type\":0}}\n",
        "{\"def\":{\"all\":[1],\"hints\":\"abbrev\",\"levelParams\":[],\"name\":1,\"safety\":\"safe\",\"type\":2,\"value\":5}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"aType\"}}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":4,\"type\":0}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"Bad\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":5,\"str\":\"mk\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":5,\"str\":\"rec\"}}\n",
        "{\"const\":{\"name\":1,\"us\":[]},\"ie\":6}\n",
        "{\"const\":{\"name\":4,\"us\":[]},\"ie\":7}\n",
        "{\"app\":{\"arg\":7,\"fn\":6},\"ie\":8}\n",
        "{\"const\":{\"name\":5,\"us\":[]},\"ie\":9}\n",
        "{\"app\":{\"arg\":9,\"fn\":8},\"ie\":10}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":9,\"name\":2,\"type\":10},\"ie\":11}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":9,\"name\":2,\"type\":11},\"ie\":12}\n",
        "{\"ie\":13,\"sort\":0}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":5,\"isUnsafe\":false,\"levelParams\":[],\"name\":6,\"numFields\":1,\"numParams\":0,\"type\":12}],\"recs\":[{\"all\":[5],\"isUnsafe\":false,\"k\":false,\"levelParams\":[],\"name\":7,\"numIndices\":0,\"numMinors\":0,\"numMotives\":0,\"numParams\":0,\"rules\":[],\"type\":13}],\"types\":[{\"all\":[5],\"ctors\":[6],\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":5,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":0}]}}\n",
    );
    let parsed = parse_ndjson(ndjson.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &parsed,
        CheckPolicy::StrictArena,
        Some("IND_NEGATIVE_OCC"),
        "ndjson 057_indNegReducible must reject",
    );
}

#[test]
fn m4_header_duplicate_level_params_rejected() {
    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let f = b.name(&["dupDef"]);
        let prop = b.prop();
        b.push_decl(Decl::Definition {
            name: f,
            level_params: Box::new([u, u]),
            ty: prop,
            val: prop,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([f]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("DUP_LEVEL_PARAM"),
            "dup level param in Definition",
        );
    }

    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let ind = b.name(&["DupInd"]);
        let prop = b.prop();
        b.push_inductive_block(
            vec![InductiveInfo {
                name: ind,
                level_params: Box::new([u, u]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ind]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_BAD_LEVEL_PARAM"),
            "dup level param in Inductive",
        );
    }

    let ndjson_dup = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"tut06_bad01\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"il\":1,\"param\":2}\n",
        "{\"il\":2,\"succ\":0}\n",
        "{\"ie\":0,\"sort\":2}\n",
        "{\"ie\":1,\"sort\":0}\n",
        "{\"def\":{\"all\":[1],\"hints\":\"opaque\",\"levelParams\":[2,2],\"name\":1,\"safety\":\"safe\",\"type\":0,\"value\":1}}\n",
    );
    let parsed = parse_ndjson(ndjson_dup.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &parsed,
        CheckPolicy::StrictArena,
        Some("DUP_LEVEL_PARAM"),
        "ndjson dup level param",
    );
}

#[test]
fn m4_header_loose_bvar_in_value_type_and_inductive_rejected() {
    for target in [
        "def_val",
        "def_ty",
        "thm_val",
        "thm_ty",
        "ax_ty",
        "ind_ty",
        "nested_lam",
    ] {
        let b = Builder::new();
        let prop = b.prop();
        let type0 = b.type0();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let n = b.name(&["looseTarget"]);
        match target {
            "def_val" => b.push_decl(Decl::Definition {
                name: n,
                level_params: Box::new([]),
                ty: type0,
                val: b0,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([n]),
            }),
            "def_ty" => b.push_decl(Decl::Definition {
                name: n,
                level_params: Box::new([]),
                ty: b0,
                val: prop,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([n]),
            }),
            "thm_val" => {
                let (true_n, _) = b.add_true();
                let tc = b.cnst(true_n, &[]);
                b.push_decl(Decl::Theorem {
                    name: n,
                    level_params: Box::new([]),
                    ty: tc,
                    val: b0,
                    all: Box::new([n]),
                });
            }
            "thm_ty" => {
                let (_, true_intro) = b.add_true();
                b.push_decl(Decl::Theorem {
                    name: n,
                    level_params: Box::new([]),
                    ty: b0,
                    val: b.cnst(true_intro, &[]),
                    all: Box::new([n]),
                });
            }
            "ax_ty" => b.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: b0,
                is_unsafe: false,
            }),
            "ind_ty" => b.push_inductive_block(
                vec![InductiveInfo {
                    name: n,
                    level_params: Box::new([]),
                    ty: b0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([n]),
                    ctors: Box::new([]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![],
                vec![],
            ),
            "nested_lam" => {
                let lam_loose = b.lam(&[prop], b1);
                b.push_decl(Decl::Definition {
                    name: n,
                    level_params: Box::new([]),
                    ty: b.pi(&[prop], type0),
                    val: lam_loose,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([n]),
                });
            }
            _ => unreachable!(),
        }
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("LOOSE_BVAR"),
            &format!("loose BVar in {target} must reject"),
        );
    }
}

#[derive(Clone, Copy)]
enum AnnMode {
    PoisonedOut,
    PoisonedOpt,
    GenuineOut,
    GenuineOpt,
}

fn build_type_annotation_arena(mode: AnnMode) -> GlobalArena {
    let b = Builder::new();
    let false_n = b.add_false();
    let (true_n, true_intro) = b.add_true();
    let false_c = b.cnst(false_n, &[]);
    let true_c = b.cnst(true_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let prop = b.prop();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);

    let (wrapped_field, stripped_field) = match mode {
        AnnMode::PoisonedOut | AnnMode::GenuineOut => {
            let out_n = b.name(&["outParam"]);
            let out_ty = b.pi(&[sort_u], sort_u);
            let out_val = match mode {
                AnnMode::PoisonedOut => b.lam(&[sort_u], b.pi(&[true_c], b1)),
                AnnMode::GenuineOut => b.lam(&[sort_u], b0),
                AnnMode::PoisonedOpt | AnnMode::GenuineOpt => unreachable!(),
            };
            b.push_decl(Decl::Definition {
                name: out_n,
                level_params: Box::new([u]),
                ty: out_ty,
                val: out_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([out_n]),
            });
            (b.app(b.cnst(out_n, &[LevelId::ZERO]), &[false_c]), false_c)
        }
        AnnMode::PoisonedOpt | AnnMode::GenuineOpt => {
            let opt_n = b.name(&["optParam"]);
            let opt_ty = b.pi(&[sort_u, b0], sort_u);
            let opt_val = match mode {
                AnnMode::PoisonedOpt => b.lam(&[sort_u, b0], b.pi(&[true_c], b2)),
                AnnMode::GenuineOpt => b.lam(&[sort_u, b0], b1),
                AnnMode::PoisonedOut | AnnMode::GenuineOut => unreachable!(),
            };
            b.push_decl(Decl::Definition {
                name: opt_n,
                level_params: Box::new([u]),
                ty: opt_ty,
                val: opt_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([opt_n]),
            });
            (
                b.app(b.cnst(opt_n, &[LevelId::ZERO]), &[true_c, intro_c]),
                true_c,
            )
        }
    };

    let g_n = b.name(&["AnnInd"]);
    let g_mk = b.name(&["AnnInd", "mk"]);
    let g_rec = b.name(&["AnnInd", "rec"]);
    let g_c = b.cnst(g_n, &[]);
    let g_mk_c = b.cnst(g_mk, &[]);

    let mk_ty = b.pi(&[wrapped_field], g_c);
    let mot = b.pi(&[g_c], sort_u);
    let min = b.pi(&[stripped_field], b.app(b1, &[b.app(g_mk_c, &[b0])]));
    let rec_ty = b.pi(&[mot, min, g_c], b.app(b2, &[b0]));
    let rhs = b.lam(&[mot, min, stripped_field], b.app(b1, &[b0]));

    b.push_inductive_block(
        vec![InductiveInfo {
            name: g_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([g_n]),
            ctors: Box::new([g_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: g_mk,
            level_params: Box::new([]),
            ty: mk_ty,
            indep_ind: g_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: g_rec,
            level_params: Box::new([u]),
            ty: rec_ty,
            all: Box::new([g_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: g_mk,
                nfields: 1,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    b.finish()
}

#[test]
fn m4_poisoned_out_param_rejected() {
    assert_rejected_all_threads(
        &build_type_annotation_arena(AnnMode::PoisonedOut),
        CheckPolicy::StrictArena,
        Some("IND_BAD_RECURSOR"),
        "poisoned outParam must NOT strip into False",
    );
}

#[test]
fn m4_poisoned_opt_param_rejected() {
    assert_rejected_all_threads(
        &build_type_annotation_arena(AnnMode::PoisonedOpt),
        CheckPolicy::StrictArena,
        Some("IND_BAD_RECURSOR"),
        "poisoned optParam must NOT strip into True",
    );
}

#[test]
fn m4_genuine_out_and_opt_param_accepted() {
    assert_accepted_all_threads(
        &build_type_annotation_arena(AnnMode::GenuineOut),
        CheckPolicy::StrictArena,
        "genuine identity outParam accepted",
    );
    assert_accepted_all_threads(
        &build_type_annotation_arena(AnnMode::GenuineOpt),
        CheckPolicy::StrictArena,
        "genuine identity optParam accepted",
    );
}

// ============================================================================
// Issue #266: LitNat/LitStr zero-axiom False exploits, Eq.refl forgery,
// check_level_allowed OOB panic, is_prop Sort universe check, & quot level DAG
// ============================================================================

#[test]
fn m4_issue266_lit_nat_zero_axiom_false_and_forged_nat_rejected() {
    // 1. PoC: `inductive False : Prop; def Nat : Prop := False; theorem boom : False := 0`
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let prop = b.prop();
        let false_c = b.cnst(false_n, &[]);
        let nat_n = b.name(&["Nat"]);
        let boom_n = b.name(&["boom"]);
        let lit0 = b.nat_u64(0);
        b.push_decl(Decl::Definition {
            name: nat_n,
            level_params: Box::new([]),
            ty: prop,
            val: false_c,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_n]),
        });
        b.push_decl(Decl::Theorem {
            name: boom_n,
            level_params: Box::new([]),
            ty: false_c,
            val: lit0,
            all: Box::new([boom_n]),
        });
        let arena = b.finish();
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            Some("INVALID_NAT_DECL"),
            "def Nat : Prop := False; theorem boom : False := 0 must reject",
        );
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::OleanLibrary,
            Some("INVALID_NAT_DECL"),
            "def Nat : Prop := False; theorem boom : False := 0 must reject in OleanLibrary",
        );
    }

    // 2. Universe-polymorphic axiom `axiom Nat.{u} : Sort u` must reject LitNat (prevents malformed Const(Nat, [])).
    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let nat_n = b.name(&["Nat"]);
        let bad_n = b.name(&["bad_nat"]);
        let nat_0 = b.cnst(nat_n, &[LevelId::ZERO]);
        let lit0 = b.nat_u64(0);
        b.push_decl(Decl::Axiom {
            name: nat_n,
            level_params: Box::new([u]),
            ty: sort_u,
            is_unsafe: false,
        });
        b.push_decl(Decl::Definition {
            name: bad_n,
            level_params: Box::new([]),
            ty: nat_0,
            val: lit0,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([bad_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_NAT_DECL"),
            "axiom Nat.{u} : Sort u with LitNat must reject",
        );
    }

    // 3. Empty `inductive Nat : Type 0` (0 ctors) allows zero-axiom `Nat.rec (fun _ => False) 0 : False`!
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let type0 = b.type0();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let nat_n = b.name(&["Nat"]);
        let nat_rec = b.name(&["Nat", "rec"]);
        let nat_c = b.cnst(nat_n, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let mot = b.pi(&[nat_c], sort_u);
        let rec_ty = b.pi(&[mot, nat_c], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: nat_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nat_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: nat_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([nat_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        let boom_n = b.name(&["boom"]);
        let rec0 = b.cnst(nat_rec, &[LevelId::ZERO]);
        let mot_false = b.lam(&[nat_c], false_c);
        let lit0 = b.nat_u64(0);
        let proof = b.app(rec0, &[mot_false, lit0]);
        b.push_decl(Decl::Theorem {
            name: boom_n,
            level_params: Box::new([]),
            ty: false_c,
            val: proof,
            all: Box::new([boom_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_NAT_DECL"),
            "empty inductive Nat : Type 0 with LitNat must reject",
        );
    }
}

#[test]
fn m4_issue266_lit_str_zero_axiom_false_forged_and_canonical_string() {
    // 1. PoC: `inductive False : Prop; def String : Prop := False; theorem boom : False := ""`
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let prop = b.prop();
        let false_c = b.cnst(false_n, &[]);
        let str_n = b.name(&["String"]);
        let boom_n = b.name(&["boom"]);
        let lit_empty = b.0.borrow_mut().intern_str("");
        b.push_decl(Decl::Definition {
            name: str_n,
            level_params: Box::new([]),
            ty: prop,
            val: false_c,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([str_n]),
        });
        b.push_decl(Decl::Theorem {
            name: boom_n,
            level_params: Box::new([]),
            ty: false_c,
            val: lit_empty,
            all: Box::new([boom_n]),
        });
        let arena = b.finish();
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            Some("INVALID_STRING_DECL"),
            "def String : Prop := False; theorem boom : False := \"\" must reject",
        );
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::OleanLibrary,
            Some("INVALID_STRING_DECL"),
            "def String : Prop := False; theorem boom : False := \"\" must reject in OleanLibrary",
        );
    }

    // 2. Forged `inductive String : Type 0 | mk (e : Empty) : String` proves False via `String.rec` + `""`.
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let type0 = b.type0();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let empty_n = b.name(&["Empty"]);
        let empty_rec = b.name(&["Empty", "rec"]);
        let empty_c = b.cnst(empty_n, &[]);
        let empty_mot = b.pi(&[empty_c], sort_u);
        let empty_rec_ty = b.pi(&[empty_mot, empty_c], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: empty_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([empty_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: empty_rec,
                level_params: Box::new([u]),
                ty: empty_rec_ty,
                all: Box::new([empty_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );

        let str_n = b.name(&["String"]);
        let str_mk = b.name(&["String", "mk"]);
        let str_rec = b.name(&["String", "rec"]);
        let str_c = b.cnst(str_n, &[]);
        let str_mk_c = b.cnst(str_mk, &[]);
        let mk_ty = b.pi(&[empty_c], str_c);
        let mot = b.pi(&[str_c], sort_u);
        let minor = b.pi(&[empty_c], b.app(b1, &[b.app(str_mk_c, &[b0])]));
        let rec_ty = b.pi(&[mot, minor, str_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, minor, empty_c], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: str_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([str_n]),
                ctors: Box::new([str_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: str_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: str_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: str_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([str_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: str_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let boom_n = b.name(&["boom"]);
        let str_rec0 = b.cnst(str_rec, &[LevelId::ZERO]);
        let empty_rec0 = b.cnst(empty_rec, &[LevelId::ZERO]);
        let mot_str = b.lam(&[str_c], false_c);
        let mot_empty = b.lam(&[empty_c], false_c);
        let elim_empty = b.lam(&[empty_c], b.app(empty_rec0, &[mot_empty, b0]));
        let lit_empty = b.0.borrow_mut().intern_str("");
        let proof = b.app(str_rec0, &[mot_str, elim_empty, lit_empty]);
        b.push_decl(Decl::Theorem {
            name: boom_n,
            level_params: Box::new([]),
            ty: false_c,
            val: proof,
            all: Box::new([boom_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_STRING_DECL"),
            "forged String.mk : Empty -> String with LitStr must reject",
        );
    }

    // 3. Positive: canonical Lean 4.36 `String` (`String.ofByteArray : (b : ByteArray) -> ByteArray.IsValidUTF8 b -> String`)
    //    must be accepted across 1/2/4/8 threads.
    {
        let b = Builder::new();
        let type0 = b.type0();
        let prop = b.prop();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);

        let ba_n = b.name(&["ByteArray"]);
        let valid_n = b.name(&["ByteArray", "IsValidUTF8"]);
        let ba_c = b.cnst(ba_n, &[]);
        let valid_c = b.cnst(valid_n, &[]);
        b.push_decl(Decl::Axiom {
            name: ba_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: valid_n,
            level_params: Box::new([]),
            ty: b.pi(&[ba_c], prop),
            is_unsafe: false,
        });

        let str_n = b.name(&["String"]);
        let ctor_n = b.name(&["String", "ofByteArray"]);
        let rec_n = b.name(&["String", "rec"]);
        let str_c = b.cnst(str_n, &[]);
        let ctor_c = b.cnst(ctor_n, &[]);
        let valid_b0 = b.app(valid_c, &[b0]);
        let ctor_ty = b.pi(&[ba_c, valid_b0], str_c);
        let mot = b.pi(&[str_c], sort_u);
        let minor_ret = b.app(b2, &[b.app(ctor_c, &[b1, b0])]);
        let minor = b.pi(&[ba_c, valid_b0], minor_ret);
        let rec_ty = b.pi(&[mot, minor, str_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, minor, ba_c, valid_b0], b.app(b2, &[b1, b0]));
        let _ = b3;
        b.push_inductive_block(
            vec![InductiveInfo {
                name: str_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([str_n]),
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
                indep_ind: str_n,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([str_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ctor_n,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let ok_n = b.name(&["greeting"]);
        let lit_hi = b.0.borrow_mut().intern_str("hello-λ");
        b.push_decl(Decl::Definition {
            name: ok_n,
            level_params: Box::new([]),
            ty: str_c,
            val: lit_hi,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([ok_n]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "canonical Lean 4.36 String.ofByteArray inductive with LitStr accepted",
        );
    }
}

#[test]
fn m4_issue266_forged_eq_bad_ctor_rejected_before_quot() {
    // Attack: register a type-correct inductive `Eq.{u} (α : Sort u) (a : α) : α → Prop`
    // whose constructor is `Eq.bad : (b : α) → Eq α a b` (making every two values equal!),
    // or a same-named `Eq.refl : (b : α) → Eq α a b` (1 extra field), followed by `Quot` + `Quot.lift`.
    for ctor_seg in ["bad", "refl"] {
        let b = Builder::new();
        let eq_n = b.name(&["Eq"]);
        let ctor_n = b.name(&["Eq", ctor_seg]);
        let rec_n = b.name(&["Eq", "rec"]);
        let u = b.name(&["u"]);
        let u1 = b.name(&["u_1"]);
        let lu = b.l_param(u);
        let lu1 = b.l_param(u1);
        let sort_u = b.sort(lu);
        let sort_u1 = b.sort(lu1);
        let prop = b.prop();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let eq_u = b.cnst(eq_n, &[lu]);
        let ctor_u = b.cnst(ctor_n, &[lu]);

        // `Eq.{u} : ∀ (α : Sort u) (a : #0) (b : #1), Prop`
        let eq_ty = b.pi(&[sort_u, b0, b1], prop);
        // Forged constructor: `∀ (α : Sort u) (a : #0) (b : #1), Eq.{u} #2 #1 #0` (num_params=2, num_fields=1)
        let ctor_ret = b.app(eq_u, &[b2, b1, b0]);
        let ctor_ty = b.pi(&[sort_u, b0, b1], ctor_ret);

        // Legitimate recursor matching the forged `Eq` (`k = false` since 1 field, `can_elim_to_type = true` since bare index `b`)
        let eq_in_mot = b.app(eq_u, &[b2, b1, b0]);
        let mot_ty = b.pi(&[b1, eq_in_mot], sort_u1);
        let ctor_in_minor = b.app(ctor_u, &[b3, b2, b0]);
        let minor_ret = b.app(b1, &[b0, ctor_in_minor]);
        let minor_ty = b.pi(&[b2], minor_ret);
        let eq_major = b.app(eq_u, &[b4, b3, b0]);
        let rec_ret = b.app(b3, &[b1, b0]);
        let rec_ty = b.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], rec_ret);
        let rhs = b.lam(&[sort_u, b0, mot_ty, minor_ty, b3], b.app(b1, &[b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: eq_n,
                level_params: Box::new([u]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([eq_n]),
                ctors: Box::new([ctor_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ctor_n,
                level_params: Box::new([u]),
                ty: ctor_ty,
                indep_ind: eq_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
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
                    ctor: ctor_n,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        b.add_quot_suite(eq_n);

        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("QUOT_BAD_EQ_PREREQ"),
            &format!("forged Eq.{ctor_seg} : (b : α) -> Eq α a b must be rejected"),
        );
    }
}

#[test]
fn m4_issue266_oob_level_id_and_is_prop_sort_universe_check() {
    use fast_lean_kernel::kernel::{infer, KernelEnv, TcState};
    use fast_lean_kernel::types::{ExprHot, ExprTag};

    let mut arena = GlobalArena::new();
    let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(u));
    let sort_u = arena.intern_sort(lu);
    let md_sort_u = arena.intern_mdata(sort_u);

    // Push a raw Sort pointing to an out-of-bounds LevelId(999_999) and a Max node with an OOB child.
    let oob_lvl = LevelId(999_999);
    let sort_oob = ExprId(arena.expr_hot.len() as u32);
    arena.expr_hot.push(ExprHot {
        tag: ExprTag::Sort,
        flags: 0,
        loose_bvar_range: 0,
        a: oob_lvl.0,
        b: 0,
        c: 0,
    });
    let nested_oob_lvl = LevelId(arena.levels.len() as u32);
    arena.levels.push(LevelNode::Max(LevelId::ZERO, oob_lvl));
    arena.level_has_param.push(false);
    let sort_nested_oob = ExprId(arena.expr_hot.len() as u32);
    arena.expr_hot.push(ExprHot {
        tag: ExprTag::Sort,
        flags: 0,
        loose_bvar_range: 0,
        a: nested_oob_lvl.0,
        b: 0,
        c: 0,
    });

    let env = KernelEnv::new(&arena);
    let mut tc = TcState::new(&arena);

    // 1. Direct `check_level_allowed` on OOB root and OOB child returns Err("INVALID_LEVEL"), never panics.
    let err_root = infer::check_level_allowed(&tc.pool.levels, oob_lvl, &[])
        .expect_err("OOB root LevelId must fail");
    assert_eq!(err_root.code, "INVALID_LEVEL");

    let err_child = infer::check_level_allowed(&tc.pool.levels, nested_oob_lvl, &[])
        .expect_err("OOB child LevelId must fail");
    assert_eq!(err_child.code, "INVALID_LEVEL");

    // 2. `infer_type` and `is_prop` on Sort(OOB) both return Err("INVALID_LEVEL") cleanly.
    assert_eq!(
        infer::infer_type(&env, &mut tc, sort_oob).unwrap_err().code,
        "INVALID_LEVEL"
    );
    assert_eq!(
        infer::infer_type(&env, &mut tc, sort_nested_oob).unwrap_err().code,
        "INVALID_LEVEL"
    );
    assert_eq!(
        infer::is_prop(&env, &mut tc, sort_oob).unwrap_err().code,
        "INVALID_LEVEL"
    );

    // 3. `is_prop` fast path on `Sort(Param(u))` and `MData(Sort(Param(u)))` MUST reject undeclared `u`!
    assert_eq!(
        infer::is_prop(&env, &mut tc, sort_u).unwrap_err().code,
        "UNDECLARED_LEVEL_PARAM"
    );
    assert_eq!(
        infer::is_prop(&env, &mut tc, md_sort_u).unwrap_err().code,
        "UNDECLARED_LEVEL_PARAM"
    );

    // 4. Once `u` is in `allowed_level_params`, `is_prop(Sort(u))` returns `Ok(false)`.
    tc.allowed_level_params.push(u);
    assert!(!infer::is_prop(&env, &mut tc, sort_u).unwrap());
    assert!(!infer::is_prop(&env, &mut tc, md_sort_u).unwrap());
}

#[test]
fn m4_issue266_quot_20_layer_shared_max_zero_dag_accepted() {
    use fast_lean_kernel::kernel::quot::{validate_eq_prereq, validate_quot_decl, QuotEnvState};

    let b = Builder::new();
    // Build a 20-layer shared diamond DAG of `Max(0, 0)` where every layer has distinct left/right children
    // (`a_k != b_k`), so tree traversal takes 2^20 steps while DAG-dedup takes <= 42 steps!
    let mut left = b.0.borrow_mut().intern_level(LevelNode::Max(LevelId::ZERO, LevelId::ZERO));
    let mut right = b.0.borrow_mut().intern_level(LevelNode::IMax(LevelId::ZERO, LevelId::ZERO));
    for _ in 0..20 {
        let next_l = b.0.borrow_mut().intern_level(LevelNode::Max(left, right));
        let next_r = b.0.borrow_mut().intern_level(LevelNode::Max(right, left));
        left = next_l;
        right = next_r;
    }
    let sort_dag_zero = b.sort(left);

    // Construct `Eq` using `sort_dag_zero` as its result Prop and verify both `validate_eq_prereq`
    // and full `check_arena` + `Quot` accept it without hitting the step cap.
    let eq_n = b.name(&["Eq"]);
    let refl_n = b.name(&["Eq", "refl"]);
    let rec_n = b.name(&["Eq", "rec"]);
    let u = b.name(&["u"]);
    let u1 = b.name(&["u_1"]);
    let lu = b.l_param(u);
    let lu1 = b.l_param(u1);
    let sort_u = b.sort(lu);
    let sort_u1 = b.sort(lu1);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    let eq_u = b.cnst(eq_n, &[lu]);
    let refl_u = b.cnst(refl_n, &[lu]);
    let eq_ty = b.pi(&[sort_u, b0, b1], sort_dag_zero);
    let refl_ty = b.pi(&[sort_u, b0], b.app(eq_u, &[b1, b0, b0]));
    let mot_ty = b.pi(&[b1, b.app(eq_u, &[b2, b1, b0])], sort_u1);
    let minor_ty = b.app(b0, &[b1, b.app(refl_u, &[b2, b1])]);
    let eq_major = b.app(eq_u, &[b4, b3, b0]);
    let rec_ty = b.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], b.app(b3, &[b1, b0]));
    let rhs = b.lam(&[sort_u, b0, mot_ty, minor_ty], b0);

    let eq_info = InductiveInfo {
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
    };
    b.push_inductive_block(
        vec![eq_info.clone()],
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

    // Also build `Quot` with `r : α → α → Sort(dag_zero)`!
    let q_n = b.name(&["Quot"]);
    let rel_dag = b.pi(&[b0, b1], sort_dag_zero);
    let quot_ty = b.pi(&[sort_u, rel_dag], sort_u);
    b.push_decl(Decl::Quot {
        name: q_n,
        level_params: Box::new([u]),
        ty: quot_ty,
        kind: QuotKind::Type,
    });

    let arena = b.finish();
    validate_eq_prereq(&arena, &eq_info).expect("20-layer shared Max(0,0) DAG in Eq must pass");
    let mut qstate = QuotEnvState {
        eq_name: Some(eq_n),
        ..Default::default()
    };
    validate_quot_decl(&arena, q_n, &[u], quot_ty, QuotKind::Type, &mut qstate)
        .expect("20-layer shared Max(0,0) DAG in Quot must pass");
    assert_accepted_all_threads(
        &arena,
        CheckPolicy::StrictArena,
        "20-layer shared Max(0,0) DAG in Eq + Quot must be accepted across all thread counts",
    );
}

#[test]
fn m4_issue266_check_level_allowed_max_imax_equal_operands_rejected() {
    use fast_lean_kernel::kernel::{infer, KernelEnv, TcState};
    use fast_lean_kernel::types::{ExprHot, ExprTag};

    let mut arena = GlobalArena::new();
    let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(u));
    let max_uu = arena.intern_level(LevelNode::Max(lu, lu));
    let imax_uu = arena.intern_level(LevelNode::IMax(lu, lu));
    let sort_max_uu = arena.intern_sort(max_uu);
    let sort_imax_uu = arena.intern_sort(imax_uu);

    // Also build `Max(oob, oob)` and `IMax(oob, oob)` with out-of-bounds LevelId.
    let oob = LevelId(999_999);
    let max_oob = LevelId(arena.levels.len() as u32);
    arena.levels.push(LevelNode::Max(oob, oob));
    arena.level_has_param.push(false);
    let imax_oob = LevelId(arena.levels.len() as u32);
    arena.levels.push(LevelNode::IMax(oob, oob));
    arena.level_has_param.push(false);
    let sort_max_oob = ExprId(arena.expr_hot.len() as u32);
    arena.expr_hot.push(ExprHot {
        tag: ExprTag::Sort,
        flags: 0,
        loose_bvar_range: 0,
        a: max_oob.0,
        b: 0,
        c: 0,
    });
    let sort_imax_oob = ExprId(arena.expr_hot.len() as u32);
    arena.expr_hot.push(ExprHot {
        tag: ExprTag::Sort,
        flags: 0,
        loose_bvar_range: 0,
        a: imax_oob.0,
        b: 0,
        c: 0,
    });

    let env = KernelEnv::new(&arena);
    let mut tc = TcState::new(&arena);

    // 1. Undeclared `u` inside `Max(u, u)` / `IMax(u, u)` MUST NOT be skipped!
    assert_eq!(
        infer::check_level_allowed(&tc.pool.levels, max_uu, &[])
            .unwrap_err()
            .code,
        "UNDECLARED_LEVEL_PARAM"
    );
    assert_eq!(
        infer::check_level_allowed(&tc.pool.levels, imax_uu, &[])
            .unwrap_err()
            .code,
        "UNDECLARED_LEVEL_PARAM"
    );
    assert_eq!(
        infer::infer_type(&env, &mut tc, sort_max_uu)
            .unwrap_err()
            .code,
        "UNDECLARED_LEVEL_PARAM"
    );
    assert_eq!(
        infer::infer_type(&env, &mut tc, sort_imax_uu)
            .unwrap_err()
            .code,
        "UNDECLARED_LEVEL_PARAM"
    );
    assert_eq!(
        infer::is_prop(&env, &mut tc, sort_max_uu).unwrap_err().code,
        "UNDECLARED_LEVEL_PARAM"
    );
    assert_eq!(
        infer::is_prop(&env, &mut tc, sort_imax_uu)
            .unwrap_err()
            .code,
        "UNDECLARED_LEVEL_PARAM"
    );

    // 2. OOB `LevelId` inside `Max(oob, oob)` / `IMax(oob, oob)` MUST return Err("INVALID_LEVEL")!
    assert_eq!(
        infer::check_level_allowed(&tc.pool.levels, max_oob, &[])
            .unwrap_err()
            .code,
        "INVALID_LEVEL"
    );
    assert_eq!(
        infer::check_level_allowed(&tc.pool.levels, imax_oob, &[])
            .unwrap_err()
            .code,
        "INVALID_LEVEL"
    );
    assert_eq!(
        infer::infer_type(&env, &mut tc, sort_max_oob)
            .unwrap_err()
            .code,
        "INVALID_LEVEL"
    );
    assert_eq!(
        infer::is_prop(&env, &mut tc, sort_imax_oob)
            .unwrap_err()
            .code,
        "INVALID_LEVEL"
    );

    // 3. Once `u` is allowed, `Max(u, u)` and `IMax(u, u)` succeed cleanly.
    tc.allowed_level_params.push(u);
    infer::check_level_allowed(&tc.pool.levels, max_uu, &tc.allowed_level_params).unwrap();
    infer::check_level_allowed(&tc.pool.levels, imax_uu, &tc.allowed_level_params).unwrap();
    assert!(!infer::is_prop(&env, &mut tc, sort_max_uu).unwrap());
    assert!(!infer::is_prop(&env, &mut tc, sort_imax_uu).unwrap());
}

#[test]
fn m4_issue266_unsafe_and_nested_prereqs_rejected() {
    use fast_lean_kernel::kernel::{infer, quot, KernelEnv, TcState};
    use fast_lean_kernel::types::DeclId;

    fn setup<'a>(arena: &'a GlobalArena) -> (KernelEnv<'a>, TcState<'a>) {
        let mut env = KernelEnv::new(arena);
        for (i, d) in arena.decls.iter().enumerate() {
            env.registered.insert(d.name(), DeclId(i as u32));
        }
        (env, TcState::new(arena))
    }

    // 1. Nat: unsafe inductive, num_nested != 0, unsafe Nat.zero, unsafe Nat.succ must all reject LitNat.
    for (ind_unsafe, ind_nested, zero_unsafe, succ_unsafe, label) in [
        (true, 0, false, false, "unsafe Nat"),
        (false, 1, false, false, "nested Nat"),
        (false, 0, true, false, "unsafe Nat.zero"),
        (false, 0, false, true, "unsafe Nat.succ"),
    ] {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let nat_c = arena.intern_const(n_nat, &[]);
        let succ_ty = arena.intern_forall(NameId::ANONYMOUS, nat_c, nat_c, BinderInfo::Default);
        arena.push_decl(Decl::Inductive(InductiveInfo {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
            num_nested: ind_nested,
            is_rec: true,
            is_unsafe: ind_unsafe,
            is_reflexive: false,
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            indep_ind: n_nat,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: zero_unsafe,
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_succ,
            level_params: Box::new([]),
            ty: succ_ty,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: succ_unsafe,
        }));
        let (env, mut tc) = setup(&arena);
        let lit0 = tc.pool.mk_nat_u64(0);
        let err = infer::infer_type(&env, &mut tc, lit0)
            .expect_err(&format!("{label} must reject LitNat"));
        assert_eq!(err.code, "INVALID_NAT_DECL", "{label}");
    }

    // 2. String: unsafe/nested String, List, Char, unsafe String.mk/List.nil/Char.mk, or forged Nat under Char.
    #[derive(Clone, Copy)]
    enum StrPoison {
        UnsafeString,
        NestedString,
        UnsafeStringMk,
        UnsafeList,
        NestedList,
        UnsafeListNil,
        UnsafeChar,
        NestedChar,
        UnsafeCharMk,
        ForgedNatUnderChar,
    }
    for poison in [
        StrPoison::UnsafeString,
        StrPoison::NestedString,
        StrPoison::UnsafeStringMk,
        StrPoison::UnsafeList,
        StrPoison::NestedList,
        StrPoison::UnsafeListNil,
        StrPoison::UnsafeChar,
        StrPoison::NestedChar,
        StrPoison::UnsafeCharMk,
        StrPoison::ForgedNatUnderChar,
    ] {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let sort1 = arena.intern_sort(l1);
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let lu1 = arena.intern_level(LevelNode::Succ(lu));
        let sort_u1 = arena.intern_sort(lu1);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_nat_zero = arena.intern_name_str(n_nat, "zero");
        let n_nat_succ = arena.intern_name_str(n_nat, "succ");
        let n_char = arena.intern_name_str(NameId::ANONYMOUS, "Char");
        let n_char_mk = arena.intern_name_str(n_char, "mk");
        let n_list = arena.intern_name_str(NameId::ANONYMOUS, "List");
        let n_list_nil = arena.intern_name_str(n_list, "nil");
        let n_list_cons = arena.intern_name_str(n_list, "cons");
        let n_str = arena.intern_name_str(NameId::ANONYMOUS, "String");
        let n_str_mk = arena.intern_name_str(n_str, "mk");

        let nat_c = arena.intern_const(n_nat, &[]);
        let char_c = arena.intern_const(n_char, &[]);
        let list_u = arena.intern_const(n_list, &[lu]);
        let list0 = arena.intern_const(n_list, &[LevelId::ZERO]);
        let str_c = arena.intern_const(n_str, &[]);

        if matches!(poison, StrPoison::ForgedNatUnderChar) {
            arena.push_decl(Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        } else {
            let succ_ty = arena.intern_forall(NameId::ANONYMOUS, nat_c, nat_c, BinderInfo::Default);
            arena.push_decl(Decl::Inductive(InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_nat_zero, n_nat_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }));
            arena.push_decl(Decl::Constructor(ConstructorInfo {
                name: n_nat_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }));
            arena.push_decl(Decl::Constructor(ConstructorInfo {
                name: n_nat_succ,
                level_params: Box::new([]),
                ty: succ_ty,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }));
        }

        let char_mk_ty = arena.intern_forall(NameId::ANONYMOUS, nat_c, char_c, BinderInfo::Default);
        arena.push_decl(Decl::Inductive(InductiveInfo {
            name: n_char,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_char]),
            ctors: Box::new([n_char_mk]),
            num_nested: u32::from(matches!(poison, StrPoison::NestedChar)),
            is_rec: false,
            is_unsafe: matches!(poison, StrPoison::UnsafeChar),
            is_reflexive: false,
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_char_mk,
            level_params: Box::new([]),
            ty: char_mk_ty,
            indep_ind: n_char,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: matches!(poison, StrPoison::UnsafeCharMk),
        }));

        let list_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u1, sort_u1, BinderInfo::Default);
        let list_b0 = arena.intern_app(list_u, b0);
        let list_nil_ty =
            arena.intern_forall(NameId::ANONYMOUS, sort_u1, list_b0, BinderInfo::Default);
        let list_b1 = arena.intern_app(list_u, b1);
        let list_b2 = arena.intern_app(list_u, b2);
        let cons_t2 = arena.intern_forall(NameId::ANONYMOUS, list_b1, list_b2, BinderInfo::Default);
        let cons_t1 = arena.intern_forall(NameId::ANONYMOUS, b0, cons_t2, BinderInfo::Default);
        let list_cons_ty =
            arena.intern_forall(NameId::ANONYMOUS, sort_u1, cons_t1, BinderInfo::Default);
        arena.push_decl(Decl::Inductive(InductiveInfo {
            name: n_list,
            level_params: Box::new([nu]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([n_list]),
            ctors: Box::new([n_list_nil, n_list_cons]),
            num_nested: u32::from(matches!(poison, StrPoison::NestedList)),
            is_rec: true,
            is_unsafe: matches!(poison, StrPoison::UnsafeList),
            is_reflexive: false,
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_list_nil,
            level_params: Box::new([nu]),
            ty: list_nil_ty,
            indep_ind: n_list,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
            is_unsafe: matches!(poison, StrPoison::UnsafeListNil),
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_list_cons,
            level_params: Box::new([nu]),
            ty: list_cons_ty,
            indep_ind: n_list,
            cidx: 1,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        }));

        let list_char = arena.intern_app(list0, char_c);
        let str_mk_ty =
            arena.intern_forall(NameId::ANONYMOUS, list_char, str_c, BinderInfo::Default);
        arena.push_decl(Decl::Inductive(InductiveInfo {
            name: n_str,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_str]),
            ctors: Box::new([n_str_mk]),
            num_nested: u32::from(matches!(poison, StrPoison::NestedString)),
            is_rec: false,
            is_unsafe: matches!(poison, StrPoison::UnsafeString),
            is_reflexive: false,
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_str_mk,
            level_params: Box::new([]),
            ty: str_mk_ty,
            indep_ind: n_str,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: matches!(poison, StrPoison::UnsafeStringMk),
        }));

        let (env, mut tc) = setup(&arena);
        let lit = tc.pool.mk_str("x");
        let err = infer::infer_type(&env, &mut tc, lit)
            .expect_err("poisoned String prerequisite must reject LitStr");
        let expected = if matches!(poison, StrPoison::ForgedNatUnderChar) {
            "INVALID_NAT_DECL"
        } else {
            "INVALID_STRING_DECL"
        };
        assert_eq!(err.code, expected);
    }

    // 3. Eq: unsafe inductive, num_nested != 0, and unsafe Eq.refl must all fail validate_eq_prereq.
    for (eq_unsafe, eq_nested, refl_unsafe) in [
        (true, 0, false),
        (false, 1, false),
        (false, 0, true),
    ] {
        let mut arena = GlobalArena::new();
        let eq_n = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
        let refl_n = arena.intern_name_str(eq_n, "refl");
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u));
        let sort_u = arena.intern_sort(lu);
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let eq_t3 = arena.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
        let eq_t2 = arena.intern_forall(NameId::ANONYMOUS, b0, eq_t3, BinderInfo::Default);
        let eq_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u, eq_t2, BinderInfo::Default);
        let eq_c = arena.intern_const(eq_n, &[lu]);
        let r1 = arena.intern_app(eq_c, b1);
        let r2 = arena.intern_app(r1, b0);
        let r3 = arena.intern_app(r2, b0);
        let refl_t2 = arena.intern_forall(NameId::ANONYMOUS, b0, r3, BinderInfo::Default);
        let refl_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u, refl_t2, BinderInfo::Default);
        let eq_info = InductiveInfo {
            name: eq_n,
            level_params: Box::new([u]),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: Box::new([eq_n]),
            ctors: Box::new([refl_n]),
            num_nested: eq_nested,
            is_rec: false,
            is_unsafe: eq_unsafe,
            is_reflexive: false,
        };
        arena.push_decl(Decl::Inductive(eq_info.clone()));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: refl_n,
            level_params: Box::new([u]),
            ty: refl_ty,
            indep_ind: eq_n,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: refl_unsafe,
        }));
        let err = quot::validate_eq_prereq(&arena, &eq_info)
            .expect_err("unsafe or nested Eq/Eq.refl must fail validate_eq_prereq");
        assert_eq!(err.code, "QUOT_BAD_EQ_PREREQ");
    }
}

#[test]
fn m4_issue266_find_eq_refl_ctor_unsafe_recursor_block_shadowing() {
    use fast_lean_kernel::kernel::quot::validate_eq_prereq;

    // Helper pushing an `Eq` inductive block where `poisoned_ctor` makes `Eq.refl : (b : α) -> Eq α a b`
    // and `(ind_unsafe, ctor_unsafe, rec_unsafe)` independently control safety flags on each decl.
    let push_eq_block = |b: &Builder,
                         poisoned_ctor: bool,
                         ind_unsafe: bool,
                         ctor_unsafe: bool,
                         rec_unsafe: bool|
     -> (NameId, InductiveInfo) {
        let eq_n = b.name(&["Eq"]);
        let refl_n = b.name(&["Eq", "refl"]);
        let rec_n = b.name(&["Eq", "rec"]);
        let u = b.name(&["u"]);
        let u1 = b.name(&["u_1"]);
        let lu = b.l_param(u);
        let lu1 = b.l_param(u1);
        let sort_u = b.sort(lu);
        let sort_u1 = b.sort(lu1);
        let prop = b.prop();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let eq_u = b.cnst(eq_n, &[lu]);
        let refl_u = b.cnst(refl_n, &[lu]);
        let eq_ty = b.pi(&[sort_u, b0, b1], prop);
        let eq_info = InductiveInfo {
            name: eq_n,
            level_params: Box::new([u]),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: Box::new([eq_n]),
            ctors: Box::new([refl_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: ind_unsafe,
            is_reflexive: false,
        };

        if poisoned_ctor {
            // Forged `Eq.refl : ∀ (α : Sort u) (a : #0) (b : #1), Eq.{u} #2 #1 #0` (1 extra field)
            let ctor_ty = b.pi(&[sort_u, b0, b1], b.app(eq_u, &[b2, b1, b0]));
            let eq_in_mot = b.app(eq_u, &[b2, b1, b0]);
            let mot_ty = b.pi(&[b1, eq_in_mot], sort_u1);
            let minor_ty = b.pi(&[b2], b.app(b1, &[b0, b.app(refl_u, &[b3, b2, b0])]));
            let eq_major = b.app(eq_u, &[b4, b3, b0]);
            let rec_ty = b.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], b.app(b3, &[b1, b0]));
            let rhs = b.lam(&[sort_u, b0, mot_ty, minor_ty, b3], b.app(b1, &[b0]));
            b.push_inductive_block(
                vec![eq_info.clone()],
                vec![ConstructorInfo {
                    name: refl_n,
                    level_params: Box::new([u]),
                    ty: ctor_ty,
                    indep_ind: eq_n,
                    cidx: 0,
                    num_params: 2,
                    num_fields: 1,
                    is_unsafe: ctor_unsafe,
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
                        nfields: 1,
                        rhs,
                    }]),
                    k: false,
                    is_unsafe: rec_unsafe,
                }],
            );
        } else {
            let refl_ty = b.pi(&[sort_u, b0], b.app(eq_u, &[b1, b0, b0]));
            let eq_in_mot = b.app(eq_u, &[b2, b1, b0]);
            let mot_ty = b.pi(&[b1, eq_in_mot], sort_u1);
            let minor_ty = b.app(b0, &[b1, b.app(refl_u, &[b2, b1])]);
            let eq_major = b.app(eq_u, &[b4, b3, b0]);
            let rec_ty = b.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], b.app(b3, &[b1, b0]));
            let rhs = b.lam(&[sort_u, b0, mot_ty, minor_ty], b0);
            b.push_inductive_block(
                vec![eq_info.clone()],
                vec![ConstructorInfo {
                    name: refl_n,
                    level_params: Box::new([u]),
                    ty: refl_ty,
                    indep_ind: eq_n,
                    cidx: 0,
                    num_params: 2,
                    num_fields: 0,
                    is_unsafe: ctor_unsafe,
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
                    is_unsafe: rec_unsafe,
                }],
            );
        }
        (eq_n, eq_info)
    };

    // Case A (Direct `validate_eq_prereq` — unsafe recursor ONLY on earlier block):
    // Block 1 has `Inductive(Eq).is_unsafe = false` + valid `Eq.refl` + `Eq.rec.is_unsafe = true`,
    // Block 2 has identical `Inductive(Eq)` + POISONED `Eq.refl` + safe `Eq.rec`.
    // Both cloned `eq_info` (as `decl.rs` passes) and direct `&arena.decls[..]` MUST reject!
    {
        let b = Builder::new();
        let _ = push_eq_block(&b, false, false, false, true);
        let (_, safe_poisoned_info) = push_eq_block(&b, true, false, false, false);
        let arena = b.finish();
        let err_cloned = validate_eq_prereq(&arena, &safe_poisoned_info)
            .expect_err("unsafe-recursor Block 1 must not shadow cloned poisoned Block 2");
        assert_eq!(err_cloned.code, "QUOT_BAD_EQ_PREREQ");

        let block2_start = arena.inductive_blocks[1].types_start as usize;
        let Decl::Inductive(direct_ref) = &arena.decls[block2_start] else {
            panic!("expected Decl::Inductive at block 2 start");
        };
        let err_direct = validate_eq_prereq(&arena, direct_ref)
            .expect_err("unsafe-recursor Block 1 must not shadow direct poisoned Block 2");
        assert_eq!(err_direct.code, "QUOT_BAD_EQ_PREREQ");
    }

    // Case B (Direct `validate_eq_prereq` — earlier unsafe-recursor block has poisoned `Eq.refl`,
    // later safe block is authentic): BOTH cloned & direct MUST pass!
    {
        let b = Builder::new();
        let _ = push_eq_block(&b, true, false, false, true);
        let (_, safe_good_info) = push_eq_block(&b, false, false, false, false);
        let arena = b.finish();
        validate_eq_prereq(&arena, &safe_good_info)
            .expect("earlier skipped unsafe-recursor block must not reject later authentic Eq (cloned)");
        let block2_start = arena.inductive_blocks[1].types_start as usize;
        let Decl::Inductive(direct_ref) = &arena.decls[block2_start] else {
            panic!("expected Decl::Inductive at block 2 start");
        };
        validate_eq_prereq(&arena, direct_ref)
            .expect("earlier skipped unsafe-recursor block must not reject later authentic Eq (direct)");
    }

    // Case C (Duplicate safe Eq blocks: Block 1 valid, Block 2 poisoned):
    // - Cloned `validate_eq_prereq` rejects ambiguous duplicate safe `Eq` blocks.
    // - Direct `&arena.decls[block2]` matches Block 2 by pointer identity and rejects poisoned `Eq.refl`.
    // - End-to-end `OleanLibrary` rejects duplicate `Eq` blocks across all thread counts.
    {
        let b = Builder::new();
        let _ = push_eq_block(&b, false, false, false, false);
        let (eq_n, safe_poisoned_info) = push_eq_block(&b, true, false, false, false);
        b.add_quot_suite(eq_n);
        let arena = b.finish();

        let err_cloned = validate_eq_prereq(&arena, &safe_poisoned_info)
            .expect_err("ambiguous duplicate safe Eq blocks must fail cloned validate_eq_prereq");
        assert_eq!(err_cloned.code, "QUOT_BAD_EQ_PREREQ");

        let block2_start = arena.inductive_blocks[1].types_start as usize;
        let Decl::Inductive(direct_ref) = &arena.decls[block2_start] else {
            panic!("expected Decl::Inductive at block 2 start");
        };
        let err_direct = validate_eq_prereq(&arena, direct_ref)
            .expect_err("direct pointer lookup must read Block 2 and reject poisoned Eq.refl");
        assert_eq!(err_direct.code, "QUOT_BAD_EQ_PREREQ");

        assert_rejected_all_threads(
            &arena,
            CheckPolicy::OleanLibrary,
            None,
            "duplicate Eq blocks with poisoned second block must never be accepted",
        );
    }
}

//! Red-team regression tests for canonical `String` / `Nat` / `Bool` primitive guards:
//! 1. `expand_literal(Val::Str)` & `compute.rs::build_string_literal` MUST validate the
//!    signatures of `String.ofList`, `Char`, `Char.ofNat`, and `List` (under both Lean 4.28
//!    `String.ofByteArray` and pre-4.28 `String.mk`).
//! 2. `validate_string` MUST NOT prematurely cache `string_valid_after` before `Char.ofNat`
//!    is declared (IND-205(e)), so a later ill-typed `Char.ofNat` cannot slip through.
//! 3. `equality.rs` (`Nat.succ` stripping), `nat.rs` (`Nat.zero` / `Nat.succ` / binary ops),
//!    and `compute.rs` (`Nat` / `Bool` shortcuts and `collect_closed_scalar_locals`) MUST
//!    gate on `nat_canonical` / `bool_canonical` (IND-205(a)).

use std::cell::RefCell;

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::check_arena_v2;
use fast_lean_kernel::kernel::decl::CheckConfig;
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
    LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
};

struct Builder(RefCell<GlobalArena>);

impl Builder {
    fn new() -> Self {
        Self(RefCell::new(GlobalArena::new()))
    }

    fn finish(self) -> GlobalArena {
        let mut arena = self.0.into_inner();
        arena.finalize_readonly();
        arena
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

    fn proj(&self, struct_name: NameId, idx: u32, inner: ExprId) -> ExprId {
        self.0.borrow_mut().intern_proj(struct_name, idx, inner)
    }

    fn nat_u64(&self, v: u64) -> ExprId {
        self.0.borrow_mut().intern_nat_u64(v)
    }

    fn lit_str(&self, s: &str) -> ExprId {
        self.0.borrow_mut().intern_str(s)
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

    fn add_eq(&self) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let v_n = self.name(&["v"]);
        let lu = self.l_param(u_n);
        let lv = self.l_param(v_n);
        let sort_u = self.sort(lu);
        let sort_v = self.sort(lv);
        let prop = self.prop();

        let eq_n = self.name(&["Eq"]);
        let refl_n = self.name(&["Eq", "refl"]);
        let rec_n = self.name(&["Eq", "rec"]);
        let eq_u = self.cnst(eq_n, &[lu]);

        let eq_ty = self.pi(&[sort_u, self.bvar(0), self.bvar(1)], prop);
        let refl_ty = self.pi(
            &[sort_u, self.bvar(0)],
            self.app(eq_u, &[self.bvar(1), self.bvar(0), self.bvar(0)]),
        );
        let motive_ty = self.pi(
            &[
                self.bvar(1),
                self.app(eq_u, &[self.bvar(2), self.bvar(1), self.bvar(0)]),
            ],
            sort_v,
        );
        let minor_ty = self.app(
            self.bvar(0),
            &[
                self.bvar(1),
                self.app(self.cnst(refl_n, &[lu]), &[self.bvar(2), self.bvar(1)]),
            ],
        );
        let major_ty = self.app(eq_u, &[self.bvar(4), self.bvar(3), self.bvar(0)]);
        let ret_ty = self.app(self.bvar(3), &[self.bvar(1), self.bvar(0)]);
        let rec_ty = self.pi(
            &[
                sort_u,
                self.bvar(0),
                motive_ty,
                minor_ty,
                self.bvar(3),
                major_ty,
            ],
            ret_ty,
        );
        let rhs = self.lam(&[sort_u, self.bvar(0), motive_ty, minor_ty], self.bvar(0));

        self.push_inductive_block(
            vec![InductiveInfo {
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
            }],
            vec![ConstructorInfo {
                name: refl_n,
                level_params: Box::new([u_n]),
                ty: refl_ty,
                indep_ind: eq_n,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([v_n, u_n]),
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

    fn add_nat(&self) -> (NameId, NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();

        let nat_n = self.name(&["Nat"]);
        let zero_n = self.name(&["Nat", "zero"]);
        let succ_n = self.name(&["Nat", "succ"]);
        let rec_n = self.name(&["Nat", "rec"]);
        let nat_c = self.cnst(nat_n, &[]);
        let zero_c = self.cnst(zero_n, &[]);
        let succ_c = self.cnst(succ_n, &[]);

        let motive_ty = self.pi(&[nat_c], sort_u);
        let m0 = self.app(self.bvar(0), &[zero_c]);
        let ms = self.pi(
            &[nat_c, self.app(self.bvar(2), &[self.bvar(0)])],
            self.app(self.bvar(3), &[self.app(succ_c, &[self.bvar(1)])]),
        );
        let rec_ty = self.pi(
            &[motive_ty, m0, ms, nat_c],
            self.app(self.bvar(3), &[self.bvar(0)]),
        );
        let rhs_zero = self.lam(&[motive_ty, m0, ms], self.bvar(1));
        let rhs_succ = self.lam(
            &[motive_ty, m0, ms, nat_c],
            self.app(
                self.bvar(1),
                &[
                    self.bvar(0),
                    self.app(
                        self.cnst(rec_n, &[lu]),
                        &[self.bvar(3), self.bvar(2), self.bvar(1), self.bvar(0)],
                    ),
                ],
            ),
        );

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
                    ty: nat_c,
                    indep_ind: nat_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ_n,
                    level_params: Box::new([]),
                    ty: self.pi(&[nat_c], nat_c),
                    indep_ind: nat_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u_n]),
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
        (nat_n, zero_n, succ_n)
    }

    fn add_list(&self) -> (NameId, NameId, NameId) {
        let u_n = self.name(&["u"]);
        let v_n = self.name(&["v"]);
        let lu = self.l_param(u_n);
        let lv = self.l_param(v_n);
        let type_u = self.sort(self.l_succ(lu));
        let sort_v = self.sort(lv);

        let list_n = self.name(&["List"]);
        let nil_n = self.name(&["List", "nil"]);
        let cons_n = self.name(&["List", "cons"]);
        let rec_n = self.name(&["List", "rec"]);
        let list_u = self.cnst(list_n, &[lu]);
        let nil_u = self.cnst(nil_n, &[lu]);
        let cons_u = self.cnst(cons_n, &[lu]);

        let list_ty = self.pi(&[type_u], type_u);
        let nil_ty = self.pi(&[type_u], self.app(list_u, &[self.bvar(0)]));
        let cons_ty = self.pi(
            &[type_u, self.bvar(0), self.app(list_u, &[self.bvar(1)])],
            self.app(list_u, &[self.bvar(2)]),
        );
        let motive_ty = self.pi(&[self.app(list_u, &[self.bvar(0)])], sort_v);
        let m_nil = self.app(self.bvar(0), &[self.app(nil_u, &[self.bvar(1)])]);
        let m_cons = self.pi(
            &[
                self.bvar(2),
                self.app(list_u, &[self.bvar(3)]),
                self.app(self.bvar(3), &[self.bvar(0)]),
            ],
            self.app(
                self.bvar(4),
                &[self.app(cons_u, &[self.bvar(5), self.bvar(2), self.bvar(1)])],
            ),
        );
        let rec_ty = self.pi(
            &[
                type_u,
                motive_ty,
                m_nil,
                m_cons,
                self.app(list_u, &[self.bvar(3)]),
            ],
            self.app(self.bvar(3), &[self.bvar(0)]),
        );
        let rhs_nil = self.lam(&[type_u, motive_ty, m_nil, m_cons], self.bvar(1));
        let rhs_cons = self.lam(
            &[
                type_u,
                motive_ty,
                m_nil,
                m_cons,
                self.bvar(3),
                self.app(list_u, &[self.bvar(4)]),
            ],
            self.app(
                self.bvar(2),
                &[
                    self.bvar(1),
                    self.bvar(0),
                    self.app(
                        self.cnst(rec_n, &[lv, lu]),
                        &[
                            self.bvar(5),
                            self.bvar(4),
                            self.bvar(3),
                            self.bvar(2),
                            self.bvar(0),
                        ],
                    ),
                ],
            ),
        );

        self.push_inductive_block(
            vec![InductiveInfo {
                name: list_n,
                level_params: Box::new([u_n]),
                ty: list_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([list_n]),
                ctors: Box::new([nil_n, cons_n]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nil_n,
                    level_params: Box::new([u_n]),
                    ty: nil_ty,
                    indep_ind: list_n,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: cons_n,
                    level_params: Box::new([u_n]),
                    ty: cons_ty,
                    indep_ind: list_n,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([v_n, u_n]),
                ty: rec_ty,
                all: Box::new([list_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: nil_n,
                        nfields: 0,
                        rhs: rhs_nil,
                    },
                    RecursorRule {
                        ctor: cons_n,
                        nfields: 2,
                        rhs: rhs_cons,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        (list_n, nil_n, cons_n)
    }

    fn add_char(&self, nat_n: NameId) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();

        let char_n = self.name(&["Char"]);
        let mk_n = self.name(&["Char", "mk"]);
        let rec_n = self.name(&["Char", "rec"]);
        let nat_c = self.cnst(nat_n, &[]);
        let char_c = self.cnst(char_n, &[]);
        let mk_c = self.cnst(mk_n, &[]);

        let motive_ty = self.pi(&[char_c], sort_u);
        let minor_ty = self.pi(
            &[nat_c],
            self.app(self.bvar(1), &[self.app(mk_c, &[self.bvar(0)])]),
        );
        let rec_ty = self.pi(
            &[motive_ty, minor_ty, char_c],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let rhs = self.lam(
            &[motive_ty, minor_ty, nat_c],
            self.app(self.bvar(1), &[self.bvar(0)]),
        );

        self.push_inductive_block(
            vec![InductiveInfo {
                name: char_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([char_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: self.pi(&[nat_c], char_c),
                indep_ind: char_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([char_n]),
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
        (char_n, mk_n)
    }

    fn add_string_mk(&self, list_n: NameId, char_n: NameId) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();

        let str_n = self.name(&["String"]);
        let mk_n = self.name(&["String", "mk"]);
        let rec_n = self.name(&["String", "rec"]);
        let str_c = self.cnst(str_n, &[]);
        let mk_c = self.cnst(mk_n, &[]);
        let list_char = self.app(
            self.cnst(list_n, &[LevelId::ZERO]),
            &[self.cnst(char_n, &[])],
        );

        let motive_ty = self.pi(&[str_c], sort_u);
        let minor_ty = self.pi(
            &[list_char],
            self.app(self.bvar(1), &[self.app(mk_c, &[self.bvar(0)])]),
        );
        let rec_ty = self.pi(
            &[motive_ty, minor_ty, str_c],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let rhs = self.lam(
            &[motive_ty, minor_ty, list_char],
            self.app(self.bvar(1), &[self.bvar(0)]),
        );

        self.push_inductive_block(
            vec![InductiveInfo {
                name: str_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([str_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: self.pi(&[list_char], str_c),
                indep_ind: str_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([str_n]),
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
        (str_n, mk_n)
    }

    fn add_string_of_byte_array(&self) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();
        let prop = self.prop();

        // ByteArray : Type 0 | ByteArray.mk : ByteArray
        let ba_n = self.name(&["ByteArray"]);
        let ba_mk_n = self.name(&["ByteArray", "mk"]);
        let ba_rec_n = self.name(&["ByteArray", "rec"]);
        let ba_c = self.cnst(ba_n, &[]);
        let ba_mk_c = self.cnst(ba_mk_n, &[]);
        let ba_mot = self.pi(&[ba_c], sort_u);
        let ba_min = self.app(self.bvar(0), &[ba_mk_c]);
        let ba_rec_ty = self.pi(
            &[ba_mot, ba_min, ba_c],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let ba_rhs = self.lam(&[ba_mot, ba_min], self.bvar(0));
        self.push_inductive_block(
            vec![InductiveInfo {
                name: ba_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ba_n]),
                ctors: Box::new([ba_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ba_mk_n,
                level_params: Box::new([]),
                ty: ba_c,
                indep_ind: ba_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ba_rec_n,
                level_params: Box::new([u_n]),
                ty: ba_rec_ty,
                all: Box::new([ba_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ba_mk_n,
                    nfields: 0,
                    rhs: ba_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // ByteArray.IsValidUTF8 (b : ByteArray) : Prop | intro : ByteArray.IsValidUTF8 b
        let utf8_n = self.name(&["ByteArray", "IsValidUTF8"]);
        let utf8_intro_n = self.name(&["ByteArray", "IsValidUTF8", "intro"]);
        let utf8_rec_n = self.name(&["ByteArray", "IsValidUTF8", "rec"]);
        let utf8_c = self.cnst(utf8_n, &[]);
        let utf8_intro_c = self.cnst(utf8_intro_n, &[]);
        let utf8_mot = self.pi(&[self.app(utf8_c, &[self.bvar(0)])], sort_u);
        let utf8_min = self.app(self.bvar(0), &[self.app(utf8_intro_c, &[self.bvar(1)])]);
        let utf8_rec_ty = self.pi(
            &[ba_c, utf8_mot, utf8_min, self.app(utf8_c, &[self.bvar(2)])],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let utf8_rhs = self.lam(&[ba_c, utf8_mot, utf8_min], self.bvar(0));
        self.push_inductive_block(
            vec![InductiveInfo {
                name: utf8_n,
                level_params: Box::new([]),
                ty: self.pi(&[ba_c], prop),
                num_params: 1,
                num_indices: 0,
                all: Box::new([utf8_n]),
                ctors: Box::new([utf8_intro_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: utf8_intro_n,
                level_params: Box::new([]),
                ty: self.pi(&[ba_c], self.app(utf8_c, &[self.bvar(0)])),
                indep_ind: utf8_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: utf8_rec_n,
                level_params: Box::new([u_n]),
                ty: utf8_rec_ty,
                all: Box::new([utf8_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: utf8_intro_n,
                    nfields: 0,
                    rhs: utf8_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // String : Type 0 | String.ofByteArray (b : ByteArray) (h : ByteArray.IsValidUTF8 b) : String
        let str_n = self.name(&["String"]);
        let ctor_n = self.name(&["String", "ofByteArray"]);
        let rec_n = self.name(&["String", "rec"]);
        let str_c = self.cnst(str_n, &[]);
        let ctor_c = self.cnst(ctor_n, &[]);
        let ctor_ty = self.pi(&[ba_c, self.app(utf8_c, &[self.bvar(0)])], str_c);
        let mot = self.pi(&[str_c], sort_u);
        let min = self.pi(
            &[ba_c, self.app(utf8_c, &[self.bvar(0)])],
            self.app(
                self.bvar(2),
                &[self.app(ctor_c, &[self.bvar(1), self.bvar(0)])],
            ),
        );
        let rec_ty = self.pi(&[mot, min, str_c], self.app(self.bvar(2), &[self.bvar(0)]));
        let rhs = self.lam(
            &[mot, min, ba_c, self.app(utf8_c, &[self.bvar(0)])],
            self.app(self.bvar(2), &[self.bvar(1), self.bvar(0)]),
        );
        self.push_inductive_block(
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
                level_params: Box::new([u_n]),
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
        (str_n, ba_n)
    }

    fn add_fake_box(&self, nat_n: NameId) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();

        let fake_n = self.name(&["Fake"]);
        let mk_n = self.name(&["Fake", "mk"]);
        let rec_n = self.name(&["Fake", "rec"]);
        let nat_c = self.cnst(nat_n, &[]);
        let fake_c = self.cnst(fake_n, &[]);
        let mk_c = self.cnst(mk_n, &[]);
        let mot = self.pi(&[fake_c], sort_u);
        let min = self.pi(
            &[nat_c],
            self.app(self.bvar(1), &[self.app(mk_c, &[self.bvar(0)])]),
        );
        let rec_ty = self.pi(&[mot, min, fake_c], self.app(self.bvar(2), &[self.bvar(0)]));
        let rhs = self.lam(&[mot, min, nat_c], self.app(self.bvar(1), &[self.bvar(0)]));

        self.push_inductive_block(
            vec![InductiveInfo {
                name: fake_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([fake_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: self.pi(&[nat_c], fake_c),
                indep_ind: fake_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([fake_n]),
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
        (fake_n, mk_n)
    }

    fn add_def(&self, name: NameId, ty: ExprId, val: ExprId) {
        self.push_decl(Decl::Definition {
            name,
            level_params: Box::new([]),
            ty,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([name]),
        });
    }

    fn add_thm(&self, name: NameId, ty: ExprId, val: ExprId) {
        self.push_decl(Decl::Theorem {
            name,
            level_params: Box::new([]),
            ty,
            val,
            all: Box::new([name]),
        });
    }
}

fn check_strict(arena: &GlobalArena) -> KernelOutcome {
    let (outcome, _) = check_arena_v2(
        arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    outcome
}

/// Positive baseline: canonical `Nat`, `List`, `Char`, `Char.ofNat`, `String.mk`, and
/// well-typed `String.ofList : List Char -> String` accept string literal expansion.
#[test]
fn canonical_string_and_nat_positive_accepts() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let (nat_n, _zero_n, _succ_n) = b.add_nat();
    let (list_n, nil_n, cons_n) = b.add_list();
    let (char_n, char_mk_n) = b.add_char(nat_n);
    let (str_n, str_mk_n) = b.add_string_mk(list_n, char_n);

    let nat_c = b.cnst(nat_n, &[]);
    let char_c = b.cnst(char_n, &[]);
    let str_c = b.cnst(str_n, &[]);
    let list_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);

    let char_of_nat_n = b.name(&["Char", "ofNat"]);
    b.add_def(
        char_of_nat_n,
        b.pi(&[nat_c], char_c),
        b.lam(&[nat_c], b.app(b.cnst(char_mk_n, &[]), &[b.bvar(0)])),
    );
    let str_of_list_n = b.name(&["String", "ofList"]);
    b.add_def(
        str_of_list_n,
        b.pi(&[list_char], str_c),
        b.lam(&[list_char], b.app(b.cnst(str_mk_n, &[]), &[b.bvar(0)])),
    );

    let nil_char = b.app(b.cnst(nil_n, &[LevelId::ZERO]), &[char_c]);
    let ch_a = b.app(b.cnst(char_of_nat_n, &[]), &[b.nat_u64(97)]);
    let list_a = b.app(b.cnst(cons_n, &[LevelId::ZERO]), &[char_c, ch_a, nil_char]);
    let lhs = b.proj(str_n, 0, b.lit_str("a"));
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_thm(
        b.name(&["ok_str_proj"]),
        b.app(eq_l1, &[list_char, lhs, list_a]),
        b.app(refl_l1, &[list_char, lhs]),
    );

    let arena = b.finish();
    assert!(
        matches!(check_strict(&arena), KernelOutcome::Accepted),
        "canonical string expansion must be accepted"
    );
}

/// Red-Before-Fix PoC #1: Under Lean 4.28 `String.ofByteArray`, an ill-typed
/// `def String.ofList (_ : List Char) : Fake := Fake.mk 0` MUST be rejected
/// instead of being spliced by `expand_literal(Val::Str)` into `Proj(String, 0, "a")`.
#[test]
fn forged_ill_typed_string_of_list_under_of_byte_array_rejected() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let (nat_n, _, _) = b.add_nat();
    let (list_n, _, _) = b.add_list();
    let (char_n, char_mk_n) = b.add_char(nat_n);
    let (str_n, ba_n) = b.add_string_of_byte_array();
    let (fake_n, fake_mk_n) = b.add_fake_box(nat_n);

    let nat_c = b.cnst(nat_n, &[]);
    let char_c = b.cnst(char_n, &[]);
    let ba_c = b.cnst(ba_n, &[]);
    let fake_c = b.cnst(fake_n, &[]);
    let list_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);

    b.add_def(
        b.name(&["Char", "ofNat"]),
        b.pi(&[nat_c], char_c),
        b.lam(&[nat_c], b.app(b.cnst(char_mk_n, &[]), &[b.bvar(0)])),
    );
    // Ill-typed `String.ofList`: returns `Fake`, NOT `String`!
    b.add_def(
        b.name(&["String", "ofList"]),
        b.pi(&[list_char], fake_c),
        b.lam(&[list_char], b.app(b.cnst(fake_mk_n, &[]), &[b.nat_u64(0)])),
    );

    let p_a = b.proj(str_n, 0, b.lit_str("a"));
    let p_b = b.proj(str_n, 0, b.lit_str("b"));
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_thm(
        b.name(&["boom_str_of_list"]),
        b.app(eq_l1, &[ba_c, p_a, p_b]),
        b.app(refl_l1, &[ba_c, p_a]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "ill-typed String.ofList under String.ofByteArray must be rejected, got {out:?}"
    );
}

/// Red-Before-Fix PoC #2: Under pre-4.28 `String.mk`, an ill-typed `String.ofList`
/// returning `Fake` MUST also be rejected when `expand_literal(Val::Str)` runs.
#[test]
fn forged_ill_typed_string_of_list_under_string_mk_rejected() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let (nat_n, _, _) = b.add_nat();
    let (list_n, _, _) = b.add_list();
    let (char_n, char_mk_n) = b.add_char(nat_n);
    let (str_n, _) = b.add_string_mk(list_n, char_n);
    let (fake_n, fake_mk_n) = b.add_fake_box(nat_n);

    let nat_c = b.cnst(nat_n, &[]);
    let char_c = b.cnst(char_n, &[]);
    let fake_c = b.cnst(fake_n, &[]);
    let list_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);

    b.add_def(
        b.name(&["Char", "ofNat"]),
        b.pi(&[nat_c], char_c),
        b.lam(&[nat_c], b.app(b.cnst(char_mk_n, &[]), &[b.bvar(0)])),
    );
    b.add_def(
        b.name(&["String", "ofList"]),
        b.pi(&[list_char], fake_c),
        b.lam(&[list_char], b.app(b.cnst(fake_mk_n, &[]), &[b.nat_u64(0)])),
    );

    let p_a = b.proj(str_n, 0, b.lit_str("a"));
    let p_b = b.proj(str_n, 0, b.lit_str("b"));
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_thm(
        b.name(&["boom_str_mk"]),
        b.app(eq_l1, &[list_char, p_a, p_b]),
        b.app(refl_l1, &[list_char, p_a]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "ill-typed String.ofList under String.mk must be rejected, got {out:?}"
    );
}

/// Red-Before-Fix PoC #3 (IND-205(e)): Checking a string literal BEFORE `Char.ofNat` is
/// declared MUST NOT prematurely cache `string_valid_after`, otherwise a later ill-typed
/// `def Char.ofNat : Nat -> Nat` bypasses `validate_string`.
#[test]
fn delayed_ill_typed_char_of_nat_cannot_bypass_cached_validate_string() {
    let b = Builder::new();
    let (nat_n, _, _) = b.add_nat();
    let (list_n, _, _) = b.add_list();
    let (char_n, _) = b.add_char(nat_n);
    let (str_n, _) = b.add_string_mk(list_n, char_n);

    let nat_c = b.cnst(nat_n, &[]);
    let str_c = b.cnst(str_n, &[]);

    // 1. Trigger `validate_string()` BEFORE `Char.ofNat` is declared.
    b.add_def(b.name(&["s0"]), str_c, b.lit_str("early"));

    // 2. Declare an ill-typed `Char.ofNat : Nat -> Nat` (NOT `Nat -> Char`).
    b.add_def(
        b.name(&["Char", "ofNat"]),
        b.pi(&[nat_c], nat_c),
        b.lam(&[nat_c], b.bvar(0)),
    );

    // 3. Check another string literal AFTER ill-typed `Char.ofNat` is in scope.
    b.add_def(b.name(&["s1"]), str_c, b.lit_str("late"));

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "delayed ill-typed Char.ofNat must be rejected after s0, got {out:?}"
    );
}

/// Red-Before-Fix PoC #4 (IND-205(a)): When `Nat` is NOT the canonical Lean 4 inductive
/// (`Nat.succ` is a `def` returning a constant), `equality.rs` MUST NOT strip `Nat.succ`
/// without `nat_canonical`, or `Eq.refl Nat (Nat.succ Nat.a)` falsely rejects
/// `Eq Nat (Nat.succ Nat.a) (Nat.succ Nat.b)`.
#[test]
fn non_canonical_nat_succ_stripping_must_require_nat_canonical() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let u_n = b.name(&["u"]);
    let lu = b.l_param(u_n);
    let sort_u = b.sort(lu);
    let type0 = b.type0();

    // Non-canonical `inductive Nat : Type 0 | a : Nat | b : Nat`
    let nat_n = b.name(&["Nat"]);
    let a_n = b.name(&["Nat", "a"]);
    let b_n = b.name(&["Nat", "b"]);
    let rec_n = b.name(&["Nat", "rec"]);
    let nat_c = b.cnst(nat_n, &[]);
    let a_c = b.cnst(a_n, &[]);
    let b_c = b.cnst(b_n, &[]);
    let mot = b.pi(&[nat_c], sort_u);
    let ma = b.app(b.bvar(0), &[a_c]);
    let mb = b.app(b.bvar(1), &[b_c]);
    let rec_ty = b.pi(&[mot, ma, mb, nat_c], b.app(b.bvar(3), &[b.bvar(0)]));
    let rhs_a = b.lam(&[mot, ma, mb], b.bvar(1));
    let rhs_b = b.lam(&[mot, ma, mb], b.bvar(0));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nat_n]),
            ctors: Box::new([a_n, b_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: a_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: b_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([u_n]),
            ty: rec_ty,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: a_n,
                    nfields: 0,
                    rhs: rhs_a,
                },
                RecursorRule {
                    ctor: b_n,
                    nfields: 0,
                    rhs: rhs_b,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let succ_n = b.name(&["Nat", "succ"]);
    b.add_def(succ_n, b.pi(&[nat_c], nat_c), b.lam(&[nat_c], a_c));
    let succ_c = b.cnst(succ_n, &[]);
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);

    // Proof is `Eq.refl Nat (Nat.succ Nat.a)` so defeq compares `Nat.succ Nat.a =?= Nat.succ Nat.b` directly!
    b.add_thm(
        b.name(&["succ_const_eq"]),
        b.app(
            eq_l1,
            &[nat_c, b.app(succ_c, &[a_c]), b.app(succ_c, &[b_c])],
        ),
        b.app(refl_l1, &[nat_c, b.app(succ_c, &[a_c])]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Accepted),
        "non-canonical Nat.succ must follow delta unfolding, got {out:?}"
    );
}

/// Red-Before-Fix PoC #5 (0-axiom `False` exploit via unguarded `Nat.zero`/`Nat.add`):
/// Under non-canonical `inductive Nat | zero | extra` + `def Nat.add _ _ := Nat.extra`,
/// unguarded `nat.rs` reduces `Nat.add Nat.zero Nat.zero` to `Small(0) ≡ Nat.zero`
/// while open `Nat.add x Nat.zero` unfolds to `Nat.extra`, proving `Eq Nat Nat.zero Nat.extra`
/// and `False` with ZERO axioms!
#[test]
fn non_canonical_nat_add_zero_cannot_prove_false_with_zero_axioms() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let u_n = b.name(&["u"]);
    let lu = b.l_param(u_n);
    let sort_u = b.sort(lu);
    let type0 = b.type0();
    let prop = b.prop();

    // `inductive True : Prop | intro : True` & `inductive False : Prop`
    let true_n = b.name(&["True"]);
    let true_intro_n = b.name(&["True", "intro"]);
    let true_rec_n = b.name(&["True", "rec"]);
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro_n, &[]);
    let t_mot = b.pi(&[true_c], sort_u);
    let t_min = b.app(b.bvar(0), &[true_intro_c]);
    let t_rec_ty = b.pi(&[t_mot, t_min, true_c], b.app(b.bvar(2), &[b.bvar(0)]));
    let t_rhs = b.lam(&[t_mot, t_min], b.bvar(0));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: true_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([true_n]),
            ctors: Box::new([true_intro_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: true_intro_n,
            level_params: Box::new([]),
            ty: true_c,
            indep_ind: true_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: true_rec_n,
            level_params: Box::new([u_n]),
            ty: t_rec_ty,
            all: Box::new([true_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: true_intro_n,
                nfields: 0,
                rhs: t_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );

    let false_n = b.name(&["False"]);
    let false_rec_n = b.name(&["False", "rec"]);
    let false_c = b.cnst(false_n, &[]);
    let f_mot = b.pi(&[false_c], sort_u);
    let f_rec_ty = b.pi(&[f_mot, false_c], b.app(b.bvar(1), &[b.bvar(0)]));
    b.push_inductive_block(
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
            name: false_rec_n,
            level_params: Box::new([u_n]),
            ty: f_rec_ty,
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

    // Non-canonical `inductive Nat : Type 0 | zero : Nat | extra : Nat`
    let nat_n = b.name(&["Nat"]);
    let zero_n = b.name(&["Nat", "zero"]);
    let extra_n = b.name(&["Nat", "extra"]);
    let nat_rec_n = b.name(&["Nat", "rec"]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(zero_n, &[]);
    let extra_c = b.cnst(extra_n, &[]);
    let mot = b.pi(&[nat_c], sort_u);
    let m0 = b.app(b.bvar(0), &[zero_c]);
    let me = b.app(b.bvar(1), &[extra_c]);
    let rec_ty = b.pi(&[mot, m0, me, nat_c], b.app(b.bvar(3), &[b.bvar(0)]));
    let rhs_0 = b.lam(&[mot, m0, me], b.bvar(1));
    let rhs_e = b.lam(&[mot, m0, me], b.bvar(0));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nat_n]),
            ctors: Box::new([zero_n, extra_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: zero_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: extra_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nat_rec_n,
            level_params: Box::new([u_n]),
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
                    rhs: rhs_0,
                },
                RecursorRule {
                    ctor: extra_n,
                    nfields: 0,
                    rhs: rhs_e,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `def Nat.add (_ _ : Nat) : Nat := Nat.extra`
    let add_n = b.name(&["Nat", "add"]);
    b.add_def(
        add_n,
        b.pi(&[nat_c, nat_c], nat_c),
        b.lam(&[nat_c, nat_c], extra_c),
    );
    let add_c = b.cnst(add_n, &[]);

    // `def isZero (n : Nat) : Prop := Nat.rec.{1} (fun _ => Prop) True False n`
    let is_zero_n = b.name(&["isZero"]);
    let nat_rec_1 = b.cnst(nat_rec_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_def(
        is_zero_n,
        b.pi(&[nat_c], prop),
        b.lam(
            &[nat_c],
            b.app(
                nat_rec_1,
                &[b.lam(&[nat_c], prop), true_c, false_c, b.bvar(0)],
            ),
        ),
    );
    let is_zero_c = b.cnst(is_zero_n, &[]);

    // 1. Open `h_open : (x : Nat) -> Eq Nat (Nat.add x Nat.zero) Nat.extra := fun x => Eq.refl Nat Nat.extra`
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    let eq_rec_01 = b.cnst(
        b.name(&["Eq", "rec"]),
        &[LevelId::ZERO, b.l_succ(LevelId::ZERO)],
    );
    let h_open_n = b.name(&["h_open"]);
    b.add_thm(
        h_open_n,
        b.pi(
            &[nat_c],
            b.app(eq_l1, &[nat_c, b.app(add_c, &[b.bvar(0), zero_c]), extra_c]),
        ),
        b.lam(&[nat_c], b.app(refl_l1, &[nat_c, extra_c])),
    );

    // 2. Closed `h_closed : Eq Nat (Nat.add Nat.zero Nat.zero) Nat.zero := Eq.refl Nat Nat.zero`
    //    (Exploits unguarded `nat.rs` reducing `Nat.add Nat.zero Nat.zero` -> `Small(0) ≡ Nat.zero`!)
    let h_closed_n = b.name(&["h_closed"]);
    b.add_thm(
        h_closed_n,
        b.app(eq_l1, &[nat_c, b.app(add_c, &[zero_c, zero_c]), zero_c]),
        b.app(refl_l1, &[nat_c, zero_c]),
    );

    // 3. Transport `True.intro : isZero (Nat.add Nat.zero Nat.zero)` along `h_open Nat.zero` to get `False`!
    //    Notice `isZero (Nat.add Nat.zero Nat.zero)` reduces via `h_closed`'s bug to `isZero Nat.zero ≡ True`,
    //    while `Eq.rec` motive `(fun n _ => isZero n)` transports it to `isZero Nat.extra ≡ False`!
    let add_0_0 = b.app(add_c, &[zero_c, zero_c]);
    let eq_mot = b.lam(
        &[nat_c, b.app(eq_l1, &[nat_c, add_0_0, b.bvar(0)])],
        b.app(is_zero_c, &[b.bvar(1)]),
    );
    let boom_val = b.app(
        eq_rec_01,
        &[
            nat_c,
            add_0_0,
            eq_mot,
            true_intro_c,
            extra_c,
            b.app(b.cnst(h_open_n, &[]), &[zero_c]),
        ],
    );
    b.add_thm(b.name(&["boom_false"]), false_c, boom_val);

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "0-axiom False via non-canonical Nat.add/Nat.zero MUST be rejected, got {out:?}"
    );
}

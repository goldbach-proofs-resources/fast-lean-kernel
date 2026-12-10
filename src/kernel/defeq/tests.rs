use super::*;
use crate::arena::intern::GlobalArena;
use crate::kernel::inductive::{InductiveMetadata, StructureEtaInfo};
use crate::types::{ConstructorInfo, InductiveInfo, LevelNode, RecursorInfo, RecursorRule};

fn finalize_arena(mut arena: GlobalArena, decls: Vec<Decl>) -> GlobalArena {
    for d in decls {
        arena.push_decl(d);
    }
    arena
}

fn setup_env<'a>(arena: &'a GlobalArena) -> (KernelEnv<'a>, TcState<'a>) {
    let mut env = KernelEnv::new(arena);
    for (i, d) in arena.decls.iter().enumerate() {
        env.registered
            .insert(d.name(), crate::types::DeclId(i as u32));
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
fn defeq_no_union_find_and_proof_irrelevance_prop_only() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);

    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_h1 = arena.intern_name_str(NameId::ANONYMOUS, "h1");
    let n_h2 = arena.intern_name_str(NameId::ANONYMOUS, "h2");
    let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
    let n_x1 = arena.intern_name_str(NameId::ANONYMOUS, "x1");
    let n_x2 = arena.intern_name_str(NameId::ANONYMOUS, "x2");

    let p_c = arena.intern_const(n_p, &[]);
    let t_c = arena.intern_const(n_t, &[]);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_p,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_h1,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_h2,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_t,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_x1,
                level_params: Box::new([]),
                ty: t_c,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_x2,
                level_params: Box::new([]),
                ty: t_c,
                is_unsafe: false,
            },
        ],
    );
    let (env, mut tc) = setup_env(&arena);

    let h1 = tc.pool.mk_const(n_h1, &[]);
    let h2 = tc.pool.mk_const(n_h2, &[]);
    let x1 = tc.pool.mk_const(n_x1, &[]);
    let x2 = tc.pool.mk_const(n_x2, &[]);

    // `P : Prop` => `h1 ≡ h2` (proof irrelevance)
    assert!(is_def_eq(&env, &mut tc, h1, h2).unwrap());
    // Order-independent exact pair cache hit for `(h2, h1)`
    assert!(is_def_eq(&env, &mut tc, h2, h1).unwrap());

    // `T : Type 0` (`105_proofIrrelevanceBad`) => `x1 ≢ x2`
    assert!(!is_def_eq(&env, &mut tc, x1, x2).unwrap());
}

#[test]
fn defeq_cheap_first_ctor_refutes_without_evaluating_expensive_arg() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_true = arena.intern_name_str(n_bool, "true");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "Pair");
    let n_pair_mk = arena.intern_name_str(n_pair, "mk");
    let n_slow = arena.intern_name_str(NameId::ANONYMOUS, "slowFn");
    let n_a = arena.intern_name_str(NameId::ANONYMOUS, "a");
    let n_b = arena.intern_name_str(NameId::ANONYMOUS, "b");

    let bool_c = arena.intern_const(n_bool, &[]);
    let pair_c = arena.intern_const(n_pair, &[]);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let pair_mk_inner = arena.intern_forall(nx, bool_c, pair_c, BinderInfo::Default);
    let pair_mk_ty = arena.intern_forall(nx, bool_c, pair_mk_inner, BinderInfo::Default);
    let slow_ty = arena.intern_forall(nx, bool_c, bool_c, BinderInfo::Default);
    let b0 = arena.intern_bvar(0);
    let slow_val = arena.intern_lam(nx, bool_c, b0, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_bool,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_true,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_false,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 1,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_pair,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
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
            name: n_slow,
            level_params: Box::new([]),
            ty: slow_ty,
            val: slow_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_slow]),
        },
        Decl::Axiom {
            name: n_a,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_b,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let pair_mk = tc.pool.mk_const(n_pair_mk, &[]);
    let t_c = tc.pool.mk_const(n_true, &[]);
    let f_c = tc.pool.mk_const(n_false, &[]);
    let slow_c = tc.pool.mk_const(n_slow, &[]);
    let a_c = tc.pool.mk_const(n_a, &[]);
    let b_c = tc.pool.mk_const(n_b, &[]);

    let slow_a = tc.pool.mk_app(slow_c, a_c);
    let slow_b = tc.pool.mk_app(slow_c, b_c);

    // Expensive arg `slow_a` vs `slow_b` is FIRST, cheap arg `false` vs `true` is LAST!
    let p1_a = tc.pool.mk_app(pair_mk, slow_a);
    let p1 = tc.pool.mk_app(p1_a, f_c);
    let p2_b = tc.pool.mk_app(pair_mk, slow_b);
    let p2 = tc.pool.mk_app(p2_b, t_c);
    assert!(!is_def_eq(&env, &mut tc, p1, p2).unwrap());

    // Verify `(slow_a, slow_b)` was NEVER even checked or cached in `defeq_cache`!
    let slow_key = if slow_a.0 <= slow_b.0 {
        (slow_a.0, slow_b.0)
    } else {
        (slow_b.0, slow_a.0)
    };
    assert!(tc.scratch.defeq_cache.get(&slow_key).is_none());
}

#[test]
fn defeq_k_like_checks_indices_strictly_defense_5() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);

    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_true = arena.intern_name_str(n_bool, "true");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
    let n_refl = arena.intern_name_str(n_eq, "refl");
    let n_rec = arena.intern_name_str(n_eq, "rec");
    let n_h_bad = arena.intern_name_str(NameId::ANONYMOUS, "hBad");
    let n_h_good = arena.intern_name_str(NameId::ANONYMOUS, "hGood");

    let bool_c = arena.intern_const(n_bool, &[]);
    let true_c = arena.intern_const(n_true, &[]);
    let false_c = arena.intern_const(n_false, &[]);
    let eq_c = arena.intern_const(n_eq, &[]);

    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let eq_ty_inner = arena.intern_forall(nx, bool_c, prop, BinderInfo::Default);
    let eq_ty = arena.intern_forall(nx, bool_c, eq_ty_inner, BinderInfo::Default);
    let b0 = arena.intern_bvar(0);
    let eq_a_tmp = arena.intern_app(eq_c, b0);
    let eq_a_a = arena.intern_app(eq_a_tmp, b0);
    let refl_ty = arena.intern_forall(nx, bool_c, eq_a_a, BinderInfo::Default);

    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);
    let b1 = arena.intern_bvar(1);
    let b3 = arena.intern_bvar(3);
    let eq_b1 = arena.intern_app(eq_c, b1);
    let eq_a_b = arena.intern_app(eq_b1, b0);
    let motive_inner = arena.intern_forall(nx, eq_a_b, sort_u, BinderInfo::Default);
    let motive_ty = arena.intern_forall(nx, bool_c, motive_inner, BinderInfo::Default);
    let refl_c = arena.intern_const(n_refl, &[]);
    let refl_a = arena.intern_app(refl_c, b1);
    let m_refl_0 = arena.intern_app(b0, b1);
    let m_refl_ty = arena.intern_app(m_refl_0, refl_a);
    let eq_b3 = arena.intern_app(eq_c, b3);
    let eq_a_b3 = arena.intern_app(eq_b3, b0);
    let res_0 = arena.intern_app(b3, b1);
    let res_ty = arena.intern_app(res_0, b0);
    let rec_t4 = arena.intern_forall(nx, eq_a_b3, res_ty, BinderInfo::Default);
    let rec_t3 = arena.intern_forall(nx, bool_c, rec_t4, BinderInfo::Default);
    let rec_t2 = arena.intern_forall(nx, m_refl_ty, rec_t3, BinderInfo::Default);
    let rec_t1 = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);
    let rec_ty = arena.intern_forall(nx, bool_c, rec_t1, BinderInfo::Default);
    let rule_l2 = arena.intern_lam(nx, m_refl_ty, b0, BinderInfo::Default);
    let rule_l1 = arena.intern_lam(nx, motive_ty, rule_l2, BinderInfo::Default);
    let rule_rhs = arena.intern_lam(nx, bool_c, rule_l1, BinderInfo::Default);

    let eq_t = arena.intern_app(eq_c, true_c);
    let eq_t_f = arena.intern_app(eq_t, false_c);
    let eq_t_t = arena.intern_app(eq_t, true_c);

    let decls = vec![
        Decl::Axiom {
            name: n_bool,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_true,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_false,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 1,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_eq,
            level_params: Box::new([]),
            ty: eq_ty,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_refl,
            level_params: Box::new([]),
            ty: refl_ty,
            indep_ind: n_eq,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_rec,
            level_params: Box::new([nu]),
            ty: rec_ty,
            all: Box::new([n_eq]),
            num_params: 1,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_refl,
                nfields: 0,
                rhs: rule_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_h_bad,
            level_params: Box::new([]),
            ty: eq_t_f,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_h_good,
            level_params: Box::new([]),
            ty: eq_t_t,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let rec_c = tc.pool.mk_const(n_rec, &[l1]);
    let eq_tc = tc.pool.mk_app(eq_c, true_c);
    let eq_tc_b0 = tc.pool.mk_app(eq_tc, b0);
    let motive_inner = tc.pool.mk_lam(nx, eq_tc_b0, bool_c, BinderInfo::Default);
    let motive = tc
        .pool
        .mk_lam(nx, bool_c, motive_inner, BinderInfo::Default);

    let rb1 = tc.pool.mk_app(rec_c, true_c);
    let rb2 = tc.pool.mk_app(rb1, motive);
    let rb3 = tc.pool.mk_app(rb2, true_c);
    let rb4 = tc.pool.mk_app(rb3, false_c);
    let h_bad_c = tc.pool.mk_const(n_h_bad, &[]);
    let rec_bad = tc.pool.mk_app(rb4, h_bad_c);
    assert!(!is_def_eq(&env, &mut tc, rec_bad, true_c).unwrap());

    let rg4 = tc.pool.mk_app(rb3, true_c);
    let h_good_c = tc.pool.mk_const(n_h_good, &[]);
    let rec_good = tc.pool.mk_app(rg4, h_good_c);
    assert!(is_def_eq(&env, &mut tc, rec_good, true_c).unwrap());
}

#[test]
fn defeq_structure_eta_and_lam_eta_and_positive_only_def_shortcut() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_unit = arena.intern_name_str(NameId::ANONYMOUS, "MyUnit");
    let n_unit_mk = arena.intern_name_str(n_unit, "mk");
    let n_u1 = arena.intern_name_str(NameId::ANONYMOUS, "u1");
    let n_u2 = arena.intern_name_str(NameId::ANONYMOUS, "u2");

    let n_fn = arena.intern_name_str(NameId::ANONYMOUS, "constTrue");
    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_true = arena.intern_name_str(n_bool, "true");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");

    let unit_c = arena.intern_const(n_unit, &[]);
    let bool_c = arena.intern_const(n_bool, &[]);
    let true_c = arena.intern_const(n_true, &[]);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let bool_to_bool = arena.intern_forall(nx, bool_c, bool_c, BinderInfo::Default);
    let const_true_val = arena.intern_lam(nx, bool_c, true_c, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_unit,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_unit_mk,
            level_params: Box::new([]),
            ty: unit_c,
            indep_ind: n_unit,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_u1,
            level_params: Box::new([]),
            ty: unit_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_u2,
            level_params: Box::new([]),
            ty: unit_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_bool,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_true,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_false,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        },
        Decl::Definition {
            name: n_fn,
            level_params: Box::new([]),
            ty: bool_to_bool,
            val: const_true_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_fn]),
        },
        Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: bool_to_bool,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_unit,
        InductiveMetadata {
            name: n_unit,
            level_params: Box::new([]),
            all: Box::new([n_unit]),
            ctors: Box::new([n_unit_mk]),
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
                ctor_name: Some(n_unit_mk),
                num_params: 0,
                num_fields: 0,
                is_unit_like: true,
            },
        },
    );

    let u1 = tc.pool.mk_const(n_u1, &[]);
    let u2 = tc.pool.mk_const(n_u2, &[]);
    assert!(is_def_eq(&env, &mut tc, u1, u2).unwrap());

    let f_c = tc.pool.mk_const(n_f, &[]);
    let b0 = tc.pool.mk_bvar(0);
    let f_b0 = tc.pool.mk_app(f_c, b0);
    let eta_f = tc.pool.mk_lam(nx, bool_c, f_b0, BinderInfo::Default);
    assert!(is_def_eq(&env, &mut tc, eta_f, f_c).unwrap());

    let fn_c = tc.pool.mk_const(n_fn, &[]);
    let false_c = tc.pool.mk_const(n_false, &[]);
    let f_true = tc.pool.mk_app(f_c, true_c);
    let f_false = tc.pool.mk_app(f_c, false_c);
    let lhs = tc.pool.mk_app(fn_c, f_true);
    let rhs = tc.pool.mk_app(fn_c, f_false);
    assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());
}

#[test]
fn defeq_deep_church_chain_no_stack_overflow() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idT");

    let t_c = arena.intern_const(n_t, &[]);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "v");
    let t_to_t = arena.intern_forall(nx, t_c, t_c, BinderInfo::Default);
    let b0 = arena.intern_bvar(0);
    let id_val = arena.intern_lam(nx, t_c, b0, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_t,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: t_to_t,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_x,
            level_params: Box::new([]),
            ty: t_c,
            is_unsafe: false,
        },
        Decl::Definition {
            name: n_id,
            level_params: Box::new([]),
            ty: t_to_t,
            val: id_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let f_c = tc.pool.mk_const(n_f, &[]);
    let x_c = tc.pool.mk_const(n_x, &[]);
    let id_c = tc.pool.mk_const(n_id, &[]);

    // Build two 10,000-deep right-nested Church chains differing only at the bottom (`x` vs `idT x`).
    let mut lhs = x_c;
    let mut rhs = tc.pool.mk_app(id_c, x_c);
    for _ in 0..10_000 {
        lhs = tc.pool.mk_app(f_c, lhs);
        rhs = tc.pool.mk_app(f_c, rhs);
    }
    assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());
}

#[test]
fn defeq_type_and_prop_singleton_rec_reduction() {
    // Test both:
    // 1. A `Prop` subsingleton with 1 `Prop` field (`can_elim_to_type = true`, `is_k = false`)
    //    eliminating into `Type` (`Sort 1`) on `Sub.mk p`.
    // 2. A `Type` singleton (`Sort 1`, 1 ctor, 0 fields, `is_k = false`) eliminating into `Type`
    //    on `Unit.mk`.
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_hp = arena.intern_name_str(NameId::ANONYMOUS, "hp");
    let n_sub = arena.intern_name_str(NameId::ANONYMOUS, "PropSub");
    let n_sub_mk = arena.intern_name_str(n_sub, "mk");
    let n_sub_rec = arena.intern_name_str(n_sub, "rec");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "a");

    let p_c = arena.intern_const(n_p, &[]);
    let hp_c = arena.intern_const(n_hp, &[]);
    let sub_c = arena.intern_const(n_sub, &[]);
    let sub_mk_c = arena.intern_const(n_sub_mk, &[]);
    let nat_c = arena.intern_const(n_nat, &[]);
    let x_c = arena.intern_const(n_x, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);

    let sub_mk_ty = arena.intern_forall(nx, p_c, sub_c, BinderInfo::Default);
    let motive_ty = arena.intern_forall(nx, sub_c, sort_u, BinderInfo::Default);
    let mk_b0 = arena.intern_app(sub_mk_c, b0);
    let m_mk_b0 = arena.intern_app(b1, mk_b0);
    let minor_ty = arena.intern_forall(nx, p_c, m_mk_b0, BinderInfo::Default);
    let m_b0 = arena.intern_app(b1, b0);
    let rec_t3 = arena.intern_forall(nx, sub_c, m_b0, BinderInfo::Default);
    let rec_t2 = arena.intern_forall(nx, minor_ty, rec_t3, BinderInfo::Default);
    let sub_rec_ty = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);

    // rule_rhs: fun motive minor (h : P) => minor h
    let app_mh = arena.intern_app(b1, b0);
    let r_l3 = arena.intern_lam(nx, p_c, app_mh, BinderInfo::Default);
    let r_l2 = arena.intern_lam(nx, minor_ty, r_l3, BinderInfo::Default);
    let sub_rule_rhs = arena.intern_lam(nx, motive_ty, r_l2, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_p,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_hp,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_x,
            level_params: Box::new([]),
            ty: nat_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_sub,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_sub_mk,
            level_params: Box::new([]),
            ty: sub_mk_ty,
            indep_ind: n_sub,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_sub_rec,
            level_params: Box::new([nu]),
            ty: sub_rec_ty,
            all: Box::new([n_sub]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_sub_mk,
                nfields: 1,
                rhs: sub_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let rec_c = tc.pool.mk_const(n_sub_rec, &[l1]);
    let motive = tc.pool.mk_lam(nx, sub_c, nat_c, BinderInfo::Default);
    let minor = tc.pool.mk_lam(nx, p_c, x_c, BinderInfo::Default);
    let major = tc.pool.mk_app(sub_mk_c, hp_c);
    let r1 = tc.pool.mk_app(rec_c, motive);
    let r2 = tc.pool.mk_app(r1, minor);
    let rec_app = tc.pool.mk_app(r2, major);
    assert!(is_def_eq(&env, &mut tc, rec_app, x_c).unwrap());
}

#[test]
fn defeq_rec_shortcut_congruence_and_fallback() {
    // Test:
    // 1. Positive `RecShortcutArgs` on `Nat.rec` with `LitNat(10_000_000)` and defeq args
    //    (`idN 0` vs `0`) succeeds in O(1) without unrolling 10M recursor steps.
    // 2. Fallback to `whnf_core` when `RecShortcutArgs` fails: `Nat.rec motive 0 step 2`
    //    vs `Nat.succ (Nat.succ 0)` when `step = fun _ ih => Nat.succ ih` reduces via fallback.
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_rec = arena.intern_name_str(n_nat, "rec");
    let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");

    let nat_c = arena.intern_const(n_nat, &[]);
    let zero_c = arena.intern_const(n_zero, &[]);
    let succ_c = arena.intern_const(n_succ, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);

    let succ_ty = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let motive_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
    let z_ty = arena.intern_app(b0, zero_c);
    let succ_b0 = arena.intern_app(succ_c, b0);
    let m_succ_b0 = arena.intern_app(b2, succ_b0);
    let m_b1 = arena.intern_app(b1, b0);
    let s_inner = arena.intern_forall(ny, m_b1, m_succ_b0, BinderInfo::Default);
    let s_ty = arena.intern_forall(nx, nat_c, s_inner, BinderInfo::Default);
    let m_b0 = arena.intern_app(b2, b0);
    let rec_t4 = arena.intern_forall(nx, nat_c, m_b0, BinderInfo::Default);
    let rec_t3 = arena.intern_forall(nx, s_ty, rec_t4, BinderInfo::Default);
    let rec_t2 = arena.intern_forall(nx, z_ty, rec_t3, BinderInfo::Default);
    let rec_ty = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);

    // zero rhs: fun motive z s => z
    let z_r3 = arena.intern_lam(nx, s_ty, b1, BinderInfo::Default);
    let z_r2 = arena.intern_lam(nx, z_ty, z_r3, BinderInfo::Default);
    let zero_rhs = arena.intern_lam(nx, motive_ty, z_r2, BinderInfo::Default);

    // succ rhs: fun motive z s k => s k (Nat.rec motive z s k)
    let rec_u = arena.intern_const(n_rec, &[lu]);
    let r_a1 = arena.intern_app(rec_u, b3);
    let r_a2 = arena.intern_app(r_a1, b2);
    let r_a3 = arena.intern_app(r_a2, b1);
    let r_a4 = arena.intern_app(r_a3, b0);
    let s_k = arena.intern_app(b1, b0);
    let s_app = arena.intern_app(s_k, r_a4);
    let s_r4 = arena.intern_lam(nx, nat_c, s_app, BinderInfo::Default);
    let s_r3 = arena.intern_lam(nx, s_ty, s_r4, BinderInfo::Default);
    let s_r2 = arena.intern_lam(nx, z_ty, s_r3, BinderInfo::Default);
    let succ_rhs = arena.intern_lam(nx, motive_ty, s_r2, BinderInfo::Default);

    let id_ty = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let id_val = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);

    let decls = vec![
        Decl::Inductive(InductiveInfo {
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
            ty: succ_ty,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_rec,
            level_params: Box::new([nu]),
            ty: rec_ty,
            all: Box::new([n_nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: n_zero,
                    nfields: 0,
                    rhs: zero_rhs,
                },
                RecursorRule {
                    ctor: n_succ,
                    nfields: 1,
                    rhs: succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_id,
            level_params: Box::new([]),
            ty: id_ty,
            val: id_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let rec_1 = tc.pool.mk_const(n_rec, &[l1]);
    let motive = tc.pool.mk_lam(nx, nat_c, nat_c, BinderInfo::Default);
    let succ_b0_pool = tc.pool.mk_app(succ_c, b0);
    let step_inner = tc.pool.mk_lam(ny, nat_c, succ_b0_pool, BinderInfo::Default);
    let step = tc.pool.mk_lam(nx, nat_c, step_inner, BinderInfo::Default);
    let id_c = tc.pool.mk_const(n_id, &[]);
    let lit_zero = tc.pool.mk_nat_u64(0);
    let id_zero = tc.pool.mk_app(id_c, lit_zero);
    let big_n = tc.pool.mk_nat_u64(10_000_000);

    let lhs1 = tc.pool.mk_app(rec_1, motive);
    let lhs2 = tc.pool.mk_app(lhs1, lit_zero);
    let lhs3 = tc.pool.mk_app(lhs2, step);
    let lhs = tc.pool.mk_app(lhs3, big_n);

    let rhs1 = tc.pool.mk_app(rec_1, motive);
    let rhs2 = tc.pool.mk_app(rhs1, id_zero);
    let rhs3 = tc.pool.mk_app(rhs2, step);
    let rhs = tc.pool.mk_app(rhs3, big_n);

    // Positive `RecShortcutArgs` O(1) congruence on `10_000_000`
    assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());

    // Fallback to `whnf_core` when `RecShortcutArgs` fails: `Nat.rec ... 0 step 2 =?= 2`
    let lit2 = tc.pool.mk_nat_u64(2);
    let f1 = tc.pool.mk_app(rec_1, motive);
    let f2 = tc.pool.mk_app(f1, lit_zero);
    let f3 = tc.pool.mk_app(f2, step);
    let rec_two = tc.pool.mk_app(f3, lit2);
    assert!(is_def_eq(&env, &mut tc, rec_two, lit2).unwrap());
}

#[test]
fn defeq_unit_like_eta_symmetric_under_recursor_type() {
    // Gate 2 regression test:
    // If `x : Bool.rec.{1} (fun _ => Type 0) MyUnit Nat Bool.true` and `y : MyUnit` (or `MyUnit.mk`),
    // `is_def_eq(x, y)` MUST NOT bail out before `whnf(ty1)` on `Decl::Recursor`, and both
    // `is_def_eq(x, MyUnit.mk)` / `is_def_eq(MyUnit.mk, x)` and `is_def_eq(x, y)` / `is_def_eq(y, x)`
    // must return `Ok(true)` symmetrically on the same `TcState` (no cache poisoning).
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let l2 = arena.intern_level(LevelNode::Succ(l1));
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_true = arena.intern_name_str(n_bool, "true");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_brec = arena.intern_name_str(n_bool, "rec");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_unit = arena.intern_name_str(NameId::ANONYMOUS, "MyUnit");
    let n_unit_mk = arena.intern_name_str(n_unit, "mk");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "b");

    let bool_c = arena.intern_const(n_bool, &[]);
    let true_c = arena.intern_const(n_true, &[]);
    let nat_c = arena.intern_const(n_nat, &[]);
    let unit_c = arena.intern_const(n_unit, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b3 = arena.intern_bvar(3);

    // Build `Bool.rec`
    let motive_ty = arena.intern_forall(nx, bool_c, sort_u, BinderInfo::Default);
    let t_ty = arena.intern_app(b0, true_c);
    let false_c = arena.intern_const(n_false, &[]);
    let f_ty = arena.intern_app(b1, false_c);
    let m_b0 = arena.intern_app(b3, b0);
    let rec_t4 = arena.intern_forall(nx, bool_c, m_b0, BinderInfo::Default);
    let rec_t3 = arena.intern_forall(nx, f_ty, rec_t4, BinderInfo::Default);
    let rec_t2 = arena.intern_forall(nx, t_ty, rec_t3, BinderInfo::Default);
    let brec_ty = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);

    // rhs_true: fun motive t f => t
    let rt_l3 = arena.intern_lam(nx, f_ty, b1, BinderInfo::Default);
    let rt_l2 = arena.intern_lam(nx, t_ty, rt_l3, BinderInfo::Default);
    let rhs_true = arena.intern_lam(nx, motive_ty, rt_l2, BinderInfo::Default);
    // rhs_false: fun motive t f => f
    let rf_l3 = arena.intern_lam(nx, f_ty, b0, BinderInfo::Default);
    let rf_l2 = arena.intern_lam(nx, t_ty, rf_l3, BinderInfo::Default);
    let rhs_false = arena.intern_lam(nx, motive_ty, rf_l2, BinderInfo::Default);

    // `x : Bool.rec.{2} (fun _ => Type 0) MyUnit Nat Bool.true`
    let brec_2 = arena.intern_const(n_brec, &[l2]);
    let rec_motive = arena.intern_lam(nx, bool_c, sort1, BinderInfo::Default);
    let r_a1 = arena.intern_app(brec_2, rec_motive);
    let r_a2 = arena.intern_app(r_a1, unit_c);
    let r_a3 = arena.intern_app(r_a2, nat_c);
    let x_ty = arena.intern_app(r_a3, true_c);

    let decls = vec![
        Decl::Inductive(InductiveInfo {
            name: n_bool,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_bool]),
            ctors: Box::new([n_true, n_false]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_true,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_false,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 1,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_brec,
            level_params: Box::new([nu]),
            ty: brec_ty,
            all: Box::new([n_bool]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: n_true,
                    nfields: 0,
                    rhs: rhs_true,
                },
                RecursorRule {
                    ctor: n_false,
                    nfields: 0,
                    rhs: rhs_false,
                },
            ]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Inductive(InductiveInfo {
            name: n_unit,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_unit]),
            ctors: Box::new([n_unit_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_unit_mk,
            level_params: Box::new([]),
            ty: unit_c,
            indep_ind: n_unit,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_x,
            level_params: Box::new([]),
            ty: x_ty,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_y,
            level_params: Box::new([]),
            ty: unit_c,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_unit,
        InductiveMetadata {
            name: n_unit,
            level_params: Box::new([]),
            all: Box::new([n_unit]),
            ctors: Box::new([n_unit_mk]),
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
                ctor_name: Some(n_unit_mk),
                num_params: 0,
                num_fields: 0,
                is_unit_like: true,
            },
        },
    );

    let x = tc.pool.mk_const(n_x, &[]);
    let y = tc.pool.mk_const(n_y, &[]);
    let unit_mk = tc.pool.mk_const(n_unit_mk, &[]);

    // Run `x` on the LEFT first so any premature bailout would poison `defeq_cache`!
    assert!(is_def_eq(&env, &mut tc, x, unit_mk).unwrap());
    assert!(is_def_eq(&env, &mut tc, unit_mk, x).unwrap());
    assert!(is_def_eq(&env, &mut tc, x, y).unwrap());
    assert!(is_def_eq(&env, &mut tc, y, x).unwrap());
}

#[test]
fn defeq_p4b_proj_shortcut_positive_and_fallback_to_reduction() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_nat_zero = arena.intern_name_str(n_nat, "zero");
    let n_nat_succ = arena.intern_name_str(n_nat, "succ");
    let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "Pair");
    let n_pair_mk = arena.intern_name_str(n_pair, "mk");
    let n_pair_fn = arena.intern_name_str(NameId::ANONYMOUS, "PairFn");
    let n_pair_fn_mk = arena.intern_name_str(n_pair_fn, "mk");
    let n_id_nat = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
    let n_id_pair = arena.intern_name_str(NameId::ANONYMOUS, "idPair");
    let n_id_pair_fn = arena.intern_name_str(NameId::ANONYMOUS, "idPairFn");
    let n_pair_a = arena.intern_name_str(NameId::ANONYMOUS, "pairA");
    let n_pair_b = arena.intern_name_str(NameId::ANONYMOUS, "pairB");
    let n_pair_fn_a = arena.intern_name_str(NameId::ANONYMOUS, "pairFnA");
    let n_pair_fn_b = arena.intern_name_str(NameId::ANONYMOUS, "pairFnB");
    let n_ax_pair = arena.intern_name_str(NameId::ANONYMOUS, "axPair");
    let n_ax_pair_fn = arena.intern_name_str(NameId::ANONYMOUS, "axPairFn");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let nat_c = arena.intern_const(n_nat, &[]);
    let pair_c = arena.intern_const(n_pair, &[]);
    let pair_mk_c = arena.intern_const(n_pair_mk, &[]);
    let pair_fn_c = arena.intern_const(n_pair_fn, &[]);
    let pair_fn_mk_c = arena.intern_const(n_pair_fn_mk, &[]);
    let b0 = arena.intern_bvar(0);

    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let pair_mk_inner = arena.intern_forall(nx, nat_c, pair_c, BinderInfo::Default);
    let pair_mk_ty = arena.intern_forall(nx, nat_c, pair_mk_inner, BinderInfo::Default);
    let pair_fn_mk_inner = arena.intern_forall(nx, nat_c, pair_fn_c, BinderInfo::Default);
    let pair_fn_mk_ty = arena.intern_forall(nx, nat_to_nat, pair_fn_mk_inner, BinderInfo::Default);

    let pair_to_pair = arena.intern_forall(nx, pair_c, pair_c, BinderInfo::Default);
    let pair_fn_to_pair_fn = arena.intern_forall(nx, pair_fn_c, pair_fn_c, BinderInfo::Default);
    let id_nat_val = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
    let id_pair_val = arena.intern_lam(nx, pair_c, b0, BinderInfo::Default);
    let id_pair_fn_val = arena.intern_lam(nx, pair_fn_c, b0, BinderInfo::Default);

    let lit7 = arena.intern_nat_u64(7);
    let lit1 = arena.intern_nat_u64(1);
    let lit2 = arena.intern_nat_u64(2);
    let id_nat_c_arena = arena.intern_const(n_id_nat, &[]);
    let id_nat_1 = arena.intern_app(id_nat_c_arena, lit1);
    let id_nat_2 = arena.intern_app(id_nat_c_arena, lit2);

    let pair_7 = arena.intern_app(pair_mk_c, lit7);
    let pair_7_1 = arena.intern_app(pair_7, id_nat_1);
    let pair_7_2 = arena.intern_app(pair_7, id_nat_2);
    let nat_id_lam = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
    let pair_fn_lam = arena.intern_app(pair_fn_mk_c, nat_id_lam);
    let pair_fn_1 = arena.intern_app(pair_fn_lam, lit1);
    let pair_fn_2 = arena.intern_app(pair_fn_lam, lit2);

    let decls = vec![
        Decl::Inductive(InductiveInfo {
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
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_nat_zero,
            level_params: Box::new([]),
            ty: nat_c,
            indep_ind: n_nat,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_nat_succ,
            level_params: Box::new([]),
            ty: nat_to_nat,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Inductive(InductiveInfo {
            name: n_pair,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_pair]),
            ctors: Box::new([n_pair_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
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
        Decl::Inductive(InductiveInfo {
            name: n_pair_fn,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_pair_fn]),
            ctors: Box::new([n_pair_fn_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_pair_fn_mk,
            level_params: Box::new([]),
            ty: pair_fn_mk_ty,
            indep_ind: n_pair_fn,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_id_nat,
            level_params: Box::new([]),
            ty: nat_to_nat,
            val: id_nat_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id_nat]),
        },
        Decl::Definition {
            name: n_id_pair,
            level_params: Box::new([]),
            ty: pair_to_pair,
            val: id_pair_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id_pair]),
        },
        Decl::Definition {
            name: n_id_pair_fn,
            level_params: Box::new([]),
            ty: pair_fn_to_pair_fn,
            val: id_pair_fn_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id_pair_fn]),
        },
        Decl::Definition {
            name: n_pair_a,
            level_params: Box::new([]),
            ty: pair_c,
            val: pair_7_1,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pair_a]),
        },
        Decl::Definition {
            name: n_pair_b,
            level_params: Box::new([]),
            ty: pair_c,
            val: pair_7_2,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pair_b]),
        },
        Decl::Definition {
            name: n_pair_fn_a,
            level_params: Box::new([]),
            ty: pair_fn_c,
            val: pair_fn_1,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pair_fn_a]),
        },
        Decl::Definition {
            name: n_pair_fn_b,
            level_params: Box::new([]),
            ty: pair_fn_c,
            val: pair_fn_2,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pair_fn_b]),
        },
        Decl::Axiom {
            name: n_ax_pair,
            level_params: Box::new([]),
            ty: pair_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_ax_pair_fn,
            level_params: Box::new([]),
            ty: pair_fn_c,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_pair,
        InductiveMetadata {
            name: n_pair,
            level_params: Box::new([]),
            all: Box::new([n_pair]),
            ctors: Box::new([n_pair_mk]),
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
                ctor_name: Some(n_pair_mk),
                num_params: 0,
                num_fields: 2,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_pair_fn,
        InductiveMetadata {
            name: n_pair_fn,
            level_params: Box::new([]),
            all: Box::new([n_pair_fn]),
            ctors: Box::new([n_pair_fn_mk]),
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
                ctor_name: Some(n_pair_fn_mk),
                num_params: 0,
                num_fields: 2,
                is_unit_like: false,
            },
        },
    );

    let id_nat_c = tc.pool.mk_const(n_id_nat, &[]);
    let id_pair_c = tc.pool.mk_const(n_id_pair, &[]);
    let id_pair_fn_c = tc.pool.mk_const(n_id_pair_fn, &[]);
    let pair_a_c = tc.pool.mk_const(n_pair_a, &[]);
    let pair_b_c = tc.pool.mk_const(n_pair_b, &[]);
    let pair_fn_a_c = tc.pool.mk_const(n_pair_fn_a, &[]);
    let pair_fn_b_c = tc.pool.mk_const(n_pair_fn_b, &[]);
    let ax_pair_c = tc.pool.mk_const(n_ax_pair, &[]);
    let ax_pair_fn_c = tc.pool.mk_const(n_ax_pair_fn, &[]);

    // 1. Positive `ProjShortcutArgs` on `(idPair axPair).0 =?= axPair.0`:
    //    proves equality in value space without calling `whnf` on either `Proj`
    //    and without reading back the intermediate sub-pair `(s1, axPair)`.
    let s1 = tc.pool.mk_app(id_pair_c, ax_pair_c);
    let p1 = tc.pool.mk_proj(n_pair, 0, s1);
    let p2 = tc.pool.mk_proj(n_pair, 0, ax_pair_c);
    assert!(is_def_eq(&env, &mut tc, p1, p2).unwrap());
    let p_key = if p1.0 <= p2.0 {
        (p1.0, p2.0)
    } else {
        (p2.0, p1.0)
    };
    let s_key = if s1.0 <= ax_pair_c.0 {
        (s1.0, ax_pair_c.0)
    } else {
        (ax_pair_c.0, s1.0)
    };
    assert_eq!(tc.scratch.defeq_cache.get(&p_key), Some(&true));
    assert!(tc.scratch.defeq_cache.get(&s_key).is_none());
    assert!(tc.scratch.whnf_cache.get(&p1.0).is_none());
    assert!(tc.scratch.whnf_cache.get(&p2.0).is_none());
    assert!(tc.scratch.whnf_cache.get(&s1.0).is_none());

    // 2. Positive `ProjShortcutArgs` with outer `args`:
    //    `((idPairFn axPairFn).0 (idNat 42)) =?= (axPairFn.0 42)`.
    let lit42 = tc.pool.mk_nat_u64(42);
    let id_42 = tc.pool.mk_app(id_nat_c, lit42);
    let id_pair_fn_a = tc.pool.mk_app(id_pair_fn_c, ax_pair_fn_c);
    let pf_head1 = tc.pool.mk_proj(n_pair_fn, 0, id_pair_fn_a);
    let pf_head2 = tc.pool.mk_proj(n_pair_fn, 0, ax_pair_fn_c);
    let pf_app1 = tc.pool.mk_app(pf_head1, id_42);
    let pf_app2 = tc.pool.mk_app(pf_head2, lit42);
    assert!(is_def_eq(&env, &mut tc, pf_app1, pf_app2).unwrap());
    assert!(tc.scratch.whnf_cache.get(&pf_head1.0).is_none());
    assert!(tc.scratch.whnf_cache.get(&pf_head2.0).is_none());

    // 3. Multi-field ctor-head skip (`proj-lazy-struct`): `pairA.0 =?= pairB.0` where
    //    `pairA = Pair.mk 7 (idNat 1)` and `pairB = Pair.mk 7 (idNat 2)` skips `ProjShortcutArgs`,
    //    reduces both `Proj`s to `7` (`true`), and NEVER compares `(idNat 1, idNat 2)`.
    let fb1 = tc.pool.mk_proj(n_pair, 0, pair_a_c);
    let fb2 = tc.pool.mk_proj(n_pair, 0, pair_b_c);
    assert!(is_def_eq(&env, &mut tc, fb1, fb2).unwrap());
    let discarded_key = if id_nat_1.0 <= id_nat_2.0 {
        (id_nat_1.0, id_nat_2.0)
    } else {
        (id_nat_2.0, id_nat_1.0)
    };
    assert!(tc.scratch.defeq_cache.get(&discarded_key).is_none());

    // 4. Multi-field ctor-head skip with outer `args`: `(pairFnA.0 42) =?= (pairFnB.0 42)`.
    let fa1_proj = tc.pool.mk_proj(n_pair_fn, 0, pair_fn_a_c);
    let fa2_proj = tc.pool.mk_proj(n_pair_fn, 0, pair_fn_b_c);
    let fa1 = tc.pool.mk_app(fa1_proj, lit42);
    let fa2 = tc.pool.mk_app(fa2_proj, lit42);
    assert!(is_def_eq(&env, &mut tc, fa1, fa2).unwrap());

    // 5. True `ProjShortcutArgs` false-fallback-to-reduction:
    //    `(idPair pairA).0 =?= (idPair pairB).0`: neither head reduces directly to `Pair.mk`,
    //    so `ProjShortcutArgs` runs, gets `false` on `idPair pairA =?= idPair pairB`,
    //    falls back to `ContinueLazyDelta`, reduces both `Proj`s to `7`, and returns `true`.
    let w1 = tc.pool.mk_app(id_pair_c, pair_a_c);
    let w2 = tc.pool.mk_app(id_pair_c, pair_b_c);
    let wb1 = tc.pool.mk_proj(n_pair, 0, w1);
    let wb2 = tc.pool.mk_proj(n_pair, 0, w2);
    assert!(is_def_eq(&env, &mut tc, wb1, wb2).unwrap());

    // 6. Truly unequal projection fields: `pairA.1 =?= pairB.1` (`1 ≢ 2`) returns `false`.
    let neq1 = tc.pool.mk_proj(n_pair, 1, pair_a_c);
    let neq2 = tc.pool.mk_proj(n_pair, 1, pair_b_c);
    assert!(!is_def_eq(&env, &mut tc, neq1, neq2).unwrap());
}

#[test]
fn defeq_p3b_is_ground_value_non_eta_ctor_app_and_nat_shortcut() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_add_impl = arena.intern_name_str(NameId::ANONYMOUS, "addImpl");
    let n_id_nat = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "MyPair");
    let n_pair_mk = arena.intern_name_str(n_pair, "mk");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "a");

    let nat_c = arena.intern_const(n_nat, &[]);
    let add_impl_c = arena.intern_const(n_add_impl, &[]);
    let pair_c = arena.intern_const(n_pair, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);

    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let pair_mk_inner = arena.intern_forall(nx, nat_c, pair_c, BinderInfo::Default);
    let pair_mk_ty = arena.intern_forall(nx, nat_c, pair_mk_inner, BinderInfo::Default);
    let add_body_0 = arena.intern_app(add_impl_c, b1);
    let add_body = arena.intern_app(add_body_0, b0);
    let add_val_inner = arena.intern_lam(nx, nat_c, add_body, BinderInfo::Default);
    let add_val = arena.intern_lam(nx, nat_c, add_val_inner, BinderInfo::Default);
    let id_val = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);

    let decls = vec![
        Decl::Inductive(InductiveInfo {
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
        Decl::Axiom {
            name: n_add_impl,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Definition {
            name: n_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            val: add_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_add]),
        },
        Decl::Definition {
            name: n_id_nat,
            level_params: Box::new([]),
            ty: nat_to_nat,
            val: id_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id_nat]),
        },
        Decl::Axiom {
            name: n_x,
            level_params: Box::new([]),
            ty: nat_c,
            is_unsafe: false,
        },
        Decl::Inductive(InductiveInfo {
            name: n_pair,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_pair]),
            ctors: Box::new([n_pair_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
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
    ];
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_nat,
        InductiveMetadata {
            name: n_nat,
            level_params: Box::new([]),
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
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
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_pair,
        InductiveMetadata {
            name: n_pair,
            level_params: Box::new([]),
            all: Box::new([n_pair]),
            ctors: Box::new([n_pair_mk]),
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
                ctor_name: Some(n_pair_mk),
                num_params: 0,
                num_fields: 2,
                is_unit_like: false,
            },
        },
    );

    let succ_c = tc.pool.mk_const(n_succ, &[]);
    let zero_c = tc.pool.mk_const(n_zero, &[]);
    let x_c = tc.pool.mk_const(n_x, &[]);
    let succ_x = tc.pool.mk_app(succ_c, x_c);
    assert!(is_ground_value(
        &env,
        &tc.pool,
        &tc.local_ctx,
        tc.decl_cutoff,
        zero_c
    ));
    assert!(is_ground_value(
        &env,
        &tc.pool,
        &tc.local_ctx,
        tc.decl_cutoff,
        succ_x
    ));

    // Structure-eta constructor application (`eligible == true`) is NOT a ground value.
    let pair_mk_c = tc.pool.mk_const(n_pair_mk, &[]);
    let pair_app_0 = tc.pool.mk_app(pair_mk_c, zero_c);
    let pair_app = tc.pool.mk_app(pair_app_0, x_c);
    assert!(!is_ground_value(
        &env,
        &tc.pool,
        &tc.local_ctx,
        tc.decl_cutoff,
        pair_app
    ));

    // `allow_shortcut` covers all 14 `nat_bin_op`s (e.g. `Nat.add` with non-cheap `idNat 1`).
    let add_c = tc.pool.mk_const(n_add, &[]);
    let id_nat_c = tc.pool.mk_const(n_id_nat, &[]);
    let lit1 = tc.pool.mk_nat_u64(1);
    let id_1 = tc.pool.mk_app(id_nat_c, lit1);

    // Non-eta constructor application with unfoldable `Definition` argument (`Nat.succ (idNat 1)`)
    // MUST NOT be treated as a ground value.
    let succ_def = tc.pool.mk_app(succ_c, id_1);
    assert!(!is_ground_value(
        &env,
        &tc.pool,
        &tc.local_ctx,
        tc.decl_cutoff,
        succ_def
    ));
    let lhs_0 = tc.pool.mk_app(add_c, id_1);
    let lhs = tc.pool.mk_app(lhs_0, x_c);
    let rhs_0 = tc.pool.mk_app(add_c, lit1);
    let rhs = tc.pool.mk_app(rhs_0, x_c);
    assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());
}

#[test]
fn defeq_p5b_delta_priority_non_rec_elim_wrapper() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_true = arena.intern_name_str(n_bool, "true");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_brec = arena.intern_name_str(n_bool, "rec");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_nrec = arena.intern_name_str(n_nat, "rec");
    let n_bool_cases_abbrev = arena.intern_name_str(NameId::ANONYMOUS, "boolCasesAbbrev");
    let n_ite_direct = arena.intern_name_str(NameId::ANONYMOUS, "myIteDirect");
    let n_ite_hop = arena.intern_name_str(NameId::ANONYMOUS, "myIteHop");
    let n_nat_wrap = arena.intern_name_str(NameId::ANONYMOUS, "myNatWrap");
    let n_plain_reg = arena.intern_name_str(NameId::ANONYMOUS, "plainReg");
    let n_plain_abbrev = arena.intern_name_str(NameId::ANONYMOUS, "plainAbbrev");
    let n_lazy_and = arena.intern_name_str(NameId::ANONYMOUS, "lazyAnd");
    let n_strict_both = arena.intern_name_str(NameId::ANONYMOUS, "strictBoth");
    let n_nested_strict = arena.intern_name_str(NameId::ANONYMOUS, "nestedStrict");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let bool_c = arena.intern_const(n_bool, &[]);
    let true_c = arena.intern_const(n_true, &[]);
    let nat_c = arena.intern_const(n_nat, &[]);
    let brec_1 = arena.intern_const(n_brec, &[l1]);
    let nrec_1 = arena.intern_const(n_nrec, &[l1]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);

    let bool_motive_ty = arena.intern_forall(nx, bool_c, sort1, BinderInfo::Default);
    let nat_motive_ty = arena.intern_forall(nx, nat_c, sort1, BinderInfo::Default);

    let mk_4lam = |arena: &mut GlobalArena, motive_ty: ExprId, scrut_ty: ExprId, head: ExprId| {
        let a1 = arena.intern_app(head, b3);
        let a2 = arena.intern_app(a1, b2);
        let a3 = arena.intern_app(a2, b1);
        let app = arena.intern_app(a3, b0);
        let l4 = arena.intern_lam(nx, scrut_ty, app, BinderInfo::Default);
        let l3 = arena.intern_lam(nx, nat_c, l4, BinderInfo::Default);
        let l2 = arena.intern_lam(nx, nat_c, l3, BinderInfo::Default);
        arena.intern_lam(nx, motive_ty, l2, BinderInfo::Default)
    };

    let wrap_t3 = arena.intern_forall(nx, bool_c, nat_c, BinderInfo::Default);
    let wrap_t2 = arena.intern_forall(nx, nat_c, wrap_t3, BinderInfo::Default);
    let wrap_t1 = arena.intern_forall(nx, nat_c, wrap_t2, BinderInfo::Default);
    let wrap_ty = arena.intern_forall(nx, bool_motive_ty, wrap_t1, BinderInfo::Default);

    let nat_wrap_t3 = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_wrap_t2 = arena.intern_forall(nx, nat_c, nat_wrap_t3, BinderInfo::Default);
    let nat_wrap_t1 = arena.intern_forall(nx, nat_c, nat_wrap_t2, BinderInfo::Default);
    let nat_wrap_ty = arena.intern_forall(nx, nat_motive_ty, nat_wrap_t1, BinderInfo::Default);

    let abbrev_cases_val = mk_4lam(&mut arena, bool_motive_ty, bool_c, brec_1);
    let abbrev_cases_c = arena.intern_const(n_bool_cases_abbrev, &[]);
    let ite_direct_val = mk_4lam(&mut arena, bool_motive_ty, bool_c, brec_1);
    let ite_hop_val = mk_4lam(&mut arena, bool_motive_ty, bool_c, abbrev_cases_c);
    let nat_wrap_val = mk_4lam(&mut arena, nat_motive_ty, nat_c, nrec_1);

    let false_c = arena.intern_const(n_false, &[]);
    let motive = arena.intern_lam(nx, bool_c, bool_c, BinderInfo::Default);
    let mut make_binary = |head, left_branch, right_branch, major| {
        let e = arena.intern_app(head, motive);
        let e = arena.intern_app(e, left_branch);
        let e = arena.intern_app(e, right_branch);
        arena.intern_app(e, major)
    };
    let lazy_body = make_binary(brec_1, false_c, b0, b1);
    let strict_body = make_binary(brec_1, b0, b0, b1);
    let nested_branch = make_binary(brec_1, false_c, true_c, b0);
    let nested_body = make_binary(abbrev_cases_c, nested_branch, nested_branch, b1);
    let binary_ty_1 = arena.intern_forall(nx, bool_c, bool_c, BinderInfo::Default);
    let binary_ty = arena.intern_forall(nx, bool_c, binary_ty_1, BinderInfo::Default);
    let mut binary_defs = Vec::new();
    for (name, body) in [
        (n_lazy_and, lazy_body),
        (n_strict_both, strict_body),
        (n_nested_strict, nested_body),
    ] {
        let inner = arena.intern_lam(nx, bool_c, body, BinderInfo::Default);
        let val = arena.intern_lam(nx, bool_c, inner, BinderInfo::Default);
        binary_defs.push(Decl::Definition {
            name,
            level_params: Box::new([]),
            ty: binary_ty,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([name]),
        });
    }

    let mut decls = vec![
        Decl::Inductive(InductiveInfo {
            name: n_bool,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_bool]),
            ctors: Box::new([n_false, n_true]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_true,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 1,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_false,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_brec,
            level_params: Box::new([nu]),
            ty: sort_u,
            all: Box::new([n_bool]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Inductive(InductiveInfo {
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
            ty: nat_c,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_nrec,
            level_params: Box::new([nu]),
            ty: sort_u,
            all: Box::new([n_nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_bool_cases_abbrev,
            level_params: Box::new([]),
            ty: wrap_ty,
            val: abbrev_cases_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_bool_cases_abbrev]),
        },
        Decl::Definition {
            name: n_ite_direct,
            level_params: Box::new([]),
            ty: wrap_ty,
            val: ite_direct_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_ite_direct]),
        },
        Decl::Definition {
            name: n_ite_hop,
            level_params: Box::new([]),
            ty: wrap_ty,
            val: ite_hop_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_ite_hop]),
        },
        Decl::Definition {
            name: n_nat_wrap,
            level_params: Box::new([]),
            ty: nat_wrap_ty,
            val: nat_wrap_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_nat_wrap]),
        },
        Decl::Definition {
            name: n_plain_reg,
            level_params: Box::new([]),
            ty: bool_c,
            val: true_c,
            hints: ReducibilityHints::Regular(100),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_plain_reg]),
        },
        Decl::Definition {
            name: n_plain_abbrev,
            level_params: Box::new([]),
            ty: bool_c,
            val: true_c,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_plain_abbrev]),
        },
    ];
    decls.extend(binary_defs);
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_bool,
        InductiveMetadata {
            name: n_bool,
            level_params: Box::new([]),
            all: Box::new([n_bool]),
            ctors: Box::new([n_false, n_true]),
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
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_nat,
        InductiveMetadata {
            name: n_nat,
            level_params: Box::new([]),
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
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
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );

    let arg = tc.pool.mk_nat_u64(0);
    let mk_4app = |pool: &mut ExprPool<'_>, name: NameId| {
        let c = pool.mk_const(name, &[]);
        let a1 = pool.mk_app(c, arg);
        let a2 = pool.mk_app(a1, arg);
        let a3 = pool.mk_app(a2, arg);
        pool.mk_app(a3, arg)
    };

    let sat_direct = mk_4app(&mut tc.pool, n_ite_direct);
    let sat_hop = mk_4app(&mut tc.pool, n_ite_hop);
    let ite_direct_c = tc.pool.mk_const(n_ite_direct, &[]);
    let unsat_1 = tc.pool.mk_app(ite_direct_c, arg);
    let unsat_direct = tc.pool.mk_app(unsat_1, arg);
    let sat_nat = mk_4app(&mut tc.pool, n_nat_wrap);
    let plain_reg = tc.pool.mk_const(n_plain_reg, &[]);
    let plain_abbrev = tc.pool.mk_const(n_plain_abbrev, &[]);

    let p_abbrev = delta_priority(&env, &tc.pool, tc.decl_cutoff, plain_abbrev);
    let p_direct = delta_priority(&env, &tc.pool, tc.decl_cutoff, sat_direct);
    let p_hop = delta_priority(&env, &tc.pool, tc.decl_cutoff, sat_hop);
    let p_unsat = delta_priority(&env, &tc.pool, tc.decl_cutoff, unsat_direct);
    let p_nat = delta_priority(&env, &tc.pool, tc.decl_cutoff, sat_nat);
    let p_reg = delta_priority(&env, &tc.pool, tc.decl_cutoff, plain_reg);

    assert_eq!(p_abbrev, Some((3, u32::MAX, 1)));
    assert_eq!(p_direct, Some((3, u32::MAX - 1, 1)));
    assert_eq!(p_hop, Some((3, u32::MAX - 1, 1)));
    assert_eq!(p_unsat, Some((2, 0, 1)));
    assert_eq!(p_nat, Some((2, 0, 1)));
    assert_eq!(p_reg, Some((2, 100, 1)));
    let false_arg = tc.pool.mk_const(n_false, &[]);
    let true_arg = tc.pool.mk_const(n_true, &[]);
    let unknown_arg = tc.pool.mk_fvar(FVarId(777));
    for (name, args, expected) in [
        (n_lazy_and, [false_arg, unknown_arg], 1),
        (n_lazy_and, [true_arg, unknown_arg], 3),
        (n_lazy_and, [unknown_arg, unknown_arg], 3),
        (n_strict_both, [false_arg, unknown_arg], 3),
        (n_nested_strict, [false_arg, unknown_arg], 3),
    ] {
        let did = env.get_registered(tc.decl_cutoff, name).unwrap();
        assert_eq!(
            elim_wrapper_used_mask(&env, &tc.pool, tc.decl_cutoff, did, &args),
            expected
        );
    }
    let and_c = tc.pool.mk_const(n_lazy_and, &[]);
    let nested_0 = tc.pool.mk_app(and_c, false_arg);
    let nested_false = tc.pool.mk_app(nested_0, unknown_arg);
    let did = env.get_registered(tc.decl_cutoff, n_lazy_and).unwrap();
    assert_eq!(
        elim_wrapper_used_mask(
            &env,
            &tc.pool,
            tc.decl_cutoff,
            did,
            &[nested_false, unknown_arg]
        ),
        1
    );
    assert!(p_abbrev > p_direct);
    assert!(p_direct > p_reg);
    assert!(p_hop > p_reg);
}

#[test]
fn defeq_elim_wrapper_used_mask_val_closures_and_short_circuit() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_true = arena.intern_name_str(n_bool, "true");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_brec = arena.intern_name_str(n_bool, "rec");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_and = arena.intern_name_str(NameId::ANONYMOUS, "lazyAnd");
    let n_other = arena.intern_name_str(NameId::ANONYMOUS, "otherBool");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let bool_c = arena.intern_const(n_bool, &[]);
    let true_c = arena.intern_const(n_true, &[]);
    let false_c = arena.intern_const(n_false, &[]);
    let nat_c = arena.intern_const(n_nat, &[]);
    let brec_1 = arena.intern_const(n_brec, &[l1]);

    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b3 = arena.intern_bvar(3);
    let bool_mot_ty = arena.intern_forall(nx, bool_c, sort_u, BinderInfo::Default);
    let m_false_ty = arena.intern_app(b0, false_c);
    let m_true_ty = arena.intern_app(b1, true_c);
    let ret_ty = arena.intern_app(b3, b0);
    let rec_ty_3 = arena.intern_forall(nx, bool_c, ret_ty, BinderInfo::Default);
    let rec_ty_2 = arena.intern_forall(nx, m_true_ty, rec_ty_3, BinderInfo::Default);
    let rec_ty_1 = arena.intern_forall(nx, m_false_ty, rec_ty_2, BinderInfo::Default);
    let rec_ty = arena.intern_forall(nx, bool_mot_ty, rec_ty_1, BinderInfo::Default);
    let rhs_false = {
        let l = arena.intern_lam(nx, m_true_ty, b1, BinderInfo::Default);
        let l = arena.intern_lam(nx, m_false_ty, l, BinderInfo::Default);
        arena.intern_lam(nx, bool_mot_ty, l, BinderInfo::Default)
    };
    let rhs_true = {
        let l = arena.intern_lam(nx, m_true_ty, b0, BinderInfo::Default);
        let l = arena.intern_lam(nx, m_false_ty, l, BinderInfo::Default);
        arena.intern_lam(nx, bool_mot_ty, l, BinderInfo::Default)
    };
    let motive = arena.intern_lam(nx, bool_c, bool_c, BinderInfo::Default);
    let and_body = {
        let e = arena.intern_app(brec_1, motive);
        let e = arena.intern_app(e, false_c);
        let e = arena.intern_app(e, b0);
        arena.intern_app(e, b1)
    };
    let and_inner = arena.intern_lam(nx, bool_c, and_body, BinderInfo::Default);
    let and_val = arena.intern_lam(nx, bool_c, and_inner, BinderInfo::Default);
    let and_ty_1 = arena.intern_forall(nx, bool_c, bool_c, BinderInfo::Default);
    let and_ty = arena.intern_forall(nx, bool_c, and_ty_1, BinderInfo::Default);
    let nat_to_bool = arena.intern_forall(nx, nat_c, bool_c, BinderInfo::Default);

    // Chain of 80 Regular definitions to detect eager expansion on dead branches.
    let mut chain_names = Vec::with_capacity(80);
    for i in 0..80 {
        chain_names.push(arena.intern_name_str(NameId::ANONYMOUS, &format!("chain_{i}")));
    }

    let mut decls = vec![
        Decl::Inductive(InductiveInfo {
            name: n_bool,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_bool]),
            ctors: Box::new([n_false, n_true]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_true,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 1,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_false,
            level_params: Box::new([]),
            ty: bool_c,
            indep_ind: n_bool,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_brec,
            level_params: Box::new([nu]),
            ty: rec_ty,
            all: Box::new([n_bool]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: n_false,
                    nfields: 0,
                    rhs: rhs_false,
                },
                RecursorRule {
                    ctor: n_true,
                    nfields: 0,
                    rhs: rhs_true,
                },
            ]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_other,
            level_params: Box::new([]),
            ty: nat_to_bool,
            is_unsafe: false,
        },
        Decl::Definition {
            name: n_and,
            level_params: Box::new([]),
            ty: and_ty,
            val: and_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_and]),
        },
    ];

    let other_c = arena.intern_const(n_other, &[]);
    let other_b0 = arena.intern_app(other_c, b0);
    for (idx, &cname) in chain_names.iter().enumerate() {
        let body = if idx == 0 {
            other_b0
        } else {
            let prev_c = arena.intern_const(chain_names[idx - 1], &[]);
            arena.intern_app(prev_c, b0)
        };
        let val = arena.intern_lam(nx, nat_c, body, BinderInfo::Default);
        decls.push(Decl::Definition {
            name: cname,
            level_params: Box::new([]),
            ty: nat_to_bool,
            val,
            hints: ReducibilityHints::Regular(idx as u32 + 2),
            safety: DefinitionSafety::Safe,
            all: Box::new([cname]),
        });
    }

    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);
    env.ind_metas.insert(
        n_bool,
        InductiveMetadata {
            name: n_bool,
            level_params: Box::new([]),
            all: Box::new([n_bool]),
            ctors: Box::new([n_false, n_true]),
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
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );

    let and_did = env.get_registered(tc.decl_cutoff, n_and).unwrap();
    let fv = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let fv_val = whnf::intern_val(
        &mut tc,
        whnf::NbeVal::NeutralFVar {
            fvar: fv,
            spine: whnf::EMPTY_SPINE,
        },
    );
    let non_empty_env = whnf::intern_env(&mut tc, fv_val, whnf::EMPTY_ENV, 1);

    let false_closed_val = whnf::intern_expr_to_val(&env, &mut tc, false_c).unwrap();
    let false_closure_val = whnf::intern_thunk_with_env(
        &env,
        &mut tc,
        false_c,
        non_empty_env,
        1,
        whnf::EMPTY_LEVEL_SUBST,
    )
    .unwrap();
    let true_closure_val = whnf::intern_thunk_with_env(
        &env,
        &mut tc,
        true_c,
        non_empty_env,
        1,
        whnf::EMPTY_LEVEL_SUBST,
    )
    .unwrap();

    let and_c = tc.pool.mk_const(n_and, &[]);
    let app_false_b0 = {
        let a0 = tc.pool.mk_app(and_c, false_c);
        tc.pool.mk_app(a0, b0)
    };
    let nested_false_closure = whnf::intern_thunk_with_env(
        &env,
        &mut tc,
        app_false_b0,
        non_empty_env,
        1,
        whnf::EMPTY_LEVEL_SUBST,
    )
    .unwrap();

    let env_with_false = whnf::intern_env(&mut tc, false_closed_val, non_empty_env, 2);
    let app_b1_b0 = {
        let a0 = tc.pool.mk_app(and_c, b1);
        tc.pool.mk_app(a0, b0)
    };
    let captured_false_closure = whnf::intern_thunk_with_env(
        &env,
        &mut tc,
        app_b1_b0,
        env_with_false,
        2,
        whnf::EMPTY_LEVEL_SUBST,
    )
    .unwrap();

    let sp_false = whnf::intern_spine(&mut tc, false_closure_val, whnf::EMPTY_SPINE);
    let sp_false_fv = whnf::intern_spine(&mut tc, fv_val, sp_false);
    let lazy_const_false = whnf::intern_val(
        &mut tc,
        whnf::NbeVal::ConstLazy {
            name: n_and,
            levels: whnf::EMPTY_LEVEL_SLICE,
            spine: sp_false_fv,
        },
    );
    let sp_true = whnf::intern_spine(&mut tc, true_closure_val, whnf::EMPTY_SPINE);
    let sp_true_fv = whnf::intern_spine(&mut tc, fv_val, sp_true);
    let lazy_const_true = whnf::intern_val(
        &mut tc,
        whnf::NbeVal::ConstLazy {
            name: n_and,
            levels: whnf::EMPTY_LEVEL_SLICE,
            spine: sp_true_fv,
        },
    );

    assert_eq!(
        heuristics::elim_wrapper_used_mask_val(&env, &tc, and_did, &[false_closure_val, fv_val]),
        1
    );
    assert_eq!(
        heuristics::elim_wrapper_used_mask_val(&env, &tc, and_did, &[nested_false_closure, fv_val]),
        1
    );
    assert_eq!(
        heuristics::elim_wrapper_used_mask_val(
            &env,
            &tc,
            and_did,
            &[captured_false_closure, fv_val]
        ),
        1
    );
    assert_eq!(
        heuristics::elim_wrapper_used_mask_val(&env, &tc, and_did, &[lazy_const_false, fv_val]),
        1
    );
    assert_eq!(
        heuristics::elim_wrapper_used_mask_val(&env, &tc, and_did, &[true_closure_val, fv_val]),
        3
    );
    assert_eq!(
        heuristics::elim_wrapper_used_mask_val(&env, &tc, and_did, &[lazy_const_true, fv_val]),
        3
    );

    // End-to-end `is_def_eq` under binder: `false && chain_79 p` == `false && other p`
    // MUST short-circuit without unfolding `chain_79` (bounded `nbe.vals.len()` growth).
    let chain_top_c = tc.pool.mk_const(*chain_names.last().unwrap(), &[]);
    let chain_b0 = tc.pool.mk_app(chain_top_c, b0);
    let distinct_c = tc.pool.mk_const(n_and, &[]);
    let lhs_false_body = {
        let a0 = tc.pool.mk_app(and_c, false_c);
        tc.pool.mk_app(a0, chain_b0)
    };
    let rhs_false_body = {
        let a0 = tc.pool.mk_app(and_c, false_c);
        tc.pool.mk_app(a0, other_b0)
    };
    let lhs_false_lam = tc
        .pool
        .mk_lam(nx, nat_c, lhs_false_body, BinderInfo::Default);
    let rhs_false_lam = tc
        .pool
        .mk_lam(nx, nat_c, rhs_false_body, BinderInfo::Default);

    let allocs_before = tc.nbe.allocations();
    assert!(is_def_eq(&env, &mut tc, lhs_false_lam, rhs_false_lam).unwrap());
    let allocs_delta = tc.nbe.allocations() - allocs_before;
    assert!(
        allocs_delta < 80,
        "false && chain_79 must short-circuit without expanding 80-deep chain (allocs_delta={allocs_delta})"
    );

    // Nested `lazyAnd (lazyAnd false (other p)) (chain_79 p)` == `lazyAnd (lazyAnd false (other p)) (other p)`.
    let nested_false_expr = {
        let a0 = tc.pool.mk_app(distinct_c, false_c);
        tc.pool.mk_app(a0, other_b0)
    };
    let lhs_nested = {
        let a0 = tc.pool.mk_app(and_c, nested_false_expr);
        tc.pool.mk_app(a0, chain_b0)
    };
    let rhs_nested = {
        let a0 = tc.pool.mk_app(and_c, nested_false_expr);
        tc.pool.mk_app(a0, other_b0)
    };
    let lhs_nested_lam = tc.pool.mk_lam(nx, nat_c, lhs_nested, BinderInfo::Default);
    let rhs_nested_lam = tc.pool.mk_lam(nx, nat_c, rhs_nested, BinderInfo::Default);
    assert!(is_def_eq(&env, &mut tc, lhs_nested_lam, rhs_nested_lam).unwrap());

    // Negative test: `true && (chain_79 p)` != `true && false` (MUST NOT falsely short-circuit!).
    let lhs_true_body = {
        let a0 = tc.pool.mk_app(and_c, true_c);
        tc.pool.mk_app(a0, chain_b0)
    };
    let rhs_true_body = {
        let a0 = tc.pool.mk_app(and_c, true_c);
        tc.pool.mk_app(a0, false_c)
    };
    let lhs_true_lam = tc
        .pool
        .mk_lam(nx, nat_c, lhs_true_body, BinderInfo::Default);
    let rhs_true_lam = tc
        .pool
        .mk_lam(nx, nat_c, rhs_true_body, BinderInfo::Default);
    assert!(
        !is_def_eq(&env, &mut tc, lhs_true_lam, rhs_true_lam).unwrap(),
        "true && chain_79 p must NOT falsely short-circuit against true && false"
    );
}

#[test]
fn defeq_proj_hadd_reduces_before_nat_add_delta() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let l2 = arena.intern_level(LevelNode::Succ(l1));
    let sort2 = arena.intern_sort(l2);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_add_trap = arena.intern_name_str(NameId::ANONYMOUS, "addTrap");
    let n_add_impl = arena.intern_name_str(NameId::ANONYMOUS, "addImpl");
    let n_id_nat = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_cls_add = arena.intern_name_str(NameId::ANONYMOUS, "Add");
    let n_cls_add_mk = arena.intern_name_str(n_cls_add, "mk");
    let n_hadd = arena.intern_name_str(NameId::ANONYMOUS, "HAdd");
    let n_hadd_mk = arena.intern_name_str(n_hadd, "mk");
    let n_inst_add_nat = arena.intern_name_str(NameId::ANONYMOUS, "instAddNat");
    let n_inst_hadd = arena.intern_name_str(NameId::ANONYMOUS, "instHAdd");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "a");

    let nat_c = arena.intern_const(n_nat, &[]);
    let zero_c = arena.intern_const(n_zero, &[]);
    let succ_c = arena.intern_const(n_succ, &[]);
    let add_c = arena.intern_const(n_add, &[]);
    let add_trap_c = arena.intern_const(n_add_trap, &[]);
    let add_impl_c = arena.intern_const(n_add_impl, &[]);
    let cls_add_c = arena.intern_const(n_cls_add, &[]);
    let cls_add_mk_c = arena.intern_const(n_cls_add_mk, &[]);
    let hadd_c = arena.intern_const(n_hadd, &[]);
    let hadd_mk_c = arena.intern_const(n_hadd_mk, &[]);
    let inst_add_nat_c = arena.intern_const(n_inst_add_nat, &[]);

    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);

    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);

    // `addImpl : Nat -> Nat -> Nat` (Axiom), `addTrap := fun a b => addImpl a b`,
    // `Nat.add := fun a b => addTrap a b` (`Regular(1)`).
    let impl_app0 = arena.intern_app(add_impl_c, b1);
    let impl_app = arena.intern_app(impl_app0, b0);
    let trap_val0 = arena.intern_lam(nx, nat_c, impl_app, BinderInfo::Default);
    let trap_val = arena.intern_lam(nx, nat_c, trap_val0, BinderInfo::Default);

    let trap_app0 = arena.intern_app(add_trap_c, b1);
    let trap_app = arena.intern_app(trap_app0, b0);
    let add_val0 = arena.intern_lam(nx, nat_c, trap_app, BinderInfo::Default);
    let add_val = arena.intern_lam(nx, nat_c, add_val0, BinderInfo::Default);

    let id_val = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
    let x_val = arena.intern_app(succ_c, zero_c);

    // `Add : Type -> Type`, `Add.mk : (α : Type) -> (α -> α -> α) -> Add α`
    let add_cls_ty = arena.intern_forall(nx, sort1, sort1, BinderInfo::Default);
    let b0_to_b0 = arena.intern_forall(nx, b1, b2, BinderInfo::Default);
    let b0_2_to_b0 = arena.intern_forall(nx, b0, b0_to_b0, BinderInfo::Default);
    let add_b1 = arena.intern_app(cls_add_c, b1);
    let cls_add_mk_inner = arena.intern_forall(nx, b0_2_to_b0, add_b1, BinderInfo::Default);
    let cls_add_mk_ty = arena.intern_forall(nx, sort1, cls_add_mk_inner, BinderInfo::Default);

    // `HAdd : Type -> Type -> Type -> Type`
    let hadd_t2 = arena.intern_forall(nx, sort1, sort1, BinderInfo::Default);
    let hadd_t1 = arena.intern_forall(nx, sort1, hadd_t2, BinderInfo::Default);
    let hadd_ty = arena.intern_forall(nx, sort1, hadd_t1, BinderInfo::Default);

    // `HAdd.mk : (α β γ : Type) -> (α -> β -> γ) -> HAdd α β γ`
    let b3_b2_b1 = arena.intern_forall(nx, b2, b2, BinderInfo::Default);
    let hfn_ty = arena.intern_forall(nx, b2, b3_b2_b1, BinderInfo::Default);
    let hadd_a0 = arena.intern_app(hadd_c, b3);
    let hadd_a1 = arena.intern_app(hadd_a0, b2);
    let hadd_a2 = arena.intern_app(hadd_a1, b1);
    let hadd_mk_t3 = arena.intern_forall(nx, hfn_ty, hadd_a2, BinderInfo::Default);
    let hadd_mk_t2 = arena.intern_forall(nx, sort1, hadd_mk_t3, BinderInfo::Default);
    let hadd_mk_t1 = arena.intern_forall(nx, sort1, hadd_mk_t2, BinderInfo::Default);
    let hadd_mk_ty = arena.intern_forall(nx, sort1, hadd_mk_t1, BinderInfo::Default);

    // `instAddNat : Add Nat := Add.mk Nat Nat.add`
    let add_nat_ty = arena.intern_app(cls_add_c, nat_c);
    let inst_add_nat_0 = arena.intern_app(cls_add_mk_c, nat_c);
    let inst_add_nat_val = arena.intern_app(inst_add_nat_0, add_c);

    // `instHAdd : (α : Type) -> Add α -> HAdd α α α := fun α inst => HAdd.mk α α α (Proj(Add, 0, inst))`
    let add_b0 = arena.intern_app(cls_add_c, b0);
    let hadd_b1_0 = arena.intern_app(hadd_c, b1);
    let hadd_b1_1 = arena.intern_app(hadd_b1_0, b1);
    let hadd_b1_2 = arena.intern_app(hadd_b1_1, b1);
    let inst_hadd_inner = arena.intern_forall(nx, add_b0, hadd_b1_2, BinderInfo::Default);
    let inst_hadd_ty = arena.intern_forall(nx, sort1, inst_hadd_inner, BinderInfo::Default);

    let proj_inst = arena.intern_proj(n_cls_add, 0, b0);
    let hm0 = arena.intern_app(hadd_mk_c, b1);
    let hm1 = arena.intern_app(hm0, b1);
    let hm2 = arena.intern_app(hm1, b1);
    let hm3 = arena.intern_app(hm2, proj_inst);
    let inst_hadd_lam0 = arena.intern_lam(nx, add_b0, hm3, BinderInfo::Default);
    let inst_hadd_val = arena.intern_lam(nx, sort1, inst_hadd_lam0, BinderInfo::Default);

    let decls = vec![
        Decl::Inductive(InductiveInfo {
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
        Decl::Axiom {
            name: n_add_impl,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Definition {
            name: n_add_trap,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            val: trap_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_add_trap]),
        },
        Decl::Definition {
            name: n_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            val: add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_add]),
        },
        Decl::Definition {
            name: n_id_nat,
            level_params: Box::new([]),
            ty: nat_to_nat,
            val: id_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id_nat]),
        },
        Decl::Definition {
            name: n_x,
            level_params: Box::new([]),
            ty: nat_c,
            val: x_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_x]),
        },
        Decl::Inductive(InductiveInfo {
            name: n_cls_add,
            level_params: Box::new([]),
            ty: add_cls_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([n_cls_add]),
            ctors: Box::new([n_cls_add_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_cls_add_mk,
            level_params: Box::new([]),
            ty: cls_add_mk_ty,
            indep_ind: n_cls_add,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Inductive(InductiveInfo {
            name: n_hadd,
            level_params: Box::new([]),
            ty: hadd_ty,
            num_params: 3,
            num_indices: 0,
            all: Box::new([n_hadd]),
            ctors: Box::new([n_hadd_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_hadd_mk,
            level_params: Box::new([]),
            ty: hadd_mk_ty,
            indep_ind: n_hadd,
            cidx: 0,
            num_params: 3,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_inst_add_nat,
            level_params: Box::new([]),
            ty: add_nat_ty,
            val: inst_add_nat_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_inst_add_nat]),
        },
        Decl::Definition {
            name: n_inst_hadd,
            level_params: Box::new([]),
            ty: inst_hadd_ty,
            val: inst_hadd_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_inst_hadd]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_cls_add,
        InductiveMetadata {
            name: n_cls_add,
            level_params: Box::new([]),
            all: Box::new([n_cls_add]),
            ctors: Box::new([n_cls_add_mk]),
            num_params: 1,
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
                ctor_name: Some(n_cls_add_mk),
                num_params: 1,
                num_fields: 1,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_hadd,
        InductiveMetadata {
            name: n_hadd,
            level_params: Box::new([]),
            all: Box::new([n_hadd]),
            ctors: Box::new([n_hadd_mk]),
            num_params: 3,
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
                ctor_name: Some(n_hadd_mk),
                num_params: 3,
                num_fields: 1,
                is_unit_like: false,
            },
        },
    );
    let _ = sort2;

    let inst_hadd_c = tc.pool.mk_const(n_inst_hadd, &[]);
    let inst_hadd_nat_0 = tc.pool.mk_app(inst_hadd_c, nat_c);
    let inst_hadd_nat = tc.pool.mk_app(inst_hadd_nat_0, inst_add_nat_c);
    let proj_hadd = tc.pool.mk_proj(n_hadd, 0, inst_hadd_nat);
    let x_c = tc.pool.mk_const(n_x, &[]);
    let lit0 = tc.pool.mk_nat_u64(0);
    let id_nat_c = tc.pool.mk_const(n_id_nat, &[]);
    let id_x = tc.pool.mk_app(id_nat_c, x_c);

    // 1. `Proj(HAdd, 0, instHAdd Nat instAddNat) x 0 =?= Nat.add x 0`
    //    reduces `Proj` first -> `Nat.add x 0 == Nat.add x 0` without unfolding `x` or `Nat.add`.
    let lhs0 = tc.pool.mk_app(proj_hadd, x_c);
    let lhs = tc.pool.mk_app(lhs0, lit0);
    let rhs0 = tc.pool.mk_app(add_c, x_c);
    let rhs = tc.pool.mk_app(rhs0, lit0);
    assert!(is_def_eq(&env, &mut tc, lhs, rhs).unwrap());
    assert!(is_def_eq(&env, &mut tc, rhs, lhs).unwrap());
    assert!(tc.scratch.whnf_cache.get(&x_c.0).is_none());

    // 2. With `(idNat x)` on the `Nat.add` side: `Proj` reduces first to `Nat.add`, then
    //    `Nat.add`'s `DefShortcutArgs` proves `x =?= idNat x` WITHOUT unfolding `Nat.add` to `addTrap`/`addImpl`!
    let rhs_id0 = tc.pool.mk_app(add_c, id_x);
    let rhs_id = tc.pool.mk_app(rhs_id0, lit0);
    assert!(is_def_eq(&env, &mut tc, lhs, rhs_id).unwrap());
    assert!(is_def_eq(&env, &mut tc, rhs_id, lhs).unwrap());

    // 3. `Proj(Add, 0, instAddNat) x 0 =?= Nat.add (idNat x) 0` (direct `Regular` field `Nat.add`
    //    extracted via `whnf_proj_one_step` without unfolding `Nat.add` into `addTrap`/`addImpl`).
    let proj_add = tc.pool.mk_proj(n_cls_add, 0, inst_add_nat_c);
    let add_lhs0 = tc.pool.mk_app(proj_add, x_c);
    let add_lhs = tc.pool.mk_app(add_lhs0, lit0);
    assert!(is_def_eq(&env, &mut tc, add_lhs, rhs_id).unwrap());
    assert!(is_def_eq(&env, &mut tc, rhs_id, add_lhs).unwrap());

    let impl_l0 = tc.pool.mk_app(add_impl_c, x_c);
    let impl_l = tc.pool.mk_app(impl_l0, lit0);
    let impl_r0 = tc.pool.mk_app(add_impl_c, id_x);
    let impl_r = tc.pool.mk_app(impl_r0, lit0);
    let impl_key = if impl_l.0 <= impl_r.0 {
        (impl_l.0, impl_r.0)
    } else {
        (impl_r.0, impl_l.0)
    };
    assert!(tc.scratch.defeq_cache.get(&impl_key).is_none());
}

#[test]
fn defeq_val_closure_env_congruence_lparam_and_positive_fallback() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let l2 = arena.intern_level(LevelNode::Succ(l1));
    let sort1 = arena.intern_sort(l1);
    let sort2 = arena.intern_sort(l2);
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let lu1 = arena.intern_level(LevelNode::Succ(lu));
    let sort_u = arena.intern_sort(lu);
    let sort_u1 = arena.intern_sort(lu1);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_mk_poly_lam = arena.intern_name_str(NameId::ANONYMOUS, "mkPolyLam");
    let n_mk_const_lam = arena.intern_name_str(NameId::ANONYMOUS, "mkConstLam");
    let n_mk_add_lam = arena.intern_name_str(NameId::ANONYMOUS, "mkAddLam");

    let nat_c = arena.intern_const(n_nat, &[]);
    let add_c = arena.intern_const(n_add, &[]);
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_bin_ty = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);

    // `mkPolyLam.{u} (x : Nat) := λ (y : Sort u) => y` (inner Lam has `HAS_LEVEL_PARAM`)
    let poly_inner = arena.intern_lam(ny, sort_u, b0, BinderInfo::Default);
    let poly_val = arena.intern_lam(nx, nat_c, poly_inner, BinderInfo::Default);
    let poly_inner_ty = arena.intern_forall(ny, sort_u, sort_u, BinderInfo::Default);
    let poly_ty = arena.intern_forall(nx, nat_c, poly_inner_ty, BinderInfo::Default);

    // `mkConstLam (x : Nat) := λ (y : Nat) => 42` (ignores `x`; env mismatch must fall back to `true`)
    let lit42 = arena.intern_nat_u64(42);
    let const_inner = arena.intern_lam(ny, nat_c, lit42, BinderInfo::Default);
    let const_val = arena.intern_lam(nx, nat_c, const_inner, BinderInfo::Default);
    let const_ty = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);

    // `mkAddLam (x : Nat) := λ (y : Nat) => Nat.add x y`
    let add_x = arena.intern_app(add_c, b1);
    let add_xy = arena.intern_app(add_x, b0);
    let add_inner = arena.intern_lam(ny, nat_c, add_xy, BinderInfo::Default);
    let add_lam_val = arena.intern_lam(nx, nat_c, add_inner, BinderInfo::Default);

    let _ = (sort2, sort_u1);
    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_add,
                level_params: Box::new([]),
                ty: nat_bin_ty,
                is_unsafe: false,
            },
            Decl::Definition {
                name: n_mk_poly_lam,
                level_params: Box::new([n_u]),
                ty: poly_ty,
                val: poly_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_mk_poly_lam]),
            },
            Decl::Definition {
                name: n_mk_const_lam,
                level_params: Box::new([]),
                ty: const_ty,
                val: const_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_mk_const_lam]),
            },
            Decl::Definition {
                name: n_mk_add_lam,
                level_params: Box::new([]),
                ty: const_ty,
                val: add_lam_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_mk_add_lam]),
            },
        ],
    );
    let (env, mut tc) = setup_env(&arena);

    let lit0 = tc.pool.mk_nat_u64(0);
    let lit1 = tc.pool.mk_nat_u64(1);
    let lit2 = tc.pool.mk_nat_u64(2);
    let lit3 = tc.pool.mk_nat_u64(3);
    let lit5 = tc.pool.mk_nat_u64(5);

    // 1. Defense #3: same closure `ExprId` + same env `[1]` but distinct `lsubst` (`u↦0` vs `u↦1`)
    //    MUST NOT false-positive!
    let poly_c0 = tc.pool.mk_const(n_mk_poly_lam, &[LevelId::ZERO]);
    let poly_c1 = tc.pool.mk_const(n_mk_poly_lam, &[l1]);
    let poly_0 = tc.pool.mk_app(poly_c0, lit1);
    let poly_1 = tc.pool.mk_app(poly_c1, lit1);
    assert!(!is_def_eq(&env, &mut tc, poly_0, poly_1).unwrap());
    assert!(is_def_eq(&env, &mut tc, poly_0, poly_0).unwrap());

    // 2. Positive-only fallback: `mkConstLam 0` vs `mkConstLam 1` fail env congruence (`0 ≢ 1`)
    //    but MUST fall back to opening the lambda body (`42 == 42`) and return `true`!
    let cl_c = tc.pool.mk_const(n_mk_const_lam, &[]);
    let cl_0 = tc.pool.mk_app(cl_c, lit0);
    let cl_1 = tc.pool.mk_app(cl_c, lit1);
    assert!(is_def_eq(&env, &mut tc, cl_0, cl_1).unwrap());

    // 3. Closure-env congruence shortcut: `mkAddLam (Nat.add 2 3) ≡ mkAddLam 5`,
    //    and `mkAddLam (Nat.add 2 3) ≢ mkAddLam 1`.
    let add_e = tc.pool.mk_const(n_add, &[]);
    let add_2 = tc.pool.mk_app(add_e, lit2);
    let add_2_3 = tc.pool.mk_app(add_2, lit3);
    let al_c = tc.pool.mk_const(n_mk_add_lam, &[]);
    let al_lhs = tc.pool.mk_app(al_c, add_2_3);
    let al_rhs = tc.pool.mk_app(al_c, lit5);
    let al_bad = tc.pool.mk_app(al_c, lit1);
    assert!(is_def_eq(&env, &mut tc, al_lhs, al_rhs).unwrap());
    assert!(!is_def_eq(&env, &mut tc, al_lhs, al_bad).unwrap());
}

#[test]
fn defeq_val_mid_comparison_gc_and_deep_10000_stack() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "NatPair");
    let n_pair_mk = arena.intern_name_str(n_pair, "mk");

    let nat_c = arena.intern_const(n_nat, &[]);
    let pair_c = arena.intern_const(n_pair, &[]);
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_bin_ty = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let pair_mk_inner = arena.intern_forall(nx, nat_c, pair_c, BinderInfo::Default);
    let pair_mk_ty = arena.intern_forall(nx, nat_c, pair_mk_inner, BinderInfo::Default);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_add,
                level_params: Box::new([]),
                ty: nat_bin_ty,
                is_unsafe: false,
            },
            Decl::Inductive(InductiveInfo {
                name: n_pair,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_pair]),
                ctors: Box::new([n_pair_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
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
        ],
    );
    let (env, mut tc) = setup_env(&arena);

    // 1. Trigger nbe_gc mid-`is_def_eq_val` while `defeq_val_pair_buf` and stacks hold live
    //    pending sibling pairs: left field is a 20,000-node `Nat.add 1 (... + 0)` chain (>65K
    //    NbE allocations), right field is `Nat.add 2 3` vs `5` (and vs `6`).
    let add_c = tc.pool.mk_const(n_add, &[]);
    let pair_mk_c = tc.pool.mk_const(n_pair_mk, &[]);
    let lit1 = tc.pool.mk_nat_u64(1);
    let add1 = tc.pool.mk_app(add_c, lit1);
    let mut chain = tc.pool.mk_nat_u64(0);
    for _ in 0..20_000 {
        chain = tc.pool.mk_app(add1, chain);
    }
    let lit20k = tc.pool.mk_nat_u64(20_000);
    let lit2 = tc.pool.mk_nat_u64(2);
    let lit3 = tc.pool.mk_nat_u64(3);
    let lit5 = tc.pool.mk_nat_u64(5);
    let lit6 = tc.pool.mk_nat_u64(6);
    let add_2 = tc.pool.mk_app(add_c, lit2);
    let add_2_3 = tc.pool.mk_app(add_2, lit3);

    let lhs_0 = tc.pool.mk_app(pair_mk_c, chain);
    let lhs = tc.pool.mk_app(lhs_0, add_2_3);
    let rhs_0 = tc.pool.mk_app(pair_mk_c, lit20k);
    let rhs_ok = tc.pool.mk_app(rhs_0, lit5);
    let rhs_bad = tc.pool.mk_app(rhs_0, lit6);

    assert!(is_def_eq(&env, &mut tc, lhs, rhs_ok).unwrap());
    assert!(!is_def_eq(&env, &mut tc, lhs, rhs_bad).unwrap());

    // 2. Deep 10,000-layer nested Lambda comparison without OS stack overflow.
    let nat_e = tc.pool.mk_const(n_nat, &[]);
    let mut deep_a = tc.pool.mk_bvar(0);
    let mut deep_b = tc.pool.mk_bvar(0);
    let mut deep_diff = tc.pool.mk_bvar(1);
    for _ in 0..10_000 {
        deep_a = tc.pool.mk_lam(nx, nat_e, deep_a, BinderInfo::Default);
        deep_b = tc.pool.mk_lam(nx, nat_e, deep_b, BinderInfo::Default);
        deep_diff = tc.pool.mk_lam(nx, nat_e, deep_diff, BinderInfo::Default);
    }
    assert!(is_def_eq(&env, &mut tc, deep_a, deep_b).unwrap());
    assert!(!is_def_eq(&env, &mut tc, deep_a, deep_diff).unwrap());
}

#[test]
fn defeq_val_dependent_prop_lambda_closure_debruijn_soundness() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);

    let nk = arena.intern_name_str(NameId::ANONYMOUS, "k");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");
    let nh = arena.intern_name_str(NameId::ANONYMOUS, "h");

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
    let n_true_intro = arena.intern_name_str(n_true, "intro");
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_r = arena.intern_name_str(NameId::ANONYMOUS, "R");
    let n_mkr = arena.intern_name_str(NameId::ANONYMOUS, "mkR");

    let nat_c = arena.intern_const(n_nat, &[]);
    let true_c = arena.intern_const(n_true, &[]);
    let p_c = arena.intern_const(n_p, &[]);
    let r_c = arena.intern_const(n_r, &[]);

    // P : Nat → Nat → Prop
    let nat_to_prop = arena.intern_forall(ny, nat_c, prop, BinderInfo::Default);
    let p_ty = arena.intern_forall(nx, nat_c, nat_to_prop, BinderInfo::Default);
    // R : Nat → Nat → Nat → Prop
    let r_ty = arena.intern_forall(nk, nat_c, p_ty, BinderInfo::Default);
    // mkR : ∀ (a b c : Nat), P a b → R a b c
    let bv1 = arena.intern_bvar(1);
    let bv2 = arena.intern_bvar(2);
    let bv3 = arena.intern_bvar(3);
    let p_b2_b1 = {
        let p_b2 = arena.intern_app(p_c, bv2);
        arena.intern_app(p_b2, bv1)
    };
    let r_b3_b2_b1 = {
        let r1 = arena.intern_app(r_c, bv3);
        let r2 = arena.intern_app(r1, bv2);
        arena.intern_app(r2, bv1)
    };
    let mkr_ty = {
        let t3 = arena.intern_forall(nh, p_b2_b1, r_b3_b2_b1, BinderInfo::Default);
        let t2 = arena.intern_forall(nk, nat_c, t3, BinderInfo::Default);
        let t1 = arena.intern_forall(ny, nat_c, t2, BinderInfo::Default);
        arena.intern_forall(nx, nat_c, t1, BinderInfo::Default)
    };

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Inductive(InductiveInfo {
                name: n_true,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_true]),
                ctors: Box::new([n_true_intro]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_true_intro,
                level_params: Box::new([]),
                ty: true_c,
                indep_ind: n_true,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Axiom {
                name: n_p,
                level_params: Box::new([]),
                ty: p_ty,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_r,
                level_params: Box::new([]),
                ty: r_ty,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_mkr,
                level_params: Box::new([]),
                ty: mkr_ty,
                is_unsafe: false,
            },
        ],
    );
    let (mut env, mut tc) = setup_env(&arena);
    env.ind_metas.insert(
        n_true,
        InductiveMetadata {
            name: n_true,
            level_params: Box::new([]),
            all: Box::new([n_true]),
            ctors: Box::new([n_true_intro]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: LevelId::ZERO,
            is_rec: false,
            is_reflexive: false,
            is_prop: true,
            can_elim_to_type: true,
            is_k: true,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: Some(n_true_intro),
                num_params: 0,
                num_fields: 0,
                is_unit_like: true,
            },
        },
    );

    let nat_e = tc.pool.mk_const(n_nat, &[]);
    let p_e = tc.pool.mk_const(n_p, &[]);
    let ti_e = tc.pool.mk_const(n_true_intro, &[]);
    let mkr_e = tc.pool.mk_const(n_mkr, &[]);
    let lit0 = tc.pool.mk_nat_u64(0);
    let b0 = tc.pool.mk_bvar(0);
    let b1 = tc.pool.mk_bvar(1);
    let b2 = tc.pool.mk_bvar(2);
    let b3 = tc.pool.mk_bvar(3);

    // `f_xk = fun (k x y : Nat) (h : P x k) => True.intro`
    // `f_yk = fun (k x y : Nat) (h : P y k) => True.intro`
    // Applying `0` produces a `NbeVal::Lam` closure with `lam_env = [0]` and 3 dependent
    // binders, hitting `check_lam_val_is_prop_fast`.
    let p_b1_b2 = {
        let t = tc.pool.mk_app(p_e, b1);
        tc.pool.mk_app(t, b2)
    };
    let p_b0_b2 = {
        let t = tc.pool.mk_app(p_e, b0);
        tc.pool.mk_app(t, b2)
    };
    let mk_3lam = |tc: &mut TcState<'_>, h_dom: ExprId, body: ExprId| {
        let l3 = tc.pool.mk_lam(nh, h_dom, body, BinderInfo::Default);
        let l2 = tc.pool.mk_lam(ny, nat_e, l3, BinderInfo::Default);
        tc.pool.mk_lam(nx, nat_e, l2, BinderInfo::Default)
    };
    let f_xk = {
        let inner = mk_3lam(&mut tc, p_b1_b2, ti_e);
        tc.pool.mk_lam(nk, nat_e, inner, BinderInfo::Default)
    };
    let f_yk = {
        let inner = mk_3lam(&mut tc, p_b0_b2, ti_e);
        tc.pool.mk_lam(nk, nat_e, inner, BinderInfo::Default)
    };
    let app_xk = tc.pool.mk_app(f_xk, lit0);
    let app_yk = tc.pool.mk_app(f_yk, lit0);

    // Soundness: distinct Prop types `∀ x y, P x 0 → True` vs `∀ x y, P y 0 → True`
    // MUST NOT be equated by proof irrelevance.
    assert!(!is_def_eq(&env, &mut tc, app_xk, app_yk).unwrap());

    // Completeness / β-equivalence against directly written open lambdas.
    let p_b1_0 = {
        let t = tc.pool.mk_app(p_e, b1);
        tc.pool.mk_app(t, lit0)
    };
    let p_b0_0 = {
        let t = tc.pool.mk_app(p_e, b0);
        tc.pool.mk_app(t, lit0)
    };
    let open_x0 = mk_3lam(&mut tc, p_b1_0, ti_e);
    let open_y0 = mk_3lam(&mut tc, p_b0_0, ti_e);
    assert!(is_def_eq(&env, &mut tc, app_xk, open_x0).unwrap());
    assert!(is_def_eq(&env, &mut tc, app_yk, open_y0).unwrap());
    assert!(!is_def_eq(&env, &mut tc, app_xk, open_y0).unwrap());

    // Multi-dependency check: `h : P x y` depends on BOTH `x` and `y`, while body
    // `mkR x y k h : R x y k` depends on `x`, `y`, `k` (keeping `lam_env = [0]` live).
    let p_b1_b0 = {
        let t = tc.pool.mk_app(p_e, b1);
        tc.pool.mk_app(t, b0)
    };
    let p_b0_b0 = {
        let t = tc.pool.mk_app(p_e, b0);
        tc.pool.mk_app(t, b0)
    };
    let body_xyk = {
        let t1 = tc.pool.mk_app(mkr_e, b2);
        let t2 = tc.pool.mk_app(t1, b1);
        let t3 = tc.pool.mk_app(t2, b3);
        tc.pool.mk_app(t3, b0)
    };
    let body_yyk = {
        let t1 = tc.pool.mk_app(mkr_e, b1);
        let t2 = tc.pool.mk_app(t1, b1);
        let t3 = tc.pool.mk_app(t2, b3);
        tc.pool.mk_app(t3, b0)
    };
    let body_xy0 = {
        let t1 = tc.pool.mk_app(mkr_e, b2);
        let t2 = tc.pool.mk_app(t1, b1);
        let t3 = tc.pool.mk_app(t2, lit0);
        tc.pool.mk_app(t3, b0)
    };
    let g_xy = {
        let inner = mk_3lam(&mut tc, p_b1_b0, body_xyk);
        tc.pool.mk_lam(nk, nat_e, inner, BinderInfo::Default)
    };
    let g_yy = {
        let inner = mk_3lam(&mut tc, p_b0_b0, body_yyk);
        tc.pool.mk_lam(nk, nat_e, inner, BinderInfo::Default)
    };
    let app_g_xy = tc.pool.mk_app(g_xy, lit0);
    let app_g_yy = tc.pool.mk_app(g_yy, lit0);
    let open_g_xy = mk_3lam(&mut tc, p_b1_b0, body_xy0);
    assert!(is_def_eq(&env, &mut tc, app_g_xy, open_g_xy).unwrap());
    assert!(!is_def_eq(&env, &mut tc, app_g_xy, app_g_yy).unwrap());
}

#[test]
fn defeq_val_proj_prop_and_indexed_safety_fallback() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let np = arena.intern_name_str(NameId::ANONYMOUS, "p");
    let nw = arena.intern_name_str(NameId::ANONYMOUS, "w");
    let nh = arena.intern_name_str(NameId::ANONYMOUS, "h");
    let nn = arena.intern_name_str(NameId::ANONYMOUS, "n");

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
    let n_true_intro = arena.intern_name_str(n_true, "intro");
    let n_ex = arena.intern_name_str(NameId::ANONYMOUS, "Ex");
    let n_ex_intro = arena.intern_name_str(n_ex, "intro");
    let n_poly_ex = arena.intern_name_str(NameId::ANONYMOUS, "PolyEx");
    let n_poly_ex_mk = arena.intern_name_str(n_poly_ex, "mk");
    let n_idx = arena.intern_name_str(NameId::ANONYMOUS, "IdxType");
    let n_idx_mk = arena.intern_name_str(n_idx, "mk");

    let nat_c = arena.intern_const(n_nat, &[]);
    let true_c = arena.intern_const(n_true, &[]);
    let ex_c = arena.intern_const(n_ex, &[]);
    let poly_ex_u = arena.intern_const(n_poly_ex, &[lu]);
    let idx_c = arena.intern_const(n_idx, &[]);

    let bv0 = arena.intern_bvar(0);
    let bv1 = arena.intern_bvar(1);
    let bv2 = arena.intern_bvar(2);

    // Ex : (Nat → Prop) → Prop
    let nat_to_prop = arena.intern_forall(nw, nat_c, prop, BinderInfo::Default);
    let ex_ty = arena.intern_forall(np, nat_to_prop, prop, BinderInfo::Default);
    // Ex.intro : ∀ (p : Nat → Prop) (w : Nat), p w → Ex p
    let ex_intro_ty = {
        let p_w = arena.intern_app(bv1, bv0);
        let ex_p = arena.intern_app(ex_c, bv2);
        let t2 = arena.intern_forall(nh, p_w, ex_p, BinderInfo::Default);
        let t1 = arena.intern_forall(nw, nat_c, t2, BinderInfo::Default);
        arena.intern_forall(np, nat_to_prop, t1, BinderInfo::Default)
    };

    // PolyEx.{u} : (Nat → Sort u) → Sort u
    let nat_to_sort_u = arena.intern_forall(nw, nat_c, sort_u, BinderInfo::Default);
    let poly_ex_ty = arena.intern_forall(np, nat_to_sort_u, sort_u, BinderInfo::Default);
    // PolyEx.mk.{u} : ∀ (p : Nat → Sort u) (w : Nat), p w → PolyEx.{u} p
    let poly_ex_mk_ty = {
        let p_w = arena.intern_app(bv1, bv0);
        let pex_p = arena.intern_app(poly_ex_u, bv2);
        let t2 = arena.intern_forall(nh, p_w, pex_p, BinderInfo::Default);
        let t1 = arena.intern_forall(nw, nat_c, t2, BinderInfo::Default);
        arena.intern_forall(np, nat_to_sort_u, t1, BinderInfo::Default)
    };

    // IdxType : Nat → Type
    let idx_ty = arena.intern_forall(nn, nat_c, sort1, BinderInfo::Default);
    // IdxType.mk : ∀ (n : Nat), True → IdxType n
    let idx_mk_ty = {
        let idx_n = arena.intern_app(idx_c, bv1);
        let t1 = arena.intern_forall(nh, true_c, idx_n, BinderInfo::Default);
        arena.intern_forall(nn, nat_c, t1, BinderInfo::Default)
    };

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Inductive(InductiveInfo {
                name: n_true,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_true]),
                ctors: Box::new([n_true_intro]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_true_intro,
                level_params: Box::new([]),
                ty: true_c,
                indep_ind: n_true,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_ex,
                level_params: Box::new([]),
                ty: ex_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([n_ex]),
                ctors: Box::new([n_ex_intro]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_ex_intro,
                level_params: Box::new([]),
                ty: ex_intro_ty,
                indep_ind: n_ex,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_poly_ex,
                level_params: Box::new([nu]),
                ty: poly_ex_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([n_poly_ex]),
                ctors: Box::new([n_poly_ex_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_poly_ex_mk,
                level_params: Box::new([nu]),
                ty: poly_ex_mk_ty,
                indep_ind: n_poly_ex,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_idx,
                level_params: Box::new([]),
                ty: idx_ty,
                num_params: 0,
                num_indices: 1,
                all: Box::new([n_idx]),
                ctors: Box::new([n_idx_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_idx_mk,
                level_params: Box::new([]),
                ty: idx_mk_ty,
                indep_ind: n_idx,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }),
        ],
    );
    let (mut env, mut tc) = setup_env(&arena);
    env.ind_metas.insert(
        n_true,
        InductiveMetadata {
            name: n_true,
            level_params: Box::new([]),
            all: Box::new([n_true]),
            ctors: Box::new([n_true_intro]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: LevelId::ZERO,
            is_rec: false,
            is_reflexive: false,
            is_prop: true,
            can_elim_to_type: true,
            is_k: true,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: Some(n_true_intro),
                num_params: 0,
                num_fields: 0,
                is_unit_like: true,
            },
        },
    );
    env.ind_metas.insert(
        n_ex,
        InductiveMetadata {
            name: n_ex,
            level_params: Box::new([]),
            all: Box::new([n_ex]),
            ctors: Box::new([n_ex_intro]),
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
                ctor_name: Some(n_ex_intro),
                num_params: 1,
                num_fields: 2,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_poly_ex,
        InductiveMetadata {
            name: n_poly_ex,
            level_params: Box::new([nu]),
            all: Box::new([n_poly_ex]),
            ctors: Box::new([n_poly_ex_mk]),
            num_params: 1,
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
                ctor_name: Some(n_poly_ex_mk),
                num_params: 1,
                num_fields: 2,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_idx,
        InductiveMetadata {
            name: n_idx,
            level_params: Box::new([]),
            all: Box::new([n_idx]),
            ctors: Box::new([n_idx_mk]),
            num_params: 0,
            num_indices: 1,
            num_nested: 0,
            result_level: l1,
            is_rec: false,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: Some(n_idx_mk),
                num_params: 0,
                num_fields: 2,
                is_unit_like: false,
            },
        },
    );

    let p_fv = tc.local_ctx.push_local(nat_to_prop, BinderInfo::Default);
    let p_e = tc.pool.mk_fvar(p_fv);

    // 1. Static Prop structure `Ex`: `Ex.2 e1` depends on non-Prop field `w : Nat`;
    //    `infer_val_type_fast` must fall back to `validate_proj_safety` and reject it.
    let ex_p = tc.pool.mk_app(ex_c, p_e);
    let e1_fv = tc.local_ctx.push_local(ex_p, BinderInfo::Default);
    let e2_fv = tc.local_ctx.push_local(ex_p, BinderInfo::Default);
    let e1 = tc.pool.mk_fvar(e1_fv);
    let e2 = tc.pool.mk_fvar(e2_fv);
    let ex_proj1 = tc.pool.mk_proj(n_ex, 1, e1);
    let ex_proj2 = tc.pool.mk_proj(n_ex, 1, e2);
    let err_ex = is_def_eq(&env, &mut tc, ex_proj1, ex_proj2).unwrap_err();
    assert_eq!(err_ex.code, "PROJ_PROP_FORBIDDEN");

    // 2. Universe-polymorphic structure `PolyEx.{0}` instantiated into `Prop`:
    //    must also fall back to `validate_proj_safety` and reject `PolyEx.2`.
    let pex0_c = tc.pool.mk_const(n_poly_ex, &[LevelId::ZERO]);
    let pex0_p = tc.pool.mk_app(pex0_c, p_e);
    let pe1_fv = tc.local_ctx.push_local(pex0_p, BinderInfo::Default);
    let pe2_fv = tc.local_ctx.push_local(pex0_p, BinderInfo::Default);
    let pe1 = tc.pool.mk_fvar(pe1_fv);
    let pe2 = tc.pool.mk_fvar(pe2_fv);
    let pex0_proj1 = tc.pool.mk_proj(n_poly_ex, 1, pe1);
    let pex0_proj2 = tc.pool.mk_proj(n_poly_ex, 1, pe2);
    let err_pex0 = is_def_eq(&env, &mut tc, pex0_proj1, pex0_proj2).unwrap_err();
    assert_eq!(err_pex0.code, "PROJ_PROP_FORBIDDEN");

    // 3. Same `PolyEx.{1}` instantiated into `Type`: valid non-Prop projection.
    let nat_to_type = tc.pool.mk_forall(nw, nat_c, sort1, BinderInfo::Default);
    let q_fv = tc.local_ctx.push_local(nat_to_type, BinderInfo::Default);
    let q_e = tc.pool.mk_fvar(q_fv);
    let pex1_c = tc.pool.mk_const(n_poly_ex, &[l1]);
    let pex1_q = tc.pool.mk_app(pex1_c, q_e);
    let t1_fv = tc.local_ctx.push_local(pex1_q, BinderInfo::Default);
    let t2_fv = tc.local_ctx.push_local(pex1_q, BinderInfo::Default);
    let t1 = tc.pool.mk_fvar(t1_fv);
    let t2 = tc.pool.mk_fvar(t2_fv);
    let pex1_proj1 = tc.pool.mk_proj(n_poly_ex, 1, t1);
    let pex1_proj2 = tc.pool.mk_proj(n_poly_ex, 1, t2);
    assert!(is_def_eq(&env, &mut tc, pex1_proj1, pex1_proj1).unwrap());
    assert!(!is_def_eq(&env, &mut tc, pex1_proj1, pex1_proj2).unwrap());

    // 4. Indexed single-ctor inductive `IdxType : Nat → Type`: must reject projection.
    let lit0 = tc.pool.mk_nat_u64(0);
    let idx_0 = tc.pool.mk_app(idx_c, lit0);
    let ix1_fv = tc.local_ctx.push_local(idx_0, BinderInfo::Default);
    let ix2_fv = tc.local_ctx.push_local(idx_0, BinderInfo::Default);
    let ix1 = tc.pool.mk_fvar(ix1_fv);
    let ix2 = tc.pool.mk_fvar(ix2_fv);
    let idx_proj1 = tc.pool.mk_proj(n_idx, 1, ix1);
    let idx_proj2 = tc.pool.mk_proj(n_idx, 1, ix2);
    let err_idx = is_def_eq(&env, &mut tc, idx_proj1, idx_proj2).unwrap_err();
    assert_eq!(err_idx.code, "PROJ_NOT_STRUCTURE");
}

#[test]
fn defeq_val_pi_codomain_level_arity_fallback() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_pp = arena.intern_name_str(NameId::ANONYMOUS, "PolyProp");
    let n_pp_mk = arena.intern_name_str(n_pp, "mk");

    let nat_c = arena.intern_const(n_nat, &[]);
    let pp_u = arena.intern_const(n_pp, &[lu]);
    let bv0 = arena.intern_bvar(0);
    let pp_ty = arena.intern_forall(nx, nat_c, prop, BinderInfo::Default);
    let pp_mk_ty = {
        let ret = arena.intern_app(pp_u, bv0);
        arena.intern_forall(nx, nat_c, ret, BinderInfo::Default)
    };

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Inductive(InductiveInfo {
                name: n_pp,
                level_params: Box::new([nu]),
                ty: pp_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([n_pp]),
                ctors: Box::new([n_pp_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_pp_mk,
                level_params: Box::new([nu]),
                ty: pp_mk_ty,
                indep_ind: n_pp,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            }),
        ],
    );
    let (mut env, mut tc) = setup_env(&arena);
    env.ind_metas.insert(
        n_pp,
        InductiveMetadata {
            name: n_pp,
            level_params: Box::new([nu]),
            all: Box::new([n_pp]),
            ctors: Box::new([n_pp_mk]),
            num_params: 1,
            num_indices: 0,
            num_nested: 0,
            result_level: LevelId::ZERO,
            is_rec: false,
            is_reflexive: false,
            is_prop: true,
            can_elim_to_type: true,
            is_k: true,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: Some(n_pp_mk),
                num_params: 1,
                num_fields: 0,
                is_unit_like: true,
            },
        },
    );

    // Malformed Pi type missing the universe argument for `PolyProp.{u}` (`[]` instead of `[u]`).
    // `val_type_is_prop` must check universe arity before returning `Ok(true)` and fall back
    // to `infer_type_only`, reporting `CONST_LEVEL_ARITY`.
    let bad_pp = tc.pool.mk_const(n_pp, &[]);
    let b0 = tc.pool.mk_bvar(0);
    let bad_cod = tc.pool.mk_app(bad_pp, b0);
    let bad_pi = tc.pool.mk_forall(nx, nat_c, bad_cod, BinderInfo::Default);
    let f1_fv = tc.local_ctx.push_local(bad_pi, BinderInfo::Default);
    let f2_fv = tc.local_ctx.push_local(bad_pi, BinderInfo::Default);
    let f1 = tc.pool.mk_fvar(f1_fv);
    let f2 = tc.pool.mk_fvar(f2_fv);
    let err = is_def_eq(&env, &mut tc, f1, f2).unwrap_err();
    assert_eq!(err.code, "CONST_LEVEL_ARITY");
}

#[test]
fn issue239_defeq_session_cache_guards_has_level_param() {
    use crate::sched::session_cache::{ClosedExprId, MonotonicSessionCache};
    use crate::types::DeclId;

    let mut arena = GlobalArena::new();
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let prop = arena.intern_sort(LevelId::ZERO);
    let sort_u = arena.intern_sort(lu);
    // `let x : Type 0 := Prop; Sort u` is defeq to `Sort u`, both are global closed arena exprs
    // WITH `HAS_LEVEL_PARAM` set.
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let let_sort_u = arena.intern_let(n_x, type0, prop, sort_u, false);

    let cache = MonotonicSessionCache::new(&arena, 1024);
    let mut env = KernelEnv::new(&arena);
    env.session_cache = Some(&cache);
    let mut tc = TcState::new(&arena);
    tc.reset_for_decl(&env, &[n_u]);
    tc.set_decl_context(0, DeclId(0));

    assert!(is_def_eq(&env, &mut tc, sort_u, let_sort_u).unwrap());
    let c1 = ClosedExprId::try_from_arena(&arena, sort_u).unwrap();
    let c2 = ClosedExprId::try_from_arena(&arena, let_sort_u).unwrap();
    assert!(
        !cache.get_defeq_true(c1, c2, DeclId(0)),
        "defeq must NOT publish HAS_LEVEL_PARAM expressions into MonotonicSessionCache"
    );
}

#[test]
fn p0_p1_2_defense2_stuck_non_sort_domains_return_type_expected() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_bad = arena.intern_name_str(NameId::ANONYMOUS, "badNatVal");
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_hp = arena.intern_name_str(NameId::ANONYMOUS, "hP");
    let n_hp2 = arena.intern_name_str(NameId::ANONYMOUS, "hP2");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

    let nat_c = arena.intern_const(n_nat, &[]);
    let bad_c = arena.intern_const(n_bad, &[]);
    let p_c = arena.intern_const(n_p, &[]);
    let hp_c = arena.intern_const(n_hp, &[]);
    let hp2_c = arena.intern_const(n_hp2, &[]);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_bad,
                level_params: Box::new([]),
                ty: nat_c,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_p,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_hp,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_hp2,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            },
        ],
    );
    let (env, mut tc) = setup_env(&arena);
    let mut ds = DefEqValScratch::new();

    // 1. Stuck non-sort Pi domain inside `val_type_is_prop`: `∀ (_ : badNatVal), P` must error
    //    `TYPE_EXPECTED` rather than returning `Ok(false)` / `Ok(true)`.
    let bad_pi = tc.pool.mk_forall(n_x, bad_c, p_c, BinderInfo::Default);
    let bad_pi_val = whnf::intern_expr_to_val(&env, &mut tc, bad_pi).unwrap();
    let err_pi = val_type_is_prop(&env, &mut tc, bad_pi_val, &mut ds)
        .expect_err("val_type_is_prop must reject stuck non-sort Pi domain with TYPE_EXPECTED");
    assert_eq!(err_pi.code, "TYPE_EXPECTED", "err={err_pi:?}");

    // 2. Non-sort `Lam` domain into `Sort 0`: `try_val_known_non_prop` MUST NOT shortcut
    //    when domain sort-safety is unproven, and `check_val_is_prop` must return
    //    `Err("TYPE_EXPECTED")`.
    let bad_lam_sort = tc.pool.mk_lam(n_x, bad_c, sort1, BinderInfo::Default);
    let bad_lam_sort_v = whnf::intern_expr_to_val(&env, &mut tc, bad_lam_sort).unwrap();
    assert!(
        !try_val_known_non_prop(&env, &mut tc, bad_lam_sort_v),
        "try_val_known_non_prop must not skip ensure_sort on non-sort Lam domain"
    );
    let err_lam_nonprop =
        check_val_is_prop(&env, &mut tc, bad_lam_sort_v, Some(bad_lam_sort), &mut ds)
            .expect_err("check_val_is_prop must enforce ensure_sort on stuck non-sort Lam domain");
    assert_eq!(err_lam_nonprop.code, "TYPE_EXPECTED");

    // 3. Multi-binder `Lam` with non-sort domain on 2nd binder, and `LetE` with non-sort type
    //    inside `check_lam_val_is_prop_fast` and `is_def_eq` (two distinct bodies so `is_def_eq`
    //    cannot bypass via pointer equality `t == s`!).
    let inner_bad_lam_1 = tc.pool.mk_lam(n_y, bad_c, hp_c, BinderInfo::Default);
    let outer_bad_lam_1 = tc
        .pool
        .mk_lam(n_x, p_c, inner_bad_lam_1, BinderInfo::Default);
    let inner_bad_lam_2 = tc.pool.mk_lam(n_y, bad_c, hp2_c, BinderInfo::Default);
    let outer_bad_lam_2 = tc
        .pool
        .mk_lam(n_x, p_c, inner_bad_lam_2, BinderInfo::Default);
    let err_nested = check_lam_val_is_prop_fast(
        &env,
        &mut tc,
        outer_bad_lam_1,
        whnf::EMPTY_ENV,
        whnf::EMPTY_LEVEL_SUBST,
        &mut ds,
    )
    .expect_err("check_lam_val_is_prop_fast must reject non-sort nested Lam binder");
    assert_eq!(err_nested.code, "TYPE_EXPECTED");
    let err_deq = is_def_eq(&env, &mut tc, outer_bad_lam_1, outer_bad_lam_2)
        .expect_err("is_def_eq must reject non-sort Lam binder rather than applying Prop irrel");
    assert_eq!(err_deq.code, "TYPE_EXPECTED");

    let zero = tc.pool.mk_nat_u64(0);
    let let_bad = tc.pool.mk_let(n_y, bad_c, zero, hp_c, false);
    let lam_let_bad = tc.pool.mk_lam(n_x, p_c, let_bad, BinderInfo::Default);
    let err_let = check_lam_val_is_prop_fast(
        &env,
        &mut tc,
        lam_let_bad,
        whnf::EMPTY_ENV,
        whnf::EMPTY_LEVEL_SUBST,
        &mut ds,
    )
    .expect_err("check_lam_val_is_prop_fast must reject non-sort LetE binder type");
    assert_eq!(err_let.code, "TYPE_EXPECTED");
}

#[test]
fn p1_1_church_numeral_val_type_is_prop_nested_lam_over_64_and_unit_eta() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let l2 = arena.intern_level(LevelNode::Succ(l1));
    let sort1 = arena.intern_sort(l1);
    let sort2 = arena.intern_sort(l2);

    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_h1 = arena.intern_name_str(NameId::ANONYMOUS, "h1");
    let n_h2 = arena.intern_name_str(NameId::ANONYMOUS, "h2");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_bad = arena.intern_name_str(NameId::ANONYMOUS, "badVal");
    let n_alpha = arena.intern_name_str(NameId::ANONYMOUS, "α");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_unit = arena.intern_name_str(NameId::ANONYMOUS, "MyUnit");
    let n_umk = arena.intern_name_str(n_unit, "mk");
    let n_urec = arena.intern_name_str(n_unit, "rec");
    let n_uval = arena.intern_name_str(NameId::ANONYMOUS, "uval");
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let p_c = arena.intern_const(n_p, &[]);
    let h1_c = arena.intern_const(n_h1, &[]);
    let h2_c = arena.intern_const(n_h2, &[]);
    let nat_c = arena.intern_const(n_nat, &[]);
    let bad_c = arena.intern_const(n_bad, &[]);
    let unit_c = arena.intern_const(n_unit, &[]);
    let umk_c = arena.intern_const(n_umk, &[]);
    let uval_c = arena.intern_const(n_uval, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);

    // Build `MyUnit : Type 0 | mk : MyUnit` for zero-readback unit-like eta.
    let umot_ty = arena.intern_forall(n_x, unit_c, sort_u, BinderInfo::Default);
    let u_m_mk = arena.intern_app(b0, umk_c);
    let u_m_x = arena.intern_app(b1, b0);
    let u_tail = arena.intern_forall(n_x, unit_c, u_m_x, BinderInfo::Default);
    let u_mid = arena.intern_forall(n_x, u_m_mk, u_tail, BinderInfo::Default);
    let urec_ty = arena.intern_forall(n_x, umot_ty, u_mid, BinderInfo::Default);
    let urhs_inner = arena.intern_lam(n_x, u_m_mk, b0, BinderInfo::Default);
    let urhs = arena.intern_lam(n_x, umot_ty, urhs_inner, BinderInfo::Default);

    // Church numeral type: `∀ (α : Type 0), (∀ (_ : α), α) -> (∀ (_ : α), α)` : Type 1 (NonProp).
    let alpha_to_alpha_1 = arena.intern_forall(n_x, b0, b1, BinderInfo::Default);
    let alpha_to_alpha_2 = arena.intern_forall(n_x, b1, b2, BinderInfo::Default);
    let church_inner =
        arena.intern_forall(n_f, alpha_to_alpha_1, alpha_to_alpha_2, BinderInfo::Default);
    let church_ty = arena.intern_forall(n_alpha, sort1, church_inner, BinderInfo::Default);

    let mut arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_p,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_h1,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_h2,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_bad,
                level_params: Box::new([]),
                ty: nat_c,
                is_unsafe: false,
            },
            Decl::Inductive(InductiveInfo {
                name: n_unit,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_unit]),
                ctors: Box::new([n_umk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_umk,
                level_params: Box::new([]),
                ty: unit_c,
                indep_ind: n_unit,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_urec,
                level_params: Box::new([nu]),
                ty: urec_ty,
                all: Box::new([n_unit]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_umk,
                    nfields: 0,
                    rhs: urhs,
                }]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom {
                name: n_uval,
                level_params: Box::new([]),
                ty: unit_c,
                is_unsafe: false,
            },
        ],
    );
    let _ = sort2;
    let _ = &mut arena;
    let (mut env, mut tc) = setup_env(&arena);
    env.ind_metas.insert(
        n_unit,
        InductiveMetadata {
            name: n_unit,
            level_params: Box::new([]),
            all: Box::new([n_unit]),
            ctors: Box::new([n_umk]),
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
                ctor_name: Some(n_umk),
                num_params: 0,
                num_fields: 0,
                is_unit_like: true,
            },
        },
    );

    let mut ds = DefEqValScratch::new();
    let church_v = whnf::intern_expr_to_val(&env, &mut tc, church_ty).unwrap();
    assert!(
        !val_type_is_prop(&env, &mut tc, church_v, &mut ds).unwrap(),
        "Church numeral type lives in Type 1, NOT Prop"
    );

    // Nested Lambda (> 64 binders -> exercises `extra_binders` overflow buffer) on Prop vs non-sort.
    let mut lam_good_1 = h1_c;
    let mut lam_good_2 = h2_c;
    for _ in 0..70 {
        lam_good_1 = tc.pool.mk_lam(n_x, p_c, lam_good_1, BinderInfo::Default);
        lam_good_2 = tc.pool.mk_lam(n_x, p_c, lam_good_2, BinderInfo::Default);
    }
    assert!(
        is_def_eq(&env, &mut tc, lam_good_1, lam_good_2).unwrap(),
        "70-binder nested Prop lambdas must succeed via proof irrelevance"
    );

    let mut lam_overflow_bad_1 = tc.pool.mk_lam(n_x, bad_c, h1_c, BinderInfo::Default);
    let mut lam_overflow_bad_2 = tc.pool.mk_lam(n_x, bad_c, h2_c, BinderInfo::Default);
    for _ in 0..68 {
        lam_overflow_bad_1 = tc
            .pool
            .mk_lam(n_x, p_c, lam_overflow_bad_1, BinderInfo::Default);
        lam_overflow_bad_2 = tc
            .pool
            .mk_lam(n_x, p_c, lam_overflow_bad_2, BinderInfo::Default);
    }
    let err_overflow = is_def_eq(&env, &mut tc, lam_overflow_bad_1, lam_overflow_bad_2)
        .expect_err("binder #69 with non-sort domain in extra_binders must fail TYPE_EXPECTED");
    assert_eq!(err_overflow.code, "TYPE_EXPECTED");

    // Zero-readback unit-like structure eta: `MyUnit.mk ≡ uval`.
    assert!(
        is_def_eq(&env, &mut tc, umk_c, uval_c).unwrap(),
        "unit-like structure eta must hold between MyUnit.mk and neutral uval"
    );
}

#[test]
fn p2_1_try_lit_nat_val_vs_val_big_and_small_without_unwrap() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let nat_c = arena.intern_const(n_nat, &[]);
    let succ_ty = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
    let arena = finalize_arena(
        arena,
        vec![
            Decl::Inductive(InductiveInfo {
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
                ty: succ_ty,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
        ],
    );
    let (mut env, mut tc) = setup_env(&arena);
    env.well_known.nat = Some(n_nat);
    env.well_known.nat_zero = Some(n_zero);
    env.well_known.nat_succ = Some(n_succ);

    use crate::kernel::nat_fast::NatVal;
    let big_n = tc.pool.mk_nat(NatVal::Big(BigUint::from(1u64) << 80));
    let big_n2 = tc.pool.mk_nat(NatVal::Big(BigUint::from(1u64) << 80));
    let small_n = tc.pool.mk_nat_u64(5);
    let b0 = tc.pool.mk_bvar(0);
    let lam = tc.pool.mk_lam(n_x, nat_c, b0, BinderInfo::Default);

    // Exercising `try_lit_nat_val_vs_val` directly with `LitNatBig` vs non-nat values (`Sort 0`,
    // `Lam`) must return `None`/`Ok(false)` cleanly rather than panicking via `big.unwrap()`.
    let big_v = whnf::intern_expr_to_val(&env, &mut tc, big_n).unwrap();
    let prop_v = whnf::intern_expr_to_val(&env, &mut tc, prop).unwrap();
    let lam_v = whnf::intern_expr_to_val(&env, &mut tc, lam).unwrap();
    let big_raw = *tc.nbe.get_val(big_v);
    assert!(try_lit_nat_val_vs_val(&env, &mut tc, big_raw, prop_v).is_none());
    assert!(try_lit_nat_val_vs_val(&env, &mut tc, big_raw, lam_v).is_none());

    assert!(!is_def_eq(&env, &mut tc, big_n, prop).unwrap());
    assert!(!is_def_eq(&env, &mut tc, big_n, lam).unwrap());
    assert!(!is_def_eq(&env, &mut tc, big_n, small_n).unwrap());
    assert!(is_def_eq(&env, &mut tc, big_n, big_n2).unwrap());
}

#[test]
fn is_val_pure_nat_lit_closures_let_caseson_and_rec_guard() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_rec = arena.intern_name_str(n_nat, "rec");
    let n_pow = arena.intern_name_str(n_nat, "pow");
    let n_g = arena.intern_name_str(NameId::ANONYMOUS, "gRec");
    let n_cases = arena.intern_name_str(n_nat, "casesWrap");
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_ih = arena.intern_name_str(NameId::ANONYMOUS, "ih");

    let lu = arena.intern_level(LevelNode::Param(n_u));
    let sort_u = arena.intern_sort(lu);
    let nat_c = arena.intern_const(n_nat, &[]);
    let zero_c = arena.intern_const(n_zero, &[]);
    let succ_c = arena.intern_const(n_succ, &[]);
    let nat_rec_1 = arena.intern_const(n_rec, &[l1]);
    let nat_rec_u = arena.intern_const(n_rec, &[lu]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);

    let succ_ty = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
    let mot_ty = arena.intern_forall(n_x, nat_c, sort_u, BinderInfo::Default);
    let app_b0_zero = arena.intern_app(b0, zero_c);
    let app_succ_b0 = arena.intern_app(succ_c, b0);
    let app_b2_sb0 = arena.intern_app(b2, app_succ_b0);
    let app_b1_b0 = arena.intern_app(b1, b0);
    let minor_s = arena.intern_forall(n_ih, app_b1_b0, app_b2_sb0, BinderInfo::Default);
    let minor_s_wrap = arena.intern_forall(n_x, nat_c, minor_s, BinderInfo::Default);
    let nat_rec_ret = arena.intern_app(b3, b0);
    let nat_rec_body3 = arena.intern_forall(n_x, nat_c, nat_rec_ret, BinderInfo::Default);
    let nat_rec_body2 = arena.intern_forall(n_x, minor_s_wrap, nat_rec_body3, BinderInfo::Default);
    let nat_rec_body1 = arena.intern_forall(n_x, app_b0_zero, nat_rec_body2, BinderInfo::Default);
    let nat_rec_ty = arena.intern_forall(n_x, mot_ty, nat_rec_body1, BinderInfo::Default);
    let r_z2 = arena.intern_lam(n_x, minor_s_wrap, b1, BinderInfo::Default);
    let r_z1 = arena.intern_lam(n_x, app_b0_zero, r_z2, BinderInfo::Default);
    let rule_z_rhs = arena.intern_lam(n_x, mot_ty, r_z1, BinderInfo::Default);
    let app_b2_b0 = arena.intern_app(b2, b0);
    let rec_rec = arena.intern_app(nat_rec_u, b3);
    let rec_rec = arena.intern_app(rec_rec, b2);
    let rec_rec = arena.intern_app(rec_rec, b1);
    let rec_rec = arena.intern_app(rec_rec, b0);
    let step_inner = arena.intern_app(b1, b0);
    let step_rec = arena.intern_app(step_inner, rec_rec);
    let r_s3 = arena.intern_lam(n_x, nat_c, step_rec, BinderInfo::Default);
    let r_s2 = arena.intern_lam(n_x, minor_s_wrap, r_s3, BinderInfo::Default);
    let r_s1 = arena.intern_lam(n_x, app_b0_zero, r_s2, BinderInfo::Default);
    let rule_s_rhs = arena.intern_lam(n_x, mot_ty, r_s1, BinderInfo::Default);

    let fn_nat1 = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
    let fn_nat2 = arena.intern_forall(n_x, nat_c, fn_nat1, BinderInfo::Default);
    let nat_mot = arena.intern_lam(n_x, nat_c, nat_c, BinderInfo::Default);
    let step_succ = arena.intern_app(succ_c, b0);
    let step_rec_inner = arena.intern_lam(n_ih, nat_c, step_succ, BinderInfo::Default);
    let rec_step_rec = arena.intern_lam(n_x, nat_c, step_rec_inner, BinderInfo::Default);
    let step_cases_inner = arena.intern_lam(n_ih, nat_c, b1, BinderInfo::Default);
    let rec_step_cases = arena.intern_lam(n_x, nat_c, step_cases_inner, BinderInfo::Default);

    let rec_mot = arena.intern_app(nat_rec_1, nat_mot);
    let pow_1 = arena.intern_app(rec_mot, b1);
    let pow_2 = arena.intern_app(pow_1, rec_step_rec);
    let pow_body = arena.intern_app(pow_2, b0);
    let pow_inner = arena.intern_lam(n_x, nat_c, pow_body, BinderInfo::Default);
    let pow_val = arena.intern_lam(n_x, nat_c, pow_inner, BinderInfo::Default);
    let rec_zero = arena.intern_app(rec_mot, zero_c);
    let g_2 = arena.intern_app(rec_zero, rec_step_rec);
    let g_body = arena.intern_app(g_2, b0);
    let g_val = arena.intern_lam(n_x, nat_c, g_body, BinderInfo::Default);
    let cases_2 = arena.intern_app(rec_zero, rec_step_cases);
    let cases_body = arena.intern_app(cases_2, b0);
    let cases_val = arena.intern_lam(n_x, nat_c, cases_body, BinderInfo::Default);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Inductive(InductiveInfo {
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
                ty: succ_ty,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_rec,
                level_params: Box::new([n_u]),
                ty: nat_rec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_zero,
                        nfields: 0,
                        rhs: rule_z_rhs,
                    },
                    RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: rule_s_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_pow,
                level_params: Box::new([]),
                ty: fn_nat2,
                val: pow_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_pow]),
            },
            Decl::Definition {
                name: n_g,
                level_params: Box::new([]),
                ty: fn_nat1,
                val: g_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_g]),
            },
            Decl::Definition {
                name: n_cases,
                level_params: Box::new([]),
                ty: fn_nat1,
                val: cases_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_cases]),
            },
        ],
    );
    let _ = app_b2_b0;
    let (mut env, mut tc) = setup_env(&arena);
    env.ind_metas.insert(
        n_nat,
        InductiveMetadata {
            name: n_nat,
            level_params: Box::new([]),
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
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
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );
    env.well_known.nat = Some(n_nat);
    env.well_known.nat_zero = Some(n_zero);
    env.well_known.nat_succ = Some(n_succ);
    env.well_known.nat_pow = Some(n_pow);

    let lit2 = tc.pool.mk_nat_u64(2);
    let lit32 = tc.pool.mk_nat_u64(32);
    let pow_c = tc.pool.mk_const(n_pow, &[]);
    let g_c = tc.pool.mk_const(n_g, &[]);
    let cases_c = tc.pool.mk_const(n_cases, &[]);
    let rec_1_e = tc.pool.mk_const(n_rec, &[l1]);

    // 1. Closure Thunk with non-empty EnvId + LevelSubstId (`Nat.pow 2 b0` with `env = [32]`)
    let v32 = whnf::intern_val(&mut tc, whnf::NbeVal::LitNatSmall(32));
    let env32 = whnf::intern_env(&mut tc, v32, whnf::EMPTY_ENV, 1);
    let lp_u = tc.scratch.nbe_levels.intern_levels(&[lu]);
    let ls_l1 = tc.scratch.nbe_levels.intern_levels(&[l1]);
    let lsub = tc.scratch.nbe_levels.intern_subst(lp_u, ls_l1);
    let pow_2 = tc.pool.mk_app(pow_c, lit2);
    let pow_2_b0 = tc.pool.mk_app(pow_2, b0);
    let thunk_pow = whnf::intern_thunk_with_env(&env, &mut tc, pow_2_b0, env32, 1, lsub).unwrap();
    assert!(
        heuristics::is_val_pure_nat_lit(&env, &mut tc, thunk_pow),
        "closed-over Nat.pow Thunk must count as pure nat lit"
    );

    // 2. MemoConst (`Nat.pow 2 32`) & casesWrap (`Nat.casesOn`-style ih-unused def)
    let memo_sp2 = tc.nbe.alloc_spine(whnf::NbeSpine {
        arg: v32,
        prev: whnf::EMPTY_SPINE,
    });
    let v2 = tc.nbe.alloc_val(whnf::NbeVal::LitNatSmall(2));
    let memo_sp1 = tc.nbe.alloc_spine(whnf::NbeSpine {
        arg: v2,
        prev: memo_sp2,
    });
    let memo_pow = tc.nbe.alloc_val(whnf::NbeVal::MemoConst {
        name: n_pow,
        levels: whnf::EMPTY_LEVEL_SLICE,
        spine: memo_sp1,
        alloc_delta: whnf::DeltaMode::Off,
    });
    assert!(
        heuristics::is_val_pure_nat_lit(&env, &mut tc, memo_pow),
        "MemoConst Nat.pow must count as pure nat lit"
    );

    let cases_app = tc.pool.mk_app(cases_c, lit32);
    let cases_val_id = whnf::intern_expr_to_val(&env, &mut tc, cases_app).unwrap();
    assert!(
        heuristics::is_val_pure_nat_lit(&env, &mut tc, cases_val_id),
        "ih-unused casesWrap must count as pure nat lit"
    );

    // 3. LetE + let-bound local FVar
    let let_e = tc.pool.mk_let(n_x, nat_c, lit32, pow_2_b0, false);
    let let_v = whnf::intern_expr_to_val(&env, &mut tc, let_e).unwrap();
    assert!(
        heuristics::is_val_pure_nat_lit(&env, &mut tc, let_v),
        "LetE wrapping Nat.pow must count as pure nat lit"
    );
    let let_fv = tc.local_ctx.push_let(nat_c, lit32, BinderInfo::Default);
    let fv_v = whnf::intern_val(
        &mut tc,
        whnf::NbeVal::NeutralFVar {
            fvar: let_fv,
            spine: whnf::EMPTY_SPINE,
        },
    );
    assert!(
        heuristics::is_val_pure_nat_lit(&env, &mut tc, fv_v),
        "let-bound FVar must count as pure nat lit"
    );

    // 4. Negative / unfold-before-literal guards: `gRec` (`ih`-used `Nat.rec`), unbound FVar, bare Lam, direct Nat.rec
    let g_b0 = tc.pool.mk_app(g_c, b0);
    let thunk_g = whnf::intern_thunk_with_env(&env, &mut tc, g_b0, env32, 1, lsub).unwrap();
    assert!(
        !heuristics::is_val_pure_nat_lit(&env, &mut tc, thunk_g),
        "recursive gRec inside closure Thunk must be rejected (unfold-before-literal safety)"
    );
    let let_g = tc.pool.mk_let(n_x, nat_c, g_b0, pow_2_b0, false);
    let let_gv = whnf::intern_expr_to_val(&env, &mut tc, let_g).unwrap();
    assert!(
        !heuristics::is_val_pure_nat_lit(&env, &mut tc, let_gv),
        "recursive gRec inside LetE value must be rejected"
    );
    let dr_1 = tc.pool.mk_app(rec_1_e, nat_mot);
    let dr_2 = tc.pool.mk_app(dr_1, zero_c);
    let dr_3 = tc.pool.mk_app(dr_2, rec_step_rec);
    let direct_rec = tc.pool.mk_app(dr_3, lit32);
    let direct_rec_v = whnf::intern_expr_to_val(&env, &mut tc, direct_rec).unwrap();
    assert!(
        !heuristics::is_val_pure_nat_lit(&env, &mut tc, direct_rec_v),
        "direct Nat.rec with ih used must be rejected"
    );
    let free_fv = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let free_v = whnf::intern_val(
        &mut tc,
        whnf::NbeVal::NeutralFVar {
            fvar: free_fv,
            spine: whnf::EMPTY_SPINE,
        },
    );
    assert!(!heuristics::is_val_pure_nat_lit(&env, &mut tc, free_v));
    let prop_v = whnf::intern_expr_to_val(&env, &mut tc, prop).unwrap();
    assert!(heuristics::is_val_pure_nat_lit(&env, &mut tc, prop_v));
    let pi_v = whnf::intern_expr_to_val(&env, &mut tc, fn_nat1).unwrap();
    assert!(!heuristics::is_val_pure_nat_lit(&env, &mut tc, pi_v));
    let lam_v = whnf::intern_expr_to_val(&env, &mut tc, nat_mot).unwrap();
    assert!(!heuristics::is_val_pure_nat_lit(&env, &mut tc, lam_v));
}

#[test]
fn issue270_defeq_does_not_publish_session_cache_while_temp_inds_non_empty() {
    use crate::sched::session_cache::{ClosedExprId, MonotonicSessionCache};
    use crate::types::{DeclId, InductiveInfo};

    let mut arena = GlobalArena::new();
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_tmp = arena.intern_name_str(NameId::ANONYMOUS, "TempInd");
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let let_prop = arena.intern_let(n_x, type0, prop, prop, false);

    let cache = MonotonicSessionCache::new(&arena, 1024);
    let mut env = KernelEnv::new(&arena);
    env.session_cache = Some(&cache);
    let mut tc = TcState::new(&arena);
    tc.set_decl_context(0, DeclId(0));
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

    assert!(is_def_eq(&env, &mut tc, prop, let_prop).unwrap());
    let c1 = ClosedExprId::try_from_arena(&arena, prop).unwrap();
    let c2 = ClosedExprId::try_from_arena(&arena, let_prop).unwrap();
    assert!(
        !cache.get_defeq_true(c1, c2, DeclId(0)),
        "defeq must NOT publish into MonotonicSessionCache while temp_inds is non-empty"
    );
}

#[test]
fn issue270_lit_nat_vs_expr_checks_level_arity_and_registration() {
    use crate::types::{ConstructorInfo, InductiveInfo};

    let mut arena = GlobalArena::new();
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let nat_c = arena.intern_const(n_nat, &[]);
    let succ_ty = arena.intern_forall(NameId::ANONYMOUS, nat_c, nat_c, BinderInfo::Default);

    // 1. Register genuine `Inductive Nat` while leaving `Nat.zero` / `Nat.succ` UNREGISTERED.
    //    With #266's `validate_nat_lit_prereq`, `LitNat` rejects unregistered `Nat.zero`/`Nat.succ`
    //    with `INVALID_NAT_DECL` (and never equates them with `LitNat`).
    let d_nat = arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_nat,
        level_params: Box::new([]),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        all: Box::new([n_nat]),
        ctors: Box::new([n_zero, n_succ]),
        num_nested: 0,
        is_rec: true,
        is_unsafe: false,
        is_reflexive: false,
    }));
    let mut env_unreg = KernelEnv::new(&arena);
    env_unreg.registered.insert(n_nat, d_nat);
    let mut tc_unreg = TcState::new(&arena);
    let lit0 = tc_unreg.pool.mk_nat_u64(0);
    let lit1 = tc_unreg.pool.mk_nat_u64(1);
    let zero_c = tc_unreg.pool.mk_const(n_zero, &[]);
    let succ_0 = {
        let sc = tc_unreg.pool.mk_const(n_succ, &[]);
        tc_unreg.pool.mk_app(sc, lit0)
    };
    assert_eq!(
        is_def_eq(&env_unreg, &mut tc_unreg, lit0, zero_c)
            .unwrap_err()
            .code,
        "INVALID_NAT_DECL",
        "unregistered Nat.zero must fail Nat literal validation"
    );
    assert_eq!(
        is_def_eq(&env_unreg, &mut tc_unreg, lit1, succ_0)
            .unwrap_err()
            .code,
        "INVALID_NAT_DECL",
        "unregistered Nat.succ 0 must fail Nat literal validation"
    );

    // 2. Registered genuine `Nat.zero` / `Nat.succ`, applied to spurious universe levels (`levels != 0`):
    let d_zero = arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_zero,
        level_params: Box::new([]),
        ty: nat_c,
        indep_ind: n_nat,
        cidx: 0,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    let d_succ = arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_succ,
        level_params: Box::new([]),
        ty: succ_ty,
        indep_ind: n_nat,
        cidx: 1,
        num_params: 0,
        num_fields: 1,
        is_unsafe: false,
    }));
    let mut env_reg = KernelEnv::new(&arena);
    env_reg.registered.insert(n_nat, d_nat);
    env_reg.registered.insert(n_zero, d_zero);
    env_reg.registered.insert(n_succ, d_succ);
    let mut tc_reg = TcState::new(&arena);
    tc_reg.reset_for_decl(&env_reg, &[n_u]);
    let lit0_r = tc_reg.pool.mk_nat_u64(0);
    let lit1_r = tc_reg.pool.mk_nat_u64(1);
    let zero_bad_lvl = tc_reg.pool.mk_const(n_zero, &[lu]);
    let succ_bad_lvl_0 = {
        let sc = tc_reg.pool.mk_const(n_succ, &[lu]);
        tc_reg.pool.mk_app(sc, lit0_r)
    };
    assert!(
        !is_def_eq(&env_reg, &mut tc_reg, lit0_r, zero_bad_lvl).unwrap(),
        "Nat.zero.{{u}} (levels != 0) must not equate with LitNat(0)"
    );
    assert!(
        !is_def_eq(&env_reg, &mut tc_reg, lit1_r, succ_bad_lvl_0).unwrap(),
        "Nat.succ.{{u}} 0 (levels != 0) must not equate with LitNat(1)"
    );
    // Valid 0-level registered `Nat.zero` and `Nat.succ 0` still succeed:
    let zero_ok = tc_reg.pool.mk_const(n_zero, &[]);
    let succ_ok_0 = {
        let sc = tc_reg.pool.mk_const(n_succ, &[]);
        tc_reg.pool.mk_app(sc, lit0_r)
    };
    assert!(is_def_eq(&env_reg, &mut tc_reg, lit0_r, zero_ok).unwrap());
    assert!(is_def_eq(&env_reg, &mut tc_reg, lit1_r, succ_ok_0).unwrap());
}

#[test]
fn defeq_fvar_shortcut_falls_back_to_unit_structure_eta() {
    use crate::kernel::decl::{check_arena, check_arena_parallel};
    use crate::types::{DefinitionSafety, KernelOutcome, ReducibilityHints};

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let nv = arena.intern_name_str(NameId::ANONYMOUS, "v");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let lv = arena.intern_level(LevelNode::Param(nv));
    let l_u_plus_1 = arena.intern_level(LevelNode::Succ(lu));
    let sort_u = arena.intern_sort(lu);
    let sort_v = arena.intern_sort(lv);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let b4 = arena.intern_bvar(4);

    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");
    let nf = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let na = arena.intern_name_str(NameId::ANONYMOUS, "a");
    let nb = arena.intern_name_str(NameId::ANONYMOUS, "b");
    let nh = arena.intern_name_str(NameId::ANONYMOUS, "h");

    // 1. Nat
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_nat_zero = arena.intern_name_str(n_nat, "zero");
    let n_nat_succ = arena.intern_name_str(n_nat, "succ");
    let n_nat_rec = arena.intern_name_str(n_nat, "rec");
    let nat_c = arena.intern_const(n_nat, &[]);
    let nat_zero_c = arena.intern_const(n_nat_zero, &[]);
    let nat_succ_c = arena.intern_const(n_nat_succ, &[]);
    let nat_succ_ty = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let (nat_rec_ty, nat_rec_zero_rhs, nat_rec_succ_rhs) = {
        let m_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
        let z_ty = arena.intern_app(b0, nat_zero_c);
        let s_inner = {
            let rec_ih = arena.intern_app(b2, b0);
            let s_n = arena.intern_app(nat_succ_c, b1);
            let target = arena.intern_app(b3, s_n);
            arena.intern_forall(nh, rec_ih, target, BinderInfo::Default)
        };
        let s_ty = arena.intern_forall(nx, nat_c, s_inner, BinderInfo::Default);
        let major_ret = arena.intern_app(b3, b0);
        let f_major = arena.intern_forall(nx, nat_c, major_ret, BinderInfo::Default);
        let f_s = arena.intern_forall(ny, s_ty, f_major, BinderInfo::Default);
        let f_z = arena.intern_forall(nx, z_ty, f_s, BinderInfo::Default);
        let rec_ty = arena.intern_forall(nx, m_ty, f_z, BinderInfo::Implicit);

        let z_l3 = arena.intern_lam(ny, s_ty, b1, BinderInfo::Default);
        let z_l2 = arena.intern_lam(nx, z_ty, z_l3, BinderInfo::Default);
        let z_rhs = arena.intern_lam(nx, m_ty, z_l2, BinderInfo::Implicit);

        let rec_m = arena.intern_const(n_nat_rec, &[lu]);
        let r1 = arena.intern_app(rec_m, b3);
        let r2 = arena.intern_app(r1, b2);
        let r3 = arena.intern_app(r2, b1);
        let ih = arena.intern_app(r3, b0);
        let sn = arena.intern_app(b1, b0);
        let body = arena.intern_app(sn, ih);
        let s_l4 = arena.intern_lam(nx, nat_c, body, BinderInfo::Default);
        let s_l3 = arena.intern_lam(ny, s_ty, s_l4, BinderInfo::Default);
        let s_l2 = arena.intern_lam(nx, z_ty, s_l3, BinderInfo::Default);
        let s_rhs = arena.intern_lam(nx, m_ty, s_l2, BinderInfo::Implicit);
        (rec_ty, z_rhs, s_rhs)
    };

    // 2. Bool
    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_bool_false = arena.intern_name_str(n_bool, "false");
    let n_bool_true = arena.intern_name_str(n_bool, "true");
    let n_bool_rec = arena.intern_name_str(n_bool, "rec");
    let bool_c = arena.intern_const(n_bool, &[]);
    let bool_false_c = arena.intern_const(n_bool_false, &[]);
    let bool_true_c = arena.intern_const(n_bool_true, &[]);
    let (bool_rec_ty, bool_rhs_false, bool_rhs_true) = {
        let m_ty = arena.intern_forall(nx, bool_c, sort_u, BinderInfo::Default);
        let f_ty = arena.intern_app(b0, bool_false_c);
        let t_ty = arena.intern_app(b1, bool_true_c);
        let ret = arena.intern_app(b3, b0);
        let f_major = arena.intern_forall(nx, bool_c, ret, BinderInfo::Default);
        let f_t = arena.intern_forall(ny, t_ty, f_major, BinderInfo::Default);
        let f_f = arena.intern_forall(nx, f_ty, f_t, BinderInfo::Default);
        let rec_ty = arena.intern_forall(nx, m_ty, f_f, BinderInfo::Implicit);

        let lf3 = arena.intern_lam(ny, t_ty, b1, BinderInfo::Default);
        let lf2 = arena.intern_lam(nx, f_ty, lf3, BinderInfo::Default);
        let lf1 = arena.intern_lam(nx, m_ty, lf2, BinderInfo::Implicit);
        let lt3 = arena.intern_lam(ny, t_ty, b0, BinderInfo::Default);
        let lt2 = arena.intern_lam(nx, f_ty, lt3, BinderInfo::Default);
        let lt1 = arena.intern_lam(nx, m_ty, lt2, BinderInfo::Implicit);
        (rec_ty, lf1, lt1)
    };

    // 3. PUnit.{u} : Sort u (0-field unit-like structure)
    let n_punit = arena.intern_name_str(NameId::ANONYMOUS, "PUnit");
    let n_punit_unit = arena.intern_name_str(n_punit, "unit");
    let n_punit_rec = arena.intern_name_str(n_punit, "rec");
    let punit_v_c = arena.intern_const(n_punit, &[lv]);
    let punit_u1_c = arena.intern_const(n_punit, &[l_u_plus_1]);
    let (punit_rec_ty, punit_rec_rhs) = {
        let unit_v = arena.intern_const(n_punit_unit, &[lv]);
        let m_ty = arena.intern_forall(nx, punit_v_c, sort_u, BinderInfo::Default);
        let c_ty = arena.intern_app(b0, unit_v);
        let ret = arena.intern_app(b2, b0);
        let f_major = arena.intern_forall(nx, punit_v_c, ret, BinderInfo::Default);
        let f_c = arena.intern_forall(ny, c_ty, f_major, BinderInfo::Default);
        let rec_ty = arena.intern_forall(nx, m_ty, f_c, BinderInfo::Implicit);
        let l2 = arena.intern_lam(ny, c_ty, b0, BinderInfo::Default);
        let rhs = arena.intern_lam(nx, m_ty, l2, BinderInfo::Implicit);
        (rec_ty, rhs)
    };

    // 4. Unit : Type 0 (0-field unit-like structure)
    let n_unit = arena.intern_name_str(NameId::ANONYMOUS, "Unit");
    let n_unit_unit = arena.intern_name_str(n_unit, "unit");
    let n_unit_rec = arena.intern_name_str(n_unit, "rec");
    let unit_c = arena.intern_const(n_unit, &[]);
    let unit_unit_c = arena.intern_const(n_unit_unit, &[]);
    let (unit_rec_ty, unit_rec_rhs) = {
        let m_ty = arena.intern_forall(nx, unit_c, sort_u, BinderInfo::Default);
        let c_ty = arena.intern_app(b0, unit_unit_c);
        let ret = arena.intern_app(b2, b0);
        let f_major = arena.intern_forall(nx, unit_c, ret, BinderInfo::Default);
        let f_c = arena.intern_forall(ny, c_ty, f_major, BinderInfo::Default);
        let rec_ty = arena.intern_forall(nx, m_ty, f_c, BinderInfo::Implicit);
        let l2 = arena.intern_lam(ny, c_ty, b0, BinderInfo::Default);
        let rhs = arena.intern_lam(nx, m_ty, l2, BinderInfo::Implicit);
        (rec_ty, rhs)
    };

    // 5. TagUnit (n : Nat) : Type 0 (0-field unit-like structure with 1 Nat parameter)
    let n_tag_unit = arena.intern_name_str(NameId::ANONYMOUS, "TagUnit");
    let n_tag_unit_mk = arena.intern_name_str(n_tag_unit, "mk");
    let n_tag_unit_rec = arena.intern_name_str(n_tag_unit, "rec");
    let tag_unit_c = arena.intern_const(n_tag_unit, &[]);
    let tag_unit_mk_c = arena.intern_const(n_tag_unit_mk, &[]);
    let tag_unit_ty = arena.intern_forall(nx, nat_c, type0, BinderInfo::Default);
    let tag_unit_mk_ty = {
        let ret = arena.intern_app(tag_unit_c, b0);
        arena.intern_forall(nx, nat_c, ret, BinderInfo::Default)
    };
    let (tag_unit_rec_ty, tag_unit_rec_rhs) = {
        let tu_n = arena.intern_app(tag_unit_c, b0);
        let m_ty = arena.intern_forall(ny, tu_n, sort_u, BinderInfo::Default);
        let mk_n = arena.intern_app(tag_unit_mk_c, b1);
        let c_ty = arena.intern_app(b0, mk_n);
        let tu_n2 = arena.intern_app(tag_unit_c, b2);
        let ret = arena.intern_app(b2, b0);
        let f_major = arena.intern_forall(ny, tu_n2, ret, BinderInfo::Default);
        let f_c = arena.intern_forall(ny, c_ty, f_major, BinderInfo::Default);
        let f_m = arena.intern_forall(ny, m_ty, f_c, BinderInfo::Implicit);
        let rec_ty = arena.intern_forall(nx, nat_c, f_m, BinderInfo::Implicit);

        let r2 = arena.intern_lam(ny, c_ty, b0, BinderInfo::Default);
        let r1 = arena.intern_lam(ny, m_ty, r2, BinderInfo::Implicit);
        let rhs = arena.intern_lam(nx, nat_c, r1, BinderInfo::Implicit);
        (rec_ty, rhs)
    };

    // 6. Eq.{u}
    let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
    let n_eq_refl = arena.intern_name_str(n_eq, "refl");
    let n_eq_rec = arena.intern_name_str(n_eq, "rec");
    let eq_u_c = arena.intern_const(n_eq, &[lu]);
    let eq_ty = {
        let f2 = arena.intern_forall(nb, b1, prop, BinderInfo::Default);
        let f1 = arena.intern_forall(na, b0, f2, BinderInfo::Default);
        arena.intern_forall(nx, sort_u, f1, BinderInfo::Implicit)
    };
    let eq_refl_ty = {
        let r1 = arena.intern_app(eq_u_c, b1);
        let r2 = arena.intern_app(r1, b0);
        let ret = arena.intern_app(r2, b0);
        let f1 = arena.intern_forall(na, b0, ret, BinderInfo::Default);
        arena.intern_forall(nx, sort_u, f1, BinderInfo::Implicit)
    };
    let (eq_rec_ty, eq_rec_rhs) = {
        let refl_u = arena.intern_const(n_eq_refl, &[lu]);
        let eq_in_mot = {
            let e1 = arena.intern_app(eq_u_c, b2);
            let e2 = arena.intern_app(e1, b1);
            arena.intern_app(e2, b0)
        };
        let mot_ty = arena.intern_forall(nh, eq_in_mot, sort_v, BinderInfo::Default);
        let mot_pi = arena.intern_forall(nb, b1, mot_ty, BinderInfo::Default);
        let refl_in_minor = {
            let r1 = arena.intern_app(refl_u, b2);
            arena.intern_app(r1, b1)
        };
        let minor_app = arena.intern_app(b0, b1);
        let minor_ty = arena.intern_app(minor_app, refl_in_minor);
        let eq_major = {
            let e1 = arena.intern_app(eq_u_c, b4);
            let e2 = arena.intern_app(e1, b3);
            arena.intern_app(e2, b0)
        };
        let ret_app = arena.intern_app(b3, b1);
        let rec_ret = arena.intern_app(ret_app, b0);
        let f5 = arena.intern_forall(nh, eq_major, rec_ret, BinderInfo::Default);
        let f4 = arena.intern_forall(nb, b3, f5, BinderInfo::Implicit);
        let f3 = arena.intern_forall(ny, minor_ty, f4, BinderInfo::Default);
        let f2 = arena.intern_forall(ny, mot_pi, f3, BinderInfo::Implicit);
        let f1 = arena.intern_forall(na, b0, f2, BinderInfo::Implicit);
        let rec_ty = arena.intern_forall(nx, sort_u, f1, BinderInfo::Implicit);

        let l4 = arena.intern_lam(ny, minor_ty, b0, BinderInfo::Default);
        let l3 = arena.intern_lam(ny, mot_pi, l4, BinderInfo::Implicit);
        let l2 = arena.intern_lam(na, b0, l3, BinderInfo::Implicit);
        let rhs = arena.intern_lam(nx, sort_u, l2, BinderInfo::Implicit);
        (rec_ty, rhs)
    };

    // Helper Def for Bool-dependent type: Bool.rec (fun _ => Sort (u+1)) PUnit.{u+1} (Nat -> PUnit.{u+1}) b
    let n_bool_dep_ty = arena.intern_name_str(NameId::ANONYMOUS, "BoolDepPUnit");
    let l_u_plus_2 = arena.intern_level(LevelNode::Succ(l_u_plus_1));
    let sort_u1 = arena.intern_sort(l_u_plus_1);
    let bool_dep_ty_ty = arena.intern_forall(nb, bool_c, sort_u1, BinderInfo::Default);
    let bool_dep_ty_val = {
        let b_rec = arena.intern_const(n_bool_rec, &[l_u_plus_2]);
        let m = arena.intern_lam(nx, bool_c, sort_u1, BinderInfo::Default);
        let nat_to_punit = arena.intern_forall(nx, nat_c, punit_u1_c, BinderInfo::Default);
        let r1 = arena.intern_app(b_rec, m);
        let r2 = arena.intern_app(r1, punit_u1_c);
        let r3 = arena.intern_app(r2, nat_to_punit);
        let body = arena.intern_app(r3, b0);
        arena.intern_lam(nb, bool_c, body, BinderInfo::Default)
    };

    let lit0 = arena.intern_nat_u64(0);
    let lit1 = arena.intern_nat_u64(1);
    let lit2 = arena.intern_nat_u64(2);
    let lit3 = arena.intern_nat_u64(3);
    let lit7 = arena.intern_nat_u64(7);

    // Theorem 1 (Airmongsity live reproducer):
    // theorem eta_fvar_punit_0.{u} (f : Nat -> PUnit.{u + 1}) : f 0 = f 7 := rfl
    let n_thm_punit = arena.intern_name_str(NameId::ANONYMOUS, "eta_fvar_punit_0");
    let nat_to_punit_u1 = arena.intern_forall(nx, nat_c, punit_u1_c, BinderInfo::Default);
    let (thm_punit_ty, thm_punit_val) = {
        let eq_c = arena.intern_const(n_eq, &[l_u_plus_1]);
        let refl_c = arena.intern_const(n_eq_refl, &[l_u_plus_1]);
        let f0 = arena.intern_app(b0, lit0);
        let f7 = arena.intern_app(b0, lit7);
        let e1 = arena.intern_app(eq_c, punit_u1_c);
        let e2 = arena.intern_app(e1, f0);
        let e3 = arena.intern_app(e2, f7);
        let ty = arena.intern_forall(nf, nat_to_punit_u1, e3, BinderInfo::Default);
        let r1 = arena.intern_app(refl_c, punit_u1_c);
        let r2 = arena.intern_app(r1, f0);
        let val = arena.intern_lam(nf, nat_to_punit_u1, r2, BinderInfo::Default);
        (ty, val)
    };

    // Theorem 2: (f : Nat -> Unit) : f 0 = f 1 := rfl
    let n_thm_unit = arena.intern_name_str(NameId::ANONYMOUS, "eta_fvar_unit_0");
    let nat_to_unit = arena.intern_forall(nx, nat_c, unit_c, BinderInfo::Default);
    let (thm_unit_ty, thm_unit_val) = {
        let eq_c = arena.intern_const(n_eq, &[l1]);
        let refl_c = arena.intern_const(n_eq_refl, &[l1]);
        let f0 = arena.intern_app(b0, lit0);
        let f1 = arena.intern_app(b0, lit1);
        let e1 = arena.intern_app(eq_c, unit_c);
        let e2 = arena.intern_app(e1, f0);
        let e3 = arena.intern_app(e2, f1);
        let ty = arena.intern_forall(nf, nat_to_unit, e3, BinderInfo::Default);
        let r1 = arena.intern_app(refl_c, unit_c);
        let r2 = arena.intern_app(r1, f0);
        let val = arena.intern_lam(nf, nat_to_unit, r2, BinderInfo::Default);
        (ty, val)
    };

    // Theorem 3: multi-arg FVar (f : Nat -> Nat -> PUnit.{u + 1}) : f 0 1 = f 2 3 := rfl
    let n_thm_multi = arena.intern_name_str(NameId::ANONYMOUS, "eta_fvar_punit_multiarg");
    let nat_nat_to_punit_u1 = arena.intern_forall(ny, nat_c, nat_to_punit_u1, BinderInfo::Default);
    let (thm_multi_ty, thm_multi_val) = {
        let eq_c = arena.intern_const(n_eq, &[l_u_plus_1]);
        let refl_c = arena.intern_const(n_eq_refl, &[l_u_plus_1]);
        let f0 = arena.intern_app(b0, lit0);
        let f01 = arena.intern_app(f0, lit1);
        let f2 = arena.intern_app(b0, lit2);
        let f23 = arena.intern_app(f2, lit3);
        let e1 = arena.intern_app(eq_c, punit_u1_c);
        let e2 = arena.intern_app(e1, f01);
        let e3 = arena.intern_app(e2, f23);
        let ty = arena.intern_forall(nf, nat_nat_to_punit_u1, e3, BinderInfo::Default);
        let r1 = arena.intern_app(refl_c, punit_u1_c);
        let r2 = arena.intern_app(r1, f01);
        let val = arena.intern_lam(nf, nat_nat_to_punit_u1, r2, BinderInfo::Default);
        (ty, val)
    };

    // Theorem 4: unequal spine lengths on same FVar:
    // (f : (b : Bool) -> BoolDepPUnit.{u} b) : f true 0 = f false := rfl
    let n_thm_diff_len = arena.intern_name_str(NameId::ANONYMOUS, "eta_fvar_punit_diff_spine_len");
    let dep_fn_ty = {
        let dep_c = arena.intern_const(n_bool_dep_ty, &[lu]);
        let ret = arena.intern_app(dep_c, b0);
        arena.intern_forall(nb, bool_c, ret, BinderInfo::Default)
    };
    let (thm_diff_len_ty, thm_diff_len_val) = {
        let eq_c = arena.intern_const(n_eq, &[l_u_plus_1]);
        let refl_c = arena.intern_const(n_eq_refl, &[l_u_plus_1]);
        let f_t = arena.intern_app(b0, bool_true_c);
        let f_t_0 = arena.intern_app(f_t, lit0);
        let f_f = arena.intern_app(b0, bool_false_c);
        let e1 = arena.intern_app(eq_c, punit_u1_c);
        let e2 = arena.intern_app(e1, f_t_0);
        let e3 = arena.intern_app(e2, f_f);
        let ty = arena.intern_forall(nf, dep_fn_ty, e3, BinderInfo::Default);
        let r1 = arena.intern_app(refl_c, punit_u1_c);
        let r2 = arena.intern_app(r1, f_t_0);
        let val = arena.intern_lam(nf, dep_fn_ty, r2, BinderInfo::Default);
        (ty, val)
    };

    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_nat]),
            ctors: Box::new([n_nat_zero, n_nat_succ]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_nat_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_nat_succ,
                level_params: Box::new([]),
                ty: nat_succ_ty,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_nat_rec,
            level_params: Box::new([nu]),
            ty: nat_rec_ty,
            all: Box::new([n_nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: n_nat_zero,
                    nfields: 0,
                    rhs: nat_rec_zero_rhs,
                },
                RecursorRule {
                    ctor: n_nat_succ,
                    nfields: 1,
                    rhs: nat_rec_succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_bool,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_bool]),
            ctors: Box::new([n_bool_false, n_bool_true]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_bool_false,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_bool_true,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_bool_rec,
            level_params: Box::new([nu]),
            ty: bool_rec_ty,
            all: Box::new([n_bool]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: n_bool_false,
                    nfields: 0,
                    rhs: bool_rhs_false,
                },
                RecursorRule {
                    ctor: n_bool_true,
                    nfields: 0,
                    rhs: bool_rhs_true,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_punit,
            level_params: Box::new([nv]),
            ty: sort_v,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_punit]),
            ctors: Box::new([n_punit_unit]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_punit_unit,
            level_params: Box::new([nv]),
            ty: punit_v_c,
            indep_ind: n_punit,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_punit_rec,
            level_params: Box::new([nu, nv]),
            ty: punit_rec_ty,
            all: Box::new([n_punit]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_punit_unit,
                nfields: 0,
                rhs: punit_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_unit,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_unit]),
            ctors: Box::new([n_unit_unit]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_unit_unit,
            level_params: Box::new([]),
            ty: unit_c,
            indep_ind: n_unit,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_unit_rec,
            level_params: Box::new([nu]),
            ty: unit_rec_ty,
            all: Box::new([n_unit]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_unit_unit,
                nfields: 0,
                rhs: unit_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_tag_unit,
            level_params: Box::new([]),
            ty: tag_unit_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([n_tag_unit]),
            ctors: Box::new([n_tag_unit_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_tag_unit_mk,
            level_params: Box::new([]),
            ty: tag_unit_mk_ty,
            indep_ind: n_tag_unit,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_tag_unit_rec,
            level_params: Box::new([nu]),
            ty: tag_unit_rec_ty,
            all: Box::new([n_tag_unit]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_tag_unit_mk,
                nfields: 0,
                rhs: tag_unit_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_eq,
            level_params: Box::new([nu]),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: Box::new([n_eq]),
            ctors: Box::new([n_eq_refl]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_eq_refl,
            level_params: Box::new([nu]),
            ty: eq_refl_ty,
            indep_ind: n_eq,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_eq_rec,
            level_params: Box::new([nv, nu]),
            ty: eq_rec_ty,
            all: Box::new([n_eq]),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_eq_refl,
                nfields: 0,
                rhs: eq_rec_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );
    arena.push_decl(Decl::Definition {
        name: n_bool_dep_ty,
        level_params: Box::new([nu]),
        ty: bool_dep_ty_ty,
        val: bool_dep_ty_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([n_bool_dep_ty]),
    });
    arena.push_decl(Decl::Theorem {
        name: n_thm_punit,
        level_params: Box::new([nu]),
        ty: thm_punit_ty,
        val: thm_punit_val,
        all: Box::new([n_thm_punit]),
    });
    arena.push_decl(Decl::Theorem {
        name: n_thm_unit,
        level_params: Box::new([]),
        ty: thm_unit_ty,
        val: thm_unit_val,
        all: Box::new([n_thm_unit]),
    });
    arena.push_decl(Decl::Theorem {
        name: n_thm_multi,
        level_params: Box::new([nu]),
        ty: thm_multi_ty,
        val: thm_multi_val,
        all: Box::new([n_thm_multi]),
    });
    arena.push_decl(Decl::Theorem {
        name: n_thm_diff_len,
        level_params: Box::new([nu]),
        ty: thm_diff_len_ty,
        val: thm_diff_len_val,
        all: Box::new([n_thm_diff_len]),
    });

    // Verify all 4 positive theorems pass full sequential & 4T parallel kernel checking.
    let res_1t = check_arena(&arena);
    assert!(
        matches!(res_1t, KernelOutcome::Accepted),
        "1T positive Structure-eta on NeutralFVar failed: {:?}",
        res_1t
    );
    let res_4t = check_arena_parallel(&arena, 4);
    assert!(
        matches!(res_4t, KernelOutcome::Accepted),
        "4T positive Structure-eta on NeutralFVar failed: {:?}",
        res_4t
    );

    // Direct is_def_eq checks for TagUnit (parameterized 0-field unit structure) & GC stress under FVarShortcutArgs.
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let tag_dep_fn_ty = {
        let tu_b0 = arena.intern_app(tag_unit_c, b0);
        arena.intern_forall(nx, nat_c, tu_b0, BinderInfo::Default)
    };
    {
        let (mut env, mut tc) = setup_env(&arena);
        env.ind_metas.insert(
            n_unit,
            InductiveMetadata {
                name: n_unit,
                level_params: Box::new([]),
                all: Box::new([n_unit]),
                ctors: Box::new([n_unit_unit]),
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
                    ctor_name: Some(n_unit_unit),
                    num_params: 0,
                    num_fields: 0,
                    is_unit_like: true,
                },
            },
        );
        env.ind_metas.insert(
            n_tag_unit,
            InductiveMetadata {
                name: n_tag_unit,
                level_params: Box::new([]),
                all: Box::new([n_tag_unit]),
                ctors: Box::new([n_tag_unit_mk]),
                num_params: 1,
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
                    ctor_name: Some(n_tag_unit_mk),
                    num_params: 1,
                    num_fields: 0,
                    is_unit_like: true,
                },
            },
        );
        let fv_tag = tc.local_ctx.push_local(tag_dep_fn_ty, BinderInfo::Default);
        let fv_tag_e = tc.pool.mk_fvar(fv_tag);
        let tag_f0 = tc.pool.mk_app(fv_tag_e, lit0);
        let tag_f7 = tc.pool.mk_app(fv_tag_e, lit7);
        assert!(
            is_def_eq(&env, &mut tc, tag_f0, tag_f0).unwrap(),
            "TagUnit same args should succeed"
        );
        assert!(
            !is_def_eq(&env, &mut tc, tag_f0, tag_f7).unwrap(),
            "TagUnit 0 vs TagUnit 7 have distinct parameter indices and must NOT be equated"
        );

        // Trigger Cheney GC inside FVarShortcutArgs arg comparison to verify cur1/cur2 GC rooting.
        let fv_unit = tc.local_ctx.push_local(nat_to_unit, BinderInfo::Default);
        let fv_nat = tc.local_ctx.push_local(nat_to_nat, BinderInfo::Default);
        let fv_unit_e = tc.pool.mk_fvar(fv_unit);
        let fv_nat_e = tc.pool.mk_fvar(fv_nat);
        let rec_nat = tc.pool.mk_const(n_nat_rec, &[l1]);
        let rec_motive = tc.pool.mk_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let rec_step = {
            let pb0 = tc.pool.mk_bvar(0);
            let inner = tc.pool.mk_app(nat_succ_c, pb0);
            let l_ih = tc.pool.mk_lam(ny, nat_c, inner, BinderInfo::Default);
            tc.pool.mk_lam(nx, nat_c, l_ih, BinderInfo::Default)
        };
        let n25000 = tc.pool.mk_nat_u64(25_000);
        let big_lhs = {
            let r1 = tc.pool.mk_app(rec_nat, rec_motive);
            let r2 = tc.pool.mk_app(r1, lit0);
            let r3 = tc.pool.mk_app(r2, rec_step);
            tc.pool.mk_app(r3, n25000)
        };
        let big_rhs = {
            let r1 = tc.pool.mk_app(rec_nat, rec_motive);
            let r2 = tc.pool.mk_app(r1, lit1);
            let r3 = tc.pool.mk_app(r2, rec_step);
            tc.pool.mk_app(r3, n25000)
        };
        let u_big_lhs = tc.pool.mk_app(fv_unit_e, big_lhs);
        let u_big_rhs = tc.pool.mk_app(fv_unit_e, big_rhs);
        assert!(
            is_def_eq(&env, &mut tc, u_big_lhs, u_big_rhs).unwrap(),
            "Unit Structure-eta fallback must preserve cur1/cur2 across GC inside FVarShortcutArgs"
        );
        let n_big_lhs = tc.pool.mk_app(fv_nat_e, big_lhs);
        let n_big_rhs = tc.pool.mk_app(fv_nat_e, big_rhs);
        assert!(
            !is_def_eq(&env, &mut tc, n_big_lhs, n_big_rhs).unwrap(),
            "Non-unit Nat->Nat FVar must return false after GC inside FVarShortcutArgs"
        );
    }

    // Negative check: (f : Nat -> Nat) : f 0 = f 7 := rfl MUST be rejected (non-unit type).
    let n_thm_bad_nat = arena.intern_name_str(NameId::ANONYMOUS, "bad_fvar_nat_rfl");
    let (bad_nat_ty, bad_nat_val) = {
        let eq_c = arena.intern_const(n_eq, &[l1]);
        let refl_c = arena.intern_const(n_eq_refl, &[l1]);
        let f0 = arena.intern_app(b0, lit0);
        let f7 = arena.intern_app(b0, lit7);
        let e1 = arena.intern_app(eq_c, nat_c);
        let e2 = arena.intern_app(e1, f0);
        let e3 = arena.intern_app(e2, f7);
        let ty = arena.intern_forall(nf, nat_to_nat, e3, BinderInfo::Default);
        let r1 = arena.intern_app(refl_c, nat_c);
        let r2 = arena.intern_app(r1, f0);
        let val = arena.intern_lam(nf, nat_to_nat, r2, BinderInfo::Default);
        (ty, val)
    };
    arena.push_decl(Decl::Theorem {
        name: n_thm_bad_nat,
        level_params: Box::new([]),
        ty: bad_nat_ty,
        val: bad_nat_val,
        all: Box::new([n_thm_bad_nat]),
    });
    let neg_res = check_arena(&arena);
    assert!(
        matches!(neg_res, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
        "f 0 = f 7 for Nat -> Nat must be rejected with TYPE_MISMATCH: {:?}",
        neg_res
    );
}

#[test]
fn wrapper_abs_eval_val_preserves_forward_spine_order() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let n_tag = arena.intern_name_str(NameId::ANONYMOUS, "Tag");
    let n_a = arena.intern_name_str(n_tag, "a");
    let n_b = arena.intern_name_str(n_tag, "b");
    let n_rec = arena.intern_name_str(n_tag, "rec");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let tag_c = arena.intern_const(n_tag, &[]);
    let a_c = arena.intern_const(n_a, &[]);
    let b_c = arena.intern_const(n_b, &[]);
    let motive_ty = arena.intern_forall(n_x, tag_c, type0, BinderInfo::Default);
    let motive_val = arena.intern_lam(n_x, tag_c, tag_c, BinderInfo::Default);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Inductive(InductiveInfo {
                name: n_tag,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_tag]),
                ctors: Box::new([n_a, n_b]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_a,
                level_params: Box::new([]),
                ty: tag_c,
                indep_ind: n_tag,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_b,
                level_params: Box::new([]),
                ty: tag_c,
                indep_ind: n_tag,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_rec,
                level_params: Box::new([]),
                ty: motive_ty,
                all: Box::new([n_tag]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }),
        ],
    );
    let (mut env, mut tc) = setup_env(&arena);
    env.ind_metas.insert(
        n_tag,
        InductiveMetadata {
            name: n_tag,
            level_params: Box::new([]),
            all: Box::new([n_tag]),
            ctors: Box::new([n_a, n_b]),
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
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );

    let v_motive = whnf::intern_expr_to_val(&env, &mut tc, motive_val).unwrap();
    let v_a = whnf::intern_expr_to_val(&env, &mut tc, a_c).unwrap();
    let v_b = whnf::intern_expr_to_val(&env, &mut tc, b_c).unwrap();

    // Forward SpineId order: head = arg0 (motive), then minor_a = b, minor_b = a, major = a.
    let build_spine = |tc: &mut TcState<'_>, args: &[ValId]| -> SpineId {
        let mut sp = EMPTY_SPINE;
        for &arg in args.iter().rev() {
            sp = whnf::intern_spine(tc, arg, sp);
        }
        sp
    };

    let sp_a = build_spine(&mut tc, &[v_motive, v_b, v_a, v_a]);
    let rec_a_lazy = whnf::intern_val(
        &mut tc,
        NbeVal::ConstLazy {
            name: n_rec,
            levels: whnf::EMPTY_LEVEL_SLICE,
            spine: sp_a,
        },
    );
    let rec_a_memo = tc.nbe.alloc_val(NbeVal::MemoConst {
        name: n_rec,
        levels: whnf::EMPTY_LEVEL_SLICE,
        spine: sp_a,
        alloc_delta: DeltaMode::Full,
    });
    let sp_b = build_spine(&mut tc, &[v_motive, v_b, v_a, v_b]);
    let rec_b_lazy = whnf::intern_val(
        &mut tc,
        NbeVal::ConstLazy {
            name: n_rec,
            levels: whnf::EMPTY_LEVEL_SLICE,
            spine: sp_b,
        },
    );

    let mut budget = 64;
    assert_eq!(
        heuristics::wrapper_abs_eval_val(&env, &tc, tc.decl_cutoff, rec_a_lazy, &mut budget, 8),
        Some(n_b),
        "Tag.rec motive Tag.b Tag.a Tag.a must evaluate to Tag.b using forward SpineId order"
    );
    budget = 64;
    assert_eq!(
        heuristics::wrapper_abs_eval_val(&env, &tc, tc.decl_cutoff, rec_a_memo, &mut budget, 8),
        Some(n_b),
        "MemoConst Tag.rec must also preserve forward SpineId order"
    );
    budget = 64;
    assert_eq!(
        heuristics::wrapper_abs_eval_val(&env, &tc, tc.decl_cutoff, rec_b_lazy, &mut budget, 8),
        Some(n_a),
        "Tag.rec motive Tag.b Tag.a Tag.b must evaluate to Tag.a using forward SpineId order"
    );
}

#[test]
fn defeq_closure_env_shortcut_ignores_dead_popped_fvar() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

    let t_c = arena.intern_const(n_t, &[]);
    let t_to_t = arena.intern_forall(n_x, t_c, t_c, BinderInfo::Default);
    let f_c = arena.intern_const(n_f, &[]);
    let x_c = arena.intern_const(n_x, &[]);
    let y_c = arena.intern_const(n_y, &[]);

    // Body `f (BVar 1)` has `loose_bvar_range = 2`, using ONLY BVar(1) and leaving BVar(0) dead.
    let b1 = arena.intern_bvar(1);
    let body = arena.intern_app(f_c, b1);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_t,
                level_params: Box::new([]),
                ty: type0,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_f,
                level_params: Box::new([]),
                ty: t_to_t,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_x,
                level_params: Box::new([]),
                ty: t_c,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_y,
                level_params: Box::new([]),
                ty: t_c,
                is_unsafe: false,
            },
        ],
    );
    let (env, mut tc) = setup_env(&arena);

    let vx = whnf::intern_expr_to_val(&env, &mut tc, x_c).unwrap();
    let vy = whnf::intern_expr_to_val(&env, &mut tc, y_c).unwrap();

    // Push a temporary local FVar into env1 at dead BVar(0), then pop it from local_ctx
    // (mirroring a closure cached by `val_app_memo` whose unused env slot holds a popped FVar).
    let saved = tc.local_ctx.len();
    let fv_dead = tc.local_ctx.push_local(t_c, BinderInfo::Default);
    let v_dead = whnf::intern_val(
        &mut tc,
        NbeVal::NeutralFVar {
            fvar: fv_dead,
            spine: EMPTY_SPINE,
        },
    );
    tc.local_ctx.pop_to(saved);
    assert!(tc.local_ctx.get(fv_dead).is_none());

    let fv_live = tc.local_ctx.push_local(t_c, BinderInfo::Default);
    let v_live = whnf::intern_val(
        &mut tc,
        NbeVal::NeutralFVar {
            fvar: fv_live,
            spine: EMPTY_SPINE,
        },
    );

    let env1_base = whnf::intern_env(&mut tc, vx, EMPTY_ENV, 1);
    let env1 = whnf::intern_env(&mut tc, v_dead, env1_base, 2);
    let env2_base = whnf::intern_env(&mut tc, vx, EMPTY_ENV, 1);
    let env2 = whnf::intern_env(&mut tc, v_live, env2_base, 2);
    let env3_base = whnf::intern_env(&mut tc, vy, EMPTY_ENV, 1);
    let env3 = whnf::intern_env(&mut tc, v_live, env3_base, 2);

    let th1 = whnf::intern_thunk_with_env(&env, &mut tc, body, env1, 2, EMPTY_LEVEL_SUBST).unwrap();
    let th2 = whnf::intern_thunk_with_env(&env, &mut tc, body, env2, 2, EMPTY_LEVEL_SUBST).unwrap();
    let th3 = whnf::intern_thunk_with_env(&env, &mut tc, body, env3, 2, EMPTY_LEVEL_SUBST).unwrap();

    let mut ds = tc.scratch.take_defeq_val_scratch();
    let eq_pairs = try_same_expr_closure_env_shortcut(&env, &mut tc, th1, th2, &ds);
    assert_eq!(
        eq_pairs,
        Some(EMPTY_PAIR_SLICE),
        "Dead popped FVar at unused BVar(0) must be ignored by closure env shortcut"
    );

    let neq_pairs = try_same_expr_closure_env_shortcut(&env, &mut tc, th1, th3, &ds)
        .expect("Differing live BVar(1) should produce exactly one pair");
    assert_eq!(neq_pairs.len, 1);
    assert_eq!(
        tc.scratch.defeq_val_pair_buf[neq_pairs.start as usize],
        (vx, vy),
        "Only the live BVar(1) pair (x, y) may be queued, never the dead popped FVar"
    );
    pop_val_pair_slice(&mut tc.scratch.defeq_val_pair_buf, neq_pairs);

    // End-to-end check via `is_def_eq_val_loop` must not error with UNKNOWN_FVAR.
    let mut collector = whnf::NbeCollector::new(&tc);
    assert!(
        is_def_eq_val_loop(&env, &mut tc, th1, th2, &mut collector, &mut ds).unwrap(),
        "th1 and th2 must be defeq without touching dead popped FVar(0)"
    );
    assert!(
        !is_def_eq_val_loop(&env, &mut tc, th1, th3, &mut collector, &mut ds).unwrap(),
        "th1 and th3 must cleanly return false without UNKNOWN_FVAR"
    );
    tc.scratch.return_defeq_val_scratch(ds);
}

#[test]
fn defeq_reintern_stuck_full_recursor_major_preserves_dag_sharing() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_nat_zero = arena.intern_name_str(n_nat, "zero");
    let n_nat_succ = arena.intern_name_str(n_nat, "succ");
    let n_nat_rec = arena.intern_name_str(n_nat, "rec");
    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_bool_false = arena.intern_name_str(n_bool, "false");
    let n_bool_true = arena.intern_name_str(n_bool, "true");
    let n_bool_rec = arena.intern_name_str(n_bool, "rec");
    let n_comb = arena.intern_name_str(NameId::ANONYMOUS, "comb");
    let n_seed = arena.intern_name_str(NameId::ANONYMOUS, "seed");
    let n_dag = arena.intern_name_str(NameId::ANONYMOUS, "dag");
    let n_lhs = arena.intern_name_str(NameId::ANONYMOUS, "lhs");
    let n_rhs = arena.intern_name_str(NameId::ANONYMOUS, "rhs");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

    let nat_c = arena.intern_const(n_nat, &[]);
    let bool_c = arena.intern_const(n_bool, &[]);
    let bool_true_c = arena.intern_const(n_bool_true, &[]);
    let bool_false_c = arena.intern_const(n_bool_false, &[]);
    let comb_c = arena.intern_const(n_comb, &[]);
    let seed_c = arena.intern_const(n_seed, &[]);
    let nat_rec_c = arena.intern_const(n_nat_rec, &[]);
    let bool_rec_c = arena.intern_const(n_bool_rec, &[]);

    let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
    let bool_to_bool = arena.intern_forall(n_x, bool_c, bool_c, BinderInfo::Default);
    let comb_ty = arena.intern_forall(n_x, bool_c, bool_to_bool, BinderInfo::Default);

    // `dag n := Nat.rec (fun _ => Bool) seed (fun _ ih => comb ih ih) n`
    // Evaluating `dag 26` in `DeltaMode::Full` creates a 26-level binary DAG with 2^26 paths.
    let dag_val = {
        let b0 = arena.intern_bvar(0);
        let motive = arena.intern_lam(n_x, nat_c, bool_c, BinderInfo::Default);
        let c1 = arena.intern_app(comb_c, b0);
        let c2 = arena.intern_app(c1, b0);
        let step_ih = arena.intern_lam(n_y, bool_c, c2, BinderInfo::Default);
        let step = arena.intern_lam(n_x, nat_c, step_ih, BinderInfo::Default);
        let r1 = arena.intern_app(nat_rec_c, motive);
        let r2 = arena.intern_app(r1, seed_c);
        let r3 = arena.intern_app(r2, step);
        let body = arena.intern_app(r3, b0);
        arena.intern_lam(n_x, nat_c, body, BinderInfo::Default)
    };
    let dag_ty = arena.intern_forall(n_x, nat_c, bool_c, BinderInfo::Default);
    let dag_c = arena.intern_const(n_dag, &[]);

    // `lhs` and `rhs` both unfold (at different heights) to `Bool.rec (fun _ => Bool) false true (dag 26)`.
    let make_bool_rec_dag = |arena: &mut GlobalArena| {
        let motive = arena.intern_lam(n_x, bool_c, bool_c, BinderInfo::Default);
        let n26 = arena.intern_nat_u64(26);
        let major = arena.intern_app(dag_c, n26);
        let r1 = arena.intern_app(bool_rec_c, motive);
        let r2 = arena.intern_app(r1, bool_false_c);
        let r3 = arena.intern_app(r2, bool_true_c);
        arena.intern_app(r3, major)
    };
    let lhs_body = make_bool_rec_dag(&mut arena);
    let rhs_body = make_bool_rec_dag(&mut arena);

    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    // Nat.rec rules: zero => minor_zero; succ n => minor_succ n (rec ... n)
    let nat_zero_rhs = {
        let l3 = arena.intern_lam(n_y, nat_c, b1, BinderInfo::Default);
        let l2 = arena.intern_lam(n_x, nat_c, l3, BinderInfo::Default);
        arena.intern_lam(n_x, nat_c, l2, BinderInfo::Default)
    };
    let nat_succ_rhs = {
        // (motive, mz, ms, n) => ms n (Nat.rec motive mz ms n)
        let r1 = arena.intern_app(nat_rec_c, b3);
        let r2 = arena.intern_app(r1, b2);
        let r3 = arena.intern_app(r2, b1);
        let ih = arena.intern_app(r3, b0);
        let ms_n = arena.intern_app(b1, b0);
        let app = arena.intern_app(ms_n, ih);
        let l4 = arena.intern_lam(n_x, nat_c, app, BinderInfo::Default);
        let l3 = arena.intern_lam(n_y, nat_c, l4, BinderInfo::Default);
        let l2 = arena.intern_lam(n_x, nat_c, l3, BinderInfo::Default);
        arena.intern_lam(n_x, nat_c, l2, BinderInfo::Default)
    };

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Inductive(InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_nat_zero, n_nat_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_nat_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_nat_succ,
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
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_nat_zero,
                        nfields: 0,
                        rhs: nat_zero_rhs,
                    },
                    RecursorRule {
                        ctor: n_nat_succ,
                        nfields: 1,
                        rhs: nat_succ_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_bool,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_bool]),
                ctors: Box::new([n_bool_false, n_bool_true]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_bool_false,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_bool_true,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: n_bool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_bool_rec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([n_bool]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Axiom {
                name: n_comb,
                level_params: Box::new([]),
                ty: comb_ty,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_seed,
                level_params: Box::new([]),
                ty: bool_c,
                is_unsafe: false,
            },
            Decl::Definition {
                name: n_dag,
                level_params: Box::new([]),
                ty: dag_ty,
                val: dag_val,
                hints: ReducibilityHints::Regular(2),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_dag]),
            },
            Decl::Definition {
                name: n_lhs,
                level_params: Box::new([]),
                ty: bool_c,
                val: lhs_body,
                hints: ReducibilityHints::Regular(3),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_lhs]),
            },
            Decl::Definition {
                name: n_rhs,
                level_params: Box::new([]),
                ty: bool_c,
                val: rhs_body,
                hints: ReducibilityHints::Regular(4),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_rhs]),
            },
        ],
    );
    let (env, mut tc) = setup_env(&arena);
    let lhs_c = tc.pool.mk_const(n_lhs, &[]);
    let rhs_c = tc.pool.mk_const(n_rhs, &[]);
    let t0 = std::time::Instant::now();
    assert!(
        is_def_eq(&env, &mut tc, lhs_c, rhs_c).unwrap(),
        "lhs and rhs with shared 26-level stuck Bool.rec major must be defeq"
    );
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(2),
        "reintern_val_dag must collapse stuck 26-level DAG in milliseconds, took {:?}",
        t0.elapsed()
    );
}

#[test]
fn issue270_session_cache_reads_bypassed_while_temp_inds_non_empty() {
    use crate::sched::session_cache::{ClosedExprId, MonotonicSessionCache};
    use crate::types::{DeclId, InductiveInfo};

    let mut arena = GlobalArena::new();
    let n_tmp = arena.intern_name_str(NameId::ANONYMOUS, "TempIndRead");
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let tmp_c = arena.intern_const(n_tmp, &[]);

    let cache = MonotonicSessionCache::new(&arena, 1024);
    let c_prop = ClosedExprId::try_from_arena(&arena, prop).unwrap();
    let c_type0 = ClosedExprId::try_from_arena(&arena, type0).unwrap();
    let c_tmp = ClosedExprId::try_from_arena(&arena, tmp_c).unwrap();
    // Pre-seed sentinel entries into session_cache (unrelated to temp_inds).
    cache.insert_defeq_true(c_prop, c_type0, DeclId(0));
    cache.insert_infer_type(c_tmp, c_type0, DeclId(0));

    let mut env = KernelEnv::new(&arena);
    env.session_cache = Some(&cache);
    let mut tc = TcState::new(&arena);
    tc.set_decl_context(0, DeclId(0));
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

    // Must bypass session_cache defeq read and return false (`Prop != Type 0`).
    assert!(
        !is_def_eq(&env, &mut tc, prop, type0).unwrap(),
        "is_def_eq must bypass session_cache reads while temp_inds is non-empty"
    );
    // Must bypass session_cache infer read and return `Prop` from `tc.temp_inds` (not `Type 0`).
    assert_eq!(
        infer::infer_type(&env, &mut tc, tmp_c).unwrap(),
        prop,
        "infer_type must bypass session_cache reads while temp_inds is non-empty"
    );

    // Issue #299: Compound expressions entering `infer_type_iter_inner` (subexpression + App spine head)
    // must ALSO bypass `session_cache` when `tc.temp_inds` is non-empty!
    let pi_tmp_prop = tc.pool.mk_forall(NameId::ANONYMOUS, tmp_c, prop, BinderInfo::Default);
    tc.scratch.infer_cache.clear_o1();
    // `tmp_c : Prop` (in temp_inds), so `forall (_ : tmp_c), Prop : Type 0` (NOT Type 1 if stale `tmp_c : Type 0` leaked!).
    // Better check: `lam (x : tmp_c) => x` has type `tmp_c -> tmp_c`; if `tmp_c : Type 0` leaked, `tmp_c` is valid sort,
    // so check `tmp_c` inside a binder domain whose type is inferred via `InferState::Enter`:
    assert_eq!(
        infer::infer_type(&env, &mut tc, pi_tmp_prop).unwrap(),
        type0,
        "compound ForallE containing temp_ind must not poison infer_cache from session_cache"
    );
    assert_eq!(
        tc.scratch.infer_cache.get(&tmp_c.0).copied(),
        Some(prop.0),
        "infer_type_iter_inner must record temp_ind type `Prop`, not stale session_cache `Type 0`"
    );

    // Also test App spine head path (`infer.rs:1679`): `tmp_fn` in `temp_inds` has type `Prop -> Prop`,
    // while stale `session_cache` claims `tmp_fn : Prop -> Type 0`.
    let n_tmp_fn = arena.intern_name_str(NameId::ANONYMOUS, "TmpFn");
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let pi_prop_prop = arena.intern_forall(NameId::ANONYMOUS, prop, prop, BinderInfo::Default);
    let pi_prop_type0 = arena.intern_forall(NameId::ANONYMOUS, prop, type0, BinderInfo::Default);
    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    let tmp_fn_c = arena.intern_const(n_tmp_fn, &[]);
    let p_c = arena.intern_const(n_p, &[]);
    let app_tmp_fn_p = arena.intern_app(tmp_fn_c, p_c);

    let sc2 = MonotonicSessionCache::new(&arena, 1024);
    sc2.insert_infer_type(
        ClosedExprId::try_from_arena(&arena, tmp_fn_c).unwrap(),
        ClosedExprId::try_from_arena(&arena, pi_prop_type0).unwrap(),
        DeclId(0),
    );
    let (mut env2, mut tc2) = setup_env(&arena);
    env2.session_cache = Some(&sc2);
    tc2.set_decl_context(arena.num_decls() as u32, DeclId(arena.num_decls() as u32));
    tc2.temp_inds.insert(
        n_tmp_fn,
        InductiveInfo {
            name: n_tmp_fn,
            level_params: Box::new([]),
            ty: pi_prop_prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_tmp_fn]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        },
    );
    assert_eq!(
        infer::infer_type(&env2, &mut tc2, app_tmp_fn_p).unwrap(),
        prop,
        "App spine head in infer_type_iter_inner must bypass session_cache while temp_inds is non-empty"
    );

    // Issue #299: `is_def_eq` early error in `intern_expr_to_val` must still restore `nbe_intern` & reuse scope.
    let prev_intern = tc2.scratch.nbe_intern.enabled;
    let err = is_def_eq(&env2, &mut tc2, ExprId(999_999), prop);
    assert!(err.is_err(), "out-of-bounds ExprId must return Err");
    assert_eq!(
        tc2.scratch.nbe_intern.enabled, prev_intern,
        "is_def_eq must restore nbe_intern.enabled on intern_expr_to_val error"
    );
    assert!(
        is_def_eq(&env2, &mut tc2, prop, prop).unwrap(),
        "TcState must remain healthy for subsequent is_def_eq calls after intern error"
    );
}

#[test]
fn issue294_reducible_recursor_major_defers_reintern_shared_subterm() {
    use crate::types::{ConstructorInfo, InductiveInfo, RecursorInfo, RecursorRule};

    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let n_a = arena.intern_name_str(NameId::ANONYMOUS, "a");
    let n_b = arena.intern_name_str(NameId::ANONYMOUS, "b");
    let n_m = arena.intern_name_str(NameId::ANONYMOUS, "m");
    let n_z = arena.intern_name_str(NameId::ANONYMOUS, "z");
    let n_s = arena.intern_name_str(NameId::ANONYMOUS, "s");
    let n_ih = arena.intern_name_str(NameId::ANONYMOUS, "ih");
    let n_ih2 = arena.intern_name_str(NameId::ANONYMOUS, "ih2");
    let n_t = arena.intern_name_str(NameId::ANONYMOUS, "t");

    // Inductive N := | O | S (n : N)
    let n_n = arena.intern_name_str(NameId::ANONYMOUS, "PeanoN");
    let n_o = arena.intern_name_str(n_n, "O");
    let n_succ = arena.intern_name_str(n_n, "S");
    let n_n_rec = arena.intern_name_str(n_n, "rec");
    let n_c = arena.intern_const(n_n, &[]);
    let o_c = arena.intern_const(n_o, &[]);
    let s_c = arena.intern_const(n_succ, &[]);
    let n_rec_c = arena.intern_const(n_n_rec, &[]);
    let n_to_n = arena.intern_forall(n_a, n_c, n_c, BinderInfo::Default);

    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let b4 = arena.intern_bvar(4);

    // N.rec rules:
    // O => fun m z s => z
    let n_o_rhs = {
        let e = arena.intern_lam(n_s, type0, b1, BinderInfo::Default);
        let e = arena.intern_lam(n_z, type0, e, BinderInfo::Default);
        arena.intern_lam(n_m, type0, e, BinderInfo::Default)
    };
    // S => fun m z s k => s k (N.rec m z s k)
    let n_s_rhs = {
        let rec_k = arena.intern_app(n_rec_c, b3);
        let rec_k = arena.intern_app(rec_k, b2);
        let rec_k = arena.intern_app(rec_k, b1);
        let rec_k = arena.intern_app(rec_k, b0);
        let body = arena.intern_app(b1, b0);
        let body = arena.intern_app(body, rec_k);
        let e = arena.intern_lam(n_a, n_c, body, BinderInfo::Default);
        let e = arena.intern_lam(n_s, type0, e, BinderInfo::Default);
        let e = arena.intern_lam(n_z, type0, e, BinderInfo::Default);
        arena.intern_lam(n_m, type0, e, BinderInfo::Default)
    };

    // Inductive Tr := | leaf | node (l r : Tr)
    let n_tr = arena.intern_name_str(NameId::ANONYMOUS, "PeanoTr");
    let n_leaf = arena.intern_name_str(n_tr, "leaf");
    let n_node = arena.intern_name_str(n_tr, "node");
    let n_tr_rec = arena.intern_name_str(n_tr, "rec");
    let tr_c = arena.intern_const(n_tr, &[]);
    let leaf_c = arena.intern_const(n_leaf, &[]);
    let node_c = arena.intern_const(n_node, &[]);
    let tr_rec_c = arena.intern_const(n_tr_rec, &[]);
    let tr_to_tr = arena.intern_forall(n_t, tr_c, tr_c, BinderInfo::Default);
    let tr_node_ty = arena.intern_forall(n_a, tr_c, tr_to_tr, BinderInfo::Default);

    // Tr.rec rules:
    // leaf => fun m fl fn => fl
    let tr_leaf_rhs = {
        let e = arena.intern_lam(n_s, type0, b1, BinderInfo::Default);
        let e = arena.intern_lam(n_z, type0, e, BinderInfo::Default);
        arena.intern_lam(n_m, type0, e, BinderInfo::Default)
    };
    // node => fun m fl fn l r => fn l r (Tr.rec m fl fn l) (Tr.rec m fl fn r)
    let tr_node_rhs = {
        let rec_l = arena.intern_app(tr_rec_c, b4);
        let rec_l = arena.intern_app(rec_l, b3);
        let rec_l = arena.intern_app(rec_l, b2);
        let rec_l = arena.intern_app(rec_l, b1);
        let rec_r = arena.intern_app(tr_rec_c, b4);
        let rec_r = arena.intern_app(rec_r, b3);
        let rec_r = arena.intern_app(rec_r, b2);
        let rec_r = arena.intern_app(rec_r, b0);
        let body = arena.intern_app(b2, b1);
        let body = arena.intern_app(body, b0);
        let body = arena.intern_app(body, rec_l);
        let body = arena.intern_app(body, rec_r);
        let e = arena.intern_lam(n_b, tr_c, body, BinderInfo::Default);
        let e = arena.intern_lam(n_a, tr_c, e, BinderInfo::Default);
        let e = arena.intern_lam(n_s, type0, e, BinderInfo::Default);
        let e = arena.intern_lam(n_z, type0, e, BinderInfo::Default);
        arena.intern_lam(n_m, type0, e, BinderInfo::Default)
    };

    // def N.add (a b : N) : N := N.rec (fun _ => N) b (fun _ ih => N.S ih) a
    let n_add = arena.intern_name_str(n_n, "add");
    let add_c = arena.intern_const(n_add, &[]);
    let add_ty = arena.intern_forall(n_a, n_c, n_to_n, BinderInfo::Default);
    let add_val = {
        let motive = arena.intern_lam(n_a, n_c, n_c, BinderInfo::Default);
        let s_ih = arena.intern_app(s_c, b0);
        let step = arena.intern_lam(n_ih, n_c, s_ih, BinderInfo::Default);
        let step = arena.intern_lam(n_a, n_c, step, BinderInfo::Default);
        let r = arena.intern_app(n_rec_c, motive);
        let r = arena.intern_app(r, b0);
        let r = arena.intern_app(r, step);
        let r = arena.intern_app(r, b1);
        let e = arena.intern_lam(n_b, n_c, r, BinderInfo::Default);
        arena.intern_lam(n_a, n_c, e, BinderInfo::Default)
    };

    // def perfect (k : N) (t : Tr) : Tr :=
    //   N.rec (fun _ => Tr -> Tr) (fun t => t) (fun _ ih t => ih (Tr.node t t)) k t
    let n_perfect = arena.intern_name_str(NameId::ANONYMOUS, "perfect");
    let perfect_c = arena.intern_const(n_perfect, &[]);
    let perfect_ty = arena.intern_forall(n_a, n_c, tr_to_tr, BinderInfo::Default);
    let perfect_val = {
        let motive = arena.intern_lam(n_a, n_c, tr_to_tr, BinderInfo::Default);
        let base = arena.intern_lam(n_t, tr_c, b0, BinderInfo::Default);
        let node_tt = arena.intern_app(node_c, b0);
        let node_tt = arena.intern_app(node_tt, b0);
        let ih_node = arena.intern_app(b1, node_tt);
        let step = arena.intern_lam(n_t, tr_c, ih_node, BinderInfo::Default);
        let step = arena.intern_lam(n_ih, tr_to_tr, step, BinderInfo::Default);
        let step = arena.intern_lam(n_a, n_c, step, BinderInfo::Default);
        let r = arena.intern_app(n_rec_c, motive);
        let r = arena.intern_app(r, base);
        let r = arena.intern_app(r, step);
        let r = arena.intern_app(r, b1);
        let r = arena.intern_app(r, b0);
        let e = arena.intern_lam(n_t, tr_c, r, BinderInfo::Default);
        arena.intern_lam(n_a, n_c, e, BinderInfo::Default)
    };

    // def ldepth (t : Tr) : N := Tr.rec (fun _ => N) N.O (fun _ _ ih _ => N.S ih) t
    let n_ldepth = arena.intern_name_str(NameId::ANONYMOUS, "ldepth");
    let ldepth_c = arena.intern_const(n_ldepth, &[]);
    let tr_to_n = arena.intern_forall(n_t, tr_c, n_c, BinderInfo::Default);
    let ldepth_val = {
        let motive = arena.intern_lam(n_t, tr_c, n_c, BinderInfo::Default);
        let s_ih = arena.intern_app(s_c, b1);
        let step = arena.intern_lam(n_ih2, n_c, s_ih, BinderInfo::Default);
        let step = arena.intern_lam(n_ih, n_c, step, BinderInfo::Default);
        let step = arena.intern_lam(n_b, tr_c, step, BinderInfo::Default);
        let step = arena.intern_lam(n_a, tr_c, step, BinderInfo::Default);
        let r = arena.intern_app(tr_rec_c, motive);
        let r = arena.intern_app(r, o_c);
        let r = arena.intern_app(r, step);
        let r = arena.intern_app(r, b0);
        arena.intern_lam(n_t, tr_c, r, BinderInfo::Default)
    };

    // def ldepth2 (t : Tr) : N := Tr.rec (fun _ => N) N.O (fun _ _ ih _ => N.add ih (N.S N.O)) t
    let n_ldepth2 = arena.intern_name_str(NameId::ANONYMOUS, "ldepth2");
    let ldepth2_c = arena.intern_const(n_ldepth2, &[]);
    let one_n = arena.intern_app(s_c, o_c);
    let ldepth2_val = {
        let motive = arena.intern_lam(n_t, tr_c, n_c, BinderInfo::Default);
        let add_ih = arena.intern_app(add_c, b1);
        let add_ih = arena.intern_app(add_ih, one_n);
        let step = arena.intern_lam(n_ih2, n_c, add_ih, BinderInfo::Default);
        let step = arena.intern_lam(n_ih, n_c, step, BinderInfo::Default);
        let step = arena.intern_lam(n_b, tr_c, step, BinderInfo::Default);
        let step = arena.intern_lam(n_a, tr_c, step, BinderInfo::Default);
        let r = arena.intern_app(tr_rec_c, motive);
        let r = arena.intern_app(r, o_c);
        let r = arena.intern_app(r, step);
        let r = arena.intern_app(r, b0);
        arena.intern_lam(n_t, tr_c, r, BinderInfo::Default)
    };

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Inductive(InductiveInfo {
                name: n_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_n]),
                ctors: Box::new([n_o, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_o,
                level_params: Box::new([]),
                ty: n_c,
                indep_ind: n_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: n_to_n,
                indep_ind: n_n,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_n_rec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([n_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_o,
                        nfields: 0,
                        rhs: n_o_rhs,
                    },
                    RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: n_s_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Inductive(InductiveInfo {
                name: n_tr,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_tr]),
                ctors: Box::new([n_leaf, n_node]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_leaf,
                level_params: Box::new([]),
                ty: tr_c,
                indep_ind: n_tr,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(ConstructorInfo {
                name: n_node,
                level_params: Box::new([]),
                ty: tr_node_ty,
                indep_ind: n_tr,
                cidx: 1,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_tr_rec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([n_tr]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_leaf,
                        nfields: 0,
                        rhs: tr_leaf_rhs,
                    },
                    RecursorRule {
                        ctor: n_node,
                        nfields: 2,
                        rhs: tr_node_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_add,
                level_params: Box::new([]),
                ty: add_ty,
                val: add_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_add]),
            },
            Decl::Definition {
                name: n_perfect,
                level_params: Box::new([]),
                ty: perfect_ty,
                val: perfect_val,
                hints: ReducibilityHints::Regular(2),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_perfect]),
            },
            Decl::Definition {
                name: n_ldepth,
                level_params: Box::new([]),
                ty: tr_to_n,
                val: ldepth_val,
                hints: ReducibilityHints::Regular(3),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_ldepth]),
            },
            Decl::Definition {
                name: n_ldepth2,
                level_params: Box::new([]),
                ty: tr_to_n,
                val: ldepth2_val,
                hints: ReducibilityHints::Regular(4),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_ldepth2]),
            },
        ],
    );

    let (env, mut tc) = setup_env(&arena);
    let mk_num = |tc: &mut TcState<'_>, k: usize| {
        let mut e = o_c;
        for _ in 0..k {
            e = tc.pool.mk_app(s_c, e);
        }
        e
    };

    let n = 120usize;
    let num_n = mk_num(&mut tc, n);
    let tree_n = tc.pool.mk_app(perfect_c, num_n);
    let tree_n = tc.pool.mk_app(tree_n, leaf_c);
    let lhs = tc.pool.mk_app(ldepth_c, tree_n);
    let rhs = tc.pool.mk_app(ldepth2_c, tree_n);

    // Positive: `ldepth (perfect n leaf) == ldepth2 (perfect n leaf)` without quadratic interning.
    let t0 = std::time::Instant::now();
    assert!(
        is_def_eq(&env, &mut tc, lhs, rhs).unwrap(),
        "ldepth and ldepth2 must be defeq on shared perfect tree"
    );
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(2),
        "shared-subterm reducible recursor major must finish quickly without quadratic reinterning, took {:?}",
        t0.elapsed()
    );

    // Negative redteam falsification: mismatched depths must be strictly rejected.
    let num_n_plus_1 = mk_num(&mut tc, n + 1);
    let tree_n_plus_1 = tc.pool.mk_app(perfect_c, num_n_plus_1);
    let tree_n_plus_1 = tc.pool.mk_app(tree_n_plus_1, leaf_c);
    let rhs_plus_1 = tc.pool.mk_app(ldepth2_c, tree_n_plus_1);
    assert!(
        !is_def_eq(&env, &mut tc, lhs, rhs_plus_1).unwrap(),
        "ldepth (perfect n leaf) must NOT be defeq to ldepth2 (perfect (n+1) leaf)"
    );
    let rhs_succ = tc.pool.mk_app(s_c, rhs);
    assert!(
        !is_def_eq(&env, &mut tc, lhs, rhs_succ).unwrap(),
        "ldepth (perfect n leaf) must NOT be defeq to N.S (ldepth2 (perfect n leaf))"
    );
}




//! Unit and differential tests for `kernel_v2` against `kernel` (v1).

use fast_lean_kernel::arena::intern::{ExprInput, GlobalArena};
use fast_lean_kernel::kernel::decl::{
    check_arena_chunk_parallel, topo_sort_olean_arena, CheckConfig,
};
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::kernel_v2::{check_arena_v2, StreamingV2Session};
use fast_lean_kernel::parse::ndjson::parse_ndjson;
use fast_lean_kernel::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
    LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
};

fn build_deep_right_app_arena(depth: usize) -> GlobalArena {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));

    let a_name = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let f_name = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let deep_name = arena.intern_name_str(NameId::ANONYMOUS, "deepApp");
    let b_name = arena.intern_name_str(NameId::ANONYMOUS, "v");

    let a_const = arena.intern_expr(ExprInput::Const {
        name: a_name,
        levels: &[],
    });
    let f_const = arena.intern_expr(ExprInput::Const {
        name: f_name,
        levels: &[],
    });
    let x_const = arena.intern_expr(ExprInput::Const {
        name: x_name,
        levels: &[],
    });
    let f_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: a_const,
        body: a_const,
        binder_info: BinderInfo::Default,
    });

    arena.push_decl(Decl::Axiom {
        name: a_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: f_name,
        level_params: Box::new([]),
        ty: f_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_name,
        level_params: Box::new([]),
        ty: a_const,
        is_unsafe: false,
    });

    let mut cur = x_const;
    for _ in 0..depth {
        cur = arena.intern_expr(ExprInput::App {
            fn_id: f_const,
            arg_id: cur,
        });
    }
    let _ = prop;
    arena.push_decl(Decl::Definition {
        name: deep_name,
        level_params: Box::new([]),
        ty: a_const,
        val: cur,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([deep_name]),
    });
    arena.finalize_readonly();
    arena
}

fn build_deep_let_chain_arena(depth: usize) -> GlobalArena {
    let mut arena = GlobalArena::new();
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let a_name = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let d_name = arena.intern_name_str(NameId::ANONYMOUS, "deepLet");
    let b_name = arena.intern_name_str(NameId::ANONYMOUS, "v");

    let a_const = arena.intern_expr(ExprInput::Const {
        name: a_name,
        levels: &[],
    });
    let x_const = arena.intern_expr(ExprInput::Const {
        name: x_name,
        levels: &[],
    });
    arena.push_decl(Decl::Axiom {
        name: a_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_name,
        level_params: Box::new([]),
        ty: a_const,
        is_unsafe: false,
    });

    let mut body = arena.intern_expr(ExprInput::BVar(0));
    for _ in 0..depth {
        body = arena.intern_expr(ExprInput::LetE {
            binder_name: b_name,
            ty: a_const,
            value: x_const,
            body,
            non_dep: false,
        });
    }
    let val = arena.intern_expr(ExprInput::LetE {
        binder_name: b_name,
        ty: a_const,
        value: x_const,
        body,
        non_dep: false,
    });
    arena.push_decl(Decl::Definition {
        name: d_name,
        level_params: Box::new([]),
        ty: a_const,
        val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d_name]),
    });
    arena.finalize_readonly();
    arena
}

#[test]
fn deep_right_app_and_let_chain_succeed_on_small_1mib_stack() {
    let app_arena = build_deep_right_app_arena(2000);
    let let_arena = build_deep_let_chain_arena(2000);

    let handle = std::thread::Builder::new()
        .name("small-stack-v2".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let cfg = CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 0,
            };
            let (out1, _) = check_arena_v2(&app_arena, cfg);
            assert!(
                matches!(out1, KernelOutcome::Accepted),
                "deep right App failed on 1 MiB stack: {out1:?}"
            );
            let (out2, _) = check_arena_v2(&let_arena, cfg);
            assert!(
                matches!(out2, KernelOutcome::Accepted),
                "deep Let chain failed on 1 MiB stack: {out2:?}"
            );
        })
        .expect("spawn 1 MiB thread");
    handle.join().expect("1 MiB thread panicked or overflowed");
}

#[test]
fn differential_v1_v2_on_ndjson_valid_and_invalid_cases() {
    let valid_ndjson = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"u"}}
{"in":2,"str":{"pre":0,"str":"id"}}
{"in":3,"str":{"pre":0,"str":"alpha"}}
{"in":4,"str":{"pre":0,"str":"x"}}
{"il":1,"param":1}
{"ie":0,"sort":1}
{"ie":1,"bvar":0}
{"ie":2,"bvar":1}
{"ie":3,"forallE":{"name":4,"type":1,"body":2,"binderInfo":"default"}}
{"ie":4,"forallE":{"name":3,"type":0,"body":3,"binderInfo":"implicit"}}
{"ie":5,"lam":{"name":4,"type":1,"body":1,"binderInfo":"default"}}
{"ie":6,"lam":{"name":3,"type":0,"body":5,"binderInfo":"implicit"}}
{"def":{"all":[2],"hints":{"regular":1},"levelParams":[1],"name":2,"safety":"safe","type":4,"value":6}}
"#;

    let mut valid_arena = parse_ndjson(valid_ndjson).expect("parse valid ndjson");
    valid_arena.finalize_readonly();
    let cfg = CheckConfig::default();
    let (v1_out, _) = check_arena_chunk_parallel(&valid_arena, cfg);
    let (v2_out, _) = check_arena_v2(&valid_arena, cfg);
    assert!(matches!(v1_out, KernelOutcome::Accepted));
    assert!(matches!(v2_out, KernelOutcome::Accepted));

    // Reject a theorem whose type is Type (not Prop) identically in v1 and v2.
    let bad_thm_ndjson = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"badThm"}}
{"il":1,"succ":0}
{"ie":0,"sort":0}
{"ie":1,"sort":1}
{"thm":{"all":[1],"levelParams":[],"name":1,"type":1,"value":0}}
"#;
    let mut bad_arena = parse_ndjson(bad_thm_ndjson).expect("parse bad ndjson");
    bad_arena.finalize_readonly();
    let (v1_bad, _) = check_arena_chunk_parallel(&bad_arena, cfg);
    let (v2_bad, _) = check_arena_v2(&bad_arena, cfg);
    assert!(matches!(v1_bad, KernelOutcome::Rejected(_)));
    assert!(matches!(v2_bad, KernelOutcome::Rejected(_)));
}

#[test]
fn decline_axiom_respects_earlier_rejection_precedence() {
    // Invalid declaration BEFORE Lean.trustCompiler must reject (exit 1), not decline (exit 2).
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let bad_name = arena.intern_name_str(NameId::ANONYMOUS, "badThm");
    let lean_ns = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
    let trust = arena.intern_name_str(lean_ns, "trustCompiler");

    arena.push_decl(Decl::Theorem {
        name: bad_name,
        level_params: Box::new([]),
        ty: type0,
        val: prop,
        all: Box::new([bad_name]),
    });
    arena.push_decl(Decl::Axiom {
        name: trust,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.finalize_readonly();
    let (out, _) = check_arena_v2(&arena, CheckConfig::default());
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "expected Rejected before Declined, got {out:?}"
    );
    let _ = ExprId::INVALID;
}

#[test]
fn compiler_partial_two_pass_and_isolation_matches_v1() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let p_name = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let hp_name = arena.intern_name_str(NameId::ANONYMOUS, "hp");
    let foo_ns = arena.intern_name_str(NameId::ANONYMOUS, "foo");
    let partial1 = arena.intern_name_str(foo_ns, "_unsafe_rec");
    let partial2 = arena.intern_name_str(NameId::ANONYMOUS, "selfRec");
    let later_logical = arena.intern_name_str(NameId::ANONYMOUS, "laterLogical");

    let p_const = arena.intern_expr(ExprInput::Const {
        name: p_name,
        levels: &[],
    });
    let hp_const = arena.intern_expr(ExprInput::Const {
        name: hp_name,
        levels: &[],
    });
    let partial2_const = arena.intern_expr(ExprInput::Const {
        name: partial2,
        levels: &[],
    });
    let partial1_const = arena.intern_expr(ExprInput::Const {
        name: partial1,
        levels: &[],
    });

    arena.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: hp_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });
    // Compiler partial 1 (`_unsafe_rec`) references compiler partial 2 declared later.
    arena.push_decl(Decl::Definition {
        name: partial1,
        level_params: Box::new([]),
        ty: p_const,
        val: partial2_const,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([partial1]),
    });
    // Compiler partial 2 (self-referential `Partial`) references itself and partial 1.
    arena.push_decl(Decl::Definition {
        name: partial2,
        level_params: Box::new([]),
        ty: p_const,
        val: partial2_const,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([partial2]),
    });
    // Logical declaration declared AFTER partials: does NOT reference them -> valid.
    arena.push_decl(Decl::Definition {
        name: later_logical,
        level_params: Box::new([]),
        ty: p_const,
        val: hp_const,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([later_logical]),
    });
    arena.finalize_readonly();

    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 0,
    };
    let (v1_out, v1_stats) = check_arena_chunk_parallel(&arena, cfg);
    let (v2_out, v2_stats) = check_arena_v2(&arena, cfg);
    assert!(matches!(v1_out, KernelOutcome::Accepted), "v1: {v1_out:?}");
    assert!(matches!(v2_out, KernelOutcome::Accepted), "v2: {v2_out:?}");
    assert_eq!(v1_stats.safe_checked, v2_stats.safe_checked);
    assert_eq!(v2_stats.safe_checked, 5);

    // Logical declaration referencing a compiler partial MUST be rejected.
    let mut bad_logical = GlobalArena::new();
    let prop2 = bad_logical.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let p2 = bad_logical.intern_name_str(NameId::ANONYMOUS, "P");
    let foo2 = bad_logical.intern_name_str(NameId::ANONYMOUS, "foo");
    let rec2 = bad_logical.intern_name_str(foo2, "_unsafe_rec");
    let bad_def = bad_logical.intern_name_str(NameId::ANONYMOUS, "badLogical");
    let p2_c = bad_logical.intern_expr(ExprInput::Const {
        name: p2,
        levels: &[],
    });
    let rec2_c = bad_logical.intern_expr(ExprInput::Const {
        name: rec2,
        levels: &[],
    });
    bad_logical.push_decl(Decl::Axiom {
        name: p2,
        level_params: Box::new([]),
        ty: prop2,
        is_unsafe: false,
    });
    bad_logical.push_decl(Decl::Definition {
        name: rec2,
        level_params: Box::new([]),
        ty: p2_c,
        val: rec2_c,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([rec2]),
    });
    bad_logical.push_decl(Decl::Definition {
        name: bad_def,
        level_params: Box::new([]),
        ty: p2_c,
        val: rec2_c,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([bad_def]),
    });
    bad_logical.finalize_readonly();
    let (bad_v1, _) = check_arena_chunk_parallel(&bad_logical, cfg);
    let (bad_v2, _) = check_arena_v2(&bad_logical, cfg);
    assert!(matches!(bad_v1, KernelOutcome::Rejected(_)));
    assert!(matches!(bad_v2, KernelOutcome::Rejected(_)));

    // Ill-typed compiler partial body MUST be rejected in Pass 2.
    let mut bad_partial = GlobalArena::new();
    let prop3 = bad_partial.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl3 = bad_partial.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type3 = bad_partial.intern_expr(ExprInput::Sort(lvl3));
    let p3 = bad_partial.intern_name_str(NameId::ANONYMOUS, "P");
    let foo3 = bad_partial.intern_name_str(NameId::ANONYMOUS, "foo");
    let rec3 = bad_partial.intern_name_str(foo3, "_unsafe_rec");
    let p3_c = bad_partial.intern_expr(ExprInput::Const {
        name: p3,
        levels: &[],
    });
    bad_partial.push_decl(Decl::Axiom {
        name: p3,
        level_params: Box::new([]),
        ty: prop3,
        is_unsafe: false,
    });
    bad_partial.push_decl(Decl::Definition {
        name: rec3,
        level_params: Box::new([]),
        ty: p3_c,
        val: type3,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([rec3]),
    });
    bad_partial.finalize_readonly();
    let (bp_v2, _) = check_arena_v2(&bad_partial, cfg);
    assert!(
        matches!(bp_v2, KernelOutcome::Rejected(_)),
        "ill-typed compiler partial must be rejected: {bp_v2:?}"
    );
    let _ = (type0, partial1_const);
}

#[test]
fn streaming_v2_session_multi_wave_theorems_and_rollback() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let p_name = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let hp_name = arena.intern_name_str(NameId::ANONYMOUS, "hp");
    let thm1_name = arena.intern_name_str(NameId::ANONYMOUS, "thm1");
    let thm2_name = arena.intern_name_str(NameId::ANONYMOUS, "thm2");

    let p_const = arena.intern_expr(ExprInput::Const {
        name: p_name,
        levels: &[],
    });
    let hp_const = arena.intern_expr(ExprInput::Const {
        name: hp_name,
        levels: &[],
    });

    // Wave 1 durable: P : Prop, hp : P, thm1 stub (Axiom : P)
    arena.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: hp_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });
    let thm1_slot = arena.num_decls();
    arena.push_decl(Decl::Axiom {
        name: thm1_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 0,
    };
    let mut session = StreamingV2Session::new(cfg);
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));

    // Wave 1 Phase B/C/D: materialize thm1 above checkpoint, verify, demote & rollback.
    let ckpt = arena.checkpoint();
    let bvar0 = arena.intern_expr(ExprInput::BVar(0));
    let ephemeral_val = arena.intern_expr(ExprInput::LetE {
        binder_name: hp_name,
        ty: p_const,
        value: hp_const,
        body: bvar0,
        non_dep: false,
    });
    arena.decls[thm1_slot] = Decl::Theorem {
        name: thm1_name,
        level_params: Box::new([]),
        ty: p_const,
        val: ephemeral_val,
        all: Box::new([thm1_name]),
    };
    assert!(matches!(
        session.verify_wave_theorems_with_extras(&arena, 0, &[thm1_slot], &[]),
        KernelOutcome::Accepted
    ));
    arena.decls[thm1_slot] = Decl::Axiom {
        name: thm1_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    };
    arena.rollback(ckpt);

    // Wave 2 durable + bad theorem body must reject cleanly.
    let wave2_start = arena.num_decls();
    let thm2_slot = arena.num_decls();
    arena.push_decl(Decl::Axiom {
        name: thm2_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });
    assert!(matches!(
        session.verify_wave_durable(&arena, wave2_start),
        KernelOutcome::Accepted
    ));
    let ckpt2 = arena.checkpoint();
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let bad_val = arena.intern_expr(ExprInput::Sort(lvl1));
    arena.decls[thm2_slot] = Decl::Theorem {
        name: thm2_name,
        level_params: Box::new([]),
        ty: p_const,
        val: bad_val,
        all: Box::new([thm2_name]),
    };
    let out = session.verify_wave_theorems_with_extras(&arena, wave2_start, &[thm2_slot], &[]);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "expected bad wave-2 theorem to reject, got {out:?}"
    );
    arena.rollback(ckpt2);
}

#[test]
fn topo_sort_two_tier_sorts_unsorted_prefix_and_rejects_cycles() {
    // 1. Sorted prefix (A, x) followed by out-of-order (d2 depends on d1, d1 depends on x).
    let mut arena = GlobalArena::new();
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let a_name = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let d1_name = arena.intern_name_str(NameId::ANONYMOUS, "d1");
    let d2_name = arena.intern_name_str(NameId::ANONYMOUS, "d2");
    let a_c = arena.intern_expr(ExprInput::Const {
        name: a_name,
        levels: &[],
    });
    let x_c = arena.intern_expr(ExprInput::Const {
        name: x_name,
        levels: &[],
    });
    let d1_c = arena.intern_expr(ExprInput::Const {
        name: d1_name,
        levels: &[],
    });

    arena.push_decl(Decl::Axiom {
        name: a_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_name,
        level_params: Box::new([]),
        ty: a_c,
        is_unsafe: false,
    });
    // Push d2 BEFORE d1 so Tier 1 finds first_bad = 2 and Tier 2 reorders [d2, d1] -> [d1, d2].
    arena.push_decl(Decl::Definition {
        name: d2_name,
        level_params: Box::new([]),
        ty: a_c,
        val: d1_c,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([d2_name]),
    });
    arena.push_decl(Decl::Definition {
        name: d1_name,
        level_params: Box::new([]),
        ty: a_c,
        val: x_c,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d1_name]),
    });

    topo_sort_olean_arena(&mut arena).expect("Tier 2 sort must succeed");
    let names: Vec<NameId> = arena.decls.iter().map(|d| d.name()).collect();
    assert_eq!(names, vec![a_name, x_name, d1_name, d2_name]);

    // Second call must hit Tier 1 fast-path and preserve order identically.
    topo_sort_olean_arena(&mut arena).expect("Tier 1 fast-path must succeed");
    let names2: Vec<NameId> = arena.decls.iter().map(|d| d.name()).collect();
    assert_eq!(names2, vec![a_name, x_name, d1_name, d2_name]);

    arena.finalize_readonly();
    let cfg = CheckConfig::default();
    let (v1_out, _) = check_arena_chunk_parallel(&arena, cfg);
    let (v2_out, _) = check_arena_v2(&arena, cfg);
    assert!(matches!(v1_out, KernelOutcome::Accepted));
    assert!(matches!(v2_out, KernelOutcome::Accepted));

    // 2. Mutual safe cycle must be rejected cleanly by Tier 2.
    let mut cyc = GlobalArena::new();
    let lvl1_c = cyc.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0_c = cyc.intern_expr(ExprInput::Sort(lvl1_c));
    let ca = cyc.intern_name_str(NameId::ANONYMOUS, "A");
    let c1 = cyc.intern_name_str(NameId::ANONYMOUS, "c1");
    let c2 = cyc.intern_name_str(NameId::ANONYMOUS, "c2");
    let ca_e = cyc.intern_expr(ExprInput::Const {
        name: ca,
        levels: &[],
    });
    let c1_e = cyc.intern_expr(ExprInput::Const {
        name: c1,
        levels: &[],
    });
    let c2_e = cyc.intern_expr(ExprInput::Const {
        name: c2,
        levels: &[],
    });
    cyc.push_decl(Decl::Axiom {
        name: ca,
        level_params: Box::new([]),
        ty: type0_c,
        is_unsafe: false,
    });
    cyc.push_decl(Decl::Definition {
        name: c1,
        level_params: Box::new([]),
        ty: ca_e,
        val: c2_e,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([c1]),
    });
    cyc.push_decl(Decl::Definition {
        name: c2,
        level_params: Box::new([]),
        ty: ca_e,
        val: c1_e,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([c2]),
    });
    // `topo_sort_olean_arena` appends any cyclic tail in deterministic original order,
    // and both v1 and v2 checkers must reject the mutual safe cycle.
    topo_sort_olean_arena(&mut cyc).expect("topo_sort appends cyclic tail deterministically");
    let cyc_names: Vec<NameId> = cyc.decls.iter().map(|d| d.name()).collect();
    assert_eq!(cyc_names, vec![ca, c1, c2]);
    cyc.finalize_readonly();
    let (cyc_v1, _) = check_arena_chunk_parallel(&cyc, cfg);
    let (cyc_v2, _) = check_arena_v2(&cyc, cfg);
    assert!(
        matches!(cyc_v1, KernelOutcome::Rejected(_)),
        "v1 must reject safe cycle, got {cyc_v1:?}"
    );
    assert!(
        matches!(cyc_v2, KernelOutcome::Rejected(_)),
        "v2 must reject safe cycle, got {cyc_v2:?}"
    );
}

#[test]
fn mdata_canonical_stripping_matches_v1_in_v2() {
    let mut arena = GlobalArena::new();
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let a_name = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let f_name = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let d_name = arena.intern_name_str(NameId::ANONYMOUS, "mdataDef");
    let b_name = arena.intern_name_str(NameId::ANONYMOUS, "v");

    let a_c = arena.intern_expr(ExprInput::Const {
        name: a_name,
        levels: &[],
    });
    let a_md = arena.intern_expr(ExprInput::MData { inner: a_c });
    let x_c = arena.intern_expr(ExprInput::Const {
        name: x_name,
        levels: &[],
    });
    let x_md = arena.intern_expr(ExprInput::MData { inner: x_c });
    let f_c = arena.intern_expr(ExprInput::Const {
        name: f_name,
        levels: &[],
    });
    let f_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: a_md,
        body: a_md,
        binder_info: BinderInfo::Default,
    });
    let app_md = arena.intern_expr(ExprInput::App {
        fn_id: f_c,
        arg_id: x_md,
    });
    let bvar0 = arena.intern_expr(ExprInput::BVar(0));
    let bvar0_md = arena.intern_expr(ExprInput::MData { inner: bvar0 });
    let let_md = arena.intern_expr(ExprInput::LetE {
        binder_name: b_name,
        ty: a_md,
        value: app_md,
        body: bvar0_md,
        non_dep: false,
    });

    arena.push_decl(Decl::Axiom {
        name: a_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_name,
        level_params: Box::new([]),
        ty: a_c,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: f_name,
        level_params: Box::new([]),
        ty: f_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: d_name,
        level_params: Box::new([]),
        ty: a_md,
        val: let_md,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d_name]),
    });
    arena.finalize_readonly();

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 0,
    };
    let (v1_out, _) = check_arena_chunk_parallel(&arena, cfg);
    let (v2_out, _) = check_arena_v2(&arena, cfg);
    assert!(matches!(v1_out, KernelOutcome::Accepted));
    assert!(matches!(v2_out, KernelOutcome::Accepted));
}

/// Regression test for Issue #316 (`con-leche` `ConLeche.Cached.reduceNatI._mutual.eq_def`):
/// 1. At `depth >= NATIVE_DEPTH_LIMIT` (`eq_iter`), speculative congruence must compare
///    arguments of a `Decl::Definition` (`slowMul (id x) 2^32 == slowMul x 2^32`) BEFORE
///    delta-unfolding into a 4.29B-step Peano `Nat.rec` recursion.
/// 2. When speculative congruence fails inside `eq_iter` (`slowMul (id x) 1 == x`),
///    `SpecResume` must cleanly fall back to delta/iota reduction without poisoning caches.
/// 3. Deep nested `Proj` reduction at `depth >= NATIVE_DEPTH_LIMIT` must run iteratively via
///    `reduce_iter` without overflowing the OS stack.
#[test]
fn issue_316_eq_iter_speculative_congruence_and_reduce_iter() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let lvl_u_name = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lvl_u = arena.intern_level(LevelNode::Param(lvl_u_name));
    let sort_u = arena.intern_expr(ExprInput::Sort(lvl_u));
    let b_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = arena.intern_expr(ExprInput::BVar(0));
    let b1 = arena.intern_expr(ExprInput::BVar(1));
    let b2 = arena.intern_expr(ExprInput::BVar(2));
    let b3 = arena.intern_expr(ExprInput::BVar(3));

    // Minimal `Nat` inductive (zero, succ, rec).
    let nat_n = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let zero_n = arena.intern_name_str(nat_n, "zero");
    let succ_n = arena.intern_name_str(nat_n, "succ");
    let nat_rec_n = arena.intern_name_str(nat_n, "rec");
    let nat_c = arena.intern_expr(ExprInput::Const {
        name: nat_n,
        levels: &[],
    });
    let zero_c = arena.intern_expr(ExprInput::Const {
        name: zero_n,
        levels: &[],
    });
    let succ_c = arena.intern_expr(ExprInput::Const {
        name: succ_n,
        levels: &[],
    });
    let nat_to_nat = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: nat_c,
        binder_info: BinderInfo::Default,
    });
    let nat_motive_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: sort_u,
        binder_info: BinderInfo::Default,
    });
    let motive_zero = arena.intern_expr(ExprInput::App {
        fn_id: b0,
        arg_id: zero_c,
    });
    let succ_b1 = arena.intern_expr(ExprInput::App {
        fn_id: succ_c,
        arg_id: b1,
    });
    let motive_succ_n = arena.intern_expr(ExprInput::App {
        fn_id: b3,
        arg_id: succ_b1,
    });
    let motive_n = arena.intern_expr(ExprInput::App {
        fn_id: b2,
        arg_id: b0,
    });
    let ih_arrow = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: motive_n,
        body: motive_succ_n,
        binder_info: BinderInfo::Default,
    });
    let succ_minor_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: ih_arrow,
        binder_info: BinderInfo::Default,
    });
    let motive_target = arena.intern_expr(ExprInput::App {
        fn_id: b3,
        arg_id: b0,
    });
    let rec_ret = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: motive_target,
        binder_info: BinderInfo::Default,
    });
    let rec_t3 = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: succ_minor_ty,
        body: rec_ret,
        binder_info: BinderInfo::Default,
    });
    let rec_t2 = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: motive_zero,
        body: rec_t3,
        binder_info: BinderInfo::Default,
    });
    let nat_rec_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_motive_ty,
        body: rec_t2,
        binder_info: BinderInfo::Implicit,
    });

    // Nat.rec rules:
    // zero: fun m z s => z
    let rule_zero_rhs = {
        let l3 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: succ_minor_ty,
            body: b1,
            binder_info: BinderInfo::Default,
        });
        let l2 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: motive_zero,
            body: l3,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_motive_ty,
            body: l2,
            binder_info: BinderInfo::Implicit,
        })
    };
    // succ: fun m z s n => s n (Nat.rec.{u} m z s n)
    let nat_rec_u = arena.intern_expr(ExprInput::Const {
        name: nat_rec_n,
        levels: &[lvl_u],
    });
    let rule_succ_rhs = {
        let r1 = arena.intern_expr(ExprInput::App {
            fn_id: nat_rec_u,
            arg_id: b3,
        });
        let r2 = arena.intern_expr(ExprInput::App {
            fn_id: r1,
            arg_id: b2,
        });
        let r3 = arena.intern_expr(ExprInput::App {
            fn_id: r2,
            arg_id: b1,
        });
        let ih = arena.intern_expr(ExprInput::App {
            fn_id: r3,
            arg_id: b0,
        });
        let s_n = arena.intern_expr(ExprInput::App {
            fn_id: b1,
            arg_id: b0,
        });
        let body = arena.intern_expr(ExprInput::App {
            fn_id: s_n,
            arg_id: ih,
        });
        let l4 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body,
            binder_info: BinderInfo::Default,
        });
        let l3 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: succ_minor_ty,
            body: l4,
            binder_info: BinderInfo::Default,
        });
        let l2 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: motive_zero,
            body: l3,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_motive_ty,
            body: l2,
            binder_info: BinderInfo::Implicit,
        })
    };

    arena.push_inductive_block(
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
                ty: nat_to_nat,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nat_rec_n,
            level_params: Box::new([lvl_u_name]),
            ty: nat_rec_ty,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: zero_n,
                    nfields: 0,
                    rhs: rule_zero_rhs,
                },
                RecursorRule {
                    ctor: succ_n,
                    nfields: 1,
                    rhs: rule_succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Simple structure `Box (val : Nat)` for deep `Proj` testing in `reduce_iter`.
    let box_n = arena.intern_name_str(NameId::ANONYMOUS, "Box");
    let box_mk_n = arena.intern_name_str(box_n, "mk");
    let box_rec_n = arena.intern_name_str(box_n, "rec");
    let box_c = arena.intern_expr(ExprInput::Const {
        name: box_n,
        levels: &[],
    });
    let box_mk_c = arena.intern_expr(ExprInput::Const {
        name: box_mk_n,
        levels: &[],
    });
    let box_mk_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: box_c,
        binder_info: BinderInfo::Default,
    });
    let box_motive_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: box_c,
        body: sort_u,
        binder_info: BinderInfo::Default,
    });
    let mk_b0 = arena.intern_expr(ExprInput::App {
        fn_id: box_mk_c,
        arg_id: b0,
    });
    let m_mk_b0 = arena.intern_expr(ExprInput::App {
        fn_id: b1,
        arg_id: mk_b0,
    });
    let box_minor_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: m_mk_b0,
        binder_info: BinderInfo::Default,
    });
    let box_m_t = arena.intern_expr(ExprInput::App {
        fn_id: b2,
        arg_id: b0,
    });
    let box_rec_ret = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: box_c,
        body: box_m_t,
        binder_info: BinderInfo::Default,
    });
    let box_rec_t2 = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: box_minor_ty,
        body: box_rec_ret,
        binder_info: BinderInfo::Default,
    });
    let box_rec_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: box_motive_ty,
        body: box_rec_t2,
        binder_info: BinderInfo::Implicit,
    });
    let box_rule_rhs = {
        let app = arena.intern_expr(ExprInput::App {
            fn_id: b1,
            arg_id: b0,
        });
        let l3 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: app,
            binder_info: BinderInfo::Default,
        });
        let l2 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: box_minor_ty,
            body: l3,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: box_motive_ty,
            body: l2,
            binder_info: BinderInfo::Implicit,
        })
    };
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: box_n,
            level_params: Box::new([]),
            ty: type0,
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
            level_params: Box::new([lvl_u_name]),
            ty: box_rec_ty,
            all: Box::new([box_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: box_mk_n,
                nfields: 1,
                rhs: box_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Equality predicate `EqNat : Nat -> Nat -> Prop` and `EqNat.refl : (a : Nat) -> EqNat a a`.
    let eq_n = arena.intern_name_str(NameId::ANONYMOUS, "EqNat");
    let refl_n = arena.intern_name_str(eq_n, "refl");
    let eq_c = arena.intern_expr(ExprInput::Const {
        name: eq_n,
        levels: &[],
    });
    let refl_c = arena.intern_expr(ExprInput::Const {
        name: refl_n,
        levels: &[],
    });
    let eq_ty = {
        let inner = arena.intern_expr(ExprInput::ForallE {
            binder_name: b_name,
            domain_ty: nat_c,
            body: prop,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::ForallE {
            binder_name: b_name,
            domain_ty: nat_c,
            body: inner,
            binder_info: BinderInfo::Default,
        })
    };
    let refl_ty = {
        let e1 = arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: b0,
        });
        let e2 = arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: b0,
        });
        arena.intern_expr(ExprInput::ForallE {
            binder_name: b_name,
            domain_ty: nat_c,
            body: e2,
            binder_info: BinderInfo::Default,
        })
    };
    arena.push_decl(Decl::Axiom {
        name: eq_n,
        level_params: Box::new([]),
        ty: eq_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: refl_n,
        level_params: Box::new([]),
        ty: refl_ty,
        is_unsafe: false,
    });

    // Rigid wrapper `g : Nat -> Nat`, open constant `x : Nat`, and `idNat : Nat -> Nat := fun n => n`.
    let g_n = arena.intern_name_str(NameId::ANONYMOUS, "g");
    let x_n = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let id_n = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
    let g_c = arena.intern_expr(ExprInput::Const {
        name: g_n,
        levels: &[],
    });
    let x_c = arena.intern_expr(ExprInput::Const {
        name: x_n,
        levels: &[],
    });
    let id_c = arena.intern_expr(ExprInput::Const {
        name: id_n,
        levels: &[],
    });
    let id_val = arena.intern_expr(ExprInput::Lam {
        binder_name: b_name,
        domain_ty: nat_c,
        body: b0,
        binder_info: BinderInfo::Default,
    });
    arena.push_decl(Decl::Axiom {
        name: g_n,
        level_params: Box::new([]),
        ty: nat_to_nat,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::new([]),
        ty: nat_c,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: id_n,
        level_params: Box::new([]),
        ty: nat_to_nat,
        val: id_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([id_n]),
    });

    // `slowStep (a b : Nat) : Nat := Nat.rec (fun _ => Nat) zero (fun _ ih => ih) b`
    // Structurally recursive on `b` via `Nat.rec` — unfolding on `b = 2^32` would do 4.29B Peano steps!
    let slow_n = arena.intern_name_str(NameId::ANONYMOUS, "slowStep");
    let slow_c = arena.intern_expr(ExprInput::Const {
        name: slow_n,
        levels: &[],
    });
    let slow_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: nat_to_nat,
        binder_info: BinderInfo::Default,
    });
    let nat_rec_1 = arena.intern_expr(ExprInput::Const {
        name: nat_rec_n,
        levels: &[lvl1],
    });
    let slow_val = {
        let motive = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: nat_c,
            binder_info: BinderInfo::Default,
        });
        let step_inner = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: b0,
            binder_info: BinderInfo::Default,
        });
        let step = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: step_inner,
            binder_info: BinderInfo::Default,
        });
        let r1 = arena.intern_expr(ExprInput::App {
            fn_id: nat_rec_1,
            arg_id: motive,
        });
        // Base case returns `a` (BVar 1 under `fun a b => ...`) so `slowStep a 1 == a`!
        let r2 = arena.intern_expr(ExprInput::App {
            fn_id: r1,
            arg_id: b1,
        });
        let r3 = arena.intern_expr(ExprInput::App {
            fn_id: r2,
            arg_id: step,
        });
        let r4 = arena.intern_expr(ExprInput::App {
            fn_id: r3,
            arg_id: b0,
        });
        let l2 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: r4,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: l2,
            binder_info: BinderInfo::Default,
        })
    };
    arena.push_decl(Decl::Definition {
        name: slow_n,
        level_params: Box::new([]),
        ty: slow_ty,
        val: slow_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([slow_n]),
    });

    let wrap_g = |arena: &mut GlobalArena, mut e: ExprId, n: usize| -> ExprId {
        for _ in 0..n {
            e = arena.intern_expr(ExprInput::App {
                fn_id: g_c,
                arg_id: e,
            });
        }
        e
    };

    // Case 1: Deep (`depth = 120 > NATIVE_DEPTH_LIMIT`) congruence on `slowStep (id x) 2^32 == slowStep x 2^32`.
    let huge_lit = arena.intern_expr(ExprInput::LitNatU64(4_294_967_296));
    let id_x = arena.intern_expr(ExprInput::App {
        fn_id: id_c,
        arg_id: x_c,
    });
    let lhs1_inner = {
        let a = arena.intern_expr(ExprInput::App {
            fn_id: slow_c,
            arg_id: id_x,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: a,
            arg_id: huge_lit,
        })
    };
    let rhs1_inner = {
        let a = arena.intern_expr(ExprInput::App {
            fn_id: slow_c,
            arg_id: x_c,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: a,
            arg_id: huge_lit,
        })
    };
    let lhs1 = wrap_g(&mut arena, lhs1_inner, 120);
    let rhs1 = wrap_g(&mut arena, rhs1_inner, 120);
    let thm1_ty = {
        let e1 = arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: lhs1,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: rhs1,
        })
    };
    let thm1_val = arena.intern_expr(ExprInput::App {
        fn_id: refl_c,
        arg_id: rhs1,
    });
    let thm1_n = arena.intern_name_str(NameId::ANONYMOUS, "deepSpecCongr");
    arena.push_decl(Decl::Theorem {
        name: thm1_n,
        level_params: Box::new([]),
        ty: thm1_ty,
        val: thm1_val,
        all: Box::new([thm1_n]),
    });

    // Case 2: Deep (`depth = 120`) speculative congruence failure -> falls back to delta/iota (`slowStep (id x) 1 == x`).
    let one_lit = arena.intern_expr(ExprInput::LitNatU64(1));
    let lhs2_inner = {
        let a = arena.intern_expr(ExprInput::App {
            fn_id: slow_c,
            arg_id: id_x,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: a,
            arg_id: one_lit,
        })
    };
    let lhs2 = wrap_g(&mut arena, lhs2_inner, 120);
    let rhs2 = wrap_g(&mut arena, x_c, 120);
    let thm2_ty = {
        let e1 = arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: lhs2,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: rhs2,
        })
    };
    let thm2_val = arena.intern_expr(ExprInput::App {
        fn_id: refl_c,
        arg_id: rhs2,
    });
    let thm2_n = arena.intern_name_str(NameId::ANONYMOUS, "deepSpecFallback");
    arena.push_decl(Decl::Theorem {
        name: thm2_n,
        level_params: Box::new([]),
        ty: thm2_ty,
        val: thm2_val,
        all: Box::new([thm2_n]),
    });

    // Case 3: Deep `reduce_iter` chain (200 nested `Box.0 (Box.mk ...)` under 120 `g` frames).
    let mut proj_chain = x_c;
    for _ in 0..200 {
        let mk = arena.intern_expr(ExprInput::App {
            fn_id: box_mk_c,
            arg_id: proj_chain,
        });
        proj_chain = arena.intern_expr(ExprInput::Proj {
            struct_name: box_n,
            field_idx: 0,
            struct_expr: mk,
        });
    }
    let lhs3 = wrap_g(&mut arena, proj_chain, 120);
    let thm3_ty = {
        let e1 = arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: lhs3,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: rhs2,
        })
    };
    let thm3_val = arena.intern_expr(ExprInput::App {
        fn_id: refl_c,
        arg_id: rhs2,
    });
    let thm3_n = arena.intern_name_str(NameId::ANONYMOUS, "deepReduceIterProj");
    arena.push_decl(Decl::Theorem {
        name: thm3_n,
        level_params: Box::new([]),
        ty: thm3_ty,
        val: thm3_val,
        all: Box::new([thm3_n]),
    });

    arena.finalize_readonly();
    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 0,
    };
    let (v2_out, _) = check_arena_v2(&arena, cfg);
    assert!(
        matches!(v2_out, KernelOutcome::Accepted),
        "expected Issue #316 regression cases to accept in kernel_v2, got {v2_out:?}"
    );
}

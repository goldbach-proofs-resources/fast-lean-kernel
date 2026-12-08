use fast_lean_kernel::{
    arena::intern::GlobalArena,
    sched::{ClosedExprId, MonotonicSessionCache},
    types::{expr_flags::HAS_FVAR, DeclId, ExprId},
};
#[test]
fn admission_and_arena_identity() {
    let mut a = GlobalArena::new();
    let closed = a.intern_nat_u64(9);
    let loose = a.intern_bvar(0);
    let fv = a.intern_nat_u64(12);
    a.expr_hot[fv.0 as usize].flags |= HAS_FVAR;
    for bad in [
        loose,
        fv,
        ExprId(0x8000_0000),
        ExprId(u32::MAX),
        ExprId(4096),
    ] {
        assert!(ClosedExprId::try_from_arena(&a, bad).is_none())
    }
    let x = ClosedExprId::try_from_arena(&a, closed).unwrap();
    let mut b = GlobalArena::new();
    let other = b.intern_nat_u64(11);
    assert_eq!(other, closed);
    let y = ClosedExprId::try_from_arena(&b, other).unwrap();
    let cache = MonotonicSessionCache::new(&a, 16);
    cache.insert_whnf(x, y, DeclId(0));
    assert_eq!(cache.get_whnf(x, DeclId(0)), None);
    cache.insert_whnf(x, x, DeclId(0));
    assert_eq!(cache.get_whnf(y, DeclId(0)), None);
}
#[test]
fn visibility_tightens_with_the_witness_and_pairs_are_exact() {
    let mut arena = GlobalArena::new();
    let ids = [1, 2, 3].map(|n| arena.intern_nat_u64(n));
    let [a, b, c] = ids.map(|id| ClosedExprId::try_from_arena(&arena, id).unwrap());
    let cache = MonotonicSessionCache::new(&arena, 16);
    cache.insert_whnf(a, b, DeclId(10));
    for d in [10, 20] {
        assert_eq!(cache.get_whnf(a, DeclId(d)), Some(b));
    }
    assert_eq!(cache.get_whnf(a, DeclId(5)), None);
    assert_eq!(cache.get_infer_type(a, DeclId(20)), None);
    cache.insert_whnf(a, c, DeclId(5));
    cache.insert_whnf(a, b, DeclId(12));
    assert_eq!(cache.get_whnf(a, DeclId(5)), Some(c));
    cache.insert_infer_type(a, b, DeclId(20));
    assert_eq!(cache.get_infer_type(a, DeclId(19)), None);
    cache.insert_defeq_true(a, b, DeclId(10));
    cache.insert_defeq_true(b, c, DeclId(1));
    assert!(!cache.get_defeq_true(b, a, DeclId(9)));
    assert!(cache.get_defeq_true(b, a, DeclId(20)));
    assert!(!cache.get_defeq_true(a, c, DeclId(20)));
    cache.insert_defeq_true(b, a, DeclId(3));
    assert!(cache.get_defeq_true(a, b, DeclId(3)));
    let disabled = MonotonicSessionCache::new(&arena, 0);
    disabled.insert_whnf(a, a, DeclId(0));
    assert_eq!(disabled.get_whnf(a, DeclId(10)), None);
}
#[test]
fn eight_workers_race_visibility_and_eviction() {
    let mut arena = GlobalArena::new();
    let exprs: Vec<_> = (0..1024).map(|n| arena.intern_nat_u64(n)).collect();
    let ids: Vec<_> = exprs
        .into_iter()
        .map(|id| ClosedExprId::try_from_arena(&arena, id).unwrap())
        .collect();
    let cache = MonotonicSessionCache::new(&arena, 2);
    let barrier = std::sync::Barrier::new(8);
    std::thread::scope(|s| {
        for worker in 0..8 {
            let (ids, cache, barrier) = (&ids, &cache, &barrier);
            s.spawn(move || {
                barrier.wait();
                for j in 0..8192 {
                    let k = ids[(j + worker * 17) % ids.len()];
                    let v = ids[0];
                    let d = DeclId(worker as u32 + 1);
                    cache.insert_whnf(k, v, d);
                    cache.insert_infer_type(k, k, d);
                    cache.insert_defeq_true(k, v, d);
                    if let Some(x) = cache.get_whnf(k, d) {
                        assert_eq!(x, v)
                    }
                    assert!(cache.get_infer_type(k, DeclId(0)).is_none());
                    assert!(!cache.get_defeq_true(v, k, DeclId(0)));
                }
            });
        }
    });
    let s = cache.stats();
    assert_eq!(s.hits + s.misses, 8 * 8192 * 3);
    assert!(s.evictions > 0);
    assert!(s.inserts - s.evictions <= 3 * 64 * 2);
}

fn synthetic_arena() -> GlobalArena {
    let mut arena = GlobalArena::new();
    for n in 0..4096 {
        arena.intern_nat_u64(n);
    }
    arena
}

fn cache_workload(arena: &GlobalArena, threads: usize, ops: usize, capacity: usize) -> f64 {
    let ids: Vec<_> = (0..arena.num_exprs())
        .filter_map(|i| ClosedExprId::try_from_arena(arena, ExprId(i as u32)))
        .take(4096)
        .collect();
    assert_eq!(ids.len(), 4096);
    let cache = MonotonicSessionCache::new(arena, capacity);
    for &id in &ids {
        cache.insert_whnf(id, id, DeclId(5));
    }
    let barrier = std::sync::Barrier::new(threads + 1);
    let now = std::thread::scope(|scope| {
        for worker in 0..threads {
            let (ids, cache, barrier) = (&ids, &cache, &barrier);
            scope.spawn(move || {
                let mut state = worker as u32 + 1;
                barrier.wait();
                for i in 0..ops {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let r = (state >> 16) as usize;
                    // Half of requests share eight keys; the other half span 4096.
                    let key = ids[if r & 1 == 0 {
                        (r >> 1) % 8
                    } else {
                        (r >> 1) % ids.len()
                    }];
                    let decl = DeclId(5);
                    if i % 10 == 0 {
                        cache.insert_whnf(key, key, decl);
                    } else {
                        let current = if i % 10 == 1 { DeclId(4) } else { decl };
                        if let Some(v) = cache.get_whnf(key, current) {
                            assert_eq!(v, key);
                            assert_eq!(current, decl);
                        }
                    }
                }
            });
        }
        let start = std::time::Instant::now();
        barrier.wait();
        start
    });
    let elapsed = now.elapsed().as_secs_f64();
    let stats = cache.stats();
    assert_eq!(
        stats.hits + stats.misses,
        (threads * (ops - ops / 10)) as u64
    );
    assert!(stats.inserts - stats.evictions <= (64 * capacity) as u64);
    if capacity == 1 {
        assert!(stats.evictions > 0);
    } else {
        assert!(stats.hits > stats.misses);
    }
    elapsed
}

#[test]
fn concurrent_readers_and_fifo_eviction() {
    for threads in [16, 32] {
        cache_workload(&synthetic_arena(), threads, 4000, 1);
    }
}

#[test]
#[ignore = "release 90/10 cache benchmark; set LEAN_INIT_LIB to the full Lean 4.36.0 library"]
fn bench_97_cache() {
    use fast_lean_kernel::parse::{
        olean_loader::{LoadOptions, OleanSearchPath},
        olean_private::load_module_closure_with_private,
    };
    let search =
        OleanSearchPath::new([std::env::var_os("LEAN_INIT_LIB").expect("set LEAN_INIT_LIB")]);
    for module in ["synthetic", "Init", "Std"] {
        let arena = if module == "synthetic" {
            synthetic_arena()
        } else {
            load_module_closure_with_private(&search, &[module], LoadOptions::default(), 8)
                .unwrap()
                .0
        };
        for threads in [8, 16, 32] {
            let ops = 100_000;
            let mut times = Vec::new();
            for round in 0..4 {
                let elapsed = cache_workload(&arena, threads, ops, 128);
                if round > 0 {
                    times.push(elapsed);
                }
            }
            times.sort_by(f64::total_cmp);
            println!(
                "CACHE {module} {threads} {:.3}",
                threads as f64 * ops as f64 / times[1] / 1e6
            );
        }
    }
}

#[test]
fn a_warmed_memo_observes_replacement_eviction_and_table_identity() {
    use rustc_hash::FxBuildHasher;
    use std::hash::BuildHasher;
    let mut arena = GlobalArena::new();
    let exprs: Vec<_> = (0..128).map(|i| arena.intern_nat_u64(i)).collect();
    let x = exprs[0];
    let y = *exprs
        .iter()
        .skip(1)
        .find(|&&k| FxBuildHasher.hash_one(k) % 64 == FxBuildHasher.hash_one(x) % 64)
        .unwrap();
    let [x, y] = [x, y].map(|id| ClosedExprId::try_from_arena(&arena, id).unwrap());
    let cache = MonotonicSessionCache::new(&arena, 1);
    cache.insert_whnf(x, x, DeclId(10));
    assert_eq!(cache.get_whnf(x, DeclId(10)), Some(x));
    std::thread::scope(|s| {
        s.spawn(|| cache.insert_whnf(x, y, DeclId(5)))
            .join()
            .unwrap()
    });
    assert_eq!(cache.get_whnf(x, DeclId(5)), Some(y));
    assert_eq!(cache.get_whnf(x, DeclId(4)), None);
    assert_eq!(cache.get_infer_type(x, DeclId(10)), None);
    let other = MonotonicSessionCache::new(&arena, 1);
    assert_eq!(other.get_whnf(x, DeclId(10)), None);
    std::thread::scope(|s| {
        s.spawn(|| cache.insert_whnf(y, x, DeclId(0)))
            .join()
            .unwrap()
    });
    assert_eq!(cache.get_whnf(x, DeclId(10)), None);
    assert_eq!(cache.stats().evictions, 1);
}

#[test]
fn incremental_session_retains_base_cache_across_delta_rollbacks() {
    use fast_lean_kernel::{
        arena::intern::ExprInput,
        kernel::{
            decl::{CheckConfig, IncrementalCheckSession},
            CheckPolicy,
        },
        types::{BinderInfo, Decl, DefinitionSafety, KernelOutcome, LevelId, NameId, ReducibilityHints},
    };

    let mut arena = GlobalArena::new();
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "BaseP");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_id = arena.intern_name_str(NameId::ANONYMOUS, "base_id");
    let n_base_thm = arena.intern_name_str(NameId::ANONYMOUS, "base_thm");

    let e_prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let e_b0 = arena.intern_expr(ExprInput::BVar(0));
    let e_p = arena.intern_expr(ExprInput::Const {
        name: n_p,
        levels: &[],
    });
    let e_imp = arena.intern_expr(ExprInput::ForallE {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_p,
        binder_info: BinderInfo::Default,
    });
    let e_lam = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_b0,
        binder_info: BinderInfo::Default,
    });
    let e_id = arena.intern_expr(ExprInput::Const {
        name: n_id,
        levels: &[],
    });
    let e_app = arena.intern_expr(ExprInput::App {
        fn_id: e_id,
        arg_id: e_b0,
    });
    let e_proof = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_app,
        binder_info: BinderInfo::Default,
    });

    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_id,
        level_params: Box::default(),
        ty: e_imp,
        val: e_lam,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_id].into(),
    });
    arena.push_decl(Decl::Theorem {
        name: n_base_thm,
        level_params: Box::default(),
        ty: e_imp,
        val: e_proof,
        all: vec![n_base_thm].into(),
    });

    let base_ckpt = arena.checkpoint();
    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 64,
    };
    let (session_res, base_stats) = IncrementalCheckSession::new(&arena, cfg);
    let mut session = session_res.expect("base arena must verify");
    assert_eq!(base_stats.total_decls, 3);
    assert_eq!(session.base_decl_len(), 3);

    let inserts_after_base = session.cache_stats().inserts;
    assert!(inserts_after_base > 0, "base check should warm session cache");

    for round in 0..5u64 {
        let thm_name = arena.intern_name_str(NameId::ANONYMOUS, &format!("delta_thm_{round}"));
        if round % 2 == 0 {
            arena.push_decl(Decl::Theorem {
                name: thm_name,
                level_params: Box::default(),
                ty: e_imp,
                val: e_proof,
                all: vec![thm_name].into(),
            });
            let (outcome, delta_stats) = session.check_delta(&arena, 2, &[], &[]);
            assert!(
                matches!(outcome, KernelOutcome::Accepted),
                "round {round} expected Accepted, got {outcome:?}"
            );
            assert_eq!(delta_stats.total_decls, 1);
        } else {
            // Ill-typed theorem: Prop instead of BaseP -> BaseP.
            arena.push_decl(Decl::Theorem {
                name: thm_name,
                level_params: Box::default(),
                ty: e_imp,
                val: e_prop,
                all: vec![thm_name].into(),
            });
            let (outcome, _) = session.check_delta(&arena, 2, &[], &[]);
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "round {round} expected Rejected, got {outcome:?}"
            );
        }

        session.rollback_delta(None);
        arena.rollback(base_ckpt);
        assert_eq!(arena.checkpoint(), base_ckpt);
    }

    let final_stats = session.cache_stats();
    assert!(
        final_stats.hits > 0,
        "persistent session cache must serve base hits across delta checks, got {final_stats:?}"
    );
}

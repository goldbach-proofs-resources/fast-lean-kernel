use fast_lean_kernel::{
    arena::intern::GlobalArena,
    parse::{
        olean_fast::load_module_closure_parallel,
        olean_loader::{LoadOptions, OleanSearchPath},
    },
    sched::{compute_node_weights, DeclDag, ParallelDagExecutor, WeightedSchedule},
    types::*,
};
use std::{
    sync::atomic::{AtomicBool, Ordering::Relaxed},
    time::Instant,
};

fn axiom(a: &mut GlobalArena, name: NameId, ty: ExprId) {
    a.push_decl(Decl::Axiom {
        name,
        ty,
        level_params: Box::default(),
        is_unsafe: false,
    });
}
fn branch_arena() -> GlobalArena {
    let mut a = GlobalArena::new();
    let sort = a.intern_sort(LevelId::ZERO);
    let names: [_; 8] = std::array::from_fn(|i| a.intern_name_num(NameId::ANONYMOUS, i as u64));
    axiom(&mut a, names[0], sort);
    for i in 1..5 {
        let dep = a.intern_const(names[i - 1], &[]);
        axiom(&mut a, names[i], dep);
    }
    let mut heavy = a.intern_const(names[0], &[]);
    for _ in 0..8 {
        heavy = a.intern_app(heavy, heavy);
    }
    axiom(&mut a, names[5], heavy);
    let dep = a.intern_const(names[5], &[]);
    axiom(&mut a, names[6], dep);
    let mut medium = sort;
    for _ in 0..6 {
        medium = a.intern_app(medium, medium);
    }
    axiom(&mut a, names[7], medium);
    a
}
#[test]
fn short_heavy_branch_beats_long_light_branch() {
    let a = branch_arena();
    let dag = DeclDag::from_arena(&a);
    let s = WeightedSchedule::from_arena(&a, &dag);
    assert!(dag.nodes()[1].height > dag.nodes()[5].height);
    assert_eq!(s.weights(), [1, 1, 1, 1, 1, 9, 1, 7]);
    assert_eq!(s.bottom_levels(), [11, 4, 3, 2, 1, 10, 1, 7]);
    let stats = s.stats();
    assert_eq!(
        (
            stats.total_weight,
            stats.max_node_weight,
            stats.weighted_critical_path
        ),
        (22, 9, 11)
    );
    assert_eq!(stats.ideal_weighted_speedup, 2.0);
    let order = std::sync::Mutex::new(Vec::new());
    ParallelDagExecutor::new(1)
        .execute_weighted::<()>(&s, |i, _| {
            order.lock().unwrap().push(i);
            Ok(())
        })
        .unwrap();
    // Node 7 was ready from the start and must outrank newly released node 6.
    assert_eq!(order.into_inner().unwrap(), [0, 5, 7, 1, 2, 3, 4, 6]);
}
#[test]
fn shared_block_roots_rule_rhs_and_deep_terms() {
    let mut a = GlobalArena::new();
    let [base, ind, ctor, rec] =
        std::array::from_fn(|i| a.intern_name_num(NameId::ANONYMOUS, i as u64));
    let sort = a.intern_sort(LevelId::ZERO);
    let mut deep = sort;
    for _ in 0..50_000 {
        deep = a.intern_app(deep, deep)
    }
    axiom(&mut a, base, deep);
    let var = a.intern_bvar(0);
    let nat = a.intern_nat_u64(13);
    let string = a.intern_str("rule");
    let pair = a.intern_app(nat, string);
    let binding = a.intern_let(ind, sort, pair, var, false);
    let md = a.intern_mdata(binding);
    let lam = a.intern_lam(ind, sort, md, BinderInfo::Default);
    let forall = a.intern_forall(ind, sort, lam, BinderInfo::Default);
    let proj = a.intern_proj(base, 0, forall);
    let reference = a.intern_const(base, &[]);
    let rhs = a.intern_app(proj, reference);
    let rule = RecursorRule {
        ctor,
        nfields: 0,
        rhs,
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: ind,
            level_params: Box::default(),
            ty: lam,
            num_params: 0,
            num_indices: 0,
            all: vec![ind].into(),
            ctors: vec![ctor].into(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ctor,
            level_params: Box::default(),
            ty: binding,
            indep_ind: ind,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: rec,
            level_params: Box::default(),
            ty: forall,
            all: vec![ind].into(),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: vec![rule.clone(), rule].into(),
            k: false,
            is_unsafe: false,
        }],
    );
    let dag = DeclDag::from_arena(&a);
    assert_eq!(dag.nodes()[1].declarations, 1..4);
    assert_eq!(compute_node_weights(&a, &dag), [50_001, 12]);
}
#[test]
fn all_predecessors_complete_and_failed_runs_are_reusable() {
    let mut a = GlobalArena::new();
    let sort = a.intern_sort(LevelId::ZERO);
    let root = a.intern_name_str(NameId::ANONYMOUS, "Root");
    axiom(&mut a, root, sort);
    let dep = a.intern_const(root, &[]);
    let mut sink = sort;
    for i in 0..512 {
        let n = a.intern_name_num(root, i);
        axiom(&mut a, n, dep);
        let leaf = a.intern_const(n, &[]);
        sink = a.intern_app(sink, leaf);
    }
    let name = a.intern_name_str(root, "sink");
    axiom(&mut a, name, sink);
    let dag = DeclDag::from_arena(&a);
    let s = WeightedSchedule::from_arena(&a, &dag);
    for threads in [1, 4, 8] {
        let executor = ParallelDagExecutor::new(threads);
        assert_eq!(
            executor.execute_weighted(&s, |i, _| {
                assert_eq!(i, 0);
                Err(i)
            }),
            Err(0)
        );
        assert_eq!(
            executor.execute_weighted(&s, |i, _| {
                assert_ne!(i, 513);
                if i == 256 {
                    Err(i)
                } else {
                    Ok(())
                }
            }),
            Err(256)
        );
        let done: Vec<_> = dag.nodes().iter().map(|_| AtomicBool::new(false)).collect();
        executor
            .execute_weighted::<()>(&s, |i, node| {
                for &p in &node.predecessors {
                    assert!(done[p].load(Relaxed))
                }
                assert!(!done[i].swap(true, Relaxed));
                Ok(())
            })
            .unwrap();
        assert!(done.iter().all(|d| d.load(Relaxed)));
    }
}
#[cfg(panic = "unwind")]
#[test]
fn panic_in_callback_releases_peers() {
    let a = branch_arena();
    let dag = DeclDag::from_arena(&a);
    let s = WeightedSchedule::from_arena(&a, &dag);
    let result = std::panic::catch_unwind(|| {
        ParallelDagExecutor::new(8).execute_weighted::<()>(&s, |i, _| {
            if i == 0 {
                panic!("weighted callback failed")
            }
            Ok(())
        })
    });
    assert!(result.is_err());
}

#[test]
#[ignore = "set LEAN_INIT_LIB to the Lean 4.36.0 lib/lean directory"]
fn installed_init_end_to_end() {
    let search =
        OleanSearchPath::new([std::env::var_os("LEAN_INIT_LIB").expect("set LEAN_INIT_LIB")]);
    let start = Instant::now();
    let (a, closure) =
        load_module_closure_parallel(&search, &["Init"], LoadOptions::default(), 8).unwrap();
    let loaded = Instant::now();
    assert_eq!((closure.modules, closure.unique_constants), (668, 52_084));
    let dag = DeclDag::from_arena(&a);
    let graphed = Instant::now();
    let schedule = WeightedSchedule::from_arena(&a, &dag);
    let weighted = Instant::now();
    let nodes: Vec<_> = dag.nodes().iter().map(|_| AtomicBool::new(false)).collect();
    let declarations: Vec<_> = (0..a.num_decls()).map(|_| AtomicBool::new(false)).collect();
    ParallelDagExecutor::new(8)
        .execute_weighted::<()>(&schedule, |i, node| {
            for &p in &node.predecessors {
                assert!(nodes[p].load(Relaxed))
            }
            for d in node.declarations.clone() {
                let id = DeclId(d);
                assert_eq!(a.get_decl_id(a.get_decl(id).name()), Some(id));
                assert!(!declarations[d as usize].swap(true, Relaxed));
            }
            assert!(!nodes[i].swap(true, Relaxed));
            Ok(())
        })
        .unwrap();
    assert!(nodes.iter().chain(&declarations).all(|d| d.load(Relaxed)));
    let end = Instant::now();
    let stats = schedule.stats();
    assert!(
        stats.weighted_critical_path >= stats.max_node_weight
            && stats.weighted_critical_path <= stats.total_weight
    );
    eprintln!("modules={} declarations={} dag_nodes={} edges={} total_weight={} max_node_weight={} weighted_critical_path={} ideal_weighted_speedup={:.3} load={:?} dag={:?} weights={:?} execute_and_verify={:?} end_to_end={:?}",closure.modules,a.num_decls(),nodes.len(),dag.stats().edges,stats.total_weight,stats.max_node_weight,stats.weighted_critical_path,stats.ideal_weighted_speedup,loaded-start,graphed-loaded,weighted-graphed,end-weighted,end-start);
}

fn layered_arena(width: usize, layers: usize) -> GlobalArena {
    let mut a = GlobalArena::new();
    let sort = a.intern_sort(LevelId::ZERO);
    let names: Vec<_> = (0..width * layers)
        .map(|i| a.intern_name_num(NameId::ANONYMOUS, i as u64))
        .collect();
    for (i, &name) in names.iter().enumerate() {
        let ty = if i < width {
            sort
        } else {
            let base = (i / width - 1) * width;
            let left = a.intern_const(names[i - width], &[]);
            let right = a.intern_const(names[base + (i + 1) % width], &[]);
            a.intern_app(left, right)
        };
        axiom(&mut a, name, ty);
    }
    a
}

#[test]
fn layered_high_contention() {
    let a = layered_arena(128, 16);
    let dag = DeclDag::from_arena(&a);
    let schedule = WeightedSchedule::from_arena(&a, &dag);
    for threads in [16, 32] {
        let executor = ParallelDagExecutor::new(threads);
        assert_eq!(
            executor.execute_weighted(&schedule, |i, _| if i == 745 { Err(i) } else { Ok(()) }),
            Err(745)
        );
        #[cfg(panic = "unwind")]
        assert!(
            std::panic::catch_unwind(|| executor.execute_weighted::<()>(&schedule, |i, _| {
                if i == 384 {
                    panic!("cancel concurrent workers");
                }
                Ok(())
            }))
            .is_err()
        );
        let done: Vec<_> = dag.nodes().iter().map(|_| AtomicBool::new(false)).collect();
        executor
            .execute_weighted::<()>(&schedule, |i, node| {
                assert!(node.predecessors.iter().all(|&p| done[p].load(Relaxed)));
                assert!(!done[i].swap(true, Relaxed));
                Ok(())
            })
            .unwrap();
        assert!(done.iter().all(|d| d.load(Relaxed)));
    }
}

#[test]
#[ignore = "release microbenchmark; set LEAN_INIT_LIB to the full Lean 4.36.0 library"]
fn bench_97_weighted() {
    use fast_lean_kernel::parse::olean_private::load_module_closure_with_private;
    use std::time::Duration;
    let search =
        OleanSearchPath::new([std::env::var_os("LEAN_INIT_LIB").expect("set LEAN_INIT_LIB")]);
    for module in ["wide", "Init", "Std", "Lean"] {
        let a = if module == "wide" {
            layered_arena(1000, 50)
        } else {
            load_module_closure_with_private(&search, &[module], LoadOptions::default(), 8)
                .unwrap()
                .0
        };
        let dag = DeclDag::from_arena(&a);
        let schedule = WeightedSchedule::from_arena(&a, &dag);
        for micros in [0, 1] {
            for threads in [1, 4, 8, 16, 32] {
                let executor = ParallelDagExecutor::new(threads);
                let mut samples = Vec::new();
                for round in 0..4 {
                    let start = Instant::now();
                    executor
                        .execute_weighted::<()>(&schedule, |_, _| {
                            if micros != 0 {
                                let until = Instant::now() + Duration::from_micros(micros);
                                while Instant::now() < until {
                                    std::hint::spin_loop();
                                }
                            }
                            Ok(())
                        })
                        .unwrap();
                    let elapsed = start.elapsed().as_secs_f64();
                    if round > 0 {
                        samples.push(elapsed);
                    }
                }
                samples.sort_by(f64::total_cmp);
                let t = samples[1];
                println!(
                    "DAG {module} {} {} {micros} {threads} {:.3} {:.0}",
                    a.num_decls(),
                    dag.nodes().len(),
                    t * 1000.,
                    dag.nodes().len() as f64 / t
                );
            }
        }
    }
}

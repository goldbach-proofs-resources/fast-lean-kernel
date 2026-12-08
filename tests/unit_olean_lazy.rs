#![forbid(unsafe_code)]

//! Unit, red-team, and real-corpus tests for M5 `#172` Gruszka-style lazy proof-block
//! materialization and immediate check-and-reclaim (`src/parse/olean_lazy.rs`).

use fast_lean_kernel::{
    kernel::{
        decl::{check_arena_with_config, topo_sort_olean_arena, CheckConfig},
        CheckPolicy,
    },
    parse::{
        olean_lazy::{
            load_closure_lazy_with_hook, load_closure_stripped, partition_into_waves,
            plan_lazy_closure, verify_lazy_closure, LazyLoadOptions,
        },
        olean_loader::{LoadOptions, OleanSearchPath},
        olean_private::load_module_closure_with_private,
    },
    types::{Decl, KernelOutcome},
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = env::temp_dir().join(format!(
                "flk-olean-lazy-{prefix}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create temp dir {}: {e}", p.display()),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Minimal Lean 4.36.0 `.olean` builder (zero unsafe, zero external deps).
const BASE_ADDR: u64 = 0x50000;

struct OleanBuilder(Vec<u8>);

impl OleanBuilder {
    fn new() -> Self {
        let mut b = vec![0; 96];
        b[..6].copy_from_slice(b"olean\x02");
        b[7..13].copy_from_slice(b"4.36.0");
        b[40..80].fill(b'b');
        b[80..88].copy_from_slice(&BASE_ADDR.to_le_bytes());
        Self(b)
    }

    fn at(&self) -> u64 {
        BASE_ADDR + self.0.len() as u64
    }

    fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
        let at = self.at();
        let n = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
        self.0
            .extend([0, 0, 0, 0, n as u8, 0, fields.len() as u8, tag]);
        for &p in fields {
            self.0.extend(p.to_le_bytes());
        }
        self.0.extend(scalars);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }

    fn string(&mut self, s: &str) -> u64 {
        let at = self.at();
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 249]);
        let n = s.len() as u64 + 1;
        for k in [n, n, s.chars().count() as u64] {
            self.0.extend(k.to_le_bytes());
        }
        self.0.extend(s.as_bytes());
        self.0.push(0);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }

    fn name(&mut self, segs: &[&str]) -> u64 {
        let mut p = 1;
        for seg in segs {
            let s = self.string(seg);
            p = self.ctor(1, &[p, s], &[0; 8]);
        }
        p
    }

    fn array(&mut self, fields: &[u64]) -> u64 {
        let p = self.at();
        let n = fields.len() as u64;
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 246]);
        self.0.extend(n.to_le_bytes());
        self.0.extend(n.to_le_bytes());
        for &v in fields {
            self.0.extend(v.to_le_bytes());
        }
        p
    }

    /// Build a module with a base axiom + `num_theorems` theorems whose proof bodies contain
    /// deep proof-exclusive beta-redex chains `(fun (x : P) => ... x) h`, verifying that every
    /// proof-exclusive expression is materialized during the wave hook and reclaimed immediately.
    fn build_chain_module(
        imports: &[&str],
        ax_name: Option<&str>,
        prop_const: &str,
        thm_prefix: &str,
        num_theorems: usize,
        proof_depth: usize,
    ) -> Vec<u8> {
        Self::build_chain_with_proof(
            imports,
            ax_name,
            prop_const,
            thm_prefix,
            num_theorems,
            proof_depth,
            |_, proof, _| proof,
        )
    }

    fn build_chain_with_proof(
        imports: &[&str],
        ax_name: Option<&str>,
        prop_const: &str,
        thm_prefix: &str,
        num_theorems: usize,
        proof_depth: usize,
        rewrite: impl Fn(&mut Self, u64, u64) -> u64,
    ) -> Vec<u8> {
        let mut b = Self::new();
        let mut imp_items = Vec::new();
        for imp in imports {
            let n = b.name(&imp.split('.').collect::<Vec<_>>());
            imp_items.push(b.ctor(0, &[n], &[0, 1, 0]));
        }
        let imports_arr = b.array(&imp_items);
        let sort_prop = b.ctor(3, &[1], &[0; 8]); // Sort 0
        let bvar0 = b.ctor(0, &[1], &[0; 8]); // BVar 0
        let n_p = b.name(&prop_const.split('.').collect::<Vec<_>>());
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]); // Const prop_const []
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]); // ForallE x : P => P

        let mut names_vec = Vec::new();
        let mut consts_vec = Vec::new();

        if let Some(ax) = ax_name {
            let n_ax = b.name(&ax.split('.').collect::<Vec<_>>());
            let common = b.ctor(0, &[n_ax, 1, sort_prop], &[]);
            let ax_val = b.ctor(0, &[common], &[0]);
            let wrap = b.ctor(0, &[ax_val], &[]);
            names_vec.push(n_ax);
            consts_vec.push(wrap);
        }

        for i in 0..num_theorems {
            let n_thm = b.name(&[thm_prefix, &format!("thm_{i}")]);
            // Construct a wave-unique proof-exclusive beta chain of distinct binder arity so
            // alpha-equivalence hash-consing cannot collapse distinct waves' proof terms.
            let mut body = bvar0;
            let unique_depth = proof_depth + i;
            for d in 0..unique_depth {
                let n_y = b.name(&[&format!("{thm_prefix}_y_{i}_{d}")]);
                let mut inner_lam = bvar0;
                // Wrap with a nested identity lambda of depth (1 + (d % 3)) to make subterms unique.
                let extra = 1 + ((proof_depth + d) % 4);
                for k in 0..extra {
                    let n_z = b.name(&[&format!("z_{k}")]);
                    let lam_z = b.ctor(6, &[n_z, e_p, bvar0], &[0; 9]);
                    inner_lam = b.ctor(5, &[lam_z, inner_lam], &[0; 8]);
                }
                let lam = b.ctor(6, &[n_y, e_p, inner_lam], &[0; 9]);
                body = b.ctor(5, &[lam, body], &[0; 8]); // App lam body
            }
            let proof = b.ctor(6, &[n_x, e_p, body], &[0; 9]);
            let proof = rewrite(&mut b, proof, sort_prop);
            let common = b.ctor(0, &[n_thm, 1, e_imp], &[]);
            let all_list = b.ctor(1, &[n_thm, 1], &[]);
            let thm_val = b.ctor(0, &[common, proof, all_list], &[]);
            let wrap = b.ctor(2, &[thm_val], &[]); // ConstantInfo.thmInfo
            names_vec.push(n_thm);
            consts_vec.push(wrap);
        }

        let names = b.array(&names_vec);
        let constants = b.array(&consts_vec);
        let empty = b.array(&[]);
        let root = b.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
        b.0[88..96].copy_from_slice(&root.to_le_bytes());
        b.0
    }
}

fn write_mod(root: &Path, mod_name: &str, bytes: &[u8]) {
    let mut p = root.to_path_buf();
    for seg in mod_name.split('.') {
        p.push(seg);
    }
    p.set_extension("olean");
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, bytes).unwrap();
}

#[test]
fn lazy_plan_preserves_topological_order_and_wave_partition_bounds() {
    let dir = TempDir::new("plan-waves");
    let lib = dir.path();
    write_mod(
        lib,
        "A",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "A", 4, 5),
    );
    write_mod(
        lib,
        "B",
        &OleanBuilder::build_chain_module(&["A"], None, "BaseP", "B", 6, 8),
    );
    write_mod(
        lib,
        "C",
        &OleanBuilder::build_chain_module(&["B"], None, "BaseP", "C", 6, 8),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force 1 module per wave
        include_private: true,
    };
    let plan = plan_lazy_closure(&search, &["C"], &opts, 2).expect("plan succeeds");
    let names: Vec<&str> = plan.load_order.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, vec!["A", "B", "C"]);

    let waves = partition_into_waves(&plan.load_order, 1);
    assert_eq!(waves.len(), 3);
    assert_eq!(waves[0], 0..1);
    assert_eq!(waves[1], 1..2);
    assert_eq!(waves[2], 2..3);
}

#[test]
fn lazy_wave_materializes_full_proofs_for_hook_then_reclaims_all_proof_exclusive_exprs() {
    let dir = TempDir::new("materialize-reclaim");
    let lib = dir.path();
    write_mod(
        lib,
        "M0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "M0", 8, 10),
    );
    write_mod(
        lib,
        "M1",
        &OleanBuilder::build_chain_module(&["M0"], None, "BaseP", "M1", 8, 22),
    );
    write_mod(
        lib,
        "M2",
        &OleanBuilder::build_chain_module(&["M1"], None, "BaseP", "M2", 8, 34),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // 3 distinct waves
        include_private: true,
    };

    // Compare eager baseline expression count vs lazy streaming check-and-reclaim.
    let (eager_arena, _) =
        load_module_closure_with_private(&search, &["M2"], LoadOptions::default(), 2)
            .expect("eager load");

    let mut seen_waves = 0usize;
    let mut total_hook_theorems = 0usize;
    let (mut lazy_arena, summary) =
        load_closure_lazy_with_hook(&search, &["M2"], &opts, 2, |arena, ctx| {
            seen_waves += 1;
            assert_eq!(ctx.materialized_theorem_slots.len(), 8);
            // Every materialized theorem in this wave MUST be a full Decl::Theorem during hook!
            for &slot in ctx.materialized_theorem_slots {
                assert!(
                    matches!(arena.decls[slot], Decl::Theorem { .. }),
                    "slot {slot} must be materialized Decl::Theorem during verification hook"
                );
            }
            // Full kernel verification of the wave (including every materialized proof term!)
            // MUST succeed cleanly!
            let (outcome, _) = check_arena_with_config(
                arena,
                CheckConfig {
                    num_threads: 2,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Accepted),
                "wave {} failed kernel verification: {outcome:?}",
                ctx.wave_index
            );
            total_hook_theorems += ctx.materialized_theorem_slots.len();
            Ok(())
        })
        .expect("lazy load + wave verification");

    assert_eq!(seen_waves, 3);
    assert_eq!(total_hook_theorems, 24);
    assert_eq!(summary.waves, 3);
    assert_eq!(summary.theorems_verified_and_stripped, 24);
    assert_eq!(lazy_arena.num_decls(), eager_arena.num_decls());

    // After reclamation, zero Decl::Theorem proof bodies remain in persistent arena.
    assert!(
        lazy_arena
            .decls
            .iter()
            .all(|d| !matches!(d, Decl::Theorem { .. })),
        "all verified theorems must be demoted to proof-stripped stubs after wave rollback"
    );

    // Massive proof-exclusive expression reclamation: retained << eager, and peak << eager!
    assert!(
        summary.total_exprs_reclaimed > 0,
        "expected proof-exclusive expressions to be reclaimed"
    );
    assert!(
        summary.retained_expr_nodes * 5 < eager_arena.num_exprs(),
        "expected >80% expression retention reduction: retained={} vs eager={}",
        summary.retained_expr_nodes,
        eager_arena.num_exprs()
    );
    assert!(
        summary.peak_expr_nodes < eager_arena.num_exprs(),
        "expected wave peak exprs ({}) < eager total ({})",
        summary.peak_expr_nodes,
        eager_arena.num_exprs()
    );

    // Persistent stripped arena itself must remain 100% valid & checkable!
    topo_sort_olean_arena(&mut lazy_arena).expect("topo sort stripped arena");
    let (final_outcome, _) = check_arena_with_config(
        &lazy_arena,
        CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    );
    assert!(
        matches!(final_outcome, KernelOutcome::Accepted),
        "stripped persistent arena check failed: {final_outcome:?}"
    );
}

#[test]
fn lazy_hook_error_propagates_and_still_rolls_back_cleanly() {
    let dir = TempDir::new("hook-error");
    let lib = dir.path();
    write_mod(
        lib,
        "BadWave",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "BW", 3, 6),
    );
    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let err = load_closure_lazy_with_hook(
        &search,
        &["BadWave"],
        &LazyLoadOptions::default(),
        1,
        |_arena, _ctx| Err(fast_lean_kernel::types::KernelError::new("TEST_FAIL", "injected")),
    )
    .expect_err("hook error must abort lazy load");
    assert_eq!(err.code, "TEST_FAIL");
}

fn read_rss_mib() -> (f64, f64) {
    let mut rss = 0.0;
    let mut hwm = 0.0;
    if let Ok(text) = fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                    rss = kb / 1024.0;
                }
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<f64>().ok()) {
                    hwm = kb / 1024.0;
                }
            }
        }
    }
    (rss, hwm)
}

#[test]
#[ignore = "requires local Lean 4.36.0 olean library via FLK_LAZY_BENCH_LIB"]
fn bench_real_corpus_lazy_reclaim_and_stripped_soundness() {
    let lib_dir = PathBuf::from(env::var("FLK_LAZY_BENCH_LIB").expect("set FLK_LAZY_BENCH_LIB"));
    let module = env::var("FLK_LAZY_BENCH_MOD").unwrap_or_else(|_| "Init".to_string());
    let mode = env::var("FLK_LAZY_BENCH_MODE").unwrap_or_else(|_| "lazy".to_string());
    let wave_mb: u64 = env::var("FLK_LAZY_WAVE_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let verify_stripped = env::var("FLK_LAZY_VERIFY_STRIPPED").as_deref() == Ok("1");

    let search = OleanSearchPath::new(vec![lib_dir]);
    if mode == "eager" {
        let (mut arena, sum) =
            load_module_closure_with_private(&search, &[module.as_str()], LoadOptions::default(), 8)
                .expect("eager closure load");
        let (rss_load, hwm_load) = read_rss_mib();
        let mut check_s = 0.0;
        if verify_stripped {
            let t0 = std::time::Instant::now();
            topo_sort_olean_arena(&mut arena).expect("topo");
            let (out, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: 8,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            check_s = t0.elapsed().as_secs_f64();
            assert!(matches!(out, KernelOutcome::Accepted), "eager check failed: {out:?}");
        }
        let (rss_end, hwm_end) = read_rss_mib();
        println!(
            "MODE=eager MOD={} modules={} decls={} exprs={} load_s={:.3} check_s={:.3} rss_load_mib={:.1} hwm_load_mib={:.1} rss_end_mib={:.1} hwm_end_mib={:.1}",
            module,
            sum.modules,
            arena.num_decls(),
            arena.num_exprs(),
            sum.elapsed.as_secs_f64(),
            check_s,
            rss_load,
            hwm_load,
            rss_end,
            hwm_end,
        );
    } else {
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: wave_mb * 1024 * 1024,
            include_private: true,
        };
        let (mut arena, sum) =
            load_closure_stripped(&search, &[module.as_str()], &opts, 8).expect("lazy closure load");
        let (rss_load, hwm_load) = read_rss_mib();
        let mut check_s = 0.0;
        if verify_stripped {
            let t0 = std::time::Instant::now();
            topo_sort_olean_arena(&mut arena).expect("topo");
            let (out, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: 8,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            check_s = t0.elapsed().as_secs_f64();
            assert!(
                matches!(out, KernelOutcome::Accepted),
                "stripped persistent arena check failed on {module}: {out:?}"
            );
        }
        let (rss_end, hwm_end) = read_rss_mib();
        println!(
            "MODE=lazy MOD={} waves={} wave_mb={} modules={} decls={} thms_stripped={} retained_exprs={} peak_exprs={} reclaimed_exprs={} reclaim_pct={:.1}% load_s={:.3} check_s={:.3} rss_load_mib={:.1} hwm_load_mib={:.1} rss_end_mib={:.1} hwm_end_mib={:.1}",
            module,
            sum.waves,
            wave_mb,
            sum.modules,
            sum.total_decls,
            sum.theorems_verified_and_stripped,
            sum.retained_expr_nodes,
            sum.peak_expr_nodes,
            sum.total_exprs_reclaimed,
            sum.reclaim_ratio() * 100.0,
            sum.elapsed.as_secs_f64(),
            check_s,
            rss_load,
            hwm_load,
            rss_end,
            hwm_end,
        );
    }
}

fn verify_options() -> (LazyLoadOptions, CheckConfig) {
    (
        LazyLoadOptions {
            wave_budget_bytes: 1,
            ..Default::default()
        },
        CheckConfig {
            policy: CheckPolicy::OleanLibrary,
            num_threads: 2,
            ..Default::default()
        },
    )
}

#[test]
fn verified_waves_use_prior_declarations_and_reclaim_checked_proofs() {
    let dir = TempDir::new("verified-waves");
    let lib = dir.path();
    write_mod(
        lib,
        "A",
        &OleanBuilder::build_chain_module(&[], Some("P"), "P", "A", 2, 3),
    );
    write_mod(
        lib,
        "B",
        &OleanBuilder::build_chain_with_proof(&["A"], None, "P", "B", 1, 0, |b, _, _| {
            let name = b.name(&["A", "thm_0"]);
            b.ctor(4, &[name, 1], &[0; 8])
        }),
    );
    write_mod(
        lib,
        "C",
        &OleanBuilder::build_chain_module(&["B"], None, "P", "C", 3, 18),
    );
    let search = OleanSearchPath::new(vec![lib.to_owned()]);
    let (opts, cfg) = verify_options();
    let (mut eager, _) = load_module_closure_with_private(&search, &["C"], opts.base, 2).unwrap();
    topo_sort_olean_arena(&mut eager).unwrap();
    let (outcome, baseline) = check_arena_with_config(&eager, cfg);
    assert!(matches!(outcome, KernelOutcome::Accepted));
    let (summary, stats) = verify_lazy_closure(&search, &["C"], &opts, cfg).unwrap();
    assert_eq!(stats.safe_checked, baseline.safe_checked);
    assert_eq!(stats.total_decls, 7);
    assert_eq!(summary.waves, 3);
    assert_eq!(summary.theorems_verified_and_stripped, 6);
    assert_eq!(summary.verification_attempts, 1);
    assert!(summary.total_exprs_reclaimed > 0);
    assert!(summary.retained_expr_nodes < eager.num_exprs());
}

#[test]
fn cross_wave_conversion_unfolds_a_persistent_definition() {
    let dir = TempDir::new("verified-definition");
    let lib = dir.path();
    write_mod(
        lib,
        "A",
        &OleanBuilder::build_chain_module(&[], Some("P"), "P", "A", 1, 0),
    );
    // Alias imports A and defines Q : Prop := P. B uses A's proof of P -> P at Q -> Q.
    let mut b = OleanBuilder::new();
    let module_a = b.name(&["A"]);
    let import = b.ctor(0, &[module_a], &[0, 1, 0]);
    let imports = b.array(&[import]);
    let name = b.name(&["Q"]);
    let prop = b.ctor(3, &[1], &[0; 8]);
    let p = b.name(&["P"]);
    let value = b.ctor(4, &[p, 1], &[0; 8]);
    let header = b.ctor(0, &[name, 1, prop], &[]);
    let all = b.ctor(1, &[name, 1], &[]);
    let def = b.ctor(0, &[header, value, 3, all], &[1]);
    let wrapper = b.ctor(1, &[def], &[]);
    let names = b.array(&[name]);
    let constants = b.array(&[wrapper]);
    let empty = b.array(&[]);
    let root = b.ctor(0, &[imports, names, constants, empty, empty], &[1]);
    b.0[88..96].copy_from_slice(&root.to_le_bytes());
    write_mod(lib, "Alias", &b.0);
    write_mod(
        lib,
        "B",
        &OleanBuilder::build_chain_with_proof(&["Alias"], None, "Q", "B", 1, 0, |b, _, _| {
            let name = b.name(&["A", "thm_0"]);
            b.ctor(4, &[name, 1], &[0; 8])
        }),
    );
    let search = OleanSearchPath::new(vec![lib.to_owned()]);
    let (opts, cfg) = verify_options();
    let (summary, stats) = verify_lazy_closure(&search, &["B"], &opts, cfg).unwrap();
    assert_eq!(summary.waves, 3);
    assert_eq!(stats.safe_checked, 4);
}

#[test]
fn later_ill_typed_proof_and_distinct_reexport_are_checked() {
    let dir = TempDir::new("verified-bad-wave");
    let lib = dir.path();
    write_mod(
        lib,
        "A",
        &OleanBuilder::build_chain_module(&[], Some("P"), "P", "A", 1, 2),
    );
    let search = OleanSearchPath::new(vec![lib.to_owned()]);
    let (opts, cfg) = verify_options();
    for prefix in ["B", "A"] {
        write_mod(
            lib,
            "B",
            &OleanBuilder::build_chain_with_proof(&["A"], None, "P", prefix, 1, 0, |_, _, prop| {
                prop
            }),
        );
        let Err(KernelOutcome::Rejected(err)) = verify_lazy_closure(&search, &["B"], &opts, cfg)
        else {
            panic!("invalid proof of {prefix}.thm_0 must be rejected")
        };
        assert!(err.detail.contains(&format!("{prefix}.thm_0")), "{err:?}");
    }
    // The canonical slot now has the good body. The earlier, noncanonical proof
    // must still pass the same kernel check.
    write_mod(lib, "A", &OleanBuilder::build_chain_with_proof(
        &[], Some("P"), "P", "A", 1, 0, |_, _, prop| prop));
    write_mod(lib, "B", &OleanBuilder::build_chain_module(&["A"], None, "P", "A", 1, 1));
    assert!(matches!(verify_lazy_closure(&search, &["B"], &opts, cfg),
        Err(KernelOutcome::Rejected(_))));
}

#[test]
fn forward_reference_restarts_with_a_joint_wave() {
    let dir = TempDir::new("verified-forward");
    let lib = dir.path();
    write_mod(lib, "A", &OleanBuilder::build_chain_module(&[], None, "P", "A", 1, 2));
    write_mod(lib, "B", &OleanBuilder::build_chain_module(&["A"], Some("P"), "P", "B", 0, 0));
    let search = OleanSearchPath::new(vec![lib.to_owned()]);
    let (opts, cfg) = verify_options();
    let (summary, stats) = verify_lazy_closure(&search, &["B"], &opts, cfg).unwrap();
    assert_eq!(summary.verification_attempts, 2);
    assert_eq!(summary.waves, 1);
    assert_eq!(stats.safe_checked, 2);
}

#[test]
fn lazy_cli_checks_exit_codes_and_reports_wave_metrics() {
    let dir = TempDir::new("verified-cli");
    let lib = dir.path();
    let call = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_fast-lean-kernel"))
            .args(["--lean-path"])
            .arg(lib)
            .args(args)
            .output()
            .unwrap()
    };
    let args = [
        "--olean",
        "A",
        "--lazy-proofs",
        "--json",
        "--stats",
        "--wave-budget-mib",
        "1",
    ];
    write_mod(
        lib,
        "A",
        &OleanBuilder::build_chain_module(&[], Some("P"), "P", "A", 1, 3),
    );
    let ok = call(&args);
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let json = String::from_utf8(ok.stdout).unwrap();
    for key in [
        "waves",
        "peak_exprs",
        "retained_exprs",
        "reclaimed_exprs",
        "peak_rss_mib",
    ] {
        assert!(json.contains(&format!("\"{key}\"")), "{json}");
        assert!(String::from_utf8_lossy(&ok.stderr).contains(key));
    }
    write_mod(
        lib,
        "A",
        &OleanBuilder::build_chain_with_proof(&[], Some("P"), "P", "A", 1, 0, |_, _, prop| prop),
    );
    let bad = call(&args);
    assert_eq!(bad.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad.stdout).contains("\"rejected\""));
    write_mod(
        lib,
        "A",
        &OleanBuilder::build_chain_module(&[], Some("Lean.trustCompiler"), "P", "A", 0, 0),
    );
    let decline = call(&["--olean", "A", "--lazy-proofs", "--json", "--strict-arena"]);
    assert_eq!(
        decline.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&decline.stdout)
    );
    assert!(String::from_utf8_lossy(&decline.stdout).contains("\"declined\""));
    for invalid in [
        vec!["--olean", "A", "--lazy-proofs", "--public-only"],
        vec!["--lazy-proofs", "input.ndjson"],
        vec!["--olean", "A", "--wave-budget-mib", "1"],
        vec!["--olean", "A", "--lazy-proofs", "--wave-budget-mib=0"],
        vec![
            "--olean",
            "A",
            "--lazy-proofs",
            "--wave-budget-mib=18446744073709551615",
        ],
    ] {
        let output = call(&invalid);
        assert!(!output.status.success(), "{invalid:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains("--"));
    }
}

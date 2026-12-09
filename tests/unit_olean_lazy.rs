#![forbid(unsafe_code)]

//! Unit, red-team, and real-corpus tests for M5 `#172` Gruszka-style lazy proof-block
//! materialization and immediate check-and-reclaim (`src/parse/olean_lazy.rs`).

use fast_lean_kernel::{
    arena::intern::GlobalArena,
    kernel::{
        decl::{
            check_arena_with_config, topo_sort_olean_arena, CheckConfig, IncrementalCheckSession,
            StreamingOleanSession,
        },
        CheckPolicy,
    },
    parse::{
        olean_lazy::{
            load_closure_lazy_with_hook, load_closure_lazy_with_two_phase_hooks,
            partition_into_waves, plan_lazy_closure, LazyLoadOptions, LazyWaveStage,
        },
        olean_loader::{LoadOptions, OleanSearchPath},
        olean_private::load_module_closure_with_private,
    },
    types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelError,
        KernelOutcome, LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    },
};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const BIN: &str = env!("CARGO_BIN_EXE_fast-lean-kernel");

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

struct OleanBuilder(Vec<u8>, u64);

impl OleanBuilder {
    fn new() -> Self {
        Self::with_base(BASE_ADDR)
    }

    fn with_base(base_addr: u64) -> Self {
        let mut b = vec![0; 96];
        b[..6].copy_from_slice(b"olean\x02");
        b[7..13].copy_from_slice(b"4.36.0");
        b[40..80].fill(b'b');
        b[80..88].copy_from_slice(&base_addr.to_le_bytes());
        Self(b, base_addr)
    }

    fn at(&self) -> u64 {
        self.1 + self.0.len() as u64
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

    fn finish(mut self, imports: &[&str], entries: &[(u64, u64)]) -> Vec<u8> {
        let mut imp_items = Vec::new();
        for imp in imports {
            let n = self.name(&imp.split('.').collect::<Vec<_>>());
            imp_items.push(self.ctor(0, &[n], &[0, 1, 0]));
        }
        let imports_arr = self.array(&imp_items);
        let names_vec: Vec<u64> = entries.iter().map(|&(n, _)| n).collect();
        let consts_vec: Vec<u64> = entries.iter().map(|&(_, c)| c).collect();
        let names = self.array(&names_vec);
        let constants = self.array(&consts_vec);
        let empty = self.array(&[]);
        let root = self.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
        self.0[88..96].copy_from_slice(&root.to_le_bytes());
        self.0
    }

    fn axiom_entry(&mut self, name_segs: &[&str], ty: u64, is_unsafe: bool) -> (u64, u64) {
        let n = self.name(name_segs);
        let common = self.ctor(0, &[n, 1, ty], &[]);
        let ax_val = self.ctor(0, &[common], &[u8::from(is_unsafe)]);
        let wrap = self.ctor(0, &[ax_val], &[]);
        (n, wrap)
    }

    fn safe_abbrev_def_entry(&mut self, name_segs: &[&str], ty: u64, val: u64) -> (u64, u64) {
        let n = self.name(name_segs);
        let common = self.ctor(0, &[n, 1, ty], &[]);
        let all_list = self.ctor(1, &[n, 1], &[]);
        // hints = 3 (ReducibilityHints.abbrev), safety = 1 (DefinitionSafety.safe)
        let def_val = self.ctor(0, &[common, val, 3, all_list], &[1]);
        let wrap = self.ctor(1, &[def_val], &[]);
        (n, wrap)
    }

    fn theorem_entry(&mut self, name_segs: &[&str], ty: u64, val: u64) -> (u64, u64) {
        let n = self.name(name_segs);
        let common = self.ctor(0, &[n, 1, ty], &[]);
        let all_list = self.ctor(1, &[n, 1], &[]);
        let thm_val = self.ctor(0, &[common, val, all_list], &[]);
        let wrap = self.ctor(2, &[thm_val], &[]);
        (n, wrap)
    }
}

fn write_mod_ext(root: &Path, mod_name: &str, ext: &str, bytes: &[u8]) {
    let mut p = root.to_path_buf();
    for seg in mod_name.split('.') {
        p.push(seg);
    }
    p.set_extension(ext);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, bytes).unwrap();
}

fn write_mod(root: &Path, mod_name: &str, bytes: &[u8]) {
    write_mod_ext(root, mod_name, "olean", bytes);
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

#[test]
fn streaming_session_multi_wave_valid_proofs_and_out_of_order_decls_accepted() {
    let dir = TempDir::new("stream-valid");
    let lib = dir.path();

    // Wave 0: base axiom + proof chain theorems.
    write_mod(
        lib,
        "W0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "W0", 4, 8),
    );

    // Wave 1: deliberately emit `W1.uses_helper` BEFORE `W1.helper` (simulating Lean 4 SMap
    // hash-bucket order!) so per-wave topological sorting MUST order them before verification.
    let w1_bytes = {
        let mut b = OleanBuilder::new();
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);

        let n_helper = b.name(&["W1", "helper"]);
        let e_helper = b.ctor(4, &[n_helper, 1], &[0; 8]);
        let app_helper_x = b.ctor(5, &[e_helper, bvar0], &[0; 8]);
        let proof_uses = b.ctor(6, &[n_x, e_p, app_helper_x], &[0; 9]);
        let proof_helper = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);

        let e_uses = b.theorem_entry(&["W1", "uses_helper"], e_imp, proof_uses);
        let e_hlp = b.theorem_entry(&["W1", "helper"], e_imp, proof_helper);
        b.finish(&["W0"], &[e_uses, e_hlp])
    };
    write_mod(lib, "W1", &w1_bytes);

    // Wave 2: depends on W1.
    write_mod(
        lib,
        "W2",
        &OleanBuilder::build_chain_module(&["W1"], None, "BaseP", "W2", 4, 14),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force 3 separate waves
        include_private: true,
    };

    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let (arena, summary) = load_closure_lazy_with_hook(&search, &["W2"], &opts, 2, |a, ctx| {
        let outcome = session.verify_wave(a, ctx.wave_decl_start, ctx.materialized_theorem_slots);
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "wave {} rejected: {outcome:?}",
            ctx.wave_index
        );
        Ok(())
    })
    .expect("multi-wave streaming verification must succeed");

    assert_eq!(summary.waves, 3);
    assert_eq!(session.waves_verified(), 3);
    assert_eq!(session.verified_decl_len(), arena.num_decls());
    assert_eq!(session.stats().total_decls, arena.num_decls());
    assert_eq!(session.stats().safe_checked, arena.num_decls());
    assert_eq!(summary.theorems_verified_and_stripped, 10);
    assert!(summary.total_exprs_reclaimed > 0);
    assert!(arena.decls.iter().all(|d| !matches!(d, Decl::Theorem { .. })));
}

#[test]
fn streaming_session_rejects_ill_typed_theorem_proof_in_wave_k() {
    let dir = TempDir::new("stream-bad-proof");
    let lib = dir.path();

    // Wave 0: valid base axiom + valid theorems.
    write_mod(
        lib,
        "Good0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "Good0", 2, 5),
    );

    // Wave 1: theorem has a WELL-TYPED Prop signature `(x : BaseP) -> BaseP`,
    // but an ILL-TYPED proof body `fun (x : BaseP) => Sort 0` (Sort 0 : Type 0 != BaseP)!
    let bad1_bytes = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let bad_proof = b.ctor(6, &[n_x, e_p, sort_prop], &[0; 9]);
        let e_bad = b.theorem_entry(&["Bad1", "ill_typed_thm"], e_imp, bad_proof);
        b.finish(&["Good0"], &[e_bad])
    };
    write_mod(lib, "Bad1", &bad1_bytes);

    // Wave 2: valid downstream module (MUST NOT be reached after Wave 1 aborts!).
    write_mod(
        lib,
        "After2",
        &OleanBuilder::build_chain_module(&["Bad1"], None, "BaseP", "After2", 2, 5),
    );

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // 3 distinct waves
        include_private: true,
    };

    // Baseline check: explicitly stripping with a no-op hook (unverified!) WOULD accept the
    // well-typed stub alone, proving only Phase-C streaming verification catches the bogus proof body!
    let (stripped_only, _) =
        load_closure_lazy_with_hook(&search, &["After2"], &opts, 2, |_arena, _ctx| Ok(()))
            .expect("unverified stripped load");
    let (stripped_outcome, _) = check_arena_with_config(
        &stripped_only,
        CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    );
    assert!(matches!(stripped_outcome, KernelOutcome::Accepted));

    // Streaming verification MUST reject Wave 1 and short-circuit BEFORE Wave 2 runs!
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let mut waves_seen = Vec::new();
    let mut captured_outcome = None;
    let res = load_closure_lazy_with_hook(&search, &["After2"], &opts, 2, |a, ctx| {
        waves_seen.push(ctx.wave_index);
        let outcome = session.verify_wave(a, ctx.wave_decl_start, ctx.materialized_theorem_slots);
        if !matches!(outcome, KernelOutcome::Accepted) {
            captured_outcome = Some(outcome);
            return Err(KernelError::new("WAVE_REJECTED", "ill-typed proof"));
        }
        Ok(())
    });
    assert!(res.is_err(), "ill-typed wave theorem must abort lazy load");
    assert_eq!(waves_seen, vec![0, 1], "must short-circuit before wave 2");
    assert!(
        matches!(captured_outcome, Some(KernelOutcome::Rejected(_))),
        "expected Rejected outcome, got {captured_outcome:?}"
    );
    assert_eq!(session.waves_verified(), 1);

    // End-to-end CLI `--lazy-proofs` MUST also exit with code 1 (REJECTED)!
    let output = Command::new(BIN)
        .args([
            "--olean",
            "After2",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--wave-budget-mib",
            "1",
            "--threads",
            "2",
            "--json",
        ])
        .output()
        .expect("run fast-lean-kernel");
    assert_eq!(
        output.status.code(),
        Some(1),
        "CLI must exit 1 on ill-typed proof; stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("REJECTED"), "stderr={stderr}");
    assert!(stdout.contains("\"ok\": false"), "stdout={stdout}");
    assert!(stdout.contains("\"outcome\": \"rejected\""), "stdout={stdout}");
}

#[test]
fn streaming_session_rollback_expr_id_reuse_isolates_session_cache() {
    // Helper that builds Wave 0 with an ephemeral closed expression `e_ephem = idP P` strictly
    // above `proof_ckpt`, verifies Wave 0 (populating `MonotonicSessionCache`), demotes the
    // theorem and rolls back `proof_ckpt`, then reuses the EXACT SAME `ExprId` slot for `idP Q`!
    let setup_wave0_and_rollback = || {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idP");
        let n_t0 = arena.intern_name_str(NameId::ANONYMOUS, "t0");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

        let e_p = arena.intern_const(n_p, &[]);
        let e_q = arena.intern_const(n_q, &[]);
        let e_id = arena.intern_const(n_id, &[]);
        let e_prop_to_prop = arena.intern_forall(n_x, prop, prop, BinderInfo::Default);
        let e_id_val = arena.intern_lam(n_x, prop, b0, BinderInfo::Default);
        let e_p_to_p = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);

        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_q,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Definition {
            name: n_id,
            level_params: Box::default(),
            ty: e_prop_to_prop,
            val: e_id_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_id].into(),
        });
        let stub_t0 = Decl::Axiom {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p_to_p,
            is_unsafe: false,
        };
        let t0_slot = arena.push_decl(stub_t0.clone()).0 as usize;
        let t0_stub_meta = arena.decl_meta[t0_slot];

        // Checkpoint BEFORE materializing Wave 0 theorem proof expressions!
        let proof_ckpt = arena.checkpoint();

        // Ephemeral closed expression `idP P` allocated strictly at `ExprId(proof_ckpt.exprs_len)`.
        let e_ephem_id_p = arena.intern_app(e_id, e_p);
        assert_eq!(e_ephem_id_p.0 as usize, proof_ckpt.exprs_len);
        // Proof: `fun (x : P) => (fun (y : idP P) => y) x`.
        // Checking this triggers `whnf(e_ephem_id_p) = P` and `defeq(P, e_ephem_id_p) = true`,
        // inserting `e_ephem_id_p` into `MonotonicSessionCache`!
        let inner_lam = arena.intern_lam(n_y, e_ephem_id_p, b0, BinderInfo::Default);
        let inner_app = arena.intern_app(inner_lam, b0);
        let proof_t0 = arena.intern_lam(n_x, e_p, inner_app, BinderInfo::Default);
        arena.decls[t0_slot] = Decl::Theorem {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p_to_p,
            val: proof_t0,
            all: vec![n_t0].into(),
        };

        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            cache_shard_limit: 4096,
        });
        let w0_out = session.verify_wave(&arena, 0, &[t0_slot]);
        assert!(
            matches!(w0_out, KernelOutcome::Accepted),
            "wave 0 must be accepted: {w0_out:?}"
        );
        assert!(
            session.stats().cache_stats.inserts > 0,
            "wave 0 must exercise MonotonicSessionCache"
        );

        // Phase D: Demote `t0` back to stub and roll back `proof_ckpt`.
        arena.decls[t0_slot] = stub_t0;
        arena.decl_meta[t0_slot] = t0_stub_meta;
        arena.rollback(proof_ckpt);

        // Wave 1: Intern `idP Q` — MUST reuse the EXACT SAME `ExprId` slot `e_ephem_id_p`!
        let e_reused_id_q = arena.intern_app(e_id, e_q);
        assert_eq!(
            e_reused_id_q, e_ephem_id_p,
            "wave 1 expression must reuse the rolled-back ExprId slot"
        );

        (arena, session, e_p, e_q, e_reused_id_q, b0, n_x)
    };

    // Sub-test A (Soundness): Bogus theorem claims `(x : P) -> idP Q := fun x => x`.
    // If Wave 0's stale cache entry `whnf(ExprId(K)) = P` or `defeq(P, ExprId(K)) = true`
    // leaked across rollback, this unsound theorem would be FALSELY ACCEPTED!
    {
        let (mut arena, mut session, e_p, _e_q, e_reused_id_q, b0, n_x) =
            setup_wave0_and_rollback();
        let wave1_start = arena.num_decls();
        let n_bogus = arena.intern_name_str(NameId::ANONYMOUS, "bogus_p_to_id_q");
        let ty_bogus = arena.intern_forall(n_x, e_p, e_reused_id_q, BinderInfo::Default);
        let val_bogus = arena.intern_lam(n_x, e_p, b0, BinderInfo::Default);
        let slot = arena
            .push_decl(Decl::Theorem {
                name: n_bogus,
                level_params: Box::default(),
                ty: ty_bogus,
                val: val_bogus,
                all: vec![n_bogus].into(),
            })
            .0 as usize;
        let out = session.verify_wave(&arena, wave1_start, &[slot]);
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "stale cache entry must NEVER cause bogus theorem to be accepted: {out:?}"
        );
    }

    // Sub-test B (Completeness): Valid theorem proves `(x : Q) -> idP Q := fun x => x`.
    // If Wave 0's stale cache entry `whnf(ExprId(K)) = P` leaked, this valid theorem would fail!
    {
        let (mut arena, mut session, _e_p, e_q, e_reused_id_q, b0, n_x) =
            setup_wave0_and_rollback();
        let wave1_start = arena.num_decls();
        let n_good = arena.intern_name_str(NameId::ANONYMOUS, "good_q_to_id_q");
        let ty_good = arena.intern_forall(n_x, e_q, e_reused_id_q, BinderInfo::Default);
        let val_good = arena.intern_lam(n_x, e_q, b0, BinderInfo::Default);
        let slot = arena
            .push_decl(Decl::Theorem {
                name: n_good,
                level_params: Box::default(),
                ty: ty_good,
                val: val_good,
                all: vec![n_good].into(),
            })
            .0 as usize;
        let out = session.verify_wave(&arena, wave1_start, &[slot]);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "valid wave 1 theorem using reused ExprId must be accepted: {out:?}"
        );
    }
}

#[test]
fn streaming_session_cross_wave_def_unfolding_in_later_wave_theorem() {
    let dir = TempDir::new("cross-wave-def");
    let lib = dir.path();

    // Wave 0 (`DefMod`): `axiom BaseP : Prop`, `axiom hBaseP : BaseP`, `axiom OtherP : Prop`,
    // `def aliasP : Prop := BaseP`, and a wave-0 theorem `t0 : aliasP := hBaseP` (stripped after wave 0).
    let def_mod = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_hp = b.name(&["hBaseP"]);
        let e_hp = b.ctor(4, &[n_hp, 1], &[0; 8]);
        let n_alias = b.name(&["DefMod", "aliasP"]);
        let e_alias = b.ctor(4, &[n_alias, 1], &[0; 8]);

        let a_p = b.axiom_entry(&["BaseP"], sort_prop, false);
        let a_other = b.axiom_entry(&["OtherP"], sort_prop, false);
        let a_hp = b.axiom_entry(&["hBaseP"], e_p, false);
        let d_alias = b.safe_abbrev_def_entry(&["DefMod", "aliasP"], sort_prop, e_p);
        let t0 = b.theorem_entry(&["DefMod", "t0"], e_alias, e_hp);
        b.finish(&[], &[a_p, a_other, a_hp, d_alias, t0])
    };
    write_mod(lib, "DefMod", &def_mod);

    // Wave 1 (`UseMod`): unfolds `DefMod.aliasP` (from Wave 0!) to check `use_alias : DefMod.aliasP := hBaseP`.
    let use_mod = {
        let mut b = OleanBuilder::new();
        let n_hp = b.name(&["hBaseP"]);
        let e_hp = b.ctor(4, &[n_hp, 1], &[0; 8]);
        let n_alias = b.name(&["DefMod", "aliasP"]);
        let e_alias = b.ctor(4, &[n_alias, 1], &[0; 8]);
        let t1 = b.theorem_entry(&["UseMod", "use_alias"], e_alias, e_hp);
        b.finish(&["DefMod"], &[t1])
    };
    write_mod(lib, "UseMod", &use_mod);

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force DefMod in Wave 0 and UseMod in Wave 1
        include_private: true,
    };

    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let (_arena, summary) =
        load_closure_lazy_with_hook(&search, &["UseMod"], &opts, 2, |a, ctx| {
            let outcome =
                session.verify_wave(a, ctx.wave_decl_start, ctx.materialized_theorem_slots);
            assert!(
                matches!(outcome, KernelOutcome::Accepted),
                "cross-wave def unfolding wave {} failed: {outcome:?}",
                ctx.wave_index
            );
            Ok(())
        })
        .expect("cross-wave def unfolding must succeed");

    assert_eq!(summary.waves, 2);
    assert_eq!(session.waves_verified(), 2);
    assert_eq!(summary.theorems_verified_and_stripped, 2);
}

#[test]
fn cli_lazy_proofs_e2e_stats_json_axioms_and_flag_validation() {
    let dir = TempDir::new("cli-e2e-lazy");
    let lib = dir.path();

    // Multi-wave valid modules for stats & JSON check.
    write_mod(
        lib,
        "L0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "L0", 4, 8),
    );
    write_mod(
        lib,
        "L1",
        &OleanBuilder::build_chain_module(&["L0"], None, "BaseP", "L1", 4, 14),
    );

    let ok_out = Command::new(BIN)
        .args([
            "--olean",
            "L1",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--wave-budget-mib",
            "1",
            "--threads",
            "2",
            "--stats",
            "--json",
        ])
        .output()
        .expect("run fast-lean-kernel --lazy-proofs");
    assert_eq!(
        ok_out.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr),
    );
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    let stderr = String::from_utf8_lossy(&ok_out.stderr);
    for needle in [
        "waves=",
        "reclaimed_exprs=",
        "retained_exprs=",
        "peak_exprs=",
        "peak_rss_mib=",
    ] {
        assert!(stderr.contains(needle), "stderr missing {needle}: {stderr}");
    }
    for needle in [
        "\"ok\": true",
        "\"lazy_proofs\": true",
        "\"wave_budget_mib\": 1",
        "\"waves\":",
        "\"reclaimed_exprs\":",
        "\"retained_exprs\":",
        "\"peak_exprs\":",
        "\"peak_rss_mib\":",
    ] {
        assert!(stdout.contains(needle), "stdout missing {needle}: {stdout}");
    }

    // Axiom audit soundness under `--lazy-proofs`:
    // Demoted verified theorems MUST NOT be flagged as axioms, AND axioms used ONLY inside
    // stripped theorem proof bodies (like `sorryAx`) MUST still be detected!
    let ax_mod = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["AxP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let e_sorry_ty = b.ctor(7, &[n_x, sort_prop, bvar0], &[0; 9]); // (p : Prop) -> p
        let n_sorry = b.name(&["sorryAx"]);
        let e_sorry = b.ctor(4, &[n_sorry, 1], &[0; 8]);

        let a_p = b.axiom_entry(&["AxP"], sort_prop, false);
        let a_sorry = b.axiom_entry(&["sorryAx"], e_sorry_ty, false);
        let clean_proof = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);
        let t_clean = b.theorem_entry(&["AxMod", "clean_thm"], e_imp, clean_proof);
        let sorry_proof = b.ctor(5, &[e_sorry, e_p], &[0; 8]); // sorryAx AxP
        let t_sorry = b.theorem_entry(&["AxMod", "sorry_thm"], e_p, sorry_proof);
        b.finish(&[], &[a_p, a_sorry, t_clean, t_sorry])
    };
    write_mod(lib, "AxMod", &ax_mod);

    // 1. `--check-axioms-of AxMod.clean_thm --allowed-axioms AxP`: MUST ACCEPT (exit 0)
    //    and report ONLY `["AxP"]` (NOT `AxMod.clean_thm`!).
    let clean_ax = Command::new(BIN)
        .args([
            "--olean",
            "AxMod",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--check-axioms-of",
            "AxMod.clean_thm",
            "--allowed-axioms",
            "AxP",
            "--json",
        ])
        .output()
        .expect("run clean axiom audit");
    assert_eq!(
        clean_ax.status.code(),
        Some(0),
        "clean_thm must pass axiom audit; stdout={} stderr={}",
        String::from_utf8_lossy(&clean_ax.stdout),
        String::from_utf8_lossy(&clean_ax.stderr),
    );
    let clean_stdout = String::from_utf8_lossy(&clean_ax.stdout);
    assert!(
        clean_stdout.contains("\"used_axioms\": [\"AxP\"]"),
        "clean_stdout={clean_stdout}"
    );

    // 2. `--check-axioms-of AxMod.sorry_thm --allowed-axioms AxP`: MUST REJECT (exit 1)
    //    because `sorryAx` was used inside `sorry_thm`'s proof body before stripping!
    let sorry_ax = Command::new(BIN)
        .args([
            "--olean",
            "AxMod",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--check-axioms-of",
            "AxMod.sorry_thm",
            "--allowed-axioms",
            "AxP",
            "--json",
        ])
        .output()
        .expect("run sorry axiom audit");
    assert_eq!(
        sorry_ax.status.code(),
        Some(1),
        "sorry_thm must fail axiom audit even after proof stripping; stdout={} stderr={}",
        String::from_utf8_lossy(&sorry_ax.stdout),
        String::from_utf8_lossy(&sorry_ax.stderr),
    );
    let sorry_stdout = String::from_utf8_lossy(&sorry_ax.stdout);
    assert!(
        sorry_stdout.contains("\"disallowed_axioms\": [\"sorryAx\"]"),
        "sorry_stdout={sorry_stdout}"
    );

    // 3. Whole-closure `--allowed-axioms AxP`: MUST REJECT `sorryAx` and NOT list verified theorems.
    let whole_ax = Command::new(BIN)
        .args([
            "--olean",
            "AxMod",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--allowed-axioms",
            "AxP",
            "--json",
        ])
        .output()
        .expect("run whole-closure axiom audit");
    assert_eq!(whole_ax.status.code(), Some(1));
    let whole_stdout = String::from_utf8_lossy(&whole_ax.stdout);
    assert!(
        whole_stdout.contains("\"disallowed_axioms\": [\"sorryAx\"]"),
        "whole_stdout={whole_stdout}"
    );
    assert!(
        !whole_stdout.contains("clean_thm") && !whole_stdout.contains("sorry_thm"),
        "demoted theorems must never be reported as axioms: {whole_stdout}"
    );

    // 4. Incompatible CLI flags return exit code 2.
    for bad_args in [
        vec!["--olean", "L0", "--lazy-proofs", "--public-only"],
        vec!["--olean", "L0", "--wave-budget-mib", "16"],
        vec!["--olean", "L0", "--lazy-proofs", "--wave-budget-mib", "0"],
    ] {
        let out = Command::new(BIN)
            .args(&bad_args)
            .output()
            .expect("run invalid cli args");
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {bad_args:?}, got {:?}",
            out.status.code()
        );
    }
}

#[test]
fn two_phase_streaming_preserves_durable_session_cache_across_waves() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idP");
    let n_d0 = arena.intern_name_str(NameId::ANONYMOUS, "d0");
    let n_t0 = arena.intern_name_str(NameId::ANONYMOUS, "t0");
    let n_d1 = arena.intern_name_str(NameId::ANONYMOUS, "d1");
    let n_t1 = arena.intern_name_str(NameId::ANONYMOUS, "t1");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

    let e_p = arena.intern_const(n_p, &[]);
    let e_id = arena.intern_const(n_id, &[]);
    let e_prop_to_prop = arena.intern_forall(n_x, prop, prop, BinderInfo::Default);
    let e_id_val = arena.intern_lam(n_x, prop, b0, BinderInfo::Default);
    // Durable closed reducible term `idP P` (lives strictly below `proof_ckpt`).
    let e_durable_id_p = arena.intern_app(e_id, e_p);
    let e_id_p_to_p = arena.intern_forall(n_x, e_durable_id_p, e_p, BinderInfo::Default);
    let e_id_fn = arena.intern_lam(n_x, e_durable_id_p, b0, BinderInfo::Default);
    let e_p_to_p = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);

    // Wave 0 durable decls: `P`, `idP`, `d0 : idP P -> P := fun x => x`, and stub `t0 : P -> P`.
    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_id,
        level_params: Box::default(),
        ty: e_prop_to_prop,
        val: e_id_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_id].into(),
    });
    arena.push_decl(Decl::Definition {
        name: n_d0,
        level_params: Box::default(),
        ty: e_id_p_to_p,
        val: e_id_fn,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_d0].into(),
    });
    let stub_t0 = Decl::Axiom {
        name: n_t0,
        level_params: Box::default(),
        ty: e_p_to_p,
        is_unsafe: false,
    };
    let t0_slot = arena.push_decl(stub_t0.clone()).0 as usize;
    let t0_stub_meta = arena.decl_meta[t0_slot];

    let proof_ckpt = arena.checkpoint();
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 4096,
    });

    // Phase A2 (Wave 0 durable): populates MonotonicSessionCache with durable `idP P` and calls
    // `mark_base_cutoff(durable_end)`.
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));
    assert!(
        session.stats().cache_stats.inserts > 0,
        "durable wave 0 must populate MonotonicSessionCache"
    );

    // Phase B & C (Wave 0 leaf theorem): allocates ephemeral proof exprs above `proof_ckpt`,
    // verifies `t0`, then calls `retain_below(durable_end)` and rolls back `proof_ckpt`.
    let e_ephem_nested = arena.intern_app(e_id, e_durable_id_p);
    assert!(e_ephem_nested.0 as usize >= proof_ckpt.exprs_len);
    let inner_lam = arena.intern_lam(n_y, e_ephem_nested, b0, BinderInfo::Default);
    let inner_app = arena.intern_app(inner_lam, b0);
    let proof_t0 = arena.intern_lam(n_x, e_p, inner_app, BinderInfo::Default);
    arena.decls[t0_slot] = Decl::Theorem {
        name: n_t0,
        level_params: Box::default(),
        ty: e_p_to_p,
        val: proof_t0,
        all: vec![n_t0].into(),
    };
    assert!(matches!(
        session.verify_wave_theorems(&arena, 0, &[t0_slot]),
        KernelOutcome::Accepted
    ));
    // Phase D: demote `t0` and reclaim all ephemeral theorem proof expressions.
    arena.decls[t0_slot] = stub_t0;
    arena.decl_meta[t0_slot] = t0_stub_meta;
    arena.rollback(proof_ckpt);

    let hits_after_wave0 = session.stats().cache_stats.hits;

    // Wave 1: durable def `d1` and theorem `t1` reuse Wave 0's durable term `idP P` AFTER Wave 0's
    // leaf theorem proofs were reclaimed — must hit preserved durable entries in MonotonicSessionCache!
    let wave1_start = arena.num_decls();
    arena.push_decl(Decl::Definition {
        name: n_d1,
        level_params: Box::default(),
        ty: e_id_p_to_p,
        val: e_id_fn,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_d1].into(),
    });
    let stub_t1 = Decl::Axiom {
        name: n_t1,
        level_params: Box::default(),
        ty: e_id_p_to_p,
        is_unsafe: false,
    };
    let t1_slot = arena.push_decl(stub_t1.clone()).0 as usize;
    let t1_stub_meta = arena.decl_meta[t1_slot];

    let proof_ckpt_w1 = arena.checkpoint();
    assert!(matches!(
        session.verify_wave_durable(&arena, wave1_start),
        KernelOutcome::Accepted
    ));
    let hits_after_wave1_durable = session.stats().cache_stats.hits;
    assert!(
        hits_after_wave1_durable > hits_after_wave0,
        "durable Wave 0 definitions must still hit MonotonicSessionCache in Wave 1 after Wave 0 theorem reclamation (wave0_hits={hits_after_wave0}, wave1_durable_hits={hits_after_wave1_durable})"
    );

    // Materialize Wave 1 theorem proof reusing durable `idP P`, verify, and reclaim.
    let e_w1_ephem = arena.intern_lam(n_y, e_durable_id_p, b0, BinderInfo::Default);
    let e_w1_app = arena.intern_app(e_w1_ephem, b0);
    let proof_t1 = arena.intern_lam(n_x, e_durable_id_p, e_w1_app, BinderInfo::Default);
    arena.decls[t1_slot] = Decl::Theorem {
        name: n_t1,
        level_params: Box::default(),
        ty: e_id_p_to_p,
        val: proof_t1,
        all: vec![n_t1].into(),
    };
    assert!(matches!(
        session.verify_wave_theorems(&arena, wave1_start, &[t1_slot]),
        KernelOutcome::Accepted
    ));
    let hits_after_wave1_thms = session.stats().cache_stats.hits;
    assert!(
        hits_after_wave1_thms > hits_after_wave1_durable,
        "Wave 1 theorem proofs must also hit preserved Wave 0 durable cache entries (durable={hits_after_wave1_durable}, after_thms={hits_after_wave1_thms})"
    );
    arena.decls[t1_slot] = stub_t1;
    arena.decl_meta[t1_slot] = t1_stub_meta;
    arena.rollback(proof_ckpt_w1);
    assert_eq!(session.waves_verified(), 2);
}

#[test]
fn two_phase_streaming_rollback_expr_id_reuse_isolates_session_cache() {
    // Two-phase counterpart to `streaming_session_rollback_expr_id_reuse_isolates_session_cache`:
    // proves that `verify_wave_durable` + `verify_wave_theorems` preserves durable entries while
    // purging 100% of ephemeral theorem-proof entries (`valid_from >= durable_end`), leaving ZERO
    // stale entries when Wave 1 reuses the exact same `ExprId` slot for a distinct expression.
    let setup_wave0_two_phase_and_rollback = || {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
        let n_id = arena.intern_name_str(NameId::ANONYMOUS, "idP");
        let n_d0 = arena.intern_name_str(NameId::ANONYMOUS, "d0");
        let n_t0 = arena.intern_name_str(NameId::ANONYMOUS, "t0");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");

        let e_p = arena.intern_const(n_p, &[]);
        let e_q = arena.intern_const(n_q, &[]);
        let e_id = arena.intern_const(n_id, &[]);
        let e_prop_to_prop = arena.intern_forall(n_x, prop, prop, BinderInfo::Default);
        let e_id_val = arena.intern_lam(n_x, prop, b0, BinderInfo::Default);
        let e_p_to_p = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);
        let e_p_id_fn = arena.intern_lam(n_x, e_p, b0, BinderInfo::Default);

        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_q,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Definition {
            name: n_id,
            level_params: Box::default(),
            ty: e_prop_to_prop,
            val: e_id_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_id].into(),
        });
        arena.push_decl(Decl::Definition {
            name: n_d0,
            level_params: Box::default(),
            ty: e_p_to_p,
            val: e_p_id_fn,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![n_d0].into(),
        });
        let stub_t0 = Decl::Axiom {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p_to_p,
            is_unsafe: false,
        };
        let t0_slot = arena.push_decl(stub_t0.clone()).0 as usize;
        let t0_stub_meta = arena.decl_meta[t0_slot];

        let proof_ckpt = arena.checkpoint();
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
        });

        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));

        // Ephemeral closed term `idP P` allocated strictly at `ExprId(proof_ckpt.exprs_len)`.
        let e_ephem_id_p = arena.intern_app(e_id, e_p);
        assert_eq!(e_ephem_id_p.0 as usize, proof_ckpt.exprs_len);
        let inner_lam = arena.intern_lam(n_y, e_ephem_id_p, b0, BinderInfo::Default);
        let inner_app = arena.intern_app(inner_lam, b0);
        let proof_t0 = arena.intern_lam(n_x, e_p, inner_app, BinderInfo::Default);
        arena.decls[t0_slot] = Decl::Theorem {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p_to_p,
            val: proof_t0,
            all: vec![n_t0].into(),
        };

        assert!(matches!(
            session.verify_wave_theorems(&arena, 0, &[t0_slot]),
            KernelOutcome::Accepted
        ));
        assert!(
            session.stats().cache_stats.evictions > 0,
            "verify_wave_theorems must evict ephemeral proof entries via retain_below"
        );

        // Phase D: demote `t0` and roll back `proof_ckpt`.
        arena.decls[t0_slot] = stub_t0;
        arena.decl_meta[t0_slot] = t0_stub_meta;
        arena.rollback(proof_ckpt);
        assert_eq!(arena.num_exprs(), proof_ckpt.exprs_len);

        (arena, session, e_ephem_id_p, e_p, e_q, e_id, b0, n_x)
    };

    // Subcase A (valid Wave 1 reusing exact same `ExprId` for `idP Q` -> `Q`): MUST ACCEPT.
    {
        let (mut arena, mut session, old_ephem_id, _e_p, e_q, e_id, b0, n_x) =
            setup_wave0_two_phase_and_rollback();
        let wave1_start = arena.num_decls();
        let reused_id_q = arena.intern_app(e_id, e_q);
        assert_eq!(
            reused_id_q, old_ephem_id,
            "Wave 1 must reuse exact rolled-back ExprId slot"
        );
        let ty_q = arena.intern_forall(n_x, reused_id_q, e_q, BinderInfo::Default);
        let n_t1_ok = arena.intern_name_str(NameId::ANONYMOUS, "t1_ok");
        let stub_t1 = Decl::Axiom {
            name: n_t1_ok,
            level_params: Box::default(),
            ty: ty_q,
            is_unsafe: false,
        };
        let t1_slot = arena.push_decl(stub_t1).0 as usize;
        assert!(matches!(
            session.verify_wave_durable(&arena, wave1_start),
            KernelOutcome::Accepted
        ));
        let val_q = arena.intern_lam(n_x, reused_id_q, b0, BinderInfo::Default);
        arena.decls[t1_slot] = Decl::Theorem {
            name: n_t1_ok,
            level_params: Box::default(),
            ty: ty_q,
            val: val_q,
            all: vec![n_t1_ok].into(),
        };
        assert!(matches!(
            session.verify_wave_theorems(&arena, wave1_start, &[t1_slot]),
            KernelOutcome::Accepted
        ));
    }

    // Subcase B (unsound Wave 1 reusing exact same `ExprId` for `idP Q` claiming `P`): MUST REJECT.
    {
        let (mut arena, mut session, old_ephem_id, e_p, e_q, e_id, b0, n_x) =
            setup_wave0_two_phase_and_rollback();
        let wave1_start = arena.num_decls();
        let reused_id_q = arena.intern_app(e_id, e_q);
        assert_eq!(reused_id_q, old_ephem_id);
        let ty_bogus = arena.intern_forall(n_x, reused_id_q, e_p, BinderInfo::Default);
        let n_t1_bad = arena.intern_name_str(NameId::ANONYMOUS, "t1_bad");
        let stub_t1 = Decl::Axiom {
            name: n_t1_bad,
            level_params: Box::default(),
            ty: ty_bogus,
            is_unsafe: false,
        };
        let t1_slot = arena.push_decl(stub_t1).0 as usize;
        assert!(matches!(
            session.verify_wave_durable(&arena, wave1_start),
            KernelOutcome::Accepted
        ));
        let val_bogus = arena.intern_lam(n_x, reused_id_q, b0, BinderInfo::Default);
        arena.decls[t1_slot] = Decl::Theorem {
            name: n_t1_bad,
            level_params: Box::default(),
            ty: ty_bogus,
            val: val_bogus,
            all: vec![n_t1_bad].into(),
        };
        let out = session.verify_wave_theorems(&arena, wave1_start, &[t1_slot]);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "two-phase rollback MUST NOT allow stale `idP P = P` cache hit on reused ExprId `idP Q`; got {out:?}"
        );
    }
}

#[test]
fn two_phase_streaming_rejects_cyclic_theorems_and_non_prop_theorem() {
    // 1. Self-referential theorem `thm_self : P := thm_self` must be rejected with CYCLIC_DECL.
    {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_self = arena.intern_name_str(NameId::ANONYMOUS, "thm_self");
        let e_p = arena.intern_const(n_p, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let slot = arena
            .push_decl(Decl::Axiom {
                name: n_self,
                level_params: Box::default(),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
        });
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        let e_self = arena.intern_const(n_self, &[]);
        arena.decls[slot] = Decl::Theorem {
            name: n_self,
            level_params: Box::default(),
            ty: e_p,
            val: e_self,
            all: vec![n_self].into(),
        };
        let out = session.verify_wave_theorems(&arena, 0, &[slot]);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_DECL"),
            "self-referential theorem must be rejected with CYCLIC_DECL, got {out:?}"
        );
    }

    // 2. Mutual cycle `thm_a := thm_b; thm_b := thm_a` must be rejected with CYCLIC_DECL.
    {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_a = arena.intern_name_str(NameId::ANONYMOUS, "thm_a");
        let n_b = arena.intern_name_str(NameId::ANONYMOUS, "thm_b");
        let e_p = arena.intern_const(n_p, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let slot_a = arena
            .push_decl(Decl::Axiom {
                name: n_a,
                level_params: Box::default(),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        let slot_b = arena
            .push_decl(Decl::Axiom {
                name: n_b,
                level_params: Box::default(),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
        });
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        let e_a = arena.intern_const(n_a, &[]);
        let e_b = arena.intern_const(n_b, &[]);
        arena.decls[slot_a] = Decl::Theorem {
            name: n_a,
            level_params: Box::default(),
            ty: e_p,
            val: e_b,
            all: vec![n_a].into(),
        };
        arena.decls[slot_b] = Decl::Theorem {
            name: n_b,
            level_params: Box::default(),
            ty: e_p,
            val: e_a,
            all: vec![n_b].into(),
        };
        let out = session.verify_wave_theorems(&arena, 0, &[slot_a, slot_b]);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_DECL"),
            "mutually cyclic theorems must be rejected with CYCLIC_DECL, got {out:?}"
        );
    }

    // 3. Non-Prop theorem `bad_type_thm : Type 0 := T` (valid as Axiom stub in Phase A2, invalid
    //    theorem in Phase C because `Type 0` is `Sort 1`, not `Prop`) MUST be rejected!
    {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let n_bad = arena.intern_name_str(NameId::ANONYMOUS, "bad_type_thm");
        let e_t = arena.intern_const(n_t, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let slot = arena
            .push_decl(Decl::Axiom {
                name: n_bad,
                level_params: Box::default(),
                ty: type0,
                is_unsafe: false,
            })
            .0 as usize;
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
        });
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        arena.decls[slot] = Decl::Theorem {
            name: n_bad,
            level_params: Box::default(),
            ty: type0,
            val: e_t,
            all: vec![n_bad].into(),
        };
        let out = session.verify_wave_theorems(&arena, 0, &[slot]);
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "non-Prop theorem must be rejected in verify_wave_theorems, got {out:?}"
        );
    }

    // 4. End-to-end multi-wave `load_closure_lazy_with_two_phase_hooks` verifies all waves cleanly.
    let dir = TempDir::new("two-phase-e2e");
    let lib = dir.path();
    write_mod(
        lib,
        "TP0",
        &OleanBuilder::build_chain_module(&[], Some("BaseP"), "BaseP", "TP0", 3, 6),
    );
    write_mod(
        lib,
        "TP1",
        &OleanBuilder::build_chain_module(&["TP0"], None, "BaseP", "TP1", 3, 6),
    );
    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1,
        include_private: true,
    };
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let mut durable_waves = 0usize;
    let mut theorem_waves = 0usize;
    let (arena, summary) = load_closure_lazy_with_two_phase_hooks(
        &search,
        &["TP1"],
        &opts,
        2,
        |a, stage| match stage {
            LazyWaveStage::Durable(dctx) => {
                durable_waves += 1;
                let out = session.verify_wave_durable(a, dctx.wave_decl_start);
                assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
                Ok(())
            }
            LazyWaveStage::Theorems(tctx) => {
                theorem_waves += 1;
                let out = session.verify_wave_theorems(
                    a,
                    tctx.wave_decl_start,
                    tctx.materialized_theorem_slots,
                );
                assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
                Ok(())
            }
        },
    )
    .expect("two-phase lazy load must succeed");
    assert_eq!(summary.waves, 2);
    assert_eq!(durable_waves, 2);
    assert_eq!(theorem_waves, 2);
    assert_eq!(session.waves_verified(), 2);
    assert_eq!(summary.theorems_verified_and_stripped, 6);
    assert!(summary.total_exprs_reclaimed > 0);
    assert!(arena.decls.iter().all(|d| !matches!(d, Decl::Theorem { .. })));
}

#[test]
fn duplicate_theorem_distinct_proof_body_rejected_order_independently_same_and_cross_wave() {
    // Regression test for duplicate `Decl::Theorem` with identical signature `(name, level_params, ty)`
    // across modules where one carries a valid proof body and the other carries an ill-typed proof
    // body. MUST reject regardless of ordering (`good -> bad` OR `bad -> good`) and regardless of
    // whether both modules fall into the SAME wave or DIFFERENT waves (both two-phase and
    // single-phase streaming APIs, plus end-to-end `--lazy-proofs` CLI).
    let build_base = || {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["BaseP"], sort_prop, false);
        b.finish(&[], &[ax_p])
    };
    let build_good_dup = |imports: &[&str], pad_over_1mib: bool| {
        let mut b = OleanBuilder::new();
        if pad_over_1mib {
            let _ = b.string(&"p".repeat(1_100_000));
        }
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let good_val = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, good_val);
        b.finish(imports, &[thm])
    };
    let build_bad_dup = |imports: &[&str], pad_over_1mib: bool| {
        let mut b = OleanBuilder::new();
        if pad_over_1mib {
            let _ = b.string(&"p".repeat(1_100_000));
        }
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        // Ill-typed proof body: `fun (x : BaseP) => Sort 0` (`Sort 0 : Type 0 != BaseP`).
        let bad_val = b.ctor(6, &[n_x, e_p, sort_prop], &[0; 9]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, bad_val);
        b.finish(imports, &[thm])
    };

    for (order_label, bad_first) in [("good_then_bad", false), ("bad_then_good", true)] {
        for (wave_label, wave_budget_bytes, wave_budget_mib_arg, pad_first) in [
            ("same_wave", 64 * 1024 * 1024u64, "32", false),
            ("cross_wave", 1u64, "1", true),
        ] {
            let dir = TempDir::new(&format!("dup-thm-{order_label}-{wave_label}"));
            let lib = dir.path();
            write_mod(lib, "Base", &build_base());
            if bad_first {
                write_mod(lib, "ModFirst", &build_bad_dup(&["Base"], pad_first));
                write_mod(lib, "ModSecond", &build_good_dup(&["ModFirst"], false));
            } else {
                write_mod(lib, "ModFirst", &build_good_dup(&["Base"], pad_first));
                write_mod(lib, "ModSecond", &build_bad_dup(&["ModFirst"], false));
            }
            let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
            let opts = LazyLoadOptions {
                base: LoadOptions::default(),
                wave_budget_bytes,
                include_private: true,
            };

            // 1. Two-phase streaming API MUST reject.
            let mut two_phase_session = StreamingOleanSession::new(CheckConfig {
                num_threads: 2,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            });
            let mut captured_two_phase: Option<KernelOutcome> = None;
            let res_two_phase = load_closure_lazy_with_two_phase_hooks(
                &search,
                &["ModSecond"],
                &opts,
                2,
                |a, stage| match stage {
                    LazyWaveStage::Durable(dctx) => {
                        let out = two_phase_session.verify_wave_durable(a, dctx.wave_decl_start);
                        if !matches!(out, KernelOutcome::Accepted) {
                            captured_two_phase = Some(out);
                            return Err(KernelError::new("WAVE_REJECTED", "durable rejected"));
                        }
                        Ok(())
                    }
                    LazyWaveStage::Theorems(tctx) => {
                        let out = two_phase_session.verify_wave_theorems_with_extras(
                            a,
                            tctx.wave_decl_start,
                            tctx.materialized_theorem_slots,
                            tctx.extra_theorems,
                        );
                        if !matches!(out, KernelOutcome::Accepted) {
                            captured_two_phase = Some(out);
                            return Err(KernelError::new("WAVE_REJECTED", "theorem rejected"));
                        }
                        Ok(())
                    }
                },
            );
            assert!(
                res_two_phase.is_err(),
                "two-phase ({order_label}, {wave_label}) must reject ill-typed duplicate theorem"
            );
            assert!(
                matches!(captured_two_phase, Some(KernelOutcome::Rejected(_))),
                "two-phase ({order_label}, {wave_label}) expected Rejected, got {captured_two_phase:?}"
            );

            // 2. Single-phase streaming API MUST reject.
            let mut single_session = StreamingOleanSession::new(CheckConfig {
                num_threads: 2,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            });
            let mut captured_single: Option<KernelOutcome> = None;
            let res_single = load_closure_lazy_with_hook(
                &search,
                &["ModSecond"],
                &opts,
                2,
                |a, ctx| {
                    let out = single_session.verify_wave_with_extras(
                        a,
                        ctx.wave_decl_start,
                        ctx.materialized_theorem_slots,
                        ctx.extra_theorems,
                    );
                    if !matches!(out, KernelOutcome::Accepted) {
                        captured_single = Some(out);
                        return Err(KernelError::new("WAVE_REJECTED", "wave rejected"));
                    }
                    Ok(())
                },
            );
            assert!(
                res_single.is_err(),
                "single-phase ({order_label}, {wave_label}) must reject ill-typed duplicate theorem"
            );
            assert!(
                matches!(captured_single, Some(KernelOutcome::Rejected(_))),
                "single-phase ({order_label}, {wave_label}) expected Rejected, got {captured_single:?}"
            );

            // 3. End-to-end CLI `--lazy-proofs` MUST exit 1 (REJECTED).
            let cli_out = Command::new(BIN)
                .args([
                    "--olean",
                    "ModSecond",
                    "--lean-path",
                    lib.to_str().unwrap(),
                    "--lazy-proofs",
                    "--wave-budget-mib",
                    wave_budget_mib_arg,
                    "--threads",
                    "2",
                    "--json",
                ])
                .output()
                .expect("run fast-lean-kernel");
            assert_eq!(
                cli_out.status.code(),
                Some(1),
                "CLI ({order_label}, {wave_label}) must exit 1; stdout={} stderr={}",
                String::from_utf8_lossy(&cli_out.stdout),
                String::from_utf8_lossy(&cli_out.stderr),
            );
        }
    }
}

#[test]
fn duplicate_theorem_reexport_axiom_audit_catches_cross_wave_disallowed_axiom() {
    // `ModFirst` proves `DupThm : BaseP -> BaseP` axiom-free (`fun x => x`).
    // `ModSecond` (later wave or same wave) re-exports `DupThm : BaseP -> BaseP` with a VALID
    // proof body referencing `EvilAx : BaseP -> BaseP`.
    // `--lazy-proofs --allowed-axioms BaseP --check-axioms-of DupThm` MUST catch `EvilAx`!
    let dir = TempDir::new("dup-thm-evil-axiom");
    let lib = dir.path();

    let base_bytes = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["BaseP"], sort_prop, false);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let ax_evil = b.axiom_entry(&["EvilAx"], e_imp, false);
        b.finish(&[], &[ax_p, ax_evil])
    };
    let clean_mod_bytes = {
        let mut b = OleanBuilder::new();
        // Pad ModClean above 1 MiB so CLI `--wave-budget-mib 1` forces ModClean and
        // ModEvilReexport into genuinely separate waves!
        let _ = b.string(&"p".repeat(1_100_000));
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let clean_val = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, clean_val);
        b.finish(&["Base"], &[thm])
    };
    let evil_reexport_bytes = {
        let mut b = OleanBuilder::new();
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let n_evil = b.name(&["EvilAx"]);
        let e_evil = b.ctor(4, &[n_evil, 1], &[0; 8]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, e_evil);
        b.finish(&["ModClean"], &[thm])
    };
    write_mod(lib, "Base", &base_bytes);
    write_mod(lib, "ModClean", &clean_mod_bytes);
    write_mod(lib, "ModEvilReexport", &evil_reexport_bytes);

    // Also test cross-wave with a tiny budget (1 byte via API) AND CLI (`--wave-budget-mib 1`).
    // To force `ModClean` and `ModEvilReexport` into separate waves even at 1 MiB CLI budget,
    // verify BOTH CLI (same-wave) AND add a >1 MiB padding check? Better: test CLI at 1 MiB
    // AND test cross-wave (`wave_budget_bytes = 1`) directly by verifying `extra_theorems` is
    // non-empty in Wave 2!
    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let cross_opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1,
        include_private: true,
    };
    let mut saw_cross_wave_extra = false;
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let (_, sum) = load_closure_lazy_with_two_phase_hooks(
        &search,
        &["ModEvilReexport"],
        &cross_opts,
        2,
        |a, stage| match stage {
            LazyWaveStage::Durable(dctx) => {
                assert!(matches!(
                    session.verify_wave_durable(a, dctx.wave_decl_start),
                    KernelOutcome::Accepted
                ));
                Ok(())
            }
            LazyWaveStage::Theorems(tctx) => {
                if !tctx.extra_theorems.is_empty() {
                    saw_cross_wave_extra = true;
                }
                assert!(matches!(
                    session.verify_wave_theorems_with_extras(
                        a,
                        tctx.wave_decl_start,
                        tctx.materialized_theorem_slots,
                        tctx.extra_theorems,
                    ),
                    KernelOutcome::Accepted
                ));
                Ok(())
            }
        },
    )
    .expect("valid re-exported theorem using EvilAx must typecheck");
    assert_eq!(sum.waves, 3, "must run across 3 distinct waves");
    assert!(
        saw_cross_wave_extra,
        "Wave 2 must surface cross-wave duplicate theorem via ctx.extra_theorems"
    );

    // CLI `--allowed-axioms BaseP --check-axioms-of DupThm` MUST reject `EvilAx`!
    let out_reject = Command::new(BIN)
        .args([
            "--olean",
            "ModEvilReexport",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--wave-budget-mib",
            "1",
            "--threads",
            "2",
            "--allowed-axioms",
            "BaseP",
            "--check-axioms-of",
            "DupThm",
            "--json",
        ])
        .output()
        .expect("run fast-lean-kernel disallowed axiom check");
    assert_eq!(
        out_reject.status.code(),
        Some(1),
        "disallowed axiom in duplicate theorem proof must exit 1; stdout={} stderr={}",
        String::from_utf8_lossy(&out_reject.stdout),
        String::from_utf8_lossy(&out_reject.stderr),
    );
    let stdout_rej = String::from_utf8_lossy(&out_reject.stdout);
    assert!(
        stdout_rej.contains("\"DISALLOWED_AXIOM\"") || stdout_rej.contains("\"disallowed_axioms\": [\"EvilAx\"]"),
        "expected EvilAx disallowed in JSON, got {stdout_rej}"
    );
    assert!(
        stdout_rej.contains("\"EvilAx\""),
        "expected EvilAx in used/disallowed axioms, got {stdout_rej}"
    );

    // Permitting `EvilAx` alongside `BaseP` MUST accept!
    let out_ok = Command::new(BIN)
        .args([
            "--olean",
            "ModEvilReexport",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--wave-budget-mib",
            "1",
            "--threads",
            "2",
            "--allowed-axioms",
            "BaseP,EvilAx",
            "--check-axioms-of",
            "DupThm",
            "--json",
        ])
        .output()
        .expect("run fast-lean-kernel allowed axiom check");
    assert_eq!(
        out_ok.status.code(),
        Some(0),
        "expected exit 0 when EvilAx is allowed; stdout={} stderr={}",
        String::from_utf8_lossy(&out_ok.stdout),
        String::from_utf8_lossy(&out_ok.stderr),
    );
    let stdout_ok = String::from_utf8_lossy(&out_ok.stdout);
    assert!(
        stdout_ok.contains("\"waves\": 3") || stdout_ok.contains("\"waves\": 2"),
        "expected multi-wave CLI execution (> 1 wave), got {stdout_ok}"
    );
    assert!(
        stdout_ok.contains("\"used_axioms\": [\"BaseP\", \"EvilAx\"]"),
        "expected EvilAx recorded in used_axioms across wave boundary, got {stdout_ok}"
    );
}

#[test]
fn cross_wave_axiom_upgrade_and_extra_theorem_cycles_through_stripped_proofs_rejected() {
    // Red-team cross-wave cycle regression tests proving `StreamingOleanSession` retains elided
    // proof-body dependency edges across Phase-D proof stripping so later waves cannot close
    // hidden dependency cycles through stripped earlier theorems:
    //   1. Direct 2-hop upgrade cycle:  W0 (`axiom A : P`, `theorem T : P := A` stripped) -> W1 (`theorem A : P := T`)
    //   2. Multi-hop def + stripped thm: W0 (`axiom A : P`, `theorem T : P := A`, `def D : P := T`) -> W1 (`theorem A : P := D`)
    //   3. Forward-slot-order cycle:    W0 (`theorem T : P := A` at slot 1, `axiom A : P` at slot 2) -> W1 (`theorem A : P := T`)
    //   4. Cross-wave extra_theorem cycle: W0 (`theorem T0 := BaseAx`, `theorem T1 := T0`) -> W1 (`theorem T0 := T1`)

    // Helper verifying that a 2-module closure (`W0` -> `W1`) is rejected with `CYCLIC_DECL`
    // across two-phase API, single-phase API, and CLI `--lazy-proofs --wave-budget-mib 1`.
    let assert_cross_wave_cycle_rejected = |label: &str, w0_bytes: &[u8], w1_bytes: &[u8]| {
        let dir = TempDir::new(&format!("cross-wave-cycle-{label}"));
        let lib = dir.path();
        write_mod(lib, "W0", w0_bytes);
        write_mod(lib, "W1", w1_bytes);
        let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 1, // Force W0 and W1 into distinct waves
            include_private: true,
        };

        // 1. Two-phase streaming API MUST reject with CYCLIC_DECL in Wave 1.
        let mut two_phase = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        let mut captured_tp: Option<KernelOutcome> = None;
        let res_tp = load_closure_lazy_with_two_phase_hooks(
            &search,
            &["W1"],
            &opts,
            2,
            |a, stage| match stage {
                LazyWaveStage::Durable(dctx) => {
                    let out = two_phase.verify_wave_durable(a, dctx.wave_decl_start);
                    if !matches!(out, KernelOutcome::Accepted) {
                        captured_tp = Some(out);
                        return Err(KernelError::new("WAVE_REJECTED", "durable rejected"));
                    }
                    Ok(())
                }
                LazyWaveStage::Theorems(tctx) => {
                    let out = two_phase.verify_wave_theorems_with_extras(
                        a,
                        tctx.wave_decl_start,
                        tctx.materialized_theorem_slots,
                        tctx.extra_theorems,
                    );
                    if !matches!(out, KernelOutcome::Accepted) {
                        captured_tp = Some(out);
                        return Err(KernelError::new("WAVE_REJECTED", "theorem rejected"));
                    }
                    Ok(())
                }
            },
        );
        assert!(res_tp.is_err(), "{label}: two-phase must reject cycle");
        assert!(
            matches!(captured_tp, Some(KernelOutcome::Rejected(ref e)) if e.code == "CYCLIC_DECL"),
            "{label}: two-phase expected CYCLIC_DECL, got {captured_tp:?}"
        );

        // 2. Single-phase streaming API MUST also reject with CYCLIC_DECL.
        let mut single = StreamingOleanSession::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        let mut captured_sp: Option<KernelOutcome> = None;
        let res_sp = load_closure_lazy_with_hook(&search, &["W1"], &opts, 2, |a, ctx| {
            let out = single.verify_wave_with_extras(
                a,
                ctx.wave_decl_start,
                ctx.materialized_theorem_slots,
                ctx.extra_theorems,
            );
            if !matches!(out, KernelOutcome::Accepted) {
                captured_sp = Some(out);
                return Err(KernelError::new("WAVE_REJECTED", "wave rejected"));
            }
            Ok(())
        });
        assert!(res_sp.is_err(), "{label}: single-phase must reject cycle");
        assert!(
            matches!(captured_sp, Some(KernelOutcome::Rejected(ref e)) if e.code == "CYCLIC_DECL"),
            "{label}: single-phase expected CYCLIC_DECL, got {captured_sp:?}"
        );

        // 3. End-to-end CLI `--lazy-proofs --wave-budget-mib 1` (W0 is padded > 1 MiB) MUST exit 1.
        let cli = Command::new(BIN)
            .args([
                "--olean",
                "W1",
                "--lean-path",
                lib.to_str().unwrap(),
                "--lazy-proofs",
                "--wave-budget-mib",
                "1",
                "--threads",
                "2",
                "--json",
            ])
            .output()
            .expect("run fast-lean-kernel");
        assert_eq!(
            cli.status.code(),
            Some(1),
            "{label}: CLI must exit 1 on cross-wave cycle; stdout={} stderr={}",
            String::from_utf8_lossy(&cli.stdout),
            String::from_utf8_lossy(&cli.stderr),
        );
        let stdout = String::from_utf8_lossy(&cli.stdout);
        assert!(
            stdout.contains("[CYCLIC_DECL]"),
            "{label}: CLI JSON must report [CYCLIC_DECL], got {stdout}"
        );
        assert!(
            stdout.contains("\"waves\": 2"),
            "{label}: CLI JSON must run across 2 distinct waves, got {stdout}"
        );
    };

    // Case 1: Direct 2-hop cross-wave upgrade cycle (`W0: A, T := A` -> `W1: A := T`).
    {
        let w0 = {
            let mut b = OleanBuilder::new();
            let _ = b.string(&"p".repeat(1_100_000));
            let sort_prop = b.ctor(3, &[1], &[0; 8]);
            let ax_p = b.axiom_entry(&["P"], sort_prop, false);
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let ax_a = b.axiom_entry(&["A"], e_p, false);
            let n_a = b.name(&["A"]);
            let e_a = b.ctor(4, &[n_a, 1], &[0; 8]);
            let thm_t = b.theorem_entry(&["T"], e_p, e_a);
            b.finish(&[], &[ax_p, ax_a, thm_t])
        };
        let w1 = {
            let mut b = OleanBuilder::new();
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_t = b.name(&["T"]);
            let e_t = b.ctor(4, &[n_t, 1], &[0; 8]);
            let thm_a = b.theorem_entry(&["A"], e_p, e_t);
            b.finish(&["W0"], &[thm_a])
        };
        assert_cross_wave_cycle_rejected("direct-2hop", &w0, &w1);
    }

    // Case 2: Multi-hop cycle through durable `Definition D := T` and stripped `Theorem T := A`.
    {
        let w0 = {
            let mut b = OleanBuilder::new();
            let _ = b.string(&"p".repeat(1_100_000));
            let sort_prop = b.ctor(3, &[1], &[0; 8]);
            let ax_p = b.axiom_entry(&["P"], sort_prop, false);
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let ax_a = b.axiom_entry(&["A"], e_p, false);
            let n_a = b.name(&["A"]);
            let e_a = b.ctor(4, &[n_a, 1], &[0; 8]);
            let thm_t = b.theorem_entry(&["T"], e_p, e_a);
            let n_t = b.name(&["T"]);
            let e_t = b.ctor(4, &[n_t, 1], &[0; 8]);
            let def_d = b.safe_abbrev_def_entry(&["D"], e_p, e_t);
            b.finish(&[], &[ax_p, ax_a, thm_t, def_d])
        };
        let w1 = {
            let mut b = OleanBuilder::new();
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_d = b.name(&["D"]);
            let e_d = b.ctor(4, &[n_d, 1], &[0; 8]);
            let thm_a = b.theorem_entry(&["A"], e_p, e_d);
            b.finish(&["W0"], &[thm_a])
        };
        assert_cross_wave_cycle_rejected("multihop-def", &w0, &w1);
    }

    // Case 3: Forward-slot-order cycle (`W0` declares `T := A` at slot 1 BEFORE `axiom A` at slot 2;
    // `W1` upgrades `A` at slot 2 to `A := T` at slot 1, dipping below `slot_A`!).
    {
        let w0 = {
            let mut b = OleanBuilder::new();
            let _ = b.string(&"p".repeat(1_100_000));
            let sort_prop = b.ctor(3, &[1], &[0; 8]);
            let ax_p = b.axiom_entry(&["P"], sort_prop, false);
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_a = b.name(&["A"]);
            let e_a = b.ctor(4, &[n_a, 1], &[0; 8]);
            let thm_t = b.theorem_entry(&["T"], e_p, e_a);
            let ax_a = b.axiom_entry(&["A"], e_p, false);
            b.finish(&[], &[ax_p, thm_t, ax_a])
        };
        let w1 = {
            let mut b = OleanBuilder::new();
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_t = b.name(&["T"]);
            let e_t = b.ctor(4, &[n_t, 1], &[0; 8]);
            let thm_a = b.theorem_entry(&["A"], e_p, e_t);
            b.finish(&["W0"], &[thm_a])
        };
        assert_cross_wave_cycle_rejected("forward-slot", &w0, &w1);
    }

    // Case 4: Cross-wave re-exported `extra_theorem` cycle through a stripped proof
    // (`W0: BaseAx, T0 := BaseAx, T1 := T0` -> `W1: T0 := T1`).
    {
        let w0 = {
            let mut b = OleanBuilder::new();
            let _ = b.string(&"p".repeat(1_100_000));
            let sort_prop = b.ctor(3, &[1], &[0; 8]);
            let ax_p = b.axiom_entry(&["P"], sort_prop, false);
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let ax_base = b.axiom_entry(&["BaseAx"], e_p, false);
            let n_base = b.name(&["BaseAx"]);
            let e_base = b.ctor(4, &[n_base, 1], &[0; 8]);
            let thm_t0 = b.theorem_entry(&["T0"], e_p, e_base);
            let n_t0 = b.name(&["T0"]);
            let e_t0 = b.ctor(4, &[n_t0, 1], &[0; 8]);
            let thm_t1 = b.theorem_entry(&["T1"], e_p, e_t0);
            b.finish(&[], &[ax_p, ax_base, thm_t0, thm_t1])
        };
        let w1 = {
            let mut b = OleanBuilder::new();
            let n_p = b.name(&["P"]);
            let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
            let n_t1 = b.name(&["T1"]);
            let e_t1 = b.ctor(4, &[n_t1, 1], &[0; 8]);
            let thm_t0_cyc = b.theorem_entry(&["T0"], e_p, e_t1);
            b.finish(&["W0"], &[thm_t0_cyc])
        };
        assert_cross_wave_cycle_rejected("extra-reexport", &w0, &w1);
    }
}

#[test]
fn lazy_decode_rejects_same_size_import_rewrite_after_discovery() {
    let mod_a = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["P"], sort_prop, false);
        b.finish(&[], &[ax_p])
    };
    let before = OleanBuilder::new().finish(&["A"], &[]);
    let after = OleanBuilder::new().finish(&["Z"], &[]);
    assert_eq!(before.len(), after.len());

    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force A in wave 0, B in wave 1
        include_private: true,
    };

    // Cover both inline single-worker (`threads = 1`) and parallel (`threads = 2`) decode paths.
    for threads in [1usize, 2] {
        let dir = TempDir::new(&format!("toctou-imports-hook-t{threads}"));
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &before);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_hook(&search, &["B"], &opts, threads, |_, wave| {
            if wave.wave_index == 0 {
                write_mod(dir.path(), "B", &after);
            }
            Ok(())
        })
        .expect_err("same-size import rewrite after discovery must be rejected");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }

    // Cover the two-phase streaming loader (`load_closure_lazy_with_two_phase_hooks`).
    {
        let dir = TempDir::new("toctou-imports-two-phase");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &before);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, stage| {
            if let LazyWaveStage::Durable(ctx) = stage {
                if ctx.wave_index == 0 {
                    write_mod(dir.path(), "B", &after);
                }
            }
            Ok(())
        })
        .expect_err("two-phase streaming loader must reject same-size import rewrite");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }
}

#[test]
fn lazy_decode_rejects_private_sidecar_drift_and_toolchain_rewrite_after_discovery() {
    let mod_a = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["P"], sort_prop, false);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let ax_h = b.axiom_entry(&["H"], e_p, false);
        b.finish(&[], &[ax_p, ax_h])
    };
    let mod_b_pub = {
        let mut b = OleanBuilder::with_base(0x50000);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let ax_t = b.axiom_entry(&["T"], e_p, false);
        b.finish(&["A"], &[ax_t])
    };
    let mod_b_priv = {
        let mut b = OleanBuilder::with_base(0x90000);
        let n_p = b.name(&["P"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_h = b.name(&["H"]);
        let e_h = b.ctor(4, &[n_h, 1], &[0; 8]);
        let thm_t = b.theorem_entry(&["T"], e_p, e_h);
        b.finish(&["A"], &[thm_t])
    };
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // force A in wave 0, B in wave 1
        include_private: true,
    };

    // Untampered control: valid `.olean` + `.olean.private` loads cleanly and loads private part.
    {
        let dir = TempDir::new("toctou-private-control");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &mod_b_pub);
        write_mod_ext(dir.path(), "B", "olean.private", &mod_b_priv);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let (_arena, summary) =
            load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, _| Ok(()))
                .expect("untampered public + private closure must succeed");
        assert_eq!(summary.private_files_loaded, 1);
    }

    // Disappearing `.olean.private` between discovery and wave 1 decode must fail closed
    // (never silently fall back to public-only decode!).
    {
        let dir = TempDir::new("toctou-private-removed");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &mod_b_pub);
        write_mod_ext(dir.path(), "B", "olean.private", &mod_b_priv);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, stage| {
            if let LazyWaveStage::Durable(ctx) = stage {
                if ctx.wave_index == 0 {
                    fs::remove_file(dir.path().join("B.olean.private")).unwrap();
                }
            }
            Ok(())
        })
        .expect_err("deleted .olean.private after discovery must not fall back silently");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }

    // Newly appearing `.olean.private` between discovery and wave 1 decode must also fail closed.
    {
        let dir = TempDir::new("toctou-private-added");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &mod_b_pub);
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_hook(&search, &["B"], &opts, 1, |_, wave| {
            if wave.wave_index == 0 {
                write_mod_ext(dir.path(), "B", "olean.private", &mod_b_priv);
            }
            Ok(())
        })
        .expect_err("newly appearing .olean.private after discovery must be rejected");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }

    // Same-size toolchain header rewrite between discovery and decode must be rejected.
    {
        let dir = TempDir::new("toctou-toolchain-rewrite");
        write_mod(dir.path(), "A", &mod_a);
        write_mod(dir.path(), "B", &mod_b_pub);
        let mut mutated = mod_b_pub.clone();
        assert_eq!(mutated[12], b'0');
        mutated[12] = b'1'; // "4.36.0" -> "4.36.1" (identical byte length & imports)
        let search = OleanSearchPath::new(vec![dir.path().to_path_buf()]);
        let err = load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, stage| {
            if let LazyWaveStage::Durable(ctx) = stage {
                if ctx.wave_index == 0 {
                    write_mod(dir.path(), "B", &mutated);
                }
            }
            Ok(())
        })
        .expect_err("same-size toolchain rewrite after discovery must be rejected");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }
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
    } else if mode == "stream" {
        let threads: usize = env::var("FLK_LAZY_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: wave_mb * 1024 * 1024,
            include_private: true,
        };
        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: threads,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        let (_arena, sum) = load_closure_lazy_with_two_phase_hooks(
            &search,
            &[module.as_str()],
            &opts,
            threads,
            |a, stage| match stage {
                LazyWaveStage::Durable(dctx) => {
                    let out = session.verify_wave_durable(a, dctx.wave_decl_start);
                    assert!(
                        matches!(out, KernelOutcome::Accepted),
                        "stream durable wave {} failed: {out:?}",
                        dctx.wave_index
                    );
                    Ok(())
                }
                LazyWaveStage::Theorems(tctx) => {
                    let out = session.verify_wave_theorems_with_extras(
                        a,
                        tctx.wave_decl_start,
                        tctx.materialized_theorem_slots,
                        tctx.extra_theorems,
                    );
                    assert!(
                        matches!(out, KernelOutcome::Accepted),
                        "stream theorem wave {} failed: {out:?}",
                        tctx.wave_index
                    );
                    Ok(())
                }
            },
        )
        .expect("stream lazy verify");
        let (rss_end, hwm_end) = read_rss_mib();
        let st = session.stats();
        println!(
            "MODE=stream MOD={} threads={} waves={} wave_mb={} modules={} decls={} thms_stripped={} retained_exprs={} peak_exprs={} reclaimed_exprs={} load_s={:.3} check_s={:.3} cache_hits={} rss_end_mib={:.1} hwm_end_mib={:.1}",
            module,
            threads,
            sum.waves,
            wave_mb,
            sum.modules,
            sum.total_decls,
            sum.theorems_verified_and_stripped,
            sum.retained_expr_nodes,
            sum.peak_expr_nodes,
            sum.total_exprs_reclaimed,
            sum.loading_time.as_secs_f64(),
            st.check_time.as_secs_f64(),
            st.cache_stats.hits,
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
            load_closure_lazy_with_hook(&search, &[module.as_str()], &opts, 8, |_a, _ctx| Ok(()))
                .expect("lazy closure load");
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

/// Build a valid base arena containing:
/// - `P : Prop`, `Q : Prop`
/// - safe inductive block `MyProp : Prop | MyProp.mk : MyProp` + `MyProp.rec`
/// - safe definition `MyDef : P -> P := fun x => x`
/// - valid theorem `GoodThm : P -> P := fun x => x`
/// - optionally (when `include_unsafe` is true): `unsafe axiom UAx : P` and
///   `unsafe inductive BadU : Prop | BadU.mk : BadU`.
struct Issue267BaseFixture {
    arena: GlobalArena,
    u_name: NameId,
    e_p: ExprId,
    e_q: ExprId,
    e_p_to_p: ExprId,
    e_q_to_q: ExprId,
    e_id_p: ExprId,
    e_id_q: ExprId,
    ind_ctor_name: NameId,
    e_ind_type: ExprId,
    e_ind_ctor: ExprId,
    def_name: NameId,
    thm_name: NameId,
    e_thm: ExprId,
    unsafe_ax_name: Option<NameId>,
    unsafe_ind_ctor_name: Option<NameId>,
}

fn build_issue267_base_fixture(include_unsafe: bool) -> Issue267BaseFixture {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let u_name = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(u_name));
    let sort_u = arena.intern_sort(lu);
    let b0 = arena.intern_bvar(0);
    let b2 = arena.intern_bvar(2);
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
    let e_p = arena.intern_const(n_p, &[]);
    let e_q = arena.intern_const(n_q, &[]);
    let e_p_to_p = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);
    let e_q_to_q = arena.intern_forall(n_x, e_q, e_q, BinderInfo::Default);
    let e_id_p = arena.intern_lam(n_x, e_p, b0, BinderInfo::Default);
    let e_id_q = arena.intern_lam(n_x, e_q, b0, BinderInfo::Default);

    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_q,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });

    // Safe inductive block: `inductive MyProp : Prop | mk : MyProp` + valid `MyProp.rec`.
    let ind_n = arena.intern_name_str(NameId::ANONYMOUS, "MyProp");
    let ctor_n = arena.intern_name_str(ind_n, "mk");
    let rec_n = arena.intern_name_str(ind_n, "rec");
    let e_ind = arena.intern_const(ind_n, &[]);
    let e_ctor = arena.intern_const(ctor_n, &[]);
    let rec_ty = {
        let mot_dom = arena.intern_forall(NameId::ANONYMOUS, e_ind, sort_u, BinderInfo::Default);
        let minor = arena.intern_app(b0, e_ctor);
        let ret = arena.intern_app(b2, b0);
        let t_pi = arena.intern_forall(NameId::ANONYMOUS, e_ind, ret, BinderInfo::Default);
        let s_pi = arena.intern_forall(NameId::ANONYMOUS, minor, t_pi, BinderInfo::Default);
        arena.intern_forall(NameId::ANONYMOUS, mot_dom, s_pi, BinderInfo::Default)
    };
    let rec_rhs = {
        let mot_dom = arena.intern_forall(NameId::ANONYMOUS, e_ind, sort_u, BinderInfo::Default);
        let minor = arena.intern_app(b0, e_ctor);
        let l_minor = arena.intern_lam(NameId::ANONYMOUS, minor, b0, BinderInfo::Default);
        arena.intern_lam(NameId::ANONYMOUS, mot_dom, l_minor, BinderInfo::Default)
    };
    arena.push_inductive_block(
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
            ty: e_ind,
            indep_ind: ind_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([u_name]),
            ty: rec_ty,
            all: Box::new([ind_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ctor_n,
                nfields: 0,
                rhs: rec_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );

    let def_name = arena.intern_name_str(NameId::ANONYMOUS, "MyDef");
    arena.push_decl(Decl::Definition {
        name: def_name,
        level_params: Box::new([]),
        ty: e_p_to_p,
        val: e_id_p,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([def_name]),
    });

    let thm_name = arena.intern_name_str(NameId::ANONYMOUS, "GoodThm");
    let e_thm = arena.intern_const(thm_name, &[]);
    arena.push_decl(Decl::Theorem {
        name: thm_name,
        level_params: Box::new([]),
        ty: e_p_to_p,
        val: e_id_p,
        all: Box::new([thm_name]),
    });

    let (unsafe_ax_name, unsafe_ind_ctor_name) = if include_unsafe {
        let uax = arena.intern_name_str(NameId::ANONYMOUS, "UAx");
        arena.push_decl(Decl::Axiom {
            name: uax,
            level_params: Box::new([]),
            ty: e_p_to_p,
            is_unsafe: true,
        });
        let uind = arena.intern_name_str(NameId::ANONYMOUS, "BadU");
        let uctor = arena.intern_name_str(uind, "mk");
        let e_uind = arena.intern_const(uind, &[]);
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: uind,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([uind]),
                ctors: Box::new([uctor]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: true,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: uctor,
                level_params: Box::new([]),
                ty: e_uind,
                indep_ind: uind,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: true,
            }],
            vec![],
        );
        (Some(uax), Some(uctor))
    } else {
        (None, None)
    };

    Issue267BaseFixture {
        arena,
        u_name,
        e_p,
        e_q,
        e_p_to_p,
        e_q_to_q,
        e_id_p,
        e_id_q,
        ind_ctor_name: ctor_n,
        e_ind_type: e_ind,
        e_ind_ctor: e_ctor,
        def_name,
        thm_name,
        e_thm,
        unsafe_ax_name,
        unsafe_ind_ctor_name,
    }
}

#[test]
fn issue267_extra_theorems_validation_and_cycle_defense_across_all_entrypoints() {
    let assert_rejected_all_4_entrypoints =
        |label: &str, policy: CheckPolicy, make_case: &dyn Fn() -> (GlobalArena, Decl)| {
            // 1. `verify_arena_extra_theorems` (both sequential and parallel/DAG paths via `check_arena_with_config`,
            //    plus `IncrementalCheckSession::new`).
            {
                let (mut a, extra) = make_case();
                a.extra_theorems.push(extra);
                for threads in [1usize, 2] {
                    let (out, _) = check_arena_with_config(
                        &a,
                        CheckConfig {
                            num_threads: threads,
                            policy,
                            cache_shard_limit: 4096,
                        },
                    );
                    assert!(
                        matches!(out, KernelOutcome::Rejected(_)),
                        "{label}: check_arena_with_config(t={threads}, {policy:?}) must reject, got {out:?}"
                    );
                }
                let (sess_res, _) = IncrementalCheckSession::new(
                    &a,
                    CheckConfig {
                        num_threads: 2,
                        policy,
                        cache_shard_limit: 4096,
                    },
                );
                assert!(
                    matches!(sess_res, Err(KernelOutcome::Rejected(_))),
                    "{label}: IncrementalCheckSession::new({policy:?}) must reject, got {:?}",
                    sess_res.err()
                );
            }

            // 2. `IncrementalCheckSession::check_delta_with_policy`.
            {
                let (base, extra) = make_case();
                let cfg = CheckConfig {
                    num_threads: 2,
                    policy,
                    cache_shard_limit: 4096,
                };
                let (sess_res, _) = IncrementalCheckSession::new(&base, cfg);
                let mut sess = sess_res.expect("valid base fixture must verify");
                let (out, _) = sess.check_delta_with_policy(&base, 2, &[extra], &[], policy);
                assert!(
                    matches!(out, KernelOutcome::Rejected(_)),
                    "{label}: check_delta_with_policy({policy:?}) must reject, got {out:?}"
                );
            }

            // 3. `StreamingOleanSession::verify_wave_theorems_with_extras` (two-phase streaming).
            {
                let (base, extra) = make_case();
                let mut sess = StreamingOleanSession::new(CheckConfig {
                    num_threads: 2,
                    policy,
                    cache_shard_limit: 4096,
                });
                let durable_out = sess.verify_wave_durable(&base, 0);
                assert!(
                    matches!(durable_out, KernelOutcome::Accepted),
                    "{label}: durable wave setup must accept, got {durable_out:?}"
                );
                let thm_out = sess.verify_wave_theorems_with_extras(&base, 0, &[], &[extra]);
                assert!(
                    matches!(thm_out, KernelOutcome::Rejected(_)),
                    "{label}: verify_wave_theorems_with_extras({policy:?}) must reject, got {thm_out:?}"
                );
            }

            // 4. `StreamingOleanSession::verify_wave_with_extras_and_policy` (single-phase streaming).
            {
                let (base, extra) = make_case();
                let mut sess = StreamingOleanSession::new(CheckConfig {
                    num_threads: 2,
                    policy,
                    cache_shard_limit: 4096,
                });
                let out = sess.verify_wave_with_extras_and_policy(&base, 0, &[], &[extra], policy);
                assert!(
                    matches!(out, KernelOutcome::Rejected(_)),
                    "{label}: verify_wave_with_extras_and_policy({policy:?}) must reject, got {out:?}"
                );
            }
        };

    // Case 1: `extra` targeting an inductive-block constructor WITH a self-cycle (`MyProp.mk := MyProp.mk`).
    // Previously bypassed cycle DFS (`!(is_inductive_block && dep_unit == unit_start)`) and accepted!
    let make_ind_self_cycle = || {
        let fx = build_issue267_base_fixture(false);
        let forged = Decl::Theorem {
            name: fx.ind_ctor_name,
            level_params: Box::new([]),
            ty: fx.e_ind_type,
            val: fx.e_ind_ctor,
            all: Box::new([fx.ind_ctor_name]),
        };
        (fx.arena, forged)
    };
    assert_rejected_all_4_entrypoints(
        "inductive-block-self-cycle",
        CheckPolicy::StrictArena,
        &make_ind_self_cycle,
    );
    assert_rejected_all_4_entrypoints(
        "inductive-block-self-cycle-olean",
        CheckPolicy::OleanLibrary,
        &make_ind_self_cycle,
    );

    // Case 2: `extra` targeting an `unsafe` inductive block / `unsafe` axiom under `OleanLibrary`.
    let make_unsafe_ax = || {
        let fx = build_issue267_base_fixture(true);
        let uax = fx.unsafe_ax_name.unwrap();
        let forged = Decl::Theorem {
            name: uax,
            level_params: Box::new([]),
            ty: fx.e_p_to_p,
            val: fx.e_id_p,
            all: Box::new([uax]),
        };
        (fx.arena, forged)
    };
    assert_rejected_all_4_entrypoints(
        "unsafe-axiom-target",
        CheckPolicy::OleanLibrary,
        &make_unsafe_ax,
    );

    let make_unsafe_ind = || {
        let fx = build_issue267_base_fixture(true);
        let uctor = fx.unsafe_ind_ctor_name.unwrap();
        let forged = Decl::Theorem {
            name: uctor,
            level_params: Box::new([]),
            ty: fx.e_p_to_p,
            val: fx.e_id_p,
            all: Box::new([uctor]),
        };
        (fx.arena, forged)
    };
    assert_rejected_all_4_entrypoints(
        "unsafe-inductive-block-target",
        CheckPolicy::OleanLibrary,
        &make_unsafe_ind,
    );

    // Case 3: `extra` targeting a safe `Definition` slot.
    let make_def_target = || {
        let fx = build_issue267_base_fixture(false);
        let forged = Decl::Theorem {
            name: fx.def_name,
            level_params: Box::new([]),
            ty: fx.e_p_to_p,
            val: fx.e_id_p,
            all: Box::new([fx.def_name]),
        };
        (fx.arena, forged)
    };
    assert_rejected_all_4_entrypoints(
        "definition-target",
        CheckPolicy::StrictArena,
        &make_def_target,
    );

    // Case 4: `extra` targeting valid `Theorem` with mismatched `level_params` OR mismatched `ty`.
    let make_lp_mismatch = || {
        let fx = build_issue267_base_fixture(false);
        let forged = Decl::Theorem {
            name: fx.thm_name,
            level_params: Box::new([fx.u_name]),
            ty: fx.e_p_to_p,
            val: fx.e_id_p,
            all: Box::new([fx.thm_name]),
        };
        (fx.arena, forged)
    };
    assert_rejected_all_4_entrypoints(
        "level-params-mismatch",
        CheckPolicy::StrictArena,
        &make_lp_mismatch,
    );

    let make_ty_mismatch = || {
        let fx = build_issue267_base_fixture(false);
        let forged = Decl::Theorem {
            name: fx.thm_name,
            level_params: Box::new([]),
            ty: fx.e_q_to_q,
            val: fx.e_id_q,
            all: Box::new([fx.thm_name]),
        };
        (fx.arena, forged)
    };
    assert_rejected_all_4_entrypoints(
        "type-mismatch-vs-primary",
        CheckPolicy::StrictArena,
        &make_ty_mismatch,
    );

    // Case 5: `extra` with an unregistered name (valid proof term) MUST be rejected everywhere.
    let make_unregistered = || {
        let mut fx = build_issue267_base_fixture(false);
        let ghost = fx.arena.intern_name_str(NameId::ANONYMOUS, "GhostExtraThm");
        let forged = Decl::Theorem {
            name: ghost,
            level_params: Box::new([]),
            ty: fx.e_p_to_p,
            val: fx.e_id_p,
            all: Box::new([ghost]),
        };
        (fx.arena, forged)
    };
    assert_rejected_all_4_entrypoints(
        "unregistered-name",
        CheckPolicy::StrictArena,
        &make_unregistered,
    );

    // Case 6: `extra` targeting valid `Theorem` with matching signature AND self-cycle (`GoodThm := GoodThm`).
    let make_thm_self_cycle = || {
        let fx = build_issue267_base_fixture(false);
        let self_cycle = Decl::Theorem {
            name: fx.thm_name,
            level_params: Box::new([]),
            ty: fx.e_p_to_p,
            val: fx.e_thm,
            all: Box::new([fx.thm_name]),
        };
        (fx.arena, self_cycle)
    };
    assert_rejected_all_4_entrypoints(
        "theorem-self-cycle",
        CheckPolicy::StrictArena,
        &make_thm_self_cycle,
    );

    let fx_unused = build_issue267_base_fixture(false);
    let _ = (fx_unused.e_p, fx_unused.e_q);
}

#[test]
fn issue267_two_phase_same_wave_omega_theorem_rejects_fast_without_deadlock() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    // Construct a two-phase wave containing:
    //   - `T1.val = (fun (x : P) => x x) (fun (x : P) => x x)` (omega: closed, acyclic, ill-typed)
    //   - `T2` referencing `T1` (either directly or transitively through durable `def D := T1`),
    //     whose typechecking forces `whnf(T1)` if `T2` is dispatched before `T1` is verified!
    // MUST return `KernelOutcome::Rejected(_)` in milliseconds with ZERO hang/deadlock under
    // both slot orderings (`[T1, T2]` and `[T2, T1]`) and both thread counts (`1` and `4`).
    for transitive_via_def in [false, true] {
        for reverse_slots in [false, true] {
            for threads in [1usize, 4] {
                let (tx, rx) = mpsc::channel();
                let handle = std::thread::spawn(move || {
                    let started = Instant::now();
                    let mut arena = GlobalArena::new();
                    let prop = arena.intern_sort(LevelId::ZERO);
                    let b0 = arena.intern_bvar(0);
                    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
                    let n_hp = arena.intern_name_str(NameId::ANONYMOUS, "hP");
                    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
                    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
                    let n_t1 = arena.intern_name_str(NameId::ANONYMOUS, "T1_omega");
                    let n_d = arena.intern_name_str(NameId::ANONYMOUS, "D_alias");
                    let n_t2 = arena.intern_name_str(NameId::ANONYMOUS, "T2_uses_omega");

                    let e_p = arena.intern_const(n_p, &[]);
                    let e_hp = arena.intern_const(n_hp, &[]);
                    let e_t1 = arena.intern_const(n_t1, &[]);

                    arena.push_decl(Decl::Axiom {
                        name: n_p,
                        level_params: Box::new([]),
                        ty: prop,
                        is_unsafe: false,
                    });
                    arena.push_decl(Decl::Axiom {
                        name: n_hp,
                        level_params: Box::new([]),
                        ty: e_p,
                        is_unsafe: false,
                    });

                    // Phase-A2 stub for `T1 : Prop` (valid as an Axiom stub in durable phase!).
                    let slot_t1 = arena
                        .push_decl(Decl::Axiom {
                            name: n_t1,
                            level_params: Box::new([]),
                            ty: prop,
                            is_unsafe: false,
                        })
                        .0 as usize;

                    let target_ty_const = if transitive_via_def {
                        arena.push_decl(Decl::Definition {
                            name: n_d,
                            level_params: Box::new([]),
                            ty: prop,
                            val: e_t1,
                            hints: ReducibilityHints::Abbrev,
                            safety: DefinitionSafety::Safe,
                            all: Box::new([n_d]),
                        });
                        arena.intern_const(n_d, &[])
                    } else {
                        e_t1
                    };

                    // `T2 : target_ty_const -> P` (valid Prop signature in Phase A2!).
                    let t2_ty = arena.intern_forall(n_f, target_ty_const, e_p, BinderInfo::Default);
                    let slot_t2 = arena
                        .push_decl(Decl::Axiom {
                            name: n_t2,
                            level_params: Box::new([]),
                            ty: t2_ty,
                            is_unsafe: false,
                        })
                        .0 as usize;

                    let mut session = StreamingOleanSession::new(CheckConfig {
                        num_threads: threads,
                        policy: CheckPolicy::OleanLibrary,
                        cache_shard_limit: 4096,
                    });
                    assert!(matches!(
                        session.verify_wave_durable(&arena, 0),
                        KernelOutcome::Accepted
                    ));

                    // Phase B: materialize `T1.val = (fun (x : P) => x x) (fun (x : P) => x x)`,
                    // `T2.val = fun (f : target_ty_const) => f hP`, and an independent valid `T3`.
                    let x_app_x = arena.intern_app(b0, b0);
                    let half_omega = arena.intern_lam(n_x, e_p, x_app_x, BinderInfo::Default);
                    let omega = arena.intern_app(half_omega, half_omega);
                    let f_app_hp = arena.intern_app(b0, e_hp);
                    let t2_val =
                        arena.intern_lam(n_f, target_ty_const, f_app_hp, BinderInfo::Default);

                    arena.decls[slot_t1] = Decl::Theorem {
                        name: n_t1,
                        level_params: Box::new([]),
                        ty: prop,
                        val: omega,
                        all: Box::new([n_t1]),
                    };
                    arena.decls[slot_t2] = Decl::Theorem {
                        name: n_t2,
                        level_params: Box::new([]),
                        ty: t2_ty,
                        val: t2_val,
                        all: Box::new([n_t2]),
                    };

                    let slots = if reverse_slots {
                        [slot_t2, slot_t1]
                    } else {
                        [slot_t1, slot_t2]
                    };
                    let out = session.verify_wave_theorems_with_extras(&arena, 0, &slots, &[]);
                    let _ = tx.send((out, started.elapsed()));
                });

                let (out, elapsed) = rx
                    .recv_timeout(Duration::from_secs(3))
                    .unwrap_or_else(|_| {
                        panic!(
                            "DEADLOCK/HANG in verify_wave_theorems_with_extras (transitive={transitive_via_def}, reverse={reverse_slots}, threads={threads})"
                        )
                    });
                handle.join().expect("worker thread must exit cleanly");
                assert!(
                    matches!(out, KernelOutcome::Rejected(_)),
                    "same-wave omega theorem must be Rejected (transitive={transitive_via_def}, reverse={reverse_slots}, threads={threads}), got {out:?}"
                );
                assert!(
                    elapsed < Duration::from_secs(2),
                    "expected millisecond-level rejection, took {elapsed:?}"
                );
            }
        }
    }

    // Completeness control: a valid reversed-order intra-wave theorem chain (`T3 -> D -> T2 -> T1`)
    // plus an independent sibling theorem `T4` MUST still be Accepted under both 1 and 4 threads!
    for threads in [1usize, 4] {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_hp = arena.intern_name_str(NameId::ANONYMOUS, "hP");
        let n_t1 = arena.intern_name_str(NameId::ANONYMOUS, "T1_ok");
        let n_t2 = arena.intern_name_str(NameId::ANONYMOUS, "T2_ok");
        let n_d = arena.intern_name_str(NameId::ANONYMOUS, "D_mid");
        let n_t3 = arena.intern_name_str(NameId::ANONYMOUS, "T3_ok");
        let n_t4 = arena.intern_name_str(NameId::ANONYMOUS, "T4_indep");

        let e_p = arena.intern_const(n_p, &[]);
        let e_hp = arena.intern_const(n_hp, &[]);
        let e_t1 = arena.intern_const(n_t1, &[]);
        let e_t2 = arena.intern_const(n_t2, &[]);
        let e_d = arena.intern_const(n_d, &[]);

        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_hp,
            level_params: Box::new([]),
            ty: e_p,
            is_unsafe: false,
        });
        // Intentionally place T3 at a smaller slot than T2 and T1 to verify topological dispatch
        // handles out-of-order theorem slots cleanly!
        let s3 = arena
            .push_decl(Decl::Axiom {
                name: n_t3,
                level_params: Box::new([]),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        let s2 = arena
            .push_decl(Decl::Axiom {
                name: n_t2,
                level_params: Box::new([]),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        arena.push_decl(Decl::Definition {
            name: n_d,
            level_params: Box::new([]),
            ty: e_p,
            val: e_t2,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_d]),
        });
        let s1 = arena
            .push_decl(Decl::Axiom {
                name: n_t1,
                level_params: Box::new([]),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;
        let s4 = arena
            .push_decl(Decl::Axiom {
                name: n_t4,
                level_params: Box::new([]),
                ty: e_p,
                is_unsafe: false,
            })
            .0 as usize;

        let mut session = StreamingOleanSession::new(CheckConfig {
            num_threads: threads,
            policy: CheckPolicy::OleanLibrary,
            cache_shard_limit: 4096,
        });
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        arena.decls[s1] = Decl::Theorem {
            name: n_t1,
            level_params: Box::new([]),
            ty: e_p,
            val: e_hp,
            all: Box::new([n_t1]),
        };
        arena.decls[s2] = Decl::Theorem {
            name: n_t2,
            level_params: Box::new([]),
            ty: e_p,
            val: e_t1,
            all: Box::new([n_t2]),
        };
        arena.decls[s3] = Decl::Theorem {
            name: n_t3,
            level_params: Box::new([]),
            ty: e_p,
            val: e_d,
            all: Box::new([n_t3]),
        };
        arena.decls[s4] = Decl::Theorem {
            name: n_t4,
            level_params: Box::new([]),
            ty: e_p,
            val: e_hp,
            all: Box::new([n_t4]),
        };
        let out = session.verify_wave_theorems_with_extras(&arena, 0, &[s3, s2, s1, s4], &[]);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "valid reversed-order intra-wave theorem chain must be accepted (threads={threads}), got {out:?}"
        );
    }
}

#[test]
fn issue267_two_phase_safe_checked_matches_eager_with_extra_theorems() {
    let dir = TempDir::new("safe-checked-extra");
    let lib = dir.path();

    let base_bytes = {
        let mut b = OleanBuilder::new();
        let sort_prop = b.ctor(3, &[1], &[0; 8]);
        let ax_p = b.axiom_entry(&["BaseP"], sort_prop, false);
        b.finish(&[], &[ax_p])
    };
    // Module A proves `DupThm : BaseP -> BaseP := fun x => x`.
    let mod_a_bytes = {
        let mut b = OleanBuilder::new();
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let val_a = b.ctor(6, &[n_x, e_p, bvar0], &[0; 9]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, val_a);
        b.finish(&["Base"], &[thm])
    };
    // Module B re-exports `DupThm : BaseP -> BaseP` with a DISTINCT valid proof body
    // `fun x => (fun y => y) x`, forcing an `extra_theorem` entry in both eager and lazy loaders!
    let mod_b_bytes = {
        let mut b = OleanBuilder::new();
        let bvar0 = b.ctor(0, &[1], &[0; 8]);
        let n_p = b.name(&["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(&["x"]);
        let n_y = b.name(&["y"]);
        let e_imp = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let inner_lam = b.ctor(6, &[n_y, e_p, bvar0], &[0; 9]);
        let inner_app = b.ctor(5, &[inner_lam, bvar0], &[0; 8]);
        let val_b = b.ctor(6, &[n_x, e_p, inner_app], &[0; 9]);
        let thm = b.theorem_entry(&["DupThm"], e_imp, val_b);
        b.finish(&["ModA"], &[thm])
    };
    write_mod(lib, "Base", &base_bytes);
    write_mod(lib, "ModA", &mod_a_bytes);
    write_mod(lib, "ModB", &mod_b_bytes);

    let search = OleanSearchPath::new(vec![lib.to_path_buf()]);
    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 4096,
    };

    // 1. Eager reference.
    let (mut eager_arena, _) =
        load_module_closure_with_private(&search, &["ModB"], LoadOptions::default(), 2)
            .expect("eager load");
    assert_eq!(
        eager_arena.extra_theorems.len(),
        1,
        "fixture must produce 1 extra_theorem"
    );
    topo_sort_olean_arena(&mut eager_arena).expect("eager topo");
    let (eager_out, eager_stats) = check_arena_with_config(&eager_arena, cfg);
    assert!(
        matches!(eager_out, KernelOutcome::Accepted),
        "{eager_out:?}"
    );

    // 2. Two-phase lazy streaming (both same-wave and cross-wave budgets).
    for budget in [64 * 1024 * 1024u64, 1u64] {
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: budget,
            include_private: true,
        };
        let mut session = StreamingOleanSession::new(cfg);
        let mut extras_seen = 0usize;
        let (_arena, _sum) = load_closure_lazy_with_two_phase_hooks(
            &search,
            &["ModB"],
            &opts,
            2,
            |a, stage| match stage {
                LazyWaveStage::Durable(dctx) => {
                    let out = session.verify_wave_durable(a, dctx.wave_decl_start);
                    assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
                    Ok(())
                }
                LazyWaveStage::Theorems(tctx) => {
                    extras_seen += tctx.extra_theorems.len();
                    let out = session.verify_wave_theorems_with_extras(
                        a,
                        tctx.wave_decl_start,
                        tctx.materialized_theorem_slots,
                        tctx.extra_theorems,
                    );
                    assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
                    Ok(())
                }
            },
        )
        .expect("two-phase lazy verification");
        assert_eq!(extras_seen, 1, "two-phase (budget={budget}) must see 1 extra_theorem");
        assert_eq!(
            session.stats().safe_checked,
            eager_stats.safe_checked,
            "safe_checked_lazy must equal safe_checked_eager (budget={budget})"
        );
    }

    // 3. Single-phase streaming must also match `safe_checked_eager`.
    {
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 1,
            include_private: true,
        };
        let mut session = StreamingOleanSession::new(cfg);
        let mut extras_seen = 0usize;
        load_closure_lazy_with_hook(&search, &["ModB"], &opts, 2, |a, ctx| {
            extras_seen += ctx.extra_theorems.len();
            let out = session.verify_wave_with_extras(
                a,
                ctx.wave_decl_start,
                ctx.materialized_theorem_slots,
                ctx.extra_theorems,
            );
            assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
            Ok(())
        })
        .expect("single-phase lazy verification");
        assert_eq!(extras_seen, 1);
        assert_eq!(session.stats().safe_checked, eager_stats.safe_checked);
    }
}

#[test]
fn issue267_verify_wave_with_extras_upgrade_evicts_stale_session_cache() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_hp = arena.intern_name_str(NameId::ANONYMOUS, "hP");
    let n_base_ax = arena.intern_name_str(NameId::ANONYMOUS, "BaseAx");
    let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
    let n_idq = arena.intern_name_str(NameId::ANONYMOUS, "idQ");
    let n_d_above = arena.intern_name_str(NameId::ANONYMOUS, "d_above");
    let n_d_w1 = arena.intern_name_str(NameId::ANONYMOUS, "d_w1");
    let n_d_w2 = arena.intern_name_str(NameId::ANONYMOUS, "d_w2");

    let e_p = arena.intern_const(n_p, &[]);
    let e_hp = arena.intern_const(n_hp, &[]);
    let e_q = arena.intern_const(n_q, &[]);
    let e_idq = arena.intern_const(n_idq, &[]);
    let e_prop_to_prop = arena.intern_forall(n_x, prop, prop, BinderInfo::Default);
    let e_id_prop = arena.intern_lam(n_x, prop, b0, BinderInfo::Default);
    let e_idq_q = arena.intern_app(e_idq, e_q);
    let e_idq_q_to_q = arena.intern_forall(n_x, e_idq_q, e_q, BinderInfo::Default);
    let e_idq_q_fn = arena.intern_lam(n_x, e_idq_q, b0, BinderInfo::Default);
    let e_p_to_p = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);
    let e_p_fn = arena.intern_lam(n_x, e_p, b0, BinderInfo::Default);

    // Wave 0 durable decls:
    //   0: P : Prop
    //   1: hP : P
    //   2: BaseAx : P   <-- will be upgraded to Theorem in Wave 1 (`min_upgraded = 2`)
    //   3: Q : Prop
    //   4: idQ : Prop -> Prop := fun x => x
    //   5: d_above : idQ Q -> Q := fun x => x  (populates session_cache at `valid_from = 5 >= 2`)
    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_hp,
        level_params: Box::new([]),
        ty: e_p,
        is_unsafe: false,
    });
    let base_ax_slot = arena
        .push_decl(Decl::Axiom {
            name: n_base_ax,
            level_params: Box::new([]),
            ty: e_p,
            is_unsafe: false,
        })
        .0 as usize;
    arena.push_decl(Decl::Axiom {
        name: n_q,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_idq,
        level_params: Box::new([]),
        ty: e_prop_to_prop,
        val: e_id_prop,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([n_idq]),
    });
    arena.push_decl(Decl::Definition {
        name: n_d_above,
        level_params: Box::new([]),
        ty: e_idq_q_to_q,
        val: e_idq_q_fn,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_d_above]),
    });

    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 4096,
    });
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));
    assert!(matches!(
        session.verify_wave_theorems(&arena, 0, &[]),
        KernelOutcome::Accepted
    ));
    let stats_w0 = session.stats().cache_stats;
    assert!(
        stats_w0.inserts > 0,
        "Wave 0 must populate MonotonicSessionCache, got {stats_w0:?}"
    );
    assert_eq!(stats_w0.evictions, 0);

    // Wave 1: upgrade `BaseAx` (slot 2) to `Theorem` via `verify_wave_with_extras_and_policy`.
    // Must evict stale entries with `valid_from >= 2` from `self.session_cache`!
    let wave1_start = arena.num_decls();
    arena.decls[base_ax_slot] = Decl::Theorem {
        name: n_base_ax,
        level_params: Box::new([]),
        ty: e_p,
        val: e_hp,
        all: Box::new([n_base_ax]),
    };
    arena.push_decl(Decl::Definition {
        name: n_d_w1,
        level_params: Box::new([]),
        ty: e_p_to_p,
        val: e_p_fn,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_d_w1]),
    });
    let w1_out = session.verify_wave_with_extras_and_policy(
        &arena,
        wave1_start,
        &[base_ax_slot],
        &[],
        CheckPolicy::StrictArena,
    );
    assert!(matches!(w1_out, KernelOutcome::Accepted), "{w1_out:?}");
    let stats_w1 = session.stats().cache_stats;
    assert!(
        stats_w1.evictions > stats_w0.evictions,
        "base axiom upgrade in verify_wave_with_extras_and_policy MUST evict stale session_cache entries >= min_upgraded (before={stats_w0:?}, after={stats_w1:?})"
    );

    // Wave 2: reuse `idQ Q` (which had been cached at `valid_from = 5 >= 2` in Wave 0) under the
    // session's own policy (`OleanLibrary`). Because Wave 1 evicted `valid_from >= 2`, Wave 2
    // MUST NOT hit those stale pre-upgrade cache entries!
    let wave2_start = arena.num_decls();
    arena.push_decl(Decl::Definition {
        name: n_d_w2,
        level_params: Box::new([]),
        ty: e_idq_q_to_q,
        val: e_idq_q_fn,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_d_w2]),
    });
    let w2_out = session.verify_wave_with_extras_and_policy(
        &arena,
        wave2_start,
        &[],
        &[],
        CheckPolicy::OleanLibrary,
    );
    assert!(matches!(w2_out, KernelOutcome::Accepted), "{w2_out:?}");
    let stats_w2 = session.stats().cache_stats;
    assert_eq!(
        stats_w2.hits, stats_w1.hits,
        "Wave 2 must NOT hit stale pre-upgrade cache entries >= min_upgraded (w1={stats_w1:?}, w2={stats_w2:?})"
    );
}

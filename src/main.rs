use fast_lean_kernel::arena::intern::{ArenaCheckpoint, GlobalArena, WellKnownNames};
use fast_lean_kernel::daemon::{
    serve_stdio, CheckOutcome, CheckRequest, CheckResponse, DaemonBackend,
};
use fast_lean_kernel::kernel::decl::{
    check_arena_with_config, check_file_with_config, check_ndjson_bytes_with_config,
    topo_sort_arena_range_with_upgrades, topo_sort_olean_arena, CheckConfig, CheckStats,
    IncrementalCheckSession, StreamingOleanSession,
};
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::parse::kproof::{load_kproof_overlay, load_kproof_overlay_daemon};
use fast_lean_kernel::parse::ndjson::parse_ndjson;
use fast_lean_kernel::parse::olean_fast::load_module_closure_parallel;
use fast_lean_kernel::parse::olean_lazy::{
    load_closure_lazy_with_two_phase_hooks, LazyLoadOptions, LazyWaveContext, LazyWaveStage,
};
use fast_lean_kernel::parse::olean_loader::{
    LoadOptions, ModuleClosureSummary, OleanSearchPath, ReexportMergeDelta,
};
use fast_lean_kernel::parse::olean_private::load_module_closure_with_private;
use fast_lean_kernel::types::{
    Decl, ExprId, ExprTag, KernelError, KernelOutcome, NameId, NameNode,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::HashSet;
use std::env;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Component, Path, PathBuf};
use std::process;
use std::time::{Duration, Instant};

const DEFAULT_LAZY_WAVE_BUDGET_MIB: u64 = 32;

struct CliArgs {
    input_file: Option<String>,
    olean_modules: Vec<String>,
    kproof_files: Vec<String>,
    kproof_roots: Vec<String>,
    lean_paths: Vec<String>,
    allowed_axioms: Option<Vec<String>>,
    check_axioms_of: Vec<String>,
    threads: Option<usize>,
    policy: Option<CheckPolicy>,
    serve_kproof: bool,
    public_only: bool,
    lazy_proofs: bool,
    wave_budget_mib: Option<u64>,
    stats: bool,
    json: bool,
    help: bool,
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
enum RunMode {
    Ndjson,
    Olean,
    KProof,
    OleanAndKProof,
}

impl RunMode {
    fn as_str(self) -> &'static str {
        match self {
            RunMode::Ndjson => "ndjson",
            RunMode::Olean => "olean",
            RunMode::KProof => "kproof",
            RunMode::OleanAndKProof => "olean+kproof",
        }
    }
}

fn print_usage() {
    println!(
        "Usage: fast-lean-kernel [OPTIONS] [FILE.ndjson]\n\
         \n\
         Modes:\n\
         \x20 [FILE.ndjson]            Verify a Lean4Lean NDJSON export (or $IN env var, or stdin)\n\
         \x20 --olean <Module>         Verify Lean 4 .olean module closure (repeatable)\n\
         \x20 --kproof <File>          Verify Goldbach \"KPRF\\x01\" binary proof bundle (repeatable; combinable with --olean)\n\
         \x20 --serve-kproof           Run persistent JSONL daemon over stdin/stdout (combinable with --olean)\n\
         \n\
         Options:\n\
         \x20 -j, --threads <N>        Worker threads (0 = all cores; default 1 for NDJSON, 0 for --olean/--kproof)\n\
         \x20 --lean-path <Dir>        Search path for .olean lookup (repeatable, ':'/';'-separated; fallback: LEAN_PATH, LEAN_INIT_LIB)\n\
         \x20 --kproof-root <Dir>      Sandbox root directory for --serve-kproof requests (repeatable)\n\
         \x20 --public-only            Load public .olean only (skip .olean.private proof bodies)\n\
         \x20 --lazy-proofs            Stream .olean waves, verify theorem proofs, and immediately reclaim proof terms\n\
         \x20 --wave-budget-mib <N>    Target byte budget per --lazy-proofs wave in MiB (default: 32, >= 1)\n\
         \x20 --strict-arena           Enforce strict Arena policy (reject unsafe/partial, decline trustCompiler)\n\
         \x20 --allow-unsafe           Use OleanLibrary policy (skip unsafe, typecheck partial & trust axioms)\n\
         \x20 --allowed-axioms <List>  Comma-separated axiom whitelist (repeatable; empty string forbids all axioms)\n\
         \x20 --check-axioms-of <Decl> Audit transitive axioms of target declaration(s) only (repeatable)\n\
         \x20 --stats                  Print verification statistics to stderr\n\
         \x20 --json                   Print benchmark JSON summary to stdout\n\
         \x20 -h, --help               Show this help message"
    );
}

fn parse_threads_value(val: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|_| format!("invalid thread count: {val:?}"))
}

fn parse_wave_budget_mib(val: &str) -> Result<u64, String> {
    let mib = val
        .parse::<u64>()
        .map_err(|_| format!("invalid --wave-budget-mib value: {val:?}"))?;
    if mib == 0 {
        return Err("--wave-budget-mib must be >= 1".to_string());
    }
    if mib.checked_mul(1024 * 1024).is_none() {
        return Err(format!("--wave-budget-mib overflows byte budget: {val:?}"));
    }
    Ok(mib)
}

fn push_allowed_axioms(slot: &mut Option<Vec<String>>, raw: &str) {
    let list = slot.get_or_insert_with(Vec::new);
    for part in raw.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() && !list.iter().any(|existing| existing == trimmed) {
            list.push(trimmed.to_string());
        }
    }
}

fn push_check_axioms_of(list: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim();
    if !list.iter().any(|existing| existing == trimmed) {
        list.push(trimmed.to_string());
    }
}

fn parse_args() -> Result<CliArgs, String> {
    parse_args_from(env::args().skip(1))
}

fn parse_args_from<I: Iterator<Item = String>>(mut it: I) -> Result<CliArgs, String> {
    let mut cli = CliArgs {
        input_file: None,
        olean_modules: Vec::new(),
        kproof_files: Vec::new(),
        kproof_roots: Vec::new(),
        lean_paths: Vec::new(),
        allowed_axioms: None,
        check_axioms_of: Vec::new(),
        threads: None,
        policy: None,
        serve_kproof: false,
        public_only: false,
        lazy_proofs: false,
        wave_budget_mib: None,
        stats: false,
        json: false,
        help: false,
    };

    let mut positional_only = false;

    while let Some(arg) = it.next() {
        if positional_only {
            if cli.input_file.is_some() {
                return Err(format!("unexpected extra positional argument: {arg}"));
            }
            cli.input_file = Some(arg);
            continue;
        }
        match arg.as_str() {
            "--" => {
                positional_only = true;
            }
            "-h" | "--help" => {
                cli.help = true;
            }
            "--strict-arena" => {
                cli.policy = Some(CheckPolicy::StrictArena);
            }
            "--allow-unsafe" => {
                cli.policy = Some(CheckPolicy::OleanLibrary);
            }
            "--serve-kproof" => {
                cli.serve_kproof = true;
            }
            "--public-only" => {
                cli.public_only = true;
            }
            "--lazy-proofs" => {
                cli.lazy_proofs = true;
            }
            "--wave-budget-mib" => {
                let val = it.next().ok_or_else(|| {
                    "--wave-budget-mib requires a positive integer (MiB)".to_string()
                })?;
                cli.wave_budget_mib = Some(parse_wave_budget_mib(&val)?);
            }
            "--stats" => {
                cli.stats = true;
            }
            "--json" => {
                cli.json = true;
            }
            "-j" | "--threads" => {
                let val = it
                    .next()
                    .ok_or_else(|| format!("{arg} requires a numeric argument"))?;
                cli.threads = Some(parse_threads_value(&val)?);
            }
            "--olean" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--olean requires a module name".to_string())?;
                cli.olean_modules.push(val);
            }
            "--kproof" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--kproof requires a file path".to_string())?;
                cli.kproof_files.push(val);
            }
            "--lean-path" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--lean-path requires a directory path".to_string())?;
                cli.lean_paths.push(val);
            }
            "--kproof-root" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--kproof-root requires a directory path".to_string())?;
                if val.is_empty() || val.trim().is_empty() || val.as_bytes().contains(&0) {
                    return Err("--kproof-root requires a non-empty directory path".to_string());
                }
                cli.kproof_roots.push(val);
            }
            "--allowed-axioms" => {
                let val = it.next().ok_or_else(|| {
                    "--allowed-axioms requires a comma-separated axiom list".to_string()
                })?;
                push_allowed_axioms(&mut cli.allowed_axioms, &val);
            }
            "--check-axioms-of" => {
                let val = it
                    .next()
                    .ok_or_else(|| "--check-axioms-of requires a declaration name".to_string())?;
                push_check_axioms_of(&mut cli.check_axioms_of, &val);
            }
            s if s.starts_with("--threads=") => {
                let val = &s["--threads=".len()..];
                cli.threads = Some(parse_threads_value(val)?);
            }
            s if s.starts_with("-j=") => {
                let val = &s["-j=".len()..];
                cli.threads = Some(parse_threads_value(val)?);
            }
            s if s.starts_with("--olean=") => {
                cli.olean_modules.push(s["--olean=".len()..].to_string());
            }
            s if s.starts_with("--kproof=") => {
                cli.kproof_files.push(s["--kproof=".len()..].to_string());
            }
            s if s.starts_with("--lean-path=") => {
                cli.lean_paths.push(s["--lean-path=".len()..].to_string());
            }
            s if s.starts_with("--kproof-root=") => {
                let val = &s["--kproof-root=".len()..];
                if val.is_empty() || val.trim().is_empty() || val.as_bytes().contains(&0) {
                    return Err("--kproof-root requires a non-empty directory path".to_string());
                }
                cli.kproof_roots.push(val.to_string());
            }
            s if s.starts_with("--allowed-axioms=") => {
                push_allowed_axioms(&mut cli.allowed_axioms, &s["--allowed-axioms=".len()..]);
            }
            s if s.starts_with("--check-axioms-of=") => {
                push_check_axioms_of(&mut cli.check_axioms_of, &s["--check-axioms-of=".len()..]);
            }
            s if s.starts_with("--wave-budget-mib=") => {
                let val = &s["--wave-budget-mib=".len()..];
                cli.wave_budget_mib = Some(parse_wave_budget_mib(val)?);
            }
            s if s.starts_with('-') && s.len() > 1 => {
                return Err(format!("unknown option: {s}"));
            }
            _ => {
                if cli.input_file.is_some() {
                    return Err(format!("unexpected extra positional argument: {arg}"));
                }
                cli.input_file = Some(arg);
            }
        }
    }

    if !cli.olean_modules.is_empty() && cli.input_file.is_some() {
        return Err("cannot combine --olean with a positional NDJSON file".to_string());
    }
    if !cli.kproof_files.is_empty() && cli.input_file.is_some() {
        return Err("cannot combine --kproof with a positional NDJSON file".to_string());
    }
    if cli.serve_kproof && cli.input_file.is_some() {
        return Err("cannot combine --serve-kproof with a positional NDJSON file".to_string());
    }
    if cli.serve_kproof && !cli.kproof_files.is_empty() {
        return Err(
            "cannot combine --serve-kproof with --kproof; pass kproof paths via stdin JSONL"
                .to_string(),
        );
    }
    if !cli.kproof_roots.is_empty() && !cli.serve_kproof {
        return Err("--kproof-root requires --serve-kproof".to_string());
    }
    if cli.wave_budget_mib.is_some() && !cli.lazy_proofs {
        return Err("--wave-budget-mib requires --lazy-proofs".to_string());
    }
    if cli.lazy_proofs && cli.public_only {
        return Err("cannot combine --lazy-proofs with --public-only".to_string());
    }
    if cli.lazy_proofs && cli.serve_kproof {
        return Err("cannot combine --lazy-proofs with --serve-kproof".to_string());
    }
    if cli.lazy_proofs && cli.input_file.is_some() {
        return Err("cannot combine --lazy-proofs with a positional NDJSON file".to_string());
    }
    if !cli.help && cli.lazy_proofs && cli.olean_modules.is_empty() {
        return Err("--lazy-proofs requires at least one --olean module".to_string());
    }

    Ok(cli)
}

fn push_split_paths(roots: &mut Vec<PathBuf>, value: &std::ffi::OsStr) {
    for part in env::split_paths(value) {
        #[cfg(windows)]
        {
            if !part.as_os_str().is_empty() {
                roots.push(part);
            }
        }
        #[cfg(not(windows))]
        {
            if let Some(s) = part.to_str() {
                for sub in s.split(';') {
                    if !sub.is_empty() {
                        roots.push(PathBuf::from(sub));
                    }
                }
            } else if !part.as_os_str().is_empty() {
                roots.push(part);
            }
        }
    }
}

fn build_search_path(cli_paths: &[String]) -> OleanSearchPath {
    let mut roots: Vec<PathBuf> = Vec::new();
    if !cli_paths.is_empty() {
        for p in cli_paths {
            push_split_paths(&mut roots, std::ffi::OsStr::new(p));
        }
    } else {
        if let Some(lp) = env::var_os("LEAN_PATH") {
            push_split_paths(&mut roots, &lp);
        }
        if let Some(init_lib) = env::var_os("LEAN_INIT_LIB") {
            if !init_lib.is_empty() {
                roots.push(PathBuf::from(init_lib));
            }
        }
    }
    OleanSearchPath::new(roots)
}

fn effective_thread_count(requested: usize) -> usize {
    if requested == 0 {
        std::thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        requested
    }
}

fn json_non_neg_f64(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v
    } else {
        0.0
    }
}

fn peak_rss_mib() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(tok) = rest.split_whitespace().next() {
                        if let Ok(kib) = tok.parse::<f64>() {
                            return json_non_neg_f64(kib / 1024.0);
                        }
                    }
                }
            }
        }
        0.0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0.0
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_str_array(items: &[String]) -> String {
    let escaped: Vec<String> = items.iter().map(|s| json_escape(s)).collect();
    format!("[{}]", escaped.join(", "))
}

fn append_json_str_array_field(out: &mut String, key: &str, items: &[String]) {
    out.push_str(", \"");
    out.push_str(key);
    out.push_str("\": ");
    out.push_str(&json_str_array(items));
}

struct LazyRunStats {
    modules: usize,
    waves: usize,
    wave_budget_mib: u64,
    total_bytes: u64,
    theorems_verified_and_stripped: usize,
    reclaimed_exprs: usize,
    retained_exprs: usize,
    peak_exprs: usize,
    discovery_time: Duration,
    loading_time: Duration,
}

struct RunReport<'a> {
    mode: RunMode,
    label: &'a str,
    modules: &'a [String],
    kproof_files: &'a [String],
    kproof_modules: &'a [String],
    kproof_parse_ms: f64,
    threads: usize,
    policy: CheckPolicy,
    load_summary: Option<&'a ModuleClosureSummary>,
    lazy_stats: Option<&'a LazyRunStats>,
    stats: &'a CheckStats,
    total_wall: Duration,
    rss_mib: f64,
    outcome: &'a KernelOutcome,
    allowed_axioms: Option<&'a [String]>,
    used_axioms: Option<&'a [String]>,
    disallowed_axioms: Option<&'a [String]>,
    checked_axiom_roots: Option<usize>,
}

fn policy_name(policy: CheckPolicy) -> &'static str {
    match policy {
        CheckPolicy::OleanLibrary => "olean_library",
        CheckPolicy::StrictArena => "strict_arena",
    }
}

fn outcome_exit_code(outcome: &KernelOutcome) -> i32 {
    match outcome {
        KernelOutcome::Accepted => 0,
        KernelOutcome::Rejected(_) => 1,
        KernelOutcome::Declined(_) => 2,
    }
}

fn print_stats_stderr(r: &RunReport<'_>) {
    let status = match r.outcome {
        KernelOutcome::Accepted => "ACCEPTED",
        KernelOutcome::Rejected(_) => "REJECTED",
        KernelOutcome::Declined(_) => "DECLINED",
    };
    eprintln!(
        "[fast-lean-kernel] {} | mode={} status={status} policy={:?} threads={} wall={:.3}s rss={:.1}MiB",
        r.label,
        r.mode.as_str(),
        r.policy,
        r.threads,
        r.total_wall.as_secs_f64(),
        r.rss_mib,
    );
    if let Some(load) = r.load_summary {
        eprintln!(
            "  load: modules={} bytes={} constants={} unique={} exprs={} elapsed={:.3}s (discover={:.3}s decode={:.3}s)",
            load.modules,
            load.total_bytes,
            load.constants,
            load.unique_constants,
            load.expr_nodes,
            load.elapsed.as_secs_f64(),
            load.discovery_time.as_secs_f64(),
            load.loading_time.as_secs_f64(),
        );
    }
    if let Some(lazy) = r.lazy_stats {
        let total_exprs = lazy.retained_exprs + lazy.reclaimed_exprs;
        let reclaim_pct = if total_exprs == 0 {
            0.0
        } else {
            (lazy.reclaimed_exprs as f64 / total_exprs as f64) * 100.0
        };
        eprintln!(
            "  lazy: waves={} wave_budget_mib={} modules={} bytes={} thms_stripped={} peak_exprs={} retained_exprs={} reclaimed_exprs={} ({:.1}%) load_elapsed={:.3}s (discover={:.3}s) peak_rss_mib={:.1}",
            lazy.waves,
            lazy.wave_budget_mib,
            lazy.modules,
            lazy.total_bytes,
            lazy.theorems_verified_and_stripped,
            lazy.peak_exprs,
            lazy.retained_exprs,
            lazy.reclaimed_exprs,
            reclaim_pct,
            lazy.loading_time.as_secs_f64(),
            lazy.discovery_time.as_secs_f64(),
            r.rss_mib,
        );
    }
    if !r.kproof_files.is_empty() {
        eprintln!(
            "  kproof: files={} modules=[{}] parse_ms={:.3}",
            r.kproof_files.len(),
            r.kproof_modules.join(","),
            json_non_neg_f64(r.kproof_parse_ms),
        );
    }
    eprintln!(
        "  check: total={} safe_checked={} ind_blocks={} unsafe_skipped={} trust_axioms={} dag_time={:.3}s check_time={:.3}s",
        r.stats.total_decls,
        r.stats.safe_checked,
        r.stats.inductive_blocks,
        r.stats.unsafe_skipped,
        r.stats.trust_axioms,
        r.stats.dag_time.as_secs_f64(),
        r.stats.check_time.as_secs_f64(),
    );
    if r.stats.dag_nodes > 0 {
        eprintln!(
            "  dag: nodes={} edges={} ideal_weighted_speedup={:.2}x | cache: hits={} misses={} inserts={} evictions={}",
            r.stats.dag_nodes,
            r.stats.dag_edges,
            r.stats.ideal_weighted_speedup,
            r.stats.cache_stats.hits,
            r.stats.cache_stats.misses,
            r.stats.cache_stats.inserts,
            r.stats.cache_stats.evictions,
        );
    }
    if let Some(allowed) = r.allowed_axioms {
        eprintln!(
            "  axioms: roots={} used=[{}] allowed=[{}] disallowed=[{}]",
            r.checked_axiom_roots.unwrap_or(0),
            r.used_axioms.unwrap_or(&[]).join(","),
            allowed.join(","),
            r.disallowed_axioms.unwrap_or(&[]).join(","),
        );
    } else if let Some(used) = r.used_axioms {
        eprintln!(
            "  axioms: roots={} used=[{}]",
            r.checked_axiom_roots.unwrap_or(0),
            used.join(","),
        );
    }
}

fn format_json_report(r: &RunReport<'_>) -> String {
    let ok = matches!(r.outcome, KernelOutcome::Accepted);
    let exit_code = outcome_exit_code(r.outcome);
    let wall_s = json_non_neg_f64(r.total_wall.as_secs_f64()).max(1e-9);
    let elapsed_ms = json_non_neg_f64(r.total_wall.as_secs_f64() * 1000.0);
    let rss_mib = json_non_neg_f64(r.rss_mib);
    let kproof_parse_ms = json_non_neg_f64(r.kproof_parse_ms);
    let load_s = json_non_neg_f64(
        r.load_summary.map_or(0.0, |l| l.elapsed.as_secs_f64())
            + r.lazy_stats.map_or(0.0, |l| l.loading_time.as_secs_f64())
            + kproof_parse_ms / 1000.0,
    );
    let dag_s = json_non_neg_f64(r.stats.dag_time.as_secs_f64());
    let check_s = json_non_neg_f64(r.stats.check_time.as_secs_f64());
    let ideal_speedup = json_non_neg_f64(r.stats.ideal_weighted_speedup);
    let base_modules = r
        .load_summary
        .map(|l| l.modules)
        .or_else(|| r.lazy_stats.map(|l| l.modules));
    let modules_loaded = if r.kproof_files.is_empty() {
        base_modules.unwrap_or(1)
    } else {
        base_modules.unwrap_or(0) + r.kproof_modules.len()
    };
    let policy_str = policy_name(r.policy);
    let mut extra_fields = String::new();
    if !r.modules.is_empty() {
        append_json_str_array_field(&mut extra_fields, "modules", r.modules);
    }
    if let Some(lazy) = r.lazy_stats {
        extra_fields.push_str(&format!(
            ", \"lazy_proofs\": true, \"wave_budget_mib\": {}, \"waves\": {}, \"theorems_stripped\": {}, \"peak_exprs\": {}, \"retained_exprs\": {}, \"reclaimed_exprs\": {}",
            lazy.wave_budget_mib,
            lazy.waves,
            lazy.theorems_verified_and_stripped,
            lazy.peak_exprs,
            lazy.retained_exprs,
            lazy.reclaimed_exprs,
        ));
    }
    if !r.kproof_files.is_empty() {
        append_json_str_array_field(&mut extra_fields, "kproof_files", r.kproof_files);
        append_json_str_array_field(&mut extra_fields, "kproof_modules", r.kproof_modules);
        extra_fields.push_str(&format!(", \"kproof_parse_ms\": {kproof_parse_ms:.3}"));
    }
    if let Some(allowed) = r.allowed_axioms {
        append_json_str_array_field(&mut extra_fields, "allowed_axioms", allowed);
        append_json_str_array_field(
            &mut extra_fields,
            "disallowed_axioms",
            r.disallowed_axioms.unwrap_or(&[]),
        );
    }
    if let Some(used) = r.used_axioms {
        append_json_str_array_field(&mut extra_fields, "used_axioms", used);
        extra_fields.push_str(&format!(
            ", \"checked_axiom_roots\": {}",
            r.checked_axiom_roots.unwrap_or(0)
        ));
    }
    let (outcome_str, err_field) = match r.outcome {
        KernelOutcome::Accepted => ("accepted", String::new()),
        KernelOutcome::Rejected(e) => (
            "rejected",
            format!(", \"error\": {}", json_escape(&e.to_string())),
        ),
        KernelOutcome::Declined(reason) => {
            ("declined", format!(", \"error\": {}", json_escape(reason)))
        }
    };
    format!(
        "{{\"kernel\": \"fast-lean-kernel\", \"runs\": [{{\"module\": {}, \"mode\": {}, \"constants\": {}, \"decls\": {}, \"wall_s\": {:.6}, \"elapsed_ms\": {:.3}, \"peak_rss_mib\": {:.3}, \"ok\": {}, \"outcome\": {}, \"exit_code\": {}, \"policy\": {}, \"threads\": {}, \"modules_loaded\": {}, \"load_s\": {:.6}, \"dag_s\": {:.6}, \"check_s\": {:.6}, \"safe_checked\": {}, \"inductive_blocks\": {}, \"unsafe_skipped\": {}, \"trust_axioms\": {}, \"dag_nodes\": {}, \"dag_edges\": {}, \"ideal_weighted_speedup\": {:.3}, \"cache_hits\": {}, \"cache_misses\": {}{}{}}}]}}",
        json_escape(r.label),
        json_escape(r.mode.as_str()),
        r.stats.total_decls,
        r.stats.total_decls,
        wall_s,
        elapsed_ms,
        rss_mib,
        ok,
        json_escape(outcome_str),
        exit_code,
        json_escape(policy_str),
        r.threads,
        modules_loaded,
        load_s,
        dag_s,
        check_s,
        r.stats.safe_checked,
        r.stats.inductive_blocks,
        r.stats.unsafe_skipped,
        r.stats.trust_axioms,
        r.stats.dag_nodes,
        r.stats.dag_edges,
        ideal_speedup,
        r.stats.cache_stats.hits,
        r.stats.cache_stats.misses,
        extra_fields,
        err_field,
    )
}

fn print_json_stdout(r: &RunReport<'_>) {
    println!("{}", format_json_report(r));
}

fn finish_run(cli: &CliArgs, report: &RunReport<'_>) -> ! {
    if cli.stats {
        print_stats_stderr(report);
    }
    if cli.json {
        print_json_stdout(report);
    }
    exit_for_outcome(report.outcome);
}

struct AxiomAuditReport {
    used_axioms: Vec<String>,
    disallowed_axioms: Option<Vec<String>>,
    checked_axiom_roots: usize,
}

fn build_name_to_decls(arena: &GlobalArena) -> FxHashMap<NameId, Vec<usize>> {
    let mut map: FxHashMap<NameId, Vec<usize>> =
        FxHashMap::with_capacity_and_hasher(arena.decls.len(), Default::default());
    for (idx, decl) in arena.decls.iter().enumerate() {
        map.entry(decl.name()).or_default().push(idx);
    }
    map
}

fn resolve_explicit_roots(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    targets: &[String],
) -> (Vec<usize>, Vec<String>) {
    let mut roots = Vec::new();
    let mut missing = Vec::new();
    let mut special_by_formatted: FxHashMap<String, Vec<usize>> = FxHashMap::default();
    if !targets.is_empty() {
        let target_set: HashSet<&str> = targets.iter().map(String::as_str).collect();
        for (idx, decl) in arena.decls.iter().enumerate() {
            if name_needs_formatted_fallback(arena, decl.name()) {
                let formatted = arena.format_name(decl.name());
                if target_set.contains(formatted.as_str()) {
                    special_by_formatted.entry(formatted).or_default().push(idx);
                }
            }
        }
    }

    for target in targets {
        let before = roots.len();
        if !target.is_empty() && target != "[anonymous]" {
            let parts: Vec<&str> = target.split('.').collect();
            if let Some(nid) = arena.lookup_name_path(&parts) {
                if arena.format_name(nid) == *target {
                    if let Some(indices) = name_to_decls.get(&nid) {
                        roots.extend_from_slice(indices);
                    }
                }
            }
        }
        if let Some(indices) = special_by_formatted.get(target.as_str()) {
            roots.extend_from_slice(indices);
        }
        if roots.len() == before {
            missing.push(target.clone());
        }
    }

    (roots, missing)
}

#[derive(Default)]
struct ImplicitDepFlags {
    lit_nat: bool,
    lit_str: bool,
    nat_cmp: bool,
}

fn enqueue_implicit_lit_nat(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [wk.nat, wk.nat_zero, wk.nat_succ].into_iter().flatten() {
        on_name(n);
    }
}

fn enqueue_implicit_lit_str(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [
        wk.string,
        wk.string_of_list,
        wk.string_mk,
        wk.list,
        wk.list_nil,
        wk.list_cons,
        wk.char_,
        wk.char_of_nat,
        wk.nat,
        wk.nat_zero,
        wk.nat_succ,
    ]
    .into_iter()
    .flatten()
    {
        on_name(n);
    }
}

fn enqueue_implicit_nat_cmp(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [wk.bool_, wk.bool_true, wk.bool_false]
        .into_iter()
        .flatten()
    {
        on_name(n);
    }
}

/// Unified expression-graph traversal for transitive axiom closure and lazy-proof dependency
/// capture. Includes implicit kernel dependencies for `ExprTag::LitNat`, `ExprTag::LitStr`, and
/// native `Nat.beq`/`Nat.ble` reductions (`Bool`/`Bool.true`/`Bool.false`).
fn drain_expr_stack(
    arena: &GlobalArena,
    wk: &WellKnownNames,
    expr_stack: &mut Vec<ExprId>,
    implicit_seen: &mut ImplicitDepFlags,
    mut mark_expr: impl FnMut(ExprId) -> bool,
    mut on_name: impl FnMut(NameId),
) {
    let expr_len = arena.expr_hot.len();
    let mut push = |eid: ExprId, stack: &mut Vec<ExprId>| {
        if (eid.0 as usize) < expr_len && mark_expr(eid) {
            stack.push(eid);
        }
    };
    while let Some(eid) = expr_stack.pop() {
        if (eid.0 as usize) >= expr_len {
            continue;
        }
        let hot = arena.get_expr(eid);
        match hot.tag {
            ExprTag::Const => {
                let cname = NameId(hot.a);
                on_name(cname);
                if !implicit_seen.nat_cmp
                    && (Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble)
                {
                    implicit_seen.nat_cmp = true;
                    enqueue_implicit_nat_cmp(wk, &mut on_name);
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                push(ExprId(hot.a), expr_stack);
                push(ExprId(hot.b), expr_stack);
            }
            ExprTag::LetE => {
                push(ExprId(hot.a), expr_stack);
                push(ExprId(hot.b), expr_stack);
                push(ExprId(hot.c), expr_stack);
            }
            ExprTag::Proj => {
                on_name(NameId(hot.a));
                push(ExprId(hot.c), expr_stack);
            }
            ExprTag::MData => {
                push(ExprId(hot.a), expr_stack);
            }
            ExprTag::LitNat => {
                if !implicit_seen.lit_nat {
                    implicit_seen.lit_nat = true;
                    enqueue_implicit_lit_nat(wk, &mut on_name);
                }
            }
            ExprTag::LitStr => {
                if !implicit_seen.lit_str {
                    implicit_seen.lit_str = true;
                    enqueue_implicit_lit_str(wk, &mut on_name);
                }
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {}
        }
    }
}

struct LazyAxiomTracker {
    track_theorem_val_deps: bool,
    demoted_theorem_slots: FxHashSet<usize>,
    stripped_val_deps: FxHashMap<usize, Vec<usize>>,
}

impl LazyAxiomTracker {
    fn new(track_theorem_val_deps: bool) -> Self {
        Self {
            track_theorem_val_deps,
            demoted_theorem_slots: FxHashSet::default(),
            stripped_val_deps: FxHashMap::default(),
        }
    }

    /// Capture verified theorem slots and (when subgraph auditing is active) the exact set of
    /// declaration indices referenced by each materialized and duplicate/re-exported theorem
    /// proof body before Phase-D demotion & rollback strips those proof terms.
    fn record_wave(&mut self, arena: &GlobalArena, ctx: &LazyWaveContext<'_>) {
        for &slot in ctx.materialized_theorem_slots {
            self.demoted_theorem_slots.insert(slot);
        }
        for extra in ctx.extra_theorems {
            if let Some(did) = arena.get_decl_id(extra.name()) {
                self.demoted_theorem_slots.insert(did.0 as usize);
            }
        }
        if !self.track_theorem_val_deps {
            return;
        }
        let wk = WellKnownNames::from_arena(arena);
        let mut expr_stack: Vec<ExprId> = Vec::new();
        let mut visited_expr: FxHashSet<ExprId> = FxHashSet::default();
        let mut record_val = |slot: usize, val: ExprId| {
            expr_stack.clear();
            visited_expr.clear();
            let mut deps: Vec<usize> = Vec::new();
            let mut implicit_seen = ImplicitDepFlags::default();
            if (val.0 as usize) < arena.expr_hot.len() && visited_expr.insert(val) {
                expr_stack.push(val);
            }
            drain_expr_stack(
                arena,
                &wk,
                &mut expr_stack,
                &mut implicit_seen,
                |eid| visited_expr.insert(eid),
                |name| {
                    if let Some(did) = arena.get_decl_id(name) {
                        deps.push(did.0 as usize);
                    }
                },
            );
            if !deps.is_empty() {
                let entry = self.stripped_val_deps.entry(slot).or_default();
                entry.extend(deps);
                entry.sort_unstable();
                entry.dedup();
            }
        };

        for &slot in ctx.materialized_theorem_slots {
            if let Decl::Theorem { val, .. } = &arena.decls[slot] {
                record_val(slot, *val);
            }
        }
        for extra in ctx.extra_theorems {
            if let Decl::Theorem { name, val, .. } = extra {
                if let Some(did) = arena.get_decl_id(*name) {
                    record_val(did.0 as usize, *val);
                }
            }
        }
    }
}

/// Single shared transitive axiom-closure engine used by both one-shot CLI (`--kproof`,
/// `--olean`, `--lazy-proofs`, NDJSON) and incremental `--serve-kproof` daemon auditing.
#[allow(clippy::too_many_arguments)]
fn collect_transitive_axioms_core(
    arena: &GlobalArena,
    wk: &WellKnownNames,
    roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    visited_decl_gen: &mut [u32],
    visited_expr_gen: &mut [u32],
    gen: u32,
    mut for_each_decl_by_name: impl FnMut(NameId, &mut dyn FnMut(usize)),
    mut for_each_extra_theorem: impl FnMut(NameId, &mut dyn FnMut(ExprId, ExprId)),
) -> Vec<String> {
    let mut decl_stack: Vec<usize> = Vec::with_capacity(roots.len());
    let mut expr_stack: Vec<ExprId> = Vec::new();
    let mut implicit_seen = ImplicitDepFlags::default();
    let mut used_axioms = Vec::new();
    let mut seen_axiom_names = HashSet::new();

    let push_decl = |idx: usize, visited_decl: &mut [u32], stack: &mut Vec<usize>| {
        if let Some(slot) = visited_decl.get_mut(idx) {
            if *slot != gen {
                *slot = gen;
                stack.push(idx);
            }
        }
    };

    let push_expr = |eid: ExprId, visited_expr: &mut [u32], stack: &mut Vec<ExprId>| {
        if let Some(slot) = visited_expr.get_mut(eid.0 as usize) {
            if *slot != gen {
                *slot = gen;
                stack.push(eid);
            }
        }
    };

    for &root in roots {
        push_decl(root, visited_decl_gen, &mut decl_stack);
    }

    while let Some(decl_idx) = decl_stack.pop() {
        match &arena.decls[decl_idx] {
            Decl::Axiom { name, ty, .. } => {
                let is_demoted_theorem =
                    lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&decl_idx));
                if is_demoted_theorem {
                    push_expr(*ty, visited_expr_gen, &mut expr_stack);
                    if let Some(deps) =
                        lazy_axioms.and_then(|la| la.stripped_val_deps.get(&decl_idx))
                    {
                        for &dep_idx in deps {
                            push_decl(dep_idx, visited_decl_gen, &mut decl_stack);
                        }
                    }
                    for_each_extra_theorem(*name, &mut |extra_ty, extra_val| {
                        push_expr(extra_ty, visited_expr_gen, &mut expr_stack);
                        push_expr(extra_val, visited_expr_gen, &mut expr_stack);
                    });
                } else {
                    let formatted = arena.format_name(*name);
                    if seen_axiom_names.insert(formatted.clone()) {
                        used_axioms.push(formatted);
                    }
                    push_expr(*ty, visited_expr_gen, &mut expr_stack);
                }
            }
            Decl::Theorem { name, ty, val, .. } => {
                push_expr(*ty, visited_expr_gen, &mut expr_stack);
                push_expr(*val, visited_expr_gen, &mut expr_stack);
                for_each_extra_theorem(*name, &mut |extra_ty, extra_val| {
                    push_expr(extra_ty, visited_expr_gen, &mut expr_stack);
                    push_expr(extra_val, visited_expr_gen, &mut expr_stack);
                });
            }
            Decl::Definition { ty, val, .. } | Decl::Opaque { ty, val, .. } => {
                push_expr(*ty, visited_expr_gen, &mut expr_stack);
                push_expr(*val, visited_expr_gen, &mut expr_stack);
            }
            Decl::Quot { ty, .. } => {
                push_expr(*ty, visited_expr_gen, &mut expr_stack);
            }
            Decl::Inductive(info) => {
                push_expr(info.ty, visited_expr_gen, &mut expr_stack);
                for &sibling_name in &info.all {
                    for_each_decl_by_name(sibling_name, &mut |idx| {
                        push_decl(idx, visited_decl_gen, &mut decl_stack);
                    });
                }
                for &ctor_name in &info.ctors {
                    for_each_decl_by_name(ctor_name, &mut |idx| {
                        push_decl(idx, visited_decl_gen, &mut decl_stack);
                    });
                }
            }
            Decl::Constructor(info) => {
                push_expr(info.ty, visited_expr_gen, &mut expr_stack);
                for_each_decl_by_name(info.indep_ind, &mut |idx| {
                    push_decl(idx, visited_decl_gen, &mut decl_stack);
                });
            }
            Decl::Recursor(info) => {
                push_expr(info.ty, visited_expr_gen, &mut expr_stack);
                for &ind_name in &info.all {
                    for_each_decl_by_name(ind_name, &mut |idx| {
                        push_decl(idx, visited_decl_gen, &mut decl_stack);
                    });
                }
                for rule in &info.rules {
                    push_expr(rule.rhs, visited_expr_gen, &mut expr_stack);
                }
            }
        }

        drain_expr_stack(
            arena,
            wk,
            &mut expr_stack,
            &mut implicit_seen,
            |eid| match visited_expr_gen.get_mut(eid.0 as usize) {
                Some(slot) if *slot != gen => {
                    *slot = gen;
                    true
                }
                _ => false,
            },
            |name| {
                for_each_decl_by_name(name, &mut |idx| {
                    push_decl(idx, visited_decl_gen, &mut decl_stack);
                });
            },
        );
    }

    used_axioms.sort();
    used_axioms
}

fn collect_transitive_axioms_with_lazy(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
) -> Vec<String> {
    let mut extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> = FxHashMap::default();
    for extra in arena.extra_theorems.iter().chain(extra_theorems.iter()) {
        if let Decl::Theorem { name, ty, val, .. } = extra {
            extra_theorems_by_name
                .entry(*name)
                .or_default()
                .push((*ty, *val));
        }
    }

    let wk = WellKnownNames::from_arena(arena);
    let mut visited_decl_gen = vec![0u32; arena.decls.len()];
    let mut visited_expr_gen = vec![0u32; arena.expr_hot.len()];
    collect_transitive_axioms_core(
        arena,
        &wk,
        roots,
        lazy_axioms,
        &mut visited_decl_gen,
        &mut visited_expr_gen,
        1,
        |name, push| {
            if let Some(indices) = name_to_decls.get(&name) {
                for &idx in indices {
                    push(idx);
                }
            }
        },
        |name, push| {
            if let Some(extras) = extra_theorems_by_name.get(&name) {
                for &(extra_ty, extra_val) in extras {
                    push(extra_ty, extra_val);
                }
            }
        },
    )
}

fn is_compiler_trust_axiom_name(name: &str) -> bool {
    matches!(
        name,
        "Lean.trustCompiler" | "Lean.ofReduceBool" | "Lean.ofReduceNat"
    )
}

fn loader_error_outcome(err: KernelError) -> KernelOutcome {
    if matches!(err.code, "kproof_io" | "olean_io") {
        KernelOutcome::Declined(err.to_string())
    } else {
        KernelOutcome::Rejected(err)
    }
}

fn enforce_kproof_compiler_axiom_gate(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    kproof_root_names: &[NameId],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    outcome: &mut KernelOutcome,
) {
    if !matches!(outcome, KernelOutcome::Accepted) || kproof_root_names.is_empty() {
        return;
    }
    let mut roots = Vec::new();
    for &name in kproof_root_names {
        if let Some(indices) = name_to_decls.get(&name) {
            roots.extend_from_slice(indices);
        }
    }
    roots.sort_unstable();
    roots.dedup();
    let used = collect_transitive_axioms_with_lazy(
        arena,
        name_to_decls,
        &roots,
        lazy_axioms,
        extra_theorems,
    );
    if let Some(ax) = used.iter().find(|a| is_compiler_trust_axiom_name(a)) {
        *outcome = KernelOutcome::Declined(format!("unsupported compiler axiom: {ax}"));
    }
}

fn disallowed_axioms_error(disallowed: &[String]) -> KernelOutcome {
    KernelOutcome::Rejected(KernelError::new(
        "DISALLOWED_AXIOM",
        format!("disallowed axiom(s): {}", disallowed.join(", ")),
    ))
}

fn unknown_decl_roots_error(missing: &[String]) -> KernelOutcome {
    KernelOutcome::Rejected(KernelError::new(
        "UNKNOWN_DECL",
        format!(
            "declaration(s) not found for --check-axioms-of: {}",
            missing.join(", ")
        ),
    ))
}

fn audit_axioms(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    outcome: &mut KernelOutcome,
) -> Option<AxiomAuditReport> {
    audit_axioms_with_lazy(
        arena,
        mode,
        kproof_root_names,
        allowed,
        check_axioms_of,
        None,
        &[],
        None,
        outcome,
    )
}

#[allow(clippy::too_many_arguments)]
fn audit_axioms_with_lazy(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    precomputed_name_to_decls: Option<&FxHashMap<NameId, Vec<usize>>>,
    outcome: &mut KernelOutcome,
) -> Option<AxiomAuditReport> {
    if allowed.is_none() && check_axioms_of.is_empty() {
        return None;
    }

    let owned_map;
    let name_to_decls = match precomputed_name_to_decls {
        Some(map) => map,
        None => {
            owned_map = build_name_to_decls(arena);
            &owned_map
        }
    };
    let (mut roots, missing_roots) = if !check_axioms_of.is_empty() {
        resolve_explicit_roots(arena, name_to_decls, check_axioms_of)
    } else if mode == RunMode::OleanAndKProof {
        let mut r = Vec::new();
        for &name in kproof_root_names {
            if let Some(indices) = name_to_decls.get(&name) {
                r.extend_from_slice(indices);
            }
        }
        (r, Vec::new())
    } else {
        ((0..arena.decls.len()).collect(), Vec::new())
    };
    roots.sort_unstable();
    roots.dedup();
    let checked_axiom_roots = roots.len();

    let used_axioms = collect_transitive_axioms_with_lazy(
        arena,
        name_to_decls,
        &roots,
        lazy_axioms,
        extra_theorems,
    );
    let disallowed_axioms = allowed.map(|allowed_list| {
        let allowed_set: HashSet<&str> = allowed_list.iter().map(String::as_str).collect();
        used_axioms
            .iter()
            .filter(|ax| !allowed_set.contains(ax.as_str()))
            .cloned()
            .collect::<Vec<_>>()
    });

    if matches!(outcome, KernelOutcome::Accepted) {
        if !missing_roots.is_empty() {
            *outcome = unknown_decl_roots_error(&missing_roots);
        } else if let Some(disallowed) = disallowed_axioms.as_deref() {
            if !disallowed.is_empty() {
                *outcome = disallowed_axioms_error(disallowed);
            }
        }
    }

    Some(AxiomAuditReport {
        used_axioms,
        disallowed_axioms,
        checked_axiom_roots,
    })
}

fn empty_audit_report(
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> Option<AxiomAuditReport> {
    if allowed.is_none() && check_axioms_of.is_empty() {
        return None;
    }
    Some(AxiomAuditReport {
        used_axioms: Vec::new(),
        disallowed_axioms: allowed.map(|_| Vec::new()),
        checked_axiom_roots: 0,
    })
}

fn build_run_label(
    mode: RunMode,
    olean_modules: &[String],
    kproof_files: &[String],
    kproof_modules: &[String],
) -> String {
    match mode {
        RunMode::Olean => olean_modules.join(","),
        RunMode::KProof => {
            if kproof_modules.len() == kproof_files.len() && !kproof_modules.is_empty() {
                kproof_modules.join(",")
            } else {
                kproof_files.join(",")
            }
        }
        RunMode::OleanAndKProof => {
            let mut parts = olean_modules.to_vec();
            if kproof_modules.len() == kproof_files.len() && !kproof_modules.is_empty() {
                parts.extend(kproof_modules.iter().cloned());
            } else {
                parts.extend(kproof_files.iter().cloned());
            }
            parts.join(",")
        }
        RunMode::Ndjson => String::new(),
    }
}

fn fail_loaded_arena(
    arena: &GlobalArena,
    mode: RunMode,
    kproof_root_names: &[NameId],
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
    err: KernelError,
) -> (KernelOutcome, CheckStats, Option<AxiomAuditReport>) {
    let stats = CheckStats {
        total_decls: arena.num_decls(),
        ..CheckStats::default()
    };
    let mut outcome = loader_error_outcome(err);
    let audit = audit_axioms(
        arena,
        mode,
        kproof_root_names,
        allowed,
        check_axioms_of,
        &mut outcome,
    );
    (outcome, stats, audit)
}

fn run_module_or_kproof_mode(cli: &CliArgs) -> ! {
    let mode = match (cli.olean_modules.is_empty(), cli.kproof_files.is_empty()) {
        (false, true) => RunMode::Olean,
        (true, false) => RunMode::KProof,
        (false, false) => RunMode::OleanAndKProof,
        (true, true) => unreachable!("NDJSON mode handled separately"),
    };
    let req_threads = cli.threads.unwrap_or(0);
    let eff_threads = effective_thread_count(req_threads);
    let policy = cli.policy.unwrap_or(if cli.olean_modules.is_empty() {
        CheckPolicy::StrictArena
    } else {
        CheckPolicy::OleanLibrary
    });
    let wall_start = Instant::now();

    let mut arena = GlobalArena::new();
    let mut load_summary: Option<ModuleClosureSummary> = None;
    let mut lazy_stats: Option<LazyRunStats> = None;
    let mut kproof_modules = Vec::with_capacity(cli.kproof_files.len());
    let mut kproof_parse_ms = 0.0f64;

    let (outcome, stats, audit) = (|| {
        if cli.lazy_proofs {
            let search = build_search_path(&cli.lean_paths);
            let wave_budget_mib = cli.wave_budget_mib.unwrap_or(DEFAULT_LAZY_WAVE_BUDGET_MIB);
            let lazy_opts = LazyLoadOptions {
                base: LoadOptions::default(),
                wave_budget_bytes: wave_budget_mib * 1024 * 1024,
                include_private: true,
            };
            let config = CheckConfig {
                num_threads: req_threads,
                policy,
                ..CheckConfig::default()
            };
            let mut session = StreamingOleanSession::new(config);
            let audit_needed = cli.allowed_axioms.is_some() || !cli.check_axioms_of.is_empty();
            let track_theorem_val_deps =
                !cli.check_axioms_of.is_empty() || !cli.kproof_files.is_empty();
            let mut axiom_tracker = (audit_needed || !cli.kproof_files.is_empty())
                .then(|| LazyAxiomTracker::new(track_theorem_val_deps));
            let mut hook_outcome: Option<KernelOutcome> = None;
            let mut partial_waves = 0usize;
            let mut partial_modules = 0usize;
            let mut partial_thms_stripped = 0usize;
            let mut partial_peak_exprs = 0usize;
            let mut partial_retained_exprs = 0usize;
            let mut partial_reclaimed_exprs = 0usize;

            let lazy_res = load_closure_lazy_with_two_phase_hooks(
                &search,
                &cli.olean_modules,
                &lazy_opts,
                req_threads,
                |wave_arena, stage| match stage {
                    LazyWaveStage::Durable(dctx) => {
                        partial_waves = dctx.wave_index + 1;
                        partial_modules += dctx.module_names.len();
                        partial_retained_exprs = wave_arena.num_exprs();
                        partial_peak_exprs = partial_peak_exprs.max(partial_retained_exprs);

                        let durable_outcome =
                            session.verify_wave_durable(wave_arena, dctx.wave_decl_start);
                        if !matches!(durable_outcome, KernelOutcome::Accepted) {
                            hook_outcome = Some(durable_outcome);
                            return Err(KernelError::new(
                                "WAVE_VERIFICATION_FAILED",
                                "streaming durable wave verification failed",
                            ));
                        }
                        Ok(())
                    }
                    LazyWaveStage::Theorems(ctx) => {
                        let wave_peak = wave_arena.num_exprs();
                        partial_peak_exprs = partial_peak_exprs.max(wave_peak);
                        partial_retained_exprs = ctx.proof_ckpt_exprs;
                        partial_reclaimed_exprs += wave_peak.saturating_sub(ctx.proof_ckpt_exprs);

                        let wave_outcome = session.verify_wave_theorems_with_extras(
                            wave_arena,
                            ctx.wave_decl_start,
                            ctx.materialized_theorem_slots,
                            ctx.extra_theorems,
                        );
                        if !matches!(wave_outcome, KernelOutcome::Accepted) {
                            hook_outcome = Some(wave_outcome);
                            return Err(KernelError::new(
                                "WAVE_VERIFICATION_FAILED",
                                "streaming theorem wave verification failed",
                            ));
                        }
                        partial_thms_stripped += ctx.materialized_theorem_slots.len();
                        if let Some(tracker) = axiom_tracker.as_mut() {
                            tracker.record_wave(wave_arena, &ctx);
                        }
                        Ok(())
                    }
                },
            );

            match lazy_res {
                Ok((loaded, sum)) => {
                    arena = loaded;
                    lazy_stats = Some(LazyRunStats {
                        modules: sum.modules,
                        waves: sum.waves,
                        wave_budget_mib,
                        total_bytes: sum.total_bytes,
                        theorems_verified_and_stripped: sum.theorems_verified_and_stripped,
                        reclaimed_exprs: sum.total_exprs_reclaimed,
                        retained_exprs: sum.retained_expr_nodes,
                        peak_exprs: sum.peak_expr_nodes,
                        discovery_time: sum.discovery_time,
                        loading_time: sum.loading_time,
                    });
                }
                Err(err) => {
                    let stats = session.stats();
                    lazy_stats = Some(LazyRunStats {
                        modules: partial_modules,
                        waves: partial_waves,
                        wave_budget_mib,
                        total_bytes: 0,
                        theorems_verified_and_stripped: partial_thms_stripped,
                        reclaimed_exprs: partial_reclaimed_exprs,
                        retained_exprs: partial_retained_exprs,
                        peak_exprs: partial_peak_exprs,
                        discovery_time: Duration::ZERO,
                        loading_time: wall_start
                            .elapsed()
                            .saturating_sub(stats.dag_time + stats.check_time),
                    });
                    let outcome = hook_outcome.unwrap_or_else(|| loader_error_outcome(err));
                    return (
                        outcome,
                        stats,
                        empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                    );
                }
            }

            let mut kproof_root_names = Vec::new();
            let mut extra_theorems = Vec::new();
            let mut outcome = KernelOutcome::Accepted;
            for path in &cli.kproof_files {
                let kproof_start = arena.num_decls();
                let (kp_stats, merge_delta) = match load_kproof_overlay_daemon(
                    Path::new(path),
                    &mut arena,
                    &mut kproof_root_names,
                ) {
                    Ok(loaded) => loaded,
                    Err(err) => {
                        outcome = loader_error_outcome(err);
                        break;
                    }
                };
                kproof_modules.push(kp_stats.header.module_name);
                kproof_parse_ms += kp_stats.parse_ms;
                let upgraded_indices: Vec<usize> = merge_delta
                    .upgraded_base_undo
                    .iter()
                    .map(|(idx, _, _)| *idx)
                    .collect();
                if let Err(err) =
                    topo_sort_arena_range_with_upgrades(&mut arena, kproof_start, &upgraded_indices)
                {
                    outcome = KernelOutcome::Rejected(err);
                    break;
                }
                let kp_outcome = session.verify_wave_with_extras_and_policy(
                    &arena,
                    kproof_start,
                    &upgraded_indices,
                    &merge_delta.extra_theorems,
                    CheckPolicy::StrictArena,
                );
                extra_theorems.extend(merge_delta.extra_theorems);
                if !matches!(kp_outcome, KernelOutcome::Accepted) {
                    outcome = kp_outcome;
                    break;
                }
            }

            let need_name_map = !kproof_root_names.is_empty()
                || cli.allowed_axioms.is_some()
                || !cli.check_axioms_of.is_empty();
            let name_to_decls = need_name_map.then(|| build_name_to_decls(&arena));
            if let Some(ref map) = name_to_decls {
                enforce_kproof_compiler_axiom_gate(
                    &arena,
                    map,
                    &kproof_root_names,
                    axiom_tracker.as_ref(),
                    &extra_theorems,
                    &mut outcome,
                );
            }
            let audit = audit_axioms_with_lazy(
                &arena,
                mode,
                &kproof_root_names,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                axiom_tracker.as_ref(),
                &extra_theorems,
                name_to_decls.as_ref(),
                &mut outcome,
            );
            return (outcome, session.stats(), audit);
        }

        if !cli.olean_modules.is_empty() {
            let search = build_search_path(&cli.lean_paths);
            let load_res: Result<(GlobalArena, ModuleClosureSummary), KernelError> =
                if cli.public_only {
                    load_module_closure_parallel(
                        &search,
                        &cli.olean_modules,
                        LoadOptions::default(),
                        req_threads,
                    )
                } else {
                    load_module_closure_with_private(
                        &search,
                        &cli.olean_modules,
                        LoadOptions::default(),
                        req_threads,
                    )
                    .map(|(loaded, priv_summary)| (loaded, priv_summary.base))
                };
            match load_res {
                Ok((loaded, summary)) => {
                    arena = loaded;
                    load_summary = Some(summary);
                }
                Err(err) => {
                    return (
                        loader_error_outcome(err),
                        CheckStats::default(),
                        empty_audit_report(cli.allowed_axioms.as_deref(), &cli.check_axioms_of),
                    );
                }
            }
        }

        let mut kproof_root_names = Vec::new();
        if mode == RunMode::OleanAndKProof {
            // Layered policy: verify base `.olean` closure under `policy` (default `OleanLibrary`),
            // then strictly verify every untrusted `.kproof` delta declaration and upgraded base
            // theorem under `CheckPolicy::StrictArena`.
            if let Err(err) = topo_sort_olean_arena(&mut arena) {
                return fail_loaded_arena(
                    &arena,
                    mode,
                    &kproof_root_names,
                    cli.allowed_axioms.as_deref(),
                    &cli.check_axioms_of,
                    err,
                );
            }
            let base_config = CheckConfig {
                num_threads: req_threads,
                policy,
                ..CheckConfig::default()
            };
            let (session_res, base_stats) = IncrementalCheckSession::new(&arena, base_config);
            let mut session = match session_res {
                Ok(s) => s,
                Err(mut base_outcome) => {
                    let audit = audit_axioms(
                        &arena,
                        mode,
                        &kproof_root_names,
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        &mut base_outcome,
                    );
                    return (base_outcome, base_stats, audit);
                }
            };

            let base_decl_len = arena.num_decls();
            let mut all_upgraded_indices: Vec<usize> = Vec::new();
            let mut all_extra_theorems: Vec<Decl> = Vec::new();
            for path in &cli.kproof_files {
                match load_kproof_overlay_daemon(
                    Path::new(path),
                    &mut arena,
                    &mut kproof_root_names,
                ) {
                    Ok((kp_stats, merge_delta)) => {
                        kproof_modules.push(kp_stats.header.module_name);
                        kproof_parse_ms += kp_stats.parse_ms;
                        for (idx, _, _) in merge_delta.upgraded_base_undo {
                            if idx < base_decl_len && !all_upgraded_indices.contains(&idx) {
                                all_upgraded_indices.push(idx);
                            }
                        }
                        all_extra_theorems.extend(merge_delta.extra_theorems);
                    }
                    Err(err) => {
                        return fail_loaded_arena(
                            &arena,
                            mode,
                            &kproof_root_names,
                            cli.allowed_axioms.as_deref(),
                            &cli.check_axioms_of,
                            err,
                        );
                    }
                }
            }

            if let Err(err) = topo_sort_arena_range_with_upgrades(
                &mut arena,
                base_decl_len,
                &all_upgraded_indices,
            ) {
                return fail_loaded_arena(
                    &arena,
                    mode,
                    &kproof_root_names,
                    cli.allowed_axioms.as_deref(),
                    &cli.check_axioms_of,
                    err,
                );
            }

            let (mut outcome, delta_stats) = session.check_delta_with_policy(
                &arena,
                req_threads,
                &all_extra_theorems,
                &all_upgraded_indices,
                CheckPolicy::StrictArena,
            );
            let stats = CheckStats {
                total_decls: arena.num_decls(),
                safe_checked: base_stats.safe_checked + delta_stats.safe_checked,
                inductive_blocks: base_stats.inductive_blocks + delta_stats.inductive_blocks,
                unsafe_skipped: base_stats.unsafe_skipped + delta_stats.unsafe_skipped,
                trust_axioms: base_stats.trust_axioms + delta_stats.trust_axioms,
                dag_nodes: base_stats.dag_nodes + delta_stats.dag_nodes,
                dag_edges: base_stats.dag_edges + delta_stats.dag_edges,
                ideal_weighted_speedup: delta_stats
                    .ideal_weighted_speedup
                    .max(base_stats.ideal_weighted_speedup),
                dag_time: base_stats.dag_time + delta_stats.dag_time,
                check_time: base_stats.check_time + delta_stats.check_time,
                cache_stats: session.cache_stats(),
            };
            let name_to_decls = build_name_to_decls(&arena);
            enforce_kproof_compiler_axiom_gate(
                &arena,
                &name_to_decls,
                &kproof_root_names,
                None,
                &all_extra_theorems,
                &mut outcome,
            );
            let audit = audit_axioms_with_lazy(
                &arena,
                mode,
                &kproof_root_names,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                None,
                &all_extra_theorems,
                Some(&name_to_decls),
                &mut outcome,
            );
            return (outcome, stats, audit);
        }

        for path in &cli.kproof_files {
            match load_kproof_overlay(Path::new(path), &mut arena, &mut kproof_root_names) {
                Ok(kp_stats) => {
                    kproof_modules.push(kp_stats.header.module_name);
                    kproof_parse_ms += kp_stats.parse_ms;
                }
                Err(err) => {
                    return fail_loaded_arena(
                        &arena,
                        mode,
                        &kproof_root_names,
                        cli.allowed_axioms.as_deref(),
                        &cli.check_axioms_of,
                        err,
                    );
                }
            }
        }

        if let Err(err) = topo_sort_olean_arena(&mut arena) {
            return fail_loaded_arena(
                &arena,
                mode,
                &kproof_root_names,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
                err,
            );
        }

        let config = CheckConfig {
            num_threads: req_threads,
            policy,
            ..CheckConfig::default()
        };
        let (mut outcome, stats) = check_arena_with_config(&arena, config);
        let audit = audit_axioms(
            &arena,
            mode,
            &kproof_root_names,
            cli.allowed_axioms.as_deref(),
            &cli.check_axioms_of,
            &mut outcome,
        );
        (outcome, stats, audit)
    })();

    let label = build_run_label(mode, &cli.olean_modules, &cli.kproof_files, &kproof_modules);
    let report = RunReport {
        mode,
        label: &label,
        modules: &cli.olean_modules,
        kproof_files: &cli.kproof_files,
        kproof_modules: &kproof_modules,
        kproof_parse_ms,
        threads: eff_threads,
        policy,
        load_summary: load_summary.as_ref(),
        lazy_stats: lazy_stats.as_ref(),
        stats: &stats,
        total_wall: wall_start.elapsed(),
        rss_mib: peak_rss_mib(),
        outcome: &outcome,
        allowed_axioms: cli.allowed_axioms.as_deref(),
        used_axioms: audit.as_ref().map(|a| a.used_axioms.as_slice()),
        disallowed_axioms: audit.as_ref().and_then(|a| a.disallowed_axioms.as_deref()),
        checked_axiom_roots: audit.as_ref().map(|a| a.checked_axiom_roots),
    };
    finish_run(cli, &report);
}

fn check_ndjson_bytes_for_audit(
    bytes: &[u8],
    config: CheckConfig,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> (KernelOutcome, CheckStats, Option<AxiomAuditReport>) {
    if bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
    {
        return (
            KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
            CheckStats::default(),
            empty_audit_report(allowed, check_axioms_of),
        );
    }
    match parse_ndjson(bytes) {
        Ok(arena) => {
            let (mut outcome, stats) = check_arena_with_config(&arena, config);
            let audit = audit_axioms(
                &arena,
                RunMode::Ndjson,
                &[],
                allowed,
                check_axioms_of,
                &mut outcome,
            );
            (outcome, stats, audit)
        }
        Err(e) if e.code == "UNIMPLEMENTED" => (
            KernelOutcome::Declined(e.detail),
            CheckStats::default(),
            empty_audit_report(allowed, check_axioms_of),
        ),
        Err(e) => (
            KernelOutcome::Rejected(e),
            CheckStats::default(),
            empty_audit_report(allowed, check_axioms_of),
        ),
    }
}

fn check_ndjson_file_for_audit(
    path: &str,
    config: CheckConfig,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> (KernelOutcome, CheckStats, Option<AxiomAuditReport>) {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            return (
                KernelOutcome::Declined(format!("cannot open {path}: {e}")),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
            );
        }
    };
    let meta = match file.metadata() {
        Ok(m) => m,
        Err(e) => {
            return (
                KernelOutcome::Declined(format!("metadata error {path}: {e}")),
                CheckStats::default(),
                empty_audit_report(allowed, check_axioms_of),
            );
        }
    };
    if meta.len() == 0 {
        return (
            KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty file")),
            CheckStats::default(),
            empty_audit_report(allowed, check_axioms_of),
        );
    }
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    if let Err(e) = BufReader::new(file).read_to_end(&mut bytes) {
        return (
            KernelOutcome::Declined(format!("read error {path}: {e}")),
            CheckStats::default(),
            empty_audit_report(allowed, check_axioms_of),
        );
    }
    check_ndjson_bytes_for_audit(&bytes, config, allowed, check_axioms_of)
}

fn name_needs_formatted_fallback(arena: &GlobalArena, mut nid: NameId) -> bool {
    if nid == NameId::ANONYMOUS {
        return true;
    }
    loop {
        match arena.names.get(nid.0 as usize) {
            Some(NameNode::Anonymous) => return false,
            Some(NameNode::Num { .. }) | None => return true,
            Some(NameNode::Str { parent, s }) => {
                if s.is_empty() || s.contains('.') {
                    return true;
                }
                nid = *parent;
            }
        }
    }
}

const SANITIZED_KPROOF_IO_ERROR: &str = "kproof_io: failed to access kproof file";

fn canonicalize_kproof_roots(raw_roots: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut canonical = Vec::with_capacity(raw_roots.len());
    for raw in raw_roots {
        if raw.is_empty() || raw.trim().is_empty() || raw.as_bytes().contains(&0) {
            return Err("--kproof-root requires a non-empty directory path".to_string());
        }
        let canon = std::fs::canonicalize(Path::new(raw))
            .map_err(|e| format!("invalid --kproof-root {raw:?}: {e}"))?;
        let meta =
            std::fs::metadata(&canon).map_err(|e| format!("invalid --kproof-root {raw:?}: {e}"))?;
        if !meta.is_dir() {
            return Err(format!("--kproof-root is not a directory: {raw:?}"));
        }
        if !canonical.iter().any(|existing| existing == &canon) {
            canonical.push(canon);
        }
    }
    Ok(canonical)
}

#[cfg(windows)]
fn windows_prefixes_equal(a: std::path::Prefix<'_>, b: std::path::Prefix<'_>) -> bool {
    use std::path::Prefix;
    match (a, b) {
        (Prefix::Disk(x) | Prefix::VerbatimDisk(x), Prefix::Disk(y) | Prefix::VerbatimDisk(y)) => {
            x.eq_ignore_ascii_case(&y)
        }
        (
            Prefix::UNC(s1, sh1) | Prefix::VerbatimUNC(s1, sh1),
            Prefix::UNC(s2, sh2) | Prefix::VerbatimUNC(s2, sh2),
        ) => {
            s1.to_string_lossy()
                .eq_ignore_ascii_case(&s2.to_string_lossy())
                && sh1
                    .to_string_lossy()
                    .eq_ignore_ascii_case(&sh2.to_string_lossy())
        }
        _ => a == b,
    }
}

/// Check whether `canon_path` is strictly contained within `canon_root` (never equal to
/// `canon_root` itself and immune to sibling prefix collisions such as `/root_evil`).
/// Handles Windows `\\?\` verbatim disk/UNC prefixes returned by `std::fs::canonicalize`.
fn canonical_path_within_root(canon_path: &Path, canon_root: &Path) -> bool {
    #[cfg(windows)]
    {
        let mut p_it = canon_path.components();
        let mut r_it = canon_root.components();
        for r_comp in r_it.by_ref() {
            let Some(p_comp) = p_it.next() else {
                return false;
            };
            let matched = match (p_comp, r_comp) {
                (Component::Prefix(p1), Component::Prefix(p2)) => {
                    windows_prefixes_equal(p1.kind(), p2.kind())
                }
                _ => p_comp == r_comp,
            };
            if !matched {
                return false;
            }
        }
        p_it.next().is_some()
    }
    #[cfg(not(windows))]
    {
        canon_path.starts_with(canon_root) && canon_path != canon_root
    }
}

fn resolve_daemon_kproof_path(
    raw: &str,
    kproof_roots: &[PathBuf],
) -> Result<PathBuf, &'static str> {
    if raw.is_empty() || raw.as_bytes().contains(&0) {
        return Err(SANITIZED_KPROOF_IO_ERROR);
    }
    let req_path = Path::new(raw);
    if kproof_roots.is_empty() {
        return Ok(req_path.to_path_buf());
    }

    let mut has_prefix_or_root = false;
    for comp in req_path.components() {
        match comp {
            Component::ParentDir => return Err(SANITIZED_KPROOF_IO_ERROR),
            Component::Prefix(_) | Component::RootDir => has_prefix_or_root = true,
            Component::CurDir | Component::Normal(_) => {}
        }
    }

    if req_path.is_absolute() {
        let canon = std::fs::canonicalize(req_path).map_err(|_| SANITIZED_KPROOF_IO_ERROR)?;
        if kproof_roots
            .iter()
            .any(|root| canonical_path_within_root(&canon, root))
            && std::fs::metadata(&canon).is_ok_and(|m| m.is_file())
        {
            return Ok(canon);
        }
        return Err(SANITIZED_KPROOF_IO_ERROR);
    }

    if has_prefix_or_root {
        return Err(SANITIZED_KPROOF_IO_ERROR);
    }

    for root in kproof_roots {
        let candidate = root.join(req_path);
        if let Ok(canon) = std::fs::canonicalize(&candidate) {
            if canonical_path_within_root(&canon, root)
                && std::fs::metadata(&canon).is_ok_and(|m| m.is_file())
            {
                return Ok(canon);
            }
        }
    }

    if let Ok(canon) = std::fs::canonicalize(req_path) {
        if kproof_roots
            .iter()
            .any(|root| canonical_path_within_root(&canon, root))
            && std::fs::metadata(&canon).is_ok_and(|m| m.is_file())
        {
            return Ok(canon);
        }
    }

    Err(SANITIZED_KPROOF_IO_ERROR)
}

fn clamp_daemon_request_threads(requested: Option<usize>, ceiling: usize) -> usize {
    let max_threads = ceiling.max(1);
    requested.unwrap_or(max_threads).clamp(1, max_threads)
}

struct KProofDaemonBackend {
    arena: GlobalArena,
    base_ckpt: ArenaCheckpoint,
    session: IncrementalCheckSession,
    default_threads: usize,
    default_allowed_axioms: Option<Vec<String>>,
    default_check_axioms_of: Vec<String>,
    kproof_roots: Vec<PathBuf>,
    base_name_to_decls: FxHashMap<NameId, Vec<usize>>,
    base_special_formatted_names: FxHashMap<String, Vec<usize>>,
    base_extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>>,
    visited_decl_gen: Vec<u32>,
    visited_expr_gen: Vec<u32>,
    audit_gen: u32,
    pending_merge_delta: Option<ReexportMergeDelta>,
}

impl KProofDaemonBackend {
    fn new(
        arena: GlobalArena,
        session: IncrementalCheckSession,
        default_threads: usize,
        default_allowed_axioms: Option<Vec<String>>,
        default_check_axioms_of: Vec<String>,
        kproof_roots: Vec<PathBuf>,
    ) -> Self {
        let base_ckpt = arena.checkpoint();
        let base_name_to_decls = build_name_to_decls(&arena);
        let mut base_special_formatted_names: FxHashMap<String, Vec<usize>> = FxHashMap::default();
        for (idx, decl) in arena.decls.iter().enumerate() {
            let nid = decl.name();
            if name_needs_formatted_fallback(&arena, nid) {
                base_special_formatted_names
                    .entry(arena.format_name(nid))
                    .or_default()
                    .push(idx);
            }
        }
        let mut base_extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> =
            FxHashMap::default();
        for extra in &arena.extra_theorems {
            if let Decl::Theorem { name, ty, val, .. } = extra {
                base_extra_theorems_by_name
                    .entry(*name)
                    .or_default()
                    .push((*ty, *val));
            }
        }
        let visited_decl_gen = vec![0u32; arena.decls.len()];
        let visited_expr_gen = vec![0u32; arena.expr_hot.len()];
        Self {
            arena,
            base_ckpt,
            session,
            default_threads,
            default_allowed_axioms,
            default_check_axioms_of,
            kproof_roots,
            base_name_to_decls,
            base_special_formatted_names,
            base_extra_theorems_by_name,
            visited_decl_gen,
            visited_expr_gen,
            audit_gen: 0,
            pending_merge_delta: None,
        }
    }

    fn next_audit_gen(&mut self) -> u32 {
        self.audit_gen = self.audit_gen.wrapping_add(1);
        if self.audit_gen == 0 {
            self.visited_decl_gen.fill(0);
            self.visited_expr_gen.fill(0);
            self.audit_gen = 1;
        }
        if self.visited_decl_gen.len() < self.arena.decls.len() {
            self.visited_decl_gen.resize(self.arena.decls.len(), 0);
        }
        if self.visited_expr_gen.len() < self.arena.expr_hot.len() {
            self.visited_expr_gen.resize(self.arena.expr_hot.len(), 0);
        }
        self.audit_gen
    }

    fn lookup_decls_by_name(
        &self,
        delta_name_to_decls: &FxHashMap<NameId, Vec<usize>>,
        name: NameId,
        out: &mut Vec<usize>,
    ) {
        if let Some(indices) = self.base_name_to_decls.get(&name) {
            out.extend_from_slice(indices);
        }
        if let Some(indices) = delta_name_to_decls.get(&name) {
            out.extend_from_slice(indices);
        }
    }

    fn resolve_daemon_roots(
        &self,
        delta_name_to_decls: &FxHashMap<NameId, Vec<usize>>,
        delta_special_formatted_names: &FxHashMap<String, Vec<usize>>,
        targets: &[String],
    ) -> (Vec<usize>, Vec<String>) {
        let mut roots = Vec::new();
        let mut missing = Vec::new();

        for target in targets {
            let before = roots.len();
            if !target.is_empty() && target != "[anonymous]" {
                let parts: Vec<&str> = target.split('.').collect();
                if let Some(nid) = self.arena.lookup_name_path(&parts) {
                    if self.arena.format_name(nid) == *target {
                        self.lookup_decls_by_name(delta_name_to_decls, nid, &mut roots);
                    }
                }
            }
            // Also check O(1) pre-indexed special-formatted names (numeric/dotted/anonymous) in
            // base and delta so collisions with normal-segment names are never missed and
            // missing/misspelled roots never scan the preloaded base.
            if let Some(entries) = self.base_special_formatted_names.get(target.as_str()) {
                roots.extend_from_slice(entries);
            }
            if let Some(entries) = delta_special_formatted_names.get(target.as_str()) {
                roots.extend_from_slice(entries);
            }
            if roots.len() == before {
                missing.push(target.clone());
            }
        }

        (roots, missing)
    }

    fn collect_incremental_axioms(
        &mut self,
        wk: &WellKnownNames,
        delta_name_to_decls: &FxHashMap<NameId, Vec<usize>>,
        delta_extra_theorems_by_name: &FxHashMap<NameId, Vec<(ExprId, ExprId)>>,
        roots: &[usize],
    ) -> Vec<String> {
        let gen = self.next_audit_gen();
        let arena = &self.arena;
        let base_map = &self.base_name_to_decls;
        let base_extras = &self.base_extra_theorems_by_name;
        collect_transitive_axioms_core(
            arena,
            wk,
            roots,
            None,
            &mut self.visited_decl_gen,
            &mut self.visited_expr_gen,
            gen,
            |name, push| {
                for map in [base_map, delta_name_to_decls] {
                    if let Some(indices) = map.get(&name) {
                        for &idx in indices {
                            push(idx);
                        }
                    }
                }
            },
            |name, push| {
                for map in [base_extras, delta_extra_theorems_by_name] {
                    if let Some(extras) = map.get(&name) {
                        for &(extra_ty, extra_val) in extras {
                            push(extra_ty, extra_val);
                        }
                    }
                }
            },
        )
    }

    fn audit_daemon_axioms(
        &mut self,
        kproof_root_names: &[NameId],
        req_allowed: Option<&[String]>,
        req_roots: Option<&[String]>,
        extra_theorems: &[Decl],
        outcome: &mut KernelOutcome,
    ) -> (Vec<String>, Vec<String>) {
        let base_decls = self.base_ckpt.decls_len;
        let mut delta_name_to_decls: FxHashMap<NameId, Vec<usize>> = FxHashMap::default();
        let mut delta_special_formatted_names: FxHashMap<String, Vec<usize>> = FxHashMap::default();
        for (off, decl) in self.arena.decls[base_decls..].iter().enumerate() {
            let nid = decl.name();
            delta_name_to_decls
                .entry(nid)
                .or_default()
                .push(base_decls + off);
            if name_needs_formatted_fallback(&self.arena, nid) {
                delta_special_formatted_names
                    .entry(self.arena.format_name(nid))
                    .or_default()
                    .push(base_decls + off);
            }
        }

        let mut delta_extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> =
            FxHashMap::default();
        for extra in extra_theorems {
            if let Decl::Theorem { name, ty, val, .. } = extra {
                delta_extra_theorems_by_name
                    .entry(*name)
                    .or_default()
                    .push((*ty, *val));
            }
        }

        if matches!(req_roots, Some([])) {
            if matches!(outcome, KernelOutcome::Accepted) {
                *outcome = KernelOutcome::Rejected(KernelError::new(
                    "INVALID_AXIOM_ROOTS",
                    "empty roots array is not allowed in daemon audit request",
                ));
            }
            return (Vec::new(), Vec::new());
        }

        let mut kproof_roots = Vec::new();
        let mut seen_kproof_names = HashSet::with_capacity(kproof_root_names.len());
        for &nid in kproof_root_names {
            if seen_kproof_names.insert(nid) {
                self.lookup_decls_by_name(&delta_name_to_decls, nid, &mut kproof_roots);
            }
        }
        kproof_roots.sort_unstable();
        kproof_roots.dedup();

        let (mut roots, mut missing_roots, roots_cover_all_kproof) =
            if self.default_allowed_axioms.is_some() {
                // Server `--allowed-axioms` is a mandatory ceiling: ALWAYS audit
                // `kproof_root_names ∪ default_check_axioms_of`. Client `req.roots` may only
                // extend (union) this set for additional inspection — never replace or narrow it.
                let mut r = kproof_roots.clone();
                let mut m = Vec::new();
                if !self.default_check_axioms_of.is_empty() {
                    let defaults = self.default_check_axioms_of.clone();
                    let (dr, dm) = self.resolve_daemon_roots(
                        &delta_name_to_decls,
                        &delta_special_formatted_names,
                        &defaults,
                    );
                    r.extend(dr);
                    m.extend(dm);
                }
                if let Some(explicit) = req_roots {
                    let (er, em) = self.resolve_daemon_roots(
                        &delta_name_to_decls,
                        &delta_special_formatted_names,
                        explicit,
                    );
                    r.extend(er);
                    m.extend(em);
                }
                (r, m, true)
            } else if !self.default_check_axioms_of.is_empty() {
                // Server CLI `--check-axioms-of` targets are mandatory and cannot be dropped by
                // client `req.roots`; non-empty client roots are unioned on top.
                let defaults = self.default_check_axioms_of.clone();
                let (mut r, mut m) = self.resolve_daemon_roots(
                    &delta_name_to_decls,
                    &delta_special_formatted_names,
                    &defaults,
                );
                if let Some(explicit) = req_roots {
                    let (er, em) = self.resolve_daemon_roots(
                        &delta_name_to_decls,
                        &delta_special_formatted_names,
                        explicit,
                    );
                    r.extend(er);
                    m.extend(em);
                }
                (r, m, false)
            } else if let Some(explicit) = req_roots {
                let (r, m) = self.resolve_daemon_roots(
                    &delta_name_to_decls,
                    &delta_special_formatted_names,
                    explicit,
                );
                (r, m, false)
            } else {
                (kproof_roots.clone(), Vec::new(), true)
            };
        missing_roots.sort();
        missing_roots.dedup();
        roots.sort_unstable();
        roots.dedup();

        let wk = WellKnownNames::from_arena(&self.arena);
        let used_axioms = self.collect_incremental_axioms(
            &wk,
            &delta_name_to_decls,
            &delta_extra_theorems_by_name,
            &roots,
        );

        // Server CLI `--allowed-axioms` is an un-widenable security ceiling: client requests may
        // only narrow (intersect) it, never add axioms outside the server whitelist.
        let effective_allowed: Option<Vec<String>> =
            match (self.default_allowed_axioms.as_deref(), req_allowed) {
                (Some(server), Some(client)) => {
                    let server_set: HashSet<&str> = server.iter().map(String::as_str).collect();
                    Some(
                        client
                            .iter()
                            .filter(|ax| server_set.contains(ax.as_str()))
                            .cloned()
                            .collect(),
                    )
                }
                (Some(server), None) => Some(server.to_vec()),
                (None, Some(client)) => Some(client.to_vec()),
                (None, None) => None,
            };
        let disallowed_axioms = effective_allowed
            .as_deref()
            .map(|allowed_list| {
                let allowed_set: HashSet<&str> = allowed_list.iter().map(String::as_str).collect();
                used_axioms
                    .iter()
                    .filter(|ax| !allowed_set.contains(ax.as_str()))
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        // Incremental O(delta) compiler-trust axiom gate: ensure no unaudited `.kproof`
        // declaration can smuggle `Lean.trustCompiler` / `Lean.ofReduceBool` / `Lean.ofReduceNat`
        // (even when `req.roots` selects a clean base declaration) without scanning the base arena.
        // Compiler axioms reachable ONLY from non-kproof extra roots (`req.roots` /
        // `default_check_axioms_of`) must NOT pre-empt `UNKNOWN_DECL` / `DISALLOWED_AXIOM`,
        // matching one-shot CLI `enforce_kproof_compiler_axiom_gate`.
        if matches!(outcome, KernelOutcome::Accepted) {
            let roots_eq_kproof = roots == kproof_roots;
            let kproof_compiler_ax = if kproof_roots.is_empty() {
                None
            } else if roots_eq_kproof {
                used_axioms
                    .iter()
                    .find(|a| is_compiler_trust_axiom_name(a))
                    .cloned()
            } else if roots_cover_all_kproof
                && !used_axioms.iter().any(|a| is_compiler_trust_axiom_name(a))
            {
                None
            } else {
                let kp_used = self.collect_incremental_axioms(
                    &wk,
                    &delta_name_to_decls,
                    &delta_extra_theorems_by_name,
                    &kproof_roots,
                );
                kp_used
                    .iter()
                    .find(|a| is_compiler_trust_axiom_name(a))
                    .cloned()
            };

            if let Some(ax) = kproof_compiler_ax {
                *outcome = KernelOutcome::Declined(format!("unsupported compiler axiom: {ax}"));
            } else if !missing_roots.is_empty() {
                *outcome = unknown_decl_roots_error(&missing_roots);
            } else if !disallowed_axioms.is_empty() {
                *outcome = disallowed_axioms_error(&disallowed_axioms);
            } else if let Some(ax) = used_axioms.iter().find(|a| is_compiler_trust_axiom_name(a)) {
                *outcome = KernelOutcome::Declined(format!("unsupported compiler axiom: {ax}"));
            }
        }

        (used_axioms, disallowed_axioms)
    }
}

impl DaemonBackend for KProofDaemonBackend {
    fn check_kproof(&mut self, req: &CheckRequest) -> CheckResponse {
        let started = Instant::now();
        let resolved_path = match resolve_daemon_kproof_path(&req.kproof, &self.kproof_roots) {
            Ok(p) => p,
            Err(sanitized) => {
                let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                return CheckResponse {
                    outcome: CheckOutcome::Error,
                    decls: 0,
                    elapsed_ms,
                    parse_ms: 0,
                    used_axioms: Vec::new(),
                    disallowed_axioms: Vec::new(),
                    error: Some(sanitized.to_string()),
                };
            }
        };

        let mut kproof_root_names = Vec::new();
        let (kp_stats, merge_delta) = match load_kproof_overlay_daemon(
            &resolved_path,
            &mut self.arena,
            &mut kproof_root_names,
        ) {
            Ok(loaded) => loaded,
            Err(err) => {
                let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                let (outcome, error_msg) = if err.code == "kproof_io" {
                    (CheckOutcome::Error, SANITIZED_KPROOF_IO_ERROR.to_string())
                } else if err.code == "kproof_limit"
                    && !self.kproof_roots.is_empty()
                    && (err.detail.contains("file size") || err.detail.contains("file grew"))
                {
                    (
                        CheckOutcome::Rejected,
                        "kproof_limit: kproof file exceeds maximum size limit".to_string(),
                    )
                } else {
                    (CheckOutcome::Rejected, err.to_string())
                };
                return CheckResponse {
                    outcome,
                    decls: 0,
                    elapsed_ms,
                    parse_ms: 0,
                    used_axioms: Vec::new(),
                    disallowed_axioms: Vec::new(),
                    error: Some(error_msg),
                };
            }
        };

        let decls = kp_stats.constants as u64;
        let parse_ms = json_non_neg_f64(kp_stats.parse_ms).round() as u64;
        let extra_theorems = merge_delta.extra_theorems.clone();
        let upgraded_indices: Vec<usize> = merge_delta
            .upgraded_base_undo
            .iter()
            .map(|(idx, _, _)| *idx)
            .collect();
        self.pending_merge_delta = Some(merge_delta);

        if let Err(err) = topo_sort_arena_range_with_upgrades(
            &mut self.arena,
            self.base_ckpt.decls_len,
            &upgraded_indices,
        ) {
            let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            return CheckResponse {
                outcome: CheckOutcome::Rejected,
                decls,
                elapsed_ms,
                parse_ms,
                used_axioms: Vec::new(),
                disallowed_axioms: Vec::new(),
                error: Some(err.to_string()),
            };
        }

        let req_threads = clamp_daemon_request_threads(req.threads, self.default_threads);
        let (mut kernel_outcome, _stats) = self.session.check_delta_with_policy(
            &self.arena,
            req_threads,
            &extra_theorems,
            &upgraded_indices,
            CheckPolicy::StrictArena,
        );

        let (used_axioms, disallowed_axioms) = self.audit_daemon_axioms(
            &kproof_root_names,
            req.allowed_axioms.as_deref(),
            req.roots.as_deref(),
            &extra_theorems,
            &mut kernel_outcome,
        );

        let (outcome, error) = match kernel_outcome {
            KernelOutcome::Accepted => (CheckOutcome::Accepted, None),
            KernelOutcome::Rejected(err) => (CheckOutcome::Rejected, Some(err.to_string())),
            KernelOutcome::Declined(reason) => (CheckOutcome::Declined, Some(reason)),
        };
        let elapsed_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;

        CheckResponse {
            outcome,
            decls,
            elapsed_ms,
            parse_ms,
            used_axioms,
            disallowed_axioms,
            error,
        }
    }

    fn rollback_after_check(&mut self) {
        if let Some(mut delta) = self.pending_merge_delta.take() {
            delta.restore_base(&mut self.arena);
        }
        // Upgraded-axiom requests bypass `session_cache` in `check_delta`, so the verified
        // base cache `< base_decl_len` is never polluted and never needs a full base wipe.
        self.session.rollback_delta(None);
        self.arena.rollback(self.base_ckpt);
        self.visited_decl_gen.truncate(self.base_ckpt.decls_len);
        self.visited_expr_gen.truncate(self.base_ckpt.exprs_len);
        let max_decl_cap = self
            .base_ckpt
            .decls_len
            .saturating_mul(2)
            .saturating_add(65_536);
        if self.visited_decl_gen.capacity() > max_decl_cap {
            self.visited_decl_gen.shrink_to(self.base_ckpt.decls_len);
        }
        let max_expr_cap = self
            .base_ckpt
            .exprs_len
            .saturating_mul(2)
            .saturating_add(65_536);
        if self.visited_expr_gen.capacity() > max_expr_cap {
            self.visited_expr_gen.shrink_to(self.base_ckpt.exprs_len);
        }
    }
}

fn run_serve_kproof_mode(cli: &CliArgs) -> ! {
    let kproof_roots = match canonicalize_kproof_roots(&cli.kproof_roots) {
        Ok(roots) => roots,
        Err(msg) => {
            eprintln!("error: {msg}");
            process::exit(2);
        }
    };
    let hw_threads = effective_thread_count(0).max(1);
    let eff_threads = effective_thread_count(cli.threads.unwrap_or(0)).clamp(1, hw_threads);
    let policy = cli.policy.unwrap_or(if cli.olean_modules.is_empty() {
        CheckPolicy::StrictArena
    } else {
        CheckPolicy::OleanLibrary
    });
    let preload_start = Instant::now();

    let mut arena = GlobalArena::new();
    let mut load_summary: Option<ModuleClosureSummary> = None;
    if !cli.olean_modules.is_empty() {
        let search = build_search_path(&cli.lean_paths);
        let load_res: Result<(GlobalArena, ModuleClosureSummary), KernelError> = if cli.public_only
        {
            load_module_closure_parallel(
                &search,
                &cli.olean_modules,
                LoadOptions::default(),
                eff_threads,
            )
        } else {
            load_module_closure_with_private(
                &search,
                &cli.olean_modules,
                LoadOptions::default(),
                eff_threads,
            )
            .map(|(loaded, priv_summary)| (loaded, priv_summary.base))
        };
        match load_res {
            Ok((loaded, summary)) => {
                arena = loaded;
                load_summary = Some(summary);
            }
            Err(err) => {
                exit_for_outcome(&loader_error_outcome(err));
            }
        }
    }

    if let Err(err) = topo_sort_olean_arena(&mut arena) {
        exit_for_outcome(&KernelOutcome::Rejected(err));
    }

    let config = CheckConfig {
        num_threads: eff_threads,
        policy,
        ..CheckConfig::default()
    };
    let (session_res, base_stats) = IncrementalCheckSession::new(&arena, config);
    let session = match session_res {
        Ok(s) => s,
        Err(outcome) => exit_for_outcome(&outcome),
    };

    if cli.stats {
        eprintln!(
            "[fast-lean-kernel] daemon ready | base_modules=[{}] base_decls={} policy={:?} threads={} preload={:.3}s rss={:.1}MiB",
            cli.olean_modules.join(","),
            base_stats.total_decls,
            policy,
            eff_threads,
            preload_start.elapsed().as_secs_f64(),
            peak_rss_mib(),
        );
        if let Some(load) = &load_summary {
            eprintln!(
                "  preload: modules={} bytes={} exprs={} elapsed={:.3}s",
                load.modules,
                load.total_bytes,
                load.expr_nodes,
                load.elapsed.as_secs_f64(),
            );
        }
    }

    let mut backend = KProofDaemonBackend::new(
        arena,
        session,
        eff_threads,
        cli.allowed_axioms.clone(),
        cli.check_axioms_of.clone(),
        kproof_roots,
    );

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut stdout_lock = stdout.lock();
    match serve_stdio(stdin.lock(), &mut stdout_lock, &mut backend) {
        Ok(summary) => {
            if cli.stats {
                let cache = backend.session.cache_stats();
                eprintln!(
                    "[fast-lean-kernel] daemon exit | requests={} accepted={} rejected={} declined={} errors={} uptime_ms={} cache_hits={} cache_misses={} rss={:.1}MiB",
                    summary.requests,
                    summary.accepted,
                    summary.rejected,
                    summary.declined,
                    summary.errors,
                    summary.uptime_ms,
                    cache.hits,
                    cache.misses,
                    peak_rss_mib(),
                );
            }
            process::exit(0);
        }
        Err(err) => {
            eprintln!("I/O error in --serve-kproof: {err}");
            process::exit(2);
        }
    }
}

fn read_ndjson_from_reader<R: Read>(
    reader: &mut R,
    config: CheckConfig,
    audit_needed: bool,
    allowed: Option<&[String]>,
    check_axioms_of: &[String],
) -> (KernelOutcome, CheckStats, Option<AxiomAuditReport>) {
    let mut buf = Vec::new();
    if let Err(e) = reader.read_to_end(&mut buf) {
        return (
            KernelOutcome::Declined(format!("I/O error reading stdin: {e}")),
            CheckStats::default(),
            empty_audit_report(allowed, check_axioms_of),
        );
    }
    if audit_needed {
        check_ndjson_bytes_for_audit(&buf, config, allowed, check_axioms_of)
    } else {
        let (outcome, stats) = check_ndjson_bytes_with_config(&buf, config);
        (outcome, stats, None)
    }
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!("Run with --help for usage.");
            process::exit(2);
        }
    };

    if cli.help {
        print_usage();
        process::exit(0);
    }

    if cli.serve_kproof {
        run_serve_kproof_mode(&cli);
    }

    if !cli.olean_modules.is_empty() || !cli.kproof_files.is_empty() {
        run_module_or_kproof_mode(&cli);
    }

    // NDJSON / Arena mode (100% backward-compatible with positional arg, $IN, and stdin).
    let req_threads = cli.threads.unwrap_or(1);
    let eff_threads = effective_thread_count(req_threads);
    let policy = cli.policy.unwrap_or(CheckPolicy::StrictArena);
    let config = CheckConfig {
        num_threads: req_threads,
        policy,
        ..CheckConfig::default()
    };

    let audit_needed = cli.allowed_axioms.is_some() || !cli.check_axioms_of.is_empty();
    let wall_start = Instant::now();
    let (label, outcome, stats, audit) = if let Some(path) = cli.input_file.as_deref() {
        if audit_needed {
            let (outcome, stats, audit) = check_ndjson_file_for_audit(
                path,
                config,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
            );
            (path.to_string(), outcome, stats, audit)
        } else {
            let (outcome, stats) = check_file_with_config(path, config);
            (path.to_string(), outcome, stats, None)
        }
    } else if let Ok(in_path) = env::var("IN") {
        if audit_needed {
            let (outcome, stats, audit) = check_ndjson_file_for_audit(
                &in_path,
                config,
                cli.allowed_axioms.as_deref(),
                &cli.check_axioms_of,
            );
            (in_path, outcome, stats, audit)
        } else {
            let (outcome, stats) = check_file_with_config(&in_path, config);
            (in_path, outcome, stats, None)
        }
    } else {
        let mut stdin = io::stdin();
        let (outcome, stats, audit) = read_ndjson_from_reader(
            &mut stdin,
            config,
            audit_needed,
            cli.allowed_axioms.as_deref(),
            &cli.check_axioms_of,
        );
        ("<stdin>".to_string(), outcome, stats, audit)
    };
    let report = RunReport {
        mode: RunMode::Ndjson,
        label: &label,
        modules: &[],
        kproof_files: &[],
        kproof_modules: &[],
        kproof_parse_ms: 0.0,
        threads: eff_threads,
        policy,
        load_summary: None,
        lazy_stats: None,
        stats: &stats,
        total_wall: wall_start.elapsed(),
        rss_mib: peak_rss_mib(),
        outcome: &outcome,
        allowed_axioms: cli.allowed_axioms.as_deref(),
        used_axioms: audit.as_ref().map(|a| a.used_axioms.as_slice()),
        disallowed_axioms: audit.as_ref().and_then(|a| a.disallowed_axioms.as_deref()),
        checked_axiom_roots: audit.as_ref().map(|a| a.checked_axiom_roots),
    };

    finish_run(&cli, &report);
}

fn exit_for_outcome(outcome: &KernelOutcome) -> ! {
    match outcome {
        KernelOutcome::Accepted => process::exit(0),
        KernelOutcome::Rejected(err) => {
            eprintln!("REJECTED: {err}");
            process::exit(1);
        }
        KernelOutcome::Declined(reason) => {
            eprintln!("DECLINED: {reason}");
            process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fast_lean_kernel::types::KernelError;

    #[test]
    fn push_split_paths_handles_colon_semicolon_and_empty_segments() {
        let mut roots = Vec::new();
        #[cfg(not(windows))]
        push_split_paths(&mut roots, std::ffi::OsStr::new("dir1:dir2::dir3"));
        push_split_paths(&mut roots, std::ffi::OsStr::new("dir4;dir5;"));
        push_split_paths(&mut roots, std::ffi::OsStr::new(""));
        #[cfg(not(windows))]
        assert_eq!(
            roots,
            vec![
                PathBuf::from("dir1"),
                PathBuf::from("dir2"),
                PathBuf::from("dir3"),
                PathBuf::from("dir4"),
                PathBuf::from("dir5"),
            ]
        );
        #[cfg(windows)]
        assert_eq!(roots, vec![PathBuf::from("dir4"), PathBuf::from("dir5")]);
    }

    #[test]
    fn parse_args_supports_kproof_allowed_axioms_and_conflicts() {
        let args = [
            "--olean",
            "Init.Core",
            "--kproof",
            "a.kproof",
            "--kproof=b.kproof",
            "--allowed-axioms",
            "propext, Classical.choice",
            "--allowed-axioms=Quot.sound,propext",
            "--check-axioms-of",
            "Nat.add_comm",
            "--check-axioms-of=Nat.mul_comm",
            "--check-axioms-of",
            "Nat.add_comm",
            "--json",
        ]
        .into_iter()
        .map(String::from);
        let parsed = parse_args_from(args).expect("valid args");
        assert_eq!(parsed.olean_modules, vec!["Init.Core"]);
        assert_eq!(parsed.kproof_files, vec!["a.kproof", "b.kproof"]);
        assert_eq!(
            parsed.allowed_axioms,
            Some(vec![
                "propext".to_string(),
                "Classical.choice".to_string(),
                "Quot.sound".to_string(),
            ])
        );
        assert_eq!(
            parsed.check_axioms_of,
            vec!["Nat.add_comm".to_string(), "Nat.mul_comm".to_string()]
        );
        assert!(parsed.json);

        let empty_allow = parse_args_from(
            ["--kproof", "a.kproof", "--allowed-axioms="]
                .into_iter()
                .map(String::from),
        )
        .expect("empty allowed axioms");
        assert_eq!(empty_allow.allowed_axioms, Some(Vec::new()));

        let conflict = parse_args_from(
            ["--kproof", "a.kproof", "file.ndjson"]
                .into_iter()
                .map(String::from),
        );
        assert!(conflict.is_err());

        let missing_check_target = parse_args_from(
            ["--kproof", "a.kproof", "--check-axioms-of"]
                .into_iter()
                .map(String::from),
        );
        assert!(missing_check_target.is_err());

        let daemon = parse_args_from(
            [
                "--serve-kproof",
                "--olean",
                "Init.Core",
                "--allowed-axioms",
                "propext",
                "-j",
                "4",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid daemon args");
        assert!(daemon.serve_kproof);
        assert_eq!(daemon.olean_modules, vec!["Init.Core"]);
        assert_eq!(daemon.threads, Some(4));

        assert!(parse_args_from(
            ["--serve-kproof", "--kproof", "a.kproof"]
                .into_iter()
                .map(String::from),
        )
        .is_err());
        assert!(parse_args_from(
            ["--serve-kproof", "file.ndjson"]
                .into_iter()
                .map(String::from),
        )
        .is_err());

        assert_eq!(clamp_daemon_request_threads(None, 4), 4);
        assert_eq!(clamp_daemon_request_threads(Some(2), 4), 2);
        assert_eq!(clamp_daemon_request_threads(Some(100_000), 4), 4);
        assert_eq!(clamp_daemon_request_threads(Some(0), 4), 1);
        assert_eq!(clamp_daemon_request_threads(Some(100_000), 0), 1);

        let lazy_default = parse_args_from(
            ["--olean", "Init", "--lazy-proofs"]
                .into_iter()
                .map(String::from),
        )
        .expect("valid --lazy-proofs args");
        assert!(lazy_default.lazy_proofs);
        assert_eq!(lazy_default.wave_budget_mib, None);
        assert_eq!(lazy_default.olean_modules, vec!["Init"]);

        let lazy_custom = parse_args_from(
            [
                "--olean",
                "Std",
                "--lazy-proofs",
                "--wave-budget-mib",
                "24",
                "--threads",
                "4",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid --lazy-proofs with --wave-budget-mib");
        assert!(lazy_custom.lazy_proofs);
        assert_eq!(lazy_custom.wave_budget_mib, Some(24));

        let lazy_eq = parse_args_from(
            ["--olean=Init", "--lazy-proofs", "--wave-budget-mib=16"]
                .into_iter()
                .map(String::from),
        )
        .expect("valid --wave-budget-mib=");
        assert_eq!(lazy_eq.wave_budget_mib, Some(16));

        // Incompatible combinations and invalid budgets must be rejected.
        for bad in [
            vec!["--olean", "Init", "--lazy-proofs", "--public-only"],
            vec!["--olean", "Init", "--lazy-proofs", "--serve-kproof"],
            vec!["--lazy-proofs", "file.ndjson"],
            vec!["--lazy-proofs"],
            vec!["--olean", "Init", "--wave-budget-mib", "16"],
            vec!["--olean", "Init", "--lazy-proofs", "--wave-budget-mib", "0"],
            vec![
                "--olean",
                "Init",
                "--lazy-proofs",
                "--wave-budget-mib",
                "abc",
            ],
            vec![
                "--olean",
                "Init",
                "--lazy-proofs",
                "--wave-budget-mib",
                "18446744073709551615",
            ],
        ] {
            assert!(
                parse_args_from(bad.iter().map(|s| s.to_string())).is_err(),
                "expected invalid CLI combination to fail: {bad:?}"
            );
        }
    }

    #[test]
    fn format_json_report_includes_policy_modules_and_safe_floats() {
        let mods = vec!["Init.Prelude".to_string(), "Init.Core".to_string()];
        let stats = CheckStats {
            total_decls: 12,
            ideal_weighted_speedup: f64::NAN,
            ..CheckStats::default()
        };
        let outcome = KernelOutcome::Accepted;
        let report = RunReport {
            mode: RunMode::Olean,
            label: "Init.Prelude,Init.Core",
            modules: &mods,
            kproof_files: &[],
            kproof_modules: &[],
            kproof_parse_ms: 0.0,
            threads: 4,
            policy: CheckPolicy::OleanLibrary,
            load_summary: None,
            lazy_stats: None,
            stats: &stats,
            total_wall: Duration::from_millis(25),
            rss_mib: f64::NEG_INFINITY,
            outcome: &outcome,
            allowed_axioms: None,
            used_axioms: None,
            disallowed_axioms: None,
            checked_axiom_roots: None,
        };
        let json = format_json_report(&report);
        assert!(json.contains("\"kernel\": \"fast-lean-kernel\""));
        assert!(json.contains("\"mode\": \"olean\""));
        assert!(json.contains("\"module\": \"Init.Prelude,Init.Core\""));
        assert!(json.contains("\"policy\": \"olean_library\""));
        assert!(json.contains("\"modules\": [\"Init.Prelude\", \"Init.Core\"]"));
        assert!(json.contains("\"decls\": 12"));
        assert!(json.contains("\"exit_code\": 0"));
        assert!(json.contains("\"peak_rss_mib\": 0.000"));
        assert!(json.contains("\"ideal_weighted_speedup\": 0.000"));
        assert!(json.contains("\"ok\": true"));
        assert!(!json.contains("\"used_axioms\""));
        assert!(!json.contains("\"checked_axiom_roots\""));

        let err_outcome = KernelOutcome::Rejected(KernelError::new("TEST", "bad"));
        let kfiles = vec!["a\"b.kproof".to_string()];
        let kmods = vec!["Mod.A".to_string()];
        let allowed = vec!["propext".to_string()];
        let used = vec!["propext".to_string(), "sorryAx".to_string()];
        let disallowed = vec!["sorryAx".to_string()];
        let err_report = RunReport {
            mode: RunMode::OleanAndKProof,
            label: "Missing,Mod.A",
            modules: &["Missing".to_string()],
            kproof_files: &kfiles,
            kproof_modules: &kmods,
            kproof_parse_ms: 1.25,
            threads: 1,
            policy: CheckPolicy::StrictArena,
            load_summary: None,
            lazy_stats: None,
            stats: &stats,
            total_wall: Duration::ZERO,
            rss_mib: -1.0,
            outcome: &err_outcome,
            allowed_axioms: Some(&allowed),
            used_axioms: Some(&used),
            disallowed_axioms: Some(&disallowed),
            checked_axiom_roots: Some(2),
        };
        let err_json = format_json_report(&err_report);
        assert!(err_json.contains("\"mode\": \"olean+kproof\""));
        assert!(err_json.contains("\"policy\": \"strict_arena\""));
        assert!(err_json.contains("\"modules\": [\"Missing\"]"));
        assert!(err_json.contains("\"kproof_files\": [\"a\\\"b.kproof\"]"));
        assert!(err_json.contains("\"kproof_modules\": [\"Mod.A\"]"));
        assert!(err_json.contains("\"kproof_parse_ms\": 1.250"));
        assert!(err_json.contains("\"allowed_axioms\": [\"propext\"]"));
        assert!(err_json.contains("\"used_axioms\": [\"propext\", \"sorryAx\"]"));
        assert!(err_json.contains("\"disallowed_axioms\": [\"sorryAx\"]"));
        assert!(err_json.contains("\"checked_axiom_roots\": 2"));
        assert!(err_json.contains("\"exit_code\": 1"));
        assert!(err_json.contains("\"ok\": false"));
        assert!(err_json.contains("\"peak_rss_mib\": 0.000"));

        let lazy_meta = LazyRunStats {
            modules: 5,
            waves: 3,
            wave_budget_mib: 24,
            total_bytes: 123_456,
            theorems_verified_and_stripped: 42,
            reclaimed_exprs: 9_000,
            retained_exprs: 1_000,
            peak_exprs: 4_500,
            discovery_time: Duration::from_millis(5),
            loading_time: Duration::from_millis(20),
        };
        let lazy_report = RunReport {
            mode: RunMode::Olean,
            label: "Init",
            modules: &["Init".to_string()],
            kproof_files: &[],
            kproof_modules: &[],
            kproof_parse_ms: 0.0,
            threads: 4,
            policy: CheckPolicy::OleanLibrary,
            load_summary: None,
            lazy_stats: Some(&lazy_meta),
            stats: &stats,
            total_wall: Duration::from_millis(50),
            rss_mib: 128.5,
            outcome: &outcome,
            allowed_axioms: None,
            used_axioms: None,
            disallowed_axioms: None,
            checked_axiom_roots: None,
        };
        let lazy_json = format_json_report(&lazy_report);
        assert!(lazy_json.contains("\"lazy_proofs\": true"));
        assert!(lazy_json.contains("\"wave_budget_mib\": 24"));
        assert!(lazy_json.contains("\"waves\": 3"));
        assert!(lazy_json.contains("\"theorems_stripped\": 42"));
        assert!(lazy_json.contains("\"peak_exprs\": 4500"));
        assert!(lazy_json.contains("\"retained_exprs\": 1000"));
        assert!(lazy_json.contains("\"reclaimed_exprs\": 9000"));
        assert!(lazy_json.contains("\"peak_rss_mib\": 128.500"));
        assert!(lazy_json.contains("\"modules_loaded\": 5"));
    }

    #[test]
    fn transitive_axiom_closure_handles_cycles_proj_let_mdata_and_recursor_rules() {
        use fast_lean_kernel::arena::intern::ExprInput;
        use fast_lean_kernel::types::{
            BinderInfo, ConstructorInfo, InductiveInfo, LevelId, RecursorInfo, RecursorRule,
        };

        let mut arena = GlobalArena::new();
        let n_ax_rec = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Rec");
        let n_ax_proj = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Proj");
        let n_ax_let = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Let");
        let n_ax_unused = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Unused");
        let n_ind = arena.intern_name_str(NameId::ANONYMOUS, "MyInd");
        let n_ctor = arena.intern_name_str(n_ind, "mk");
        let n_rec = arena.intern_name_str(n_ind, "rec");
        let n_cyc_a = arena.intern_name_str(NameId::ANONYMOUS, "CycA");
        let n_cyc_b = arena.intern_name_str(NameId::ANONYMOUS, "CycB");
        let n_root = arena.intern_name_str(NameId::ANONYMOUS, "Root");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");

        let e_prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let e_ax_rec = arena.intern_expr(ExprInput::Const {
            name: n_ax_rec,
            levels: &[],
        });
        let e_ax_proj = arena.intern_expr(ExprInput::Const {
            name: n_ax_proj,
            levels: &[],
        });
        let e_ax_let = arena.intern_expr(ExprInput::Const {
            name: n_ax_let,
            levels: &[],
        });
        let e_cyc_a = arena.intern_expr(ExprInput::Const {
            name: n_cyc_a,
            levels: &[],
        });
        let e_cyc_b = arena.intern_expr(ExprInput::Const {
            name: n_cyc_b,
            levels: &[],
        });
        let e_rec = arena.intern_expr(ExprInput::Const {
            name: n_rec,
            levels: &[],
        });
        let e_b0 = arena.intern_expr(ExprInput::BVar(0));
        let e_proj = arena.intern_expr(ExprInput::Proj {
            struct_name: n_ind,
            field_idx: 0,
            struct_expr: e_b0,
        });
        let e_mdata_proj = arena.intern_expr(ExprInput::MData { inner: e_proj });
        let e_let = arena.intern_expr(ExprInput::LetE {
            binder_name: n_x,
            ty: e_prop,
            value: e_ax_let,
            body: e_mdata_proj,
            non_dep: false,
        });
        let e_lam = arena.intern_expr(ExprInput::Lam {
            binder_name: n_x,
            domain_ty: e_cyc_a,
            body: e_let,
            binder_info: BinderInfo::Default,
        });
        let e_app = arena.intern_expr(ExprInput::App {
            fn_id: e_lam,
            arg_id: e_rec,
        });

        arena.push_decl(Decl::Axiom {
            name: n_ax_rec,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_ax_proj,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_ax_let,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_ax_unused,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: n_ind,
                level_params: Box::default(),
                ty: e_prop,
                num_params: 0,
                num_indices: 0,
                all: vec![n_ind].into(),
                ctors: vec![n_ctor].into(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_ctor,
                level_params: Box::default(),
                ty: e_ax_proj,
                indep_ind: n_ind,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_rec,
                level_params: Box::default(),
                ty: e_prop,
                all: vec![n_ind].into(),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: vec![RecursorRule {
                    ctor: n_ctor,
                    nfields: 0,
                    rhs: e_ax_rec,
                }]
                .into(),
                k: false,
                is_unsafe: false,
            }],
        );
        arena.push_decl(Decl::Theorem {
            name: n_cyc_a,
            level_params: Box::default(),
            ty: e_prop,
            val: e_cyc_b,
            all: vec![n_cyc_a].into(),
        });
        arena.push_decl(Decl::Theorem {
            name: n_cyc_b,
            level_params: Box::default(),
            ty: e_prop,
            val: e_cyc_a,
            all: vec![n_cyc_b].into(),
        });
        arena.push_decl(Decl::Theorem {
            name: n_root,
            level_params: Box::default(),
            ty: e_prop,
            val: e_app,
            all: vec![n_root].into(),
        });

        let mut outcome = KernelOutcome::Accepted;
        let targets = vec!["Root".to_string()];
        let allowed = vec!["Ax.Let".to_string()];
        let report = audit_axioms(
            &arena,
            RunMode::KProof,
            &[],
            Some(&allowed),
            &targets,
            &mut outcome,
        )
        .expect("audit report");

        assert_eq!(report.checked_axiom_roots, 1);
        assert_eq!(
            report.used_axioms,
            vec![
                "Ax.Let".to_string(),
                "Ax.Proj".to_string(),
                "Ax.Rec".to_string()
            ]
        );
        assert_eq!(
            report.disallowed_axioms,
            Some(vec!["Ax.Proj".to_string(), "Ax.Rec".to_string()])
        );
        assert!(matches!(outcome, KernelOutcome::Rejected(_)));
    }

    #[test]
    fn parse_args_validates_kproof_root_options() {
        let ok = parse_args_from(
            [
                "--serve-kproof",
                "--kproof-root",
                "/srv/kproofs",
                "--kproof-root=/srv/more",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("valid --kproof-root");
        assert_eq!(ok.kproof_roots, vec!["/srv/kproofs", "/srv/more"]);

        for bad in [
            vec!["--kproof-root", "/srv/kproofs"],
            vec!["--kproof", "a.kproof", "--kproof-root", "/srv/kproofs"],
            vec!["--serve-kproof", "--kproof-root"],
            vec!["--serve-kproof", "--kproof-root", ""],
            vec!["--serve-kproof", "--kproof-root", "   "],
            vec!["--serve-kproof", "--kproof-root", "/srv/bad\0root"],
            vec!["--serve-kproof", "--kproof-root="],
        ] {
            assert!(
                parse_args_from(bad.iter().map(|s| s.to_string())).is_err(),
                "expected invalid --kproof-root args to fail: {bad:?}"
            );
        }
    }

    #[test]
    fn canonicalize_kproof_roots_preserves_leading_space_and_rejects_blank_or_nul() {
        assert!(canonicalize_kproof_roots(&["".to_string()]).is_err());
        assert!(canonicalize_kproof_roots(&["   ".to_string()]).is_err());
        assert!(canonicalize_kproof_roots(&["foo\0bar".to_string()]).is_err());

        let base =
            std::env::temp_dir().join(format!("flk-kproof-root-lead-space-{}", std::process::id()));
        let spaced = base.join(" leading_space_dir");
        std::fs::create_dir_all(&spaced).expect("create spaced dir");
        // Verify verbatim path with a leading space in the final component resolves cleanly
        // (would fail if `canonicalize_kproof_roots` trimmed whitespace).
        let raw_with_leading_space = spaced.to_string_lossy().into_owned();
        let resolved = canonicalize_kproof_roots(&[raw_with_leading_space])
            .expect("leading-space directory path must not be trimmed");
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0], std::fs::canonicalize(&spaced).unwrap());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn canonical_path_within_root_rejects_sibling_prefix_and_root_equality() {
        #[cfg(windows)]
        {
            let root = Path::new(r"\\?\C:\srv\kproofs");
            assert!(canonical_path_within_root(
                Path::new(r"\\?\C:\srv\kproofs\a.kproof"),
                root
            ));
            assert!(canonical_path_within_root(
                Path::new(r"\\?\c:\srv\kproofs\sub\b.kproof"),
                root
            ));
            assert!(canonical_path_within_root(
                Path::new(r"C:\srv\kproofs\a.kproof"),
                root
            ));
            assert!(!canonical_path_within_root(root, root));
            assert!(!canonical_path_within_root(
                Path::new(r"\\?\C:\srv\kproofs_evil\a.kproof"),
                root
            ));
            assert!(!canonical_path_within_root(
                Path::new(r"\\?\D:\srv\kproofs\a.kproof"),
                root
            ));
        }
        #[cfg(not(windows))]
        {
            let root = Path::new("/srv/kproofs");
            assert!(canonical_path_within_root(
                Path::new("/srv/kproofs/a.kproof"),
                root
            ));
            assert!(!canonical_path_within_root(root, root));
            assert!(!canonical_path_within_root(
                Path::new("/srv/kproofs_evil/a.kproof"),
                root
            ));
        }
    }

    #[test]
    fn read_ndjson_from_reader_declines_cleanly_on_io_error() {
        struct FailingReader;
        impl Read for FailingReader {
            fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "simulated stdin failure",
                ))
            }
        }

        let mut reader = FailingReader;
        let (outcome, _stats, audit) = read_ndjson_from_reader(
            &mut reader,
            CheckConfig::default(),
            true,
            Some(&["propext".to_string()]),
            &[],
        );
        assert_eq!(outcome_exit_code(&outcome), 2);
        assert!(matches!(outcome, KernelOutcome::Declined(ref msg) if msg.contains("stdin")));
        assert!(audit.is_some());
    }

    #[test]
    fn daemon_roots_audit_and_compiler_gate_stay_incremental_without_base_scan() {
        use fast_lean_kernel::types::{BinderInfo, LevelId};

        let mut arena = GlobalArena::new();
        let e_prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let eb0 = arena.intern_bvar(0);
        let eb1 = arena.intern_bvar(1);
        let e_p_to_p = arena.intern_forall(n_x, eb0, eb1, BinderInfo::Default);
        let e_poly_id_ty = arena.intern_forall(n_p, e_prop, e_p_to_p, BinderInfo::Default);
        let e_lam_x = arena.intern_lam(n_x, eb0, eb0, BinderInfo::Default);
        let e_poly_id_val = arena.intern_lam(n_p, e_prop, e_lam_x, BinderInfo::Default);

        // Preload 20,000 clean base declarations + `True` + `Lean.trustCompiler`.
        let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
        arena.push_decl(Decl::Theorem {
            name: n_true,
            level_params: Box::default(),
            ty: e_poly_id_ty,
            val: e_poly_id_val,
            all: vec![n_true].into(),
        });
        let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
        let n_tc = arena.intern_name_str(n_lean, "trustCompiler");
        arena.push_decl(Decl::Axiom {
            name: n_tc,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
        let n_bulk = arena.intern_name_str(NameId::ANONYMOUS, "BulkBase");
        for i in 0..20_000u64 {
            let nm = arena.intern_name_num(n_bulk, i);
            arena.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: e_prop,
                is_unsafe: false,
            });
        }

        let (session_res, _) = IncrementalCheckSession::new(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
        );
        let session = session_res.expect("base session");
        let mut backend = KProofDaemonBackend::new(arena, session, 1, None, Vec::new(), Vec::new());

        // Append a 1-decl delta referencing `Lean.trustCompiler`.
        let n_delta = backend
            .arena
            .intern_name_str(NameId::ANONYMOUS, "DeltaGoal");
        let e_tc = backend.arena.intern_const(n_tc, &[]);
        let e_tc_imp = backend
            .arena
            .intern_forall(n_x, e_tc, e_tc, BinderInfo::Default);
        let e_tc_val = backend
            .arena
            .intern_lam(n_x, e_tc, eb0, BinderInfo::Default);
        backend.arena.push_decl(Decl::Theorem {
            name: n_delta,
            level_params: Box::default(),
            ty: e_tc_imp,
            val: e_tc_val,
            all: vec![n_delta].into(),
        });

        // Client requests `roots: ["True"]` trying to dodge the compiler-axiom gate.
        let mut outcome = KernelOutcome::Accepted;
        let roots_req = vec!["True".to_string()];
        let _ = backend.audit_daemon_axioms(&[n_delta], None, Some(&roots_req), &[], &mut outcome);
        assert!(
            matches!(outcome, KernelOutcome::Declined(ref msg) if msg.contains("Lean.trustCompiler")),
            "expected Declined for smuggled Lean.trustCompiler, got {outcome:?}"
        );

        // Mathematical proof of O(delta): out of 20,002 base decls, ONLY the tiny reachable set
        // (`True`, `DeltaGoal`, `Lean.trustCompiler`) was touched in `visited_decl_gen`!
        let touched = backend.visited_decl_gen.iter().filter(|&&g| g != 0).count();
        assert!(
            touched <= 8,
            "daemon req.roots audit must stay O(delta), not scan base: touched {touched} of {}",
            backend.visited_decl_gen.len()
        );
    }
}

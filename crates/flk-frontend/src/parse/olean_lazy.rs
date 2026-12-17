#![forbid(unsafe_code)]

//! Gruszka-style lazy proof-block materialization and check-and-reclaim `.olean` loader (`#172`).
//!
//! Instead of buffering every `.olean`/`.olean.private` file and retaining every `Decl::Theorem`
//! proof term (`val`) in `GlobalArena` across an entire library closure (which dominates RSS on
//! large `Std`/`Mathlib` closures), this module:
//! 1. Discovers the module import DAG using streaming header reads (zero `.olean` payload retention);
//! 2. Streams modules in memory-budgeted topological waves;
//! 3. Copies only persistent signatures, unfoldable definitions, inductives, and theorem stubs
//!    before taking `GlobalArena::checkpoint()`;
//! 4. Materializes each wave's theorem proof bodies strictly above the checkpoint, invokes the
//!    caller's verification hook on the full proof-bearing declarations, and immediately demotes
//!    verified theorems back to proof-stripped stubs + `GlobalArena::rollback(proof_ckpt)`.

use super::{
    olean::{load_olean_into_arena, lower_private_parts},
    olean_loader::{
        clamp_loader_threads, context, merge_reexports, metadata_with_private,
        metadata_with_private_reader, open_regular_contained_file, read_exact_file, LoadOptions,
        LoadedInputDigest, Metadata, OleanSearchPath, ResolveCache, Toolchain,
    },
    olean_private::{open_sibling, read_sibling_bytes_with_identity, FileIdentity},
};
use crate::arena::intern::{DeclMeta, GlobalArena};
use crate::types::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::{
    collections::{HashMap, VecDeque},
    fs::File,
    io::{BufReader, Cursor},
    path::PathBuf,
    sync::{Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, KernelError>;

const DEFAULT_WAVE_BUDGET_BYTES: u64 = 32 * 1024 * 1024;

/// Configuration for streaming wave-batched lazy proof materialization.
#[derive(Clone, Debug)]
pub struct LazyLoadOptions {
    pub base: LoadOptions,
    /// Target byte budget of `.olean` + sidecar inputs decoded per topological wave.
    pub wave_budget_bytes: u64,
    /// Load `.olean.private` / `.olean.server` sidecars when present.
    pub include_private: bool,
    /// Overlap decoding of wave `i + 1` in a bounded 1-wave background prefetch thread
    /// while wave `i` is verified (`threads >= 2` only).
    pub prefetch_next_wave: bool,
}

impl Default for LazyLoadOptions {
    fn default() -> Self {
        Self {
            base: LoadOptions::default(),
            wave_budget_bytes: DEFAULT_WAVE_BUDGET_BYTES,
            include_private: true,
            prefetch_next_wave: false,
        }
    }
}

/// Lightweight streaming discovery record for a single `.olean` module (no file bytes retained).
#[derive(Clone, Debug)]
pub struct LazyModuleEntry {
    pub name: String,
    pub public_path: PathBuf,
    pub has_private: bool,
    pub public_bytes: u64,
    pub private_bytes: u64,
    pub server_bytes: u64,
    pub imports: Vec<String>,
    canonical_root: PathBuf,
    public_id: Option<FileIdentity>,
    private_id: Option<FileIdentity>,
    server_id: Option<FileIdentity>,
    has_server: bool,
    toolchain: Toolchain,
    is_module: bool,
    import_flags: u8,
}

impl LazyModuleEntry {
    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.public_bytes
            .saturating_add(self.private_bytes)
            .saturating_add(self.server_bytes)
    }
}

/// Topologically ordered discovery plan produced without retaining `.olean` payloads in RAM.
#[derive(Clone, Debug)]
pub struct LazyClosurePlan {
    pub load_order: Vec<LazyModuleEntry>,
    pub total_public_bytes: u64,
    pub total_private_bytes: u64,
    pub discovery_time: Duration,
}

/// Per-wave materialization and immediate proof-block reclamation telemetry.
#[derive(Clone, Debug, Default)]
pub struct LazyWaveReport {
    pub wave_index: usize,
    pub modules: usize,
    pub wave_bytes: u64,
    pub persistent_decls_added: usize,
    pub theorems_materialized: usize,
    pub exprs_before_wave: usize,
    pub exprs_peak_in_wave: usize,
    pub exprs_after_reclaim: usize,
    pub exprs_reclaimed: usize,
}

/// Summary of a complete streaming lazy proof-block load & check-and-reclaim run.
#[derive(Clone, Debug, Default)]
pub struct LazyClosureSummary {
    pub modules: usize,
    pub waves: usize,
    pub total_bytes: u64,
    pub private_files_loaded: usize,
    pub total_decls: usize,
    pub theorems_verified_and_stripped: usize,
    pub peak_expr_nodes: usize,
    pub retained_expr_nodes: usize,
    pub total_exprs_reclaimed: usize,
    pub discovery_time: Duration,
    pub loading_time: Duration,
    pub elapsed: Duration,
    pub wave_reports: Vec<LazyWaveReport>,
}

impl LazyClosureSummary {
    /// Fraction of cumulative materialized expression nodes reclaimed by stripping verified proofs.
    pub fn reclaim_ratio(&self) -> f64 {
        let total = self.retained_expr_nodes + self.total_exprs_reclaimed;
        if total == 0 {
            0.0
        } else {
            self.total_exprs_reclaimed as f64 / total as f64
        }
    }
}

/// Stage passed to `load_closure_lazy_with_two_phase_hook`:
/// - `Durable`: invoked BEFORE `proof_ckpt` while `arena` contains only persistent declarations
///   and proof-stripped theorem stubs (safe to retain in `MonotonicSessionCache` across waves).
/// - `Theorems`: invoked AFTER `proof_ckpt` while wave theorem proof bodies are materialized
///   (ephemeral cache entries must be evicted via `retain_below` before Phase-D rollback).
#[derive(Clone, Debug)]
pub enum LazyWaveStage<'a> {
    Durable(LazyDurableWaveContext<'a>),
    Theorems(LazyWaveContext<'a>),
}

/// Metadata passed to a per-wave durable verification hook BEFORE wave theorem proofs are materialized.
///
/// At this point `arena.decls[wave_decl_start..wave_decl_end]` is topologically ordered and
/// contains only persistent declarations and proof-stripped theorem stubs (`ExprId < proof_ckpt`).
#[derive(Clone, Debug)]
pub struct LazyDurableWaveContext<'a> {
    pub wave_index: usize,
    pub module_names: &'a [String],
    pub wave_decl_start: usize,
    pub wave_decl_end: usize,
}

/// Metadata passed to a per-wave verification hook while wave theorem proofs are materialized.
#[derive(Clone, Debug)]
pub struct LazyWaveContext<'a> {
    pub wave_index: usize,
    pub module_names: &'a [String],
    pub wave_decl_start: usize,
    pub wave_decl_end: usize,
    pub proof_ckpt_exprs: usize,
    pub materialized_theorem_slots: &'a [usize],
    /// Duplicate / re-exported `Decl::Theorem` proof bodies in this wave (same-wave or
    /// cross-wave) whose signature matches an already-materialized or already-verified theorem
    /// slot; must also be cycle-checked, typechecked, and axiom-audited before Phase-D rollback.
    pub extra_theorems: &'a [Decl],
}

struct DiscoveredMeta {
    entry: LazyModuleEntry,
    meta: Metadata,
}

fn inspect_module_metadata(
    cache: &ResolveCache<'_>,
    module: &str,
    include_private: bool,
) -> Result<DiscoveredMeta> {
    // Stream only header/import bytes via small BufReaders so discovery never loads full
    // `.olean` payloads into memory (avoiding 2x disk reads on multi-GB Mathlib closures).
    let (canonical_root, path, pub_file, public_bytes) = cache.resolve_and_open(module)?;
    let public_id = Some(FileIdentity::from_metadata(
        &pub_file
            .metadata()
            .map_err(|e| KernelError::new("olean_io", e.to_string()))?,
    ));
    let (meta, has_private, has_server, private_bytes, server_bytes, private_id, server_id) =
        if include_private {
            let priv_sidecar = open_sibling(&path, "olean.private")?;
            let has_private = priv_sidecar.is_some();
            let private_bytes = priv_sidecar.as_ref().map_or(0, |&(_, len)| len);
            let private_id = match priv_sidecar.as_ref() {
                Some((f, _)) => Some(FileIdentity::from_metadata(
                    &f.metadata()
                        .map_err(|e| KernelError::new("olean_io", e.to_string()))?,
                )),
                None => None,
            };
            let srv_sidecar = open_sibling(&path, "olean.server")?;
            let has_server = srv_sidecar.is_some();
            let server_bytes = srv_sidecar.as_ref().map_or(0, |&(_, len)| len);
            let server_id = match srv_sidecar.as_ref() {
                Some((f, _)) => Some(FileIdentity::from_metadata(
                    &f.metadata()
                        .map_err(|e| KernelError::new("olean_io", e.to_string()))?,
                )),
                None => None,
            };
            let pub_reader = (BufReader::with_capacity(8192, pub_file), public_bytes);
            let meta = if let Some((priv_f, priv_len)) = priv_sidecar {
                let mut srv_slot =
                    srv_sidecar.map(|(f, len)| (BufReader::with_capacity(8192, f), len));
                metadata_with_private_reader(
                    pub_reader,
                    Some((BufReader::with_capacity(8192, priv_f), priv_len)),
                    || Ok(srv_slot.take()),
                )?
            } else if let Some((srv_f, srv_len)) = srv_sidecar {
                metadata_with_private_reader(
                    pub_reader,
                    Some((BufReader::with_capacity(8192, srv_f), srv_len)),
                    || Ok(None),
                )?
            } else {
                metadata_with_private_reader::<BufReader<File>>(pub_reader, None, || Ok(None))?
            };
            (
                meta,
                has_private,
                has_server,
                private_bytes,
                server_bytes,
                private_id,
                server_id,
            )
        } else {
            let meta = super::olean_loader::metadata(
                BufReader::with_capacity(8192, pub_file),
                public_bytes,
            )?;
            (meta, false, false, 0, 0, None, None)
        };
    let entry = LazyModuleEntry {
        name: module.to_owned(),
        public_path: path,
        has_private,
        public_bytes,
        private_bytes,
        server_bytes,
        imports: meta.imports.clone(),
        canonical_root,
        public_id,
        private_id,
        server_id,
        has_server,
        toolchain: meta.toolchain.clone(),
        is_module: meta.is_module,
        import_flags: meta.import_flags,
    };
    Ok(DiscoveredMeta { entry, meta })
}

/// Discover the complete transitive import DAG and topological load order without retaining
/// `.olean` or `.olean.private` byte buffers in memory.
pub fn plan_lazy_closure(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
) -> Result<LazyClosurePlan> {
    let start = Instant::now();
    let threads = clamp_loader_threads(num_threads);
    let cache = ResolveCache::new(search);
    let include_private = options.include_private;

    let mut queue = VecDeque::new();
    let mut scheduled = FxHashSet::default();
    for entry in entries {
        let name = entry.as_ref();
        if scheduled.insert(name.to_owned()) {
            queue.push_back(name.to_owned());
        }
    }

    // Persistent worker pool for parallel BFS discovery over streaming metadata headers.
    let mut discovered: HashMap<String, Result<DiscoveredMeta>> = if threads <= 1 {
        let mut out = HashMap::new();
        while let Some(name) = queue.pop_front() {
            let res = inspect_module_metadata(&cache, &name, include_private);
            if let Ok(ref dm) = res {
                for imp in &dm.meta.imports {
                    if scheduled.insert(imp.clone()) {
                        queue.push_back(imp.clone());
                    }
                }
            }
            out.insert(name, res);
        }
        out
    } else {
        struct DiscoverState {
            queue: VecDeque<String>,
            scheduled: FxHashSet<String>,
            out: HashMap<String, Result<DiscoveredMeta>>,
            in_flight: usize,
        }
        struct InFlightGuard<'a> {
            state: &'a Mutex<DiscoverState>,
            cv: &'a Condvar,
            active: bool,
        }
        impl Drop for InFlightGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    if let Ok(mut s) = self.state.lock() {
                        s.in_flight = s.in_flight.saturating_sub(1);
                    }
                    self.cv.notify_all();
                }
            }
        }

        let state = Mutex::new(DiscoverState {
            queue,
            scheduled,
            out: HashMap::new(),
            in_flight: 0,
        });
        let cv = Condvar::new();
        let worker = || loop {
            let name = {
                let mut s = state.lock().expect("lazy discover queue");
                loop {
                    if let Some(n) = s.queue.pop_front() {
                        s.in_flight += 1;
                        break n;
                    }
                    if s.in_flight == 0 {
                        return;
                    }
                    s = cv.wait(s).expect("lazy discover wait");
                }
            };
            let mut guard = InFlightGuard {
                state: &state,
                cv: &cv,
                active: true,
            };
            let res = inspect_module_metadata(&cache, &name, include_private);
            {
                let mut s = state.lock().expect("lazy discover queue");
                s.in_flight -= 1;
                guard.active = false;
                let mut added = 0usize;
                if let Ok(ref dm) = res {
                    for imp in &dm.meta.imports {
                        if s.scheduled.insert(imp.clone()) {
                            s.queue.push_back(imp.clone());
                            added += 1;
                        }
                    }
                }
                s.out.insert(name, res);
                if s.queue.is_empty() && s.in_flight == 0 {
                    cv.notify_all();
                } else if added == 1 {
                    cv.notify_one();
                } else if added > 1 {
                    cv.notify_all();
                }
            }
        };
        thread::scope(|scope| {
            let mut peers = Vec::with_capacity(threads - 1);
            for _ in 1..threads {
                match thread::Builder::new().spawn_scoped(scope, worker) {
                    Ok(peer) => peers.push(peer),
                    Err(_) => break,
                }
            }
            worker();
            for peer in peers {
                peer.join().expect("lazy discover worker panicked");
            }
        });
        state.into_inner().expect("lazy discover queue").out
    };

    // Deterministic postorder DFS matching `olean_fast::postorder` (cycle & toolchain checks).
    let mut state: HashMap<String, u8> = HashMap::new();
    let mut order_names: Vec<String> = Vec::with_capacity(discovered.len());
    let mut toolchain: Option<Toolchain> = None;

    enum Step {
        Enter(String),
        Exit(String),
    }

    for entry in entries {
        let root = entry.as_ref().to_owned();
        if state.get(&root).copied() == Some(2) {
            continue;
        }
        let mut stack = vec![Step::Enter(root)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Enter(name) => {
                    match state.get(&name).copied().unwrap_or(0) {
                        2 => continue,
                        1 => {
                            return Err(context(
                                &name,
                                KernelError::new("olean_import_cycle", "cyclic module import"),
                            ));
                        }
                        _ => {}
                    }
                    let dm = match discovered.get(&name) {
                        Some(Ok(dm)) => dm,
                        Some(Err(e)) => return Err(context(&name, e.clone())),
                        None => {
                            return Err(context(
                                &name,
                                KernelError::new("olean_missing", "module not discovered"),
                            ));
                        }
                    };
                    if options.base.strict_toolchain {
                        if let Some(ref tc) = toolchain {
                            if *tc != dm.meta.toolchain {
                                return Err(context(
                                    &name,
                                    KernelError::new(
                                        "olean_toolchain_mismatch",
                                        "mixed Lean toolchain versions in closure",
                                    ),
                                ));
                            }
                        } else {
                            toolchain = Some(dm.meta.toolchain.clone());
                        }
                    }
                    state.insert(name.clone(), 1);
                    stack.push(Step::Exit(name.clone()));
                    for imp in dm.meta.imports.iter().rev() {
                        stack.push(Step::Enter(imp.clone()));
                    }
                }
                Step::Exit(name) => {
                    state.insert(name.clone(), 2);
                    order_names.push(name);
                }
            }
        }
    }

    let mut total_public_bytes = 0u64;
    let mut total_private_bytes = 0u64;
    let mut load_order = Vec::with_capacity(order_names.len());
    for name in order_names {
        let dm = discovered.remove(&name).expect("ordered module present")?;
        total_public_bytes = total_public_bytes.saturating_add(dm.entry.public_bytes);
        total_private_bytes = total_private_bytes
            .saturating_add(dm.entry.private_bytes)
            .saturating_add(dm.entry.server_bytes);
        load_order.push(dm.entry);
    }

    Ok(LazyClosurePlan {
        load_order,
        total_public_bytes,
        total_private_bytes,
        discovery_time: start.elapsed(),
    })
}

/// Partition topological module order into contiguous byte-budgeted waves (≥ 1 module per wave).
pub fn partition_into_waves(
    entries: &[LazyModuleEntry],
    wave_budget_bytes: u64,
) -> Vec<std::ops::Range<usize>> {
    let budget = wave_budget_bytes.max(1);
    let mut waves = Vec::new();
    let mut start = 0usize;
    while start < entries.len() {
        let mut acc = 0u64;
        let mut end = start;
        while end < entries.len() {
            let sz = entries[end].total_bytes().max(4096);
            if end > start && acc.saturating_add(sz) > budget {
                break;
            }
            acc = acc.saturating_add(sz);
            end += 1;
        }
        waves.push(start..end);
        start = end;
    }
    waves
}

/// Iterative selective DAG copier from a decoded module shard `src` into persistent `dst`.
///
/// Copies ONLY names, levels, and expression subtrees actually requested (so Phase A copies
/// persistent signatures & unfoldable definitions without touching theorem proof bodies, and
/// Phase B copies theorem proof bodies strictly above `GlobalArena::checkpoint()`).
struct SelectiveRemap {
    names: Vec<u32>,
    levels: Vec<u32>,
    exprs: Vec<u32>,
    // Reuse traversal storage across all declaration roots of one shard.
    // All three stacks are drained before returning to the caller.
    name_chain: Vec<NameId>,
    level_stack: Vec<LevelId>,
    expr_stack: Vec<ExprId>,
    const_levels: Vec<LevelId>,
}

impl SelectiveRemap {
    fn new(src: &GlobalArena) -> Self {
        let mut names = vec![u32::MAX; src.num_names()];
        let mut levels = vec![u32::MAX; src.num_levels()];
        names[NameId::ANONYMOUS.0 as usize] = NameId::ANONYMOUS.0;
        levels[LevelId::ZERO.0 as usize] = LevelId::ZERO.0;
        Self {
            names,
            levels,
            exprs: vec![u32::MAX; src.num_exprs()],
            name_chain: Vec::new(),
            level_stack: Vec::new(),
            expr_stack: Vec::new(),
            const_levels: Vec::new(),
        }
    }

    fn copy_name(&mut self, src: &GlobalArena, dst: &mut GlobalArena, root: NameId) -> NameId {
        if self.names[root.0 as usize] != u32::MAX {
            return NameId(self.names[root.0 as usize]);
        }
        let mut cur = root;
        while self.names[cur.0 as usize] == u32::MAX {
            self.name_chain.push(cur);
            match src.get_name(cur) {
                NameNode::Anonymous => break,
                NameNode::Str { parent, .. } | NameNode::Num { parent, .. } => cur = *parent,
            }
        }
        while let Some(nid) = self.name_chain.pop() {
            let interned = match src.get_name(nid) {
                NameNode::Anonymous => NameId::ANONYMOUS,
                NameNode::Num { parent, n } => {
                    let p = NameId(self.names[parent.0 as usize]);
                    dst.intern_name_num(p, *n)
                }
                NameNode::Str { parent, s } => {
                    let p = NameId(self.names[parent.0 as usize]);
                    dst.intern_name_str(p, s)
                }
            };
            self.names[nid.0 as usize] = interned.0;
        }
        NameId(self.names[root.0 as usize])
    }

    fn copy_level(&mut self, src: &GlobalArena, dst: &mut GlobalArena, root: LevelId) -> LevelId {
        if self.levels[root.0 as usize] != u32::MAX {
            return LevelId(self.levels[root.0 as usize]);
        }
        self.level_stack.push(root);
        while let Some(&lid) = self.level_stack.last() {
            if self.levels[lid.0 as usize] != u32::MAX {
                self.level_stack.pop();
                continue;
            }
            let node = src.get_level(lid);
            let remapped = match node {
                LevelNode::Zero => LevelNode::Zero,
                LevelNode::Param(n) => LevelNode::Param(self.copy_name(src, dst, n)),
                LevelNode::Succ(a) => {
                    let child = self.levels[a.0 as usize];
                    if child == u32::MAX {
                        self.level_stack.push(a);
                        continue;
                    }
                    LevelNode::Succ(LevelId(child))
                }
                LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                    let lhs = self.levels[a.0 as usize];
                    let rhs = self.levels[b.0 as usize];
                    if lhs == u32::MAX || rhs == u32::MAX {
                        if rhs == u32::MAX && a != b {
                            self.level_stack.push(b);
                        }
                        if lhs == u32::MAX {
                            self.level_stack.push(a);
                        }
                        continue;
                    }
                    if matches!(node, LevelNode::Max(..)) {
                        LevelNode::Max(LevelId(lhs), LevelId(rhs))
                    } else {
                        LevelNode::IMax(LevelId(lhs), LevelId(rhs))
                    }
                }
            };
            self.levels[lid.0 as usize] = dst.intern_level(remapped).0;
            self.level_stack.pop();
        }
        LevelId(self.levels[root.0 as usize])
    }

    fn copy_expr(&mut self, src: &GlobalArena, dst: &mut GlobalArena, root: ExprId) -> ExprId {
        if self.exprs[root.0 as usize] != u32::MAX {
            return ExprId(self.exprs[root.0 as usize]);
        }
        // Leave a parent on the stack only while its uncopied children are
        // processed, in source order. Leaves and fully shared applications
        // finish on the first visit, without a separate expansion frame.
        self.expr_stack.push(root);
        while let Some(&eid) = self.expr_stack.last() {
            if self.exprs[eid.0 as usize] != u32::MAX {
                self.expr_stack.pop();
                continue;
            }
            let e = src.get_expr(eid);
            let out = match e.tag {
                ExprTag::BVar => dst.push_uninterned_bvar(e.a),
                ExprTag::Sort => {
                    let u = self.copy_level(src, dst, LevelId(e.a));
                    dst.push_uninterned_sort(u)
                }
                ExprTag::Const => {
                    let nm = self.copy_name(src, dst, NameId(e.a));
                    self.const_levels.clear();
                    for &u in src.get_const_levels_from_hot(e) {
                        let mapped = self.copy_level(src, dst, u);
                        self.const_levels.push(mapped);
                    }
                    dst.push_uninterned_const(nm, &self.const_levels)
                }
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    let a = self.exprs[e.a as usize];
                    let b = self.exprs[e.b as usize];
                    if a == u32::MAX || b == u32::MAX {
                        if b == u32::MAX && e.a != e.b {
                            self.expr_stack.push(ExprId(e.b));
                        }
                        if a == u32::MAX {
                            self.expr_stack.push(ExprId(e.a));
                        }
                        continue;
                    }
                    if e.tag == ExprTag::App {
                        dst.push_uninterned_app(ExprId(a), ExprId(b))
                    } else {
                        let binder = src.get_binder(e.c);
                        let nm = self.copy_name(src, dst, binder.name);
                        if e.tag == ExprTag::Lam {
                            dst.push_uninterned_lam(nm, ExprId(a), ExprId(b), binder.info)
                        } else {
                            dst.push_uninterned_forall(nm, ExprId(a), ExprId(b), binder.info)
                        }
                    }
                }
                ExprTag::LetE => {
                    let a = self.exprs[e.a as usize];
                    let b = self.exprs[e.b as usize];
                    let c = self.exprs[e.c as usize];
                    if a == u32::MAX || b == u32::MAX || c == u32::MAX {
                        if c == u32::MAX && e.c != e.a && e.c != e.b {
                            self.expr_stack.push(ExprId(e.c));
                        }
                        if b == u32::MAX && e.a != e.b {
                            self.expr_stack.push(ExprId(e.b));
                        }
                        if a == u32::MAX {
                            self.expr_stack.push(ExprId(e.a));
                        }
                        continue;
                    }
                    dst.push_uninterned_let(
                        NameId::ANONYMOUS,
                        ExprId(a),
                        ExprId(b),
                        ExprId(c),
                        e.flags & expr_flags::NON_DEP_LET != 0,
                    )
                }
                ExprTag::LitNat => match src.get_lit_nat_u64(eid) {
                    Some(n) => dst.push_uninterned_nat_u64(n),
                    None => dst.push_uninterned_nat_big(
                        src.get_lit_bignat(eid).expect("validated big literal"),
                    ),
                },
                ExprTag::LitStr => dst.push_uninterned_str(src.get_lit_str(eid)),
                ExprTag::MData => {
                    let inner = self.exprs[e.a as usize];
                    if inner == u32::MAX {
                        self.expr_stack.push(ExprId(e.a));
                        continue;
                    }
                    dst.push_uninterned_mdata(ExprId(inner))
                }
                ExprTag::Proj => {
                    let inner = self.exprs[e.c as usize];
                    if inner == u32::MAX {
                        self.expr_stack.push(ExprId(e.c));
                        continue;
                    }
                    let nm = self.copy_name(src, dst, NameId(e.a));
                    dst.push_uninterned_proj(nm, e.b, ExprId(inner))
                }
                ExprTag::FVar => dst.push_uninterned_fvar(FVarId(e.a)),
            };
            self.exprs[eid.0 as usize] = out.0;
            self.expr_stack.pop();
        }
        ExprId(self.exprs[root.0 as usize])
    }

    fn copy_names(
        &mut self,
        src: &GlobalArena,
        dst: &mut GlobalArena,
        xs: &[NameId],
    ) -> Box<[NameId]> {
        xs.iter().map(|&n| self.copy_name(src, dst, n)).collect()
    }
}

struct DecodedLazyModule {
    arena: GlobalArena,
    has_private: bool,
    total_bytes: u64,
    digests: Vec<LoadedInputDigest>,
}

fn decode_lazy_module(
    entry: &LazyModuleEntry,
    include_private: bool,
    collect_digests: bool,
) -> Result<DecodedLazyModule> {
    let (resolved, pub_file, pub_len) = open_regular_contained_file(
        &entry.public_path,
        &entry.canonical_root,
        &entry.public_path,
    )?;
    let public_id = Some(FileIdentity::from_metadata(
        &pub_file
            .metadata()
            .map_err(|e| KernelError::new("olean_io", e.to_string()))?,
    ));
    if resolved != entry.public_path
        || pub_len != entry.public_bytes
        || public_id != entry.public_id
    {
        return Err(KernelError::new(
            "olean_changed_since_discovery",
            "module path, size, or file identity changed between discovery and decode",
        ));
    }
    let pub_bytes = read_exact_file(pub_file, pub_len, "module")?;
    let private_loaded = if include_private {
        read_sibling_bytes_with_identity(&entry.public_path, "olean.private")?
    } else {
        None
    };
    let server_loaded = if include_private {
        read_sibling_bytes_with_identity(&entry.public_path, "olean.server")?
    } else {
        None
    };
    let private_id = private_loaded.as_ref().map(|(_, id)| *id);
    let server_id = server_loaded.as_ref().map(|(_, id)| *id);
    let private = private_loaded.map(|(b, _)| b);
    let server = server_loaded.map(|(b, _)| b);
    // Discovery and decoding are separated in time. Reject any on-disk drift
    // (missing/new private or server sidecars, size/inode/ctime changes, or
    // same-size header/import rewrites) instead of silently dropping a private
    // part or checking an inconsistent import closure.
    if private.is_some() != entry.has_private
        || server.is_some() != entry.has_server
        || pub_bytes.len() as u64 != entry.public_bytes
        || private.as_ref().map_or(0, |b| b.len() as u64) != entry.private_bytes
        || server.as_ref().map_or(0, |b| b.len() as u64) != entry.server_bytes
        || private_id != entry.private_id
        || server_id != entry.server_id
    {
        return Err(KernelError::new(
            "olean_changed_since_discovery",
            "module size, sidecar set, or file identity changed between discovery and decode",
        ));
    }
    let current = if let Some(priv_bytes) = private.as_deref() {
        metadata_with_private(
            &pub_bytes,
            Some((Cursor::new(priv_bytes), priv_bytes.len() as u64)),
            || Ok(server.as_deref().map(|b| (Cursor::new(b), b.len() as u64))),
        )?
    } else if let Some(srv_bytes) = server.as_deref() {
        metadata_with_private(
            &pub_bytes,
            Some((Cursor::new(srv_bytes), srv_bytes.len() as u64)),
            || Ok(None),
        )?
    } else {
        metadata_with_private::<Cursor<&[u8]>>(&pub_bytes, None, || Ok(None))?
    };
    if current.toolchain != entry.toolchain
        || current.imports != entry.imports
        || current.is_module != entry.is_module
        || current.import_flags != entry.import_flags
    {
        return Err(KernelError::new(
            "olean_changed_since_discovery",
            "module metadata changed between discovery and decode",
        ));
    }
    let mut digests = Vec::new();
    if collect_digests {
        digests.push(LoadedInputDigest {
            module: entry.name.clone(),
            kind: "olean",
            ext: "olean",
            bytes: pub_bytes.len() as u64,
            sha256: crate::receipt::sha256_hex(&pub_bytes),
        });
        if let Some(ref priv_bytes) = private {
            digests.push(LoadedInputDigest {
                module: entry.name.clone(),
                kind: "olean_private",
                ext: "olean.private",
                bytes: priv_bytes.len() as u64,
                sha256: crate::receipt::sha256_hex(priv_bytes),
            });
        }
        if let Some(ref srv_bytes) = server {
            digests.push(LoadedInputDigest {
                module: entry.name.clone(),
                kind: "olean_server",
                ext: "olean.server",
                bytes: srv_bytes.len() as u64,
                sha256: crate::receipt::sha256_hex(srv_bytes),
            });
        }
    }
    if let Some(priv_bytes) = private {
        let srv_bytes = server;
        let (arena, _constants, _upgrades) =
            lower_private_parts(&pub_bytes, srv_bytes.as_deref(), &priv_bytes)?;
        return Ok(DecodedLazyModule {
            arena,
            has_private: true,
            total_bytes: (pub_bytes.len() as u64)
                .saturating_add(priv_bytes.len() as u64)
                .saturating_add(srv_bytes.as_ref().map_or(0, |v| v.len() as u64)),
            digests,
        });
    }
    if let Some(srv_bytes) = server {
        let (arena, _constants, _upgrades) = lower_private_parts(&pub_bytes, None, &srv_bytes)?;
        return Ok(DecodedLazyModule {
            arena,
            has_private: false,
            total_bytes: (pub_bytes.len() as u64).saturating_add(srv_bytes.len() as u64),
            digests,
        });
    }
    let est_exprs = (pub_bytes.len() / 64).clamp(64, 1 << 24);
    let est_names = (est_exprs / 16).clamp(32, 1 << 20);
    let est_levels = (est_exprs / 64).clamp(16, 1 << 16);
    let est_decls = (est_exprs / 32).clamp(16, 1 << 18);
    let mut arena =
        GlobalArena::with_capacity_uninterned_exprs(est_names, est_levels, est_exprs, est_decls);
    load_olean_into_arena(&pub_bytes, &mut arena)?;
    Ok(DecodedLazyModule {
        arena,
        has_private: false,
        total_bytes: pub_bytes.len() as u64,
        digests,
    })
}

fn decode_wave_modules(
    wave_entries: &[LazyModuleEntry],
    include_private: bool,
    threads: usize,
    collect_digests: bool,
) -> Result<Vec<DecodedLazyModule>> {
    let worker_count = threads.min(wave_entries.len()).max(1);
    if worker_count == 1 {
        let mut shards = Vec::with_capacity(wave_entries.len());
        for entry in wave_entries {
            shards.push(
                decode_lazy_module(entry, include_private, collect_digests)
                    .map_err(|err| context(&entry.name, err))?,
            );
        }
        return Ok(shards);
    }

    let mut decoded_slots: Vec<Option<Result<DecodedLazyModule>>> =
        (0..wave_entries.len()).map(|_| None).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let shared_slots = Mutex::new(&mut decoded_slots);

    let worker = || loop {
        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some(entry) = wave_entries.get(i) else {
            break;
        };
        let res = decode_lazy_module(entry, include_private, collect_digests)
            .map_err(|err| context(&entry.name, err));
        shared_slots.lock().expect("wave decode slot")[i] = Some(res);
    };

    thread::scope(|scope| {
        let mut peers = Vec::with_capacity(worker_count.saturating_sub(1));
        for _ in 1..worker_count {
            match thread::Builder::new().spawn_scoped(scope, worker) {
                Ok(peer) => peers.push(peer),
                Err(_) => break,
            }
        }
        worker();
        for peer in peers {
            peer.join().expect("lazy wave decode worker panicked");
        }
    });

    let mut shards = Vec::with_capacity(wave_entries.len());
    for slot in decoded_slots {
        shards.push(slot.expect("decoded wave module")?);
    }
    Ok(shards)
}

#[inline]
fn lazy_expr_eq(arena: &GlobalArena, a: ExprId, b: ExprId) -> bool {
    a == b || super::equiv::expr_alpha_equiv(arena, a, arena, b)
}

struct PendingTheoremProof {
    shard_idx: usize,
    name: NameId,
    level_params: Box<[NameId]>,
    ty: ExprId,
    all: Box<[NameId]>,
    src_val: ExprId,
}

struct UndoTheoremSlot {
    slot: usize,
    stub_decl: Decl,
    stub_meta: DeclMeta,
    name: NameId,
    all: Box<[NameId]>,
}

/// Phase A shared by single-phase and two-phase lazy loaders:
/// 1. Pre-scan all `Decl::Theorem` in this wave into `pending_theorem_all`, checking `all`
///    consistency against previously verified theorems and other theorems in the wave so
///    same-wave `[Axiom, Axiom, Theorem]` orderings are never spuriously rejected;
/// 2. Selectively copy persistent declarations and proof-stripped theorem stubs into `arena`,
///    enforcing `all == orig_all` for duplicate theorems and `all == [name]` for axiom upgrades.
fn stage_wave_persistent(
    shards: &[DecodedLazyModule],
    remaps: &mut [SelectiveRemap],
    arena: &mut GlobalArena,
    verified_theorem_all: &FxHashMap<NameId, Box<[NameId]>>,
) -> Result<Vec<PendingTheoremProof>> {
    let mut pending_theorem_all: FxHashMap<NameId, Box<[NameId]>> = FxHashMap::default();
    for (shard_idx, shard) in shards.iter().enumerate() {
        let src = &shard.arena;
        let remap = &mut remaps[shard_idx];
        for d in &src.decls {
            if let Decl::Theorem { name, all, .. } = d {
                let r_name = remap.copy_name(src, arena, *name);
                let r_all = remap.copy_names(src, arena, all);
                if let Some(orig_all) = verified_theorem_all.get(&r_name) {
                    if orig_all.as_ref() != r_all.as_ref() {
                        return Err(KernelError::new(
                            "olean_duplicate_constant",
                            arena.format_name(r_name),
                        ));
                    }
                }
                match pending_theorem_all.entry(r_name) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        if entry.get().as_ref() != r_all.as_ref() {
                            return Err(KernelError::new(
                                "olean_duplicate_constant",
                                arena.format_name(r_name),
                            ));
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(r_all);
                    }
                }
            }
        }
    }

    let mut pending_proofs: Vec<PendingTheoremProof> = Vec::new();
    let mut wave_theorem_origin: FxHashSet<NameId> = FxHashSet::default();

    for (shard_idx, shard) in shards.iter().enumerate() {
        let src = &shard.arena;
        let remap = &mut remaps[shard_idx];
        let mut boundaries = Vec::with_capacity(src.num_decls() + 1);
        for d in &src.decls {
            boundaries.push(arena.num_decls() as u32);
            match d {
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                } => {
                    let r_name = remap.copy_name(src, arena, *name);
                    let r_lps = remap.copy_names(src, arena, level_params);
                    let r_ty = remap.copy_expr(src, arena, *ty);
                    let r_all = remap.copy_names(src, arena, all);
                    if let Some(id) = arena.get_decl_id(r_name) {
                        let sig_matches = matches!(
                            arena.get_decl(id),
                            Decl::Axiom {
                                level_params: ex_lps,
                                ty: ex_ty,
                                is_unsafe: false,
                                ..
                            } if ex_lps.as_ref() == r_lps.as_ref() && lazy_expr_eq(arena, *ex_ty, r_ty)
                        );
                        if !sig_matches {
                            return Err(KernelError::new(
                                "olean_duplicate_constant",
                                arena.format_name(r_name),
                            ));
                        }
                        if let Some(orig_all) = verified_theorem_all.get(&r_name) {
                            if orig_all.as_ref() != r_all.as_ref() {
                                return Err(KernelError::new(
                                    "olean_duplicate_constant",
                                    arena.format_name(r_name),
                                ));
                            }
                        } else if !wave_theorem_origin.contains(&r_name)
                            && r_all.as_ref() != [r_name]
                        {
                            // Upgrading a real public Axiom requires `all == [name]`.
                            return Err(KernelError::new(
                                "olean_duplicate_constant",
                                arena.format_name(r_name),
                            ));
                        }
                    } else {
                        // Push proof-stripped persistent stub before checkpoint!
                        arena.push_decl(Decl::Axiom {
                            name: r_name,
                            level_params: r_lps.clone(),
                            ty: r_ty,
                            is_unsafe: false,
                        });
                        wave_theorem_origin.insert(r_name);
                    }
                    pending_proofs.push(PendingTheoremProof {
                        shard_idx,
                        name: r_name,
                        level_params: r_lps,
                        ty: r_ty,
                        all: r_all,
                        src_val: *val,
                    });
                }
                Decl::Axiom {
                    name,
                    level_params,
                    ty,
                    is_unsafe,
                } => {
                    let r_name = remap.copy_name(src, arena, *name);
                    let r_lps = remap.copy_names(src, arena, level_params);
                    let r_ty = remap.copy_expr(src, arena, *ty);
                    if let Some(thm_all) = verified_theorem_all
                        .get(&r_name)
                        .or_else(|| pending_theorem_all.get(&r_name))
                    {
                        if *is_unsafe || thm_all.as_ref() != [r_name] {
                            return Err(KernelError::new(
                                "olean_duplicate_constant",
                                arena.format_name(r_name),
                            ));
                        }
                        if let Some(id) = arena.get_decl_id(r_name) {
                            let sig_matches = matches!(
                                arena.get_decl(id),
                                Decl::Axiom {
                                    level_params: ex_lps,
                                    ty: ex_ty,
                                    is_unsafe: false,
                                    ..
                                } if ex_lps.as_ref() == r_lps.as_ref()
                                    && lazy_expr_eq(arena, *ex_ty, r_ty)
                            );
                            if !sig_matches {
                                return Err(KernelError::new(
                                    "olean_duplicate_constant",
                                    arena.format_name(r_name),
                                ));
                            }
                        } else {
                            arena.push_decl(Decl::Axiom {
                                name: r_name,
                                level_params: r_lps,
                                ty: r_ty,
                                is_unsafe: false,
                            });
                        }
                    } else {
                        arena.push_decl(Decl::Axiom {
                            name: r_name,
                            level_params: r_lps,
                            ty: r_ty,
                            is_unsafe: *is_unsafe,
                        });
                    }
                }
                Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    all,
                } => {
                    let r_name = remap.copy_name(src, arena, *name);
                    let r_lps = remap.copy_names(src, arena, level_params);
                    let r_ty = remap.copy_expr(src, arena, *ty);
                    let r_val = remap.copy_expr(src, arena, *val);
                    let r_all = remap.copy_names(src, arena, all);
                    arena.push_decl(Decl::Definition {
                        name: r_name,
                        level_params: r_lps,
                        ty: r_ty,
                        val: r_val,
                        hints: *hints,
                        safety: *safety,
                        all: r_all,
                    });
                }
                Decl::Opaque {
                    name,
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    all,
                } => {
                    let r_name = remap.copy_name(src, arena, *name);
                    let r_lps = remap.copy_names(src, arena, level_params);
                    let r_ty = remap.copy_expr(src, arena, *ty);
                    let r_val = remap.copy_expr(src, arena, *val);
                    let r_all = remap.copy_names(src, arena, all);
                    arena.push_decl(Decl::Opaque {
                        name: r_name,
                        level_params: r_lps,
                        ty: r_ty,
                        val: r_val,
                        is_unsafe: *is_unsafe,
                        all: r_all,
                    });
                }
                Decl::Quot {
                    name,
                    level_params,
                    ty,
                    kind,
                } => {
                    let r_name = remap.copy_name(src, arena, *name);
                    let r_lps = remap.copy_names(src, arena, level_params);
                    let r_ty = remap.copy_expr(src, arena, *ty);
                    arena.push_decl(Decl::Quot {
                        name: r_name,
                        level_params: r_lps,
                        ty: r_ty,
                        kind: *kind,
                    });
                }
                Decl::Inductive(info) => {
                    let r_info = InductiveInfo {
                        name: remap.copy_name(src, arena, info.name),
                        level_params: remap.copy_names(src, arena, &info.level_params),
                        ty: remap.copy_expr(src, arena, info.ty),
                        num_params: info.num_params,
                        num_indices: info.num_indices,
                        all: remap.copy_names(src, arena, &info.all),
                        ctors: remap.copy_names(src, arena, &info.ctors),
                        num_nested: info.num_nested,
                        is_rec: info.is_rec,
                        is_unsafe: info.is_unsafe,
                        is_reflexive: info.is_reflexive,
                    };
                    arena.push_decl(Decl::Inductive(r_info));
                }
                Decl::Constructor(info) => {
                    let r_info = ConstructorInfo {
                        name: remap.copy_name(src, arena, info.name),
                        level_params: remap.copy_names(src, arena, &info.level_params),
                        ty: remap.copy_expr(src, arena, info.ty),
                        indep_ind: remap.copy_name(src, arena, info.indep_ind),
                        cidx: info.cidx,
                        num_params: info.num_params,
                        num_fields: info.num_fields,
                        is_unsafe: info.is_unsafe,
                    };
                    arena.push_decl(Decl::Constructor(r_info));
                }
                Decl::Recursor(info) => {
                    let rules = info
                        .rules
                        .iter()
                        .map(|r| RecursorRule {
                            ctor: remap.copy_name(src, arena, r.ctor),
                            nfields: r.nfields,
                            rhs: remap.copy_expr(src, arena, r.rhs),
                        })
                        .collect();
                    let r_info = RecursorInfo {
                        name: remap.copy_name(src, arena, info.name),
                        level_params: remap.copy_names(src, arena, &info.level_params),
                        ty: remap.copy_expr(src, arena, info.ty),
                        all: remap.copy_names(src, arena, &info.all),
                        num_params: info.num_params,
                        num_indices: info.num_indices,
                        num_motives: info.num_motives,
                        num_minors: info.num_minors,
                        rules,
                        k: info.k,
                        is_unsafe: info.is_unsafe,
                    };
                    arena.push_decl(Decl::Recursor(r_info));
                }
            }
        }
        boundaries.push(arena.num_decls() as u32);
        for &(mut span) in &src.inductive_blocks {
            for edge in [
                &mut span.types_start,
                &mut span.types_end,
                &mut span.ctors_start,
                &mut span.ctors_end,
                &mut span.recs_start,
                &mut span.recs_end,
            ] {
                *edge = boundaries[*edge as usize];
            }
            arena.inductive_blocks.push(span);
        }
    }

    Ok(pending_proofs)
}

/// Phase B shared helper: materialize pending theorem proof bodies strictly above `proof_ckpt`.
#[allow(clippy::too_many_arguments)]
fn materialize_wave_proofs(
    pending_proofs: Vec<PendingTheoremProof>,
    shards: &[DecodedLazyModule],
    remaps: &mut [SelectiveRemap],
    arena: &mut GlobalArena,
    verified_theorem_all: &FxHashMap<NameId, Box<[NameId]>>,
    wave_decl_start: usize,
    undo_slots: &mut Vec<UndoTheoremSlot>,
    materialized_slots: Option<&mut Vec<usize>>,
    upgraded_base_slots: Option<&mut Vec<usize>>,
    extra_theorems: &mut Vec<Decl>,
) -> Result<()> {
    let mut materialized_slots = materialized_slots;
    let mut upgraded_base_slots = upgraded_base_slots;
    let mut seen_slot_in_wave: FxHashSet<usize> = FxHashSet::default();

    for pt in pending_proofs {
        let Some(slot_id) = arena.get_decl_id(pt.name) else {
            continue;
        };
        let slot = slot_id.0 as usize;
        let is_primary =
            !verified_theorem_all.contains_key(&pt.name) && seen_slot_in_wave.insert(slot);
        if is_primary {
            if !matches!(arena.decls[slot], Decl::Axiom { .. }) {
                return Err(KernelError::new(
                    "olean_duplicate_constant",
                    arena.format_name(pt.name),
                ));
            }
            let r_val =
                remaps[pt.shard_idx].copy_expr(&shards[pt.shard_idx].arena, arena, pt.src_val);
            let orig_all = pt.all.clone();
            let thm_decl = Decl::Theorem {
                name: pt.name,
                level_params: pt.level_params,
                ty: pt.ty,
                val: r_val,
                all: pt.all,
            };
            // Push computes exact DeclMeta without modifying decl_by_name (already mapped to `slot`),
            // then swap_remove moves the old stub into the undo log without cloning its levels.
            arena.push_decl(thm_decl);
            let stub_decl = arena.decls.swap_remove(slot);
            let stub_meta = arena.decl_meta.swap_remove(slot);
            undo_slots.push(UndoTheoremSlot {
                slot,
                stub_decl,
                stub_meta,
                name: pt.name,
                all: orig_all,
            });
            if let Some(slots) = materialized_slots.as_deref_mut() {
                slots.push(slot);
            }
            if slot < wave_decl_start {
                if let Some(upgraded) = upgraded_base_slots.as_deref_mut() {
                    upgraded.push(slot);
                }
            }
        } else {
            let sig_and_all_ok = match &arena.decls[slot] {
                Decl::Theorem {
                    level_params: cur_lps,
                    ty: cur_ty,
                    all: cur_all,
                    ..
                } => {
                    cur_lps.as_ref() == pt.level_params.as_ref()
                        && lazy_expr_eq(arena, *cur_ty, pt.ty)
                        && cur_all.as_ref() == pt.all.as_ref()
                }
                Decl::Axiom {
                    level_params: cur_lps,
                    ty: cur_ty,
                    is_unsafe: false,
                    ..
                } => {
                    verified_theorem_all
                        .get(&pt.name)
                        .is_some_and(|orig_all| orig_all.as_ref() == pt.all.as_ref())
                        && cur_lps.as_ref() == pt.level_params.as_ref()
                        && lazy_expr_eq(arena, *cur_ty, pt.ty)
                }
                Decl::Axiom { .. }
                | Decl::Definition { .. }
                | Decl::Opaque { .. }
                | Decl::Quot { .. }
                | Decl::Inductive(_)
                | Decl::Constructor(_)
                | Decl::Recursor(_) => false,
            };
            if !sig_and_all_ok {
                return Err(KernelError::new(
                    "olean_duplicate_constant",
                    arena.format_name(pt.name),
                ));
            }
            let r_val =
                remaps[pt.shard_idx].copy_expr(&shards[pt.shard_idx].arena, arena, pt.src_val);
            let same_as_materialized = matches!(
                &arena.decls[slot],
                Decl::Theorem {
                    level_params: cur_lps,
                    ty: cur_ty,
                    val: cur_val,
                    all: cur_all,
                    ..
                } if cur_lps.as_ref() == pt.level_params.as_ref()
                    && lazy_expr_eq(arena, *cur_ty, pt.ty)
                    && lazy_expr_eq(arena, *cur_val, r_val)
                    && cur_all.as_ref() == pt.all.as_ref()
            );
            if !same_as_materialized {
                let already_queued = extra_theorems.iter().any(|ex| {
                    matches!(
                        ex,
                        Decl::Theorem {
                            name: ex_name,
                            level_params: ex_lps,
                            ty: ex_ty,
                            val: ex_val,
                            all: ex_all,
                        } if *ex_name == pt.name
                            && ex_lps.as_ref() == pt.level_params.as_ref()
                            && lazy_expr_eq(arena, *ex_ty, pt.ty)
                            && lazy_expr_eq(arena, *ex_val, r_val)
                            && ex_all.as_ref() == pt.all.as_ref()
                    )
                });
                if !already_queued {
                    extra_theorems.push(Decl::Theorem {
                        name: pt.name,
                        level_params: pt.level_params,
                        ty: pt.ty,
                        val: r_val,
                        all: pt.all,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Stream a module closure in memory-budgeted topological waves, materializing each wave's
/// `Decl::Theorem` proof bodies strictly above `GlobalArena::checkpoint()`, invoking `verify_wave`,
/// and immediately reclaiming all proof-exclusive expressions via `GlobalArena::rollback()`.
pub fn load_closure_lazy_with_hook<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    mut verify_wave: F,
) -> Result<(GlobalArena, LazyClosureSummary)>
where
    F: FnMut(&GlobalArena, &LazyWaveContext<'_>) -> Result<()>,
{
    let total_start = Instant::now();
    let threads = clamp_loader_threads(num_threads);

    let plan = plan_lazy_closure(search, entries, options, threads)?;
    let waves = partition_into_waves(&plan.load_order, options.wave_budget_bytes);

    let mut arena = GlobalArena::new_uninterned();
    let mut verified_theorem_all: FxHashMap<NameId, Box<[NameId]>> = FxHashMap::default();
    let mut hook_time = Duration::ZERO;
    let mut summary = LazyClosureSummary {
        modules: plan.load_order.len(),
        waves: waves.len(),
        discovery_time: plan.discovery_time,
        ..LazyClosureSummary::default()
    };

    let use_prefetch = options.prefetch_next_wave && threads >= 2 && waves.len() >= 2;
    let prefetch_threads = (threads / 2).max(1);
    let mut prefetched: Option<Result<Vec<DecodedLazyModule>>> = None;

    for (wave_index, range) in waves.iter().cloned().enumerate() {
        let wave_entries = &plan.load_order[range];
        let wave_mod_names: Vec<String> = wave_entries.iter().map(|e| e.name.clone()).collect();

        // 1. Acquire decoded modules for this wave (from 1-wave lookahead prefetch if active,
        //    otherwise decode directly now), releasing raw file bytes immediately.
        let shards = match prefetched.take() {
            Some(res) => res?,
            None => decode_wave_modules(wave_entries, options.include_private, threads, false)?,
        };
        let next_entries = if use_prefetch && wave_index + 1 < waves.len() {
            Some(&plan.load_order[waves[wave_index + 1].clone()])
        } else {
            None
        };

        let run_wave_body = || -> Result<()> {
            let mut wave_bytes = 0u64;
            for m in &shards {
                wave_bytes = wave_bytes.saturating_add(m.total_bytes);
                if m.has_private {
                    summary.private_files_loaded += 1;
                }
            }
            summary.total_bytes = summary.total_bytes.saturating_add(wave_bytes);

            let exprs_before_wave = arena.num_exprs();
            let wave_decl_start = arena.num_decls();
            let wave_block_start = arena.inductive_blocks.len();

            // 2. Phase A: Selective-copy ONLY persistent declarations & theorem signatures (NO theorem `val`s!).
            let mut remaps: Vec<SelectiveRemap> = shards
                .iter()
                .map(|s| SelectiveRemap::new(&s.arena))
                .collect();
            let pending_proofs =
                stage_wave_persistent(&shards, &mut remaps, &mut arena, &verified_theorem_all)?;

            // Reconcile cross-module re-exports across the newly appended persistent wave suffix.
            merge_reexports(&mut arena, wave_decl_start, wave_block_start)?;

            let persistent_decls_added = arena.num_decls() - wave_decl_start;
            // 3. Checkpoint AFTER all persistent signatures & defs, BEFORE any wave theorem proof terms!
            let proof_ckpt = arena.checkpoint();

            // 4. Phase B: Materialize wave theorem proof bodies strictly ABOVE `proof_ckpt`.
            let mut undo_slots: Vec<UndoTheoremSlot> = Vec::with_capacity(pending_proofs.len());
            let mut extra_theorems: Vec<Decl> = Vec::new();
            let mut upgraded_base_slots: Vec<usize> = Vec::new();
            materialize_wave_proofs(
                pending_proofs,
                &shards,
                &mut remaps,
                &mut arena,
                &verified_theorem_all,
                wave_decl_start,
                &mut undo_slots,
                None,
                Some(&mut upgraded_base_slots),
                &mut extra_theorems,
            )?;

            // Release all decoded wave shards and remap tables BEFORE wave topo-sort & verification!
            drop(remaps);
            drop(shards);

            let exprs_peak_in_wave = arena.num_exprs();
            if exprs_peak_in_wave > summary.peak_expr_nodes {
                summary.peak_expr_nodes = exprs_peak_in_wave;
            }

            let verify_res = match crate::kernel::decl::topo_sort_arena_range_with_upgrades(
                &mut arena,
                wave_decl_start,
                &upgraded_base_slots,
            ) {
                Ok(()) => {
                    let mut materialized_slots: Vec<usize> = Vec::with_capacity(undo_slots.len());
                    for u in &mut undo_slots {
                        let post_topo_slot = arena
                            .get_decl_id(u.name)
                            .expect("materialized theorem remains indexed after wave topo-sort")
                            .0 as usize;
                        u.slot = post_topo_slot;
                        materialized_slots.push(post_topo_slot);
                    }

                    // 5. Phase C: Invoke caller's verification hook while wave theorem proofs are materialized.
                    let wave_ctx = LazyWaveContext {
                        wave_index,
                        module_names: &wave_mod_names,
                        wave_decl_start,
                        wave_decl_end: arena.num_decls(),
                        proof_ckpt_exprs: proof_ckpt.exprs_len,
                        materialized_theorem_slots: &materialized_slots,
                        extra_theorems: &extra_theorems,
                    };
                    let hook_start = Instant::now();
                    let res = verify_wave(&arena, &wave_ctx);
                    hook_time += hook_start.elapsed();
                    res
                }
                Err(err) => Err(err),
            };

            // 6. Phase D: Unconditionally demote verified theorems back to proof-stripped stubs & reclaim!
            drop(extra_theorems);
            let theorems_materialized = undo_slots.len();
            for u in undo_slots {
                arena.decls[u.slot] = u.stub_decl;
                arena.decl_meta[u.slot] = u.stub_meta;
                if verify_res.is_ok() {
                    verified_theorem_all.insert(u.name, u.all);
                }
            }
            arena.rollback(proof_ckpt);

            verify_res?;

            let exprs_after_reclaim = arena.num_exprs();
            let exprs_reclaimed = exprs_peak_in_wave.saturating_sub(exprs_after_reclaim);
            summary.theorems_verified_and_stripped += theorems_materialized;
            summary.total_exprs_reclaimed += exprs_reclaimed;
            summary.wave_reports.push(LazyWaveReport {
                wave_index,
                modules: wave_mod_names.len(),
                wave_bytes,
                persistent_decls_added,
                theorems_materialized,
                exprs_before_wave,
                exprs_peak_in_wave,
                exprs_after_reclaim,
                exprs_reclaimed,
            });
            Ok(())
        };

        if let Some(next_wave_entries) = next_entries {
            let include_priv = options.include_private;
            let (body_res, next_res) = thread::scope(|scope| {
                let handle = scope.spawn(move || {
                    decode_wave_modules(next_wave_entries, include_priv, prefetch_threads, false)
                });
                let body_res = run_wave_body();
                let next_res = handle.join().expect("lazy wave prefetch worker panicked");
                (body_res, next_res)
            });
            body_res?;
            prefetched = Some(next_res);
        } else {
            run_wave_body()?;
        }
    }

    summary.total_decls = arena.num_decls();
    summary.retained_expr_nodes = arena.num_exprs();
    if summary.retained_expr_nodes > summary.peak_expr_nodes {
        summary.peak_expr_nodes = summary.retained_expr_nodes;
    }
    summary.elapsed = total_start.elapsed();
    summary.loading_time = summary.elapsed.saturating_sub(hook_time);
    Ok((arena, summary))
}

/// Two-phase streaming wave loader that verifies durable declarations & theorem signatures BEFORE
/// taking `GlobalArena::checkpoint()` (so durable `MonotonicSessionCache` entries stay warm across
/// waves with zero ephemeral `ExprId` references), then materializes wave theorem proof bodies
/// strictly above the checkpoint, invokes `verify_theorems`, and immediately demotes & rolls back.
pub fn load_closure_lazy_with_two_phase_hooks<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    on_stage: F,
) -> Result<(GlobalArena, LazyClosureSummary)>
where
    F: FnMut(&GlobalArena, LazyWaveStage<'_>) -> Result<()>,
{
    load_closure_lazy_with_two_phase_hooks_and_digests(
        search,
        entries,
        options,
        num_threads,
        None,
        on_stage,
    )
}

/// Two-phase streaming wave loader that also optionally collects exact SHA-256 digests of every
/// decoded `.olean`/sidecar buffer in each wave for zero-TOCTOU receipt generation.
pub fn load_closure_lazy_with_two_phase_hooks_and_digests<F>(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
    mut digests: Option<&mut Vec<LoadedInputDigest>>,
    mut on_stage: F,
) -> Result<(GlobalArena, LazyClosureSummary)>
where
    F: FnMut(&GlobalArena, LazyWaveStage<'_>) -> Result<()>,
{
    let total_start = Instant::now();
    let threads = clamp_loader_threads(num_threads);

    let plan = plan_lazy_closure(search, entries, options, threads)?;
    let waves = partition_into_waves(&plan.load_order, options.wave_budget_bytes);

    let mut arena = GlobalArena::new_uninterned();
    let mut verified_theorem_all: FxHashMap<NameId, Box<[NameId]>> = FxHashMap::default();
    let mut hook_time = Duration::ZERO;
    let mut summary = LazyClosureSummary {
        modules: plan.load_order.len(),
        waves: waves.len(),
        discovery_time: plan.discovery_time,
        ..LazyClosureSummary::default()
    };

    let use_prefetch = options.prefetch_next_wave && threads >= 2 && waves.len() >= 2;
    let prefetch_threads = (threads / 2).max(1);
    let collect_digests = digests.is_some();
    let mut prefetched: Option<Result<Vec<DecodedLazyModule>>> = None;

    for (wave_index, range) in waves.iter().cloned().enumerate() {
        let wave_entries = &plan.load_order[range];
        let wave_mod_names: Vec<String> = wave_entries.iter().map(|e| e.name.clone()).collect();

        let mut shards = match prefetched.take() {
            Some(res) => res?,
            None => decode_wave_modules(
                wave_entries,
                options.include_private,
                threads,
                collect_digests,
            )?,
        };
        let next_entries = if use_prefetch && wave_index + 1 < waves.len() {
            Some(&plan.load_order[waves[wave_index + 1].clone()])
        } else {
            None
        };

        let run_wave_body = || -> Result<()> {
            let mut wave_bytes = 0u64;
            for m in &mut shards {
                wave_bytes = wave_bytes.saturating_add(m.total_bytes);
                if m.has_private {
                    summary.private_files_loaded += 1;
                }
                if let Some(out) = digests.as_deref_mut() {
                    out.append(&mut m.digests);
                }
            }
            summary.total_bytes = summary.total_bytes.saturating_add(wave_bytes);

            let exprs_before_wave = arena.num_exprs();
            let wave_decl_start = arena.num_decls();
            let wave_block_start = arena.inductive_blocks.len();

            // 2. Phase A: Selective-copy ONLY persistent declarations & theorem stubs (NO theorem `val`s!).
            let mut remaps: Vec<SelectiveRemap> = shards
                .iter()
                .map(|s| SelectiveRemap::new(&s.arena))
                .collect();
            let pending_proofs =
                stage_wave_persistent(&shards, &mut remaps, &mut arena, &verified_theorem_all)?;

            // Reconcile cross-module re-exports and topologically order the persistent wave suffix
            // BEFORE checkpointing or materializing any ephemeral theorem proof bodies!
            merge_reexports(&mut arena, wave_decl_start, wave_block_start)?;
            crate::kernel::decl::topo_sort_arena_range(&mut arena, wave_decl_start)?;

            let persistent_decls_added = arena.num_decls() - wave_decl_start;
            // 3. Checkpoint AFTER all persistent signatures & defs, BEFORE any wave theorem proof terms!
            let proof_ckpt = arena.checkpoint();

            // 4. Phase A2: Verify all durable declarations & theorem signatures while ZERO ephemeral
            //    proof expressions exist in `arena`.
            let durable_ctx = LazyDurableWaveContext {
                wave_index,
                module_names: &wave_mod_names,
                wave_decl_start,
                wave_decl_end: arena.num_decls(),
            };
            let durable_hook_start = Instant::now();
            let durable_res = on_stage(&arena, LazyWaveStage::Durable(durable_ctx));
            hook_time += durable_hook_start.elapsed();
            durable_res?;

            // 5. Phase B: Materialize wave theorem proof bodies strictly ABOVE `proof_ckpt`.
            let mut undo_slots: Vec<UndoTheoremSlot> = Vec::with_capacity(pending_proofs.len());
            let mut materialized_slots: Vec<usize> = Vec::with_capacity(pending_proofs.len());
            let mut extra_theorems: Vec<Decl> = Vec::new();
            materialize_wave_proofs(
                pending_proofs,
                &shards,
                &mut remaps,
                &mut arena,
                &verified_theorem_all,
                wave_decl_start,
                &mut undo_slots,
                Some(&mut materialized_slots),
                None,
                &mut extra_theorems,
            )?;

            // Release all decoded wave shards and remap tables BEFORE theorem verification runs!
            drop(remaps);
            drop(shards);

            let exprs_peak_in_wave = arena.num_exprs();
            if exprs_peak_in_wave > summary.peak_expr_nodes {
                summary.peak_expr_nodes = exprs_peak_in_wave;
            }

            // 6. Phase C: Verify materialized wave theorem proof bodies against warm durable cache.
            let wave_ctx = LazyWaveContext {
                wave_index,
                module_names: &wave_mod_names,
                wave_decl_start,
                wave_decl_end: arena.num_decls(),
                proof_ckpt_exprs: proof_ckpt.exprs_len,
                materialized_theorem_slots: &materialized_slots,
                extra_theorems: &extra_theorems,
            };
            let hook_start = Instant::now();
            let verify_res = on_stage(&arena, LazyWaveStage::Theorems(wave_ctx));
            hook_time += hook_start.elapsed();

            // 7. Phase D: Unconditionally demote verified theorems back to proof-stripped stubs & reclaim!
            drop(extra_theorems);
            let theorems_materialized = undo_slots.len();
            for u in undo_slots {
                arena.decls[u.slot] = u.stub_decl;
                arena.decl_meta[u.slot] = u.stub_meta;
                if verify_res.is_ok() {
                    verified_theorem_all.insert(u.name, u.all);
                }
            }
            arena.rollback(proof_ckpt);

            verify_res?;

            let exprs_after_reclaim = arena.num_exprs();
            let exprs_reclaimed = exprs_peak_in_wave.saturating_sub(exprs_after_reclaim);
            summary.theorems_verified_and_stripped += theorems_materialized;
            summary.total_exprs_reclaimed += exprs_reclaimed;
            summary.wave_reports.push(LazyWaveReport {
                wave_index,
                modules: wave_mod_names.len(),
                wave_bytes,
                persistent_decls_added,
                theorems_materialized,
                exprs_before_wave,
                exprs_peak_in_wave,
                exprs_after_reclaim,
                exprs_reclaimed,
            });
            Ok(())
        };

        if let Some(next_wave_entries) = next_entries {
            let include_priv = options.include_private;
            let (body_res, next_res) = thread::scope(|scope| {
                let handle = scope.spawn(move || {
                    decode_wave_modules(
                        next_wave_entries,
                        include_priv,
                        prefetch_threads,
                        collect_digests,
                    )
                });
                let body_res = run_wave_body();
                let next_res = handle.join().expect("lazy wave prefetch worker panicked");
                (body_res, next_res)
            });
            body_res?;
            prefetched = Some(next_res);
        } else {
            run_wave_body()?;
        }
    }

    summary.total_decls = arena.num_decls();
    summary.retained_expr_nodes = arena.num_exprs();
    if summary.retained_expr_nodes > summary.peak_expr_nodes {
        summary.peak_expr_nodes = summary.retained_expr_nodes;
    }
    summary.elapsed = total_start.elapsed();
    summary.loading_time = summary.elapsed.saturating_sub(hook_time);
    Ok((arena, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selective_remap_preserves_shared_dag_and_proof_checkpoint() {
        fn roots(arena: &mut GlobalArena) -> (ExprId, ExprId) {
            let n = arena.intern_name_str(NameId::ANONYMOUS, "f");
            let u = arena.intern_name_num(n, 7);
            let param = arena.intern_level(LevelNode::Param(u));
            let succ = arena.intern_level(LevelNode::Succ(param));
            let max = arena.intern_level(LevelNode::Max(succ, succ));
            let imax = arena.intern_level(LevelNode::IMax(max, param));
            let sig = arena.intern_const(n, &[imax, LevelId::ZERO, max]);
            let proof_name = arena.intern_name_str(n, "proof");
            let leaf = arena.intern_const(proof_name, &[]);
            let proj = arena.intern_proj(proof_name, 1, leaf);
            let annot = arena.intern_mdata(proj);
            let mut body = arena.intern_let(n, sig, annot, leaf, true);
            for _ in 0..16_384 {
                body = arena.intern_app(body, body);
            }
            let lam = arena.intern_lam(u, sig, body, BinderInfo::Implicit);
            (sig, arena.intern_forall(n, sig, lam, BinderInfo::Default))
        }

        let mut src = GlobalArena::new();
        let (sig, proof) = roots(&mut src);
        src.intern_str("unreachable");
        let mut dst = GlobalArena::new();
        // Ensure that name, level and expression IDs differ between arenas.
        dst.intern_name_str(NameId::ANONYMOUS, "unrelated");
        dst.intern_level(LevelNode::Succ(LevelId::ZERO));
        dst.intern_bvar(0);
        let mut remap = SelectiveRemap::new(&src);
        let mapped_sig = remap.copy_expr(&src, &mut dst, sig);
        assert_eq!(dst.num_exprs(), 2);
        assert!(dst.lookup_name_path(&["f", "proof"]).is_none());

        let checkpoint = dst.checkpoint();
        let mapped_proof = remap.copy_expr(&src, &mut dst, proof);
        assert_eq!(remap.copy_expr(&src, &mut dst, proof), mapped_proof);
        assert!(dst.lookup_str("unreachable").is_none());
        let copied = dst.num_exprs();
        // Rebuilding in the destination must hit the same interned nodes.
        assert_eq!(roots(&mut dst), (mapped_sig, mapped_proof));
        assert_eq!(dst.num_exprs(), copied);
        let binder = dst.get_expr_binder(mapped_proof).unwrap();
        assert_eq!(dst.format_name(binder.name), "f");
        dst.rollback(checkpoint);
        assert_eq!(dst.num_exprs(), 2);
        assert!(dst.lookup_name_path(&["f", "proof"]).is_none());
        assert_eq!(dst.get_const_levels(mapped_sig).len(), 3);
    }
}

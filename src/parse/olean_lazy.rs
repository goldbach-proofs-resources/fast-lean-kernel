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
        context, merge_reexports, metadata_with_private, LoadOptions, Metadata, OleanSearchPath,
        ResolveCache, Toolchain,
    },
    olean_private::reconcile,
};
use crate::arena::intern::{DeclMeta, GlobalArena};
use crate::types::*;
use rustc_hash::FxHashSet;
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, File},
    io::{self, BufReader, Cursor, Read},
    path::{Path, PathBuf},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, KernelError>;

const DEFAULT_WAVE_BUDGET_BYTES: u64 = 32 * 1024 * 1024;

fn io_error(e: io::Error) -> KernelError {
    KernelError::new("olean_io", e.to_string())
}

fn invalid(detail: &str) -> KernelError {
    KernelError::new("olean_format", detail)
}

/// Configuration for streaming wave-batched lazy proof materialization.
#[derive(Clone, Debug)]
pub struct LazyLoadOptions {
    pub base: LoadOptions,
    /// Target byte budget of `.olean` + sidecar inputs decoded per topological wave.
    pub wave_budget_bytes: u64,
    /// Load `.olean.private` / `.olean.server` sidecars when present.
    pub include_private: bool,
}

impl Default for LazyLoadOptions {
    fn default() -> Self {
        Self {
            base: LoadOptions::default(),
            wave_budget_bytes: DEFAULT_WAVE_BUDGET_BYTES,
            include_private: true,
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

fn open_sibling_readonly(public: &Path, extension: &str) -> Result<Option<(File, u64)>> {
    let path = public.with_extension(extension);
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_error(e)),
        Ok(_) => {}
    }
    let resolved = fs::canonicalize(&path).map_err(io_error)?;
    if resolved.parent() != public.parent() {
        return Err(KernelError::new(
            "olean_path_escape",
            path.display().to_string(),
        ));
    }
    let file = File::open(&resolved).map_err(io_error)?;
    let meta = file.metadata().map_err(io_error)?;
    if !meta.is_file() {
        return Err(KernelError::new(
            "olean_io",
            format!("{} is not a regular file", path.display()),
        ));
    }
    Ok(Some((file, meta.len())))
}

fn read_sibling_bytes(public: &Path, extension: &str) -> Result<Option<Vec<u8>>> {
    let Some((mut file, raw_len)) = open_sibling_readonly(public, extension)? else {
        return Ok(None);
    };
    let len = usize::try_from(raw_len).map_err(|_| invalid("sidecar length overflow"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| invalid("sidecar too large"))?;
    bytes.resize(len, 0);
    file.read_exact(&mut bytes).map_err(io_error)?;
    if file.read(&mut [0]).map_err(io_error)? != 0 {
        return Err(KernelError::new("olean_io", "sidecar grew during read"));
    }
    Ok(Some(bytes))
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
    let path = cache.resolve(module)?;
    let pub_meta = fs::metadata(&path).map_err(io_error)?;
    if !pub_meta.is_file() {
        return Err(KernelError::new(
            "olean_io",
            format!("{} is not a regular file", path.display()),
        ));
    }
    // Read header/imports using streaming BufReader when private is absent, or public slice
    // briefly dropped right after metadata extraction so zero file bytes remain in RAM.
    let (meta, public_bytes, has_private, private_bytes, server_bytes) = if include_private {
        let priv_sidecar = open_sibling_readonly(&path, "olean.private")?;
        let has_private = priv_sidecar.is_some();
        let private_bytes = priv_sidecar.as_ref().map_or(0, |&(_, len)| len);
        let srv_sidecar = if has_private {
            open_sibling_readonly(&path, "olean.server")?
        } else {
            None
        };
        let server_bytes = srv_sidecar.as_ref().map_or(0, |&(_, len)| len);
        let pub_bytes_tmp = fs::read(&path).map_err(io_error)?;
        let public_bytes = pub_bytes_tmp.len() as u64;
        let mut srv_slot = srv_sidecar.map(|(f, len)| (BufReader::new(f), len));
        let meta = metadata_with_private(
            &pub_bytes_tmp,
            priv_sidecar.map(|(f, len)| (BufReader::new(f), len)),
            || Ok(srv_slot.take()),
        )?;
        // `pub_bytes_tmp` dropped immediately here — never retained across closure discovery!
        (meta, public_bytes, has_private, private_bytes, server_bytes)
    } else {
        let file = File::open(&path).map_err(io_error)?;
        let public_bytes = file.metadata().map_err(io_error)?.len();
        let meta = super::olean_loader::metadata(BufReader::new(file), public_bytes)?;
        (meta, public_bytes, false, 0, 0)
    };
    let entry = LazyModuleEntry {
        name: module.to_owned(),
        public_path: path,
        has_private,
        public_bytes,
        private_bytes,
        server_bytes,
        imports: meta.imports.clone(),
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
    let threads = if num_threads == 0 {
        thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        num_threads
    }
    .max(1);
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

    let mut discovered: HashMap<String, Result<DiscoveredMeta>> = HashMap::new();
    let shared_queue = Mutex::new((queue, scheduled));
    let shared_out = Mutex::new(&mut discovered);

    // Parallel BFS discovery over metadata only.
    loop {
        let batch: Vec<String> = {
            let mut q = shared_queue.lock().expect("lazy discover queue");
            let mut items = Vec::new();
            while items.len() < threads * 4 {
                if let Some(m) = q.0.pop_front() {
                    items.push(m);
                } else {
                    break;
                }
            }
            items
        };
        if batch.is_empty() {
            break;
        }
        let workers = threads.min(batch.len());
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let batch_results: Vec<Mutex<Vec<(String, Result<DiscoveredMeta>)>>> =
            (0..workers).map(|_| Mutex::new(Vec::new())).collect();

        thread::scope(|scope| {
            for slot in &batch_results {
                scope.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(mod_name) = batch.get(i) else {
                            break;
                        };
                        let res = inspect_module_metadata(&cache, mod_name, include_private);
                        local.push((mod_name.clone(), res));
                    }
                    slot.lock().expect("worker slot").extend(local);
                });
            }
        });

        let mut q = shared_queue.lock().expect("lazy discover queue");
        let mut out = shared_out.lock().expect("lazy discover out");
        for slot in batch_results {
            for (name, res) in slot.into_inner().expect("worker slot") {
                if let Ok(ref dm) = res {
                    for imp in &dm.meta.imports {
                        if q.1.insert(imp.clone()) {
                            q.0.push_back(imp.clone());
                        }
                    }
                }
                out.insert(name, res);
            }
        }
    }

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
        let dm = discovered
            .remove(&name)
            .expect("ordered module present")?;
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
pub fn partition_into_waves(entries: &[LazyModuleEntry], wave_budget_bytes: u64) -> Vec<std::ops::Range<usize>> {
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
}

impl SelectiveRemap {
    fn new(src: &GlobalArena) -> Self {
        Self {
            names: vec![u32::MAX; src.num_names()],
            levels: vec![u32::MAX; src.num_levels()],
            exprs: vec![u32::MAX; src.num_exprs()],
        }
    }

    fn copy_name(&mut self, src: &GlobalArena, dst: &mut GlobalArena, root: NameId) -> NameId {
        if self.names[root.0 as usize] != u32::MAX {
            return NameId(self.names[root.0 as usize]);
        }
        let mut chain = Vec::new();
        let mut cur = root;
        while self.names[cur.0 as usize] == u32::MAX {
            chain.push(cur);
            match src.get_name(cur) {
                NameNode::Anonymous => {
                    self.names[cur.0 as usize] = NameId::ANONYMOUS.0;
                    chain.pop();
                    break;
                }
                NameNode::Str { parent, .. } | NameNode::Num { parent, .. } => cur = *parent,
            }
        }
        while let Some(nid) = chain.pop() {
            if self.names[nid.0 as usize] != u32::MAX {
                continue;
            }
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
        let mut stack: Vec<(LevelId, bool)> = vec![(root, false)];
        while let Some((lid, expanded)) = stack.pop() {
            if self.levels[lid.0 as usize] != u32::MAX {
                continue;
            }
            let node = src.get_level(lid);
            if !expanded {
                stack.push((lid, true));
                match node {
                    LevelNode::Zero | LevelNode::Param(_) => {}
                    LevelNode::Succ(a) => {
                        if self.levels[a.0 as usize] == u32::MAX {
                            stack.push((a, false));
                        }
                    }
                    LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                        if self.levels[b.0 as usize] == u32::MAX {
                            stack.push((b, false));
                        }
                        if self.levels[a.0 as usize] == u32::MAX {
                            stack.push((a, false));
                        }
                    }
                }
            } else {
                let remapped = match node {
                    LevelNode::Zero => LevelNode::Zero,
                    LevelNode::Succ(a) => LevelNode::Succ(LevelId(self.levels[a.0 as usize])),
                    LevelNode::Max(a, b) => LevelNode::Max(
                        LevelId(self.levels[a.0 as usize]),
                        LevelId(self.levels[b.0 as usize]),
                    ),
                    LevelNode::IMax(a, b) => LevelNode::IMax(
                        LevelId(self.levels[a.0 as usize]),
                        LevelId(self.levels[b.0 as usize]),
                    ),
                    LevelNode::Param(n) => LevelNode::Param(self.copy_name(src, dst, n)),
                };
                self.levels[lid.0 as usize] = dst.intern_level(remapped).0;
            }
        }
        LevelId(self.levels[root.0 as usize])
    }

    fn copy_expr(&mut self, src: &GlobalArena, dst: &mut GlobalArena, root: ExprId) -> ExprId {
        if self.exprs[root.0 as usize] != u32::MAX {
            return ExprId(self.exprs[root.0 as usize]);
        }
        let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
        let mut lvls_buf: Vec<LevelId> = Vec::new();
        while let Some((eid, expanded)) = stack.pop() {
            if self.exprs[eid.0 as usize] != u32::MAX {
                continue;
            }
            let e = src.get_expr(eid);
            if !expanded {
                stack.push((eid, true));
                match e.tag {
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        if self.exprs[e.b as usize] == u32::MAX {
                            stack.push((ExprId(e.b), false));
                        }
                        if self.exprs[e.a as usize] == u32::MAX {
                            stack.push((ExprId(e.a), false));
                        }
                    }
                    ExprTag::LetE => {
                        if self.exprs[e.c as usize] == u32::MAX {
                            stack.push((ExprId(e.c), false));
                        }
                        if self.exprs[e.b as usize] == u32::MAX {
                            stack.push((ExprId(e.b), false));
                        }
                        if self.exprs[e.a as usize] == u32::MAX {
                            stack.push((ExprId(e.a), false));
                        }
                    }
                    ExprTag::MData => {
                        if self.exprs[e.a as usize] == u32::MAX {
                            stack.push((ExprId(e.a), false));
                        }
                    }
                    ExprTag::Proj => {
                        if self.exprs[e.c as usize] == u32::MAX {
                            stack.push((ExprId(e.c), false));
                        }
                    }
                    ExprTag::BVar
                    | ExprTag::Sort
                    | ExprTag::Const
                    | ExprTag::LitNat
                    | ExprTag::LitStr
                    | ExprTag::FVar => {}
                }
            } else {
                let out = match e.tag {
                    ExprTag::BVar => dst.intern_bvar(e.a),
                    ExprTag::Sort => {
                        let u = self.copy_level(src, dst, LevelId(e.a));
                        dst.intern_sort(u)
                    }
                    ExprTag::Const => {
                        let nm = self.copy_name(src, dst, NameId(e.a));
                        lvls_buf.clear();
                        for &u in src.get_const_levels_from_hot(e) {
                            lvls_buf.push(self.copy_level(src, dst, u));
                        }
                        dst.intern_const(nm, &lvls_buf)
                    }
                    ExprTag::App => {
                        dst.intern_app(ExprId(self.exprs[e.a as usize]), ExprId(self.exprs[e.b as usize]))
                    }
                    ExprTag::Lam | ExprTag::ForallE => {
                        let b = src.get_binder(e.c);
                        let nm = self.copy_name(src, dst, b.name);
                        let da = ExprId(self.exprs[e.a as usize]);
                        let db = ExprId(self.exprs[e.b as usize]);
                        if e.tag == ExprTag::Lam {
                            dst.intern_lam(nm, da, db, b.info)
                        } else {
                            dst.intern_forall(nm, da, db, b.info)
                        }
                    }
                    ExprTag::LetE => dst.intern_let(
                        NameId::ANONYMOUS,
                        ExprId(self.exprs[e.a as usize]),
                        ExprId(self.exprs[e.b as usize]),
                        ExprId(self.exprs[e.c as usize]),
                        e.flags & expr_flags::NON_DEP_LET != 0,
                    ),
                    ExprTag::LitNat => match src.get_lit_nat_u64(eid) {
                        Some(n) => dst.intern_nat_u64(n),
                        None => dst
                            .intern_nat_big(src.get_lit_bignat(eid).expect("validated big literal")),
                    },
                    ExprTag::LitStr => dst.intern_str(src.get_lit_str(eid)),
                    ExprTag::MData => dst.intern_mdata(ExprId(self.exprs[e.a as usize])),
                    ExprTag::Proj => {
                        let nm = self.copy_name(src, dst, NameId(e.a));
                        dst.intern_proj(nm, e.b, ExprId(self.exprs[e.c as usize]))
                    }
                    ExprTag::FVar => dst.intern_fvar(FVarId(e.a)),
                };
                self.exprs[eid.0 as usize] = out.0;
            }
        }
        ExprId(self.exprs[root.0 as usize])
    }

    fn copy_names(&mut self, src: &GlobalArena, dst: &mut GlobalArena, xs: &[NameId]) -> Box<[NameId]> {
        xs.iter().map(|&n| self.copy_name(src, dst, n)).collect()
    }
}

struct DecodedLazyModule {
    arena: GlobalArena,
    has_private: bool,
    total_bytes: u64,
}

fn decode_lazy_module(entry: &LazyModuleEntry, include_private: bool) -> Result<DecodedLazyModule> {
    let pub_bytes = fs::read(&entry.public_path).map_err(io_error)?;
    let private = if include_private {
        read_sibling_bytes(&entry.public_path, "olean.private")?
    } else {
        None
    };
    let server = if private.is_some() {
        read_sibling_bytes(&entry.public_path, "olean.server")?
    } else {
        None
    };
    // Discovery and decoding are separated in time. Reject any on-disk drift
    // (missing/new private or server sidecars, size changes, or same-size
    // header/import rewrites) instead of silently dropping a private part or
    // checking an inconsistent import closure.
    if private.is_some() != entry.has_private
        || pub_bytes.len() as u64 != entry.public_bytes
        || private.as_ref().map_or(0, |b| b.len() as u64) != entry.private_bytes
        || server.as_ref().map_or(0, |b| b.len() as u64) != entry.server_bytes
    {
        return Err(KernelError::new(
            "olean_changed_since_discovery",
            "module size or sidecar set changed between discovery and decode",
        ));
    }
    let current = metadata_with_private(
        &pub_bytes,
        private.as_deref().map(|b| (Cursor::new(b), b.len() as u64)),
        || Ok(server.as_deref().map(|b| (Cursor::new(b), b.len() as u64))),
    )?;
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
    if let Some(priv_bytes) = private {
        let srv_bytes = server;
        let (arena, _constants, _upgrades) =
            match lower_private_parts(&pub_bytes, srv_bytes.as_deref(), &priv_bytes) {
                Ok(res) => res,
                Err(e)
                    if e.code == "olean_format"
                        && e.detail == "public and private import lists differ" =>
                {
                    let mut pub_arena = GlobalArena::new();
                    load_olean_into_arena(&pub_bytes, &mut pub_arena)?;
                    let mut priv_arena = GlobalArena::new();
                    load_olean_into_arena(&priv_bytes, &mut priv_arena)?;
                    let upgrades = reconcile(&mut pub_arena, priv_arena)?;
                    (pub_arena, 0, upgrades)
                }
                Err(e) => return Err(e),
            };
        return Ok(DecodedLazyModule {
            arena,
            has_private: true,
            total_bytes: (pub_bytes.len() as u64)
                .saturating_add(priv_bytes.len() as u64)
                .saturating_add(srv_bytes.as_ref().map_or(0, |v| v.len() as u64)),
        });
    }
    let mut arena = GlobalArena::new();
    load_olean_into_arena(&pub_bytes, &mut arena)?;
    Ok(DecodedLazyModule {
        arena,
        has_private: false,
        total_bytes: pub_bytes.len() as u64,
    })
}

fn decode_wave_modules(
    wave_entries: &[LazyModuleEntry],
    include_private: bool,
    threads: usize,
) -> Result<Vec<DecodedLazyModule>> {
    let worker_count = threads.min(wave_entries.len()).max(1);
    if worker_count == 1 {
        let mut shards = Vec::with_capacity(wave_entries.len());
        for entry in wave_entries {
            shards.push(
                decode_lazy_module(entry, include_private)
                    .map_err(|err| context(&entry.name, err))?,
            );
        }
        return Ok(shards);
    }

    let mut decoded_slots: Vec<Option<Result<DecodedLazyModule>>> =
        (0..wave_entries.len()).map(|_| None).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let shared_slots = Mutex::new(&mut decoded_slots);

    thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(entry) = wave_entries.get(i) else {
                    break;
                };
                let res = decode_lazy_module(entry, include_private)
                    .map_err(|err| context(&entry.name, err));
                shared_slots.lock().expect("wave decode slot")[i] = Some(res);
            });
        }
    });

    let mut shards = Vec::with_capacity(wave_entries.len());
    for slot in decoded_slots {
        shards.push(slot.expect("decoded wave module")?);
    }
    Ok(shards)
}

struct PendingTheoremProof {
    shard_idx: usize,
    name: NameId,
    level_params: Box<[NameId]>,
    ty: ExprId,
    all: Box<[NameId]>,
    src_val: ExprId,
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
    let threads = if num_threads == 0 {
        thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        num_threads
    }
    .max(1);

    let plan = plan_lazy_closure(search, entries, options, threads)?;
    let waves = partition_into_waves(&plan.load_order, options.wave_budget_bytes);

    let mut arena = GlobalArena::new();
    let mut verified_theorems: FxHashSet<NameId> = FxHashSet::default();
    let mut hook_time = Duration::ZERO;
    let mut summary = LazyClosureSummary {
        modules: plan.load_order.len(),
        waves: waves.len(),
        discovery_time: plan.discovery_time,
        ..LazyClosureSummary::default()
    };

    for (wave_index, range) in waves.into_iter().enumerate() {
        let wave_entries = &plan.load_order[range];
        let wave_mod_names: Vec<String> = wave_entries.iter().map(|e| e.name.clone()).collect();

        // 1. Decode only this wave's modules (inline on 1 worker, parallel otherwise),
        //    releasing raw file bytes immediately.
        let shards = decode_wave_modules(wave_entries, options.include_private, threads)?;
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
        let mut remaps: Vec<SelectiveRemap> = shards.iter().map(|s| SelectiveRemap::new(&s.arena)).collect();
        let mut pending_proofs: Vec<PendingTheoremProof> = Vec::new();
        let mut pending_theorem_names: FxHashSet<NameId> = FxHashSet::default();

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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        let r_all = remap.copy_names(src, &mut arena, all);
                        // Reconcile identical re-exported theorem / public-stub signatures without
                        // forcing `is_prop_cheap` on stripped theorem stubs in `merge_reexports`.
                        let matched_existing_stub = arena.get_decl_id(r_name).is_some_and(|id| {
                            matches!(
                                arena.get_decl(id),
                                Decl::Axiom {
                                    level_params: ex_lps,
                                    ty: ex_ty,
                                    is_unsafe: false,
                                    ..
                                } if ex_lps.as_ref() == r_lps.as_ref() && *ex_ty == r_ty
                            )
                        });
                        if !matched_existing_stub {
                            // Push proof-stripped persistent stub before checkpoint!
                            arena.push_decl(Decl::Axiom {
                                name: r_name,
                                level_params: r_lps.clone(),
                                ty: r_ty,
                                is_unsafe: false,
                            });
                        }
                        pending_theorem_names.insert(r_name);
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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        let already_verified_thm_stub = !*is_unsafe
                            && (verified_theorems.contains(&r_name)
                                || pending_theorem_names.contains(&r_name))
                            && arena.get_decl_id(r_name).is_some_and(|id| {
                                matches!(
                                    arena.get_decl(id),
                                    Decl::Axiom {
                                        level_params: ex_lps,
                                        ty: ex_ty,
                                        is_unsafe: false,
                                        ..
                                    } if ex_lps.as_ref() == r_lps.as_ref() && *ex_ty == r_ty
                                )
                            });
                        if !already_verified_thm_stub {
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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        let r_val = remap.copy_expr(src, &mut arena, *val);
                        let r_all = remap.copy_names(src, &mut arena, all);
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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        let r_val = remap.copy_expr(src, &mut arena, *val);
                        let r_all = remap.copy_names(src, &mut arena, all);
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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        arena.push_decl(Decl::Quot {
                            name: r_name,
                            level_params: r_lps,
                            ty: r_ty,
                            kind: *kind,
                        });
                    }
                    Decl::Inductive(info) => {
                        let r_info = InductiveInfo {
                            name: remap.copy_name(src, &mut arena, info.name),
                            level_params: remap.copy_names(src, &mut arena, &info.level_params),
                            ty: remap.copy_expr(src, &mut arena, info.ty),
                            num_params: info.num_params,
                            num_indices: info.num_indices,
                            all: remap.copy_names(src, &mut arena, &info.all),
                            ctors: remap.copy_names(src, &mut arena, &info.ctors),
                            num_nested: info.num_nested,
                            is_rec: info.is_rec,
                            is_unsafe: info.is_unsafe,
                            is_reflexive: info.is_reflexive,
                        };
                        arena.push_decl(Decl::Inductive(r_info));
                    }
                    Decl::Constructor(info) => {
                        let r_info = ConstructorInfo {
                            name: remap.copy_name(src, &mut arena, info.name),
                            level_params: remap.copy_names(src, &mut arena, &info.level_params),
                            ty: remap.copy_expr(src, &mut arena, info.ty),
                            indep_ind: remap.copy_name(src, &mut arena, info.indep_ind),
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
                                ctor: remap.copy_name(src, &mut arena, r.ctor),
                                nfields: r.nfields,
                                rhs: remap.copy_expr(src, &mut arena, r.rhs),
                            })
                            .collect();
                        let r_info = RecursorInfo {
                            name: remap.copy_name(src, &mut arena, info.name),
                            level_params: remap.copy_names(src, &mut arena, &info.level_params),
                            ty: remap.copy_expr(src, &mut arena, info.ty),
                            all: remap.copy_names(src, &mut arena, &info.all),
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

        // Reconcile cross-module re-exports across the newly appended persistent wave suffix.
        merge_reexports(&mut arena, wave_decl_start, wave_block_start)?;

        let persistent_decls_added = arena.num_decls() - wave_decl_start;
        // 3. Checkpoint AFTER all persistent signatures & defs, BEFORE any wave theorem proof terms!
        let proof_ckpt = arena.checkpoint();

        // 4. Phase B: Materialize wave theorem proof bodies strictly ABOVE `proof_ckpt`.
        let mut undo_slots: Vec<(usize, Decl, DeclMeta, NameId)> =
            Vec::with_capacity(pending_proofs.len());
        let mut extra_theorems: Vec<Decl> = Vec::new();
        let mut upgraded_base_slots: Vec<usize> = Vec::new();
        let mut seen_slot_in_wave: FxHashSet<usize> = FxHashSet::default();

        for pt in pending_proofs {
            let Some(slot_id) = arena.get_decl_id(pt.name) else {
                continue;
            };
            let slot = slot_id.0 as usize;
            let is_primary =
                !verified_theorems.contains(&pt.name) && seen_slot_in_wave.insert(slot);
            if is_primary {
                if !matches!(arena.decls[slot], Decl::Axiom { .. }) {
                    return Err(KernelError::new(
                        "olean_duplicate_constant",
                        arena.format_name(pt.name),
                    ));
                }
                let r_val = remaps[pt.shard_idx].copy_expr(
                    &shards[pt.shard_idx].arena,
                    &mut arena,
                    pt.src_val,
                );
                let stub_decl = arena.decls[slot].clone();
                let stub_meta = arena.decl_meta[slot];
                let thm_decl = Decl::Theorem {
                    name: pt.name,
                    level_params: pt.level_params,
                    ty: pt.ty,
                    val: r_val,
                    all: pt.all,
                };
                // Push computes exact DeclMeta without modifying decl_by_name (already mapped to `slot`),
                // then swap_remove places the full Theorem into `slot` and restores decls.len().
                arena.push_decl(thm_decl);
                arena.decls.swap_remove(slot);
                arena.decl_meta.swap_remove(slot);
                undo_slots.push((slot, stub_decl, stub_meta, pt.name));
                if slot < wave_decl_start {
                    upgraded_base_slots.push(slot);
                }
            } else {
                if !matches!(arena.decls[slot], Decl::Axiom { .. } | Decl::Theorem { .. }) {
                    return Err(KernelError::new(
                        "olean_duplicate_constant",
                        arena.format_name(pt.name),
                    ));
                }
                let r_val = remaps[pt.shard_idx].copy_expr(
                    &shards[pt.shard_idx].arena,
                    &mut arena,
                    pt.src_val,
                );
                let same_as_materialized = matches!(
                    &arena.decls[slot],
                    Decl::Theorem {
                        level_params: cur_lps,
                        ty: cur_ty,
                        val: cur_val,
                        all: cur_all,
                        ..
                    } if cur_lps.as_ref() == pt.level_params.as_ref()
                        && *cur_ty == pt.ty
                        && *cur_val == r_val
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
                                && *ex_ty == pt.ty
                                && *ex_val == r_val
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

        // Release all decoded wave shards and remap tables BEFORE wave topo-sort & verification!
        drop(remaps);
        drop(shards);

        let exprs_peak_in_wave = arena.num_exprs();
        if exprs_peak_in_wave > summary.peak_expr_nodes {
            summary.peak_expr_nodes = exprs_peak_in_wave;
        }

        // Restore dependency order across the newly appended wave suffix (while theorem proof
        // bodies are materialized so intra-wave proof-body dependencies are ordered cleanly),
        // leaving already-verified declarations in `0..wave_decl_start` completely untouched.
        let verify_res = match crate::kernel::decl::topo_sort_arena_range_with_upgrades(
            &mut arena,
            wave_decl_start,
            &upgraded_base_slots,
        ) {
            Ok(()) => {
                let mut materialized_slots: Vec<usize> = Vec::with_capacity(undo_slots.len());
                for (slot, _, _, thm_name) in &mut undo_slots {
                    let post_topo_slot = arena
                        .get_decl_id(*thm_name)
                        .expect("materialized theorem remains indexed after wave topo-sort")
                        .0 as usize;
                    *slot = post_topo_slot;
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
        for (slot, stub_decl, stub_meta, thm_name) in undo_slots {
            arena.decls[slot] = stub_decl;
            arena.decl_meta[slot] = stub_meta;
            if verify_res.is_ok() {
                verified_theorems.insert(thm_name);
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

/// Convenience helper: stream-load a module closure, reclaiming all `Decl::Theorem` proof-exclusive
/// expressions after each wave and returning the compact persistent arena + telemetry.
pub fn load_closure_stripped(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: &LazyLoadOptions,
    num_threads: usize,
) -> Result<(GlobalArena, LazyClosureSummary)> {
    load_closure_lazy_with_hook(search, entries, options, num_threads, |_arena, _ctx| Ok(()))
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
    mut on_stage: F,
) -> Result<(GlobalArena, LazyClosureSummary)>
where
    F: FnMut(&GlobalArena, LazyWaveStage<'_>) -> Result<()>,
{
    let total_start = Instant::now();
    let threads = if num_threads == 0 {
        thread::available_parallelism().map_or(1, |n| n.get())
    } else {
        num_threads
    }
    .max(1);

    let plan = plan_lazy_closure(search, entries, options, threads)?;
    let waves = partition_into_waves(&plan.load_order, options.wave_budget_bytes);

    let mut arena = GlobalArena::new();
    let mut verified_theorems: FxHashSet<NameId> = FxHashSet::default();
    let mut hook_time = Duration::ZERO;
    let mut summary = LazyClosureSummary {
        modules: plan.load_order.len(),
        waves: waves.len(),
        discovery_time: plan.discovery_time,
        ..LazyClosureSummary::default()
    };

    for (wave_index, range) in waves.into_iter().enumerate() {
        let wave_entries = &plan.load_order[range];
        let wave_mod_names: Vec<String> = wave_entries.iter().map(|e| e.name.clone()).collect();

        // 1. Decode only this wave's modules (inline on 1 worker, parallel otherwise),
        //    releasing raw file bytes immediately.
        let shards = decode_wave_modules(wave_entries, options.include_private, threads)?;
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

        // 2. Phase A: Selective-copy ONLY persistent declarations & theorem stubs (NO theorem `val`s!).
        let mut remaps: Vec<SelectiveRemap> =
            shards.iter().map(|s| SelectiveRemap::new(&s.arena)).collect();
        let mut pending_proofs: Vec<PendingTheoremProof> = Vec::new();
        let mut pending_theorem_names: FxHashSet<NameId> = FxHashSet::default();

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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        let r_all = remap.copy_names(src, &mut arena, all);
                        let matched_existing_stub = arena.get_decl_id(r_name).is_some_and(|id| {
                            matches!(
                                arena.get_decl(id),
                                Decl::Axiom {
                                    level_params: ex_lps,
                                    ty: ex_ty,
                                    is_unsafe: false,
                                    ..
                                } if ex_lps.as_ref() == r_lps.as_ref() && *ex_ty == r_ty
                            )
                        });
                        if !matched_existing_stub {
                            arena.push_decl(Decl::Axiom {
                                name: r_name,
                                level_params: r_lps.clone(),
                                ty: r_ty,
                                is_unsafe: false,
                            });
                        }
                        pending_theorem_names.insert(r_name);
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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        let already_verified_thm_stub = !*is_unsafe
                            && (verified_theorems.contains(&r_name)
                                || pending_theorem_names.contains(&r_name))
                            && arena.get_decl_id(r_name).is_some_and(|id| {
                                matches!(
                                    arena.get_decl(id),
                                    Decl::Axiom {
                                        level_params: ex_lps,
                                        ty: ex_ty,
                                        is_unsafe: false,
                                        ..
                                    } if ex_lps.as_ref() == r_lps.as_ref() && *ex_ty == r_ty
                                )
                            });
                        if !already_verified_thm_stub {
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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        let r_val = remap.copy_expr(src, &mut arena, *val);
                        let r_all = remap.copy_names(src, &mut arena, all);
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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        let r_val = remap.copy_expr(src, &mut arena, *val);
                        let r_all = remap.copy_names(src, &mut arena, all);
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
                        let r_name = remap.copy_name(src, &mut arena, *name);
                        let r_lps = remap.copy_names(src, &mut arena, level_params);
                        let r_ty = remap.copy_expr(src, &mut arena, *ty);
                        arena.push_decl(Decl::Quot {
                            name: r_name,
                            level_params: r_lps,
                            ty: r_ty,
                            kind: *kind,
                        });
                    }
                    Decl::Inductive(info) => {
                        let r_info = InductiveInfo {
                            name: remap.copy_name(src, &mut arena, info.name),
                            level_params: remap.copy_names(src, &mut arena, &info.level_params),
                            ty: remap.copy_expr(src, &mut arena, info.ty),
                            num_params: info.num_params,
                            num_indices: info.num_indices,
                            all: remap.copy_names(src, &mut arena, &info.all),
                            ctors: remap.copy_names(src, &mut arena, &info.ctors),
                            num_nested: info.num_nested,
                            is_rec: info.is_rec,
                            is_unsafe: info.is_unsafe,
                            is_reflexive: info.is_reflexive,
                        };
                        arena.push_decl(Decl::Inductive(r_info));
                    }
                    Decl::Constructor(info) => {
                        let r_info = ConstructorInfo {
                            name: remap.copy_name(src, &mut arena, info.name),
                            level_params: remap.copy_names(src, &mut arena, &info.level_params),
                            ty: remap.copy_expr(src, &mut arena, info.ty),
                            indep_ind: remap.copy_name(src, &mut arena, info.indep_ind),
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
                                ctor: remap.copy_name(src, &mut arena, r.ctor),
                                nfields: r.nfields,
                                rhs: remap.copy_expr(src, &mut arena, r.rhs),
                            })
                            .collect();
                        let r_info = RecursorInfo {
                            name: remap.copy_name(src, &mut arena, info.name),
                            level_params: remap.copy_names(src, &mut arena, &info.level_params),
                            ty: remap.copy_expr(src, &mut arena, info.ty),
                            all: remap.copy_names(src, &mut arena, &info.all),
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

        // Reconcile cross-module re-exports and topologically order the persistent wave suffix
        // BEFORE checkpointing or materializing any ephemeral theorem proof bodies!
        merge_reexports(&mut arena, wave_decl_start, wave_block_start)?;
        crate::kernel::decl::topo_sort_arena_range(&mut arena, wave_decl_start)?;

        let persistent_decls_added = arena.num_decls() - wave_decl_start;
        // 3. Checkpoint AFTER all persistent signatures & defs, BEFORE any wave theorem proof terms!
        let proof_ckpt = arena.checkpoint();

        // 4. Phase A2: Verify all durable declarations & theorem signatures while ZERO ephemeral
        //    proof expressions exist in `arena` (so `MonotonicSessionCache` retains 100% of
        //    verified durable entries across waves!).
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
        let mut undo_slots: Vec<(usize, Decl, DeclMeta, NameId)> =
            Vec::with_capacity(pending_proofs.len());
        let mut materialized_slots: Vec<usize> = Vec::with_capacity(pending_proofs.len());
        let mut extra_theorems: Vec<Decl> = Vec::new();
        let mut seen_slot_in_wave: FxHashSet<usize> = FxHashSet::default();

        for pt in pending_proofs {
            let Some(slot_id) = arena.get_decl_id(pt.name) else {
                continue;
            };
            let slot = slot_id.0 as usize;
            let is_primary =
                !verified_theorems.contains(&pt.name) && seen_slot_in_wave.insert(slot);
            if is_primary {
                if !matches!(arena.decls[slot], Decl::Axiom { .. }) {
                    return Err(KernelError::new(
                        "olean_duplicate_constant",
                        arena.format_name(pt.name),
                    ));
                }
                let r_val = remaps[pt.shard_idx].copy_expr(
                    &shards[pt.shard_idx].arena,
                    &mut arena,
                    pt.src_val,
                );
                let stub_decl = arena.decls[slot].clone();
                let stub_meta = arena.decl_meta[slot];
                let thm_decl = Decl::Theorem {
                    name: pt.name,
                    level_params: pt.level_params,
                    ty: pt.ty,
                    val: r_val,
                    all: pt.all,
                };
                arena.push_decl(thm_decl);
                arena.decls.swap_remove(slot);
                arena.decl_meta.swap_remove(slot);
                undo_slots.push((slot, stub_decl, stub_meta, pt.name));
                materialized_slots.push(slot);
            } else {
                if !matches!(arena.decls[slot], Decl::Axiom { .. } | Decl::Theorem { .. }) {
                    return Err(KernelError::new(
                        "olean_duplicate_constant",
                        arena.format_name(pt.name),
                    ));
                }
                let r_val = remaps[pt.shard_idx].copy_expr(
                    &shards[pt.shard_idx].arena,
                    &mut arena,
                    pt.src_val,
                );
                let same_as_materialized = matches!(
                    &arena.decls[slot],
                    Decl::Theorem {
                        level_params: cur_lps,
                        ty: cur_ty,
                        val: cur_val,
                        all: cur_all,
                        ..
                    } if cur_lps.as_ref() == pt.level_params.as_ref()
                        && *cur_ty == pt.ty
                        && *cur_val == r_val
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
                                && *ex_ty == pt.ty
                                && *ex_val == r_val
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
        for (slot, stub_decl, stub_meta, thm_name) in undo_slots {
            arena.decls[slot] = stub_decl;
            arena.decl_meta[slot] = stub_meta;
            if verify_res.is_ok() {
                verified_theorems.insert(thm_name);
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

//! Top-level Declaration Checker & Arena Entry Points.
//! OWNER: Role 3 (`inductive-spec`) + Role 0 (`lead`) integration.

use crate::arena::intern::{GlobalArena, InductiveBlockSpan, WellKnownNames};
use crate::kernel::expr_pool::ExprStore;
use crate::kernel::inductive::{self, InductiveBlockRef};
use crate::kernel::quot;
use crate::kernel::{
    defeq, infer, is_compiler_partial, whnf, CheckPolicy, KernelEnv, ParallelEnv,
    ParallelEnvCheckpoint, TcState,
};
use crate::sched::{
    CacheStats, DeclDag, MonotonicSessionCache, ParallelDagExecutor, RetainStats, WeightedSchedule,
};
use crate::types::{
    expr_flags, ConstructorInfo, Decl, DeclId, DefinitionSafety, ExprId, ExprTag, InductiveInfo,
    KernelError, KernelOutcome, NameId, QuotKind, RecursorInfo,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
#[cfg(feature = "native-io")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
#[cfg(feature = "native-io")]
use std::sync::Condvar;
use std::time::Duration;
#[cfg(feature = "native-io")]
use std::time::Instant;

#[derive(Clone, Copy)]
struct ElapsedTimer {
    #[cfg(feature = "native-io")]
    start: Instant,
}

impl ElapsedTimer {
    #[inline]
    fn now() -> Self {
        Self {
            #[cfg(feature = "native-io")]
            start: Instant::now(),
        }
    }

    #[inline]
    fn elapsed(self) -> Duration {
        #[cfg(feature = "native-io")]
        {
            self.start.elapsed()
        }
        #[cfg(not(feature = "native-io"))]
        {
            Duration::ZERO
        }
    }
}

#[inline]
fn resolve_effective_threads(requested: usize) -> usize {
    #[cfg(feature = "native-io")]
    {
        let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
        let ceiling = hw.clamp(16, 256);
        if requested == 0 {
            hw.clamp(1, ceiling)
        } else {
            requested.clamp(1, ceiling)
        }
    }
    #[cfg(not(feature = "native-io"))]
    {
        let _ = requested;
        1
    }
}

/// Configuration for `check_arena_with_config`, `check_file_with_config`, and
/// `check_ndjson_bytes_with_config`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckConfig {
    /// Worker thread count (`0` = auto-detect all available cores, `1` = single-threaded).
    pub num_threads: usize,
    /// Policy governing `unsafe`/`partial` declarations and compiler-trust axioms.
    pub policy: CheckPolicy,
    /// Maximum entries per shard in `MonotonicSessionCache` (`0` disables caching).
    pub cache_shard_limit: usize,
}

impl Default for CheckConfig {
    fn default() -> Self {
        Self {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
        }
    }
}

/// Summary statistics returned by `*_with_config` entry points.
#[derive(Clone, Copy, Debug, Default)]
pub struct CheckStats {
    pub total_decls: usize,
    pub safe_checked: usize,
    pub inductive_blocks: usize,
    pub unsafe_skipped: usize,
    pub trust_axioms: usize,
    pub dag_nodes: usize,
    pub dag_edges: usize,
    pub ideal_weighted_speedup: f64,
    pub cache_stats: CacheStats,
    pub dag_time: Duration,
    pub check_time: Duration,
}

/// Profiling sample for one of the slowest checked declaration units.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SlowDeclSample {
    pub decl_id: DeclId,
    pub name: String,
    pub elapsed_ns: u64,
}

#[cfg(feature = "native-io")]
pub use crate::io::{check_file, check_file_with_config};

pub fn check_ndjson_bytes(bytes: &[u8]) -> KernelOutcome {
    check_ndjson_bytes_with_config(bytes, CheckConfig::default()).0
}

pub fn check_ndjson_bytes_with_config(
    bytes: &[u8],
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    if bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
    {
        return (
            KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
            CheckStats::default(),
        );
    }
    match crate::parse::ndjson::parse_ndjson(bytes) {
        Ok(arena) => check_arena_with_config(&arena, config),
        Err(e) if e.code == "UNIMPLEMENTED" => (KernelOutcome::Declined(e.detail), CheckStats::default()),
        Err(e) => (KernelOutcome::Rejected(e), CheckStats::default()),
    }
}

pub fn check_arena(arena: &GlobalArena) -> KernelOutcome {
    check_arena_with_config(arena, CheckConfig::default()).0
}

pub fn check_arena_parallel(arena: &GlobalArena, num_threads: usize) -> KernelOutcome {
    check_arena_with_config(
        arena,
        CheckConfig {
            num_threads,
            ..CheckConfig::default()
        },
    )
    .0
}

pub fn check_arena_with_config(
    arena: &GlobalArena,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    let (outcome, stats, _) = check_arena_with_profile(arena, config, 0);
    (outcome, stats)
}

/// Verify all declarations in `arena` under `config` and collect the `top_k` slowest
/// declaration units (sorted by `elapsed_ns` descending, then `decl_id` ascending).
///
/// When `top_k == 0`, per-declaration timing is skipped completely and an empty `Vec` is returned.
pub fn check_arena_with_profile(
    arena: &GlobalArena,
    config: CheckConfig,
    top_k: usize,
) -> (KernelOutcome, CheckStats, Vec<SlowDeclSample>) {
    let effective_threads = resolve_effective_threads(config.num_threads);
    if effective_threads <= 1 && config.policy == CheckPolicy::StrictArena {
        return check_arena_sequential(arena, config.cache_shard_limit, top_k);
    }
    check_arena_dag_parallel(arena, config, effective_threads, top_k)
}

fn check_arena_sequential(
    arena: &GlobalArena,
    cache_shard_limit: usize,
    top_k: usize,
) -> (KernelOutcome, CheckStats, Vec<SlowDeclSample>) {
    let start = ElapsedTimer::now();
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let session_cache = (cache_shard_limit > 0).then(|| {
        MonotonicSessionCache::new_with_policy(arena, cache_shard_limit, CheckPolicy::StrictArena)
    });
    let mut env = KernelEnv::new(arena);
    env.session_cache = session_cache.as_ref();
    let mut tc = TcState::new(arena);
    let mut ind_scratch = InductiveScratch::default();
    let mut top_k_tracker = TopKTracker::new(top_k);
    let profile_enabled = top_k > 0;
    let mut block_idx = 0usize;
    let mut decl_idx = 0usize;

    let finalize = |outcome: KernelOutcome,
                    mut stats: CheckStats,
                    tracker: TopKTracker|
     -> (KernelOutcome, CheckStats, Vec<SlowDeclSample>) {
        stats.check_time = start.elapsed();
        stats.cache_stats = session_cache
            .as_ref()
            .map_or_else(CacheStats::default, MonotonicSessionCache::stats);
        let samples = tracker.into_sorted_samples(arena);
        (outcome, stats, samples)
    };

    while decl_idx < arena.decls.len() {
        // Check if an atomic `inductive` block starts at `decl_idx`.
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                let block_decl_id = DeclId(span.types_start);
                tc.set_decl_context(u32::MAX, block_decl_id);
                let decl_start = profile_enabled.then(ElapsedTimer::now);
                let block_res = check_inductive_span(&mut env, &mut tc, &mut ind_scratch, span);
                if let Some(t0) = decl_start {
                    let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    let name_id = arena
                        .decls
                        .get(span.types_start as usize)
                        .map_or(NameId::ANONYMOUS, Decl::name);
                    top_k_tracker.record(block_decl_id, name_id, elapsed_ns);
                }
                match block_res {
                    Ok(()) => {
                        let block_len = (span.recs_end - span.types_start) as usize;
                        stats.inductive_blocks += 1;
                        stats.safe_checked += block_len;
                        decl_idx = span.recs_end as usize;
                        block_idx += 1;
                        continue;
                    }
                    Err(e) if e.code == "UNIMPLEMENTED" => {
                        return finalize(KernelOutcome::Declined(e.detail), stats, top_k_tracker);
                    }
                    Err(mut e) => {
                        let ind_name = match arena.decls.get(span.types_start as usize) {
                            Some(Decl::Inductive(ind)) => quot::name_to_string(arena, ind.name),
                            _ => format!("ind_block@{}", span.types_start),
                        };
                        prefix_decl_name(&mut e, &ind_name);
                        return finalize(KernelOutcome::Rejected(e), stats, top_k_tracker);
                    }
                }
            } else if (span.types_start as usize) < decl_idx {
                return finalize(
                    KernelOutcome::Rejected(KernelError::new(
                        "INVALID_IND_BLOCK_SPAN",
                        "inductive block span out of order",
                    )),
                    stats,
                    top_k_tracker,
                );
            }
        }

        let decl_id = DeclId(decl_idx as u32);
        tc.set_decl_context(u32::MAX, decl_id);
        let decl_start = profile_enabled.then(ElapsedTimer::now);
        let decl_res = check_single_decl_sequential(&mut env, &mut tc, decl_id);
        if let Some(t0) = decl_start {
            let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            top_k_tracker.record(decl_id, arena.decls[decl_idx].name(), elapsed_ns);
        }
        match decl_res {
            Ok(()) => stats.safe_checked += 1,
            Err(outcome) => return finalize(outcome, stats, top_k_tracker),
        }
        decl_idx += 1;
    }

    if block_idx != arena.inductive_blocks.len() {
        return finalize(
            KernelOutcome::Rejected(KernelError::new(
                "INVALID_IND_BLOCK_SPAN",
                "unconsumed inductive block spans",
            )),
            stats,
            top_k_tracker,
        );
    }

    if !arena.extra_theorems.is_empty() {
        env.session_cache = None;
        if let Err(outcome) = verify_arena_extra_theorems(arena, &env, &mut stats) {
            return finalize(outcome, stats, top_k_tracker);
        }
    }

    finalize(KernelOutcome::Accepted, stats, top_k_tracker)
}

fn check_single_decl_sequential<'a>(
    env: &mut KernelEnv<'a>,
    tc: &mut TcState<'a>,
    decl_id: DeclId,
) -> Result<(), KernelOutcome> {
    let arena = env.arena;
    match &arena.decls[decl_id.0 as usize] {
        Decl::Axiom {
            name,
            level_params,
            ty,
            is_unsafe,
        } => {
            if env.well_known.is_decline_axiom(*name) {
                return Err(KernelOutcome::Declined(format!(
                    "unsupported compiler axiom: {}",
                    quot::name_to_string(arena, *name)
                )));
            }
            if *is_unsafe {
                return Err(KernelOutcome::Rejected(KernelError::new(
                    "UNSAFE_AXIOM",
                    format!("unsafe axiom: {}", quot::name_to_string(arena, *name)),
                )));
            }
            map_kernel_outcome(
                arena,
                *name,
                check_common_header(arena, env, tc.decl_cutoff, *name, level_params, &[*ty]),
            )?;
            tc.reset_for_decl(env, level_params);
            map_kernel_outcome(arena, *name, infer_and_ensure_sort(env, tc, *ty))?;
            env.registered.insert(*name, decl_id);
            Ok(())
        }
        Decl::Definition {
            name,
            level_params,
            ty,
            val,
            hints: _,
            safety,
            all: _,
        } => {
            if *safety != DefinitionSafety::Safe {
                return Err(KernelOutcome::Rejected(KernelError::new(
                    "UNSAFE_DEF",
                    format!(
                        "non-safe definition {} ({safety:?})",
                        quot::name_to_string(arena, *name)
                    ),
                )));
            }
            map_kernel_outcome(
                arena,
                *name,
                check_common_header(arena, env, tc.decl_cutoff, *name, level_params, &[*ty, *val]),
            )?;
            tc.reset_for_decl(env, level_params);
            map_kernel_outcome(
                arena,
                *name,
                check_typed_value(env, tc, *name, *ty, *val, false),
            )?;
            env.registered.insert(*name, decl_id);
            Ok(())
        }
        Decl::Opaque {
            name,
            level_params,
            ty,
            val,
            is_unsafe,
            all: _,
        } => {
            if *is_unsafe {
                return Err(KernelOutcome::Rejected(KernelError::new(
                    "UNSAFE_OPAQUE",
                    format!("unsafe opaque: {}", quot::name_to_string(arena, *name)),
                )));
            }
            map_kernel_outcome(
                arena,
                *name,
                check_common_header(arena, env, tc.decl_cutoff, *name, level_params, &[*ty, *val]),
            )?;
            tc.reset_for_decl(env, level_params);
            map_kernel_outcome(
                arena,
                *name,
                check_typed_value(env, tc, *name, *ty, *val, false),
            )?;
            env.registered.insert(*name, decl_id);
            Ok(())
        }
        Decl::Theorem {
            name,
            level_params,
            ty,
            val,
            all: _,
        } => {
            map_kernel_outcome(
                arena,
                *name,
                check_common_header(arena, env, tc.decl_cutoff, *name, level_params, &[*ty, *val]),
            )?;
            tc.reset_for_decl(env, level_params);
            map_kernel_outcome(
                arena,
                *name,
                check_typed_value(env, tc, *name, *ty, *val, true),
            )?;
            env.registered.insert(*name, decl_id);
            Ok(())
        }
        Decl::Quot {
            name,
            level_params,
            ty,
            kind,
        } => {
            map_kernel_outcome(
                arena,
                *name,
                check_common_header(arena, env, tc.decl_cutoff, *name, level_params, &[*ty]),
            )?;
            map_kernel_outcome(
                arena,
                *name,
                quot::validate_quot_decl(arena, *name, level_params, *ty, *kind, &mut env.quot_state),
            )?;
            tc.reset_for_decl(env, level_params);
            map_kernel_outcome(arena, *name, infer_and_ensure_sort(env, tc, *ty))?;
            env.registered.insert(*name, decl_id);
            Ok(())
        }
        Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {
            Err(KernelOutcome::Rejected(KernelError::new(
                "ORPHAN_IND_DECL",
                "inductive/constructor/recursor declaration outside inductive block",
            )))
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RawSlowSample {
    decl_id: DeclId,
    name_id: NameId,
    elapsed_ns: u64,
}

impl RawSlowSample {
    #[inline]
    fn sort_key(&self) -> (Reverse<u64>, DeclId) {
        (Reverse(self.elapsed_ns), self.decl_id)
    }
}

impl Ord for RawSlowSample {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for RawSlowSample {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
struct TopKTracker {
    limit: usize,
    heap: BinaryHeap<RawSlowSample>,
}

impl TopKTracker {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            heap: BinaryHeap::new(),
        }
    }

    #[inline]
    fn record(&mut self, decl_id: DeclId, name_id: NameId, elapsed_ns: u64) {
        if self.limit == 0 {
            return;
        }
        let sample = RawSlowSample {
            decl_id,
            name_id,
            elapsed_ns,
        };
        if self.heap.len() < self.limit {
            self.heap.push(sample);
        } else if let Some(mut worst) = self.heap.peek_mut() {
            if sample < *worst {
                *worst = sample;
            }
        }
    }

    fn merge_from(&mut self, other: Self) {
        if self.limit == 0 {
            return;
        }
        for s in other.heap {
            self.record(s.decl_id, s.name_id, s.elapsed_ns);
        }
    }

    fn into_sorted_samples(self, arena: &GlobalArena) -> Vec<SlowDeclSample> {
        if self.limit == 0 {
            return Vec::new();
        }
        let mut raw = self.heap.into_vec();
        raw.sort_unstable_by_key(RawSlowSample::sort_key);
        raw.truncate(self.limit);
        raw.into_iter()
            .map(|s| SlowDeclSample {
                decl_id: s.decl_id,
                name: quot::name_to_string(arena, s.name_id),
                elapsed_ns: s.elapsed_ns,
            })
            .collect()
    }
}

#[derive(Default)]
struct InductiveScratch {
    types: Vec<InductiveInfo>,
    ctors: Vec<ConstructorInfo>,
    recs: Vec<RecursorInfo>,
}

impl InductiveScratch {
    fn clear(&mut self) {
        self.types.clear();
        self.ctors.clear();
        self.recs.clear();
    }

    fn as_block_ref(&self) -> InductiveBlockRef<'_> {
        InductiveBlockRef {
            types: &self.types,
            ctors: &self.ctors,
            recs: &self.recs,
        }
    }
}

struct WorkerState<'a> {
    arena: &'a GlobalArena,
    tc: Option<TcState<'a>>,
    ind_scratch: InductiveScratch,
    top_k: TopKTracker,
}

#[repr(align(64))]
struct WorkerSlot<'a> {
    state: Mutex<WorkerState<'a>>,
}

impl<'a> WorkerSlot<'a> {
    fn new(arena: &'a GlobalArena, top_k_limit: usize) -> Self {
        Self {
            state: Mutex::new(WorkerState {
                arena,
                tc: None,
                ind_scratch: InductiveScratch::default(),
                top_k: TopKTracker::new(top_k_limit),
            }),
        }
    }
}

/// Reorder declarations in an `.olean`-loaded `GlobalArena` into a deterministic topological
/// order over atomic declaration units (single decls and inductive blocks) in place.
///
/// Lean 4 stores module constants in `SMap` hash-bucket order, and `.olean.private` reconciliation
/// appends private helper declarations after upgraded public declarations. This pass restores
/// dependency order for `.olean` verification while preserving strict soundness: any cyclic
/// malicious `.olean` cannot be topologically ordered and will still be rejected by prefix checks.
///
/// NEVER call this on `.ndjson` Arena inputs (which require strict sequential declaration order).
pub fn topo_sort_olean_arena(arena: &mut GlobalArena) -> Result<(), KernelError> {
    validate_inductive_block_spans(arena)?;
    if arena.decls.len() <= 1 {
        return Ok(());
    }

    enum UnitSpan {
        Single(u32),
        Block(InductiveBlockSpan),
    }

    let mut units: Vec<UnitSpan> = Vec::with_capacity(arena.decls.len());
    let mut unit_of_name: FxHashMap<NameId, usize> =
        FxHashMap::with_capacity_and_hasher(arena.decls.len(), Default::default());
    let mut quot_units: [Option<usize>; 4] = [None; 4];

    let mut block_idx = 0usize;
    let mut decl_idx = 0usize;
    while decl_idx < arena.decls.len() {
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                let u_idx = units.len();
                for d in span.types_start..span.recs_end {
                    let name = arena.decls[d as usize].name();
                    unit_of_name.entry(name).or_insert(u_idx);
                }
                units.push(UnitSpan::Block(span));
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            }
        }
        let u_idx = units.len();
        let decl = &arena.decls[decl_idx];
        unit_of_name.entry(decl.name()).or_insert(u_idx);
        if let Decl::Quot { kind, .. } = decl {
            let qk = match kind {
                QuotKind::Type => 0,
                QuotKind::Ctor => 1,
                QuotKind::Lift => 2,
                QuotKind::Ind => 3,
            };
            quot_units[qk] = Some(u_idx);
        }
        units.push(UnitSpan::Single(decl_idx as u32));
        decl_idx += 1;
    }

    let num_units = units.len();
    let wk = WellKnownNames::from_arena(arena);

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_units];
    let mut in_deg: Vec<usize> = vec![0; num_units];
    let mut stack: Vec<ExprId> = Vec::new();
    let mut marks: Vec<usize> = vec![usize::MAX; arena.num_exprs()];
    let mut deps: FxHashSet<usize> = FxHashSet::default();

    for (u_idx, unit) in units.iter().enumerate() {
        stack.clear();
        deps.clear();

        let add_opt = |opt: Option<NameId>, deps: &mut FxHashSet<usize>| {
            if let Some(n) = opt {
                if let Some(&dep) = unit_of_name.get(&n) {
                    if dep != u_idx {
                        deps.insert(dep);
                    }
                }
            }
        };

        match *unit {
            UnitSpan::Single(d_idx) => match &arena.decls[d_idx as usize] {
                Decl::Axiom { ty, is_unsafe, .. } => {
                    if !*is_unsafe {
                        stack.push(*ty);
                    }
                }
                decl @ Decl::Definition {
                    ty, val, safety, ..
                } => match safety {
                    DefinitionSafety::Safe => stack.extend([*ty, *val]),
                    DefinitionSafety::Partial if !is_compiler_partial(arena, decl) => {
                        stack.extend([*ty, *val]);
                    }
                    DefinitionSafety::Partial | DefinitionSafety::Unsafe => {}
                },
                Decl::Opaque {
                    ty, val, is_unsafe, ..
                } => {
                    if !*is_unsafe {
                        stack.extend([*ty, *val]);
                    }
                }
                Decl::Theorem { ty, val, .. } => stack.extend([*ty, *val]),
                Decl::Quot { ty, kind, .. } => {
                    stack.push(*ty);
                    add_opt(wk.eq, &mut deps);
                    let rank = match kind {
                        QuotKind::Type => 0,
                        QuotKind::Ctor => 1,
                        QuotKind::Lift => 2,
                        QuotKind::Ind => 3,
                    };
                    for prev in quot_units[..rank].iter().flatten() {
                        if *prev != u_idx {
                            deps.insert(*prev);
                        }
                    }
                }
                Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
            },
            UnitSpan::Block(span) => {
                let mut any_unsafe = false;
                for d in span.types_start..span.recs_end {
                    match &arena.decls[d as usize] {
                        Decl::Inductive(i) if i.is_unsafe => any_unsafe = true,
                        Decl::Constructor(c) if c.is_unsafe => any_unsafe = true,
                        Decl::Recursor(r) if r.is_unsafe => any_unsafe = true,
                        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
                    }
                }
                if !any_unsafe {
                    for d in span.types_start..span.recs_end {
                        match &arena.decls[d as usize] {
                            Decl::Inductive(i) => stack.push(i.ty),
                            Decl::Constructor(c) => stack.push(c.ty),
                            Decl::Recursor(r) => {
                                stack.push(r.ty);
                                stack.extend(r.rules.iter().map(|rule| rule.rhs));
                            }
                            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } => {}
                        }
                    }
                }
            }
        }

        let mut saw_lit_nat = false;
        let mut saw_lit_str = false;
        let mut saw_nat_cmp = false;

        while let Some(eid) = stack.pop() {
            let Some(mark) = marks.get_mut(eid.0 as usize) else {
                continue;
            };
            if *mark == u_idx {
                continue;
            }
            *mark = u_idx;
            let e = arena.get_expr(eid);
            match e.tag {
                ExprTag::Const => {
                    let cname = NameId(e.a);
                    if let Some(&dep) = unit_of_name.get(&cname) {
                        if dep != u_idx {
                            deps.insert(dep);
                        }
                    }
                    if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                        saw_nat_cmp = true;
                    }
                }
                ExprTag::Proj => {
                    if let Some(&dep) = unit_of_name.get(&NameId(e.a)) {
                        if dep != u_idx {
                            deps.insert(dep);
                        }
                    }
                    stack.push(ExprId(e.c));
                }
                ExprTag::MData => stack.push(ExprId(e.a)),
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    stack.extend([ExprId(e.a), ExprId(e.b)]);
                }
                ExprTag::LetE => stack.extend([ExprId(e.a), ExprId(e.b), ExprId(e.c)]),
                ExprTag::LitNat => saw_lit_nat = true,
                ExprTag::LitStr => saw_lit_str = true,
                ExprTag::Sort | ExprTag::BVar | ExprTag::FVar => {}
            }
        }

        if saw_lit_nat {
            add_opt(wk.nat, &mut deps);
        }
        if saw_lit_str {
            add_opt(wk.string, &mut deps);
            add_opt(wk.string_of_list, &mut deps);
            add_opt(wk.string_mk, &mut deps);
            add_opt(wk.list, &mut deps);
            add_opt(wk.char_, &mut deps);
            add_opt(wk.char_of_nat, &mut deps);
            add_opt(wk.nat, &mut deps);
        }
        if saw_nat_cmp {
            add_opt(wk.bool_, &mut deps);
        }

        in_deg[u_idx] = deps.len();
        for &dep in &deps {
            succs[dep].push(u_idx);
        }
    }

    let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for (u_idx, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse(u_idx));
        }
    }

    let mut emit_order: Vec<usize> = Vec::with_capacity(num_units);
    let mut emitted = vec![false; num_units];
    while let Some(Reverse(u_idx)) = ready.pop() {
        emitted[u_idx] = true;
        emit_order.push(u_idx);
        for &v in &succs[u_idx] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(Reverse(v));
            }
        }
    }
    for (u_idx, &was_emitted) in emitted.iter().enumerate() {
        if !was_emitted {
            emit_order.push(u_idx);
        }
    }

    // Fast-path: already in topological order.
    if emit_order.iter().enumerate().all(|(i, &u)| i == u) {
        return Ok(());
    }

    let old_decls = std::mem::take(&mut arena.decls);
    let old_metas = std::mem::take(&mut arena.decl_meta);
    let mut decl_slots: Vec<Option<Decl>> = old_decls.into_iter().map(Some).collect();
    let mut meta_slots: Vec<Option<crate::arena::intern::DeclMeta>> =
        old_metas.into_iter().map(Some).collect();

    let mut new_decls = Vec::with_capacity(decl_slots.len());
    let mut new_metas = Vec::with_capacity(meta_slots.len());
    let mut new_blocks = Vec::with_capacity(arena.inductive_blocks.len());
    let mut new_by_name: FxHashMap<NameId, DeclId> =
        FxHashMap::with_capacity_and_hasher(decl_slots.len(), Default::default());

    for u_idx in emit_order {
        match units[u_idx] {
            UnitSpan::Single(old_idx) => {
                let new_id = DeclId(new_decls.len() as u32);
                let decl = decl_slots[old_idx as usize]
                    .take()
                    .expect("single decl emitted once");
                let meta = meta_slots[old_idx as usize]
                    .take()
                    .expect("single meta emitted once");
                new_by_name.entry(decl.name()).or_insert(new_id);
                new_decls.push(decl);
                new_metas.push(meta);
            }
            UnitSpan::Block(span) => {
                let types_start = new_decls.len() as u32;
                let types_len = span.types_end - span.types_start;
                let ctors_len = span.ctors_end - span.ctors_start;
                let recs_len = span.recs_end - span.recs_start;
                for old_idx in span.types_start..span.recs_end {
                    let new_id = DeclId(new_decls.len() as u32);
                    let decl = decl_slots[old_idx as usize]
                        .take()
                        .expect("block decl emitted once");
                    let meta = meta_slots[old_idx as usize]
                        .take()
                        .expect("block meta emitted once");
                    new_by_name.entry(decl.name()).or_insert(new_id);
                    new_decls.push(decl);
                    new_metas.push(meta);
                }
                let types_end = types_start + types_len;
                let ctors_end = types_end + ctors_len;
                let recs_end = ctors_end + recs_len;
                new_blocks.push(InductiveBlockSpan {
                    types_start,
                    types_end,
                    ctors_start: types_end,
                    ctors_end,
                    recs_start: ctors_end,
                    recs_end,
                });
            }
        }
    }

    arena.decls = new_decls;
    arena.decl_meta = new_metas;
    arena.decl_by_name = new_by_name;
    arena.inductive_blocks = new_blocks;
    Ok(())
}

/// Topologically reorder ONLY delta declarations in `base_decl_len..arena.decls.len()`,
/// leaving `0..base_decl_len` completely untouched in O(delta) time.
pub fn topo_sort_arena_range(
    arena: &mut GlobalArena,
    base_decl_len: usize,
) -> Result<(), KernelError> {
    topo_sort_arena_range_with_upgrades(arena, base_decl_len, &[])
}

/// Topologically reorder delta declarations in `base_decl_len..arena.decls.len()`,
/// additionally respecting transitive delta dependencies flowing through temporarily
/// upgraded base axioms in `upgraded_base_indices` (and any base declarations referencing them).
pub fn topo_sort_arena_range_with_upgrades(
    arena: &mut GlobalArena,
    base_decl_len: usize,
    upgraded_base_indices: &[usize],
) -> Result<(), KernelError> {
    if base_decl_len == 0 {
        return topo_sort_olean_arena(arena);
    }
    if base_decl_len > arena.decls.len() {
        return Err(KernelError::new(
            "INVALID_BASE_DECL",
            format!(
                "base_decl_len {base_decl_len} exceeds arena declaration count {}",
                arena.decls.len()
            ),
        ));
    }
    validate_inductive_block_spans_range(arena, base_decl_len)?;
    let delta_len = arena.decls.len() - base_decl_len;
    if delta_len <= 1 {
        return Ok(());
    }

    enum UnitSpan {
        Single(u32),
        Block(InductiveBlockSpan),
    }

    let first_block = arena
        .inductive_blocks
        .partition_point(|s| (s.types_start as usize) < base_decl_len);

    let mut units: Vec<UnitSpan> = Vec::with_capacity(delta_len);
    let mut unit_of_name: FxHashMap<NameId, usize> =
        FxHashMap::with_capacity_and_hasher(delta_len, Default::default());
    let mut quot_units: [Option<usize>; 4] = [None; 4];

    let mut block_idx = first_block;
    let mut decl_idx = base_decl_len;
    while decl_idx < arena.decls.len() {
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                let u_idx = units.len();
                for d in span.types_start..span.recs_end {
                    let name = arena.decls[d as usize].name();
                    unit_of_name.entry(name).or_insert(u_idx);
                }
                units.push(UnitSpan::Block(span));
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            }
        }
        let u_idx = units.len();
        let decl = &arena.decls[decl_idx];
        unit_of_name.entry(decl.name()).or_insert(u_idx);
        if let Decl::Quot { kind, .. } = decl {
            let qk = match kind {
                QuotKind::Type => 0,
                QuotKind::Ctor => 1,
                QuotKind::Lift => 2,
                QuotKind::Ind => 3,
            };
            quot_units[qk] = Some(u_idx);
        }
        units.push(UnitSpan::Single(decl_idx as u32));
        decl_idx += 1;
    }

    let num_units = units.len();
    if num_units <= 1 {
        return Ok(());
    }
    let min_upgraded_unit = upgraded_base_indices
        .iter()
        .copied()
        .filter(|&idx| idx < base_decl_len)
        .map(|idx| decl_unit_span(arena, idx).0)
        .min()
        .unwrap_or(usize::MAX);
    let mut base_to_delta_memo: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    let mut base_visiting: FxHashSet<usize> = FxHashSet::default();
    let wk = WellKnownNames::from_arena(arena);

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_units];
    let mut in_deg: Vec<usize> = vec![0; num_units];
    let mut stack: Vec<ExprId> = Vec::new();
    let mut seen: FxHashSet<ExprId> = FxHashSet::default();
    let mut deps: FxHashSet<usize> = FxHashSet::default();

    for (u_idx, unit) in units.iter().enumerate() {
        stack.clear();
        seen.clear();
        deps.clear();

        let add_opt = |opt: Option<NameId>, deps: &mut FxHashSet<usize>| {
            if let Some(n) = opt {
                if let Some(&dep) = unit_of_name.get(&n) {
                    if dep != u_idx {
                        deps.insert(dep);
                    }
                }
            }
        };

        match *unit {
            UnitSpan::Single(d_idx) => match &arena.decls[d_idx as usize] {
                Decl::Axiom { ty, is_unsafe, .. } => {
                    if !*is_unsafe {
                        stack.push(*ty);
                    }
                }
                decl @ Decl::Definition {
                    ty, val, safety, ..
                } => match safety {
                    DefinitionSafety::Safe => stack.extend([*ty, *val]),
                    DefinitionSafety::Partial if !is_compiler_partial(arena, decl) => {
                        stack.extend([*ty, *val]);
                    }
                    DefinitionSafety::Partial | DefinitionSafety::Unsafe => {}
                },
                Decl::Opaque {
                    ty, val, is_unsafe, ..
                } => {
                    if !*is_unsafe {
                        stack.extend([*ty, *val]);
                    }
                }
                Decl::Theorem { ty, val, .. } => stack.extend([*ty, *val]),
                Decl::Quot { ty, kind, .. } => {
                    stack.push(*ty);
                    add_opt(wk.eq, &mut deps);
                    let rank = match kind {
                        QuotKind::Type => 0,
                        QuotKind::Ctor => 1,
                        QuotKind::Lift => 2,
                        QuotKind::Ind => 3,
                    };
                    for prev in quot_units[..rank].iter().flatten() {
                        if *prev != u_idx {
                            deps.insert(*prev);
                        }
                    }
                }
                Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
            },
            UnitSpan::Block(span) => {
                let mut any_unsafe = false;
                for d in span.types_start..span.recs_end {
                    match &arena.decls[d as usize] {
                        Decl::Inductive(i) if i.is_unsafe => any_unsafe = true,
                        Decl::Constructor(c) if c.is_unsafe => any_unsafe = true,
                        Decl::Recursor(r) if r.is_unsafe => any_unsafe = true,
                        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
                    }
                }
                if !any_unsafe {
                    for d in span.types_start..span.recs_end {
                        match &arena.decls[d as usize] {
                            Decl::Inductive(i) => stack.push(i.ty),
                            Decl::Constructor(c) => stack.push(c.ty),
                            Decl::Recursor(r) => {
                                stack.push(r.ty);
                                stack.extend(r.rules.iter().map(|rule| rule.rhs));
                            }
                            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } => {}
                        }
                    }
                }
            }
        }

        let mut saw_lit_nat = false;
        let mut saw_lit_str = false;
        let mut saw_nat_cmp = false;

        while let Some(eid) = stack.pop() {
            if (eid.0 as usize) >= arena.num_exprs() || !seen.insert(eid) {
                continue;
            }
            let e = arena.get_expr(eid);
            match e.tag {
                ExprTag::Const => {
                    let cname = NameId(e.a);
                    if let Some(&dep) = unit_of_name.get(&cname) {
                        if dep != u_idx {
                            deps.insert(dep);
                        }
                    } else if min_upgraded_unit < base_decl_len {
                        if let Some(did) = arena.get_decl_id(cname) {
                            if (did.0 as usize) < base_decl_len {
                                let (b_unit, _, _) = decl_unit_span(arena, did.0 as usize);
                                if b_unit >= min_upgraded_unit {
                                    for req_d in collect_delta_deps_through_base(
                                        arena,
                                        base_decl_len,
                                        min_upgraded_unit,
                                        &unit_of_name,
                                        b_unit,
                                        &mut base_to_delta_memo,
                                        &mut base_visiting,
                                    ) {
                                        if req_d != u_idx {
                                            deps.insert(req_d);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                        saw_nat_cmp = true;
                    }
                }
                ExprTag::Proj => {
                    let sname = NameId(e.a);
                    if let Some(&dep) = unit_of_name.get(&sname) {
                        if dep != u_idx {
                            deps.insert(dep);
                        }
                    } else if min_upgraded_unit < base_decl_len {
                        if let Some(did) = arena.get_decl_id(sname) {
                            if (did.0 as usize) < base_decl_len {
                                let (b_unit, _, _) = decl_unit_span(arena, did.0 as usize);
                                if b_unit >= min_upgraded_unit {
                                    for req_d in collect_delta_deps_through_base(
                                        arena,
                                        base_decl_len,
                                        min_upgraded_unit,
                                        &unit_of_name,
                                        b_unit,
                                        &mut base_to_delta_memo,
                                        &mut base_visiting,
                                    ) {
                                        if req_d != u_idx {
                                            deps.insert(req_d);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    stack.push(ExprId(e.c));
                }
                ExprTag::MData => stack.push(ExprId(e.a)),
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    stack.extend([ExprId(e.a), ExprId(e.b)]);
                }
                ExprTag::LetE => stack.extend([ExprId(e.a), ExprId(e.b), ExprId(e.c)]),
                ExprTag::LitNat => saw_lit_nat = true,
                ExprTag::LitStr => saw_lit_str = true,
                ExprTag::Sort | ExprTag::BVar | ExprTag::FVar => {}
            }
        }

        if saw_lit_nat {
            add_opt(wk.nat, &mut deps);
        }
        if saw_lit_str {
            add_opt(wk.string, &mut deps);
            add_opt(wk.string_of_list, &mut deps);
            add_opt(wk.string_mk, &mut deps);
            add_opt(wk.list, &mut deps);
            add_opt(wk.char_, &mut deps);
            add_opt(wk.char_of_nat, &mut deps);
            add_opt(wk.nat, &mut deps);
        }
        if saw_nat_cmp {
            add_opt(wk.bool_, &mut deps);
        }

        in_deg[u_idx] = deps.len();
        for &dep in &deps {
            succs[dep].push(u_idx);
        }
    }

    let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for (u_idx, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse(u_idx));
        }
    }

    let mut emit_order: Vec<usize> = Vec::with_capacity(num_units);
    let mut emitted = vec![false; num_units];
    while let Some(Reverse(u_idx)) = ready.pop() {
        emitted[u_idx] = true;
        emit_order.push(u_idx);
        for &v in &succs[u_idx] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(Reverse(v));
            }
        }
    }
    for (u_idx, &was_emitted) in emitted.iter().enumerate() {
        if !was_emitted {
            emit_order.push(u_idx);
        }
    }

    if emit_order.iter().enumerate().all(|(i, &u)| i == u) {
        return Ok(());
    }

    let mut decl_slots: Vec<Option<Decl>> = arena.decls.drain(base_decl_len..).map(Some).collect();
    let mut meta_slots: Vec<Option<crate::arena::intern::DeclMeta>> =
        arena.decl_meta.drain(base_decl_len..).map(Some).collect();
    arena.inductive_blocks.truncate(first_block);

    for decl in decl_slots.iter().flatten() {
        let name = decl.name();
        if let Some(&existing) = arena.decl_by_name.get(&name) {
            if (existing.0 as usize) >= base_decl_len {
                arena.decl_by_name.remove(&name);
            }
        }
    }

    for u_idx in emit_order {
        match units[u_idx] {
            UnitSpan::Single(old_idx) => {
                let new_id = DeclId(arena.decls.len() as u32);
                let rel = old_idx as usize - base_decl_len;
                let decl = decl_slots[rel].take().expect("single delta decl emitted once");
                let meta = meta_slots[rel].take().expect("single delta meta emitted once");
                arena.decl_by_name.entry(decl.name()).or_insert(new_id);
                arena.decls.push(decl);
                arena.decl_meta.push(meta);
            }
            UnitSpan::Block(span) => {
                let types_start = arena.decls.len() as u32;
                let types_len = span.types_end - span.types_start;
                let ctors_len = span.ctors_end - span.ctors_start;
                let recs_len = span.recs_end - span.recs_start;
                for old_idx in span.types_start..span.recs_end {
                    let new_id = DeclId(arena.decls.len() as u32);
                    let rel = old_idx as usize - base_decl_len;
                    let decl = decl_slots[rel].take().expect("block delta decl emitted once");
                    let meta = meta_slots[rel].take().expect("block delta meta emitted once");
                    arena.decl_by_name.entry(decl.name()).or_insert(new_id);
                    arena.decls.push(decl);
                    arena.decl_meta.push(meta);
                }
                let types_end = types_start + types_len;
                let ctors_end = types_end + ctors_len;
                let recs_end = ctors_end + recs_len;
                arena.inductive_blocks.push(InductiveBlockSpan {
                    types_start,
                    types_end,
                    ctors_start: types_end,
                    ctors_end,
                    recs_start: ctors_end,
                    recs_end,
                });
            }
        }
    }

    Ok(())
}

fn validate_inductive_block_spans_range(
    arena: &GlobalArena,
    base_decl_len: usize,
) -> Result<(), KernelError> {
    if base_decl_len == 0 {
        return validate_inductive_block_spans(arena);
    }
    let first_block = arena
        .inductive_blocks
        .partition_point(|s| (s.types_start as usize) < base_decl_len);
    if let Some(prev) = arena.inductive_blocks[..first_block]
        .iter()
        .rev()
        .find(|s| s.recs_end > s.types_start)
    {
        if (prev.recs_end as usize) > base_decl_len {
            return Err(KernelError::new(
                "INVALID_BASE_DECL",
                format!(
                    "base_decl_len {base_decl_len} splits inductive block {}..{}",
                    prev.types_start, prev.recs_end
                ),
            ));
        }
    }
    let mut block_idx = first_block;
    let mut decl_idx = base_decl_len;
    while decl_idx < arena.decls.len() {
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                if !(span.types_start <= span.types_end
                    && span.types_end == span.ctors_start
                    && span.ctors_start <= span.ctors_end
                    && span.ctors_end == span.recs_start
                    && span.recs_start <= span.recs_end
                    && (span.recs_end as usize) <= arena.decls.len())
                {
                    return Err(KernelError::new(
                        "INVALID_IND_BLOCK_SPAN",
                        "malformed inductive block slice bounds",
                    ));
                }
                if span.types_start == span.types_end {
                    return Err(KernelError::new(
                        "IND_EMPTY_BLOCK",
                        "inductive block must contain at least one inductive type",
                    ));
                }
                for idx in span.types_start..span.types_end {
                    if !matches!(arena.decls[idx as usize], Decl::Inductive(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Inductive decl in types slice",
                        ));
                    }
                }
                for idx in span.ctors_start..span.ctors_end {
                    if !matches!(arena.decls[idx as usize], Decl::Constructor(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Constructor decl in ctors slice",
                        ));
                    }
                }
                for idx in span.recs_start..span.recs_end {
                    if !matches!(arena.decls[idx as usize], Decl::Recursor(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Recursor decl in recs slice",
                        ));
                    }
                }
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            } else if (span.types_start as usize) < decl_idx {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    "inductive block span out of order",
                ));
            }
        }
        if matches!(
            arena.decls[decl_idx],
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
        ) {
            return Err(KernelError::new(
                "ORPHAN_IND_DECL",
                "inductive/constructor/recursor declaration outside inductive block",
            ));
        }
        decl_idx += 1;
    }
    if block_idx != arena.inductive_blocks.len() {
        return Err(KernelError::new(
            "INVALID_IND_BLOCK_SPAN",
            "unconsumed inductive block spans",
        ));
    }
    Ok(())
}

fn validate_inductive_block_spans(arena: &GlobalArena) -> Result<(), KernelError> {
    let mut block_idx = 0usize;
    let mut decl_idx = 0usize;

    while decl_idx < arena.decls.len() {
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                if !(span.types_start <= span.types_end
                    && span.types_end == span.ctors_start
                    && span.ctors_start <= span.ctors_end
                    && span.ctors_end == span.recs_start
                    && span.recs_start <= span.recs_end
                    && (span.recs_end as usize) <= arena.decls.len())
                {
                    return Err(KernelError::new(
                        "INVALID_IND_BLOCK_SPAN",
                        "malformed inductive block slice bounds",
                    ));
                }
                if span.types_start == span.types_end {
                    return Err(KernelError::new(
                        "IND_EMPTY_BLOCK",
                        "inductive block must contain at least one inductive type",
                    ));
                }
                for idx in span.types_start..span.types_end {
                    if !matches!(arena.decls[idx as usize], Decl::Inductive(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Inductive decl in types slice",
                        ));
                    }
                }
                for idx in span.ctors_start..span.ctors_end {
                    if !matches!(arena.decls[idx as usize], Decl::Constructor(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Constructor decl in ctors slice",
                        ));
                    }
                }
                for idx in span.recs_start..span.recs_end {
                    if !matches!(arena.decls[idx as usize], Decl::Recursor(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Recursor decl in recs slice",
                        ));
                    }
                }
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            } else if (span.types_start as usize) < decl_idx {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    "inductive block span out of order",
                ));
            }
        }
        if matches!(
            arena.decls[decl_idx],
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
        ) {
            return Err(KernelError::new(
                "ORPHAN_IND_DECL",
                "inductive/constructor/recursor declaration outside inductive block",
            ));
        }
        decl_idx += 1;
    }

    if block_idx != arena.inductive_blocks.len() {
        return Err(KernelError::new(
            "INVALID_IND_BLOCK_SPAN",
            "unconsumed inductive block spans",
        ));
    }

    Ok(())
}

fn check_dag_duplicates_from(
    arena: &GlobalArena,
    dag: &DeclDag,
    start_decl: usize,
    policy: CheckPolicy,
) -> Option<KernelOutcome> {
    let first_dup = dag.duplicates().first()?;
    if policy == CheckPolicy::StrictArena {
        let well_known = WellKnownNames::from_arena(arena);
        for i in start_decl..(first_dup.repeated.0 as usize) {
            if let Decl::Axiom { name, .. } = &arena.decls[i] {
                if well_known.is_decline_axiom(*name) {
                    return Some(KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        quot::name_to_string(arena, *name)
                    )));
                }
            }
        }
    }
    let dup_name = quot::name_to_string(arena, first_dup.name);
    let mut e = KernelError::new("DUP_DECL", format!("duplicate declaration: {dup_name}"));
    prefix_decl_name(&mut e, &dup_name);
    Some(KernelOutcome::Rejected(e))
}

#[allow(clippy::too_many_arguments)]
fn execute_dag_parallel_into(
    arena: &GlobalArena,
    dag: &DeclDag,
    parallel_env: &mut ParallelEnv,
    session_cache: Option<&MonotonicSessionCache>,
    config: CheckConfig,
    num_threads: usize,
    top_k: usize,
    start_decl: usize,
    base_compiler_partials: &[(NameId, DeclId)],
    stats: &mut CheckStats,
) -> (Result<(), KernelOutcome>, Vec<SlowDeclSample>) {
    let schedule = WeightedSchedule::from_arena(arena, dag);
    stats.ideal_weighted_speedup = schedule.stats().ideal_weighted_speedup;

    let check_start = ElapsedTimer::now();
    let worker_count = if dag.nodes().is_empty() {
        0
    } else {
        num_threads.max(1).min(dag.nodes().len())
    };
    let worker_slots: Vec<WorkerSlot<'_>> = (0..worker_count)
        .map(|_| WorkerSlot::new(arena, top_k))
        .collect();
    let safe_checked = AtomicUsize::new(0);
    let inductive_blocks = AtomicUsize::new(0);
    let unsafe_skipped = AtomicUsize::new(0);
    let trust_axioms = AtomicUsize::new(0);
    let profile_enabled = top_k > 0;

    let exec_res = {
        let env_policy = session_cache
            .and_then(MonotonicSessionCache::policy)
            .unwrap_or(config.policy);
        let env = KernelEnv::new_parallel(arena, parallel_env, session_cache, env_policy);
        ParallelDagExecutor::new(num_threads).execute_weighted_with_worker(
            &schedule,
            |_, node, worker_id| {
                let mut guard = worker_slots[worker_id]
                    .state
                    .lock()
                    .expect("worker slot lock");
                let state = &mut *guard;
                let tc = state.tc.get_or_insert_with(|| TcState::new(state.arena));
                let cutoff = node.declarations.start;
                let decl_id = DeclId(cutoff);
                tc.set_decl_context(cutoff, decl_id);

                if config.policy == CheckPolicy::OleanLibrary
                    && is_compiler_partial(arena, arena.get_decl(decl_id))
                {
                    return Ok(());
                }

                let started = profile_enabled.then(ElapsedTimer::now);
                let res = if matches!(arena.decls[cutoff as usize], Decl::Inductive(_)) {
                    if let Ok(span_idx) = arena
                        .inductive_blocks
                        .binary_search_by_key(&cutoff, |s| s.types_start)
                    {
                        let span = arena.inductive_blocks[span_idx];
                        check_inductive_span_parallel(
                            &env,
                            parallel_env,
                            tc,
                            &mut state.ind_scratch,
                            span,
                            config.policy,
                            &safe_checked,
                            &inductive_blocks,
                            &unsafe_skipped,
                        )
                    } else {
                        check_single_decl_parallel(
                            &env,
                            parallel_env,
                            tc,
                            decl_id,
                            cutoff,
                            config.policy,
                            &safe_checked,
                            &unsafe_skipped,
                            &trust_axioms,
                        )
                    }
                } else {
                    check_single_decl_parallel(
                        &env,
                        parallel_env,
                        tc,
                        decl_id,
                        cutoff,
                        config.policy,
                        &safe_checked,
                        &unsafe_skipped,
                        &trust_axioms,
                    )
                };
                if let Some(t0) = started {
                    let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    let name_id = arena.decls[cutoff as usize].name();
                    state.top_k.record(decl_id, name_id, elapsed_ns);
                }
                res
            },
        )
    };

    let slow_samples = if profile_enabled {
        let mut merged = TopKTracker::new(top_k);
        for slot in worker_slots {
            if let Ok(ws) = slot.state.into_inner() {
                merged.merge_from(ws.top_k);
            }
        }
        merged.into_sorted_samples(arena)
    } else {
        drop(worker_slots);
        Vec::new()
    };

    let exec_res = exec_res.and_then(|()| {
        if config.policy == CheckPolicy::OleanLibrary {
            safe_checked.fetch_add(
                check_compiler_partials_from(
                    arena,
                    parallel_env,
                    start_decl,
                    base_compiler_partials,
                )?,
                Ordering::Relaxed,
            );
        }
        Ok(())
    });

    stats.check_time = check_start.elapsed();
    stats.safe_checked = safe_checked.load(Ordering::Relaxed);
    stats.inductive_blocks = inductive_blocks.load(Ordering::Relaxed);
    stats.unsafe_skipped = unsafe_skipped.load(Ordering::Relaxed);
    stats.trust_axioms = trust_axioms.load(Ordering::Relaxed);
    stats.cache_stats =
        session_cache.map_or_else(CacheStats::default, MonotonicSessionCache::stats);
    (exec_res, slow_samples)
}

fn check_arena_dag_parallel(
    arena: &GlobalArena,
    config: CheckConfig,
    num_threads: usize,
    top_k: usize,
) -> (KernelOutcome, CheckStats, Vec<SlowDeclSample>) {
    let dag_start = ElapsedTimer::now();
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };

    if let Err(e) = validate_inductive_block_spans(arena) {
        stats.dag_time = dag_start.elapsed();
        return (KernelOutcome::Rejected(e), stats, Vec::new());
    }

    let dag = match DeclDag::from_arena_range(arena, 0) {
        Ok(dag) => dag,
        Err(e) => {
            stats.dag_time = dag_start.elapsed();
            return (KernelOutcome::Rejected(e), stats, Vec::new());
        }
    };
    stats.dag_nodes = dag.stats().nodes;
    stats.dag_edges = dag.stats().edges;

    if let Some(dup_outcome) = check_dag_duplicates_from(arena, &dag, 0, config.policy) {
        stats.dag_time = dag_start.elapsed();
        return (dup_outcome, stats, Vec::new());
    }

    let mut parallel_env = ParallelEnv::new(arena);
    let session_cache = (config.cache_shard_limit > 0).then(|| {
        MonotonicSessionCache::new_with_policy(arena, config.cache_shard_limit, config.policy)
    });
    stats.dag_time = dag_start.elapsed();

    let (exec_res, slow_samples) = execute_dag_parallel_into(
        arena,
        &dag,
        &mut parallel_env,
        session_cache.as_ref(),
        config,
        num_threads,
        top_k,
        0,
        &[],
        &mut stats,
    );

    let exec_res = exec_res.and_then(|()| {
        if arena.extra_theorems.is_empty() {
            return Ok(());
        }
        let env = KernelEnv::new_parallel(arena, &parallel_env, None, config.policy);
        verify_arena_extra_theorems(arena, &env, &mut stats)
    });

    let outcome = match exec_res {
        Ok(()) => KernelOutcome::Accepted,
        Err(outcome) => outcome,
    };
    (outcome, stats, slow_samples)
}

/// Persistent incremental verification session for daemon mode (`--serve-kproof`).
///
/// Verifies a preloaded base arena once, checkpoints `ParallelEnv` and keeps a
/// decoupled `MonotonicSessionCache` alive across `&mut GlobalArena` delta overlays
/// and rollbacks.
pub struct IncrementalCheckSession {
    arena_id: u64,
    policy: CheckPolicy,
    base_decl_len: usize,
    base_compiler_partials: Vec<(NameId, DeclId)>,
    parallel_env: ParallelEnv,
    base_env_ckpt: ParallelEnvCheckpoint,
    session_cache: Option<MonotonicSessionCache>,
}

impl IncrementalCheckSession {
    /// Verify `arena` (`0..arena.decls.len()`) once and snapshot its verified environment.
    pub fn new(
        arena: &GlobalArena,
        config: CheckConfig,
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        let effective_threads = resolve_effective_threads(config.num_threads);
        let dag_start = ElapsedTimer::now();
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };

        if let Err(e) = validate_inductive_block_spans(arena) {
            stats.dag_time = dag_start.elapsed();
            return (Err(KernelOutcome::Rejected(e)), stats);
        }

        let dag = match DeclDag::from_arena_range(arena, 0) {
            Ok(dag) => dag,
            Err(e) => {
                stats.dag_time = dag_start.elapsed();
                return (Err(KernelOutcome::Rejected(e)), stats);
            }
        };
        stats.dag_nodes = dag.stats().nodes;
        stats.dag_edges = dag.stats().edges;

        if let Some(dup_outcome) = check_dag_duplicates_from(arena, &dag, 0, config.policy) {
            stats.dag_time = dag_start.elapsed();
            return (Err(dup_outcome), stats);
        }

        let mut parallel_env = ParallelEnv::new(arena);
        let base_decl_len = arena.decls.len();
        let session_cache = (config.cache_shard_limit > 0).then(|| {
            MonotonicSessionCache::new_with_policy_and_base_cutoff(
                arena,
                config.cache_shard_limit,
                config.policy,
                base_decl_len as u32,
            )
        });
        stats.dag_time = dag_start.elapsed();

        let (exec_res, _) = execute_dag_parallel_into(
            arena,
            &dag,
            &mut parallel_env,
            session_cache.as_ref(),
            config,
            effective_threads,
            0,
            0,
            &[],
            &mut stats,
        );

        let exec_res = exec_res.and_then(|()| {
            if arena.extra_theorems.is_empty() {
                return Ok(());
            }
            let env = KernelEnv::new_parallel(arena, &parallel_env, None, config.policy);
            verify_arena_extra_theorems(arena, &env, &mut stats)
        });

        match exec_res {
            Ok(()) => {
                let base_compiler_partials = if config.policy == CheckPolicy::OleanLibrary {
                    arena
                        .decls
                        .iter()
                        .enumerate()
                        .filter(|(_, decl)| is_compiler_partial(arena, decl))
                        .map(|(idx, decl)| (decl.name(), DeclId(idx as u32)))
                        .collect()
                } else {
                    Vec::new()
                };
                let base_env_ckpt = parallel_env.checkpoint();
                (
                    Ok(Self {
                        arena_id: arena.arena_id(),
                        policy: config.policy,
                        base_decl_len,
                        base_compiler_partials,
                        parallel_env,
                        base_env_ckpt,
                        session_cache,
                    }),
                    stats,
                )
            }
            Err(outcome) => (Err(outcome), stats),
        }
    }

    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.arena_id
    }

    #[inline]
    pub fn base_decl_len(&self) -> usize {
        self.base_decl_len
    }

    #[inline]
    pub fn policy(&self) -> CheckPolicy {
        self.policy
    }

    #[inline]
    pub fn cache_stats(&self) -> CacheStats {
        self.session_cache
            .as_ref()
            .map_or_else(CacheStats::default, MonotonicSessionCache::stats)
    }

    /// Incrementally verify ONLY delta declarations in `self.base_decl_len..arena.decls.len()`
    /// (plus any re-exported theorems with distinct proof bodies and temporarily upgraded base
    /// axioms), reusing the verified base `ParallelEnv` and `MonotonicSessionCache`.
    pub fn check_delta(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_base_indices: &[usize],
    ) -> (KernelOutcome, CheckStats) {
        self.check_delta_with_policy(
            arena,
            num_threads,
            extra_theorems,
            upgraded_base_indices,
            self.policy,
        )
    }

    /// Incrementally verify delta declarations in `self.base_decl_len..arena.decls.len()` under an
    /// explicit `delta_policy` (e.g., `CheckPolicy::StrictArena` on untrusted `.kproof` overlays
    /// loaded atop an `OleanLibrary` `.olean` base).
    pub fn check_delta_with_policy(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_base_indices: &[usize],
        delta_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        let effective_threads = resolve_effective_threads(num_threads);
        let dag_start = ElapsedTimer::now();
        let delta_decls = arena.decls.len().saturating_sub(self.base_decl_len);
        let mut stats = CheckStats {
            total_decls: delta_decls,
            ..CheckStats::default()
        };

        if arena.arena_id() != self.arena_id {
            stats.dag_time = dag_start.elapsed();
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "ARENA_MISMATCH",
                    format!(
                        "arena identity {} does not match incremental session arena {}",
                        arena.arena_id(),
                        self.arena_id
                    ),
                )),
                stats,
            );
        }

        if arena.decls.len() < self.base_decl_len {
            stats.dag_time = dag_start.elapsed();
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "INVALID_BASE_DECL",
                    format!(
                        "arena decl count {} is below session base {}",
                        arena.decls.len(),
                        self.base_decl_len
                    ),
                )),
                stats,
            );
        }

        if let Some(&bad_idx) = upgraded_base_indices
            .iter()
            .find(|&&idx| idx >= self.base_decl_len)
        {
            stats.dag_time = dag_start.elapsed();
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "INVALID_BASE_DECL",
                    format!(
                        "upgraded base decl index {bad_idx} exceeds session base {}",
                        self.base_decl_len
                    ),
                )),
                stats,
            );
        }

        if let Err(e) = validate_inductive_block_spans_range(arena, self.base_decl_len) {
            stats.dag_time = dag_start.elapsed();
            return (KernelOutcome::Rejected(e), stats);
        }

        let dag = match DeclDag::from_arena_range(arena, self.base_decl_len) {
            Ok(dag) => dag,
            Err(e) => {
                stats.dag_time = dag_start.elapsed();
                return (KernelOutcome::Rejected(e), stats);
            }
        };
        stats.dag_nodes = dag.stats().nodes;
        stats.dag_edges = dag.stats().edges;

        if let Some(dup_outcome) =
            check_dag_duplicates_from(arena, &dag, self.base_decl_len, delta_policy)
        {
            stats.dag_time = dag_start.elapsed();
            return (dup_outcome, stats);
        }

        if !upgraded_base_indices.is_empty() || !extra_theorems.is_empty() {
            // Pre-validate headers of temporarily upgraded base theorems before delta execution
            // so no upgraded slot can hold a non-Theorem or ill-scoped expression.
            for &base_idx in upgraded_base_indices {
                if decl_unit_span(arena, base_idx).2 {
                    let name = quot::name_to_string(arena, arena.decls[base_idx].name());
                    let mut err = KernelError::new(
                        "INVALID_UPGRADED_BASE",
                        format!(
                            "upgraded base slot {base_idx} ({name}) cannot be inside an inductive block"
                        ),
                    );
                    prefix_decl_name(&mut err, &name);
                    stats.dag_time = dag_start.elapsed();
                    return (KernelOutcome::Rejected(err), stats);
                }
                match &arena.decls[base_idx] {
                    Decl::Theorem {
                        name,
                        level_params,
                        ty,
                        val,
                        ..
                    } => {
                        if let Err(err_outcome) = map_kernel_outcome(
                            arena,
                            *name,
                            check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
                        ) {
                            stats.dag_time = dag_start.elapsed();
                            return (err_outcome, stats);
                        }
                    }
                    other @ Decl::Axiom { .. } | other @ Decl::Definition { .. } | other @ Decl::Opaque { .. } | other @ Decl::Quot { .. } | other @ Decl::Inductive(_) | other @ Decl::Constructor(_) | other @ Decl::Recursor(_) => {
                        let name = quot::name_to_string(arena, other.name());
                        let mut err = KernelError::new(
                            "INVALID_UPGRADED_BASE",
                            format!("upgraded base declaration {name} must be a Theorem"),
                        );
                        prefix_decl_name(&mut err, &name);
                        stats.dag_time = dag_start.elapsed();
                        return (KernelOutcome::Rejected(err), stats);
                    }
                }
            }
            if let Err(err_outcome) =
                validate_extra_theorems_against_arena(arena, extra_theorems, arena.decls.len())
            {
                stats.dag_time = dag_start.elapsed();
                return (err_outcome, stats);
            }
            if let Err(err_outcome) =
                check_reexport_and_upgrade_cycles(arena, upgraded_base_indices, extra_theorems)
            {
                stats.dag_time = dag_start.elapsed();
                return (err_outcome, stats);
            }
        }

        self.parallel_env.extend_for_delta(arena, self.base_decl_len);
        stats.dag_time = dag_start.elapsed();

        let config = CheckConfig {
            num_threads: effective_threads,
            policy: delta_policy,
            cache_shard_limit: 0,
        };
        let mut exec_res = if upgraded_base_indices.is_empty() {
            let (res, _) = execute_dag_parallel_into(
                arena,
                &dag,
                &mut self.parallel_env,
                self.session_cache.as_ref(),
                config,
                effective_threads,
                0,
                self.base_decl_len,
                &self.base_compiler_partials,
                &mut stats,
            );
            res
        } else {
            // When base axioms are temporarily upgraded to theorems, isolate execution from the
            // shared base cache and interleave upgraded theorems with delta units in exact
            // topological order so every upgraded theorem is type-checked AFTER its delta
            // prerequisites and BEFORE any delta declaration can delta-unfold it.
            execute_dag_with_upgrades(
                arena,
                &dag,
                &mut self.parallel_env,
                config,
                self.base_decl_len,
                &self.base_compiler_partials,
                upgraded_base_indices,
                &mut stats,
            )
        };

        if exec_res.is_ok() && !extra_theorems.is_empty() {
            let env = KernelEnv::new_parallel(arena, &self.parallel_env, None, delta_policy);
            let mut tc = TcState::new(arena);
            let mut extra_checked = 0usize;
            let cutoff = arena.decls.len() as u32;
            tc.set_decl_context(cutoff, DeclId(cutoff));

            for decl in extra_theorems {
                if let Err(outcome) = check_reexported_theorem(arena, &env, &mut tc, decl) {
                    exec_res = Err(outcome);
                    break;
                }
                extra_checked += 1;
            }
            stats.safe_checked += extra_checked;
        }

        let outcome = match exec_res {
            Ok(()) => KernelOutcome::Accepted,
            Err(outcome) => outcome,
        };
        (outcome, stats)
    }

    /// Roll back delta visibility in `ParallelEnv` and evict delta entries from
    /// `MonotonicSessionCache` while retaining verified `< base_decl_len` cache entries.
    pub fn rollback_delta(&mut self, min_upgraded_base_decl: Option<u32>) {
        let _ = self.rollback_delta_with_stats(min_upgraded_base_decl);
    }

    /// Like `rollback_delta`, returning session-cache cleanup scan/eviction counters.
    pub fn rollback_delta_with_stats(
        &mut self,
        min_upgraded_base_decl: Option<u32>,
    ) -> RetainStats {
        self.parallel_env.rollback(&self.base_env_ckpt);
        if let Some(cache) = &mut self.session_cache {
            let base = self.base_decl_len as u32;
            let retain_cutoff = min_upgraded_base_decl.map_or(base, |idx| idx.min(base));
            cache.retain_below_with_stats(retain_cutoff)
        } else {
            RetainStats::default()
        }
    }
}

/// Incremental wave-by-wave verification session for streaming `--lazy-proofs` `.olean` loading.
///
/// Preserves verified persistent `ParallelEnv` state (declarations, inductive metadata,
/// self-contained persistent universe levels, quotient registrations, type annotations,
/// compiler partials), durable `MonotonicSessionCache` entries (`valid_from < durable_end`,
/// strictly `< proof_ckpt.exprs_len`), and accumulated `CheckStats` across waves.
///
/// Two-phase per-wave flow (`verify_wave_durable` -> `verify_wave_theorems`):
/// 1. `verify_wave_durable` verifies durable declarations and theorem signatures BEFORE any
///    ephemeral theorem proof expressions are materialized, then calls
///    `session_cache.mark_base_cutoff(durable_end)` so verified durable cache entries stay warm
///    across all future waves.
/// 2. `verify_wave_theorems` validates acyclicity and checks materialized wave theorem proofs
///    in parallel with `valid_from = DeclId(durable_end)`, then unconditionally calls
///    `session_cache.retain_below(durable_end)` before Phase-D proof demotion and
///    `GlobalArena::rollback(proof_ckpt)` so zero rolled-back `ExprId`s can ever leak across waves.
#[derive(Clone, Copy, Debug)]
struct ElidedDepChunk {
    start: u32,
    len: u32,
    next: u32,
}

/// Compact flat-pool dependency graph retaining direct unit dependencies of verified theorem
/// proof bodies (`val`) after Phase-D demotion & rollback strips them from `GlobalArena`.
///
/// This guarantees cross-wave cycle detection remains 100% sound even if a later wave upgrades
/// an earlier `Decl::Axiom` to a `Decl::Theorem` (or adds a re-exported `extra_theorem` proof
/// body) that transitively references an already-stripped earlier theorem (`A -> ... -> T -> A`).
#[derive(Default)]
struct ElidedProofDepGraph {
    heads: Vec<u32>,
    chunks: Vec<ElidedDepChunk>,
    pool: Vec<u32>,
}

impl ElidedProofDepGraph {
    fn record_theorem_vals(
        &mut self,
        arena: &GlobalArena,
        slots: &[usize],
        extra_theorems: &[Decl],
    ) {
        if slots.is_empty() && extra_theorems.is_empty() {
            return;
        }
        let wk = WellKnownNames::from_arena(arena);
        let mut expr_stack: Vec<ExprId> = Vec::new();
        let mut seen_exprs: FxHashSet<ExprId> = FxHashSet::default();
        let mut seen_units: FxHashSet<u32> = FxHashSet::default();
        let mut deps: Vec<u32> = Vec::new();

        let mut record_one = |slot: usize, val: ExprId| {
            expr_stack.clear();
            seen_exprs.clear();
            seen_units.clear();
            deps.clear();
            expr_stack.push(val);

            let add_name_dep =
                |cname: NameId, seen_units: &mut FxHashSet<u32>, deps: &mut Vec<u32>| {
                    if let Some(did) = arena.get_decl_id(cname) {
                        let (dep_unit, _, _) = decl_unit_span(arena, did.0 as usize);
                        let dep_u32 = dep_unit as u32;
                        if seen_units.insert(dep_u32) {
                            deps.push(dep_u32);
                        }
                    }
                };

            let mut saw_lit_nat = false;
            let mut saw_lit_str = false;
            let mut saw_nat_cmp = false;
            while let Some(eid) = expr_stack.pop() {
                if (eid.0 as usize) >= arena.num_exprs() || !seen_exprs.insert(eid) {
                    continue;
                }
                let e = arena.get_expr(eid);
                match e.tag {
                    ExprTag::Const => {
                        let cname = NameId(e.a);
                        add_name_dep(cname, &mut seen_units, &mut deps);
                        if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                            saw_nat_cmp = true;
                        }
                    }
                    ExprTag::Proj => {
                        add_name_dep(NameId(e.a), &mut seen_units, &mut deps);
                        expr_stack.push(ExprId(e.c));
                    }
                    ExprTag::MData => expr_stack.push(ExprId(e.a)),
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        expr_stack.extend([ExprId(e.a), ExprId(e.b)]);
                    }
                    ExprTag::LetE => {
                        expr_stack.extend([ExprId(e.a), ExprId(e.b), ExprId(e.c)]);
                    }
                    ExprTag::LitNat => saw_lit_nat = true,
                    ExprTag::LitStr => saw_lit_str = true,
                    ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {}
                }
            }
            if saw_lit_nat {
                if let Some(n) = wk.nat {
                    add_name_dep(n, &mut seen_units, &mut deps);
                }
            }
            if saw_lit_str {
                for n in [
                    wk.string,
                    wk.string_of_list,
                    wk.string_mk,
                    wk.list,
                    wk.char_,
                    wk.char_of_nat,
                    wk.nat,
                ]
                .into_iter()
                .flatten()
                {
                    add_name_dep(n, &mut seen_units, &mut deps);
                }
            }
            if saw_nat_cmp {
                if let Some(n) = wk.bool_ {
                    add_name_dep(n, &mut seen_units, &mut deps);
                }
            }

            if deps.is_empty() {
                return;
            }
            if slot >= self.heads.len() {
                self.heads.resize(slot + 1, u32::MAX);
            }
            let start = self.pool.len() as u32;
            let len = deps.len() as u32;
            self.pool.extend_from_slice(&deps);
            let chunk_idx = self.chunks.len() as u32;
            let prev = self.heads[slot];
            self.chunks.push(ElidedDepChunk {
                start,
                len,
                next: prev,
            });
            self.heads[slot] = chunk_idx;
        };

        for &slot in slots {
            if let Some(Decl::Theorem { val, .. }) = arena.decls.get(slot) {
                record_one(slot, *val);
            }
        }
        for extra in extra_theorems {
            if let Decl::Theorem { name, val, .. } = extra {
                if let Some(did) = arena.get_decl_id(*name) {
                    record_one(did.0 as usize, *val);
                }
            }
        }
    }

    fn extend_deps_for_decl(
        &self,
        decl_idx: usize,
        min_unit_start: usize,
        seen_units: &mut FxHashSet<usize>,
        out: &mut Vec<usize>,
    ) {
        let mut cur = self.heads.get(decl_idx).copied().unwrap_or(u32::MAX);
        while cur != u32::MAX {
            let chunk = self.chunks[cur as usize];
            let start = chunk.start as usize;
            let end = start + chunk.len as usize;
            for &dep_u32 in &self.pool[start..end] {
                let dep = dep_u32 as usize;
                if dep >= min_unit_start && seen_units.insert(dep) {
                    out.push(dep);
                }
            }
            cur = chunk.next;
        }
    }
}

pub struct StreamingOleanSession {
    arena_id: Option<u64>,
    config: CheckConfig,
    verified_decl_len: usize,
    base_compiler_partials: Vec<(NameId, DeclId)>,
    parallel_env: ParallelEnv,
    session_cache: Option<MonotonicSessionCache>,
    elided_proof_deps: ElidedProofDepGraph,
    stats: CheckStats,
    weighted_speedup_num: f64,
    waves_verified: usize,
    failed: bool,
}

impl StreamingOleanSession {
    /// Create a fresh streaming verification session ready for Wave 0.
    ///
    /// Seeds `ParallelEnv` from an empty `GlobalArena` (`base_levels_len == 1`) so every
    /// persisted non-zero inductive `result_level` is deep-copied into `ParallelEnv`'s own
    /// persistent level table and completely decoupled from ephemeral `arena.levels` rollbacks.
    pub fn new(config: CheckConfig) -> Self {
        let empty = GlobalArena::new();
        Self {
            arena_id: None,
            config,
            verified_decl_len: 0,
            base_compiler_partials: Vec::new(),
            parallel_env: ParallelEnv::new(&empty),
            session_cache: None,
            elided_proof_deps: ElidedProofDepGraph::default(),
            stats: CheckStats::default(),
            weighted_speedup_num: 0.0,
            waves_verified: 0,
            failed: false,
        }
    }

    #[inline]
    pub fn config(&self) -> CheckConfig {
        self.config
    }

    #[inline]
    pub fn policy(&self) -> CheckPolicy {
        self.config.policy
    }

    #[inline]
    pub fn verified_decl_len(&self) -> usize {
        self.verified_decl_len
    }

    #[inline]
    pub fn waves_verified(&self) -> usize {
        self.waves_verified
    }

    #[inline]
    pub fn stats(&self) -> CheckStats {
        self.stats
    }

    fn ensure_session_cache(&mut self, arena: &GlobalArena) {
        if self.session_cache.is_none() && self.config.cache_shard_limit > 0 {
            self.session_cache = Some(MonotonicSessionCache::new_with_policy_and_base_cutoff(
                arena,
                self.config.cache_shard_limit,
                self.config.policy,
                self.verified_decl_len as u32,
            ));
        }
    }

    fn refresh_cache_stats(&mut self) {
        if let Some(cache) = &self.session_cache {
            self.stats.cache_stats = cache.stats();
        }
    }

    fn accumulate_wave_stats(&mut self, wave_stats: &CheckStats) {
        self.stats.total_decls += wave_stats.total_decls;
        self.stats.safe_checked += wave_stats.safe_checked;
        self.stats.inductive_blocks += wave_stats.inductive_blocks;
        self.stats.unsafe_skipped += wave_stats.unsafe_skipped;
        self.stats.trust_axioms += wave_stats.trust_axioms;
        self.stats.dag_nodes += wave_stats.dag_nodes;
        self.stats.dag_edges += wave_stats.dag_edges;
        self.stats.dag_time += wave_stats.dag_time;
        self.stats.check_time += wave_stats.check_time;
        if wave_stats.dag_nodes > 0
            && wave_stats.ideal_weighted_speedup.is_finite()
            && wave_stats.ideal_weighted_speedup >= 0.0
        {
            self.weighted_speedup_num +=
                wave_stats.ideal_weighted_speedup * (wave_stats.dag_nodes as f64);
        }
        self.stats.ideal_weighted_speedup = if self.stats.dag_nodes > 0 {
            self.weighted_speedup_num / (self.stats.dag_nodes as f64)
        } else {
            0.0
        };
        self.refresh_cache_stats();
    }

    fn check_arena_identity(&mut self, arena: &GlobalArena) -> Result<(), KernelOutcome> {
        match self.arena_id {
            Some(expected) if expected != arena.arena_id() => {
                self.failed = true;
                Err(KernelOutcome::Rejected(KernelError::new(
                    "ARENA_MISMATCH",
                    format!(
                        "arena identity {} does not match streaming session arena {expected}",
                        arena.arena_id()
                    ),
                )))
            }
            None => {
                self.arena_id = Some(arena.arena_id());
                Ok(())
            }
            Some(_) => Ok(()),
        }
    }

    /// Phase-A2 durable wave verification: verify all persistent declarations and proof-stripped
    /// theorem signatures in `wave_decl_start..arena.decls.len()` BEFORE any ephemeral theorem
    /// proof expressions are materialized above `proof_ckpt`.
    ///
    /// On success, advances `MonotonicSessionCache::mark_base_cutoff(durable_end)` so every
    /// verified durable cache entry (`< proof_ckpt.exprs_len`) stays warm across subsequent waves.
    pub fn verify_wave_durable(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming verification session already aborted after a prior error",
            ));
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }
        if wave_decl_start != self.verified_decl_len || wave_decl_start > arena.decls.len() {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "wave_decl_start {wave_decl_start} does not match verified_decl_len {} (arena has {} decls)",
                    self.verified_decl_len,
                    arena.decls.len()
                ),
            ));
        }

        let dag_start = ElapsedTimer::now();
        let wave_decls = arena.decls.len() - wave_decl_start;
        let mut wave_stats = CheckStats {
            total_decls: wave_decls,
            ..CheckStats::default()
        };

        if let Err(e) = validate_inductive_block_spans_range(arena, wave_decl_start) {
            wave_stats.dag_time = dag_start.elapsed();
            self.accumulate_wave_stats(&wave_stats);
            self.failed = true;
            return KernelOutcome::Rejected(e);
        }

        let dag = match DeclDag::from_arena_range(arena, wave_decl_start) {
            Ok(dag) => dag,
            Err(e) => {
                wave_stats.dag_time = dag_start.elapsed();
                self.accumulate_wave_stats(&wave_stats);
                self.failed = true;
                return KernelOutcome::Rejected(e);
            }
        };
        wave_stats.dag_nodes = dag.stats().nodes;
        wave_stats.dag_edges = dag.stats().edges;

        if let Some(dup_outcome) =
            check_dag_duplicates_from(arena, &dag, wave_decl_start, self.config.policy)
        {
            wave_stats.dag_time = dag_start.elapsed();
            self.accumulate_wave_stats(&wave_stats);
            self.failed = true;
            return dup_outcome;
        }

        self.ensure_session_cache(arena);
        self.parallel_env.extend_for_delta(arena, wave_decl_start);
        wave_stats.dag_time = dag_start.elapsed();

        let effective_threads = resolve_effective_threads(self.config.num_threads);

        let (exec_res, _) = execute_dag_parallel_into(
            arena,
            &dag,
            &mut self.parallel_env,
            self.session_cache.as_ref(),
            self.config,
            effective_threads,
            0,
            wave_decl_start,
            &self.base_compiler_partials,
            &mut wave_stats,
        );

        let durable_end = arena.decls.len();
        match exec_res {
            Ok(()) => {
                if let Some(cache) = &mut self.session_cache {
                    cache.mark_base_cutoff(durable_end as u32);
                }
                if self.config.policy == CheckPolicy::OleanLibrary {
                    for (off, decl) in arena.decls[wave_decl_start..durable_end].iter().enumerate() {
                        if is_compiler_partial(arena, decl) {
                            self.base_compiler_partials
                                .push((decl.name(), DeclId((wave_decl_start + off) as u32)));
                        }
                    }
                }
                self.verified_decl_len = durable_end;
                self.accumulate_wave_stats(&wave_stats);
                KernelOutcome::Accepted
            }
            Err(outcome) => {
                if let Some(cache) = &mut self.session_cache {
                    cache.retain_below(wave_decl_start as u32);
                }
                self.accumulate_wave_stats(&wave_stats);
                self.failed = true;
                outcome
            }
        }
    }

    /// Phase-C theorem verification: validate acyclicity and check all materialized wave
    /// `Decl::Theorem` proof bodies in parallel against the warm durable `MonotonicSessionCache`
    /// (`valid_from = DeclId(durable_end)`), then unconditionally call
    /// `session_cache.retain_below(durable_end)` before Phase-D demotion & arena rollback.
    pub fn verify_wave_theorems(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
    ) -> KernelOutcome {
        self.verify_wave_theorems_with_extras(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            &[],
        )
    }

    /// Like `verify_wave_theorems`, additionally cycle-checking and typechecking any duplicate /
    /// re-exported `Decl::Theorem` proof bodies in `extra_theorems` (same-wave or cross-wave)
    /// before Phase-D proof demotion and `GlobalArena::rollback(proof_ckpt)`.
    pub fn verify_wave_theorems_with_extras(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming verification session already aborted after a prior error",
            ));
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }
        let durable_end = self.verified_decl_len;
        if durable_end != arena.decls.len() || wave_decl_start > durable_end {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "verify_wave_theorems requires verified_decl_len ({durable_end}) == arena.decls.len() ({}) and wave_decl_start ({wave_decl_start}) <= durable_end",
                    arena.decls.len()
                ),
            ));
        }

        if materialized_theorem_slots.is_empty() && extra_theorems.is_empty() {
            self.waves_verified += 1;
            return KernelOutcome::Accepted;
        }

        let dag_start = ElapsedTimer::now();
        let mut has_upgraded_base = false;
        for &slot in materialized_theorem_slots {
            if slot >= durable_end {
                self.stats.dag_time += dag_start.elapsed();
                self.failed = true;
                return KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!(
                        "materialized theorem slot {slot} exceeds durable_end {durable_end}"
                    ),
                ));
            }
            if slot < wave_decl_start {
                has_upgraded_base = true;
            }
            if decl_unit_span(arena, slot).2 {
                let name = quot::name_to_string(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!(
                        "materialized slot {slot} ({name}) cannot be inside an inductive block"
                    ),
                );
                prefix_decl_name(&mut err, &name);
                self.stats.dag_time += dag_start.elapsed();
                self.failed = true;
                return KernelOutcome::Rejected(err);
            }
            match &arena.decls[slot] {
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    ..
                } => {
                    if let Err(err_outcome) = map_kernel_outcome(
                        arena,
                        *name,
                        check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
                    ) {
                        self.stats.dag_time += dag_start.elapsed();
                        self.failed = true;
                        return err_outcome;
                    }
                }
                other @ Decl::Axiom { .. } | other @ Decl::Definition { .. } | other @ Decl::Opaque { .. } | other @ Decl::Quot { .. } | other @ Decl::Inductive(_) | other @ Decl::Constructor(_) | other @ Decl::Recursor(_) => {
                    let name = quot::name_to_string(arena, other.name());
                    let mut err = KernelError::new(
                        "INVALID_MATERIALIZED_THEOREM",
                        format!("materialized slot {slot} ({name}) must be a Theorem"),
                    );
                    prefix_decl_name(&mut err, &name);
                    self.stats.dag_time += dag_start.elapsed();
                    self.failed = true;
                    return KernelOutcome::Rejected(err);
                }
            }
        }

        if let Err(err_outcome) =
            validate_extra_theorems_against_arena(arena, extra_theorems, durable_end)
        {
            self.stats.dag_time += dag_start.elapsed();
            self.failed = true;
            return err_outcome;
        }

        if let Err(err_outcome) = check_wave_theorem_cycles(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            &self.elided_proof_deps,
        ) {
            self.stats.dag_time += dag_start.elapsed();
            self.failed = true;
            return err_outcome;
        }

        let search_min_unit = if has_upgraded_base { 0 } else { wave_decl_start };
        let thm_dag = match build_materialized_theorem_dag(
            arena,
            materialized_theorem_slots,
            search_min_unit,
        ) {
            Ok(dag) => dag,
            Err(err_outcome) => {
                self.stats.dag_time += dag_start.elapsed();
                self.failed = true;
                return err_outcome;
            }
        };
        self.stats.dag_time += dag_start.elapsed();

        let check_start = ElapsedTimer::now();
        let effective_threads = resolve_effective_threads(self.config.num_threads);
        let cache_ref = if has_upgraded_base {
            None
        } else {
            self.session_cache.as_ref()
        };
        let cutoff = durable_end as u32;
        let cache_decl_id = DeclId(cutoff);
        let mut first_err: Option<KernelOutcome> = execute_materialized_theorem_dag(
            arena,
            &self.parallel_env,
            cache_ref,
            self.config.policy,
            effective_threads,
            cutoff,
            cache_decl_id,
            thm_dag,
        );

        if first_err.is_none() && !extra_theorems.is_empty() {
            let env_extra =
                KernelEnv::new_parallel(arena, &self.parallel_env, None, self.config.policy);
            let mut tc = TcState::new(arena);
            let mut extra_checked = 0usize;
            tc.set_decl_context(cutoff, cache_decl_id);
            for extra in extra_theorems {
                if let Err(outcome) = check_reexported_theorem(arena, &env_extra, &mut tc, extra) {
                    first_err = Some(outcome);
                    break;
                }
                extra_checked += 1;
            }
            self.stats.safe_checked += extra_checked;
        }

        // Unconditionally purge all ephemeral theorem-phase cache entries (`valid_from >= durable_end`)
        // BEFORE Phase-D demotes theorems and rolls back `proof_ckpt`, while retaining 100% of
        // verified durable entries (`valid_from < durable_end`, `< proof_ckpt.exprs_len`).
        if let Some(cache) = &mut self.session_cache {
            cache.retain_below(cutoff);
        }
        self.stats.check_time += check_start.elapsed();
        self.refresh_cache_stats();

        if let Some(outcome) = first_err {
            self.failed = true;
            outcome
        } else {
            self.elided_proof_deps.record_theorem_vals(
                arena,
                materialized_theorem_slots,
                extra_theorems,
            );
            self.waves_verified += 1;
            KernelOutcome::Accepted
        }
    }

    /// Incrementally verify the newly appended wave declarations `wave_decl_start..arena.decls.len()`
    /// in a single pass (plus any earlier-wave axiom slots temporarily materialized as `Decl::Theorem`
    /// in `materialized_theorem_slots`), evicting all wave entries `>= wave_decl_start` from
    /// `MonotonicSessionCache` before returning so Phase-D rollback cannot leave stale `ExprId`s.
    pub fn verify_wave(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
    ) -> KernelOutcome {
        self.verify_wave_with_extras(arena, wave_decl_start, materialized_theorem_slots, &[])
    }

    /// Like `verify_wave`, additionally verifying any re-exported theorem overlays with distinct
    /// proof bodies in `extra_theorems`.
    pub fn verify_wave_with_extras(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
    ) -> KernelOutcome {
        self.verify_wave_with_extras_and_policy(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            self.config.policy,
        )
    }

    /// Like `verify_wave_with_extras`, enforcing an explicit `wave_policy` (e.g.,
    /// `CheckPolicy::StrictArena` for untrusted `.kproof` overlays atop an `OleanLibrary` base).
    pub fn verify_wave_with_extras_and_policy(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        wave_policy: CheckPolicy,
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming verification session already aborted after a prior error",
            ));
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }

        if wave_decl_start != self.verified_decl_len || wave_decl_start > arena.decls.len() {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "wave_decl_start {wave_decl_start} does not match verified_decl_len {} (arena has {} decls)",
                    self.verified_decl_len,
                    arena.decls.len()
                ),
            ));
        }

        let mut upgraded_base_indices = Vec::new();
        let mut seen_upgraded = FxHashSet::default();
        for &slot in materialized_theorem_slots {
            if slot >= arena.decls.len() {
                self.failed = true;
                return KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!(
                        "materialized theorem slot {slot} exceeds arena decl count {}",
                        arena.decls.len()
                    ),
                ));
            }
            if decl_unit_span(arena, slot).2 {
                let name = quot::name_to_string(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!(
                        "materialized slot {slot} ({name}) cannot be inside an inductive block"
                    ),
                );
                prefix_decl_name(&mut err, &name);
                self.failed = true;
                return KernelOutcome::Rejected(err);
            }
            if !matches!(arena.decls[slot], Decl::Theorem { .. }) {
                let name = quot::name_to_string(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!("materialized slot {slot} ({name}) must be a Theorem"),
                );
                prefix_decl_name(&mut err, &name);
                self.failed = true;
                return KernelOutcome::Rejected(err);
            }
            if slot < wave_decl_start && seen_upgraded.insert(slot) {
                upgraded_base_indices.push(slot);
            }
        }

        let dag_start = ElapsedTimer::now();
        let wave_decls = arena.decls.len() - wave_decl_start;
        let mut wave_stats = CheckStats {
            total_decls: wave_decls,
            ..CheckStats::default()
        };

        if let Err(e) = validate_inductive_block_spans_range(arena, wave_decl_start) {
            wave_stats.dag_time = dag_start.elapsed();
            self.accumulate_wave_stats(&wave_stats);
            self.failed = true;
            return KernelOutcome::Rejected(e);
        }

        let dag = match DeclDag::from_arena_range(arena, wave_decl_start) {
            Ok(dag) => dag,
            Err(e) => {
                wave_stats.dag_time = dag_start.elapsed();
                self.accumulate_wave_stats(&wave_stats);
                self.failed = true;
                return KernelOutcome::Rejected(e);
            }
        };
        wave_stats.dag_nodes = dag.stats().nodes;
        wave_stats.dag_edges = dag.stats().edges;

        if let Some(dup_outcome) =
            check_dag_duplicates_from(arena, &dag, wave_decl_start, wave_policy)
        {
            wave_stats.dag_time = dag_start.elapsed();
            self.accumulate_wave_stats(&wave_stats);
            self.failed = true;
            return dup_outcome;
        }

        if !upgraded_base_indices.is_empty() || !extra_theorems.is_empty() {
            for &base_idx in &upgraded_base_indices {
                match &arena.decls[base_idx] {
                    Decl::Theorem {
                        name,
                        level_params,
                        ty,
                        val,
                        ..
                    } => {
                        if let Err(err_outcome) = map_kernel_outcome(
                            arena,
                            *name,
                            check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
                        ) {
                            wave_stats.dag_time = dag_start.elapsed();
                            self.accumulate_wave_stats(&wave_stats);
                            self.failed = true;
                            return err_outcome;
                        }
                    }
                    other @ Decl::Axiom { .. } | other @ Decl::Definition { .. } | other @ Decl::Opaque { .. } | other @ Decl::Quot { .. } | other @ Decl::Inductive(_) | other @ Decl::Constructor(_) | other @ Decl::Recursor(_) => {
                        let name = quot::name_to_string(arena, other.name());
                        let mut err = KernelError::new(
                            "INVALID_UPGRADED_BASE",
                            format!("upgraded base declaration {name} must be a Theorem"),
                        );
                        prefix_decl_name(&mut err, &name);
                        wave_stats.dag_time = dag_start.elapsed();
                        self.accumulate_wave_stats(&wave_stats);
                        self.failed = true;
                        return KernelOutcome::Rejected(err);
                    }
                }
            }
            if let Err(err_outcome) =
                validate_extra_theorems_against_arena(arena, extra_theorems, arena.decls.len())
            {
                wave_stats.dag_time = dag_start.elapsed();
                self.accumulate_wave_stats(&wave_stats);
                self.failed = true;
                return err_outcome;
            }
            if let Err(err_outcome) = check_wave_theorem_cycles(
                arena,
                wave_decl_start,
                &upgraded_base_indices,
                extra_theorems,
                &self.elided_proof_deps,
            ) {
                wave_stats.dag_time = dag_start.elapsed();
                self.accumulate_wave_stats(&wave_stats);
                self.failed = true;
                return err_outcome;
            }
        }

        self.ensure_session_cache(arena);
        self.parallel_env.extend_for_delta(arena, wave_decl_start);
        wave_stats.dag_time = dag_start.elapsed();

        let effective_threads = resolve_effective_threads(self.config.num_threads);

        let wave_config = CheckConfig {
            policy: wave_policy,
            ..self.config
        };

        let mut exec_res = if upgraded_base_indices.is_empty() {
            let (res, _) = execute_dag_parallel_into(
                arena,
                &dag,
                &mut self.parallel_env,
                self.session_cache.as_ref(),
                wave_config,
                effective_threads,
                0,
                wave_decl_start,
                &self.base_compiler_partials,
                &mut wave_stats,
            );
            // Evict all entries inserted during this single-phase wave (`valid_from >= wave_decl_start`)
            // because single-phase waves may contain ephemeral theorem proof `ExprId`s that get
            // rolled back by the caller after `verify_wave` returns.
            if let Some(cache) = &mut self.session_cache {
                cache.retain_below(wave_decl_start as u32);
            }
            res
        } else {
            let res = execute_dag_with_upgrades(
                arena,
                &dag,
                &mut self.parallel_env,
                wave_config,
                wave_decl_start,
                &self.base_compiler_partials,
                &upgraded_base_indices,
                &mut wave_stats,
            );
            // Evict any cached entries with `valid_from >= min_upgraded` because upgraded base
            // axiom slots mutated below `wave_decl_start`, invalidating prior session cache results.
            if let Some(cache) = &mut self.session_cache {
                let min_upgraded = upgraded_base_indices
                    .iter()
                    .copied()
                    .min()
                    .unwrap_or(wave_decl_start);
                cache.retain_below(min_upgraded as u32);
            }
            res
        };

        if exec_res.is_ok() && !extra_theorems.is_empty() {
            let env = KernelEnv::new_parallel(arena, &self.parallel_env, None, wave_policy);
            let mut tc = TcState::new(arena);
            let mut extra_checked = 0usize;
            let cutoff = arena.decls.len() as u32;
            tc.set_decl_context(cutoff, DeclId(cutoff));

            for decl in extra_theorems {
                if let Err(outcome) = check_reexported_theorem(arena, &env, &mut tc, decl) {
                    exec_res = Err(outcome);
                    break;
                }
                extra_checked += 1;
            }
            wave_stats.safe_checked += extra_checked;
        }

        self.accumulate_wave_stats(&wave_stats);

        match exec_res {
            Ok(()) => {
                let mut wave_thm_slots: Vec<usize> = upgraded_base_indices;
                for (off, decl) in arena.decls[wave_decl_start..].iter().enumerate() {
                    let idx = wave_decl_start + off;
                    if matches!(decl, Decl::Theorem { .. }) {
                        wave_thm_slots.push(idx);
                    }
                    if wave_policy == CheckPolicy::OleanLibrary
                        && is_compiler_partial(arena, decl)
                    {
                        self.base_compiler_partials
                            .push((decl.name(), DeclId(idx as u32)));
                    }
                }
                self.elided_proof_deps.record_theorem_vals(
                    arena,
                    &wave_thm_slots,
                    extra_theorems,
                );
                self.verified_decl_len = arena.decls.len();
                self.waves_verified += 1;
                KernelOutcome::Accepted
            }
            Err(outcome) => {
                self.failed = true;
                outcome
            }
        }
    }
}

struct MaterializedTheoremDag {
    unique_slots: Vec<usize>,
    in_deg: Vec<usize>,
    succs: Vec<Vec<usize>>,
    has_edges: bool,
}

fn build_materialized_theorem_dag(
    arena: &GlobalArena,
    materialized_theorem_slots: &[usize],
    search_min_unit: usize,
) -> Result<MaterializedTheoremDag, KernelOutcome> {
    let mut unique_slots: Vec<usize> = Vec::with_capacity(materialized_theorem_slots.len());
    let mut mat_idx_by_unit: FxHashMap<usize, usize> =
        FxHashMap::with_capacity_and_hasher(materialized_theorem_slots.len(), Default::default());
    for &slot in materialized_theorem_slots {
        let (unit_start, _, _) = decl_unit_span(arena, slot);
        if let std::collections::hash_map::Entry::Vacant(e) = mat_idx_by_unit.entry(unit_start) {
            let idx = unique_slots.len();
            e.insert(idx);
            unique_slots.push(slot);
        }
    }
    let num_nodes = unique_slots.len();
    if num_nodes <= 1 {
        return Ok(MaterializedTheoremDag {
            unique_slots,
            in_deg: vec![0; num_nodes],
            succs: vec![Vec::new(); num_nodes],
            has_edges: false,
        });
    }

    let mut in_deg: Vec<usize> = vec![0; num_nodes];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
    let mut has_edges = false;
    let mut memo: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    let mut visiting: FxHashSet<usize> = FxHashSet::default();

    for (i, &slot) in unique_slots.iter().enumerate() {
        let (unit_start, _, _) = decl_unit_span(arena, slot);
        let preds = collect_mat_theorem_preds(
            arena,
            search_min_unit,
            &mat_idx_by_unit,
            unit_start,
            &mut memo,
            &mut visiting,
        );
        for pred_idx in preds {
            if pred_idx == i {
                let name = quot::name_to_string(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "CYCLIC_DECL",
                    format!("cyclic dependency involving {name}"),
                );
                prefix_decl_name(&mut err, &name);
                return Err(KernelOutcome::Rejected(err));
            }
            succs[pred_idx].push(i);
            in_deg[i] += 1;
            has_edges = true;
        }
    }

    Ok(MaterializedTheoremDag {
        unique_slots,
        in_deg,
        succs,
        has_edges,
    })
}

fn collect_mat_theorem_preds(
    arena: &GlobalArena,
    search_min_unit: usize,
    mat_idx_by_unit: &FxHashMap<usize, usize>,
    root_unit: usize,
    memo: &mut FxHashMap<usize, Vec<usize>>,
    visiting: &mut FxHashSet<usize>,
) -> Vec<usize> {
    let direct_deps = collect_unit_direct_deps(arena, root_unit, search_min_unit);
    if direct_deps.is_empty() {
        return Vec::new();
    }
    if !visiting.insert(root_unit) {
        return Vec::new();
    }

    struct Frame {
        unit: usize,
        cache_result: bool,
        deps: Vec<usize>,
        next_idx: usize,
        acc: FxHashSet<usize>,
    }

    let mut stack: Vec<Frame> = vec![Frame {
        unit: root_unit,
        cache_result: false,
        deps: direct_deps,
        next_idx: 0,
        acc: FxHashSet::default(),
    }];

    while let Some(frame) = stack.last_mut() {
        if frame.next_idx < frame.deps.len() {
            let dep_unit = frame.deps[frame.next_idx];
            frame.next_idx += 1;
            if let Some(&pred_idx) = mat_idx_by_unit.get(&dep_unit) {
                frame.acc.insert(pred_idx);
            } else if dep_unit >= search_min_unit {
                if let Some(cached) = memo.get(&dep_unit) {
                    frame.acc.extend(cached.iter().copied());
                } else if visiting.insert(dep_unit) {
                    let child_deps = collect_unit_direct_deps(arena, dep_unit, search_min_unit);
                    stack.push(Frame {
                        unit: dep_unit,
                        cache_result: true,
                        deps: child_deps,
                        next_idx: 0,
                        acc: FxHashSet::default(),
                    });
                }
            }
        } else {
            let finished = stack.pop().expect("non-empty frame stack");
            visiting.remove(&finished.unit);
            let mut out: Vec<usize> = finished.acc.into_iter().collect();
            out.sort_unstable();
            if finished.cache_result {
                memo.insert(finished.unit, out.clone());
            }
            if let Some(parent) = stack.last_mut() {
                parent.acc.extend(out);
            } else {
                return out;
            }
        }
    }

    Vec::new()
}

fn cyclic_materialized_error(
    arena: &GlobalArena,
    unique_slots: &[usize],
    rem_in_deg: &[usize],
) -> KernelOutcome {
    let slot = rem_in_deg
        .iter()
        .enumerate()
        .find(|&(_, &deg)| deg > 0)
        .map(|(i, _)| unique_slots[i])
        .unwrap_or_else(|| unique_slots[0]);
    let name = quot::name_to_string(arena, arena.decls[slot].name());
    let mut err = KernelError::new(
        "CYCLIC_DECL",
        format!("cyclic dependency involving {name}"),
    );
    prefix_decl_name(&mut err, &name);
    KernelOutcome::Rejected(err)
}

fn run_theorem_dag_workers<S, FInit, FStep>(
    num_nodes: usize,
    in_deg: &[usize],
    succs: &[Vec<usize>],
    worker_count: usize,
    init_state: FInit,
    step: FStep,
) -> (Option<KernelOutcome>, usize, Vec<usize>)
where
    FInit: Fn() -> S + Sync,
    FStep: Fn(&mut S, usize) -> Result<(), KernelOutcome> + Sync,
{
    #[cfg(not(feature = "native-io"))]
    {
        let _ = worker_count;
        let mut ready: VecDeque<usize> = (0..num_nodes).filter(|&i| in_deg[i] == 0).collect();
        let mut rem_in_deg: Vec<usize> = in_deg.to_vec();
        let mut remaining = num_nodes;
        let mut local = init_state();
        while let Some(idx) = ready.pop_front() {
            if let Err(outcome) = step(&mut local, idx) {
                return (Some(outcome), remaining, rem_in_deg);
            }
            remaining -= 1;
            for &succ in &succs[idx] {
                rem_in_deg[succ] -= 1;
                if rem_in_deg[succ] == 0 {
                    ready.push_back(succ);
                }
            }
        }
        (None, remaining, rem_in_deg)
    }

    #[cfg(feature = "native-io")]
    {
    struct DagQueueState {
        ready: VecDeque<usize>,
        remaining: usize,
        active_workers: usize,
    }

    struct ActiveWorkerGuard<'a> {
        state: &'a Mutex<DagQueueState>,
        cv: &'a Condvar,
        cancelled: &'a AtomicBool,
        armed: bool,
    }

    impl Drop for ActiveWorkerGuard<'_> {
        fn drop(&mut self) {
            if self.armed {
                self.cancelled.store(true, Ordering::Release);
                let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_workers = guard.active_workers.saturating_sub(1);
                self.cv.notify_all();
            }
        }
    }

    let initial_ready: VecDeque<usize> = (0..num_nodes).filter(|&i| in_deg[i] == 0).collect();
    let rem_in_deg: Vec<AtomicUsize> = in_deg.iter().map(|&d| AtomicUsize::new(d)).collect();
    let state = Mutex::new(DagQueueState {
        ready: initial_ready,
        remaining: num_nodes,
        active_workers: 0,
    });
    let cv = Condvar::new();
    let cancelled = AtomicBool::new(false);
    let err_slot: Mutex<Option<KernelOutcome>> = Mutex::new(None);

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            scope.spawn(|| {
                let mut local = init_state();
                let mut newly_ready = Vec::new();
                loop {
                    let (idx, mut active_guard) = {
                        let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                        while guard.ready.is_empty()
                            && guard.active_workers > 0
                            && !cancelled.load(Ordering::Acquire)
                        {
                            guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                        }
                        if cancelled.load(Ordering::Acquire) {
                            break;
                        }
                        let Some(next_idx) = guard.ready.pop_front() else {
                            break;
                        };
                        guard.active_workers += 1;
                        let active_guard = ActiveWorkerGuard {
                            state: &state,
                            cv: &cv,
                            cancelled: &cancelled,
                            armed: true,
                        };
                        (next_idx, active_guard)
                    };

                    match step(&mut local, idx) {
                        Ok(()) => {
                            newly_ready.clear();
                            for &succ in &succs[idx] {
                                if rem_in_deg[succ].fetch_sub(1, Ordering::AcqRel) == 1 {
                                    newly_ready.push(succ);
                                }
                            }
                            let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                            guard.active_workers -= 1;
                            active_guard.armed = false;
                            guard.remaining -= 1;
                            for succ in newly_ready.drain(..) {
                                guard.ready.push_back(succ);
                            }
                            if !guard.ready.is_empty()
                                || guard.remaining == 0
                                || guard.active_workers == 0
                            {
                                cv.notify_all();
                            }
                        }
                        Err(outcome) => {
                            cancelled.store(true, Ordering::Release);
                            {
                                let mut err_guard =
                                    err_slot.lock().unwrap_or_else(|p| p.into_inner());
                                if err_guard.is_none() {
                                    *err_guard = Some(outcome);
                                }
                            }
                            let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                            guard.active_workers -= 1;
                            active_guard.armed = false;
                            cv.notify_all();
                            break;
                        }
                    }
                }
            });
        }
    });

    let outcome = err_slot.into_inner().unwrap_or_else(|p| p.into_inner());
    let remaining = state.into_inner().unwrap_or_else(|p| p.into_inner()).remaining;
    let unemitted_deg: Vec<usize> = rem_in_deg
        .iter()
        .map(|a| a.load(Ordering::Relaxed))
        .collect();
    (outcome, remaining, unemitted_deg)
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_materialized_theorem_dag(
    arena: &GlobalArena,
    parallel_env: &ParallelEnv,
    cache_ref: Option<&MonotonicSessionCache>,
    policy: CheckPolicy,
    effective_threads: usize,
    cutoff: u32,
    cache_decl_id: DeclId,
    thm_dag: MaterializedTheoremDag,
) -> Option<KernelOutcome> {
    let num_nodes = thm_dag.unique_slots.len();
    if num_nodes == 0 {
        return None;
    }
    let worker_count = effective_threads.max(1).min(num_nodes);
    let env = KernelEnv::new_parallel(arena, parallel_env, cache_ref, policy);

    if !thm_dag.has_edges {
        // Fast path: all materialized wave theorems are mutually independent (layer 0), so run
        // with zero synchronization overhead.
        if worker_count <= 1 {
            let mut tc = TcState::new(arena);
            for &slot in &thm_dag.unique_slots {
                if let Err(outcome) =
                    check_materialized_theorem(arena, &env, &mut tc, slot, cutoff, cache_decl_id)
                {
                    return Some(outcome);
                }
            }
            return None;
        }
        #[cfg(not(feature = "native-io"))]
        {
            unreachable!("pure-core build always uses worker_count <= 1")
        }
        #[cfg(feature = "native-io")]
        {
        let next_idx = AtomicUsize::new(0);
        let cancelled = AtomicBool::new(false);
        let err_slot: Mutex<Option<KernelOutcome>> = Mutex::new(None);
        let unique_slots = &thm_dag.unique_slots;
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let mut tc = TcState::new(arena);
                    while !cancelled.load(Ordering::Acquire) {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        let Some(&slot) = unique_slots.get(i) else {
                            break;
                        };
                        if let Err(outcome) = check_materialized_theorem(
                            arena,
                            &env,
                            &mut tc,
                            slot,
                            cutoff,
                            cache_decl_id,
                        ) {
                            cancelled.store(true, Ordering::Release);
                            let mut guard = err_slot.lock().unwrap_or_else(|p| p.into_inner());
                            if guard.is_none() {
                                *guard = Some(outcome);
                            }
                            break;
                        }
                    }
                });
            }
        });
        return err_slot.into_inner().unwrap_or_else(|p| p.into_inner());
        }
    }

    // Dependency-ordered execution: a theorem `T2` referencing another materialized theorem `T1`
    // (directly or transitively through durable declarations) NEVER runs until `T1` has passed
    // typechecking. Any failure in `T1` sets `cancelled` and aborts before `T2` is dispatched.
    if worker_count <= 1 {
        let mut ready: VecDeque<usize> = (0..num_nodes)
            .filter(|&i| thm_dag.in_deg[i] == 0)
            .collect();
        let mut rem_in_deg = thm_dag.in_deg;
        let mut completed = 0usize;
        let mut tc = TcState::new(arena);
        while let Some(idx) = ready.pop_front() {
            if let Err(outcome) = check_materialized_theorem(
                arena,
                &env,
                &mut tc,
                thm_dag.unique_slots[idx],
                cutoff,
                cache_decl_id,
            ) {
                return Some(outcome);
            }
            completed += 1;
            for &succ in &thm_dag.succs[idx] {
                rem_in_deg[succ] -= 1;
                if rem_in_deg[succ] == 0 {
                    ready.push_back(succ);
                }
            }
        }
        if completed != num_nodes {
            return Some(cyclic_materialized_error(
                arena,
                &thm_dag.unique_slots,
                &rem_in_deg,
            ));
        }
        return None;
    }

    let unique_slots = &thm_dag.unique_slots;
    let (mut outcome, remaining, unemitted_deg) = run_theorem_dag_workers(
        num_nodes,
        &thm_dag.in_deg,
        &thm_dag.succs,
        worker_count,
        || TcState::new(arena),
        |tc, idx| {
            check_materialized_theorem(arena, &env, tc, unique_slots[idx], cutoff, cache_decl_id)
        },
    );
    if outcome.is_none() && remaining != 0 {
        outcome = Some(cyclic_materialized_error(arena, unique_slots, &unemitted_deg));
    }
    outcome
}

fn check_materialized_theorem<'a>(
    arena: &'a GlobalArena,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    slot: usize,
    cutoff: u32,
    cache_decl_id: DeclId,
) -> Result<(), KernelOutcome> {
    let Decl::Theorem {
        name,
        level_params,
        ty,
        val,
        ..
    } = &arena.decls[slot]
    else {
        unreachable!("validated materialized theorem slot");
    };
    tc.set_decl_context(cutoff, cache_decl_id);
    tc.reset_for_decl(env, level_params);
    map_kernel_outcome(
        arena,
        *name,
        check_typed_value(env, tc, *name, *ty, *val, true),
    )
}

fn check_wave_theorem_cycles(
    arena: &GlobalArena,
    wave_decl_start: usize,
    materialized_theorem_slots: &[usize],
    extra_theorems: &[Decl],
    elided_proof_deps: &ElidedProofDepGraph,
) -> Result<(), KernelOutcome> {
    if materialized_theorem_slots.is_empty() && extra_theorems.is_empty() {
        return Ok(());
    }
    let mut extra_by_idx: FxHashMap<usize, Vec<&Decl>> = FxHashMap::default();
    let mut wave_start_units: Vec<usize> = Vec::new();
    let mut cross_wave_start_units: Vec<usize> = Vec::new();
    let mut start_seen: FxHashSet<usize> = FxHashSet::default();
    for &idx in materialized_theorem_slots {
        let (unit_start, _, _) = decl_unit_span(arena, idx);
        if start_seen.insert(unit_start) {
            if unit_start >= wave_decl_start {
                wave_start_units.push(unit_start);
            } else {
                cross_wave_start_units.push(unit_start);
            }
        }
    }
    for extra in extra_theorems {
        if let Some(did) = arena.get_decl_id(extra.name()) {
            let idx = did.0 as usize;
            let (unit_start, _, _) = decl_unit_span(arena, idx);
            extra_by_idx.entry(idx).or_default().push(extra);
            if start_seen.insert(unit_start) {
                if unit_start >= wave_decl_start {
                    wave_start_units.push(unit_start);
                } else {
                    cross_wave_start_units.push(unit_start);
                }
            }
        }
    }

    if !wave_start_units.is_empty() {
        run_wave_cycle_dfs(
            arena,
            &wave_start_units,
            wave_decl_start,
            &extra_by_idx,
            elided_proof_deps,
        )?;
    }
    if !cross_wave_start_units.is_empty() {
        // Cross-wave axiom upgrades or re-exported extra theorems (`unit_start < wave_decl_start`)
        // can close cycles dipping below `unit_start` (through forward intra-wave proof edges or
        // earlier-wave stripped theorems retained in `elided_proof_deps`), so traverse all units
        // (`min_unit_start = 0`) starting strictly from the cross-wave units.
        run_wave_cycle_dfs(
            arena,
            &cross_wave_start_units,
            0,
            &extra_by_idx,
            elided_proof_deps,
        )?;
    }
    Ok(())
}

fn run_wave_cycle_dfs(
    arena: &GlobalArena,
    start_units: &[usize],
    min_unit_start: usize,
    extra_by_idx: &FxHashMap<usize, Vec<&Decl>>,
    elided_proof_deps: &ElidedProofDepGraph,
) -> Result<(), KernelOutcome> {
    let collect_merged_unit_deps = |unit_start: usize| -> Vec<usize> {
        let (u_start, u_end, is_ind_block) = decl_unit_span(arena, unit_start);
        let skip_main_unit = unit_is_unsafe_block(arena, u_start, u_end, is_ind_block);
        let mut seen_units = FxHashSet::default();
        let mut deps = Vec::new();
        for idx in u_start..u_end {
            if !skip_main_unit {
                collect_decl_unit_deps(
                    arena,
                    &arena.decls[idx],
                    u_start,
                    is_ind_block,
                    min_unit_start,
                    &mut seen_units,
                    &mut deps,
                );
            }
            elided_proof_deps.extend_deps_for_decl(idx, min_unit_start, &mut seen_units, &mut deps);
            if let Some(extras) = extra_by_idx.get(&idx) {
                for extra in extras {
                    collect_decl_unit_deps(
                        arena,
                        extra,
                        u_start,
                        false,
                        min_unit_start,
                        &mut seen_units,
                        &mut deps,
                    );
                }
            }
        }
        deps
    };

    // Explicit iterative 3-color DFS over all unit dependencies (materialized theorems +
    // duplicate/re-exported extra theorem bodies + retained elided proof edges from prior waves)
    // with `unit_start >= min_unit_start` (1 = Gray active path, 2 = Black proven acyclic).
    let mut color: FxHashMap<usize, u8> = FxHashMap::default();
    let mut dfs_stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    for &start_unit in start_units {
        if color.get(&start_unit).copied().unwrap_or(0) == 2 {
            continue;
        }
        color.insert(start_unit, 1);
        dfs_stack.push((start_unit, collect_merged_unit_deps(start_unit), 0));
        while let Some((node, deps, next_pos)) = dfs_stack.last_mut() {
            if *next_pos < deps.len() {
                let dep = deps[*next_pos];
                *next_pos += 1;
                match color.get(&dep).copied().unwrap_or(0) {
                    1 => {
                        let name = quot::name_to_string(arena, arena.decls[start_unit].name());
                        let mut err = KernelError::new(
                            "CYCLIC_DECL",
                            format!("cyclic dependency involving {name}"),
                        );
                        prefix_decl_name(&mut err, &name);
                        return Err(KernelOutcome::Rejected(err));
                    }
                    2 => continue,
                    _ => {
                        color.insert(dep, 1);
                        dfs_stack.push((dep, collect_merged_unit_deps(dep), 0));
                    }
                }
            } else {
                let finished = *node;
                color.insert(finished, 2);
                dfs_stack.pop();
            }
        }
    }
    Ok(())
}

/// Map a declaration index to its atomic unit `(unit_start, unit_end, is_inductive_block)`.
/// Matches `DeclDag` and `topo_sort_olean_arena`, which treat each `InductiveBlockSpan`
/// as one indivisible node whose internal references (e.g. `Nat.rec` referencing `Nat.rec`
/// or `Nat.succ` referencing `Nat`) are legal intra-block recursion, not theorem cycles.
fn decl_unit_span(arena: &GlobalArena, decl_idx: usize) -> (usize, usize, bool) {
    let pos = arena
        .inductive_blocks
        .partition_point(|s| (s.types_start as usize) <= decl_idx);
    if pos > 0 {
        let span = arena.inductive_blocks[pos - 1];
        if (span.types_start as usize) <= decl_idx && decl_idx < (span.recs_end as usize) {
            return (span.types_start as usize, span.recs_end as usize, true);
        }
    }
    (decl_idx, decl_idx + 1, false)
}

fn collect_decl_unit_deps(
    arena: &GlobalArena,
    decl: &Decl,
    unit_start: usize,
    is_inductive_block: bool,
    min_unit_start: usize,
    seen_units: &mut FxHashSet<usize>,
    out: &mut Vec<usize>,
) {
    let mut stack: Vec<ExprId> = Vec::new();
    match decl {
        Decl::Axiom { ty, is_unsafe, .. } => {
            if !*is_unsafe {
                stack.push(*ty);
            }
        }
        Decl::Quot { ty, .. } => stack.push(*ty),
        Decl::Definition {
            ty, val, safety, ..
        } => match safety {
            DefinitionSafety::Safe => stack.extend([*ty, *val]),
            DefinitionSafety::Partial if !is_compiler_partial(arena, decl) => {
                stack.extend([*ty, *val]);
            }
            DefinitionSafety::Partial | DefinitionSafety::Unsafe => {}
        },
        Decl::Opaque {
            ty, val, is_unsafe, ..
        } => {
            if !*is_unsafe {
                stack.extend([*ty, *val]);
            }
        }
        Decl::Theorem { ty, val, .. } => stack.extend([*ty, *val]),
        Decl::Inductive(info) => {
            if !info.is_unsafe {
                stack.push(info.ty);
            }
        }
        Decl::Constructor(info) => {
            if !info.is_unsafe {
                stack.push(info.ty);
            }
        }
        Decl::Recursor(info) => {
            if !info.is_unsafe {
                stack.push(info.ty);
                stack.extend(info.rules.iter().map(|r| r.rhs));
            }
        }
    }

    let add_name_dep = |cname: NameId, seen_units: &mut FxHashSet<usize>, out: &mut Vec<usize>| {
        if let Some(did) = arena.get_decl_id(cname) {
            let (dep_unit, _, _) = decl_unit_span(arena, did.0 as usize);
            if dep_unit >= min_unit_start
                && !(is_inductive_block && dep_unit == unit_start)
                && seen_units.insert(dep_unit)
            {
                out.push(dep_unit);
            }
        }
    };

    let wk = WellKnownNames::from_arena(arena);
    if matches!(decl, Decl::Quot { .. }) {
        if let Some(eq_name) = wk.eq {
            add_name_dep(eq_name, seen_units, out);
        }
    }

    let mut saw_lit_nat = false;
    let mut saw_lit_str = false;
    let mut saw_nat_cmp = false;
    let mut seen_exprs: FxHashSet<ExprId> = FxHashSet::default();
    while let Some(eid) = stack.pop() {
        if (eid.0 as usize) >= arena.num_exprs() || !seen_exprs.insert(eid) {
            continue;
        }
        let e = arena.get_expr(eid);
        match e.tag {
            ExprTag::Const => {
                let cname = NameId(e.a);
                add_name_dep(cname, seen_units, out);
                if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                    saw_nat_cmp = true;
                }
            }
            ExprTag::Proj => {
                add_name_dep(NameId(e.a), seen_units, out);
                stack.push(ExprId(e.c));
            }
            ExprTag::MData => stack.push(ExprId(e.a)),
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.extend([ExprId(e.a), ExprId(e.b)]);
            }
            ExprTag::LetE => stack.extend([ExprId(e.a), ExprId(e.b), ExprId(e.c)]),
            ExprTag::LitNat => saw_lit_nat = true,
            ExprTag::LitStr => saw_lit_str = true,
            ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {}
        }
    }

    if saw_lit_nat {
        if let Some(n) = wk.nat {
            add_name_dep(n, seen_units, out);
        }
    }
    if saw_lit_str {
        for n in [
            wk.string,
            wk.string_of_list,
            wk.string_mk,
            wk.list,
            wk.char_,
            wk.char_of_nat,
            wk.nat,
        ]
        .into_iter()
        .flatten()
        {
            add_name_dep(n, seen_units, out);
        }
    }
    if saw_nat_cmp {
        if let Some(n) = wk.bool_ {
            add_name_dep(n, seen_units, out);
        }
    }
}

fn unit_is_unsafe_block(arena: &GlobalArena, u_start: usize, u_end: usize, is_ind_block: bool) -> bool {
    if !is_ind_block {
        return false;
    }
    (u_start..u_end).any(|d| match &arena.decls[d] {
        Decl::Inductive(i) => i.is_unsafe,
        Decl::Constructor(c) => c.is_unsafe,
        Decl::Recursor(r) => r.is_unsafe,
        Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } => false,
    })
}

fn collect_unit_direct_deps(
    arena: &GlobalArena,
    unit_start: usize,
    min_unit_start: usize,
) -> Vec<usize> {
    let (u_start, u_end, is_ind_block) = decl_unit_span(arena, unit_start);
    if unit_is_unsafe_block(arena, u_start, u_end, is_ind_block) {
        return Vec::new();
    }
    let mut seen_units = FxHashSet::default();
    let mut deps = Vec::new();
    for idx in u_start..u_end {
        collect_decl_unit_deps(
            arena,
            &arena.decls[idx],
            u_start,
            is_ind_block,
            min_unit_start,
            &mut seen_units,
            &mut deps,
        );
    }
    deps
}

fn collect_delta_deps_through_base(
    arena: &GlobalArena,
    base_decl_len: usize,
    min_upgraded_unit: usize,
    unit_of_name: &FxHashMap<NameId, usize>,
    root_base_unit: usize,
    memo: &mut FxHashMap<usize, Vec<usize>>,
    visiting: &mut FxHashSet<usize>,
) -> Vec<usize> {
    if let Some(cached) = memo.get(&root_base_unit) {
        return cached.clone();
    }
    if root_base_unit < min_upgraded_unit || !visiting.insert(root_base_unit) {
        return Vec::new();
    }

    struct Frame {
        unit: usize,
        deps: Vec<usize>,
        next_idx: usize,
        acc: FxHashSet<usize>,
    }

    let mut stack: Vec<Frame> = vec![Frame {
        unit: root_base_unit,
        deps: collect_unit_direct_deps(arena, root_base_unit, min_upgraded_unit),
        next_idx: 0,
        acc: FxHashSet::default(),
    }];

    while let Some(frame) = stack.last_mut() {
        if frame.next_idx < frame.deps.len() {
            let dep_unit = frame.deps[frame.next_idx];
            frame.next_idx += 1;
            if dep_unit >= base_decl_len {
                let name = arena.decls[dep_unit].name();
                if let Some(&delta_u) = unit_of_name.get(&name) {
                    frame.acc.insert(delta_u);
                }
            } else if dep_unit >= min_upgraded_unit {
                if let Some(cached) = memo.get(&dep_unit) {
                    frame.acc.extend(cached.iter().copied());
                } else if visiting.insert(dep_unit) {
                    let child_deps = collect_unit_direct_deps(arena, dep_unit, min_upgraded_unit);
                    stack.push(Frame {
                        unit: dep_unit,
                        deps: child_deps,
                        next_idx: 0,
                        acc: FxHashSet::default(),
                    });
                }
            }
        } else {
            let finished = stack.pop().expect("non-empty frame stack");
            visiting.remove(&finished.unit);
            let mut out: Vec<usize> = finished.acc.into_iter().collect();
            out.sort_unstable();
            memo.insert(finished.unit, out.clone());
            if let Some(parent) = stack.last_mut() {
                parent.acc.extend(out);
            } else {
                return out;
            }
        }
    }

    Vec::new()
}

#[allow(clippy::too_many_arguments)]
fn collect_schedule_targets_from_base(
    arena: &GlobalArena,
    dag: &DeclDag,
    base_decl_len: usize,
    min_upgraded_unit: usize,
    upgrade_node_of_unit: &FxHashMap<usize, usize>,
    root_base_unit: usize,
    expand_self_if_upgrade: bool,
    memo: &mut FxHashMap<usize, Vec<usize>>,
    visiting: &mut FxHashSet<usize>,
) -> Vec<usize> {
    if !expand_self_if_upgrade {
        if let Some(&up_node) = upgrade_node_of_unit.get(&root_base_unit) {
            return vec![up_node];
        }
        if let Some(cached) = memo.get(&root_base_unit) {
            return cached.clone();
        }
    }
    if root_base_unit < min_upgraded_unit || !visiting.insert(root_base_unit) {
        return Vec::new();
    }

    struct Frame {
        unit: usize,
        cache_result: bool,
        deps: Vec<usize>,
        next_idx: usize,
        acc: FxHashSet<usize>,
    }

    let mut stack: Vec<Frame> = vec![Frame {
        unit: root_base_unit,
        cache_result: !expand_self_if_upgrade,
        deps: collect_unit_direct_deps(arena, root_base_unit, min_upgraded_unit),
        next_idx: 0,
        acc: FxHashSet::default(),
    }];

    while let Some(frame) = stack.last_mut() {
        if frame.next_idx < frame.deps.len() {
            let dep_unit = frame.deps[frame.next_idx];
            frame.next_idx += 1;
            if dep_unit >= base_decl_len {
                if let Ok(delta_node) = dag
                    .nodes()
                    .binary_search_by_key(&(dep_unit as u32), |n| n.declarations.start)
                {
                    frame.acc.insert(delta_node);
                }
            } else if let Some(&up_node) = upgrade_node_of_unit.get(&dep_unit) {
                frame.acc.insert(up_node);
            } else if dep_unit >= min_upgraded_unit {
                if let Some(cached) = memo.get(&dep_unit) {
                    frame.acc.extend(cached.iter().copied());
                } else if visiting.insert(dep_unit) {
                    let child_deps = collect_unit_direct_deps(arena, dep_unit, min_upgraded_unit);
                    stack.push(Frame {
                        unit: dep_unit,
                        cache_result: true,
                        deps: child_deps,
                        next_idx: 0,
                        acc: FxHashSet::default(),
                    });
                }
            }
        } else {
            let finished = stack.pop().expect("non-empty frame stack");
            visiting.remove(&finished.unit);
            let mut out: Vec<usize> = finished.acc.into_iter().collect();
            out.sort_unstable();
            if finished.cache_result {
                memo.insert(finished.unit, out.clone());
            }
            if let Some(parent) = stack.last_mut() {
                parent.acc.extend(out);
            } else {
                return out;
            }
        }
    }

    Vec::new()
}

#[allow(clippy::too_many_arguments)]
fn execute_dag_with_upgrades(
    arena: &GlobalArena,
    dag: &DeclDag,
    parallel_env: &mut ParallelEnv,
    config: CheckConfig,
    base_decl_len: usize,
    base_compiler_partials: &[(NameId, DeclId)],
    upgraded_base_indices: &[usize],
    stats: &mut CheckStats,
) -> Result<(), KernelOutcome> {
    let check_start = ElapsedTimer::now();
    let num_delta = dag.nodes().len();
    let mut unique_upgrades: Vec<usize> = Vec::with_capacity(upgraded_base_indices.len());
    let mut upgrade_node_of_unit: FxHashMap<usize, usize> = FxHashMap::default();
    for &idx in upgraded_base_indices {
        let (unit_start, _, _) = decl_unit_span(arena, idx);
        if let std::collections::hash_map::Entry::Vacant(e) =
            upgrade_node_of_unit.entry(unit_start)
        {
            let node_id = num_delta + unique_upgrades.len();
            e.insert(node_id);
            unique_upgrades.push(idx);
        }
    }
    let total_nodes = num_delta + unique_upgrades.len();
    let min_upgraded_unit = upgrade_node_of_unit
        .keys()
        .copied()
        .min()
        .unwrap_or(usize::MAX);

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); total_nodes];
    let mut in_deg: Vec<usize> = vec![0; total_nodes];
    let mut memo: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    let mut visiting: FxHashSet<usize> = FxHashSet::default();

    for (j, node) in dag.nodes().iter().enumerate() {
        let mut preds: FxHashSet<usize> = node.predecessors.iter().copied().collect();
        let unit_start = node.declarations.start as usize;
        for dep_unit in collect_unit_direct_deps(arena, unit_start, min_upgraded_unit) {
            if dep_unit < base_decl_len && dep_unit >= min_upgraded_unit {
                for target in collect_schedule_targets_from_base(
                    arena,
                    dag,
                    base_decl_len,
                    min_upgraded_unit,
                    &upgrade_node_of_unit,
                    dep_unit,
                    false,
                    &mut memo,
                    &mut visiting,
                ) {
                    if target == j {
                        let name = quot::name_to_string(arena, arena.decls[unit_start].name());
                        let mut err = KernelError::new(
                            "CYCLIC_DECL",
                            format!("cyclic dependency involving {name}"),
                        );
                        prefix_decl_name(&mut err, &name);
                        stats.check_time = check_start.elapsed();
                        return Err(KernelOutcome::Rejected(err));
                    }
                    preds.insert(target);
                }
            }
        }
        in_deg[j] = preds.len();
        for pred in preds {
            succs[pred].push(j);
        }
    }

    for (u_off, &base_idx) in unique_upgrades.iter().enumerate() {
        let node_id = num_delta + u_off;
        let (unit_start, _, _) = decl_unit_span(arena, base_idx);
        let preds = collect_schedule_targets_from_base(
            arena,
            dag,
            base_decl_len,
            min_upgraded_unit,
            &upgrade_node_of_unit,
            unit_start,
            true,
            &mut memo,
            &mut visiting,
        );
        let mut count = 0usize;
        for pred in preds {
            if pred == node_id {
                let name = quot::name_to_string(arena, arena.decls[base_idx].name());
                let mut err = KernelError::new(
                    "CYCLIC_DECL",
                    format!("cyclic dependency involving {name}"),
                );
                prefix_decl_name(&mut err, &name);
                stats.check_time = check_start.elapsed();
                return Err(KernelOutcome::Rejected(err));
            }
            succs[pred].push(node_id);
            count += 1;
        }
        in_deg[node_id] = count;
    }

    // Priority 0: ready upgraded base theorems (verified before any dependent delta unit).
    // Priority 1: ready delta units in ascending declaration order.
    let mut ready: BinaryHeap<Reverse<(u8, usize)>> = BinaryHeap::new();
    for (nid, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            let prio = if nid >= num_delta { 0 } else { 1 };
            ready.push(Reverse((prio, nid)));
        }
    }
    let mut order = Vec::with_capacity(total_nodes);
    let mut emitted = vec![false; total_nodes];
    while let Some(Reverse((_, nid))) = ready.pop() {
        emitted[nid] = true;
        order.push(nid);
        for &next in &succs[nid] {
            in_deg[next] -= 1;
            if in_deg[next] == 0 {
                let prio = if next >= num_delta { 0 } else { 1 };
                ready.push(Reverse((prio, next)));
            }
        }
    }
    if let Some((nid, _)) = emitted.iter().enumerate().find(|&(_, &was_emitted)| !was_emitted) {
        let decl_idx = if nid >= num_delta {
            unique_upgrades[nid - num_delta]
        } else {
            dag.nodes()[nid].declarations.start as usize
        };
        let name = quot::name_to_string(arena, arena.decls[decl_idx].name());
        let mut err = KernelError::new(
            "CYCLIC_DECL",
            format!("cyclic dependency involving {name}"),
        );
        prefix_decl_name(&mut err, &name);
        stats.check_time = check_start.elapsed();
        return Err(KernelOutcome::Rejected(err));
    }

    let safe_checked = AtomicUsize::new(0);
    let inductive_blocks = AtomicUsize::new(0);
    let unsafe_skipped = AtomicUsize::new(0);
    let trust_axioms = AtomicUsize::new(0);
    let mut ind_scratch = InductiveScratch::default();

    let mut exec_res: Result<(), KernelOutcome> = {
        let env = KernelEnv::new_parallel(arena, parallel_env, None, config.policy);
        let mut tc = TcState::new(arena);
        let full_cutoff = arena.decls.len() as u32;
        let mut res = Ok(());
        for nid in order {
            if nid >= num_delta {
                let base_idx = unique_upgrades[nid - num_delta];
                tc.set_decl_context(full_cutoff, DeclId(full_cutoff));
                if let Err(outcome) =
                    check_reexported_theorem(arena, &env, &mut tc, &arena.decls[base_idx])
                {
                    res = Err(outcome);
                    break;
                }
                safe_checked.fetch_add(1, Ordering::Relaxed);
            } else {
                let node = &dag.nodes()[nid];
                let cutoff = node.declarations.start;
                let decl_id = DeclId(cutoff);
                tc.set_decl_context(cutoff, decl_id);
                if config.policy == CheckPolicy::OleanLibrary
                    && is_compiler_partial(arena, arena.get_decl(decl_id))
                {
                    continue;
                }
                let step = if matches!(arena.decls[cutoff as usize], Decl::Inductive(_)) {
                    if let Ok(span_idx) = arena
                        .inductive_blocks
                        .binary_search_by_key(&cutoff, |s| s.types_start)
                    {
                        let span = arena.inductive_blocks[span_idx];
                        check_inductive_span_parallel(
                            &env,
                            parallel_env,
                            &mut tc,
                            &mut ind_scratch,
                            span,
                            config.policy,
                            &safe_checked,
                            &inductive_blocks,
                            &unsafe_skipped,
                        )
                    } else {
                        check_single_decl_parallel(
                            &env,
                            parallel_env,
                            &mut tc,
                            decl_id,
                            cutoff,
                            config.policy,
                            &safe_checked,
                            &unsafe_skipped,
                            &trust_axioms,
                        )
                    }
                } else {
                    check_single_decl_parallel(
                        &env,
                        parallel_env,
                        &mut tc,
                        decl_id,
                        cutoff,
                        config.policy,
                        &safe_checked,
                        &unsafe_skipped,
                        &trust_axioms,
                    )
                };
                if let Err(outcome) = step {
                    res = Err(outcome);
                    break;
                }
            }
        }
        res
    };

    if exec_res.is_ok() && config.policy == CheckPolicy::OleanLibrary {
        match check_compiler_partials_from(arena, parallel_env, base_decl_len, base_compiler_partials)
        {
            Ok(n) => {
                safe_checked.fetch_add(n, Ordering::Relaxed);
            }
            Err(outcome) => {
                exec_res = Err(outcome);
            }
        }
    }

    stats.check_time = check_start.elapsed();
    stats.safe_checked = safe_checked.load(Ordering::Relaxed);
    stats.inductive_blocks = inductive_blocks.load(Ordering::Relaxed);
    stats.unsafe_skipped = unsafe_skipped.load(Ordering::Relaxed);
    stats.trust_axioms = trust_axioms.load(Ordering::Relaxed);
    stats.cache_stats = CacheStats::default();
    exec_res
}

/// Verify that temporarily upgraded base axioms and re-exported theorems with distinct proof
/// bodies introduce neither direct self-references nor transitive dependency cycles across
/// base/delta units (treating each `InductiveBlockSpan` as one atomic unit, matching full
/// `topo_sort_olean_arena` semantics so legal intra-block recursion like `Nat.rec` is allowed
/// while inter-unit cycles through constructors/recursors or mutual re-exports are rejected).
fn check_reexport_and_upgrade_cycles(
    arena: &GlobalArena,
    upgraded_base_indices: &[usize],
    extra_theorems: &[Decl],
) -> Result<(), KernelOutcome> {
    let mut extra_by_idx: FxHashMap<usize, Vec<&Decl>> = FxHashMap::default();
    let mut start_units: Vec<usize> =
        Vec::with_capacity(upgraded_base_indices.len() + extra_theorems.len());
    let mut start_seen: FxHashSet<usize> = FxHashSet::default();
    let mut min_unit_start = usize::MAX;

    for &idx in upgraded_base_indices {
        let (unit_start, _, _) = decl_unit_span(arena, idx);
        min_unit_start = min_unit_start.min(unit_start);
        if start_seen.insert(unit_start) {
            start_units.push(unit_start);
        }
    }
    for extra in extra_theorems {
        if let Some(did) = arena.get_decl_id(extra.name()) {
            let idx = did.0 as usize;
            let (unit_start, _, _) = decl_unit_span(arena, idx);
            min_unit_start = min_unit_start.min(unit_start);
            extra_by_idx.entry(idx).or_default().push(extra);
            if start_seen.insert(unit_start) {
                start_units.push(unit_start);
            }
        }
    }
    if start_units.is_empty() {
        return Ok(());
    }

    let collect_merged_unit_deps = |unit_start: usize| -> Vec<usize> {
        let (u_start, u_end, is_ind_block) = decl_unit_span(arena, unit_start);
        let skip_main_unit = unit_is_unsafe_block(arena, u_start, u_end, is_ind_block);
        let mut seen_units = FxHashSet::default();
        let mut deps = Vec::new();
        for idx in u_start..u_end {
            if !skip_main_unit {
                collect_decl_unit_deps(
                    arena,
                    &arena.decls[idx],
                    u_start,
                    is_ind_block,
                    min_unit_start,
                    &mut seen_units,
                    &mut deps,
                );
            }
            if let Some(extras) = extra_by_idx.get(&idx) {
                for extra in extras {
                    collect_decl_unit_deps(
                        arena,
                        extra,
                        u_start,
                        false,
                        min_unit_start,
                        &mut seen_units,
                        &mut deps,
                    );
                }
            }
        }
        deps
    };

    // Unified 3-color DFS over the merged unit dependency graph (base/upgraded decls + all
    // extra re-exported proof bodies + delta units with `unit_start >= min_unit_start`).
    // 1 = Gray (active DFS path), 2 = Black (proven acyclic).
    let mut color: FxHashMap<usize, u8> = FxHashMap::default();
    let mut dfs_stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    for &start_unit in &start_units {
        if color.get(&start_unit).copied().unwrap_or(0) == 2 {
            continue;
        }
        color.insert(start_unit, 1);
        dfs_stack.push((start_unit, collect_merged_unit_deps(start_unit), 0));
        while let Some((node, deps, next_pos)) = dfs_stack.last_mut() {
            if *next_pos < deps.len() {
                let dep = deps[*next_pos];
                *next_pos += 1;
                match color.get(&dep).copied().unwrap_or(0) {
                    1 => {
                        let name = quot::name_to_string(arena, arena.decls[start_unit].name());
                        let mut err = KernelError::new(
                            "CYCLIC_DECL",
                            format!("cyclic dependency involving {name}"),
                        );
                        prefix_decl_name(&mut err, &name);
                        return Err(KernelOutcome::Rejected(err));
                    }
                    2 => continue,
                    _ => {
                        color.insert(dep, 1);
                        dfs_stack.push((dep, collect_merged_unit_deps(dep), 0));
                    }
                }
            } else {
                let finished = *node;
                color.insert(finished, 2);
                dfs_stack.pop();
            }
        }
    }
    Ok(())
}

fn validate_extra_theorems_against_arena(
    arena: &GlobalArena,
    extra_theorems: &[Decl],
    max_slot: usize,
) -> Result<(), KernelOutcome> {
    let slot_bound = max_slot.min(arena.decls.len());
    for extra in extra_theorems {
        let Decl::Theorem {
            name,
            level_params,
            ty,
            val,
            ..
        } = extra
        else {
            let nm = quot::name_to_string(arena, extra.name());
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!("re-exported declaration {nm} must be a Theorem"),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        };
        let Some(did) = arena.get_decl_id(*name) else {
            let nm = quot::name_to_string(arena, *name);
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!("re-exported theorem {nm} has no verified declaration slot"),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        };
        let idx = did.0 as usize;
        if idx >= slot_bound {
            let nm = quot::name_to_string(arena, *name);
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!(
                    "re-exported theorem {nm} slot {idx} is outside verified range (< {slot_bound})"
                ),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        }
        if decl_unit_span(arena, idx).2 {
            let nm = quot::name_to_string(arena, *name);
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!("re-exported theorem {nm} target slot {idx} cannot be inside an inductive block"),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        }
        let (main_name, main_lps, main_ty) = match &arena.decls[idx] {
            Decl::Theorem {
                name: main_name,
                level_params: main_lps,
                ty: main_ty,
                ..
            } => (*main_name, main_lps.as_ref(), *main_ty),
            Decl::Axiom {
                name: main_name,
                level_params: main_lps,
                ty: main_ty,
                is_unsafe: false,
            } => (*main_name, main_lps.as_ref(), *main_ty),
            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {
                let nm = quot::name_to_string(arena, *name);
                let mut err = KernelError::new(
                    "INVALID_EXTRA_THEOREM",
                    format!(
                        "re-exported theorem {nm} target slot {idx} must be a Theorem or safe Axiom"
                    ),
                );
                prefix_decl_name(&mut err, &nm);
                return Err(KernelOutcome::Rejected(err));
            }
        };
        if main_name != *name || level_params.as_ref() != main_lps || *ty != main_ty {
            let nm = quot::name_to_string(arena, *name);
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!("re-exported theorem {nm} signature does not match target slot {idx}"),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        }
        map_kernel_outcome(
            arena,
            *name,
            check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
        )?;
    }
    Ok(())
}

fn verify_arena_extra_theorems<'a>(
    arena: &'a GlobalArena,
    env: &KernelEnv<'a>,
    stats: &mut CheckStats,
) -> Result<(), KernelOutcome> {
    if arena.extra_theorems.is_empty() {
        return Ok(());
    }
    validate_extra_theorems_against_arena(arena, &arena.extra_theorems, arena.decls.len())?;
    check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)?;
    let mut tc = TcState::new(arena);
    let cutoff = arena.decls.len() as u32;
    tc.set_decl_context(cutoff, DeclId(cutoff));
    for decl in &arena.extra_theorems {
        check_reexported_theorem(arena, env, &mut tc, decl)?;
        stats.safe_checked += 1;
    }
    Ok(())
}

fn check_reexported_theorem<'a>(
    arena: &'a GlobalArena,
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    decl: &Decl,
) -> Result<(), KernelOutcome> {
    let Decl::Theorem {
        name,
        level_params,
        ty,
        val,
        ..
    } = decl
    else {
        let name = quot::name_to_string(arena, decl.name());
        let mut err = KernelError::new(
            "INVALID_EXTRA_THEOREM",
            format!("re-exported declaration {name} must be a Theorem"),
        );
        prefix_decl_name(&mut err, &name);
        return Err(KernelOutcome::Rejected(err));
    };
    map_kernel_outcome(
        arena,
        *name,
        check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
    )?;
    tc.reset_for_decl(env, level_params);
    map_kernel_outcome(
        arena,
        *name,
        check_typed_value(env, tc, *name, *ty, *val, true),
    )
}

#[inline]
fn map_kernel_outcome(
    arena: &GlobalArena,
    name: NameId,
    res: Result<(), KernelError>,
) -> Result<(), KernelOutcome> {
    match res {
        Ok(()) => Ok(()),
        Err(e) if e.code == "UNIMPLEMENTED" => Err(KernelOutcome::Declined(e.detail)),
        Err(mut e) => {
            prefix_decl_name(&mut e, &quot::name_to_string(arena, name));
            Err(KernelOutcome::Rejected(e))
        }
    }
}

fn check_compiler_partials_from(
    arena: &GlobalArena,
    parallel_env: &mut ParallelEnv,
    start_decl: usize,
    base_compiler_partials: &[(NameId, DeclId)],
) -> Result<usize, KernelOutcome> {
    let partials: Vec<_> = arena
        .decls
        .iter()
        .enumerate()
        .skip(start_decl)
        .filter(|(_, decl)| is_compiler_partial(arena, decl))
        .collect();
    if partials.is_empty() {
        return Ok(0);
    }

    let map_error = |name, mut err: KernelError| {
        if err.code == "UNIMPLEMENTED" {
            return KernelOutcome::Declined(err.detail);
        }
        prefix_decl_name(&mut err, &quot::name_to_string(arena, name));
        KernelOutcome::Rejected(err)
    };
    // Duplicate-name and structural header checks must precede temporary insertion.
    {
        let env = KernelEnv::new_parallel(arena, parallel_env, None, CheckPolicy::OleanLibrary);
        for &(_, decl) in &partials {
            let Decl::Definition { name, level_params, ty, val, .. } = decl else {
                unreachable!();
            };
            check_common_header(arena, &env, u32::MAX, *name, level_params, &[*ty, *val])
                .map_err(|err| map_error(*name, err))?;
        }
    }
    // Recursive implementation signatures are available only after logical checking is complete.
    // Expose both verified base compiler partials and current delta compiler partials during
    // signature AND body verification: compiler-generated csimp equality signatures can
    // mention other recursive implementations (Mathlib.Util.CompileInductive).
    // Restore visibility on every Result exit so logical declarations never observe them.
    let mut saved_prev = Vec::with_capacity(base_compiler_partials.len() + partials.len());
    for &(name, did) in base_compiler_partials {
        let prev = parallel_env.insert_compiler_partial(name, did);
        saved_prev.push((name, prev));
    }
    for &(idx, decl) in &partials {
        let prev = parallel_env.insert_compiler_partial(decl.name(), DeclId(idx as u32));
        saved_prev.push((decl.name(), prev));
    }
    let check_res: Result<(), KernelOutcome> = (|| {
        let env = KernelEnv::new_parallel(arena, parallel_env, None, CheckPolicy::OleanLibrary);
        let mut tc = TcState::new(arena);
        for &(_, decl) in &partials {
            let Decl::Definition {
                name, level_params, ty, ..
            } = decl else {
                unreachable!();
            };
            tc.reset_for_decl(&env, level_params);
            infer_and_ensure_sort(&env, &mut tc, *ty).map_err(|err| map_error(*name, err))?;
        }
        for &(_, decl) in &partials {
            let Decl::Definition {
                name, level_params, ty, val, ..
            } = decl else {
                unreachable!();
            };
            tc.reset_for_decl(&env, level_params);
            check_typed_value(&env, &mut tc, *name, *ty, *val, false)
                .map_err(|err| map_error(*name, err))?;
        }
        Ok(())
    })();
    for (name, prev) in saved_prev.into_iter().rev() {
        parallel_env.restore_compiler_partial(name, prev);
    }
    check_res?;
    Ok(partials.len())
}

#[allow(clippy::too_many_arguments)]
fn check_single_decl_parallel<'a>(
    env: &KernelEnv<'a>,
    parallel_env: &ParallelEnv,
    tc: &mut TcState<'a>,
    decl_id: DeclId,
    cutoff: u32,
    policy: CheckPolicy,
    safe_checked: &AtomicUsize,
    unsafe_skipped: &AtomicUsize,
    trust_axioms: &AtomicUsize,
) -> Result<(), KernelOutcome> {
    let arena = env.arena;
    let map_err = |res: Result<(), KernelError>, name: NameId| -> Result<(), KernelOutcome> {
        map_kernel_outcome(arena, name, res)
    };

    match &arena.decls[decl_id.0 as usize] {
        Decl::Axiom {
            name,
            level_params,
            ty,
            is_unsafe,
        } => {
            if policy == CheckPolicy::StrictArena {
                if env.well_known.is_decline_axiom(*name) {
                    return Err(KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        quot::name_to_string(arena, *name)
                    )));
                }
                if *is_unsafe {
                    return Err(KernelOutcome::Rejected(KernelError::new(
                        "UNSAFE_AXIOM",
                        format!("unsafe axiom: {}", quot::name_to_string(arena, *name)),
                    )));
                }
            } else if *is_unsafe {
                unsafe_skipped.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }

            map_err(
                check_common_header(arena, env, cutoff, *name, level_params, &[*ty]),
                *name,
            )?;
            tc.reset_for_decl(env, level_params);
            map_err(infer_and_ensure_sort(env, tc, *ty), *name)?;
            if policy == CheckPolicy::OleanLibrary && env.well_known.is_decline_axiom(*name) {
                trust_axioms.fetch_add(1, Ordering::Relaxed);
            }
            safe_checked.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Decl::Definition {
            name,
            level_params,
            ty,
            val,
            hints: _,
            safety,
            all: _,
        } => match (policy, *safety) {
            (CheckPolicy::StrictArena, DefinitionSafety::Unsafe | DefinitionSafety::Partial) => {
                Err(KernelOutcome::Rejected(KernelError::new(
                    "UNSAFE_DEF",
                    format!(
                        "non-safe definition {} ({safety:?})",
                        quot::name_to_string(arena, *name)
                    ),
                )))
            }
            (CheckPolicy::OleanLibrary, DefinitionSafety::Unsafe) => {
                unsafe_skipped.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            (CheckPolicy::OleanLibrary, DefinitionSafety::Partial) | (_, DefinitionSafety::Safe) => {
                map_err(
                    check_common_header(arena, env, cutoff, *name, level_params, &[*ty, *val]),
                    *name,
                )?;
                tc.reset_for_decl(env, level_params);
                map_err(check_typed_value(env, tc, *name, *ty, *val, false), *name)?;
                safe_checked.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
        },
        Decl::Opaque {
            name,
            level_params,
            ty,
            val,
            is_unsafe,
            all: _,
        } => {
            if *is_unsafe {
                if policy == CheckPolicy::StrictArena {
                    return Err(KernelOutcome::Rejected(KernelError::new(
                        "UNSAFE_OPAQUE",
                        format!("unsafe opaque: {}", quot::name_to_string(arena, *name)),
                    )));
                }
                unsafe_skipped.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            map_err(
                check_common_header(arena, env, cutoff, *name, level_params, &[*ty, *val]),
                *name,
            )?;
            tc.reset_for_decl(env, level_params);
            map_err(check_typed_value(env, tc, *name, *ty, *val, false), *name)?;
            safe_checked.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Decl::Theorem {
            name,
            level_params,
            ty,
            val,
            all: _,
        } => {
            map_err(
                check_common_header(arena, env, cutoff, *name, level_params, &[*ty, *val]),
                *name,
            )?;
            tc.reset_for_decl(env, level_params);
            map_err(check_typed_value(env, tc, *name, *ty, *val, true), *name)?;
            safe_checked.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Decl::Quot {
            name,
            level_params,
            ty,
            kind,
        } => {
            map_err(
                check_common_header(arena, env, cutoff, *name, level_params, &[*ty]),
                *name,
            )?;
            let mut qs = env.quot_state_at(cutoff);
            map_err(
                quot::validate_quot_decl(arena, *name, level_params, *ty, *kind, &mut qs),
                *name,
            )?;
            tc.reset_for_decl(env, level_params);
            map_err(infer_and_ensure_sort(env, tc, *ty), *name)?;
            if !parallel_env.publish_quot(*kind, *name, decl_id) {
                let mut e = KernelError::new(
                    "QUOT_DUPLICATE",
                    format!(
                        "duplicate Quotient declaration for {}",
                        quot::expected_quot_name(*kind)
                    ),
                );
                prefix_decl_name(&mut e, &quot::name_to_string(arena, *name));
                return Err(KernelOutcome::Rejected(e));
            }
            safe_checked.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {
            Err(KernelOutcome::Rejected(KernelError::new(
                "ORPHAN_IND_DECL",
                "inductive/constructor/recursor declaration outside inductive block",
            )))
        }
    }
}

fn scan_inductive_span_safety(
    arena: &GlobalArena,
    span: InductiveBlockSpan,
    policy: CheckPolicy,
) -> Result<bool, (KernelError, NameId)> {
    for idx in span.types_start..span.recs_end {
        let (code, label, name) = match &arena.decls[idx as usize] {
            Decl::Inductive(info) if info.is_unsafe => ("UNSAFE_IND", "inductive", info.name),
            Decl::Constructor(info) if info.is_unsafe => {
                ("UNSAFE_CTOR", "constructor", info.name)
            }
            Decl::Recursor(info) if info.is_unsafe => ("UNSAFE_REC", "recursor", info.name),
            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => continue,
        };
        if policy == CheckPolicy::StrictArena {
            let decl_name = quot::name_to_string(arena, name);
            return Err((KernelError::new(code, format!("unsafe {label}: {decl_name}")), name));
        }
        return Ok(true);
    }
    Ok(false)
}

fn populate_inductive_scratch(
    arena: &GlobalArena,
    span: InductiveBlockSpan,
    scratch: &mut InductiveScratch,
) -> Result<(), KernelError> {
    scratch.clear();
    for idx in span.types_start..span.types_end {
        match &arena.decls[idx as usize] {
            Decl::Inductive(info) => scratch.types.push(info.clone()),
            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Constructor(_) | Decl::Recursor(_) => {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    "expected Inductive decl in types slice",
                ));
            }
        }
    }
    for idx in span.ctors_start..span.ctors_end {
        match &arena.decls[idx as usize] {
            Decl::Constructor(info) => scratch.ctors.push(info.clone()),
            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Recursor(_) => {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    "expected Constructor decl in ctors slice",
                ));
            }
        }
    }
    for idx in span.recs_start..span.recs_end {
        match &arena.decls[idx as usize] {
            Decl::Recursor(info) => scratch.recs.push(info.clone()),
            Decl::Axiom { .. } | Decl::Definition { .. } | Decl::Theorem { .. } | Decl::Opaque { .. } | Decl::Quot { .. } | Decl::Inductive(_) | Decl::Constructor(_) => {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    "expected Recursor decl in recs slice",
                ));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_inductive_span_parallel<'a>(
    env: &KernelEnv<'a>,
    parallel_env: &ParallelEnv,
    tc: &mut TcState<'a>,
    scratch: &mut InductiveScratch,
    span: InductiveBlockSpan,
    policy: CheckPolicy,
    safe_checked: &AtomicUsize,
    inductive_blocks: &AtomicUsize,
    unsafe_skipped: &AtomicUsize,
) -> Result<(), KernelOutcome> {
    let arena = env.arena;
    let block_len = (span.recs_end - span.types_start) as usize;

    // Fast safety scan before populating scratch block buffers.
    match scan_inductive_span_safety(arena, span, policy) {
        Ok(true) => {
            unsafe_skipped.fetch_add(block_len, Ordering::Relaxed);
            return Ok(());
        }
        Ok(false) => {}
        Err((mut e, name)) => {
            prefix_decl_name(&mut e, &quot::name_to_string(arena, name));
            return Err(KernelOutcome::Rejected(e));
        }
    }

    if let Err(e) = populate_inductive_scratch(arena, span, scratch) {
        return Err(KernelOutcome::Rejected(e));
    }

    let block_ref = scratch.as_block_ref();
    let ind_name = || quot::name_to_string(arena, scratch.types[0].name);
    let mut summary = match inductive::check_inductive_block(env, tc, &block_ref) {
        Ok(s) => s,
        Err(e) if e.code == "UNIMPLEMENTED" => return Err(KernelOutcome::Declined(e.detail)),
        Err(mut e) => {
            prefix_decl_name(&mut e, &ind_name());
            return Err(KernelOutcome::Rejected(e));
        }
    };

    // Special prerequisite for `Eq` (`quot::validate_eq_prereq`).
    if scratch.types.len() == 1
        && quot::name_matches_str_path(arena, scratch.types[0].name, &["Eq"])
    {
        if let Err(mut e) = quot::validate_eq_prereq(arena, &scratch.types[0]) {
            prefix_decl_name(&mut e, &ind_name());
            return Err(KernelOutcome::Rejected(e));
        }
        if !parallel_env.publish_eq(scratch.types[0].name, DeclId(span.types_start)) {
            let mut e = KernelError::new("DUP_DECL", "duplicate Eq inductive");
            prefix_decl_name(&mut e, &ind_name());
            return Err(KernelOutcome::Rejected(e));
        }
    }

    // Persist `result_level` BEFORE publishing metadata so successors see valid persistent LevelIds.
    let persisted = parallel_env.persist_level(&tc.pool.levels, summary.raw_result_level);
    for meta in &mut summary.ind_metas {
        meta.result_level = persisted;
    }

    for (idx, (meta, ext_view)) in summary
        .ind_metas
        .into_iter()
        .zip(summary.external_views)
        .enumerate()
    {
        let decl_id = DeclId(span.types_start + idx as u32);
        parallel_env.publish_inductive(decl_id, meta, ext_view);
    }

    inductive_blocks.fetch_add(1, Ordering::Relaxed);
    safe_checked.fetch_add(block_len, Ordering::Relaxed);
    Ok(())
}

#[inline]
fn prefix_decl_name(err: &mut KernelError, name: &str) {
    let tag = format!("[decl={name}] ");
    if !err.detail.starts_with(&tag) {
        err.detail = format!("{tag}{}", err.detail);
    }
}

fn check_common_header(
    arena: &GlobalArena,
    env: &KernelEnv<'_>,
    tc_cutoff: u32,
    name: NameId,
    level_params: &[NameId],
    exprs: &[ExprId],
) -> Result<(), KernelError> {
    if env.is_registered(tc_cutoff, name) {
        return Err(KernelError::new(
            "DUP_DECL",
            format!("duplicate declaration: {}", quot::name_to_string(arena, name)),
        ));
    }
    check_header_without_dup(arena, name, level_params, exprs)
}

/// Exact iterative closedness check for expressions whose `u16` `loose_bvar_range`
/// saturated at `u16::MAX` (65,535+ nested binders). Returns `true` iff any `BVar(idx)`
/// escapes the enclosing binder depth (`idx >= depth`).
#[cold]
pub(crate) fn expr_has_loose_bvar_exact(arena: &GlobalArena, root: ExprId) -> bool {
    let mut stack: Vec<(ExprId, u32)> = vec![(root, 0)];
    // Memoizes the smallest binder depth at which a node was already proven closed.
    // If a node has no escaping BVar at depth `d`, it also has none at any depth >= `d`.
    let mut min_closed_depth: FxHashMap<ExprId, u32> = FxHashMap::default();
    while let Some((e, depth)) = stack.pop() {
        let Some(hot) = arena.expr_hot.get(e.0 as usize) else {
            continue;
        };
        if hot.loose_bvar_range == 0 {
            continue;
        }
        if hot.loose_bvar_range != u16::MAX && u32::from(hot.loose_bvar_range) <= depth {
            continue;
        }
        if let Some(&d_prev) = min_closed_depth.get(&e) {
            if d_prev <= depth {
                continue;
            }
        }
        min_closed_depth.insert(e, depth);
        match hot.tag {
            ExprTag::BVar => {
                if hot.a >= depth {
                    return true;
                }
            }
            ExprTag::Sort
            | ExprTag::Const
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::FVar => {}
            ExprTag::App => {
                stack.push((ExprId(hot.a), depth));
                stack.push((ExprId(hot.b), depth));
            }
            ExprTag::Lam | ExprTag::ForallE => {
                stack.push((ExprId(hot.a), depth));
                stack.push((ExprId(hot.b), depth.saturating_add(1)));
            }
            ExprTag::LetE => {
                stack.push((ExprId(hot.a), depth));
                stack.push((ExprId(hot.b), depth));
                stack.push((ExprId(hot.c), depth.saturating_add(1)));
            }
            ExprTag::Proj => {
                stack.push((ExprId(hot.c), depth));
            }
            ExprTag::MData => {
                stack.push((ExprId(hot.a), depth));
            }
        }
    }
    false
}

fn check_header_without_dup(
    arena: &GlobalArena,
    name: NameId,
    level_params: &[NameId],
    exprs: &[ExprId],
) -> Result<(), KernelError> {
    if level_params.len() > 1 {
        if level_params.len() <= 16 {
            for (i, &lp) in level_params.iter().enumerate() {
                if level_params[..i].contains(&lp) {
                    return Err(KernelError::new(
                        "DUP_LEVEL_PARAM",
                        format!(
                            "duplicate level parameter {} in {}",
                            quot::name_to_string(arena, lp),
                            quot::name_to_string(arena, name)
                        ),
                    ));
                }
            }
        } else {
            let mut seen_lps =
                FxHashSet::with_capacity_and_hasher(level_params.len(), Default::default());
            for &lp in level_params {
                if !seen_lps.insert(lp) {
                    return Err(KernelError::new(
                        "DUP_LEVEL_PARAM",
                        format!(
                            "duplicate level parameter {} in {}",
                            quot::name_to_string(arena, lp),
                            quot::name_to_string(arena, name)
                        ),
                    ));
                }
            }
        }
    }
    for &e in exprs {
        let Some(hot) = arena.expr_hot.get(e.0 as usize) else {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}) out of bounds in {}",
                    e.0,
                    quot::name_to_string(arena, name)
                ),
            ));
        };
        if hot.loose_bvar_range != 0
            && (hot.loose_bvar_range != u16::MAX || expr_has_loose_bvar_exact(arena, e))
        {
            return Err(KernelError::new(
                "LOOSE_BVAR",
                format!(
                    "expression in {} contains loose BVar (range={})",
                    quot::name_to_string(arena, name),
                    hot.loose_bvar_range
                ),
            ));
        }
        if (hot.flags & expr_flags::HAS_FVAR) != 0 {
            return Err(KernelError::new(
                "LOOSE_FVAR",
                format!(
                    "expression in {} contains free variable (FVar)",
                    quot::name_to_string(arena, name),
                ),
            ));
        }
        if (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0 {
            inductive::check_expr_level_params_closed(arena, e, level_params)?;
        }
    }
    Ok(())
}

fn infer_and_ensure_sort<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    ty: ExprId,
) -> Result<(), KernelError> {
    let sort_ty = infer::infer_type(env, tc, ty)?;
    let _ = infer::ensure_sort(env, tc, sort_ty)?;
    Ok(())
}

fn describe_whnf_head<'a>(env: &KernelEnv<'a>, tc: &mut TcState<'a>, e: ExprId) -> String {
    let w = whnf::whnf(env, tc, e).unwrap_or(e);
    let w = tc.pool.strip_mdata(w);
    let mut cur = w;
    let mut nargs = 0usize;
    while let Some(hot) = tc.pool.get_expr(cur) {
        if hot.tag == ExprTag::App {
            nargs += 1;
            cur = tc.pool.strip_mdata(ExprId(hot.a));
        } else {
            return match hot.tag {
                ExprTag::Const => format!(
                    "Const({}, args={nargs})",
                    quot::name_to_string(env.arena, NameId(hot.a))
                ),
                ExprTag::Sort => format!("Sort({:?}, args={nargs})", tc.pool.get_level(crate::types::LevelId(hot.a))),
                ExprTag::BVar => format!("BVar(#{}, args={nargs})", hot.a),
                ExprTag::FVar => format!("FVar({}, args={nargs})", hot.a),
                ExprTag::Proj => format!(
                    "Proj({}, #{}, args={nargs})",
                    quot::name_to_string(env.arena, NameId(hot.a)),
                    hot.b
                ),
                other @ ExprTag::App | other @ ExprTag::Lam | other @ ExprTag::ForallE | other @ ExprTag::LetE | other @ ExprTag::LitNat | other @ ExprTag::LitStr | other @ ExprTag::MData => format!("{other:?}(args={nargs})"),
            };
        }
    }
    format!("OOB({})", cur.0)
}

fn check_typed_value<'a>(
    env: &KernelEnv<'a>,
    tc: &mut TcState<'a>,
    name: NameId,
    ty: ExprId,
    val: ExprId,
    require_prop: bool,
) -> Result<(), KernelError> {
    if require_prop {
        if !infer::is_prop(env, tc, ty)? {
            return Err(KernelError::new(
                "NON_PROP_THEOREM",
                format!(
                    "theorem {} type is not a Prop (Sort 0)",
                    quot::name_to_string(env.arena, name)
                ),
            ));
        }
    } else {
        infer_and_ensure_sort(env, tc, ty)?;
    }
    let val_ty = infer::infer_type(env, tc, val)?;
    if !defeq::is_def_eq(env, tc, val_ty, ty)? {
        let lhs_head = describe_whnf_head(env, tc, val_ty);
        let rhs_head = describe_whnf_head(env, tc, ty);
        return Err(KernelError::new(
            "TYPE_MISMATCH",
            format!(
                "declaration {} value type ({lhs_head}) is not definitionally equal to declared type ({rhs_head})",
                quot::name_to_string(env.arena, name)
            ),
        ));
    }
    Ok(())
}

fn check_inductive_span<'a>(
    env: &mut KernelEnv<'a>,
    tc: &mut TcState<'a>,
    scratch: &mut InductiveScratch,
    span: InductiveBlockSpan,
) -> Result<(), KernelError> {
    let arena = env.arena;
    if !(span.types_start <= span.types_end
        && span.types_end == span.ctors_start
        && span.ctors_start <= span.ctors_end
        && span.ctors_end == span.recs_start
        && span.recs_start <= span.recs_end
        && (span.recs_end as usize) <= arena.decls.len())
    {
        return Err(KernelError::new(
            "INVALID_IND_BLOCK_SPAN",
            "malformed inductive block slice bounds",
        ));
    }

    if let Err((e, _)) = scan_inductive_span_safety(arena, span, CheckPolicy::StrictArena) {
        return Err(e);
    }

    populate_inductive_scratch(arena, span, scratch)?;

    let block_ref = scratch.as_block_ref();
    let mut summary = inductive::check_inductive_block(env, tc, &block_ref)?;
    let persisted = env.persist_level(&tc.pool.levels, summary.raw_result_level);
    for meta in &mut summary.ind_metas {
        meta.result_level = persisted;
    }

    // Special prerequisite for `Eq` (`quot::validate_eq_prereq`).
    if scratch.types.len() == 1
        && quot::name_matches_str_path(arena, scratch.types[0].name, &["Eq"])
    {
        if env.quot_state.eq_name.is_some() {
            return Err(KernelError::new("DUP_DECL", "duplicate Eq inductive"));
        }
        quot::validate_eq_prereq(arena, &scratch.types[0])?;
        env.quot_state.eq_name = Some(scratch.types[0].name);
    }

    // Register ONLY after all checks pass! Zero-clone move of verified metadata & views.
    for (idx, (meta, ext_view)) in summary
        .ind_metas
        .into_iter()
        .zip(summary.external_views)
        .enumerate()
    {
        let decl_id = DeclId(span.types_start + idx as u32);
        let ind_name = meta.name;
        env.registered.insert(ind_name, decl_id);
        env.ind_metas.insert(ind_name, meta);
        env.external_views.insert(ind_name, ext_view);
    }
    for (idx, ctor) in scratch.ctors.drain(..).enumerate() {
        let decl_id = DeclId(span.ctors_start + idx as u32);
        env.registered.insert(ctor.name, decl_id);
        env.ctors.insert(ctor.name, ctor);
    }
    for (idx, rec) in scratch.recs.drain(..).enumerate() {
        let decl_id = DeclId(span.recs_start + idx as u32);
        env.registered.insert(rec.name, decl_id);
        env.recs.insert(rec.name, rec);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BinderInfo, LevelId, LevelNode, RecursorRule, ReducibilityHints};

    #[test]
    fn unsafe_and_partial_defs_return_rejected_exit_1() {
        // Mirrors `bad/tutorial/140_falseFromUnsafe.ndjson` and `141_falseFromPartial.ndjson`
        for safety in [DefinitionSafety::Unsafe, DefinitionSafety::Partial] {
            let mut arena = GlobalArena::new();
            let bad_n = arena.intern_name_str(NameId::ANONYMOUS, "badDef");
            let prop = arena.intern_sort(LevelId::ZERO);
            arena.push_decl(Decl::Definition {
                name: bad_n,
                level_params: Box::new([]),
                ty: prop,
                val: prop,
                hints: ReducibilityHints::Opaque,
                safety,
                all: Box::new([bad_n]),
            });
            let outcome = check_arena(&arena);
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "DefinitionSafety::{safety:?} must be Rejected (exit 1), got {outcome:?}"
            );
        }
    }

    #[test]
    fn olean_library_typechecks_partial_definition_values() {
        let mut arena = GlobalArena::new();
        let false_n = arena.intern_name_str(NameId::ANONYMOUS, "False");
        let false_ty = arena.intern_const(false_n, &[]);
        let prop = arena.intern_sort(LevelId::ZERO);
        let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(one);
        arena.push_decl(Decl::Axiom {
            name: false_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let name = arena.intern_name_str(NameId::ANONYMOUS, "partialDef");
        let id = arena.push_decl(Decl::Definition {
            name,
            level_params: Box::new([]),
            ty: type0,
            val: prop,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Partial,
            all: Box::new([name]),
        });
        let partial_const = arena.intern_const(name, &[]);
        let config = CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        };
        assert!(matches!(
            check_arena_with_config(&arena, config).0,
            KernelOutcome::Accepted
        ));
        let parallel_env = ParallelEnv::new(&arena);
        let env = KernelEnv::new_parallel(&arena, &parallel_env, None, config.policy);
        let mut tc = TcState::new(&arena);
        assert_eq!(whnf::whnf(&env, &mut tc, partial_const).unwrap(), partial_const);
        assert!(!defeq::is_def_eq(&env, &mut tc, partial_const, prop).unwrap());

        let Decl::Definition { ty, .. } = &mut arena.decls[id.0 as usize] else {
            unreachable!();
        };
        *ty = false_ty;
        let outcome = check_arena_with_config(&arena, config).0;
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref err) if err.code == "TYPE_MISMATCH"),
            "{outcome:?}"
        );
    }

    #[test]
    fn compiler_partial_signatures_can_reference_other_implementations_without_leaking() {
        let mut arena = GlobalArena::new();
        let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(one);
        let a = arena.intern_name_str(NameId::ANONYMOUS, "compilerType");
        let b_parent = arena.intern_name_str(NameId::ANONYMOUS, "compilerValue");
        let b = arena.intern_name_str(b_parent, "_unsafe_rec");
        let a_ref = arena.intern_const(a, &[]);
        let b_ref = arena.intern_const(b, &[]);
        for (name, ty, val) in [(a, type0, a_ref), (b, a_ref, b_ref)] {
            arena.push_decl(Decl::Definition {
                name, level_params: Box::new([]), ty, val,
                hints: ReducibilityHints::Opaque, safety: DefinitionSafety::Partial,
                all: Box::new([name]),
            });
        }
        let mut parallel = ParallelEnv::new(&arena);
        // Both same-wave and verified-base references need temporary visibility.
        assert_eq!(check_compiler_partials_from(&arena, &mut parallel, 0, &[]).unwrap(), 2);
        assert_eq!(check_compiler_partials_from(&arena, &mut parallel, 1, &[(a, DeclId(0))]).unwrap(), 1);
        for name in [a, b] { assert!(parallel.get_first_decl(u32::MAX, name).is_none()); }
        let config = CheckConfig { policy: CheckPolicy::OleanLibrary, num_threads: 2, ..CheckConfig::default() };
        assert!(matches!(check_arena_with_config(&arena, config).0, KernelOutcome::Accepted));

        // A malformed compiler signature must still reject and restore visibility.
        if let Decl::Definition { ty, .. } = &mut arena.decls[1] { *ty = b_ref; }
        let mut parallel = ParallelEnv::new(&arena);
        assert!(check_compiler_partials_from(&arena, &mut parallel, 0, &[]).is_err());
        for name in [a, b] { assert!(parallel.get_first_decl(u32::MAX, name).is_none()); }
        if let Decl::Definition { ty, val, .. } = &mut arena.decls[1] { *ty = a_ref; *val = type0; }
        let mut parallel = ParallelEnv::new(&arena);
        assert!(check_compiler_partials_from(&arena, &mut parallel, 0, &[]).is_err());
        for name in [a, b] { assert!(parallel.get_first_decl(u32::MAX, name).is_none()); }

        // Logical declarations cannot use a compiler-only type or proof term.
        if let Decl::Definition { val, .. } = &mut arena.decls[1] { *val = b_ref; }
        let use_name = arena.intern_name_str(NameId::ANONYMOUS, "useCompilerType");
        arena.push_decl(Decl::Definition {
            name: use_name, level_params: Box::new([]), ty: type0, val: a_ref,
            hints: ReducibilityHints::Opaque, safety: DefinitionSafety::Safe,
            all: Box::new([use_name]),
        });
        assert!(matches!(check_arena_with_config(&arena, config).0,
            KernelOutcome::Rejected(err) if err.code == "UNKNOWN_CONST"));
    }

    #[test]
    fn olean_library_checks_compiler_recursion_outside_the_logical_environment() {
        let mut arena = GlobalArena::new();
        let false_n = arena.intern_name_str(NameId::ANONYMOUS, "False");
        let false_ty = arena.intern_const(false_n, &[]);
        let prop = arena.intern_sort(LevelId::ZERO);
        arena.push_decl(Decl::Axiom {
            name: false_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let loop_n = arena.intern_name_str(NameId::ANONYMOUS, "loop");
        let name = arena.intern_name_str(loop_n, "_unsafe_rec");
        let loop_const = arena.intern_const(name, &[]);
        let partial = |val| Decl::Definition {
            name,
            level_params: Box::new([]),
            ty: false_ty,
            val,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Partial,
            all: Box::new([name]),
        };
        let id = arena.push_decl(partial(prop));
        let config = CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        };
        assert!(matches!(
            check_arena_with_config(&arena, config).0,
            KernelOutcome::Rejected(err) if err.code == "TYPE_MISMATCH"
        ));
        arena.decls[id.0 as usize] = partial(loop_const);
        assert!(matches!(
            check_arena_with_config(&arena, config).0,
            KernelOutcome::Accepted
        ));

        let name = arena.intern_name_str(NameId::ANONYMOUS, "useLoop");
        arena.push_decl(Decl::Theorem {
            name,
            level_params: Box::new([]),
            ty: false_ty,
            val: loop_const,
            all: Box::new([name]),
        });
        assert!(matches!(
            check_arena_with_config(&arena, config).0,
            KernelOutcome::Rejected(err) if err.code == "UNKNOWN_CONST"
        ));
    }

    #[test]
    fn unsafe_axiom_and_unsafe_inductive_return_rejected_exit_1() {
        let mut arena = GlobalArena::new();
        let ax_n = arena.intern_name_str(NameId::ANONYMOUS, "badAx");
        let prop = arena.intern_sort(LevelId::ZERO);
        arena.push_decl(Decl::Axiom {
            name: ax_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: true,
        });
        assert!(matches!(check_arena(&arena), KernelOutcome::Rejected(_)));

        let mut arena2 = GlobalArena::new();
        let ind_n = arena2.intern_name_str(NameId::ANONYMOUS, "BadInd");
        let prop2 = arena2.intern_sort(LevelId::ZERO);
        arena2.push_inductive_block(
            vec![InductiveInfo {
                name: ind_n,
                level_params: Box::new([]),
                ty: prop2,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ind_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: true,
                is_reflexive: false,
            }],
            vec![],
            vec![],
        );
        assert!(matches!(check_arena(&arena2), KernelOutcome::Rejected(_)));
    }

    #[test]
    fn decline_axioms_return_declined_exit_2() {
        for ax_path in [
            &["Lean", "trustCompiler"][..],
            &["Lean", "ofReduceBool"][..],
            &["Lean", "ofReduceNat"][..],
        ] {
            let mut arena = GlobalArena::new();
            let mut cur = NameId::ANONYMOUS;
            for &seg in ax_path {
                cur = arena.intern_name_str(cur, seg);
            }
            let prop = arena.intern_sort(LevelId::ZERO);
            arena.push_decl(Decl::Axiom {
                name: cur,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            let outcome = check_arena(&arena);
            assert!(
                matches!(outcome, KernelOutcome::Declined(_)),
                "compiler axiom {ax_path:?} must be Declined (exit 2), got {outcome:?}"
            );
        }
    }

    #[test]
    fn common_header_rejects_dup_level_params_loose_bvar_and_undeclared_level() {
        // 1. Duplicate level param (`019_tut06_bad01`)
        let mut arena = GlobalArena::new();
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let prop = arena.intern_sort(LevelId::ZERO);
        arena.push_decl(Decl::Definition {
            name: f,
            level_params: Box::new([u, u]),
            ty: prop,
            val: prop,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([f]),
        });
        assert!(matches!(check_arena(&arena), KernelOutcome::Rejected(_)));

        // 2. Loose BVar in value (`bugs/loose-bvar-value`)
        let mut arena2 = GlobalArena::new();
        let f2 = arena2.intern_name_str(NameId::ANONYMOUS, "f2");
        let prop2 = arena2.intern_sort(LevelId::ZERO);
        let b0 = arena2.intern_bvar(0);
        arena2.push_decl(Decl::Definition {
            name: f2,
            level_params: Box::new([]),
            ty: prop2,
            val: b0,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([f2]),
        });
        assert!(matches!(check_arena(&arena2), KernelOutcome::Rejected(_)));

        // 3. Undeclared universe param
        let mut arena3 = GlobalArena::new();
        let u3 = arena3.intern_name_str(NameId::ANONYMOUS, "u");
        let lu3 = arena3.intern_level(LevelNode::Param(u3));
        let sort_u3 = arena3.intern_sort(lu3);
        let f3 = arena3.intern_name_str(NameId::ANONYMOUS, "f3");
        arena3.push_decl(Decl::Axiom {
            name: f3,
            level_params: Box::new([]),
            ty: sort_u3,
            is_unsafe: false,
        });
        assert!(matches!(check_arena(&arena3), KernelOutcome::Rejected(_)));
    }

    #[test]
    fn ndjson_empty_and_parse_errors_rejected() {
        assert!(matches!(
            check_ndjson_bytes(b""),
            KernelOutcome::Rejected(_)
        ));
        assert!(matches!(
            check_ndjson_bytes(b"{not valid json}\n"),
            KernelOutcome::Rejected(_)
        ));
    }

    #[test]
    fn poisoned_out_param_and_opt_param_cannot_forge_recursor_or_prove_false() {
        use crate::types::{BinderInfo, InductiveInfo, RecursorInfo, RecursorRule};

        // 1. Poisoned `outParam.{u} (α : Sort u) : Sort u := ∀ (p : Prop), p → p`
        //    Then `inductive Evil : Prop | mk : outParam.{0} False → Evil`
        //    claiming `Evil.rec : (motive : Evil → Prop) → (∀ (a : False), motive (Evil.mk a)) → ∀ (t : Evil), motive t`.
        let mut arena = GlobalArena::new();
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u));
        let sort_u = arena.intern_sort(lu);
        let sort0 = arena.intern_sort(LevelId::ZERO);

        let false_n = arena.intern_name_str(NameId::ANONYMOUS, "False");
        let false_rec_n = arena.intern_name_str(false_n, "rec");
        let false_c = arena.intern_const(false_n, &[]);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);

        // Minimal `False`
        let false_rec_ty = {
            let mot_dom = arena.intern_forall(NameId::ANONYMOUS, false_c, sort_u, BinderInfo::Default);
            let ret = arena.intern_app(b1, b0);
            let t_pi = arena.intern_forall(NameId::ANONYMOUS, false_c, ret, BinderInfo::Default);
            arena.intern_forall(NameId::ANONYMOUS, mot_dom, t_pi, BinderInfo::Default)
        };
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: false_n,
                level_params: Box::new([]),
                ty: sort0,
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
                level_params: Box::new([u]),
                ty: false_rec_ty,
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

        // `def outParam.{u} (α : Sort u) : Sort u := ∀ (p : Prop), p → p`
        let out_n = arena.intern_name_str(NameId::ANONYMOUS, "outParam");
        let out_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u, sort_u, BinderInfo::Default);
        let id_prop = {
            let p_arrow_p = arena.intern_forall(NameId::ANONYMOUS, b0, b1, BinderInfo::Default);
            let all_p = arena.intern_forall(NameId::ANONYMOUS, sort0, p_arrow_p, BinderInfo::Default);
            arena.intern_lam(NameId::ANONYMOUS, sort_u, all_p, BinderInfo::Default)
        };
        arena.push_decl(Decl::Definition {
            name: out_n,
            level_params: Box::new([u]),
            ty: out_ty,
            val: id_prop,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([out_n]),
        });

        // `Evil : Prop | mk : outParam.{0} False → Evil` with forged `Evil.rec` expecting `False → ...`
        let evil_n = arena.intern_name_str(NameId::ANONYMOUS, "Evil");
        let evil_mk = arena.intern_name_str(evil_n, "mk");
        let evil_rec = arena.intern_name_str(evil_n, "rec");
        let evil_c = arena.intern_const(evil_n, &[]);
        let evil_mk_c = arena.intern_const(evil_mk, &[]);
        let out_0_c = arena.intern_const(out_n, &[LevelId::ZERO]);
        let out_false = arena.intern_app(out_0_c, false_c);
        let evil_mk_ty = arena.intern_forall(NameId::ANONYMOUS, out_false, evil_c, BinderInfo::Default);

        // Forged `Evil.rec.{u} : ∀ (motive : Evil → Sort u), (∀ (a : False), motive (Evil.mk a)) → ∀ (t : Evil), motive t`
        let forged_rec_ty = {
            let mot_dom = arena.intern_forall(NameId::ANONYMOUS, evil_c, sort_u, BinderInfo::Default);
            let mk_b0 = arena.intern_app(evil_mk_c, b0);
            let mot_mk = arena.intern_app(b1, mk_b0);
            let forged_minor = arena.intern_forall(NameId::ANONYMOUS, false_c, mot_mk, BinderInfo::Default);
            let t_ret = arena.intern_app(b2, b0);
            let t_pi = arena.intern_forall(NameId::ANONYMOUS, evil_c, t_ret, BinderInfo::Default);
            let s_pi = arena.intern_forall(NameId::ANONYMOUS, forged_minor, t_pi, BinderInfo::Default);
            arena.intern_forall(NameId::ANONYMOUS, mot_dom, s_pi, BinderInfo::Default)
        };
        let forged_rhs = {
            let mot_dom = arena.intern_forall(NameId::ANONYMOUS, evil_c, sort_u, BinderInfo::Default);
            let mk_b0 = arena.intern_app(evil_mk_c, b0);
            let mot_mk = arena.intern_app(b1, mk_b0);
            let forged_minor = arena.intern_forall(NameId::ANONYMOUS, false_c, mot_mk, BinderInfo::Default);
            let body = arena.intern_app(b1, b0);
            let l_a = arena.intern_lam(NameId::ANONYMOUS, false_c, body, BinderInfo::Default);
            let l_min = arena.intern_lam(NameId::ANONYMOUS, forged_minor, l_a, BinderInfo::Default);
            arena.intern_lam(NameId::ANONYMOUS, mot_dom, l_min, BinderInfo::Default)
        };
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: evil_n,
                level_params: Box::new([]),
                ty: sort0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([evil_n]),
                ctors: Box::new([evil_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: evil_mk,
                level_params: Box::new([]),
                ty: evil_mk_ty,
                indep_ind: evil_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: evil_rec,
                level_params: Box::new([u]),
                ty: forged_rec_ty,
                all: Box::new([evil_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: evil_mk,
                    nfields: 1,
                    rhs: forged_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let outcome = check_arena(&arena);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(_)),
            "poisoned outParam must NOT strip `outParam False` into `False`, got {outcome:?}"
        );

        // 2. Poisoned `optParam.{u} (α : Sort u) (_ : α) : Sort u := ∀ (p : Prop), p → p`
        let mut arena2 = GlobalArena::new();
        let u2 = arena2.intern_name_str(NameId::ANONYMOUS, "u");
        let lu2 = arena2.intern_level(LevelNode::Param(u2));
        let sort_u2 = arena2.intern_sort(lu2);
        let sort0_2 = arena2.intern_sort(LevelId::ZERO);
        let b0_2 = arena2.intern_bvar(0);
        let b1_2 = arena2.intern_bvar(1);

        let false_n2 = arena2.intern_name_str(NameId::ANONYMOUS, "False");
        let false_rec_n2 = arena2.intern_name_str(false_n2, "rec");
        let false_c2 = arena2.intern_const(false_n2, &[]);
        let false_rec_ty2 = {
            let mot_dom = arena2.intern_forall(NameId::ANONYMOUS, false_c2, sort_u2, BinderInfo::Default);
            let ret = arena2.intern_app(b1_2, b0_2);
            let t_pi = arena2.intern_forall(NameId::ANONYMOUS, false_c2, ret, BinderInfo::Default);
            arena2.intern_forall(NameId::ANONYMOUS, mot_dom, t_pi, BinderInfo::Default)
        };
        arena2.push_inductive_block(
            vec![InductiveInfo {
                name: false_n2,
                level_params: Box::new([]),
                ty: sort0_2,
                num_params: 0,
                num_indices: 0,
                all: Box::new([false_n2]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: false_rec_n2,
                level_params: Box::new([u2]),
                ty: false_rec_ty2,
                all: Box::new([false_n2]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );

        let opt_n = arena2.intern_name_str(NameId::ANONYMOUS, "optParam");
        let opt_ty = {
            let d1 = arena2.intern_forall(NameId::ANONYMOUS, b0_2, sort_u2, BinderInfo::Default);
            arena2.intern_forall(NameId::ANONYMOUS, sort_u2, d1, BinderInfo::Default)
        };
        let opt_bad_val = {
            let p_arrow_p = arena2.intern_forall(NameId::ANONYMOUS, b0_2, b1_2, BinderInfo::Default);
            let all_p = arena2.intern_forall(NameId::ANONYMOUS, sort0_2, p_arrow_p, BinderInfo::Default);
            let l1 = arena2.intern_lam(NameId::ANONYMOUS, b0_2, all_p, BinderInfo::Default);
            arena2.intern_lam(NameId::ANONYMOUS, sort_u2, l1, BinderInfo::Default)
        };
        arena2.push_decl(Decl::Definition {
            name: opt_n,
            level_params: Box::new([u2]),
            ty: opt_ty,
            val: opt_bad_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([opt_n]),
        });

        let true_n2 = arena2.intern_name_str(NameId::ANONYMOUS, "True");
        let true_intro2 = arena2.intern_name_str(true_n2, "intro");
        let true_rec2 = arena2.intern_name_str(true_n2, "rec");
        let true_c2 = arena2.intern_const(true_n2, &[]);
        let true_intro_c2 = arena2.intern_const(true_intro2, &[]);
        let true_rec_ty2 = {
            let mot_dom = arena2.intern_forall(NameId::ANONYMOUS, true_c2, sort_u2, BinderInfo::Default);
            let m_intro = arena2.intern_app(b0_2, true_intro_c2);
            let ret = arena2.intern_app(b1_2, b0_2);
            let t_pi = arena2.intern_forall(NameId::ANONYMOUS, true_c2, ret, BinderInfo::Default);
            let s_pi = arena2.intern_forall(NameId::ANONYMOUS, m_intro, t_pi, BinderInfo::Default);
            arena2.intern_forall(NameId::ANONYMOUS, mot_dom, s_pi, BinderInfo::Default)
        };
        let true_rhs2 = {
            let mot_dom = arena2.intern_forall(NameId::ANONYMOUS, true_c2, sort_u2, BinderInfo::Default);
            let m_intro = arena2.intern_app(b0_2, true_intro_c2);
            let l_m = arena2.intern_lam(NameId::ANONYMOUS, m_intro, b0_2, BinderInfo::Default);
            arena2.intern_lam(NameId::ANONYMOUS, mot_dom, l_m, BinderInfo::Default)
        };
        arena2.push_inductive_block(
            vec![InductiveInfo {
                name: true_n2,
                level_params: Box::new([]),
                ty: sort0_2,
                num_params: 0,
                num_indices: 0,
                all: Box::new([true_n2]),
                ctors: Box::new([true_intro2]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: true_intro2,
                level_params: Box::new([]),
                ty: true_c2,
                indep_ind: true_n2,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: true_rec2,
                level_params: Box::new([u2]),
                ty: true_rec_ty2,
                all: Box::new([true_n2]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: true_intro2,
                    nfields: 0,
                    rhs: true_rhs2,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let opt_false = {
            let t = arena2.intern_const(opt_n, &[LevelId::ZERO]);
            let t = arena2.intern_app(t, true_c2);
            arena2.intern_app(t, true_intro_c2)
        };
        let evil2_n = arena2.intern_name_str(NameId::ANONYMOUS, "EvilOpt");
        let evil2_mk = arena2.intern_name_str(evil2_n, "mk");
        let evil2_rec = arena2.intern_name_str(evil2_n, "rec");
        let evil2_c = arena2.intern_const(evil2_n, &[]);
        let evil2_mk_c = arena2.intern_const(evil2_mk, &[]);
        let evil2_mk_ty = arena2.intern_forall(NameId::ANONYMOUS, opt_false, evil2_c, BinderInfo::Default);
        let b2_2 = arena2.intern_bvar(2);
        let forged_rec_ty2 = {
            let mot_dom = arena2.intern_forall(NameId::ANONYMOUS, evil2_c, sort_u2, BinderInfo::Default);
            let mk_b0 = arena2.intern_app(evil2_mk_c, b0_2);
            let mot_mk = arena2.intern_app(b1_2, mk_b0);
            let forged_minor = arena2.intern_forall(NameId::ANONYMOUS, true_c2, mot_mk, BinderInfo::Default);
            let t_ret = arena2.intern_app(b2_2, b0_2);
            let t_pi = arena2.intern_forall(NameId::ANONYMOUS, evil2_c, t_ret, BinderInfo::Default);
            let s_pi = arena2.intern_forall(NameId::ANONYMOUS, forged_minor, t_pi, BinderInfo::Default);
            arena2.intern_forall(NameId::ANONYMOUS, mot_dom, s_pi, BinderInfo::Default)
        };
        let forged_rhs2 = {
            let mot_dom = arena2.intern_forall(NameId::ANONYMOUS, evil2_c, sort_u2, BinderInfo::Default);
            let mk_b0 = arena2.intern_app(evil2_mk_c, b0_2);
            let mot_mk = arena2.intern_app(b1_2, mk_b0);
            let forged_minor = arena2.intern_forall(NameId::ANONYMOUS, true_c2, mot_mk, BinderInfo::Default);
            let body = arena2.intern_app(b1_2, b0_2);
            let l_a = arena2.intern_lam(NameId::ANONYMOUS, true_c2, body, BinderInfo::Default);
            let l_min = arena2.intern_lam(NameId::ANONYMOUS, forged_minor, l_a, BinderInfo::Default);
            arena2.intern_lam(NameId::ANONYMOUS, mot_dom, l_min, BinderInfo::Default)
        };
        arena2.push_inductive_block(
            vec![InductiveInfo {
                name: evil2_n,
                level_params: Box::new([]),
                ty: sort0_2,
                num_params: 0,
                num_indices: 0,
                all: Box::new([evil2_n]),
                ctors: Box::new([evil2_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: evil2_mk,
                level_params: Box::new([]),
                ty: evil2_mk_ty,
                indep_ind: evil2_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: evil2_rec,
                level_params: Box::new([u2]),
                ty: forged_rec_ty2,
                all: Box::new([evil2_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: evil2_mk,
                    nfields: 1,
                    rhs: forged_rhs2,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let outcome2 = check_arena(&arena2);
        assert!(
            matches!(outcome2, KernelOutcome::Rejected(_)),
            "poisoned optParam must NOT strip `optParam True True.intro` into `True`, got {outcome2:?}"
        );

        // 3. Genuine `def outParam.{u} (α : Sort u) : Sort u := α` MUST still verify & accept!
        let mut arena3 = GlobalArena::new();
        let u3 = arena3.intern_name_str(NameId::ANONYMOUS, "u");
        let lu3 = arena3.intern_level(LevelNode::Param(u3));
        let sort_u3 = arena3.intern_sort(lu3);
        let sort0_3 = arena3.intern_sort(LevelId::ZERO);
        let b0_3 = arena3.intern_bvar(0);
        let b1_3 = arena3.intern_bvar(1);
        let b2_3 = arena3.intern_bvar(2);

        let false_n3 = arena3.intern_name_str(NameId::ANONYMOUS, "False");
        let false_rec_n3 = arena3.intern_name_str(false_n3, "rec");
        let false_c3 = arena3.intern_const(false_n3, &[]);
        let false_rec_ty3 = {
            let mot_dom = arena3.intern_forall(NameId::ANONYMOUS, false_c3, sort_u3, BinderInfo::Default);
            let ret = arena3.intern_app(b1_3, b0_3);
            let t_pi = arena3.intern_forall(NameId::ANONYMOUS, false_c3, ret, BinderInfo::Default);
            arena3.intern_forall(NameId::ANONYMOUS, mot_dom, t_pi, BinderInfo::Default)
        };
        arena3.push_inductive_block(
            vec![InductiveInfo {
                name: false_n3,
                level_params: Box::new([]),
                ty: sort0_3,
                num_params: 0,
                num_indices: 0,
                all: Box::new([false_n3]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: false_rec_n3,
                level_params: Box::new([u3]),
                ty: false_rec_ty3,
                all: Box::new([false_n3]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );

        let out_n3 = arena3.intern_name_str(NameId::ANONYMOUS, "outParam");
        let out_ty3 = arena3.intern_forall(NameId::ANONYMOUS, sort_u3, sort_u3, BinderInfo::Default);
        let out_val3 = arena3.intern_lam(NameId::ANONYMOUS, sort_u3, b0_3, BinderInfo::Default);
        arena3.push_decl(Decl::Definition {
            name: out_n3,
            level_params: Box::new([u3]),
            ty: out_ty3,
            val: out_val3,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([out_n3]),
        });

        let good_n3 = arena3.intern_name_str(NameId::ANONYMOUS, "Good");
        let good_mk3 = arena3.intern_name_str(good_n3, "mk");
        let good_rec3 = arena3.intern_name_str(good_n3, "rec");
        let good_c3 = arena3.intern_const(good_n3, &[]);
        let good_mk_c3 = arena3.intern_const(good_mk3, &[]);
        let out_0_c3 = arena3.intern_const(out_n3, &[LevelId::ZERO]);
        let out_false3 = arena3.intern_app(out_0_c3, false_c3);
        let good_mk_ty3 = arena3.intern_forall(NameId::ANONYMOUS, out_false3, good_c3, BinderInfo::Default);
        let good_rec_ty3 = {
            let mot_dom = arena3.intern_forall(NameId::ANONYMOUS, good_c3, sort_u3, BinderInfo::Default);
            let mk_b0 = arena3.intern_app(good_mk_c3, b0_3);
            let mot_mk = arena3.intern_app(b1_3, mk_b0);
            let minor = arena3.intern_forall(NameId::ANONYMOUS, false_c3, mot_mk, BinderInfo::Default);
            let t_ret = arena3.intern_app(b2_3, b0_3);
            let t_pi = arena3.intern_forall(NameId::ANONYMOUS, good_c3, t_ret, BinderInfo::Default);
            let s_pi = arena3.intern_forall(NameId::ANONYMOUS, minor, t_pi, BinderInfo::Default);
            arena3.intern_forall(NameId::ANONYMOUS, mot_dom, s_pi, BinderInfo::Default)
        };
        let good_rhs3 = {
            let mot_dom = arena3.intern_forall(NameId::ANONYMOUS, good_c3, sort_u3, BinderInfo::Default);
            let mk_b0 = arena3.intern_app(good_mk_c3, b0_3);
            let mot_mk = arena3.intern_app(b1_3, mk_b0);
            let minor = arena3.intern_forall(NameId::ANONYMOUS, false_c3, mot_mk, BinderInfo::Default);
            let body = arena3.intern_app(b1_3, b0_3);
            let l_a = arena3.intern_lam(NameId::ANONYMOUS, false_c3, body, BinderInfo::Default);
            let l_min = arena3.intern_lam(NameId::ANONYMOUS, minor, l_a, BinderInfo::Default);
            arena3.intern_lam(NameId::ANONYMOUS, mot_dom, l_min, BinderInfo::Default)
        };
        arena3.push_inductive_block(
            vec![InductiveInfo {
                name: good_n3,
                level_params: Box::new([]),
                ty: sort0_3,
                num_params: 0,
                num_indices: 0,
                all: Box::new([good_n3]),
                ctors: Box::new([good_mk3]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: good_mk3,
                level_params: Box::new([]),
                ty: good_mk_ty3,
                indep_ind: good_n3,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: good_rec3,
                level_params: Box::new([u3]),
                ty: good_rec_ty3,
                all: Box::new([good_n3]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: good_mk3,
                    nfields: 1,
                    rhs: good_rhs3,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let outcome3 = check_arena(&arena3);
        assert!(
            matches!(outcome3, KernelOutcome::Accepted),
            "genuine identity outParam must be verified & stripped in recursor synthesis, got {outcome3:?}"
        );
    }

    struct TestArenaBuilder {
        arena: GlobalArena,
    }

    impl TestArenaBuilder {
        fn new() -> Self {
            Self {
                arena: GlobalArena::new(),
            }
        }

        fn name(&mut self, path: &[&str]) -> NameId {
            path.iter().fold(NameId::ANONYMOUS, |p, seg| {
                self.arena.intern_name_str(p, seg)
            })
        }

        fn l_param(&mut self, n: NameId) -> LevelId {
            self.arena.intern_level(LevelNode::Param(n))
        }

        fn l_succ(&mut self, l: LevelId) -> LevelId {
            self.arena.intern_level(LevelNode::Succ(l))
        }

        fn sort(&mut self, l: LevelId) -> ExprId {
            self.arena.intern_sort(l)
        }

        fn prop(&mut self) -> ExprId {
            self.sort(LevelId::ZERO)
        }

        fn type0(&mut self) -> ExprId {
            let l1 = self.l_succ(LevelId::ZERO);
            self.sort(l1)
        }

        fn bvar(&mut self, idx: u32) -> ExprId {
            self.arena.intern_bvar(idx)
        }

        fn cnst(&mut self, n: NameId, ls: &[LevelId]) -> ExprId {
            self.arena.intern_const(n, ls)
        }

        fn app(&mut self, f: ExprId, args: &[ExprId]) -> ExprId {
            args.iter()
                .fold(f, |cur, &arg| self.arena.intern_app(cur, arg))
        }

        fn pi(&mut self, doms: &[ExprId], body: ExprId) -> ExprId {
            doms.iter().rev().fold(body, |cur, &d| {
                self.arena
                    .intern_forall(NameId::ANONYMOUS, d, cur, BinderInfo::Default)
            })
        }

        fn lam(&mut self, doms: &[ExprId], body: ExprId) -> ExprId {
            doms.iter().rev().fold(body, |cur, &d| {
                self.arena
                    .intern_lam(NameId::ANONYMOUS, d, cur, BinderInfo::Default)
            })
        }

        fn add_eq(&mut self) -> (NameId, NameId) {
            let eq_n = self.name(&["Eq"]);
            let refl_n = self.name(&["Eq", "refl"]);
            let rec_n = self.name(&["Eq", "rec"]);
            let u = self.name(&["u"]);
            let u1 = self.name(&["u_1"]);
            let lu = self.l_param(u);
            let lu1 = self.l_param(u1);
            let sort_u = self.sort(lu);
            let sort_u1 = self.sort(lu1);
            let prop = self.prop();
            let b0 = self.bvar(0);
            let b1 = self.bvar(1);
            let b2 = self.bvar(2);
            let b3 = self.bvar(3);
            let b4 = self.bvar(4);

            let eq_u = self.cnst(eq_n, &[lu]);
            let refl_u = self.cnst(refl_n, &[lu]);
            let eq_ty = self.pi(&[sort_u, b0, b1], prop);
            let refl_ret = self.app(eq_u, &[b1, b0, b0]);
            let refl_ty = self.pi(&[sort_u, b0], refl_ret);

            let eq_in_mot = self.app(eq_u, &[b2, b1, b0]);
            let mot_ty = self.pi(&[b1, eq_in_mot], sort_u1);
            let refl_in_minor = self.app(refl_u, &[b2, b1]);
            let minor_ty = self.app(b0, &[b1, refl_in_minor]);
            let eq_major = self.app(eq_u, &[b4, b3, b0]);
            let rec_ret = self.app(b3, &[b1, b0]);
            let rec_ty = self.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], rec_ret);
            let rhs = self.lam(&[sort_u, b0, mot_ty, minor_ty], b0);

            self.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: eq_n,
                    level_params: Box::new([u]),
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
                    level_params: Box::new([u]),
                    ty: refl_ty,
                    indep_ind: eq_n,
                    cidx: 0,
                    num_params: 2,
                    num_fields: 0,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: rec_n,
                    level_params: Box::new([u1, u]),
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

        fn add_bool(&mut self) -> (NameId, NameId, NameId, NameId) {
            let bool_n = self.name(&["Bool"]);
            let false_n = self.name(&["Bool", "false"]);
            let true_n = self.name(&["Bool", "true"]);
            let rec_n = self.name(&["Bool", "rec"]);
            let u = self.name(&["u"]);
            let lu = self.l_param(u);
            let sort_u = self.sort(lu);
            let type0 = self.type0();
            let bc = self.cnst(bool_n, &[]);
            let fc = self.cnst(false_n, &[]);
            let tc = self.cnst(true_n, &[]);
            let b0 = self.bvar(0);
            let b1 = self.bvar(1);
            let b3 = self.bvar(3);

            let mot = self.pi(&[bc], sort_u);
            let m_false = self.app(b0, &[fc]);
            let m_true = self.app(b1, &[tc]);
            let ret = self.app(b3, &[b0]);
            let rec_ty = self.pi(&[mot, m_false, m_true, bc], ret);
            let rhs_false = self.lam(&[mot, m_false, m_true], b1);
            let rhs_true = self.lam(&[mot, m_false, m_true], b0);

            self.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: bool_n,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([bool_n]),
                    ctors: Box::new([false_n, true_n]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![
                    ConstructorInfo {
                        name: false_n,
                        level_params: Box::new([]),
                        ty: bc,
                        indep_ind: bool_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                        is_unsafe: false,
                    },
                    ConstructorInfo {
                        name: true_n,
                        level_params: Box::new([]),
                        ty: bc,
                        indep_ind: bool_n,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 0,
                        is_unsafe: false,
                    },
                ],
                vec![RecursorInfo {
                    name: rec_n,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([bool_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: Box::new([
                        RecursorRule {
                            ctor: false_n,
                            nfields: 0,
                            rhs: rhs_false,
                        },
                        RecursorRule {
                            ctor: true_n,
                            nfields: 0,
                            rhs: rhs_true,
                        },
                    ]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            (bool_n, false_n, true_n, rec_n)
        }
    }

    fn build_reducible_bool_arena(
        branches: usize,
        bad_theorem: bool,
    ) -> (GlobalArena, NameId, ExprId, ExprId, ExprId, ExprId) {
        let mut b = TestArenaBuilder::new();
        let (eq_n, refl_n) = b.add_eq();
        let (bool_n, false_n, true_n, bool_rec_n) = b.add_bool();

        let l1 = b.l_succ(LevelId::ZERO);
        let bool_c = b.cnst(bool_n, &[]);
        let false_c = b.cnst(false_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(refl_n, &[l1]);
        let rec1 = b.cnst(bool_rec_n, &[l1]);

        let mot = b.lam(&[bool_c], bool_c);
        let not_n = b.name(&["bnot"]);
        let b0 = b.bvar(0);
        let not_body = b.app(rec1, &[mot, true_c, false_c, b0]);
        let not_ty = b.pi(&[bool_c], bool_c);
        let not_val = b.lam(&[bool_c], not_body);
        b.arena.push_decl(Decl::Definition {
            name: not_n,
            level_params: Box::new([]),
            ty: not_ty,
            val: not_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([not_n]),
        });
        let not_c = b.cnst(not_n, &[]);
        let not_true = b.app(not_c, &[true_c]);
        let not_not_true = b.app(not_c, &[not_true]);

        // Deep chain for one intentionally heavier theorem in profiling tests.
        let mut deep_not_true = true_c;
        for _ in 0..8 {
            deep_not_true = b.app(not_c, &[deep_not_true]);
        }

        for i in 0..branches {
            let thm_n = b.name(&[&format!("thm_{i}")]);
            let (lhs, rhs) = if i + 1 == branches {
                (deep_not_true, true_c)
            } else if i % 2 == 0 {
                (not_true, false_c)
            } else {
                (not_not_true, true_c)
            };
            let thm_ty = b.app(eq1, &[bool_c, lhs, rhs]);
            let thm_val = b.app(refl1, &[bool_c, rhs]);
            b.arena.push_decl(Decl::Theorem {
                name: thm_n,
                level_params: Box::new([]),
                ty: thm_ty,
                val: thm_val,
                all: Box::new([thm_n]),
            });
        }

        if bad_theorem {
            let bad_n = b.name(&["bad_not_eq"]);
            let bad_ty = b.app(eq1, &[bool_c, not_true, true_c]);
            let bad_val = b.app(refl1, &[bool_c, true_c]);
            b.arena.push_decl(Decl::Theorem {
                name: bad_n,
                level_params: Box::new([]),
                ty: bad_ty,
                val: bad_val,
                all: Box::new([bad_n]),
            });
        }

        (b.arena, bool_n, eq1, refl1, bool_c, true_c)
    }

    #[test]
    fn sequential_session_cache_stats_and_zero_disable_equivalence() {
        let (arena, _, _, _, _, _) = build_reducible_bool_arena(12, false);

        let (out_cached, stats_cached) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
            },
        );
        assert!(matches!(out_cached, KernelOutcome::Accepted));
        assert_eq!(stats_cached.total_decls, arena.decls.len());
        assert_eq!(stats_cached.safe_checked, arena.decls.len());
        assert_eq!(stats_cached.inductive_blocks, 2);
        assert_eq!(stats_cached.dag_nodes, 0);
        assert!(
            stats_cached.cache_stats.inserts > 0,
            "sequential path must populate MonotonicSessionCache when cache_shard_limit > 0"
        );
        assert!(
            stats_cached.cache_stats.hits > 0,
            "repeated closed terms across sequential decls must hit MonotonicSessionCache, got {:?}",
            stats_cached.cache_stats
        );
        assert!(stats_cached.cache_stats.misses > 0);

        let (out_disabled, stats_disabled) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 0,
            },
        );
        assert!(matches!(out_disabled, KernelOutcome::Accepted));
        assert_eq!(stats_disabled.total_decls, stats_cached.total_decls);
        assert_eq!(stats_disabled.safe_checked, stats_cached.safe_checked);
        assert_eq!(
            stats_disabled.inductive_blocks,
            stats_cached.inductive_blocks
        );
        assert_eq!(stats_disabled.cache_stats, CacheStats::default());

        // Tight shard limit exercises eviction counting without hurting soundness.
        let (out_small, stats_small) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 1,
            },
        );
        assert!(matches!(out_small, KernelOutcome::Accepted));
        assert!(stats_small.cache_stats.inserts > 0);
        let _ = stats_small.cache_stats.evictions;

        // Invalid theorem must still be Rejected with populated cache stats on sequential path.
        let (bad_arena, _, _, _, _, _) = build_reducible_bool_arena(6, true);
        for limit in [0usize, 4096] {
            let (out_bad, stats_bad) = check_arena_with_config(
                &bad_arena,
                CheckConfig {
                    num_threads: 1,
                    policy: CheckPolicy::StrictArena,
                    cache_shard_limit: limit,
                },
            );
            assert!(
                matches!(out_bad, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                "sequential mode with cache_shard_limit={limit} must reject bad theorem, got {out_bad:?}"
            );
            if limit > 0 {
                assert!(stats_bad.cache_stats.inserts > 0);
            } else {
                assert_eq!(stats_bad.cache_stats, CacheStats::default());
            }
        }
    }

    #[test]
    fn parallel_worker_tc_state_correctness_and_cancellation_safety() {
        let (mut arena, _, eq1, refl1, bool_c, true_c) = build_reducible_bool_arena(24, false);
        // Add an extra independent inductive block and dependent theorems to exercise worker-local InductiveScratch.
        let unit_n = arena.intern_name_str(NameId::ANONYMOUS, "MyUnit");
        let unit_mk = arena.intern_name_str(unit_n, "mk");
        let unit_rec = arena.intern_name_str(unit_n, "rec");
        let u_n = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u_n));
        let sort_u = arena.intern_sort(lu);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let unit_c = arena.intern_const(unit_n, &[]);
        let unit_mk_c = arena.intern_const(unit_mk, &[]);
        let b0 = arena.intern_bvar(0);
        let b2 = arena.intern_bvar(2);
        let mot = arena.intern_forall(NameId::ANONYMOUS, unit_c, sort_u, BinderInfo::Default);
        let minor = arena.intern_app(b0, unit_mk_c);
        let ret = arena.intern_app(b2, b0);
        let t_pi = arena.intern_forall(NameId::ANONYMOUS, unit_c, ret, BinderInfo::Default);
        let s_pi = arena.intern_forall(NameId::ANONYMOUS, minor, t_pi, BinderInfo::Default);
        let rec_ty = arena.intern_forall(NameId::ANONYMOUS, mot, s_pi, BinderInfo::Default);
        let rhs_inner = arena.intern_lam(NameId::ANONYMOUS, minor, b0, BinderInfo::Default);
        let rhs = arena.intern_lam(NameId::ANONYMOUS, mot, rhs_inner, BinderInfo::Default);
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: unit_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([unit_n]),
                ctors: Box::new([unit_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: unit_mk,
                level_params: Box::new([]),
                ty: unit_c,
                indep_ind: unit_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: unit_rec,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([unit_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: unit_mk,
                    nfields: 0,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let eq_unit_ty = {
            let t = arena.intern_app(eq1, unit_c);
            let t = arena.intern_app(t, unit_mk_c);
            arena.intern_app(t, unit_mk_c)
        };
        let eq_unit_val = {
            let t = arena.intern_app(refl1, unit_c);
            arena.intern_app(t, unit_mk_c)
        };
        let unit_thm = arena.intern_name_str(NameId::ANONYMOUS, "unit_refl_thm");
        arena.push_decl(Decl::Theorem {
            name: unit_thm,
            level_params: Box::new([]),
            ty: eq_unit_ty,
            val: eq_unit_val,
            all: Box::new([unit_thm]),
        });

        // Also add an unsafe axiom + partial def to verify OleanLibrary policy across 1T and 4T.
        let olean_arena = {
            let mut b = TestArenaBuilder::new();
            let (eq_n2, refl_n2) = b.add_eq();
            let (bool_n2, false_n2, true_n2, _) = b.add_bool();
            let l1_2 = b.l_succ(LevelId::ZERO);
            let bool_c2 = b.cnst(bool_n2, &[]);
            let false_c2 = b.cnst(false_n2, &[]);
            let true_c2 = b.cnst(true_n2, &[]);
            let eq1_2 = b.cnst(eq_n2, &[l1_2]);
            let refl1_2 = b.cnst(refl_n2, &[l1_2]);
            let u_ax = b.name(&["unsafe_ax"]);
            b.arena.push_decl(Decl::Axiom {
                name: u_ax,
                level_params: Box::new([]),
                ty: bool_c2,
                is_unsafe: true,
            });
            let p_def = b.name(&["partial_def"]);
            b.arena.push_decl(Decl::Definition {
                name: p_def,
                level_params: Box::new([]),
                ty: bool_c2,
                val: false_c2,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Partial,
                all: Box::new([p_def]),
            });
            let ok_thm = b.name(&["ok_thm"]);
            let ok_ty = b.app(eq1_2, &[bool_c2, true_c2, true_c2]);
            let ok_val = b.app(refl1_2, &[bool_c2, true_c2]);
            b.arena.push_decl(Decl::Theorem {
                name: ok_thm,
                level_params: Box::new([]),
                ty: ok_ty,
                val: ok_val,
                all: Box::new([ok_thm]),
            });
            b.arena
        };

        for policy in [CheckPolicy::StrictArena, CheckPolicy::OleanLibrary] {
            let mut baseline: Option<CheckStats> = None;
            for threads in [1usize, 4, 8] {
                let (out, stats) = check_arena_with_config(
                    &arena,
                    CheckConfig {
                        num_threads: threads,
                        policy,
                        cache_shard_limit: 4096,
                    },
                );
                assert!(matches!(out, KernelOutcome::Accepted));
                assert_eq!(stats.safe_checked, arena.decls.len());
                assert_eq!(stats.inductive_blocks, 3);
                if let Some(prev) = baseline {
                    assert_eq!(stats.total_decls, prev.total_decls);
                    assert_eq!(stats.safe_checked, prev.safe_checked);
                    assert_eq!(stats.inductive_blocks, prev.inductive_blocks);
                } else {
                    baseline = Some(stats);
                }
            }
        }

        for threads in [1usize, 4] {
            let (out, stats) = check_arena_with_config(
                &olean_arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                },
            );
            assert!(matches!(out, KernelOutcome::Accepted));
            assert_eq!(stats.unsafe_skipped, 1);
            assert_eq!(stats.safe_checked + stats.unsafe_skipped, olean_arena.decls.len());
        }

        // Cancellation safety under 4 threads when one parallel branch rejects while peers work.
        let (mut bad_arena, _, bad_eq1, bad_refl1, bad_bool_c, bad_true_c) =
            build_reducible_bool_arena(16, true);
        let tail_n = bad_arena.intern_name_str(NameId::ANONYMOUS, "tail_ok");
        let tail_ty = {
            let t = bad_arena.intern_app(bad_eq1, bad_bool_c);
            let t = bad_arena.intern_app(t, bad_true_c);
            bad_arena.intern_app(t, bad_true_c)
        };
        let tail_val = {
            let t = bad_arena.intern_app(bad_refl1, bad_bool_c);
            bad_arena.intern_app(t, bad_true_c)
        };
        bad_arena.push_decl(Decl::Theorem {
            name: tail_n,
            level_params: Box::new([]),
            ty: tail_ty,
            val: tail_val,
            all: Box::new([tail_n]),
        });
        let _ = (bool_c, true_c);
        for _ in 0..8 {
            let (out, _, samples) = check_arena_with_profile(
                &bad_arena,
                CheckConfig {
                    num_threads: 4,
                    policy: CheckPolicy::StrictArena,
                    cache_shard_limit: 4096,
                },
                5,
            );
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                "4-thread cancellation must reject cleanly, got {out:?}"
            );
            assert!(samples.len() <= 5);
        }
    }

    #[test]
    fn profile_top_k_ordering_tie_breaking_and_zero_mode() {
        // 1. Deterministic tie-breaking & cross-worker merge check on TopKTracker.
        let mut a = GlobalArena::new();
        let names: Vec<NameId> = (0..12)
            .map(|i| a.intern_name_str(NameId::ANONYMOUS, &format!("d{i}")))
            .collect();
        let mut w0 = TopKTracker::new(3);
        w0.record(DeclId(10), names[10], 500);
        w0.record(DeclId(5), names[5], 500);
        w0.record(DeclId(0), names[0], 200);

        let mut w1 = TopKTracker::new(3);
        w1.record(DeclId(2), names[2], 500);
        w1.record(DeclId(8), names[8], 500);
        w1.record(DeclId(1), names[1], 1000);

        w0.merge_from(w1);
        let sorted = w0.into_sorted_samples(&a);
        assert_eq!(
            sorted,
            vec![
                SlowDeclSample {
                    decl_id: DeclId(1),
                    name: "d1".to_string(),
                    elapsed_ns: 1000,
                },
                SlowDeclSample {
                    decl_id: DeclId(2),
                    name: "d2".to_string(),
                    elapsed_ns: 500,
                },
                SlowDeclSample {
                    decl_id: DeclId(5),
                    name: "d5".to_string(),
                    elapsed_ns: 500,
                },
            ]
        );

        // 2. End-to-end check_arena_with_profile in 1-thread and 4-thread modes.
        let (arena, _, _, _, _, _) = build_reducible_bool_arena(10, false);
        // Unit count = 2 inductive blocks + 1 def (`bnot`) + 10 theorems = 13 units.
        let expected_units = 13usize;

        for (threads, policy) in [
            (1usize, CheckPolicy::StrictArena),
            (4usize, CheckPolicy::StrictArena),
            (1usize, CheckPolicy::OleanLibrary),
            (4usize, CheckPolicy::OleanLibrary),
        ] {
            let cfg = CheckConfig {
                num_threads: threads,
                policy,
                cache_shard_limit: 4096,
            };

            let (out0, stats0, samples0) = check_arena_with_profile(&arena, cfg, 0);
            assert!(matches!(out0, KernelOutcome::Accepted));
            assert_eq!(stats0.safe_checked, arena.decls.len());
            assert!(samples0.is_empty(), "top_k=0 must return empty Vec");

            let (out3, stats3, samples3) = check_arena_with_profile(&arena, cfg, 3);
            assert!(matches!(out3, KernelOutcome::Accepted));
            assert_eq!(stats3.safe_checked, arena.decls.len());
            assert_eq!(samples3.len(), 3);
            for w in samples3.windows(2) {
                assert!(
                    w[0].elapsed_ns > w[1].elapsed_ns
                        || (w[0].elapsed_ns == w[1].elapsed_ns && w[0].decl_id < w[1].decl_id),
                    "Top-K samples not sorted (elapsed_ns desc, decl_id asc): {samples3:?}"
                );
            }
            let mut seen_ids = FxHashSet::default();
            for s in &samples3 {
                assert!(seen_ids.insert(s.decl_id), "duplicate decl_id in {samples3:?}");
                let expected_name =
                    quot::name_to_string(&arena, arena.decls[s.decl_id.0 as usize].name());
                assert_eq!(s.name, expected_name);
            }

            let (out_all, _, samples_all) = check_arena_with_profile(&arena, cfg, 1000);
            assert!(matches!(out_all, KernelOutcome::Accepted));
            assert_eq!(samples_all.len(), expected_units);
            for w in samples_all.windows(2) {
                assert!(
                    w[0].elapsed_ns > w[1].elapsed_ns
                        || (w[0].elapsed_ns == w[1].elapsed_ns && w[0].decl_id < w[1].decl_id),
                    "All samples not sorted properly: {samples_all:?}"
                );
            }
        }
    }

    #[test]
    fn issue241_deep_base_dep_chains_use_heap_stack_not_os_stack() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let n_mod = arena.intern_name_str(NameId::ANONYMOUS, "DeepBase");
        let n_delta = arena.intern_name_str(n_mod, "DeltaLeaf");

        // Build a 1500-deep base definition chain: d_0 -> DeltaLeaf, d_k -> d_{k-1}.
        let depth = 1500usize;
        let mut prev_expr = arena.intern_const(n_delta, &[]);
        for i in 0..depth {
            let nm = arena.intern_name_num(n_mod, i as u64);
            arena.push_decl(Decl::Definition {
                name: nm,
                level_params: Box::new([]),
                ty: type0,
                val: prev_expr,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([nm]),
            });
            prev_expr = arena.intern_const(nm, &[]);
        }
        let base_decl_len = arena.num_decls();
        // Append delta decl at `base_decl_len` (index = depth).
        arena.push_decl(Decl::Axiom {
            name: n_delta,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let _ = prop;

        let handle = std::thread::Builder::new()
            .name("issue241-deep-base-deps".into())
            .stack_size(256 * 1024)
            .spawn(move || {
                let mut unit_of_name = FxHashMap::default();
                unit_of_name.insert(n_delta, base_decl_len);
                let mut memo = FxHashMap::default();
                let mut visiting = FxHashSet::default();
                let deps = collect_delta_deps_through_base(
                    &arena,
                    base_decl_len,
                    0,
                    &unit_of_name,
                    depth - 1,
                    &mut memo,
                    &mut visiting,
                );
                assert_eq!(deps, vec![base_decl_len]);

                let dag = DeclDag::from_arena_range(&arena, base_decl_len).expect("delta dag");
                let upgrade_node_of_unit = FxHashMap::default();
                let mut memo2 = FxHashMap::default();
                let mut visiting2 = FxHashSet::default();
                let targets = collect_schedule_targets_from_base(
                    &arena,
                    &dag,
                    base_decl_len,
                    0,
                    &upgrade_node_of_unit,
                    depth - 1,
                    false,
                    &mut memo2,
                    &mut visiting2,
                );
                assert_eq!(targets, vec![0]);
            })
            .expect("spawn constrained-stack thread");

        handle
            .join()
            .expect("1500-deep base dep traversal must not overflow 256 KiB OS stack");
    }

    #[test]
    fn issue267_extra_theorems_validated_across_all_four_public_entries() {
        // Build an OleanLibrary-valid base arena containing every declaration kind:
        //   - Eq inductive block (Inductive / Constructor / Recursor)
        //   - Quot (Quot.type)
        //   - Prop axioms P, Q, a : P, q_pf : Q, safe_ax : P, unsafe_ax : P (is_unsafe = true)
        //   - Safe Definition def_p : P := a
        //   - Safe Opaque opq_p : P := a
        //   - Safe Theorem thm_p.{u} : P := a (and monomorphic thm_mono : P := a)
        let build_fixture = || {
            let mut b = TestArenaBuilder::new();
            let (eq_n, refl_n) = b.add_eq();
            let u_n = b.name(&["u"]);
            let lu = b.l_param(u_n);
            let sort_u = b.sort(lu);
            let prop = b.prop();
            let b0 = b.bvar(0);
            let b1 = b.bvar(1);
            let quot_n = b.name(&["Quot"]);
            let r_ty = b.pi(&[b0, b1], prop);
            let quot_ty = b.pi(&[sort_u, r_ty], sort_u);
            b.arena.push_decl(Decl::Quot {
                name: quot_n,
                level_params: Box::new([u_n]),
                ty: quot_ty,
                kind: QuotKind::Type,
            });

            let p_n = b.name(&["P"]);
            let q_n = b.name(&["Q"]);
            let a_n = b.name(&["a"]);
            let a2_n = b.name(&["a2"]);
            let q_pf_n = b.name(&["q_pf"]);
            let safe_ax_n = b.name(&["safe_ax"]);
            let unsafe_ax_n = b.name(&["unsafe_ax"]);
            let def_p_n = b.name(&["def_p"]);
            let opq_p_n = b.name(&["opq_p"]);
            let thm_mono_n = b.name(&["thm_mono"]);
            let thm_poly_n = b.name(&["thm_poly"]);

            b.arena.push_decl(Decl::Axiom {
                name: p_n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            b.arena.push_decl(Decl::Axiom {
                name: q_n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            let p_c = b.cnst(p_n, &[]);
            let q_c = b.cnst(q_n, &[]);
            b.arena.push_decl(Decl::Axiom {
                name: a_n,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            });
            b.arena.push_decl(Decl::Axiom {
                name: a2_n,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            });
            b.arena.push_decl(Decl::Axiom {
                name: q_pf_n,
                level_params: Box::new([]),
                ty: q_c,
                is_unsafe: false,
            });
            let a_c = b.cnst(a_n, &[]);
            let a2_c = b.cnst(a2_n, &[]);
            let q_pf_c = b.cnst(q_pf_n, &[]);

            b.arena.push_decl(Decl::Axiom {
                name: safe_ax_n,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            });
            b.arena.push_decl(Decl::Axiom {
                name: unsafe_ax_n,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: true,
            });
            b.arena.push_decl(Decl::Definition {
                name: def_p_n,
                level_params: Box::new([]),
                ty: p_c,
                val: a_c,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([def_p_n]),
            });
            b.arena.push_decl(Decl::Opaque {
                name: opq_p_n,
                level_params: Box::new([]),
                ty: p_c,
                val: a_c,
                is_unsafe: false,
                all: Box::new([opq_p_n]),
            });
            b.arena.push_decl(Decl::Theorem {
                name: thm_mono_n,
                level_params: Box::new([]),
                ty: p_c,
                val: a_c,
                all: Box::new([thm_mono_n]),
            });
            b.arena.push_decl(Decl::Theorem {
                name: thm_poly_n,
                level_params: Box::new([u_n]),
                ty: p_c,
                val: a_c,
                all: Box::new([thm_poly_n]),
            });

            let ghost_n = b.name(&["GhostThm"]);
            let eq_rec_n = b.name(&["Eq", "rec"]);
            let v_n = b.name(&["v"]);
            (
                b.arena,
                (
                    eq_n, refl_n, eq_rec_n, quot_n, p_c, q_c, a2_c, q_pf_c, safe_ax_n, unsafe_ax_n,
                    def_p_n, opq_p_n, thm_mono_n, thm_poly_n, ghost_n, u_n, v_n,
                ),
            )
        };

        let (
            mut base_arena,
            (
                eq_n,
                refl_n,
                eq_rec_n,
                quot_n,
                p_c,
                q_c,
                a2_c,
                q_pf_c,
                safe_ax_n,
                unsafe_ax_n,
                def_p_n,
                opq_p_n,
                thm_mono_n,
                thm_poly_n,
                ghost_n,
                u_n,
                v_n,
            ),
        ) = build_fixture();

        let bad_cases: Vec<(&str, Decl)> = vec![
            (
                "non-theorem-extra",
                Decl::Axiom {
                    name: thm_mono_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    is_unsafe: false,
                },
            ),
            (
                "unknown-name",
                Decl::Theorem {
                    name: ghost_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([ghost_n]),
                },
            ),
            (
                "target-definition",
                Decl::Theorem {
                    name: def_p_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([def_p_n]),
                },
            ),
            (
                "target-opaque",
                Decl::Theorem {
                    name: opq_p_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([opq_p_n]),
                },
            ),
            (
                "target-unsafe-axiom",
                Decl::Theorem {
                    name: unsafe_ax_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([unsafe_ax_n]),
                },
            ),
            (
                "target-inductive",
                Decl::Theorem {
                    name: eq_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([eq_n]),
                },
            ),
            (
                "target-constructor",
                Decl::Theorem {
                    name: refl_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([refl_n]),
                },
            ),
            (
                "target-recursor",
                Decl::Theorem {
                    name: eq_rec_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([eq_rec_n]),
                },
            ),
            (
                "target-quot",
                Decl::Theorem {
                    name: quot_n,
                    level_params: Box::new([]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([quot_n]),
                },
            ),
            (
                "mismatched-ty-vs-theorem",
                Decl::Theorem {
                    name: thm_mono_n,
                    level_params: Box::new([]),
                    ty: q_c,
                    val: q_pf_c,
                    all: Box::new([thm_mono_n]),
                },
            ),
            (
                "mismatched-ty-vs-safe-axiom",
                Decl::Theorem {
                    name: safe_ax_n,
                    level_params: Box::new([]),
                    ty: q_c,
                    val: q_pf_c,
                    all: Box::new([safe_ax_n]),
                },
            ),
            (
                "mismatched-level-params",
                Decl::Theorem {
                    name: thm_poly_n,
                    level_params: Box::new([v_n]),
                    ty: p_c,
                    val: a2_c,
                    all: Box::new([thm_poly_n]),
                },
            ),
        ];

        let cfg = CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            cache_shard_limit: 256,
        };

        let assert_invalid_extra = |entry: &str, case_name: &str, out: KernelOutcome| {
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXTRA_THEOREM"),
                "{entry} / {case_name}: expected INVALID_EXTRA_THEOREM, got {out:?}"
            );
        };

        for (case_name, bad_extra) in &bad_cases {
            // Entry 1a: check_arena_with_config (`verify_arena_extra_theorems`, parallel)
            {
                base_arena.extra_theorems.clear();
                base_arena.extra_theorems.push(bad_extra.clone());
                let (out, _) = check_arena_with_config(&base_arena, cfg);
                base_arena.extra_theorems.clear();
                assert_invalid_extra("check_arena_with_config", case_name, out);
            }
            // Entry 1b: IncrementalCheckSession::new (`verify_arena_extra_theorems`)
            {
                base_arena.extra_theorems.clear();
                base_arena.extra_theorems.push(bad_extra.clone());
                let (sess_res, _) = IncrementalCheckSession::new(&base_arena, cfg);
                base_arena.extra_theorems.clear();
                let out = sess_res.err().expect("IncrementalCheckSession::new must reject");
                assert_invalid_extra("IncrementalCheckSession::new", case_name, out);
            }
            // Entry 2: IncrementalCheckSession::check_delta_with_policy
            {
                let (sess_res, _) = IncrementalCheckSession::new(&base_arena, cfg);
                let mut sess = sess_res.expect("valid base incremental session");
                let (out, _) = sess.check_delta_with_policy(
                    &base_arena,
                    2,
                    std::slice::from_ref(bad_extra),
                    &[],
                    CheckPolicy::OleanLibrary,
                );
                assert_invalid_extra("check_delta_with_policy", case_name, out);
            }
            // Entry 3: StreamingOleanSession::verify_wave_theorems_with_extras
            {
                let mut sess = StreamingOleanSession::new(cfg);
                assert!(matches!(
                    sess.verify_wave_durable(&base_arena, 0),
                    KernelOutcome::Accepted
                ));
                let out = sess.verify_wave_theorems_with_extras(
                    &base_arena,
                    0,
                    &[],
                    std::slice::from_ref(bad_extra),
                );
                assert_invalid_extra("verify_wave_theorems_with_extras", case_name, out);
            }
            // Entry 4: StreamingOleanSession::verify_wave_with_extras_and_policy
            {
                let mut sess = StreamingOleanSession::new(cfg);
                let out = sess.verify_wave_with_extras_and_policy(
                    &base_arena,
                    0,
                    &[],
                    std::slice::from_ref(bad_extra),
                    CheckPolicy::OleanLibrary,
                );
                assert_invalid_extra("verify_wave_with_extras_and_policy", case_name, out);
            }
        }

        // Positive controls: valid extra theorems targeting a Theorem or safe Axiom MUST accept
        // on all 4 entries.
        let good_extras = vec![
            Decl::Theorem {
                name: thm_mono_n,
                level_params: Box::new([]),
                ty: p_c,
                val: a2_c,
                all: Box::new([thm_mono_n]),
            },
            Decl::Theorem {
                name: safe_ax_n,
                level_params: Box::new([]),
                ty: p_c,
                val: a2_c,
                all: Box::new([safe_ax_n]),
            },
            Decl::Theorem {
                name: thm_poly_n,
                level_params: Box::new([u_n]),
                ty: p_c,
                val: a2_c,
                all: Box::new([thm_poly_n]),
            },
        ];

        {
            base_arena.extra_theorems = good_extras.clone();
            let (out, _) = check_arena_with_config(&base_arena, cfg);
            base_arena.extra_theorems.clear();
            assert!(matches!(out, KernelOutcome::Accepted), "Entry 1 good: {out:?}");
        }
        {
            let (sess_res, _) = IncrementalCheckSession::new(&base_arena, cfg);
            let mut sess = sess_res.expect("valid base incremental session");
            let (out, _) = sess.check_delta_with_policy(
                &base_arena,
                2,
                &good_extras,
                &[],
                CheckPolicy::OleanLibrary,
            );
            assert!(matches!(out, KernelOutcome::Accepted), "Entry 2 good: {out:?}");
        }
        {
            let mut sess = StreamingOleanSession::new(cfg);
            assert!(matches!(
                sess.verify_wave_durable(&base_arena, 0),
                KernelOutcome::Accepted
            ));
            let out = sess.verify_wave_theorems_with_extras(&base_arena, 0, &[], &good_extras);
            assert!(matches!(out, KernelOutcome::Accepted), "Entry 3 good: {out:?}");
        }
        {
            let mut sess = StreamingOleanSession::new(cfg);
            let out = sess.verify_wave_with_extras_and_policy(
                &base_arena,
                0,
                &[],
                &good_extras,
                CheckPolicy::OleanLibrary,
            );
            assert!(matches!(out, KernelOutcome::Accepted), "Entry 4 good: {out:?}");
        }

        // Also verify `max_slot` boundary enforcement directly and sequential StrictArena entry.
        let thm_mono_slot = base_arena.get_decl_id(thm_mono_n).unwrap().0 as usize;
        let out_oob = validate_extra_theorems_against_arena(
            &base_arena,
            std::slice::from_ref(&good_extras[0]),
            thm_mono_slot,
        )
        .expect_err("slot == max_slot must be rejected");
        assert_invalid_extra("validate_extra_theorems_against_arena", "max-slot-bound", out_oob);

        // Sequential StrictArena entry (`check_arena_sequential` -> `verify_arena_extra_theorems`):
        {
            let mut b = TestArenaBuilder::new();
            let prop = b.prop();
            let p_n = b.name(&["P"]);
            let a_n = b.name(&["a"]);
            let d_n = b.name(&["d"]);
            b.arena.push_decl(Decl::Axiom {
                name: p_n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            let p_c = b.cnst(p_n, &[]);
            b.arena.push_decl(Decl::Axiom {
                name: a_n,
                level_params: Box::new([]),
                ty: p_c,
                is_unsafe: false,
            });
            let a_c = b.cnst(a_n, &[]);
            b.arena.push_decl(Decl::Definition {
                name: d_n,
                level_params: Box::new([]),
                ty: p_c,
                val: a_c,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([d_n]),
            });
            b.arena.extra_theorems.push(Decl::Theorem {
                name: d_n,
                level_params: Box::new([]),
                ty: p_c,
                val: a_c,
                all: Box::new([d_n]),
            });
            let (out, _) = check_arena_with_config(
                &b.arena,
                CheckConfig {
                    num_threads: 1,
                    policy: CheckPolicy::StrictArena,
                    cache_shard_limit: 256,
                },
            );
            assert_invalid_extra("check_arena_sequential", "target-definition", out);
        }
    }

    #[test]
    fn issue267_cycle_dfs_hardened_against_extra_theorem_on_inductive_and_unsafe_blocks() {
        // Defense-in-depth: even if `check_reexport_and_upgrade_cycles` or
        // `check_wave_theorem_cycles` is called directly with an extra theorem whose name
        // resolves inside a safe OR unsafe InductiveBlockSpan, self-references MUST be rejected
        // as CYCLIC_DECL (never exempted by `is_inductive_block` or skipped by `unit_is_unsafe_block`).
        for is_unsafe in [false, true] {
            let mut b = TestArenaBuilder::new();
            let prop = b.prop();
            let ind_n = b.name(&[if is_unsafe { "UnsafeInd" } else { "SafeInd" }]);
            let ctor_n = b.name(&[if is_unsafe { "UnsafeInd" } else { "SafeInd" }, "mk"]);
            let ind_c = b.cnst(ind_n, &[]);
            b.arena.push_inductive_block(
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
                    is_unsafe,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: ctor_n,
                    level_params: Box::new([]),
                    ty: ind_c,
                    indep_ind: ind_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe,
                }],
                vec![],
            );

            let self_loop_extra = Decl::Theorem {
                name: ind_n,
                level_params: Box::new([]),
                ty: prop,
                val: ind_c, // self-reference to inductive block
                all: Box::new([ind_n]),
            };

            let res_reexport = check_reexport_and_upgrade_cycles(
                &b.arena,
                &[],
                std::slice::from_ref(&self_loop_extra),
            );
            assert!(
                matches!(res_reexport, Err(KernelOutcome::Rejected(ref e)) if e.code == "CYCLIC_DECL"),
                "check_reexport_and_upgrade_cycles (is_unsafe={is_unsafe}) must reject self-referencing extra on inductive block, got {res_reexport:?}"
            );

            let empty_elided = ElidedProofDepGraph::default();
            let res_wave = check_wave_theorem_cycles(
                &b.arena,
                0,
                &[],
                std::slice::from_ref(&self_loop_extra),
                &empty_elided,
            );
            assert!(
                matches!(res_wave, Err(KernelOutcome::Rejected(ref e)) if e.code == "CYCLIC_DECL"),
                "check_wave_theorem_cycles (is_unsafe={is_unsafe}) must reject self-referencing extra on inductive block, got {res_wave:?}"
            );
        }
    }

    #[test]
    fn issue267_execute_dag_with_upgrades_rejects_cycle_instead_of_silent_append() {
        // Construct a base arena (`P : Prop`, `A : P`), then upgrade `A` to `theorem A : P := B`
        // while adding delta `theorem B : P := A` (mutual cycle between upgraded base and delta).
        // Calling `execute_dag_with_upgrades` directly MUST fail closed with `CYCLIC_DECL` rather
        // than silently appending un-emitted cyclic nodes and accepting the cycle.
        let mut b = TestArenaBuilder::new();
        let prop = b.prop();
        let p_n = b.name(&["P"]);
        let a_n = b.name(&["A"]);
        let b_n = b.name(&["B"]);
        b.arena.push_decl(Decl::Axiom {
            name: p_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let p_c = b.cnst(p_n, &[]);
        b.arena.push_decl(Decl::Axiom {
            name: a_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        let base_decl_len = b.arena.num_decls();
        let a_slot = 1usize;

        let mut parallel_env = ParallelEnv::new(&b.arena);
        let cfg = CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 0,
        };
        let base_dag = DeclDag::from_arena_checked(&b.arena);
        let mut base_stats = CheckStats::default();
        let (base_res, _) = execute_dag_parallel_into(
            &b.arena,
            &base_dag,
            &mut parallel_env,
            None,
            cfg,
            1,
            0,
            0,
            &[],
            &mut base_stats,
        );
        assert!(base_res.is_ok(), "base arena must verify cleanly");

        // Now append delta `theorem B : P := A` and mutate base slot `A` into `theorem A : P := B`.
        let a_c = b.cnst(a_n, &[]);
        let b_c = b.cnst(b_n, &[]);
        b.arena.push_decl(Decl::Theorem {
            name: b_n,
            level_params: Box::new([]),
            ty: p_c,
            val: a_c,
            all: Box::new([b_n]),
        });
        b.arena.decls[a_slot] = Decl::Theorem {
            name: a_n,
            level_params: Box::new([]),
            ty: p_c,
            val: b_c,
            all: Box::new([a_n]),
        };

        let delta_dag = DeclDag::from_arena_range(&b.arena, base_decl_len).expect("delta dag");
        parallel_env.extend_for_delta(&b.arena, base_decl_len);
        let mut delta_stats = CheckStats::default();
        let res = execute_dag_with_upgrades(
            &b.arena,
            &delta_dag,
            &mut parallel_env,
            cfg,
            base_decl_len,
            &[],
            &[a_slot],
            &mut delta_stats,
        );
        assert!(
            matches!(res, Err(KernelOutcome::Rejected(ref e)) if e.code == "CYCLIC_DECL"),
            "execute_dag_with_upgrades must reject cyclic upgraded/delta graph with CYCLIC_DECL, got {res:?}"
        );
    }

    #[test]
    fn issue267_streaming_single_phase_upgrade_evicts_stale_session_cache() {
        // Wave 0 (durable) caches closed terms with `valid_from >= ax_slot`.
        // Wave 1 (`verify_wave_with_extras_and_policy`) upgrades `ax_slot` from Axiom to Theorem.
        // The session MUST evict stale cache entries with `valid_from >= min_upgraded`.
        let mut b = TestArenaBuilder::new();
        let prop = b.prop();
        let p_n = b.name(&["P"]);
        let a_n = b.name(&["a"]);
        let ax_n = b.name(&["ax"]);
        let id_n = b.name(&["idP"]);
        let use_ax_n = b.name(&["useAx"]);
        let w1_n = b.name(&["w1Def"]);

        b.arena.push_decl(Decl::Axiom {
            name: p_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let p_c = b.cnst(p_n, &[]);
        b.arena.push_decl(Decl::Axiom {
            name: a_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        let ax_slot = b.arena.num_decls();
        b.arena.push_decl(Decl::Axiom {
            name: ax_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        let b0 = b.bvar(0);
        let id_ty = b.pi(&[p_c], p_c);
        let id_val = b.lam(&[p_c], b0);
        b.arena.push_decl(Decl::Definition {
            name: id_n,
            level_params: Box::new([]),
            ty: id_ty,
            val: id_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([id_n]),
        });
        let id_c = b.cnst(id_n, &[]);
        let ax_c = b.cnst(ax_n, &[]);
        let id_ax = b.app(id_c, &[ax_c]);
        b.arena.push_decl(Decl::Definition {
            name: use_ax_n,
            level_params: Box::new([]),
            ty: p_c,
            val: id_ax,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([use_ax_n]),
        });

        let cfg = CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::OleanLibrary,
            cache_shard_limit: 4096,
        };
        let mut session = StreamingOleanSession::new(cfg);
        assert!(matches!(
            session.verify_wave_durable(&b.arena, 0),
            KernelOutcome::Accepted
        ));
        assert!(
            session.stats().cache_stats.inserts > 0,
            "Wave 0 must populate MonotonicSessionCache, got {:?}",
            session.stats().cache_stats
        );
        let evictions_before = session.stats().cache_stats.evictions;

        // Wave 1: upgrade `ax_slot` to a Theorem and append a Wave 1 definition.
        let wave1_start = b.arena.num_decls();
        let a_c = b.cnst(a_n, &[]);
        b.arena.decls[ax_slot] = Decl::Theorem {
            name: ax_n,
            level_params: Box::new([]),
            ty: p_c,
            val: a_c,
            all: Box::new([ax_n]),
        };
        b.arena.push_decl(Decl::Definition {
            name: w1_n,
            level_params: Box::new([]),
            ty: p_c,
            val: id_ax,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([w1_n]),
        });

        let out = session.verify_wave_with_extras_and_policy(
            &b.arena,
            wave1_start,
            &[ax_slot],
            &[],
            CheckPolicy::OleanLibrary,
        );
        assert!(matches!(out, KernelOutcome::Accepted), "Wave 1 failed: {out:?}");
        let evictions_after = session.stats().cache_stats.evictions;
        assert!(
            evictions_after > evictions_before,
            "upgrading base slot {ax_slot} in verify_wave_with_extras_and_policy must evict stale session_cache entries (before={evictions_before}, after={evictions_after})"
        );
    }

    #[test]
    fn issue267_theorem_dag_worker_panic_wakes_parked_peers_without_deadlock() {
        // Verify `ActiveWorkerGuard` unwinds cleanly when a worker panics while sibling workers
        // are parked on the Condvar waiting for dependent nodes: sibling threads MUST wake and
        // exit instead of deadlocking inside `std::thread::scope`.
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let res = std::panic::catch_unwind(|| {
                let in_deg = vec![0usize, 1];
                let succs = vec![vec![1usize], Vec::new()];
                let _ = run_theorem_dag_workers(
                    2,
                    &in_deg,
                    &succs,
                    4,
                    || (),
                    |_, idx| {
                        if idx == 0 {
                            std::thread::sleep(Duration::from_millis(25));
                            panic!("simulated theorem worker panic");
                        }
                        Ok(())
                    },
                );
            });
            let _ = tx.send(res.is_err());
        });
        let panicked = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker panic inside theorem DAG must wake parked peers without deadlocking");
        assert!(panicked, "scoped worker panic must propagate cleanly");
    }
}

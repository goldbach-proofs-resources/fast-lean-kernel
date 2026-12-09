//! Expression-weighted critical paths over atomic declaration DAG nodes.
#[cfg(feature = "native-io")]
use super::dag::CancelOnPanic;
use super::dag::{DagNode, DeclDag, ParallelDagExecutor};
use crate::arena::intern::GlobalArena;
use std::{cmp::Reverse, collections::BinaryHeap, sync::atomic::AtomicU32};
#[cfg(feature = "native-io")]
use std::{
    sync::{
        atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Condvar, Mutex, TryLockError,
    },
    thread,
};

/// Count distinct reachable expression IDs separately for each scheduling unit.
/// All declarations in a mutual inductive block share one visited set.
/// Constants and projection names are references to declarations, not child expressions.
///
/// Reuses the single-pass weights computed during `DeclDag` construction without
/// walking the arena a second time.
pub fn compute_node_weights(arena: &GlobalArena, dag: &DeclDag) -> Vec<u64> {
    debug_assert!(
        dag.nodes()
            .last()
            .is_none_or(|n| (n.declarations.end as usize) <= arena.num_decls()),
        "DeclDag must belong to the supplied arena"
    );
    dag.weights().to_vec()
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WeightedDagStats {
    pub total_weight: u64,
    pub max_node_weight: u64,
    pub weighted_critical_path: u64,
    /// Work divided by span in the expression-count cost model, or zero for an empty DAG.
    pub ideal_weighted_speedup: f64,
}
pub struct WeightedSchedule<'a> {
    dag: &'a DeclDag,
    weights: Vec<u64>,
    bottom_levels: Vec<u64>,
    stats: WeightedDagStats,
}
impl<'a> WeightedSchedule<'a> {
    /// Construct a weighted schedule from a `DeclDag` using its fused single-pass weights.
    pub fn from_dag(dag: &'a DeclDag) -> Self {
        let weights = dag.weights().to_vec();
        let mut bottom_levels = vec![0; weights.len()];
        for (i, node) in dag.nodes().iter().enumerate().rev() {
            let tail = node
                .successors
                .iter()
                .map(|&j| bottom_levels[j])
                .max()
                .unwrap_or(0);
            bottom_levels[i] = weights[i] + tail;
        }
        let total_weight = weights.iter().sum();
        let weighted_critical_path = bottom_levels.iter().copied().max().unwrap_or(0);
        let stats = WeightedDagStats {
            total_weight,
            max_node_weight: weights.iter().copied().max().unwrap_or(0),
            weighted_critical_path,
            ideal_weighted_speedup: if weighted_critical_path == 0 {
                0.0
            } else {
                total_weight as f64 / weighted_critical_path as f64
            },
        };
        Self {
            dag,
            weights,
            bottom_levels,
            stats,
        }
    }

    /// The DAG must have been constructed from this arena.
    pub fn from_arena(arena: &GlobalArena, dag: &'a DeclDag) -> Self {
        debug_assert!(
            dag.nodes()
                .last()
                .is_none_or(|n| (n.declarations.end as usize) <= arena.num_decls()),
            "DeclDag must belong to the supplied arena"
        );
        Self::from_dag(dag)
    }
    pub fn weights(&self) -> &[u64] {
        &self.weights
    }
    pub fn bottom_levels(&self) -> &[u64] {
        &self.bottom_levels
    }
    pub fn stats(&self) -> WeightedDagStats {
        self.stats
    }
}

#[cfg(feature = "native-io")]
type Priority = (u64, Reverse<usize>);

#[cfg(feature = "native-io")]
#[repr(align(64))]
struct ReadyHeap(Mutex<BinaryHeap<Priority>>);

#[cfg(feature = "native-io")]
#[repr(align(64))]
struct CacheAligned<T>(T);

#[cfg(feature = "native-io")]
struct Ready {
    heaps: Vec<ReadyHeap>,
    /// Atomic bitmask of shards that currently hold ready items.
    /// Updated exclusively under the corresponding shard mutex `heaps[shard].0`.
    non_empty: Box<[AtomicU64]>,
    parked_workers: CacheAligned<AtomicUsize>,
    sleep: CacheAligned<Mutex<()>>,
    changed: Condvar,
}

#[cfg(feature = "native-io")]
impl Ready {
    fn new(roots_by_worker: Vec<Vec<Priority>>) -> Self {
        let num_words = roots_by_worker.len().div_ceil(64);
        let mut init_mask = vec![0u64; num_words];
        let heaps = roots_by_worker
            .into_iter()
            .enumerate()
            .map(|(idx, v)| {
                if !v.is_empty() {
                    init_mask[idx / 64] |= 1u64 << (idx % 64);
                }
                ReadyHeap(Mutex::new(BinaryHeap::from(v)))
            })
            .collect();
        let non_empty = init_mask.into_iter().map(AtomicU64::new).collect();
        Self {
            heaps,
            non_empty,
            parked_workers: CacheAligned(AtomicUsize::new(0)),
            sleep: CacheAligned(Mutex::new(())),
            changed: Condvar::new(),
        }
    }

    #[inline]
    fn mark_non_empty(&self, shard: usize) {
        self.non_empty[shard / 64].fetch_or(1u64 << (shard % 64), Ordering::SeqCst);
    }

    #[inline]
    fn clear_non_empty(&self, shard: usize) {
        self.non_empty[shard / 64].fetch_and(!(1u64 << (shard % 64)), Ordering::SeqCst);
    }

    #[inline]
    fn pop_locked(&self, victim: usize, heap: &mut BinaryHeap<Priority>) -> Option<usize> {
        let (_, Reverse(i)) = heap.pop()?;
        if heap.is_empty() {
            self.clear_non_empty(victim);
        }
        Some(i)
    }

    fn push_batch(&self, worker: usize, siblings: &mut Vec<Priority>) {
        let mut heap = self.heaps[worker].0.lock().unwrap();
        let was_empty = heap.is_empty();
        heap.extend(siblings.drain(..));
        if was_empty && !heap.is_empty() {
            self.mark_non_empty(worker);
        }
    }

    #[inline]
    fn scan_non_empty<R>(
        &self,
        worker: usize,
        mut visit: impl FnMut(usize) -> Option<R>,
    ) -> Option<R> {
        let num_words = self.non_empty.len();
        if num_words == 1 {
            let mask = self.non_empty[0].load(Ordering::SeqCst);
            if mask == 0 {
                return None;
            }
            let mut hi = mask >> worker;
            while hi != 0 {
                let tz = hi.trailing_zeros() as usize;
                if let Some(res) = visit(worker + tz) {
                    return Some(res);
                }
                hi &= hi - 1;
            }
            let lo_mask = if worker == 0 { 0 } else { (1u64 << worker) - 1 };
            let mut lo = mask & lo_mask;
            while lo != 0 {
                let tz = lo.trailing_zeros() as usize;
                if let Some(res) = visit(tz) {
                    return Some(res);
                }
                lo &= lo - 1;
            }
            return None;
        }

        let start_word = worker / 64;
        let start_bit = worker % 64;

        let mut hi = self.non_empty[start_word].load(Ordering::SeqCst) >> start_bit;
        let hi_base = start_word * 64 + start_bit;
        while hi != 0 {
            let tz = hi.trailing_zeros() as usize;
            if let Some(res) = visit(hi_base + tz) {
                return Some(res);
            }
            hi &= hi - 1;
        }

        for step in 1..num_words {
            let w = (start_word + step) % num_words;
            let mut m = self.non_empty[w].load(Ordering::SeqCst);
            let base = w * 64;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                if let Some(res) = visit(base + tz) {
                    return Some(res);
                }
                m &= m - 1;
            }
        }

        if start_bit != 0 {
            let mut lo =
                self.non_empty[start_word].load(Ordering::SeqCst) & ((1u64 << start_bit) - 1);
            let base = start_word * 64;
            while lo != 0 {
                let tz = lo.trailing_zeros() as usize;
                if let Some(res) = visit(base + tz) {
                    return Some(res);
                }
                lo &= lo - 1;
            }
        }
        None
    }

    fn take(&self, worker: usize) -> Option<usize> {
        let mut contended = false;
        if let Some(i) =
            self.scan_non_empty(worker, |victim| match self.heaps[victim].0.try_lock() {
                Ok(mut heap) => self.pop_locked(victim, &mut heap),
                Err(TryLockError::WouldBlock) => {
                    contended = true;
                    None
                }
                Err(TryLockError::Poisoned(e)) => panic!("ready heap poisoned: {e}"),
            })
        {
            return Some(i);
        }
        if !contended {
            return None;
        }
        self.scan_non_empty(worker, |victim| {
            let mut heap = self.heaps[victim].0.lock().unwrap();
            self.pop_locked(victim, &mut heap)
        })
    }

    fn wake(&self, all: bool) {
        // Pair publication of queue items / `remaining` / `cancelled` with the
        // parked counter so no worker can park without seeing the publication or
        // having this wake observe `parked_workers > 0`.
        fence(Ordering::SeqCst);
        if self.parked_workers.0.load(Ordering::SeqCst) == 0 {
            return;
        }
        // Pair publication with the second scan under this mutex. No heap lock
        // is held here, so a worker scanning before it sleeps cannot deadlock.
        let _gate = self.sleep.0.lock().unwrap();
        if all {
            self.changed.notify_all();
        } else {
            self.changed.notify_one();
        }
    }
}

#[cfg(feature = "native-io")]
struct ParkedGuard<'a>(&'a AtomicUsize);
#[cfg(feature = "native-io")]
impl<'a> ParkedGuard<'a> {
    fn new(parked: &'a AtomicUsize) -> Self {
        parked.fetch_add(1, Ordering::SeqCst);
        Self(parked)
    }
}
#[cfg(feature = "native-io")]
impl Drop for ParkedGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

// Also wake parked peers when an unwinding callback drops CancelOnPanic.
#[cfg(feature = "native-io")]
struct WakeOnExit<'a>(&'a Ready);
#[cfg(feature = "native-io")]
impl Drop for WakeOnExit<'_> {
    fn drop(&mut self) {
        self.0.wake(true);
    }
}

impl ParallelDagExecutor {
    /// One worker always selects the global maximum bottom level (then lowest ID).
    /// Parallel workers prioritize local ready nodes and steal from other heaps.
    pub fn execute_weighted<E: Send>(
        &self,
        schedule: &WeightedSchedule<'_>,
        check: impl Fn(usize, &DagNode) -> Result<(), E> + Sync,
    ) -> Result<(), E> {
        self.execute_weighted_with_worker(schedule, |i, node, _| check(i, node))
    }

    /// Like [`Self::execute_weighted`], exposing `worker_id` (`0..effective_threads`) to
    /// `check(node_id, node, worker_id)` so callers can index worker-local state lock-free.
    pub fn execute_weighted_with_worker<E: Send>(
        &self,
        schedule: &WeightedSchedule<'_>,
        check: impl Fn(usize, &DagNode, usize) -> Result<(), E> + Sync,
    ) -> Result<(), E> {
        let nodes = schedule.dag.nodes();
        if nodes.is_empty() {
            return Ok(());
        }
        #[cfg(not(feature = "native-io"))]
        let threads = 1usize;
        #[cfg(feature = "native-io")]
        let threads = self.num_threads.min(nodes.len());
        let priority = |i: usize| (schedule.bottom_levels[i], Reverse(i));
        let roots = (0..nodes.len())
            .filter(|&i| nodes[i].predecessors.is_empty())
            .map(priority);
        let mut pending: Vec<_> = nodes
            .iter()
            .map(|n| AtomicU32::new(n.predecessors.len() as u32))
            .collect();
        if threads == 1 {
            let mut heap: BinaryHeap<_> = roots.collect();
            while let Some((_, Reverse(i))) = heap.pop() {
                check(i, &nodes[i], 0)?;
                for &next in &nodes[i].successors {
                    let n = pending[next].get_mut();
                    *n -= 1;
                    if *n == 0 {
                        heap.push(priority(next));
                    }
                }
            }
            return Ok(());
        }

        #[cfg(not(feature = "native-io"))]
        {
            unreachable!("pure-core build always takes single-threaded path")
        }
        #[cfg(feature = "native-io")]
        {
        let mut roots_by_worker = vec![Vec::new(); threads];
        for (j, p) in roots.enumerate() {
            roots_by_worker[j % threads].push(p);
        }
        let ready = Ready::new(roots_by_worker);
        let remaining = AtomicUsize::new(nodes.len());
        let cancelled = AtomicBool::new(false);
        let error = Mutex::new(None);
        let work = |worker: usize| {
            let _wake = WakeOnExit(&ready);
            let _cancel = CancelOnPanic(&cancelled);
            let mut continuation = None;
            let mut completed = 0;
            let mut siblings = Vec::new();
            while !cancelled.load(Ordering::Acquire) {
                let next = continuation.take().or_else(|| ready.take(worker));
                let i = if let Some(i) = next {
                    i
                } else {
                    // Account for a run of callbacks together. Every worker
                    // flushes before waiting, including the last active worker.
                    if completed != 0 {
                        let previous = remaining.fetch_sub(completed, Ordering::SeqCst);
                        if previous == completed {
                            break;
                        }
                        completed = 0;
                    }
                    let mut guard = ready.sleep.0.lock().unwrap();
                    let _parked = ParkedGuard::new(&ready.parked_workers.0);
                    loop {
                        if cancelled.load(Ordering::SeqCst) || remaining.load(Ordering::SeqCst) == 0
                        {
                            return;
                        }
                        if let Some(i) = ready.take(worker) {
                            break i;
                        }
                        guard = ready.changed.wait(guard).unwrap();
                    }
                };
                if cancelled.load(Ordering::Acquire) {
                    break;
                }
                if let Err(e) = check(i, &nodes[i], worker) {
                    if !cancelled.swap(true, Ordering::SeqCst) {
                        *error.lock().unwrap() = Some(e);
                    }
                    break;
                }
                let mut best = None;
                for &next in &nodes[i].successors {
                    // The last decrement acquires all predecessor publications.
                    if pending[next].fetch_sub(1, Ordering::AcqRel) == 1 {
                        let p = priority(next);
                        match best {
                            None => best = Some(p),
                            Some(ref mut old) if p > *old => {
                                siblings.push(std::mem::replace(old, p))
                            }
                            Some(_) => siblings.push(p),
                        }
                    }
                }
                continuation = best.map(|(_, Reverse(i))| i);
                if !siblings.is_empty() {
                    let several = siblings.len() > 1;
                    ready.push_batch(worker, &mut siblings);
                    ready.wake(several);
                }
                completed += 1;
            }
        };
        thread::scope(|scope| {
            let _wake = WakeOnExit(&ready);
            let _cancel = CancelOnPanic(&cancelled);
            for i in 1..threads {
                if thread::Builder::new()
                    .spawn_scoped(scope, move || work(i))
                    .is_err()
                {
                    break;
                }
            }
            work(0);
        });
        match error.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::dag::roots_of;
    use super::*;
    use crate::types::{Decl, DeclId, ExprId, ExprTag, LevelId, NameId};
    use rustc_hash::FxHashSet;

    fn baseline_compute_node_weights(arena: &GlobalArena, dag: &DeclDag) -> Vec<u64> {
        let mut seen = FxHashSet::default();
        let mut stack = Vec::new();
        dag.nodes()
            .iter()
            .map(|node| {
                seen.clear();
                for i in node.declarations.clone() {
                    roots_of(arena.get_decl(DeclId(i)), &mut stack);
                }
                while let Some(id) = stack.pop() {
                    if !seen.insert(id) {
                        continue;
                    }
                    let e = arena.get_expr(id);
                    match e.tag {
                        ExprTag::MData => stack.push(ExprId(e.a)),
                        ExprTag::Proj => stack.push(ExprId(e.c)),
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                            stack.extend([ExprId(e.a), ExprId(e.b)])
                        }
                        ExprTag::LetE => stack.extend([ExprId(e.a), ExprId(e.b), ExprId(e.c)]),
                        ExprTag::Const
                        | ExprTag::Sort
                        | ExprTag::BVar
                        | ExprTag::LitNat
                        | ExprTag::LitStr
                        | ExprTag::FVar => {}
                    }
                }
                (seen.len() as u64).max(1)
            })
            .collect()
    }

    fn axiom(a: &mut GlobalArena, name: NameId, ty: ExprId) {
        a.push_decl(Decl::Axiom {
            name,
            level_params: Box::default(),
            ty,
            is_unsafe: false,
        });
    }

    fn wave_bottleneck_arena(waves: usize, width: usize) -> GlobalArena {
        let mut a = GlobalArena::new();
        let sort = a.intern_sort(LevelId::ZERO);
        let mut idx = 0u64;
        let mut prev_join: Option<ExprId> = None;
        for _ in 0..waves {
            let root_name = a.intern_name_num(NameId::ANONYMOUS, idx);
            idx += 1;
            axiom(&mut a, root_name, prev_join.unwrap_or(sort));
            let root_c = a.intern_const(root_name, &[]);

            let mut join_expr = root_c;
            for _ in 0..width {
                let leaf_name = a.intern_name_num(NameId::ANONYMOUS, idx);
                idx += 1;
                axiom(&mut a, leaf_name, root_c);
                let leaf_c = a.intern_const(leaf_name, &[]);
                join_expr = a.intern_app(join_expr, leaf_c);
            }
            let join_name = a.intern_name_num(NameId::ANONYMOUS, idx);
            idx += 1;
            axiom(&mut a, join_name, join_expr);
            prev_join = Some(a.intern_const(join_name, &[]));
        }
        a
    }

    #[test]
    fn empty_schedule() {
        let a = GlobalArena::new();
        let dag = DeclDag::from_arena(&a);
        let s = WeightedSchedule::from_arena(&a, &dag);
        assert_eq!(s.stats(), WeightedDagStats::default());
        ParallelDagExecutor::new(8)
            .execute_weighted::<()>(&s, |_, _| panic!("empty graph"))
            .unwrap();
        ParallelDagExecutor::new(8)
            .execute_weighted_with_worker::<()>(&s, |_, _, _| panic!("empty graph"))
            .unwrap();
    }

    #[test]
    fn fused_weights_bottom_levels_and_topological_order_match_baseline() {
        let mut a = GlobalArena::new();
        let sort = a.intern_sort(LevelId::ZERO);
        let names: Vec<_> = (0..12)
            .map(|i| a.intern_name_num(NameId::ANONYMOUS, i))
            .collect();
        axiom(&mut a, names[0], sort);
        let n0 = a.intern_const(names[0], &[]);
        let mut heavy = n0;
        for _ in 0..10 {
            heavy = a.intern_app(heavy, heavy);
        }
        axiom(&mut a, names[1], heavy);
        let mut cur = n0;
        for &nm in &names[2..8] {
            axiom(&mut a, nm, cur);
            cur = a.intern_const(nm, &[]);
        }
        axiom(&mut a, names[8], sort);
        let n8 = a.intern_const(names[8], &[]);
        axiom(&mut a, names[9], n8);
        axiom(&mut a, names[10], n8);
        let c9 = a.intern_const(names[9], &[]);
        let c10 = a.intern_const(names[10], &[]);
        let join = a.intern_app(c9, c10);
        axiom(&mut a, names[11], join);

        let dag = DeclDag::from_arena(&a);
        let baseline_w = baseline_compute_node_weights(&a, &dag);
        let mut baseline_bl = vec![0u64; baseline_w.len()];
        for (i, node) in dag.nodes().iter().enumerate().rev() {
            let tail = node
                .successors
                .iter()
                .map(|&j| baseline_bl[j])
                .max()
                .unwrap_or(0);
            baseline_bl[i] = baseline_w[i] + tail;
        }

        assert_eq!(compute_node_weights(&a, &dag), baseline_w);
        let s1 = WeightedSchedule::from_arena(&a, &dag);
        let s2 = WeightedSchedule::from_dag(&dag);
        assert_eq!(s1.weights(), baseline_w.as_slice());
        assert_eq!(s1.bottom_levels(), baseline_bl.as_slice());
        assert_eq!(s2.weights(), baseline_w.as_slice());
        assert_eq!(s2.bottom_levels(), baseline_bl.as_slice());
        assert_eq!(s1.stats(), s2.stats());

        let mut expected_order = Vec::new();
        let mut indeg: Vec<_> = dag.nodes().iter().map(|n| n.predecessors.len()).collect();
        let mut heap: BinaryHeap<_> = (0..dag.nodes().len())
            .filter(|&i| indeg[i] == 0)
            .map(|i| (baseline_bl[i], Reverse(i)))
            .collect();
        while let Some((_, Reverse(i))) = heap.pop() {
            expected_order.push(i);
            for &next in &dag.nodes()[i].successors {
                indeg[next] -= 1;
                if indeg[next] == 0 {
                    heap.push((baseline_bl[next], Reverse(next)));
                }
            }
        }

        let actual_order = Mutex::new(Vec::new());
        ParallelDagExecutor::new(1)
            .execute_weighted_with_worker::<()>(&s1, |i, node, worker_id| {
                assert_eq!(worker_id, 0);
                for &p in &node.predecessors {
                    assert!(actual_order.lock().unwrap().contains(&p));
                }
                actual_order.lock().unwrap().push(i);
                Ok(())
            })
            .unwrap();
        assert_eq!(actual_order.into_inner().unwrap(), expected_order);
    }

    #[test]
    fn heavy_contention_zero_lost_wakeups_across_thread_counts() {
        let a = wave_bottleneck_arena(8, 24);
        let dag = DeclDag::from_arena_checked(&a);
        let schedule = WeightedSchedule::from_arena(&a, &dag);

        for threads in [1, 2, 4, 8, 16] {
            let executor = ParallelDagExecutor::new(threads);
            for round in 0..16 {
                let done: Vec<_> = dag.nodes().iter().map(|_| AtomicBool::new(false)).collect();
                let worker_seen: Vec<_> = (0..threads).map(|_| AtomicBool::new(false)).collect();
                executor
                    .execute_weighted_with_worker::<()>(&schedule, |i, node, worker_id| {
                        assert!(worker_id < threads);
                        worker_seen[worker_id].store(true, Ordering::Relaxed);
                        for &p in &node.predecessors {
                            assert!(done[p].load(Ordering::Acquire));
                        }
                        if round % 2 == 1 && i % 5 == 0 {
                            thread::yield_now();
                        }
                        assert!(!done[i].swap(true, Ordering::AcqRel));
                        Ok(())
                    })
                    .unwrap();
                assert!(done.iter().all(|d| d.load(Ordering::Acquire)));
                if threads == 1 {
                    assert!(worker_seen[0].load(Ordering::Relaxed));
                } else {
                    assert!(worker_seen.iter().any(|s| s.load(Ordering::Relaxed)));
                }
            }
        }

        let wide_a = wave_bottleneck_arena(2, 70);
        let wide_dag = DeclDag::from_arena_checked(&wide_a);
        let wide_sched = WeightedSchedule::from_arena(&wide_a, &wide_dag);
        let done: Vec<_> = wide_dag
            .nodes()
            .iter()
            .map(|_| AtomicBool::new(false))
            .collect();
        ParallelDagExecutor::new(72)
            .execute_weighted_with_worker::<()>(&wide_sched, |i, node, worker_id| {
                assert!(worker_id < 72);
                for &p in &node.predecessors {
                    assert!(done[p].load(Ordering::Acquire));
                }
                assert!(!done[i].swap(true, Ordering::AcqRel));
                Ok(())
            })
            .unwrap();
        assert!(done.iter().all(|d| d.load(Ordering::Acquire)));
    }

    #[test]
    fn worker_ids_are_distinct_under_concurrency_and_work_on_delta_dag() {
        let a = wave_bottleneck_arena(4, 32);
        let base_id = a.num_decls() / 2;
        let delta_dag = DeclDag::from_arena_range(&a, base_id).unwrap();
        let schedule = WeightedSchedule::from_arena(&a, &delta_dag);
        let threads = 8;
        let effective = threads.min(delta_dag.nodes().len());
        let active_slots: Vec<_> = (0..effective).map(|_| AtomicBool::new(false)).collect();
        let done: Vec<_> = delta_dag
            .nodes()
            .iter()
            .map(|_| AtomicBool::new(false))
            .collect();

        ParallelDagExecutor::new(threads)
            .execute_weighted_with_worker::<()>(&schedule, |i, node, worker_id| {
                assert!(worker_id < effective);
                assert!(!active_slots[worker_id].swap(true, Ordering::AcqRel));
                for &p in &node.predecessors {
                    assert!(done[p].load(Ordering::Acquire));
                }
                thread::yield_now();
                assert!(!done[i].swap(true, Ordering::AcqRel));
                assert!(active_slots[worker_id].swap(false, Ordering::AcqRel));
                Ok(())
            })
            .unwrap();
        assert!(done.iter().all(|d| d.load(Ordering::Acquire)));

        // Error cancellation wakes any parked peers and returns Err cleanly.
        let err = ParallelDagExecutor::new(threads).execute_weighted_with_worker(
            &schedule,
            |i, _, worker_id| {
                assert!(worker_id < effective);
                if i == delta_dag.nodes().len() / 2 {
                    Err(i)
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(err, Err(delta_dag.nodes().len() / 2));
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn worker_panic_wakes_parked_peers_without_deadlock() {
        let a = wave_bottleneck_arena(4, 16);
        let dag = DeclDag::from_arena_checked(&a);
        let schedule = WeightedSchedule::from_arena(&a, &dag);
        let res = std::panic::catch_unwind(|| {
            ParallelDagExecutor::new(8).execute_weighted_with_worker::<()>(&schedule, |i, _, _| {
                if i == 10 {
                    panic!("intentional worker panic");
                }
                Ok(())
            })
        });
        assert!(res.is_err());
    }
}

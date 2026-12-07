//! Expression-weighted critical paths over atomic declaration DAG nodes.
use super::dag::{roots_of, CancelOnPanic, DagNode, DeclDag, ParallelDagExecutor};
use crate::{
    arena::intern::GlobalArena,
    types::{DeclId, ExprId, ExprTag},
};
use rustc_hash::FxHashSet;
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        Condvar, Mutex,
    },
    thread,
};

/// Count distinct reachable expression IDs separately for each scheduling unit.
/// All declarations in a mutual inductive block share one visited set.
/// Constants and projection names are references to declarations, not child expressions.
pub fn compute_node_weights(arena: &GlobalArena, dag: &DeclDag) -> Vec<u64> {
    let mut seen = FxHashSet::default();
    let mut stack = Vec::new();
    dag.nodes()
        .iter()
        .map(|node| {
            seen.clear();
            for i in node.declarations.clone() {
                roots_of(arena.get_decl(DeclId(i)), &mut stack)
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
    /// The DAG must have been constructed from this arena.
    pub fn from_arena(arena: &GlobalArena, dag: &'a DeclDag) -> Self {
        let weights = compute_node_weights(arena, dag);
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

type Priority = (u64, Reverse<usize>);

#[repr(align(64))]
struct ReadyHeap(Mutex<BinaryHeap<Priority>>);

struct Ready {
    heaps: Vec<ReadyHeap>,
    sleep: Mutex<()>,
    changed: Condvar,
}

impl Ready {
    fn take(&self, worker: usize) -> Option<usize> {
        for offset in 0..self.heaps.len() {
            let victim = (worker + offset) % self.heaps.len();
            let mut heap = self.heaps[victim].0.lock().unwrap();
            if let Some((_, Reverse(i))) = heap.pop() {
                return Some(i);
            }
        }
        None
    }

    fn wake(&self, all: bool) {
        // Pair publication with the second scan under this mutex. No heap lock
        // is held here, so a worker scanning before it sleeps cannot deadlock.
        let _gate = self.sleep.lock().unwrap();
        if all {
            self.changed.notify_all();
        } else {
            self.changed.notify_one();
        }
    }
}

// Also wake parked peers when an unwinding callback drops CancelOnPanic.
struct WakeOnExit<'a>(&'a Ready);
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
        let nodes = schedule.dag.nodes();
        if nodes.is_empty() {
            return Ok(());
        }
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
                check(i, &nodes[i])?;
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

        let mut roots_by_worker = vec![Vec::new(); threads];
        for (j, p) in roots.enumerate() {
            roots_by_worker[j % threads].push(p);
        }
        let ready = Ready {
            heaps: roots_by_worker
                .into_iter()
                .map(|v| ReadyHeap(Mutex::new(BinaryHeap::from(v))))
                .collect(),
            sleep: Mutex::new(()),
            changed: Condvar::new(),
        };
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
                        let previous = remaining.fetch_sub(completed, Ordering::AcqRel);
                        if previous == completed {
                            break;
                        }
                        completed = 0;
                    }
                    let mut guard = ready.sleep.lock().unwrap();
                    loop {
                        if cancelled.load(Ordering::Acquire)
                            || remaining.load(Ordering::Acquire) == 0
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
                if let Err(e) = check(i, &nodes[i]) {
                    if !cancelled.swap(true, Ordering::AcqRel) {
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
                    ready.heaps[worker]
                        .0
                        .lock()
                        .unwrap()
                        .extend(siblings.drain(..));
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_schedule() {
        let a = GlobalArena::new();
        let dag = DeclDag::from_arena(&a);
        let s = WeightedSchedule::from_arena(&a, &dag);
        assert_eq!(s.stats(), WeightedDagStats::default());
        ParallelDagExecutor::new(8)
            .execute_weighted::<()>(&s, |_, _| panic!("empty graph"))
            .unwrap();
    }
}

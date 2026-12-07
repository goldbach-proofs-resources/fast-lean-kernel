//! Expression-weighted critical paths over atomic declaration DAG nodes.
use super::dag::{roots_of, CancelOnPanic, DagNode, DeclDag, ParallelDagExecutor};
use crate::{
    arena::intern::GlobalArena,
    types::{DeclId, ExprId, ExprTag},
};
use crossbeam_deque::{Injector, Steal};
use rustc_hash::FxHashSet;
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
        Mutex,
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
                    | ExprTag::LitStr => {}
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
// Finishing workers publish ready siblings as a single batch without taking the
// selection lock. Every claim compares these batches with *all* waiting nodes,
// including roots and work released by other workers. Ties go to the lower DAG ID.
struct Ready {
    published: Injector<Vec<Priority>>,
    waiting: Mutex<BinaryHeap<Priority>>,
}
impl Ready {
    fn claim(&self) -> Option<usize> {
        let mut waiting = self.waiting.lock().expect("weighted ready heap");
        loop {
            match self.published.steal() {
                Steal::Success(batch) => waiting.extend(batch),
                Steal::Retry => continue,
                Steal::Empty => return waiting.pop().map(|(_, Reverse(i))| i),
            }
        }
    }
}

impl ParallelDagExecutor {
    /// Dispatch the greatest ready bottom level. Callbacks already running on
    /// different workers can complete in any order.
    pub fn execute_weighted<E: Send>(
        &self,
        schedule: &WeightedSchedule<'_>,
        check: impl Fn(usize, &DagNode) -> Result<(), E> + Sync,
    ) -> Result<(), E> {
        let nodes = schedule.dag.nodes();
        if nodes.is_empty() {
            return Ok(());
        }
        let priority = |i: usize| (schedule.bottom_levels[i], Reverse(i));
        let roots = (0..nodes.len())
            .filter(|&i| nodes[i].predecessors.is_empty())
            .map(priority)
            .collect();
        let ready = Ready {
            published: Injector::new(),
            waiting: Mutex::new(roots),
        };
        let pending: Vec<_> = nodes
            .iter()
            .map(|node| AtomicU32::new(node.predecessors.len() as u32))
            .collect();
        let remaining = AtomicUsize::new(nodes.len());
        let cancelled = AtomicBool::new(false);
        let error = Mutex::new(None);
        let work = || {
            let _guard = CancelOnPanic(&cancelled);
            while !cancelled.load(Ordering::Acquire) {
                let Some(i) = ready.claim() else {
                    if remaining.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    thread::yield_now();
                    continue;
                };
                if cancelled.load(Ordering::Acquire) {
                    break;
                }
                if let Err(e) = check(i, &nodes[i]) {
                    if !cancelled.swap(true, Ordering::AcqRel) {
                        *error.lock().expect("weighted callback error") = Some(e);
                    }
                    break;
                }
                let mut batch = Vec::new();
                for &next in &nodes[i].successors {
                    // The last predecessor acquires the writes from all preceding
                    // callbacks, then publishes them through the ready queue.
                    if pending[next].fetch_sub(1, Ordering::AcqRel) == 1 {
                        batch.push(priority(next))
                    }
                }
                if !batch.is_empty() {
                    ready.published.push(batch)
                }
                remaining.fetch_sub(1, Ordering::Release);
            }
        };
        thread::scope(|scope| {
            let _guard = CancelOnPanic(&cancelled);
            for _ in 1..self.num_threads.min(nodes.len()) {
                if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                    break;
                }
            }
            work();
        });
        match error.into_inner().expect("weighted callback error") {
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

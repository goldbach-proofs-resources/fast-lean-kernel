//! Declaration dependencies and scoped execution over an immutable arena.
use crate::arena::intern::GlobalArena;
use crate::types::{Decl, DeclId, ExprId, ExprTag, NameId};
use crossbeam_deque::{Injector, Steal, Stealer, Worker};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::thread;

#[derive(Debug)]
pub struct DagNode {
    /// Half-open arena declaration indices. An inductive block occupies one node.
    pub declarations: Range<u32>,
    pub predecessors: Vec<usize>,
    pub successors: Vec<usize>,
    /// Roots are at level zero. Leaves have critical-path height one.
    pub level: usize,
    pub height: usize,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DagStats {
    pub nodes: usize,
    pub edges: usize,
    pub levels: usize,
    pub max_width: usize,
    pub critical_path: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DuplicateName {
    pub name: NameId,
    pub first: DeclId,
    pub repeated: DeclId,
}

#[derive(Debug)]
pub struct DeclDag {
    nodes: Vec<DagNode>,
    duplicates: Vec<DuplicateName>,
    roots: Vec<usize>,
    stats: DagStats,
}

pub(super) fn roots_of(decl: &Decl, stack: &mut Vec<ExprId>) {
    match decl {
        Decl::Axiom { ty, .. } | Decl::Quot { ty, .. } => stack.push(*ty),
        Decl::Definition { ty, val, .. }
        | Decl::Theorem { ty, val, .. }
        | Decl::Opaque { ty, val, .. } => stack.extend([ty, val]),
        Decl::Inductive(i) => stack.push(i.ty),
        Decl::Constructor(c) => stack.push(c.ty),
        Decl::Recursor(r) => {
            stack.push(r.ty);
            stack.extend(r.rules.iter().map(|rule| rule.rhs));
        }
    }
}

/// The visit stamp avoids clearing the full arena-sized expression bitmap for each node.
fn scan(
    arena: &GlobalArena,
    stack: &mut Vec<ExprId>,
    marks: &mut [usize],
    node: usize,
    mut reference: impl FnMut(NameId),
) {
    while let Some(id) = stack.pop() {
        let mark = &mut marks[id.0 as usize];
        if *mark == node {
            continue;
        }
        *mark = node;
        let e = arena.get_expr(id);
        match e.tag {
            ExprTag::Const => reference(NameId(e.a)),
            ExprTag::Proj => {
                reference(NameId(e.a));
                stack.push(ExprId(e.c));
            }
            ExprTag::MData => stack.push(ExprId(e.a)),
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.extend([ExprId(e.a), ExprId(e.b)])
            }
            ExprTag::LetE => stack.extend([ExprId(e.a), ExprId(e.b), ExprId(e.c)]),
            ExprTag::Sort | ExprTag::BVar | ExprTag::LitNat | ExprTag::LitStr => {}
        }
    }
}
impl DeclDag {
    pub fn nodes(&self) -> &[DagNode] {
        &self.nodes
    }
    pub fn duplicates(&self) -> &[DuplicateName] {
        &self.duplicates
    }
    pub fn stats(&self) -> DagStats {
        self.stats
    }

    /// Names resolve against the prefix preceding the whole scheduling unit, as in the arena.
    pub fn from_arena(arena: &GlobalArena) -> Self {
        let mut spans = arena
            .inductive_blocks
            .iter()
            .filter(|s| s.recs_end > s.types_start)
            .peekable();
        let mut nodes = Vec::<DagNode>::new();
        let mut names = FxHashMap::<NameId, (usize, DeclId)>::default();
        let mut duplicates = Vec::new();
        let mut stack = Vec::new();
        let mut marks = vec![usize::MAX; arena.num_exprs()];
        let mut parents = FxHashSet::default();
        let mut widths = Vec::new();
        let mut edges = 0;
        let mut start = 0;
        while (start as usize) < arena.num_decls() {
            let end = spans
                .next_if(|s| s.types_start == start)
                .map_or(start + 1, |s| s.recs_end);
            let id = nodes.len();
            for d in start..end {
                roots_of(arena.get_decl(DeclId(d)), &mut stack);
            }
            scan(arena, &mut stack, &mut marks, id, |name| {
                if let Some((parent, _)) = names.get(&name) {
                    parents.insert(*parent);
                }
            });
            let mut predecessors: Vec<_> = parents.drain().collect();
            predecessors.sort_unstable();
            let mut level = 0;
            for &p in &predecessors {
                nodes[p].successors.push(id);
                level = level.max(nodes[p].level + 1);
            }
            for d in start..end {
                let name = arena.get_decl(DeclId(d)).name();
                let (_, first) = names.entry(name).or_insert((id, DeclId(d)));
                if first.0 != d {
                    duplicates.push(DuplicateName {
                        name,
                        first: *first,
                        repeated: DeclId(d),
                    });
                }
            }
            if widths.len() == level {
                widths.push(0)
            }
            widths[level] += 1;
            edges += predecessors.len();
            nodes.push(DagNode {
                declarations: start..end,
                predecessors,
                successors: Vec::new(),
                level,
                height: 1,
            });
            start = end;
        }
        let mut heights = vec![1; nodes.len()];
        for (id, node) in nodes.iter_mut().enumerate().rev() {
            node.height = node
                .successors
                .iter()
                .map(|&s| 1 + heights[s])
                .max()
                .unwrap_or(1);
            heights[id] = node.height;
            // Local deques are LIFO. Push the longest ready continuation last.
            node.successors
                .sort_unstable_by_key(|&s| (heights[s], Reverse(s)));
        }
        let mut roots: Vec<_> = (0..nodes.len())
            .filter(|&n| nodes[n].predecessors.is_empty())
            .collect();
        roots.sort_unstable_by_key(|&n| (Reverse(heights[n]), n));
        let stats = DagStats {
            nodes: nodes.len(),
            edges,
            levels: widths.len(),
            max_width: widths.into_iter().max().unwrap_or(0),
            critical_path: heights.into_iter().max().unwrap_or(0),
        };
        Self {
            nodes,
            duplicates,
            roots,
            stats,
        }
    }
}

pub struct ParallelDagExecutor {
    pub(super) num_threads: usize,
}

struct Run<'a> {
    dag: &'a DeclDag,
    ready: Injector<usize>,
    stealers: Vec<Stealer<usize>>,
    pending: Vec<AtomicU32>,
    remaining: AtomicUsize,
    cancelled: AtomicBool,
}
// If a callback unwinds, scoped peers must also leave their steal loops.
pub(super) struct CancelOnPanic<'a>(pub(super) &'a AtomicBool);
impl Drop for CancelOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release)
        }
    }
}
impl Run<'_> {
    fn steal(&self, worker: usize) -> Option<usize> {
        if let Steal::Success(job) = self.ready.steal() {
            return Some(job);
        }
        for step in 1..self.stealers.len() {
            if let Steal::Success(job) =
                self.stealers[(worker + step) % self.stealers.len()].steal()
            {
                return Some(job);
            }
        }
        None
    }
    fn work<E>(
        &self,
        id: usize,
        local: Worker<usize>,
        check: &(impl Fn(usize, &DagNode) -> Result<(), E> + Sync),
    ) -> Result<(), E> {
        let _guard = CancelOnPanic(&self.cancelled);
        while !self.cancelled.load(Ordering::Acquire) {
            let Some(i) = local.pop().or_else(|| self.steal(id)) else {
                if self.remaining.load(Ordering::Acquire) == 0 {
                    break;
                }
                thread::yield_now();
                continue;
            };
            if self.cancelled.load(Ordering::Acquire) {
                break;
            }
            let node = &self.dag.nodes[i];
            if let Err(e) = check(i, node) {
                self.cancelled.store(true, Ordering::Release);
                return Err(e);
            }
            for &next in &node.successors {
                // The release sequence publishes writes of *all* predecessor callbacks.
                if self.pending[next].fetch_sub(1, Ordering::AcqRel) == 1 {
                    local.push(next)
                }
            }
            self.remaining.fetch_sub(1, Ordering::Release);
        }
        Ok(())
    }
}
impl ParallelDagExecutor {
    /// A requested count of zero selects the single-thread fallback.
    pub fn new(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
        }
    }
    pub fn execute<E: Send>(
        &self,
        dag: &DeclDag,
        check: impl Fn(usize, &DagNode) -> Result<(), E> + Sync,
    ) -> Result<(), E> {
        if dag.nodes.is_empty() {
            return Ok(());
        }
        let threads = self.num_threads.min(dag.nodes.len());
        let workers: Vec<_> = (0..threads).map(|_| Worker::new_lifo()).collect();
        let run = Run {
            dag,
            ready: Injector::new(),
            stealers: workers.iter().map(Worker::stealer).collect(),
            pending: dag
                .nodes
                .iter()
                .map(|n| AtomicU32::new(n.predecessors.len() as u32))
                .collect(),
            remaining: AtomicUsize::new(dag.nodes.len()),
            cancelled: AtomicBool::new(false),
        };
        for &root in &dag.roots {
            run.ready.push(root)
        }
        let mut workers = workers.into_iter();
        let local = workers.next().expect("nonempty DAG has a worker");
        thread::scope(|scope| {
            let _guard = CancelOnPanic(&run.cancelled);
            let mut peers = Vec::new();
            for (index, worker) in workers.enumerate() {
                let (run, check) = (&run, &check);
                // On OS thread exhaustion the already-created workers and caller drain the DAG.
                match thread::Builder::new()
                    .spawn_scoped(scope, move || run.work(index + 1, worker, check))
                {
                    Ok(peer) => peers.push(peer),
                    Err(_) => break,
                }
            }
            let mut result = run.work(0, local, &check);
            for peer in peers {
                match peer.join() {
                    Ok(Err(e)) if result.is_ok() => result = Err(e),
                    Err(panic) => std::panic::resume_unwind(panic),
                    _ => {}
                }
            }
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_graph() {
        let dag = DeclDag::from_arena(&GlobalArena::new());
        assert_eq!(dag.stats(), DagStats::default());
        ParallelDagExecutor::new(0)
            .execute::<()>(&dag, |_, _| panic!("empty graph dispatched a job"))
            .unwrap();
    }
}

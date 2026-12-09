//! Declaration dependencies and scoped execution over an immutable arena.
use crate::arena::intern::{GlobalArena, WellKnownNames};
use crate::types::{Decl, DeclId, ExprId, ExprTag, KernelError, NameId};
#[cfg(feature = "native-io")]
use crossbeam_deque::{Injector, Steal, Stealer, Worker};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::ops::Range;
#[cfg(feature = "native-io")]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
#[cfg(feature = "native-io")]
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
    weights: Vec<u64>,
    duplicates: Vec<DuplicateName>,
    roots: Vec<usize>,
    stats: DagStats,
}

enum VisitSet {
    Dense(Vec<u32>),
    Sparse {
        seen: FxHashSet<ExprId>,
        cur_node: u32,
    },
}

impl VisitSet {
    #[inline]
    fn mark(&mut self, id: ExprId, node: u32) -> Result<bool, KernelError> {
        match self {
            Self::Dense(marks) => {
                let Some(slot) = marks.get_mut(id.0 as usize) else {
                    return Err(KernelError::new(
                        "INVALID_EXPR",
                        format!("ExprId({}) out of bounds in DAG scan", id.0),
                    ));
                };
                if *slot == node {
                    Ok(false)
                } else {
                    *slot = node;
                    Ok(true)
                }
            }
            Self::Sparse { seen, cur_node } => {
                if *cur_node != node {
                    seen.clear();
                    *cur_node = node;
                }
                Ok(seen.insert(id))
            }
        }
    }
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

/// The visit stamp avoids clearing the full arena-sized expression bitmap for each node,
/// while simultaneously counting distinct reachable expressions per node for fused weighting.
fn scan(
    arena: &GlobalArena,
    stack: &mut Vec<ExprId>,
    visited: &mut VisitSet,
    node: u32,
    mut reference: impl FnMut(NameId),
    mut on_lit_nat: impl FnMut(),
    mut on_lit_str: impl FnMut(),
) -> Result<u64, KernelError> {
    let mut distinct_exprs = 0u64;
    while let Some(id) = stack.pop() {
        let Some(e) = arena.expr_hot.get(id.0 as usize) else {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!("ExprId({}) out of bounds in DAG scan", id.0),
            ));
        };
        if !visited.mark(id, node)? {
            continue;
        }
        distinct_exprs += 1;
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
            ExprTag::LitNat => on_lit_nat(),
            ExprTag::LitStr => on_lit_str(),
            ExprTag::Sort | ExprTag::BVar | ExprTag::FVar => {}
        }
    }
    Ok(distinct_exprs.max(1))
}
impl DeclDag {
    pub fn nodes(&self) -> &[DagNode] {
        &self.nodes
    }
    /// Distinct reachable expression counts per DAG node, computed during DAG construction.
    pub fn weights(&self) -> &[u64] {
        &self.weights
    }
    pub fn duplicates(&self) -> &[DuplicateName] {
        &self.duplicates
    }
    pub fn stats(&self) -> DagStats {
        self.stats
    }

    /// Names resolve against the prefix preceding the whole scheduling unit, as in the arena.
    pub fn from_arena(arena: &GlobalArena) -> Self {
        Self::build(arena, false, 0).expect("full-arena DAG build at base 0 is valid")
    }

    /// Full kernel-verification DAG: includes syntactic dependencies plus implicit kernel
    /// dependencies (`LitNat` -> `Nat`, `LitStr` -> `String`/`List`/`Char`/`Nat`,
    /// `Nat.beq`/`Nat.ble` -> `Bool`, `Decl::Quot` -> `Eq` and earlier `Quot` decls).
    pub fn from_arena_checked(arena: &GlobalArena) -> Self {
        Self::build(arena, true, 0).expect("full-arena DAG build at base 0 is valid")
    }

    /// Build a full-arena DAG together with per-node distinct expression weights in one pass.
    pub fn build_with_weights(
        arena: &GlobalArena,
        include_implicit_deps: bool,
    ) -> (Self, Vec<u64>) {
        let dag = Self::build(arena, include_implicit_deps, 0)
            .expect("full-arena DAG build at base 0 is valid");
        let weights = dag.weights.clone();
        (dag, weights)
    }

    /// Build an incremental delta DAG containing ONLY declarations/inductive blocks with
    /// starting `decl_id >= base_decl_id`. Dependencies on already-verified `< base_decl_id`
    /// declarations are ignored so incremental verification does not re-scan base libraries.
    pub fn from_arena_range(arena: &GlobalArena, base_decl_id: usize) -> Result<Self, KernelError> {
        Self::build(arena, true, base_decl_id)
    }

    fn build(
        arena: &GlobalArena,
        include_implicit_deps: bool,
        base_decl_id: usize,
    ) -> Result<Self, KernelError> {
        let num_decls = arena.num_decls();
        if base_decl_id > num_decls {
            return Err(KernelError::new(
                "INVALID_BASE_DECL",
                format!("base_decl_id {base_decl_id} exceeds arena declaration count {num_decls}"),
            ));
        }
        if num_decls >= u32::MAX as usize {
            return Err(KernelError::new(
                "TOO_MANY_DECLS",
                format!("arena declaration count {num_decls} exceeds u32 index capacity"),
            ));
        }

        // Validate that `inductive_blocks` spans are well-formed, in-bounds, sorted, and
        // non-overlapping before binary searching (`partition_point`) or linear merging.
        let mut prev_span_end: u32 = 0;
        for span in &arena.inductive_blocks {
            if span.recs_end < span.types_start {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    format!(
                        "inductive block span {}..{} has recs_end < types_start",
                        span.types_start, span.recs_end
                    ),
                ));
            }
            if (span.recs_end as usize) > num_decls {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    format!(
                        "inductive block end {} exceeds arena declaration count {num_decls}",
                        span.recs_end
                    ),
                ));
            }
            if span.types_start < prev_span_end {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    format!(
                        "inductive blocks out of order or overlapping: {}..{} after previous end {prev_span_end}",
                        span.types_start, span.recs_end
                    ),
                ));
            }
            prev_span_end = span.recs_end;
        }

        let first_span_idx = if base_decl_id == 0 {
            0
        } else {
            let idx = arena
                .inductive_blocks
                .partition_point(|s| (s.types_start as usize) < base_decl_id);
            if let Some(straddling) = arena.inductive_blocks[..idx]
                .iter()
                .rev()
                .find(|s| s.recs_end > s.types_start)
            {
                if (straddling.recs_end as usize) > base_decl_id {
                    return Err(KernelError::new(
                        "INVALID_BASE_DECL",
                        format!(
                            "base_decl_id {base_decl_id} splits inductive block {}..{}",
                            straddling.types_start, straddling.recs_end
                        ),
                    ));
                }
            }
            idx
        };

        if base_decl_id == num_decls {
            return Ok(Self {
                nodes: Vec::new(),
                weights: Vec::new(),
                duplicates: Vec::new(),
                roots: Vec::new(),
                stats: DagStats::default(),
            });
        }

        let well_known = include_implicit_deps.then(|| WellKnownNames::from_arena(arena));
        let mut quot_nodes: Vec<usize> = Vec::new();
        let mut spans = arena.inductive_blocks[first_span_idx..]
            .iter()
            .filter(|s| s.recs_end > s.types_start)
            .peekable();
        let delta_decls = num_decls - base_decl_id;
        let mut nodes = Vec::<DagNode>::with_capacity(delta_decls);
        let mut weights = Vec::<u64>::with_capacity(delta_decls);
        let mut names = FxHashMap::<NameId, (usize, DeclId)>::with_capacity_and_hasher(
            delta_decls,
            Default::default(),
        );
        let mut duplicates = Vec::new();
        let mut stack = Vec::new();
        let num_exprs = arena.num_exprs();
        let mut visited = if base_decl_id == 0 || delta_decls.saturating_mul(32) >= num_exprs {
            VisitSet::Dense(vec![u32::MAX; num_exprs])
        } else {
            VisitSet::Sparse {
                seen: FxHashSet::default(),
                cur_node: u32::MAX,
            }
        };
        let mut parents = FxHashSet::default();
        let mut widths = Vec::new();
        let mut edges = 0;
        let mut start = base_decl_id as u32;
        while (start as usize) < num_decls {
            let end = if let Some(span) = spans.next_if(|s| s.types_start == start) {
                if (span.recs_end as usize) > num_decls {
                    return Err(KernelError::new(
                        "INVALID_IND_BLOCK_SPAN",
                        format!(
                            "inductive block end {} exceeds arena declaration count {num_decls}",
                            span.recs_end
                        ),
                    ));
                }
                span.recs_end
            } else {
                start + 1
            };
            let id = nodes.len();
            for d in start..end {
                roots_of(arena.get_decl(DeclId(d)), &mut stack);
            }
            let mut saw_lit_nat = false;
            let mut saw_lit_str = false;
            let mut saw_nat_cmp = false;
            let wk_nat_beq = well_known.as_ref().and_then(|w| w.nat_beq);
            let wk_nat_ble = well_known.as_ref().and_then(|w| w.nat_ble);
            let weight = scan(
                arena,
                &mut stack,
                &mut visited,
                id as u32,
                |name| {
                    if let Some((parent, _)) = names.get(&name) {
                        parents.insert(*parent);
                    }
                    if include_implicit_deps
                        && (Some(name) == wk_nat_beq || Some(name) == wk_nat_ble)
                    {
                        saw_nat_cmp = true;
                    }
                },
                || saw_lit_nat = true,
                || saw_lit_str = true,
            )?;
            if let Some(ref wk) = well_known {
                let mut add_opt = |opt: Option<NameId>| {
                    if let Some(n) = opt {
                        if let Some(&(parent, _)) = names.get(&n) {
                            parents.insert(parent);
                        }
                    }
                };
                if saw_lit_nat {
                    add_opt(wk.nat);
                }
                if saw_lit_str {
                    add_opt(wk.string);
                    add_opt(wk.string_of_list);
                    add_opt(wk.string_mk);
                    add_opt(wk.list);
                    add_opt(wk.char_);
                    add_opt(wk.char_of_nat);
                    add_opt(wk.nat);
                }
                if saw_nat_cmp {
                    add_opt(wk.bool_);
                }
                if let Decl::Quot { .. } = arena.get_decl(DeclId(start)) {
                    add_opt(wk.eq);
                    for &qn in &quot_nodes {
                        parents.insert(qn);
                    }
                    quot_nodes.push(id);
                }
            }
            let mut predecessors: Vec<_> = parents.drain().collect();
            predecessors.sort_unstable();
            let mut level = 0;
            for &p in &predecessors {
                nodes[p].successors.push(id);
                level = level.max(nodes[p].level + 1);
            }
            for d in start..end {
                let name = arena.get_decl(DeclId(d)).name();
                if base_decl_id > 0 {
                    if let Some(first_global) = arena.get_decl_id(name) {
                        if (first_global.0 as usize) < base_decl_id {
                            duplicates.push(DuplicateName {
                                name,
                                first: first_global,
                                repeated: DeclId(d),
                            });
                            continue;
                        }
                    }
                }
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
            weights.push(weight);
            start = end;
        }
        if let Some(leftover) = spans.peek() {
            return Err(KernelError::new(
                "INVALID_IND_BLOCK_SPAN",
                format!(
                    "unconsumed inductive block span {}..{} after DAG scan",
                    leftover.types_start, leftover.recs_end
                ),
            ));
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
        Ok(Self {
            nodes,
            weights,
            duplicates,
            roots,
            stats,
        })
    }
}

pub struct ParallelDagExecutor {
    #[cfg_attr(not(feature = "native-io"), allow(dead_code))]
    pub(super) num_threads: usize,
}

#[cfg(feature = "native-io")]
struct Run<'a> {
    dag: &'a DeclDag,
    ready: Injector<usize>,
    stealers: Vec<Stealer<usize>>,
    pending: Vec<AtomicU32>,
    remaining: AtomicUsize,
    cancelled: AtomicBool,
}
// If a callback unwinds, scoped peers must also leave their steal loops.
#[cfg(feature = "native-io")]
pub(super) struct CancelOnPanic<'a>(pub(super) &'a AtomicBool);
#[cfg(feature = "native-io")]
impl Drop for CancelOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::SeqCst)
        }
    }
}
#[cfg(feature = "native-io")]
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
        #[cfg(not(feature = "native-io"))]
        {
            let mut pending: Vec<u32> = dag
                .nodes
                .iter()
                .map(|n| n.predecessors.len() as u32)
                .collect();
            let mut ready: Vec<usize> = dag.roots.iter().rev().copied().collect();
            while let Some(i) = ready.pop() {
                let node = &dag.nodes[i];
                check(i, node)?;
                for &next in &node.successors {
                    pending[next] -= 1;
                    if pending[next] == 0 {
                        ready.push(next);
                    }
                }
            }
            Ok(())
        }
        #[cfg(feature = "native-io")]
        {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        ConstructorInfo, InductiveInfo, LevelId, QuotKind, RecursorInfo, RecursorRule,
    };

    fn baseline_weights(arena: &GlobalArena, dag: &DeclDag) -> Vec<u64> {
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

    fn push_axiom(a: &mut GlobalArena, name: NameId, ty: ExprId) -> DeclId {
        a.push_decl(Decl::Axiom {
            name,
            level_params: Box::default(),
            ty,
            is_unsafe: false,
        })
    }

    fn push_ind_block(a: &mut GlobalArena, base: &str, ty: ExprId) {
        let ind = a.intern_name_str(NameId::ANONYMOUS, base);
        let ctor = a.intern_name_str(ind, "mk");
        let rec = a.intern_name_str(ind, "rec");
        let c_expr = a.intern_const(ctor, &[]);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: ind,
                level_params: Box::default(),
                ty,
                num_params: 0,
                num_indices: 0,
                all: vec![ind].into(),
                ctors: vec![ctor].into(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ctor,
                level_params: Box::default(),
                ty,
                indep_ind: ind,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec,
                level_params: Box::default(),
                ty,
                all: vec![ind].into(),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: vec![RecursorRule {
                    ctor,
                    nfields: 0,
                    rhs: c_expr,
                }]
                .into(),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    #[test]
    fn empty_graph() {
        let dag = DeclDag::from_arena(&GlobalArena::new());
        assert_eq!(dag.stats(), DagStats::default());
        assert!(dag.weights().is_empty());
        assert_eq!(
            DeclDag::from_arena_range(&GlobalArena::new(), 0)
                .unwrap()
                .stats(),
            DagStats::default()
        );
        ParallelDagExecutor::new(0)
            .execute::<()>(&dag, |_, _| panic!("empty graph dispatched a job"))
            .unwrap();
    }

    #[test]
    fn from_arena_range_validates_bounds_and_atomic_inductive_blocks() {
        let mut a = GlobalArena::new();
        let sort = a.intern_sort(LevelId::ZERO);
        let n0 = a.intern_name_str(NameId::ANONYMOUS, "base0");
        push_axiom(&mut a, n0, sort); // decl 0
        push_ind_block(&mut a, "I", sort); // decls 1..4
        let n4 = a.intern_name_str(NameId::ANONYMOUS, "tail");
        push_axiom(&mut a, n4, sort); // decl 4

        assert!(DeclDag::from_arena_range(&a, 6).is_err());
        // Splitting inside inductive block 1..4 must fail.
        assert!(DeclDag::from_arena_range(&a, 2).is_err());
        assert!(DeclDag::from_arena_range(&a, 3).is_err());

        // Starting right at inductive block 1..4 succeeds.
        let dag_from_1 = DeclDag::from_arena_range(&a, 1).unwrap();
        assert_eq!(dag_from_1.nodes().len(), 2);
        assert_eq!(dag_from_1.nodes()[0].declarations, 1..4);
        assert_eq!(dag_from_1.nodes()[1].declarations, 4..5);

        // Starting right at end returns empty DAG.
        let empty = DeclDag::from_arena_range(&a, 5).unwrap();
        assert!(empty.nodes().is_empty());
        assert!(empty.weights().is_empty());
    }

    #[test]
    fn from_arena_range_ignores_base_edges_preserves_delta_and_duplicates() {
        let mut a = GlobalArena::new();
        let sort = a.intern_sort(LevelId::ZERO);
        let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let eq_n = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        push_axiom(&mut a, nat_n, sort);
        push_axiom(&mut a, eq_n, sort);

        // Create a sizeable base prefix (>128 decls) so Sparse VisitSet path is exercised.
        let mut prev_c = a.intern_const(nat_n, &[]);
        for i in 0..160u64 {
            let n = a.intern_name_num(NameId::ANONYMOUS, i);
            let ty = a.intern_app(prev_c, sort);
            push_axiom(&mut a, n, ty);
            prev_c = a.intern_const(n, &[]);
        }
        let base_decl_id = a.num_decls();

        // Delta decls:
        // node 0: d0 references base `prev_c` + LitNat(42) (both in base -> 0 predecessors!)
        let d0_n = a.intern_name_str(NameId::ANONYMOUS, "d0");
        let lit = a.intern_nat_u64(42);
        let d0_ty = a.intern_app(prev_c, lit);
        push_axiom(&mut a, d0_n, d0_ty);

        // node 1: inductive block referencing base `nat_n` and delta `d0` -> pred [0]
        let d0_c = a.intern_const(d0_n, &[]);
        let nat_c = a.intern_const(nat_n, &[]);
        let ind_ty = a.intern_app(d0_c, nat_c);
        push_ind_block(&mut a, "DeltaInd", ind_ty);

        // node 2: Quot 1 in delta (ignores Eq in base) -> pred []
        let q1_n = a.intern_name_str(NameId::ANONYMOUS, "q1");
        a.push_decl(Decl::Quot {
            name: q1_n,
            level_params: Box::default(),
            ty: sort,
            kind: QuotKind::Type,
        });

        // node 3: Quot 2 in delta -> implicit edge to node 2 (q1) + syntactic edge to DeltaInd.mk
        let q2_n = a.intern_name_str(NameId::ANONYMOUS, "q2");
        let ind_n = a.intern_name_str(NameId::ANONYMOUS, "DeltaInd");
        let ctor_n = a.intern_name_str(ind_n, "mk");
        let ctor_c = a.intern_const(ctor_n, &[]);
        a.push_decl(Decl::Quot {
            name: q2_n,
            level_params: Box::default(),
            ty: ctor_c,
            kind: QuotKind::Ctor,
        });

        // Full range from 0 must match `from_arena_checked`.
        let full_checked = DeclDag::from_arena_checked(&a);
        let full_range0 = DeclDag::from_arena_range(&a, 0).unwrap();
        assert_eq!(full_range0.nodes().len(), full_checked.nodes().len());
        assert_eq!(full_range0.weights(), full_checked.weights());
        assert_eq!(full_range0.stats(), full_checked.stats());
        assert_eq!(full_range0.roots, full_checked.roots);
        assert_eq!(full_range0.duplicates(), full_checked.duplicates());

        // Delta range from `base_decl_id`.
        let delta = DeclDag::from_arena_range(&a, base_decl_id).unwrap();
        assert_eq!(delta.nodes().len(), 4);
        assert_eq!(
            delta.nodes()[0].declarations,
            (base_decl_id as u32)..(base_decl_id as u32 + 1)
        );
        assert_eq!(delta.nodes()[0].predecessors, Vec::<usize>::new());
        assert_eq!(delta.nodes()[1].predecessors, vec![0]);
        assert_eq!(delta.nodes()[2].predecessors, Vec::<usize>::new());
        assert_eq!(delta.nodes()[3].predecessors, vec![1, 2]);
        assert_eq!(delta.weights(), baseline_weights(&a, &delta).as_slice());
        assert!(delta.duplicates().is_empty());

        // Duplicate detection: redeclaring a base name AND redeclaring a delta name.
        push_axiom(&mut a, nat_n, sort);
        push_axiom(&mut a, d0_n, sort);
        let delta_dup = DeclDag::from_arena_range(&a, base_decl_id).unwrap();
        assert_eq!(
            delta_dup.duplicates(),
            &[
                DuplicateName {
                    name: nat_n,
                    first: DeclId(0),
                    repeated: DeclId((a.num_decls() - 2) as u32),
                },
                DuplicateName {
                    name: d0_n,
                    first: DeclId(base_decl_id as u32),
                    repeated: DeclId((a.num_decls() - 1) as u32),
                },
            ]
        );
    }

    #[test]
    fn fused_weights_match_baseline_across_shapes() {
        let mut a = GlobalArena::new();
        let sort = a.intern_sort(LevelId::ZERO);
        let mut refs = Vec::new();
        let mut seed = 123456789u64;
        for i in 0..250u64 {
            let mut body = sort;
            if i > 0 {
                for _ in 0..3 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let p = (seed >> 32) as usize % (i as usize);
                    body = a.intern_app(body, refs[p]);
                }
            }
            let n = a.intern_name_num(NameId::ANONYMOUS, i);
            a.push_decl(Decl::Theorem {
                name: n,
                level_params: Box::default(),
                ty: sort,
                val: body,
                all: Box::default(),
            });
            refs.push(a.intern_const(n, &[]));
        }
        push_ind_block(&mut a, "Blk", refs[249]);

        for include_implicit in [false, true] {
            let (dag, weights) = DeclDag::build_with_weights(&a, include_implicit);
            let expected = baseline_weights(&a, &dag);
            assert_eq!(weights, expected);
            assert_eq!(dag.weights(), expected.as_slice());
        }
    }

    #[test]
    fn issue270_dag_scan_invalid_expr_returns_err() {
        // Dense VisitSet path (`base_decl_id == 0`):
        let mut a = GlobalArena::new();
        let bad_n = a.intern_name_str(NameId::ANONYMOUS, "BadAx");
        push_axiom(&mut a, bad_n, ExprId(999_999));
        let err = DeclDag::from_arena_range(&a, 0)
            .expect_err("out-of-bounds ExprId in dense DAG scan must return Err(INVALID_EXPR)");
        assert_eq!(err.code, "INVALID_EXPR", "err={err:?}");

        // Sparse VisitSet path (`base_decl_id > 0` and `delta_decls * 32 < num_exprs`):
        let mut b = GlobalArena::new();
        let sort = b.intern_sort(LevelId::ZERO);
        let mut acc = sort;
        for _ in 0..128 {
            acc = b.intern_app(acc, sort);
        }
        let ok_n = b.intern_name_str(NameId::ANONYMOUS, "OkBase");
        push_axiom(&mut b, ok_n, acc);
        let base_id = b.num_decls();
        let bad_delta_n = b.intern_name_str(NameId::ANONYMOUS, "BadDelta");
        push_axiom(&mut b, bad_delta_n, ExprId(999_999));
        let err_sparse = DeclDag::from_arena_range(&b, base_id)
            .expect_err("out-of-bounds ExprId in sparse DAG scan must return Err(INVALID_EXPR)");
        assert_eq!(err_sparse.code, "INVALID_EXPR", "err={err_sparse:?}");
    }

    #[test]
    fn issue270_dag_unsorted_or_overlapping_inductive_blocks_returns_err() {
        let mut a = GlobalArena::new();
        let sort = a.intern_sort(LevelId::ZERO);
        push_ind_block(&mut a, "IndA", sort); // decls 0..3
        push_ind_block(&mut a, "IndB", sort); // decls 3..6
        // Swap spans so `inductive_blocks` is unsorted!
        a.inductive_blocks.swap(0, 1);
        let err = DeclDag::from_arena_range(&a, 0)
            .expect_err("unsorted inductive_blocks must return Err(INVALID_IND_BLOCK_SPAN)");
        assert_eq!(err.code, "INVALID_IND_BLOCK_SPAN", "err={err:?}");

        // Overlapping spans:
        a.inductive_blocks.swap(0, 1);
        a.inductive_blocks[1].types_start = 2;
        let err_overlap = DeclDag::from_arena_range(&a, 0)
            .expect_err("overlapping inductive_blocks must return Err(INVALID_IND_BLOCK_SPAN)");
        assert_eq!(err_overlap.code, "INVALID_IND_BLOCK_SPAN", "err={err_overlap:?}");
    }
}

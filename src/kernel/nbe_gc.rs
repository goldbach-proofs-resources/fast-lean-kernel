//! Invocation-local tracing and stable-handle reuse for transient NbE nodes.
//!
//! Collection runs only between evaluator states, never while Rust locals hold
//! unregistered handles. Nodes predating the invocation are protected without
//! rescanning them. A write journal traces mutated prefix thunks, the only way
//! an old node can acquire references to nodes allocated by this invocation.
//! Invocation-local `level_buf` universe slices are compacted and content-deduplicated
//! while preserving the caller's prefix; expression IDs are not reclaimed. Cold
//! BigUint slots follow the same invocation boundary and are traced through values/frames.

use super::*;
use crate::arena::scratch::TypedBumpMark;
use rustc_hash::FxHashSet;

enum Root {
    Val(ValId),
    Env(EnvId),
    Spine(SpineId),
}

#[cfg(test)]
#[derive(Debug)]
pub(super) struct CollectionSample {
    pub prefix_protected: usize,
    pub prefix_scanned: usize,
    pub suffix_slots: usize,
    pub live_slots: usize,
    pub used_limb_bytes_before: u64,
}

#[cfg(test)]
thread_local! {
    static SAMPLES: std::cell::RefCell<Vec<CollectionSample>> = const { std::cell::RefCell::new(Vec::new()) };
    static NODE_ONLY_REFERENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) fn node_only_reference(enabled: bool) {
    NODE_ONLY_REFERENCE.with(|v| v.set(enabled));
}

const MIN_BIG_BUDGET: u64 = 8 * 1024 * 1024;
const MIN_LEVEL_BUDGET: usize = 65_536;

#[cfg(test)]
pub(super) fn take_samples() -> Vec<CollectionSample> {
    SAMPLES.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

pub(super) struct Collector {
    floor: TypedBumpMark,
    big_floor: usize,
    level_floor: usize,
    last: u64,
    budget: u64,
    mutation_start: usize,
    last_big_bytes: u64,
    big_budget: u64,
    last_level_len: usize,
    level_budget: usize,
}

impl Collector {
    pub(super) fn new(tc: &TcState<'_>) -> Self {
        let level_len = tc.scratch.level_buf.len();
        Self {
            floor: tc.nbe.mark(),
            big_floor: tc.scratch.big_nats.len(),
            level_floor: level_len,
            last: tc.nbe.allocations(),
            budget: 65_536,
            mutation_start: tc.nbe.mutation_mark(),
            last_big_bytes: tc.scratch.big_nat_allocated_bytes,
            big_budget: MIN_BIG_BUDGET,
            last_level_len: level_len,
            level_budget: MIN_LEVEL_BUDGET,
        }
    }

    #[inline]
    pub(super) fn due(&self, tc: &TcState<'_>) -> bool {
        let nodes_due = tc.nbe.allocations().wrapping_sub(self.last) >= self.budget;
        let bytes_due = tc.scratch.big_nat_allocated_bytes.wrapping_sub(self.last_big_bytes) >= self.big_budget;
        let levels_due = tc.scratch.level_buf.len().saturating_sub(self.last_level_len) >= self.level_budget;
        #[cfg(test)]
        let bytes_due = bytes_due && !NODE_ONLY_REFERENCE.with(|v| v.get());
        #[cfg(test)]
        let levels_due = levels_due && !NODE_ONLY_REFERENCE.with(|v| v.get());
        nodes_due || bytes_due || levels_due
    }

    #[cold]
    #[inline(never)]
    pub(super) fn collect(
        &mut self,
        tc: &mut TcState<'_>,
        state: &mut EvalState,
        frames: &mut [WhnfFrame],
        fvars: &GenMap<u64, ValId>,
        closed: &GenMap<u64, ValId>,
    ) {
        let mut vals = vec![false; tc.nbe.vals.len() - self.floor.vals];
        let mut envs = vec![false; tc.nbe.envs.len() - self.floor.envs];
        let mut spines = vec![false; tc.nbe.spines.len() - self.floor.spines];
        let mut bigs = vec![false; tc.scratch.big_nats.len() - self.big_floor];
        #[cfg(test)]
        let limb_bytes_before = tc.scratch.big_nats.iter().map(|n| n.bits().div_ceil(64) * 8).sum();
        let mut pending = Vec::new();
        // An unchanged prefix can only refer to older prefix nodes. Trace the
        // current payload of every old value written since this invocation,
        // including writes propagated by nested evaluators. Prefix links are
        // not followed: each changed prefix value is an independent root.
        // Deduplicate mutated prefix IDs so level-slice relocation rewrites each once.
        let mut mutated_prefix: Vec<ValId> = Vec::new();
        let prefix_writes = tc.nbe.prefix_writes_since(self.mutation_start);
        if !prefix_writes.is_empty() {
            let mut seen_prefix: FxHashSet<ValId> = FxHashSet::default();
            for &id in prefix_writes {
                if (id.0 as usize) < self.floor.vals && seen_prefix.insert(id) {
                    mutated_prefix.push(id);
                    trace_value(tc.nbe.get_val(id), &mut pending, &mut bigs, self.big_floor);
                }
            }
        }
        match &*state {
            EvalState::EvalExpr { env, spine, .. } => {
                pending.push(Root::Env(*env));
                pending.push(Root::Spine(*spine));
            }
            EvalState::ApplySpine { val, spine, .. } => {
                pending.push(Root::Val(*val));
                pending.push(Root::Spine(*spine));
            }
            EvalState::ApplyConst { spine, .. } | EvalState::DeltaUnfold { spine, .. } => {
                pending.push(Root::Spine(*spine));
            }
            EvalState::ReturnVal(val) => pending.push(Root::Val(*val)),
        }
        for frame in frames.iter() {
            match frame {
                WhnfFrame::MemoThunk { thunk_val, spine, .. } => {
                    pending.push(Root::Val(*thunk_val));
                    pending.push(Root::Spine(*spine));
                }
                WhnfFrame::MemoFVar { spine, .. }
                | WhnfFrame::MemoClosedExpr { spine, .. }
                | WhnfFrame::ReduceProj { spine, .. }
                | WhnfFrame::StringExpandProj { spine, .. } => {
                    pending.push(Root::Spine(*spine));
                }
                WhnfFrame::NatSucc { .. } => {}
                WhnfFrame::NatBinOp1 { other_arg, .. } => {
                    pending.push(Root::Val(*other_arg));
                }
                WhnfFrame::NatBinOp2 { first_val, first_nat, .. } => {
                    pending.push(Root::Val(*first_val));
                    if let NatArg::Big(id) = first_nat {
                        mark_big(&mut bigs, self.big_floor, *id);
                    }
                }
                WhnfFrame::QuotReduce { .. }
                | WhnfFrame::RecursorMajor { .. }
                | WhnfFrame::StringExpandRec { .. } => {}
            }
        }
        // Frames borrow ValSliceRefs from this stack buffer. Include the whole
        // live buffer, including any slices owned by suspended outer evaluators.
        pending.extend(tc.scratch.val_buf.iter().copied().map(Root::Val));
        pending.extend(fvars.values_current().copied().map(Root::Val));
        pending.extend(closed.values_current().copied().map(Root::Val));
        while let Some(root) = pending.pop() {
            match root {
                Root::Val(id) => {
                    if (id.0 as usize) < self.floor.vals { continue; }
                    if std::mem::replace(&mut vals[id.0 as usize - self.floor.vals], true) { continue; }
                    trace_value(tc.nbe.get_val(id), &mut pending, &mut bigs, self.big_floor);
                }
                Root::Env(id) => {
                    if id == EMPTY_ENV || (id.0 as usize) < self.floor.envs { continue; }
                    if std::mem::replace(&mut envs[id.0 as usize - self.floor.envs], true) { continue; }
                    let frame = tc.nbe.get_env(id);
                    pending.push(Root::Val(frame.val));
                    pending.push(Root::Env(frame.prev));
                }
                Root::Spine(id) => {
                    if id == EMPTY_SPINE || (id.0 as usize) < self.floor.spines { continue; }
                    if std::mem::replace(&mut spines[id.0 as usize - self.floor.spines], true) { continue; }
                    let frame = tc.nbe.get_spine(id);
                    pending.push(Root::Val(frame.arg));
                    pending.push(Root::Spine(frame.prev));
                }
            }
        }
        // Rebuild each free set, including holes left from a previous collection.
        // Handles of live nodes never change, preserving thunk and cache identity.
        tc.nbe.reuse_slots().vals.clear();
        tc.nbe.reuse_slots().envs.clear();
        tc.nbe.reuse_slots().spines.clear();
        for (i, live) in vals.iter().enumerate() {
            if !live {
                let i = i + self.floor.vals;
                *tc.nbe.vals.get_mut(i as u32) = NbeVal::Sort(LevelId::ZERO);
                tc.nbe.reuse_slots().vals.push(i as u32);
            }
        }
        for (i, live) in envs.iter().enumerate() {
            if !live {
                let i = i + self.floor.envs;
                *tc.nbe.envs.get_mut(i as u32) = NbeEnvFrame { prev: EMPTY_ENV, ..NbeEnvFrame::default() };
                tc.nbe.reuse_slots().envs.push(i as u32);
            }
        }
        for (i, live) in spines.iter().enumerate() {
            if !live {
                let i = i + self.floor.spines;
                *tc.nbe.spines.get_mut(i as u32) = NbeSpine { prev: EMPTY_SPINE, ..NbeSpine::default() };
                tc.nbe.reuse_slots().spines.push(i as u32);
            }
        }
        tc.scratch.big_nat_free.clear();
        for (i, live) in bigs.iter().enumerate() {
            if !live {
                let i = i + self.big_floor;
                // Release the limbs as well as recycling the cold handle.
                tc.scratch.big_nats[i] = BigUint::default();
                tc.scratch.big_nat_free.push(i as u32);
            }
        }
        // Compact and content-deduplicate invocation-local `level_buf` slices while
        // preserving `level_buf[..self.level_floor]` untouched for enclosing callers.
        if tc.scratch.level_buf.len() > self.level_floor {
            let new_suffix = {
                let old_buf = &tc.scratch.level_buf;
                let mut new_suffix: Vec<LevelId> = Vec::new();
                let mut dedup: FxHashMap<&[LevelId], LevelSliceRef> = FxHashMap::default();
                relocate_eval_state(
                    state,
                    self.level_floor,
                    old_buf,
                    &mut new_suffix,
                    &mut dedup,
                );
                for frame in frames.iter_mut() {
                    relocate_frame(
                        frame,
                        self.level_floor,
                        old_buf,
                        &mut new_suffix,
                        &mut dedup,
                    );
                }
                for &id in &mutated_prefix {
                    relocate_val(
                        tc.nbe.vals.get_mut(id.0),
                        self.level_floor,
                        old_buf,
                        &mut new_suffix,
                        &mut dedup,
                    );
                }
                for (i, &live) in vals.iter().enumerate() {
                    if live {
                        let id = (i + self.floor.vals) as u32;
                        relocate_val(
                            tc.nbe.vals.get_mut(id),
                            self.level_floor,
                            old_buf,
                            &mut new_suffix,
                            &mut dedup,
                        );
                    }
                }
                new_suffix
            };
            tc.scratch.level_buf.truncate(self.level_floor);
            tc.scratch.level_buf.extend_from_slice(&new_suffix);
        }
        let live = vals.iter().filter(|&&x| x).count()
            + envs.iter().filter(|&&x| x).count()
            + spines.iter().filter(|&&x| x).count();
        #[cfg(test)]
        SAMPLES.with(|s| s.borrow_mut().push(CollectionSample {
            prefix_protected: self.floor.vals + self.floor.envs + self.floor.spines,
            prefix_scanned: tc.nbe.prefix_writes_since(self.mutation_start).iter()
                .filter(|id| (id.0 as usize) < self.floor.vals).count(),
            suffix_slots: vals.len() + envs.len() + spines.len(),
            live_slots: live,
            used_limb_bytes_before: limb_bytes_before,
        }));
        self.budget = 65_536.max((live as u64).saturating_mul(2));
        // Live cold values can be large even when there are very few nodes.
        // Account for their payload in allocation pressure, independently of
        // the node budget. Do not count the suspended caller's protected data.
        let live_big_bytes = tc.scratch.big_nats[self.big_floor..].iter()
            .map(|n| n.bits().div_ceil(64).saturating_mul(8)).sum::<u64>();
        self.big_budget = MIN_BIG_BUDGET.max(live_big_bytes.saturating_mul(2));
        self.last_big_bytes = tc.scratch.big_nat_allocated_bytes;
        let live_levels = tc.scratch.level_buf.len().saturating_sub(self.level_floor);
        self.level_budget = MIN_LEVEL_BUDGET.max(live_levels.saturating_mul(2));
        self.last_level_len = tc.scratch.level_buf.len();
        self.last = tc.nbe.allocations();
    }
}

#[inline]
fn relocate_level_slice<'a>(
    slice: &mut LevelSliceRef,
    level_floor: usize,
    old_buf: &'a [LevelId],
    new_suffix: &mut Vec<LevelId>,
    dedup: &mut FxHashMap<&'a [LevelId], LevelSliceRef>,
) {
    if slice.len == 0 || (slice.start as usize) < level_floor {
        return;
    }
    let s = slice.start as usize;
    let content = &old_buf[s..s + slice.len as usize];
    if let Some(&existing) = dedup.get(content) {
        *slice = existing;
    } else {
        let new_start = u32::try_from(level_floor + new_suffix.len())
            .expect("ScratchArena::level_buf overflow after compaction");
        let new_ref = LevelSliceRef {
            start: new_start,
            len: slice.len,
        };
        new_suffix.extend_from_slice(content);
        dedup.insert(content, new_ref);
        *slice = new_ref;
    }
}

fn relocate_eval_state<'a>(
    state: &mut EvalState,
    level_floor: usize,
    old_buf: &'a [LevelId],
    new_suffix: &mut Vec<LevelId>,
    dedup: &mut FxHashMap<&'a [LevelId], LevelSliceRef>,
) {
    match state {
        EvalState::EvalExpr { lp, la, .. } => {
            relocate_level_slice(lp, level_floor, old_buf, new_suffix, dedup);
            relocate_level_slice(la, level_floor, old_buf, new_suffix, dedup);
        }
        EvalState::ApplyConst { const_ls, .. } | EvalState::DeltaUnfold { const_ls, .. } => {
            relocate_level_slice(const_ls, level_floor, old_buf, new_suffix, dedup);
        }
        EvalState::ApplySpine { .. } | EvalState::ReturnVal(_) => {}
    }
}

fn relocate_frame<'a>(
    frame: &mut WhnfFrame,
    level_floor: usize,
    old_buf: &'a [LevelId],
    new_suffix: &mut Vec<LevelId>,
    dedup: &mut FxHashMap<&'a [LevelId], LevelSliceRef>,
) {
    match frame {
        WhnfFrame::NatSucc { const_ls, .. }
        | WhnfFrame::NatBinOp1 { const_ls, .. }
        | WhnfFrame::NatBinOp2 { const_ls, .. }
        | WhnfFrame::QuotReduce { const_ls, .. }
        | WhnfFrame::RecursorMajor { const_ls, .. }
        | WhnfFrame::StringExpandRec { const_ls, .. } => {
            relocate_level_slice(const_ls, level_floor, old_buf, new_suffix, dedup);
        }
        WhnfFrame::MemoThunk { .. }
        | WhnfFrame::MemoFVar { .. }
        | WhnfFrame::MemoClosedExpr { .. }
        | WhnfFrame::ReduceProj { .. }
        | WhnfFrame::StringExpandProj { .. } => {}
    }
}

fn relocate_val<'a>(
    val: &mut NbeVal,
    level_floor: usize,
    old_buf: &'a [LevelId],
    new_suffix: &mut Vec<LevelId>,
    dedup: &mut FxHashMap<&'a [LevelId], LevelSliceRef>,
) {
    match val {
        NbeVal::Lam {
            level_params,
            level_args,
            ..
        }
        | NbeVal::Pi {
            level_params,
            level_args,
            ..
        }
        | NbeVal::Thunk {
            level_params,
            level_args,
            ..
        } => {
            relocate_level_slice(level_params, level_floor, old_buf, new_suffix, dedup);
            relocate_level_slice(level_args, level_floor, old_buf, new_suffix, dedup);
        }
        NbeVal::ConstLazy { levels, .. } => {
            relocate_level_slice(levels, level_floor, old_buf, new_suffix, dedup);
        }
        NbeVal::Sort(_)
        | NbeVal::NeutralFVar { .. }
        | NbeVal::NeutralBVar { .. }
        | NbeVal::NeutralProj { .. }
        | NbeVal::LitNatSmall(_)
        | NbeVal::LitNatBig(_)
        | NbeVal::LitStr(_) => {}
    }
}

fn mark_big(bigs: &mut [bool], floor: usize, id: u32) {
    if (id as usize) >= floor { bigs[id as usize - floor] = true; }
}

fn trace_value(value: &NbeVal, pending: &mut Vec<Root>, bigs: &mut [bool], big_floor: usize) {
    match value {
        NbeVal::Lam { env, .. } | NbeVal::Pi { env, .. }
        | NbeVal::Thunk { env, .. } => pending.push(Root::Env(*env)),
        NbeVal::ConstLazy { spine, .. } | NbeVal::NeutralFVar { spine, .. }
        | NbeVal::NeutralBVar { spine, .. } => pending.push(Root::Spine(*spine)),
        NbeVal::NeutralProj { struct_val, spine, .. } => {
            pending.push(Root::Val(*struct_val));
            pending.push(Root::Spine(*spine));
        }
        NbeVal::LitNatBig(id) => mark_big(bigs, big_floor, *id),
        NbeVal::Sort(_) | NbeVal::LitNatSmall(_) | NbeVal::LitStr(_) => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;

    #[test]
    fn large_prefix_small_live_suffix_collection_cost() {
        let arena = GlobalArena::new();
        let mut tc = TcState::new(&arena);
        for _ in 0..1_000_000 { tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO)); }
        let previous = tc.nbe.begin_reuse_scope();
        let mut gc = Collector::new(&tc);
        let root = tc.nbe.alloc_val(NbeVal::LitNatSmall(7));
        let cache = GenMap::with_capacity_pow2(1 << 18); // Empty maps must not be scanned.
        take_samples();
        for _ in 0..4 {
            for _ in 0..65_536 { tc.nbe.alloc_val(NbeVal::LitNatSmall(99)); }
            assert!(gc.due(&tc));
            let mut state = EvalState::ReturnVal(root);
            gc.collect(&mut tc, &mut state, &mut [], &cache, &cache);
            assert!(matches!(tc.nbe.get_val(root), NbeVal::LitNatSmall(7)));
        }
        let samples = take_samples();
        assert_eq!(samples.len(), 4);
        for sample in &samples {
            assert_eq!(sample.prefix_protected, 1_000_000);
            assert_eq!(sample.prefix_scanned, 0);
            assert_eq!(sample.live_slots, 1);
            assert!(sample.suffix_slots <= 65_537);
        }
        println!("SMALL_LIVE_SUFFIX collections={} samples={samples:?}", samples.len());
        tc.nbe.end_reuse_scope(previous);
    }

    #[test]
    fn nested_writes_to_outer_prefix_survive_both_collectors() {
        let arena = GlobalArena::new();
        let mut tc = TcState::new(&arena);
        let prefix = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
        let outer_scope = tc.nbe.begin_reuse_scope();
        let mut outer = Collector::new(&tc);
        let outer_local = tc.nbe.alloc_val(NbeVal::LitNatSmall(17));
        let inner_scope = tc.nbe.begin_reuse_scope();
        let mut inner = Collector::new(&tc);
        let value = tc.nbe.alloc_val(NbeVal::LitNatSmall(23));
        let frame = tc.nbe.alloc_env(NbeEnvFrame { val: value, prev: EMPTY_ENV, len: 1 });
        *tc.nbe.get_val_mut(prefix) = NbeVal::Thunk {
            expr: ExprId(0), env: frame, level_params: EMPTY_LEVEL_SLICE, level_args: EMPTY_LEVEL_SLICE,
        };
        let cache = GenMap::with_capacity_pow2(16);
        let mut inner_state = EvalState::ReturnVal(outer_local);
        inner.collect(&mut tc, &mut inner_state, &mut [], &cache, &cache);
        assert!(!tc.nbe.reuse_slots().vals.contains(&value.0));
        tc.nbe.end_reuse_scope(inner_scope);
        for _ in 0..2 {
            let mut outer_state = EvalState::ReturnVal(outer_local);
            outer.collect(&mut tc, &mut outer_state, &mut [], &cache, &cache);
            assert!(!tc.nbe.reuse_slots().vals.contains(&value.0));
            assert!(!tc.nbe.reuse_slots().envs.contains(&frame.0));
        }
        assert!(matches!(tc.nbe.get_val(value), NbeVal::LitNatSmall(23)));
        tc.nbe.end_reuse_scope(outer_scope);
        assert_eq!(tc.nbe.mutation_mark(), 0);
    }

    #[test]
    fn traces_mutated_prefix_closures_caches_frames_and_reused_handles() {
        let arena = GlobalArena::new();
        let mut tc = TcState::new(&arena);
        let prefix = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
        let previous = tc.nbe.begin_reuse_scope();
        let mut gc = Collector::new(&tc);
        let env_value = tc.nbe.alloc_val(NbeVal::Sort(LevelId(1)));
        let env = tc.nbe.alloc_env(NbeEnvFrame { val: env_value, prev: EMPTY_ENV, len: 1 });
        // A suspended caller's thunk can be forced to reference newer nodes.
        *tc.nbe.get_val_mut(prefix) = NbeVal::Thunk {
            expr: ExprId(0), env, level_params: EMPTY_LEVEL_SLICE, level_args: EMPTY_LEVEL_SLICE,
        };
        let arg = tc.nbe.alloc_val(NbeVal::Sort(LevelId(2)));
        let spine = tc.nbe.alloc_spine(NbeSpine { arg, prev: EMPTY_SPINE });
        let projected = tc.nbe.alloc_val(NbeVal::NeutralProj {
            struct_name: NameId::ANONYMOUS, field_idx: 0, struct_val: prefix, spine,
        });
        let cached = tc.nbe.alloc_val(NbeVal::Sort(LevelId(3)));
        let in_frame = tc.nbe.alloc_val(NbeVal::Sort(LevelId(4)));
        let buffered = tc.nbe.alloc_val(NbeVal::Sort(LevelId(6)));
        let dead = tc.nbe.alloc_val(NbeVal::Sort(LevelId(5)));
        let dead_env = tc.nbe.alloc_env(NbeEnvFrame { val: dead, prev: EMPTY_ENV, len: 1 });
        let dead_spine = tc.nbe.alloc_spine(NbeSpine { arg: dead, prev: EMPTY_SPINE });
        tc.scratch.val_buf.push(buffered);
        let mut frames = vec![WhnfFrame::NatBinOp1 {
            op: NativeNatBinOp::Add, name: NameId::ANONYMOUS, const_ls: EMPTY_LEVEL_SLICE,
            other_arg: in_frame, arg1_first: false, trailing: ValSliceRef { start: 0, len: 1 }, prev_delta: DeltaMode::Off,
        }];
        let mut closed = GenMap::with_capacity_pow2(16);
        closed.insert(closed_memo_key(ExprId(1), DeltaMode::Off), dead);
        closed.clear_o1();
        closed.insert(closed_memo_key(ExprId(0), DeltaMode::Off), cached);
        let mut state = EvalState::ReturnVal(projected);
        gc.collect(&mut tc, &mut state, &mut frames, &GenMap::with_capacity_pow2(16), &closed);
        assert_eq!(tc.nbe.reuse_slots().vals, vec![dead.0]);
        assert_eq!(tc.nbe.reuse_slots().envs, vec![dead_env.0]);
        assert_eq!(tc.nbe.reuse_slots().spines, vec![dead_spine.0]);
        let before = tc.nbe.mark();
        assert_eq!(tc.nbe.alloc_val(NbeVal::Sort(LevelId(6))), dead);
        assert_eq!(tc.nbe.alloc_env(NbeEnvFrame { val: arg, prev: env, len: 2 }), dead_env);
        assert_eq!(tc.nbe.alloc_spine(NbeSpine { arg, prev: spine }), dead_spine);
        assert_eq!(tc.nbe.mark(), before);
        assert!(matches!(tc.nbe.get_val(env_value), NbeVal::Sort(LevelId(1))));
        assert_eq!(tc.nbe.get_spine(spine).arg, arg);
        tc.nbe.end_reuse_scope(previous);
        assert!(tc.nbe.reuse_slots().vals.is_empty());
    }

    #[test]
    fn cold_nat_roots_release_limbs_and_reuse_without_crossing_nested_floors() {
        let arena = GlobalArena::new();
        let mut tc = TcState::new(&arena);
        let large = BigUint::from(1u64) << 128usize;
        let prefix = tc.scratch.alloc_big_nat(large.clone());
        let mut gc = Collector::new(&tc);
        let value = alloc_big_nat_val(&mut tc, large.clone() + 1u64);
        let framed = tc.scratch.alloc_big_nat(large.clone() + 2u64);
        let unused = tc.scratch.alloc_big_nat(large.clone() + 3u64);
        let first_val = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
        let mut frames = [WhnfFrame::NatBinOp2 {
            op: NativeNatBinOp::Add, name: NameId::ANONYMOUS,
            const_ls: EMPTY_LEVEL_SLICE, first_nat: NatArg::Big(framed),
            first_val, arg1_first: true, trailing: EMPTY_VAL_SLICE,
            prev_delta: DeltaMode::Off,
        }];
        let mut state = EvalState::ReturnVal(value);
        gc.collect(&mut tc, &mut state, &mut frames,
            &GenMap::with_capacity_pow2(16), &GenMap::with_capacity_pow2(16));
        assert_eq!(tc.scratch.big_nat_free, vec![unused]);
        assert_eq!(tc.scratch.big_nats[prefix as usize], large);
        assert_eq!(tc.scratch.big_nats[framed as usize], large.clone() + 2u64);
        assert_eq!(tc.scratch.big_nats[unused as usize].bits(), 0);
        let mark = tc.scratch.big_nats.len();
        let suspended = std::mem::take(&mut tc.scratch.big_nat_free);
        let inner = tc.scratch.alloc_big_nat(large.clone());
        assert_eq!(inner as usize, mark);
        tc.scratch.big_nats.truncate(mark);
        tc.scratch.big_nat_free = suspended;
        assert_eq!(tc.scratch.alloc_big_nat(large.clone() + 4u64), unused);
        assert_eq!(tc.scratch.big_nats.len(), mark);
        assert!(matches!(tc.nbe.get_val(value), NbeVal::LitNatBig(id)
            if tc.scratch.big_nats[*id as usize] == large + 1u64));
    }

    #[test]
    fn nested_reuse_scopes_do_not_allocate_below_inner_rollback_mark() {
        let arena = GlobalArena::new();
        let mut tc = TcState::new(&arena);
        let outer = tc.nbe.begin_reuse_scope();
        let mut gc = Collector::new(&tc);
        let root = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
        let dead = tc.nbe.alloc_val(NbeVal::Sort(LevelId(1)));
        let mut state = EvalState::ReturnVal(root);
        gc.collect(&mut tc, &mut state, &mut [], &GenMap::with_capacity_pow2(16), &GenMap::with_capacity_pow2(16));
        let mark = tc.nbe.mark();
        let inner = tc.nbe.begin_reuse_scope();
        let inside = tc.nbe.alloc_val(NbeVal::Sort(LevelId(2)));
        assert_eq!(inside.0 as usize, mark.vals);
        tc.nbe.end_reuse_scope(inner);
        tc.nbe.rollback(mark);
        assert_eq!(tc.nbe.alloc_val(NbeVal::Sort(LevelId(3))), dead);
        tc.nbe.end_reuse_scope(outer);
    }

    #[test]
    fn level_buf_compacts_deduplicates_and_preserves_prefix_and_roots() {
        let arena = GlobalArena::new();
        let mut tc = TcState::new(&arena);
        let prefix_slice = push_level_slice(&mut tc.scratch.level_buf, &[LevelId(11), LevelId(12)]);
        let prefix_val = tc.nbe.alloc_val(NbeVal::ConstLazy {
            name: NameId::ANONYMOUS,
            levels: prefix_slice,
            spine: EMPTY_SPINE,
        });
        let mutated_prefix = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));

        let scope = tc.nbe.begin_reuse_scope();
        let mut gc = Collector::new(&tc);
        // Push many dead slices to trigger level budget pressure.
        for i in 0..70_000u32 {
            let _ = push_level_slice(&mut tc.scratch.level_buf, &[LevelId(i), LevelId(i + 1)]);
        }
        assert!(gc.due(&tc));

        // Allocate live suffix slices with duplicate contents across state, frames, values, and mutated prefix.
        let s_dup1 = push_level_slice(&mut tc.scratch.level_buf, &[LevelId(100), LevelId(200)]);
        let s_dup2 = push_level_slice(&mut tc.scratch.level_buf, &[LevelId(100), LevelId(200)]);
        let s_frame = push_level_slice(&mut tc.scratch.level_buf, &[LevelId(300)]);
        let s_state = push_level_slice(&mut tc.scratch.level_buf, &[LevelId(400), LevelId(500)]);

        let live_val = tc.nbe.alloc_val(NbeVal::ConstLazy {
            name: NameId::ANONYMOUS,
            levels: s_dup1,
            spine: EMPTY_SPINE,
        });
        // Write the same mutated prefix twice to verify deduplicated relocation.
        *tc.nbe.get_val_mut(mutated_prefix) = NbeVal::ConstLazy {
            name: NameId::ANONYMOUS,
            levels: s_dup2,
            spine: EMPTY_SPINE,
        };
        *tc.nbe.get_val_mut(mutated_prefix) = NbeVal::ConstLazy {
            name: NameId::ANONYMOUS,
            levels: s_dup2,
            spine: EMPTY_SPINE,
        };

        let mut frames = [WhnfFrame::NatSucc {
            const_ls: s_frame,
            trailing: EMPTY_VAL_SLICE,
            prev_delta: DeltaMode::Off,
        }];
        let mut state = EvalState::ApplyConst {
            name: NameId::ANONYMOUS,
            const_ls: s_state,
            spine: EMPTY_SPINE,
            spine_len: 0,
        };
        let mut closed = GenMap::with_capacity_pow2(16);
        closed.insert(closed_memo_key(ExprId(0), DeltaMode::Off), live_val);
        let empty = GenMap::with_capacity_pow2(16);

        gc.collect(&mut tc, &mut state, &mut frames, &empty, &closed);

        // Prefix (2) + unique live suffix slices (2 + 1 + 2 = 5) = 7 total LevelIds!
        assert_eq!(tc.scratch.level_buf.len(), 7);
        assert_eq!(
            get_level_slice(&tc.scratch.level_buf, prefix_slice),
            &[LevelId(11), LevelId(12)]
        );
        let NbeVal::ConstLazy { levels: l_prefix, .. } = *tc.nbe.get_val(prefix_val) else {
            panic!("prefix_val changed");
        };
        assert_eq!(l_prefix, prefix_slice);
        let NbeVal::ConstLazy { levels: l_live, .. } = *tc.nbe.get_val(live_val) else {
            panic!("live_val changed");
        };
        let NbeVal::ConstLazy { levels: l_mut, .. } = *tc.nbe.get_val(mutated_prefix) else {
            panic!("mutated_prefix changed");
        };
        // Content deduplication collapsed s_dup1 and s_dup2 to the exact same slice!
        assert_eq!(l_live, l_mut);
        assert_eq!(
            get_level_slice(&tc.scratch.level_buf, l_live),
            &[LevelId(100), LevelId(200)]
        );
        let WhnfFrame::NatSucc { const_ls: lf, .. } = frames[0] else {
            panic!("frame changed");
        };
        assert_eq!(get_level_slice(&tc.scratch.level_buf, lf), &[LevelId(300)]);
        let EvalState::ApplyConst { const_ls: ls, .. } = state else {
            panic!("state changed");
        };
        assert_eq!(
            get_level_slice(&tc.scratch.level_buf, ls),
            &[LevelId(400), LevelId(500)]
        );

        tc.nbe.end_reuse_scope(scope);
    }
}

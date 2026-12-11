//! Invocation-local tracing and stable-handle reuse for transient NbE nodes.
//!
//! Collection runs only between evaluator states, never while Rust locals hold
//! unregistered handles. Nodes predating the invocation are protected without
//! rescanning them. A write journal traces mutated prefix thunks, the only way
//! an old node can acquire references to nodes allocated by this invocation.
//! Universe slices and expression IDs are not reclaimed. Cold BigUint slots
//! follow the same invocation boundary and are traced through values/frames.

use super::*;
use crate::arena::scratch::TypedBumpMark;

pub(crate) enum Root {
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

#[cfg(test)]
pub(super) fn take_samples() -> Vec<CollectionSample> {
    SAMPLES.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

#[inline(always)]
fn bitset_reset(bits: &mut Vec<u64>, n: usize) {
    let words = n.div_ceil(64);
    bits.clear();
    bits.resize(words, 0);
}

#[inline(always)]
fn bitset_test(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline(always)]
fn bitset_test_and_set(bits: &mut [u64], idx: usize) -> bool {
    let w = idx >> 6;
    let mask = 1u64 << (idx & 63);
    let was = (bits[w] & mask) != 0;
    bits[w] |= mask;
    was
}

#[inline(always)]
fn bitset_set(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline(always)]
fn bitset_count_ones(bits: &[u64]) -> usize {
    bits.iter().map(|w| w.count_ones() as usize).sum()
}

#[inline(always)]
fn for_each_dead_bit(bits: &[u64], n: usize, mut f: impl FnMut(usize)) {
    for (w, &word) in bits.iter().enumerate() {
        let base = w << 6;
        let rem = n - base;
        let valid_mask = if rem >= 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        let mut dead = (!word) & valid_mask;
        while dead != 0 {
            let tz = dead.trailing_zeros() as usize;
            f(base + tz);
            dead &= dead - 1;
        }
    }
}

/// Rebuild the stable-handle free list in word-sized batches. The mark bitmap
/// keeps zero padding, so only this view masks the last word; live-bit users
/// and ephemeron reachability retain their original representation.
#[cold]
#[inline(never)]
fn write_free_handles(bits: &[u64], n: usize, floor: usize, free: &mut Vec<u32>) {
    free.clear();
    let count = n - bitset_count_ones(bits);
    if free.capacity() == 0 {
        free.reserve_exact(count);
    } else {
        free.reserve(count);
    }
    let mut partial = [0u32; 64];
    for (index, &word) in bits.iter().enumerate() {
        let remaining = n - index * 64;
        let valid = if remaining >= 64 { u64::MAX } else { (1u64 << remaining) - 1 };
        let mut dead = !word & valid;
        if dead == 0 { continue; }
        let base = floor + index * 64;
        if dead == u64::MAX {
            free.extend((0..64).map(|bit| (base + bit) as u32));
        } else {
            let len = dead.count_ones() as usize;
            for id in &mut partial[..len] {
                *id = (base + dead.trailing_zeros() as usize) as u32;
                dead &= dead - 1;
            }
            free.extend_from_slice(&partial[..len]);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn drain_mark_queue(
    tc: &TcState<'_>,
    floor: TypedBumpMark,
    big_floor: usize,
    vals: &mut [u64],
    envs: &mut [u64],
    spines: &mut [u64],
    bigs: &mut [u64],
    pending: &mut Vec<Root>,
) {
    while let Some(root) = pending.pop() {
        match root {
            Root::Val(id) => {
                if (id.0 as usize) < floor.vals { continue; }
                if bitset_test_and_set(vals, id.0 as usize - floor.vals) { continue; }
                trace_value(tc.nbe.get_val(id), pending, bigs, big_floor);
            }
            Root::Env(id) => {
                if id == EMPTY_ENV || (id.0 as usize) < floor.envs { continue; }
                if bitset_test_and_set(envs, id.0 as usize - floor.envs) { continue; }
                let frame = tc.nbe.get_env(id);
                pending.push(Root::Val(frame.val));
                pending.push(Root::Env(frame.prev));
            }
            Root::Spine(id) => {
                if id == EMPTY_SPINE || (id.0 as usize) < floor.spines { continue; }
                if bitset_test_and_set(spines, id.0 as usize - floor.spines) { continue; }
                let frame = tc.nbe.get_spine(id);
                pending.push(Root::Val(frame.arg));
                pending.push(Root::Spine(frame.prev));
            }
        }
    }
}

pub(crate) struct Collector {
    floor: TypedBumpMark,
    big_floor: usize,
    last: u64,
    budget: u64,
    mutation_start: usize,
    last_big_bytes: u64,
    big_budget: u64,
    vals_bits: Vec<u64>,
    envs_bits: Vec<u64>,
    spines_bits: Vec<u64>,
    bigs_bits: Vec<u64>,
    pending: Vec<Root>,
}

impl Collector {
    pub(crate) fn new(tc: &TcState<'_>) -> Self {
        Self {
            floor: tc.nbe.mark(),
            big_floor: tc.scratch.big_nats.len(),
            last: tc.nbe.allocations(),
            budget: 65_536,
            mutation_start: tc.nbe.mutation_mark(),
            last_big_bytes: tc.scratch.big_nat_allocated_bytes,
            big_budget: MIN_BIG_BUDGET,
            vals_bits: Vec::new(),
            envs_bits: Vec::new(),
            spines_bits: Vec::new(),
            bigs_bits: Vec::new(),
            pending: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn due(&self, tc: &TcState<'_>) -> bool {
        let nodes_due = tc.nbe.allocations().wrapping_sub(self.last) >= self.budget;
        let bytes_due = tc.scratch.big_nat_allocated_bytes.wrapping_sub(self.last_big_bytes) >= self.big_budget;
        #[cfg(test)]
        let bytes_due = bytes_due && !NODE_ONLY_REFERENCE.with(|v| v.get());
        nodes_due || bytes_due
    }

    #[cfg(test)]
    #[cold]
    #[inline(never)]
    pub(super) fn collect(
        &mut self,
        tc: &mut TcState<'_>,
        state: &EvalState,
        frames: &[WhnfFrame],
        fvars: &GenMap<u64, ValId>,
        closed: &GenMap<u64, ValId>,
    ) {
        self.collect_with_roots(tc, state, frames, fvars, closed, None, None, &[], None, None);
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collect_with_roots(
        &mut self,
        tc: &mut TcState<'_>,
        state: &EvalState,
        frames: &[WhnfFrame],
        fvars: &GenMap<u64, ValId>,
        closed: &GenMap<u64, ValId>,
        thunk_delta: Option<&mut GenMap<u64, ValId>>,
        val_app_memo: Option<&mut GenMap<ValAppMemoKey, ValId>>,
        memo_app_keys: &[ValAppMemoKey],
        lam_nat_memo: Option<&mut GenMap<(ValId, u64), ValId>>,
        defeq_gc: Option<&mut DefEqGcRoots<'_>>,
    ) {
        let n_vals = tc.nbe.vals.len() - self.floor.vals;
        let n_envs = tc.nbe.envs.len() - self.floor.envs;
        let n_spines = tc.nbe.spines.len() - self.floor.spines;
        let n_bigs = tc.scratch.big_nats.len() - self.big_floor;
        bitset_reset(&mut self.vals_bits, n_vals);
        bitset_reset(&mut self.envs_bits, n_envs);
        bitset_reset(&mut self.spines_bits, n_spines);
        bitset_reset(&mut self.bigs_bits, n_bigs);
        self.pending.clear();
        #[cfg(test)]
        let limb_bytes_before = tc.scratch.big_nats.iter().map(|n| n.bits().div_ceil(64) * 8).sum();
        let vals = &mut self.vals_bits;
        let envs = &mut self.envs_bits;
        let spines = &mut self.spines_bits;
        let bigs = &mut self.bigs_bits;
        let pending = &mut self.pending;
        // An unchanged prefix can only refer to older prefix nodes. Trace the
        // current payload of every old value written since this invocation,
        // including writes propagated by nested evaluators. Prefix links are
        // not followed: each changed prefix value is an independent root.
        for &id in tc.nbe.prefix_writes_since(self.mutation_start) {
            if (id.0 as usize) < self.floor.vals {
                trace_value(tc.nbe.get_val(id), pending, bigs, self.big_floor);
            }
        }
        match state {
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
        for frame in frames {
            match frame {
                WhnfFrame::MemoThunk { thunk_val, spine, .. } => {
                    pending.push(Root::Val(*thunk_val));
                    pending.push(Root::Spine(*spine));
                }
                WhnfFrame::MemoLamNat { lam_val, .. } => {
                    pending.push(Root::Val(*lam_val));
                }
                WhnfFrame::MemoFVar { spine, .. }
                | WhnfFrame::MemoClosedExpr { spine, .. }
                | WhnfFrame::MemoApp { spine, .. }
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
                        mark_big(bigs, self.big_floor, *id);
                    }
                }
                WhnfFrame::QuotReduce { .. }
                | WhnfFrame::RecursorMajor { .. }
                | WhnfFrame::StringExpandRec { .. } => {}
            }
        }
        for key in memo_app_keys {
            key.for_each_val(|v| pending.push(Root::Val(v)));
        }
        // Frames borrow ValSliceRefs from this stack buffer. Include the whole
        // live buffer, including any slices owned by suspended outer evaluators.
        pending.extend(tc.scratch.val_buf.iter().copied().map(Root::Val));
        pending.extend(fvars.values_current().copied().map(Root::Val));
        pending.extend(closed.values_current().copied().map(Root::Val));
        if let Some(dgc) = defeq_gc.as_deref() {
            pending.push(Root::Val(dgc.cur_v1));
            pending.push(Root::Val(dgc.cur_v2));
            for &(a, b) in &tc.scratch.defeq_val_pair_buf {
                pending.push(Root::Val(a));
                pending.push(Root::Val(b));
            }
            dgc.ds.for_each_stack_root(|r| pending.push(r));
        }
        drain_mark_queue(tc, self.floor, self.big_floor, vals, envs, spines, bigs, pending);
        // Ephemeron pass for `val_app_memo` and `lam_nat_memo`: retain entries whose key ValIds
        // are already live (so cached recursive results such as `List.brecOn` and `(V_1, idx)`
        // survive GC), while dropping entries whose keys are dead (no dead pinning or ABA).
        let has_ephemerons = val_app_memo.as_deref().is_some_and(|m| !m.is_empty())
            || lam_nat_memo.as_deref().is_some_and(|m| !m.is_empty());
        if has_ephemerons {
            let floor_vals = self.floor.vals;
            loop {
                let mut newly_marked = false;
                if let Some(vam) = val_app_memo.as_deref() {
                    for (k, &v) in vam.entries_current() {
                        if k.all_vals_live(|id| {
                            let idx = id.0 as usize;
                            idx < floor_vals || bitset_test(vals, idx - floor_vals)
                        }) {
                            let vi = v.0 as usize;
                            if vi >= floor_vals && !bitset_test(vals, vi - floor_vals) {
                                pending.push(Root::Val(v));
                                newly_marked = true;
                            }
                        }
                    }
                }
                if let Some(lnm) = lam_nat_memo.as_deref() {
                    for (&(lam_val, _), &v) in lnm.entries_current() {
                        let li = lam_val.0 as usize;
                        if li < floor_vals || bitset_test(vals, li - floor_vals) {
                            let vi = v.0 as usize;
                            if vi >= floor_vals && !bitset_test(vals, vi - floor_vals) {
                                pending.push(Root::Val(v));
                                newly_marked = true;
                            }
                        }
                    }
                }
                if !newly_marked {
                    break;
                }
                drain_mark_queue(tc, self.floor, self.big_floor, vals, envs, spines, bigs, pending);
            }
            if let Some(vam) = val_app_memo {
                vam.retain_current(|k, _| {
                    k.all_vals_live(|id| {
                        let idx = id.0 as usize;
                        idx < floor_vals || bitset_test(vals, idx - floor_vals)
                    })
                });
            }
            if let Some(lnm) = lam_nat_memo {
                lnm.retain_current(|&(lam_val, _), _| {
                    let li = lam_val.0 as usize;
                    li < floor_vals || bitset_test(vals, li - floor_vals)
                });
            }
        }
        // Rebuild each free set, including holes left from a previous collection.
        // Handles of live nodes never change, preserving thunk and cache identity.
        // These three payloads are Copy and own no resources. Dead payloads are
        // never traced, caches are invalidated below, and allocation overwrites
        // a recycled slot before publishing its handle. Avoid dirtying every
        // dead node merely to replace it again on the next allocation.
        fn assert_copy<T: Copy>() {}
        assert_copy::<NbeVal>();
        assert_copy::<NbeEnvFrame>();
        assert_copy::<NbeSpine>();
        let free = tc.nbe.reuse_slots();
        write_free_handles(vals, n_vals, self.floor.vals, &mut free.vals);
        write_free_handles(envs, n_envs, self.floor.envs, &mut free.envs);
        write_free_handles(spines, n_spines, self.floor.spines, &mut free.spines);
        let recycled_any = !tc.nbe.reuse_slots().vals.is_empty()
            || !tc.nbe.reuse_slots().envs.is_empty()
            || !tc.nbe.reuse_slots().spines.is_empty();
        let mut defeq_gc_epoch = 0u32;
        if recycled_any {
            // Prevent ABA aliasing: any cache keyed by untraced ValId/EnvId/SpineId must be
            // invalidated before recycled handles are handed out to new nodes.
            // (`val_app_memo` and `lam_nat_memo` are ephemeron-retained above, so surviving handles are live.)
            tc.scratch.nbe_intern.clear_o1();
            if let Some(td) = thunk_delta {
                td.clear_o1();
            }
            if let Some(dgc) = defeq_gc {
                dgc.ds.invalidate_after_gc();
                defeq_gc_epoch = dgc.ds.gc_epoch;
            }
        }
        tc.scratch.big_nat_free.clear();
        for_each_dead_bit(bigs, n_bigs, |i| {
            let i = i + self.big_floor;
            // Release the limbs as well as recycling the cold handle.
            tc.scratch.big_nats[i] = BigUint::default();
            tc.scratch.big_nat_free.push(i as u32);
        });
        let live = bitset_count_ones(vals)
            + bitset_count_ones(envs)
            + bitset_count_ones(spines);
        #[cfg(test)]
        let suffix_slots = n_vals + n_envs + n_spines;
        #[cfg(test)]
        SAMPLES.with(|s| s.borrow_mut().push(CollectionSample {
            prefix_protected: self.floor.vals + self.floor.envs + self.floor.spines,
            prefix_scanned: tc.nbe.prefix_writes_since(self.mutation_start).iter()
                .filter(|id| (id.0 as usize) < self.floor.vals).count(),
            suffix_slots,
            live_slots: live,
            used_limb_bytes_before: limb_bytes_before,
        }));
        // Avoid GC thrashing on legitimately live-growing proof trees or cached recursive tables
        // while keeping small low-survival loops (and unit-test collection budgets) tightly bounded.
        // Combines PR #289's tapered node GC pacing (`min(live * 24, live + 3M)`) with
        // defeq-session epoch backoff so long value-level defeq loops do not wipe caches repeatedly.
        let min_budget: u64 = if defeq_gc_epoch >= 4 {
            2_097_152
        } else if defeq_gc_epoch >= 2 {
            1_048_576
        } else {
            65_536
        };
        let live_u64 = live as u64;
        self.budget = min_budget.max(
            live_u64
                .saturating_mul(24)
                .min(live_u64.saturating_add(3_000_000)),
        );
        // Live cold values can be large even when there are very few nodes.
        // Account for their payload in allocation pressure, independently of
        // the node budget. Do not count the suspended caller's protected data.
        let live_big_bytes = tc.scratch.big_nats[self.big_floor..].iter()
            .map(|n| n.bits().div_ceil(64).saturating_mul(8)).sum::<u64>();
        self.big_budget = MIN_BIG_BUDGET.max(live_big_bytes.saturating_mul(2));
        self.last_big_bytes = tc.scratch.big_nat_allocated_bytes;
        self.last = tc.nbe.allocations();
    }
}

#[inline(always)]
fn mark_big(bigs: &mut [u64], floor: usize, id: u32) {
    if (id as usize) >= floor { bitset_set(bigs, id as usize - floor); }
}

fn trace_value(value: &NbeVal, pending: &mut Vec<Root>, bigs: &mut [u64], big_floor: usize) {
    match value {
        NbeVal::Lam { env, .. } | NbeVal::Pi { env, .. }
        | NbeVal::Thunk { env, .. } => pending.push(Root::Env(*env)),
        NbeVal::ConstLazy { spine, .. }
        | NbeVal::MemoConst { spine, .. }
        | NbeVal::NeutralFVar { spine, .. }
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
    fn batched_sweep_matches_slot_reference_and_preserves_reuse_order() {
        let mut free = vec![u32::MAX; 17];
        for n in [0, 1, 2, 63, 64, 65, 127, 128, 129, 4097, 1_000_000] {
            for floor in [0, 37, u32::MAX as usize - n] {
                for pattern in 0..4 {
                    let mut bits = Vec::new();
                    bitset_reset(&mut bits, n);
                    let mut expected = Vec::new();
                    for i in 0..n {
                        let live = match pattern {
                            0 => false,
                            1 => true,
                            2 => i % 3 == 0,
                            _ => (i.wrapping_mul(0x9e3779b1) ^ (i >> 3)) & 7 == 0,
                        };
                        if live {
                            bitset_set(&mut bits, i);
                        } else {
                            expected.push((floor + i) as u32);
                        }
                    }
                    write_free_handles(&bits, n, floor, &mut free);
                    assert_eq!(free, expected, "n={n} floor={floor} pattern={pattern}");
                    assert_eq!(bitset_count_ones(&bits), n - expected.len());
                    while let Some(id) = expected.pop() {
                        assert_eq!(free.pop(), Some(id));
                    }
                    assert!(free.is_empty());
                }
            }
        }
    }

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
            gc.collect(&mut tc, &EvalState::ReturnVal(root), &[], &cache, &cache);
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
            expr: ExprId(0), env: frame, lsubst: EMPTY_LEVEL_SUBST, alloc_delta: DeltaMode::Off,
        };
        let cache = GenMap::with_capacity_pow2(16);
        inner.collect(&mut tc, &EvalState::ReturnVal(outer_local), &[], &cache, &cache);
        assert!(!tc.nbe.reuse_slots().vals.contains(&value.0));
        tc.nbe.end_reuse_scope(inner_scope);
        for _ in 0..2 {
            outer.collect(&mut tc, &EvalState::ReturnVal(outer_local), &[], &cache, &cache);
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
            expr: ExprId(0), env, lsubst: EMPTY_LEVEL_SUBST, alloc_delta: DeltaMode::Off,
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
        let frames = vec![WhnfFrame::NatBinOp1 {
            op: NativeNatBinOp::Add, name: NameId::ANONYMOUS, const_ls: EMPTY_LEVEL_SLICE,
            other_arg: in_frame, arg1_first: false, trailing: ValSliceRef { start: 0, len: 1 }, prev_delta: DeltaMode::Off,
        }];
        let mut closed = GenMap::with_capacity_pow2(16);
        closed.insert(closed_memo_key(ExprId(1), DeltaMode::Off), dead);
        closed.clear_o1();
        closed.insert(closed_memo_key(ExprId(0), DeltaMode::Off), cached);
        let state = EvalState::ReturnVal(projected);
        gc.collect(&mut tc, &state, &frames, &GenMap::with_capacity_pow2(16), &closed);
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
        let frames = [WhnfFrame::NatBinOp2 {
            op: NativeNatBinOp::Add, name: NameId::ANONYMOUS,
            const_ls: EMPTY_LEVEL_SLICE, first_nat: NatArg::Big(framed),
            first_val, arg1_first: true, trailing: EMPTY_VAL_SLICE,
            prev_delta: DeltaMode::Off,
        }];
        gc.collect(&mut tc, &EvalState::ReturnVal(value), &frames,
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
        gc.collect(&mut tc, &EvalState::ReturnVal(root), &[], &GenMap::with_capacity_pow2(16), &GenMap::with_capacity_pow2(16));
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
    fn ephemeron_val_app_memo_and_lam_nat_memo_gc() {
        let arena = GlobalArena::new();
        let mut tc = TcState::new(&arena);
        let scope = tc.nbe.begin_reuse_scope();
        let mut gc = Collector::new(&tc);

        let live_key_val = tc.nbe.alloc_val(NbeVal::LitNatSmall(10));
        let dead_key_val = tc.nbe.alloc_val(NbeVal::LitNatSmall(11));
        let live_app_res = tc.nbe.alloc_val(NbeVal::LitNatSmall(100));
        let dead_app_res = tc.nbe.alloc_val(NbeVal::LitNatSmall(101));

        let live_lam_val = tc.nbe.alloc_val(NbeVal::LitNatSmall(20));
        let dead_lam_val = tc.nbe.alloc_val(NbeVal::LitNatSmall(21));
        let live_lam_res = tc.nbe.alloc_val(NbeVal::LitNatSmall(200));
        let dead_lam_res = tc.nbe.alloc_val(NbeVal::LitNatSmall(201));

        let frame_app_key_val = tc.nbe.alloc_val(NbeVal::LitNatSmall(30));
        let frame_lam_val = tc.nbe.alloc_val(NbeVal::LitNatSmall(31));

        let mk_app_key = |v: ValId| ValAppMemoKey {
            name: NameId::ANONYMOUS,
            levels: EMPTY_LEVEL_SLICE,
            arity: 1,
            args: [
                SmallValKey::Leaf(SmallValLeaf::Val(v)),
                SmallValKey::Unused,
                SmallValKey::Unused,
                SmallValKey::Unused,
            ],
        };
        let live_app_key = mk_app_key(live_key_val);
        let dead_app_key = mk_app_key(dead_key_val);
        let active_frame_key = mk_app_key(frame_app_key_val);

        let mut val_app_memo = GenMap::with_capacity_pow2(16);
        val_app_memo.insert(live_app_key, live_app_res);
        val_app_memo.insert(dead_app_key, dead_app_res);

        let mut lam_nat_memo = GenMap::with_capacity_pow2(16);
        lam_nat_memo.insert((live_lam_val, 7), live_lam_res);
        lam_nat_memo.insert((dead_lam_val, 7), dead_lam_res);

        let root_spine = tc.nbe.alloc_spine(NbeSpine {
            arg: live_key_val,
            prev: EMPTY_SPINE,
        });
        let state = EvalState::ApplySpine {
            val: live_lam_val,
            spine: root_spine,
            spine_len: 1,
        };
        let frames = [WhnfFrame::MemoLamNat {
            lam_val: frame_lam_val,
            arg_nat: 5,
            prev_expr: ExprId(u32::MAX),
        }];
        let empty = GenMap::with_capacity_pow2(16);
        gc.collect_with_roots(
            &mut tc,
            &state,
            &frames,
            &empty,
            &empty,
            None,
            Some(&mut val_app_memo),
            &[active_frame_key],
            Some(&mut lam_nat_memo),
            None,
        );

        assert_eq!(val_app_memo.get(&live_app_key), Some(&live_app_res));
        assert_eq!(val_app_memo.get(&dead_app_key), None);
        assert_eq!(lam_nat_memo.get(&(live_lam_val, 7)), Some(&live_lam_res));
        assert_eq!(lam_nat_memo.get(&(dead_lam_val, 7)), None);

        let recycled = &tc.nbe.reuse_slots().vals;
        for kept in [
            live_key_val,
            live_app_res,
            live_lam_val,
            live_lam_res,
            frame_app_key_val,
            frame_lam_val,
        ] {
            assert!(!recycled.contains(&kept.0), "live handle {:?} was recycled", kept);
        }
        for dropped in [dead_key_val, dead_app_res, dead_lam_val, dead_lam_res] {
            assert!(recycled.contains(&dropped.0), "dead handle {:?} was not recycled", dropped);
        }
        tc.nbe.end_reuse_scope(scope);
    }
}

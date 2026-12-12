//! Tier-2 Thread-Local Scratch Bump Arena & Generation-Counter Map (Role 1 Exclusive Territory).
//!
//! Designed for zero-lock, zero-reallocation reuse across declarations on each worker thread.

use crate::kernel::defeq::DefEqValScratch;
use crate::kernel::infer::InferScratch;
use crate::kernel::whnf::{
    NbeEnvFrame, NbeFastCache, NbeInternTables, NbeLevelStore, NbeSpine, NbeVal, ReadbackScratch,
    WhnfEvalScratch,
};
use crate::types::{EnvId, ExprId, LevelId, SpineId, ValId};
use num_bigint::BigUint;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

/// SplitMix64 finalizer ensuring uniform entropy in low bits for power-of-2 open addressing.
#[inline]
fn hash_key<K: Hash>(key: &K) -> usize {
    let mut h = FxHasher::default();
    key.hash(&mut h);
    let mut x = h.finish();
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as usize
}

/// O(1)-clearable power-of-2 open-addressing hash map using `u32` generation counters.
///
/// Clearing increments `gen` in O(1) without touching `slots` (except on `u32` wraparound once
/// every ~4 billion clears). Supports both fixed-capacity (`with_capacity_pow2`) and bounded
/// growable (`with_growable_pow2`) modes.
#[derive(Clone, Debug)]
pub struct GenMap<K, V> {
    gen: u32,
    len: usize,
    mask: usize,
    max_cap: usize,
    slots: Vec<Option<(u32, K, V)>>,
}

impl<K: Eq, V> GenMap<K, V> {
    /// Allocate a fixed-capacity map whose slot count `cap` is a power of two (`cap >= 1`).
    pub fn with_capacity_pow2(cap: usize) -> Self {
        Self::with_growable_pow2(cap, cap)
    }

    /// Allocate a growable map starting at `init_cap` slots and doubling up to `max_cap` slots.
    pub fn with_growable_pow2(init_cap: usize, max_cap: usize) -> Self {
        assert!(
            init_cap.is_power_of_two(),
            "GenMap initial capacity must be a power of two"
        );
        assert!(
            max_cap.is_power_of_two(),
            "GenMap max capacity must be a power of two"
        );
        assert!(
            init_cap <= max_cap,
            "GenMap initial capacity ({init_cap}) must be <= max capacity ({max_cap})"
        );
        let mut slots = Vec::with_capacity(init_cap);
        slots.resize_with(init_cap, || None);
        Self {
            gen: 1,
            len: 0,
            mask: init_cap - 1,
            max_cap,
            slots,
        }
    }

    /// Clear all entries in strict O(1) time by bumping the generation counter.
    #[inline]
    pub fn clear_o1(&mut self) {
        self.len = 0;
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.reset_on_wrap();
        }
    }

    #[cold]
    fn reset_on_wrap(&mut self) {
        self.gen = 1;
        for s in &mut self.slots {
            *s = None;
        }
    }

    #[inline]
    pub fn generation(&self) -> u32 {
        self.gen
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Enumerate only live values; stale generations may contain recycled handles.
    pub(crate) fn values_current(&self) -> impl Iterator<Item = &V> {
        let slots = if self.len == 0 { &[][..] } else { &self.slots[..] };
        slots.iter().filter_map(move |slot| match slot {
            Some((generation, _, value)) if *generation == self.gen => Some(value),
            _ => None,
        })
    }

    /// Enumerate only live `(key, value)` pairs; stale generations may contain recycled handles.
    pub(crate) fn entries_current(&self) -> impl Iterator<Item = (&K, &V)> {
        let slots = if self.len == 0 { &[][..] } else { &self.slots[..] };
        slots.iter().filter_map(move |slot| match slot {
            Some((generation, key, value)) if *generation == self.gen => Some((key, value)),
            _ => None,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Shrink back to `target_slots` (must be power of two `>= 1`) when capacity exceeds `max_slots`.
    pub fn shrink_to_if_gt(&mut self, max_slots: usize, target_slots: usize) {
        if self.slots.len() > max_slots {
            let cap = target_slots.min(self.max_cap).max(1);
            debug_assert!(cap.is_power_of_two());
            let mut slots = Vec::with_capacity(cap);
            slots.resize_with(cap, || None);
            self.slots = slots;
            self.mask = cap - 1;
            self.gen = 1;
            self.len = 0;
        }
    }
}

impl<K: Eq + Hash, V> GenMap<K, V> {
    /// Retain only current-generation entries satisfying `pred`, rebuilding open-addressing probe
    /// chains only if at least one entry is removed.
    pub(crate) fn retain_current(&mut self, pred: impl Fn(&K, &V) -> bool) {
        if self.len == 0 {
            return;
        }
        let cur_gen = self.gen;
        let mut any_dropped = false;
        for (g, k, v) in self.slots.iter().flatten() {
            if *g == cur_gen && !pred(k, v) {
                any_dropped = true;
                break;
            }
        }
        if !any_dropped {
            return;
        }
        let mask = self.mask;
        let mut survivors = Vec::with_capacity(self.len);
        for slot in &mut self.slots {
            if let Some((g, k, v)) = slot.take() {
                if g == cur_gen && pred(&k, &v) {
                    survivors.push((k, v));
                }
            }
        }
        self.len = survivors.len();
        for (k, v) in survivors {
            let mut idx = hash_key(&k) & mask;
            while self.slots[idx].is_some() {
                idx = (idx + 1) & mask;
            }
            self.slots[idx] = Some((cur_gen, k, v));
        }
    }

    /// Look up `key` in the current generation.
    #[inline]
    pub fn get(&self, key: &K) -> Option<&V> {
        let cap = self.slots.len();
        let mut idx = hash_key(key) & self.mask;
        for _ in 0..cap {
            match &self.slots[idx] {
                Some((g, k, v)) if *g == self.gen => {
                    if k == key {
                        return Some(v);
                    }
                    idx = (idx + 1) & self.mask;
                }
                // Empty or stale generation slot terminates the linear probe chain.
                _ => return None,
            }
        }
        None
    }

    /// Look up a mutable reference to the value for `key` in the current generation.
    #[inline]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        let cap = self.slots.len();
        let mut idx = hash_key(key) & self.mask;
        for _ in 0..cap {
            let matches_current = match &self.slots[idx] {
                Some((g, k, _)) if *g == self.gen => {
                    if k == key {
                        true
                    } else {
                        idx = (idx + 1) & self.mask;
                        continue;
                    }
                }
                _ => return None,
            };
            if matches_current {
                return self.slots[idx].as_mut().map(|(_, _, v)| v);
            }
        }
        None
    }

    #[inline]
    pub fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    #[cold]
    fn grow(&mut self) {
        let old_cap = self.slots.len();
        let new_cap = (old_cap * 2).min(self.max_cap);
        if new_cap <= old_cap {
            return;
        }
        let new_mask = new_cap - 1;
        let mut new_slots = Vec::with_capacity(new_cap);
        new_slots.resize_with(new_cap, || None);
        let cur_gen = self.gen;
        for (g, k, v) in self.slots.drain(..).flatten() {
            if g == cur_gen {
                let mut idx = hash_key(&k) & new_mask;
                while new_slots[idx].is_some() {
                    idx = (idx + 1) & new_mask;
                }
                new_slots[idx] = Some((cur_gen, k, v));
            }
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    /// Insert `(key, val)` into the current generation, returning the previous value if `key`
    /// already existed in this generation.
    ///
    /// Growable tables (`capacity < max_cap`) double in size when load reaches 50%. Once at
    /// `max_cap` (with `capacity > 64`), reaching 75% load triggers an O(1) generation clear
    /// before probing so cache lookups never degrade to full-table scans; smaller fixed-capacity
    /// tables evict the home slot for `key` when 100% full.
    #[inline]
    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        if self.slots.len() < self.max_cap && self.len * 2 >= self.slots.len() {
            self.grow();
        } else if self.slots.len() >= self.max_cap
            && self.slots.len() > 64
            && self.len * 4 >= self.slots.len() * 3
        {
            self.clear_o1();
        }
        let cap = self.slots.len();
        let start = hash_key(&key) & self.mask;
        let mut idx = start;
        for _ in 0..cap {
            match &mut self.slots[idx] {
                Some((g, k, v)) if *g == self.gen => {
                    if *k == key {
                        return Some(std::mem::replace(v, val));
                    }
                    idx = (idx + 1) & self.mask;
                }
                slot => {
                    *slot = Some((self.gen, key, val));
                    self.len += 1;
                    return None;
                }
            }
        }
        // Table is 100% full in current generation: evict home slot (keeps `self.gen` occupied,
        // preserving probe chains for all other keys).
        self.slots[start] = Some((self.gen, key, val));
        None
    }

    /// Exact insertion that refuses eviction when the fixed-capacity table is 100% full.
    #[inline]
    pub fn try_insert(&mut self, key: K, val: V) -> Result<Option<V>, (K, V)> {
        let cap = self.slots.len();
        let mut idx = hash_key(&key) & self.mask;
        for _ in 0..cap {
            match &mut self.slots[idx] {
                Some((g, k, v)) if *g == self.gen => {
                    if *k == key {
                        return Ok(Some(std::mem::replace(v, val)));
                    }
                    idx = (idx + 1) & self.mask;
                }
                slot => {
                    *slot = Some((self.gen, key, val));
                    self.len += 1;
                    return Ok(None);
                }
            }
        }
        Err((key, val))
    }
}

/// Lock-free bump-style typed pool with O(1) checkpoint/rollback and capacity-preserving `clear()`.
#[derive(Clone, Debug)]
pub struct ScratchPool<T> {
    items: Vec<T>,
}

impl<T> Default for ScratchPool<T> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<T> ScratchPool<T> {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn alloc(&mut self, item: T) -> u32 {
        let idx = u32::try_from(self.items.len()).expect("ScratchPool capacity exceeded u32::MAX");
        self.items.push(item);
        idx
    }

    #[inline]
    pub fn alloc_slice(&mut self, slice: &[T]) -> (u32, u32)
    where
        T: Copy,
    {
        let start = u32::try_from(self.items.len()).expect("ScratchPool capacity exceeded u32::MAX");
        let len = u32::try_from(slice.len()).expect("ScratchPool slice length exceeded u32::MAX");
        self.items.extend_from_slice(slice);
        (start, len)
    }

    #[inline]
    pub fn get(&self, idx: u32) -> &T {
        &self.items[idx as usize]
    }

    #[inline]
    pub fn get_mut(&mut self, idx: u32) -> &mut T {
        &mut self.items[idx as usize]
    }

    #[inline]
    pub fn get_slice(&self, start: u32, len: u32) -> &[T] {
        let s = start as usize;
        &self.items[s..s + len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    pub fn mark(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn rollback(&mut self, mark: usize) {
        debug_assert!(mark <= self.items.len());
        self.items.truncate(mark);
    }

    #[inline]
    pub fn clear(&mut self) {
        self.items.clear();
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.items.capacity()
    }

    #[inline]
    pub fn shrink_to_if_gt(&mut self, max_cap: usize, target_cap: usize) {
        if self.items.capacity() > max_cap {
            self.items.clear();
            self.items.shrink_to(target_cap);
        }
    }
}

/// Checkpoint handle for `TypedBumpArena`.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct TypedBumpMark {
    pub vals: usize,
    pub envs: usize,
    pub spines: usize,
}

/// Generic lock-free thread-local bump arena for NbE `Val`/`Env`/`Spine` nodes.
///
/// Parameterized over Role 2's concrete node types while vending frozen `ValId`/`EnvId`/`SpineId`
/// handles from `crate::types`.
#[derive(Clone, Debug)]
pub struct TypedBumpArena<V, E, S> {
    pub vals: ScratchPool<V>,
    pub envs: ScratchPool<E>,
    pub spines: ScratchPool<S>,
    reuse: ReuseSlots,
    prefix_writes: Vec<ValId>,
    allocations: u64,
}

pub(crate) const SMALL_NAT_COUNT: usize = 32;

/// Normal, immutable arena nodes pinned before any evaluator/rollback mark.
/// TcState installs them once per worker and preserves them across resets. They carry
/// no environment, universe substitution, delta mode, or mutable memo state.
impl TypedBumpArena<NbeVal, NbeEnvFrame, NbeSpine> {
    pub(crate) fn init_small_nat_prefix(&mut self) {
        assert!(self.vals.is_empty(), "numeric prefix requires an empty arena");
        for n in 0..SMALL_NAT_COUNT as u64 {
            let id = self.alloc_val(NbeVal::LitNatSmall(n));
            debug_assert_eq!(id.0, n as u32);
        }
    }

    /// Clear declaration-local nodes and metadata without rebuilding immutable
    /// leaves. No retained value can refer into the cleared Env/Spine pools.
    pub(crate) fn reset_small_nat_arena(&mut self) {
        if self.vals.len() < SMALL_NAT_COUNT {
            // A caller can also clear the public bump arena independently.
            self.clear();
            self.init_small_nat_prefix();
        }
        self.clear_preserving_values(SMALL_NAT_COUNT);
        self.shrink_preserving_values(SMALL_NAT_COUNT);
    }

    #[inline]
    pub(crate) fn alloc_small_nat(&mut self, n: u64) -> ValId {
        // Never trust an index alone if a caller has cleared the public arena.
        if n < SMALL_NAT_COUNT as u64
            && matches!(self.vals.items.get(n as usize), Some(NbeVal::LitNatSmall(m)) if *m == n)
            && (self.reuse.write_floor >= SMALL_NAT_COUNT || self.reuse.vals.is_empty())
        {
            return ValId(n as u32);
        }
        self.alloc_val(NbeVal::LitNatSmall(n))
    }
}

/// Free handles belong to one evaluator invocation only. Nested evaluators
/// suspend the outer lists so they cannot reuse slots below their rollback mark.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReuseSlots {
    pub vals: Vec<u32>,
    pub envs: Vec<u32>,
    pub spines: Vec<u32>,
    write_floor: usize,
    write_start: usize,
}

impl<V, E, S> Default for TypedBumpArena<V, E, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V, E, S> TypedBumpArena<V, E, S> {
    pub fn new() -> Self {
        Self::with_capacities(1024, 512, 512)
    }

    pub fn with_capacities(vals_cap: usize, envs_cap: usize, spines_cap: usize) -> Self {
        Self {
            vals: ScratchPool::with_capacity(vals_cap),
            envs: ScratchPool::with_capacity(envs_cap),
            spines: ScratchPool::with_capacity(spines_cap),
            reuse: ReuseSlots::default(),
            prefix_writes: Vec::new(),
            allocations: 0,
        }
    }

    #[inline]
    pub fn alloc_val(&mut self, v: V) -> ValId {
        self.allocations = self.allocations.wrapping_add(1);
        ValId(if let Some(id) = self.reuse.vals.pop() {
            *self.vals.get_mut(id) = v;
            id
        } else { self.vals.alloc(v) })
    }

    #[inline]
    pub fn get_val(&self, id: ValId) -> &V {
        self.vals.get(id.0)
    }

    #[inline]
    pub fn get_val_mut(&mut self, id: ValId) -> &mut V {
        // Forcing a thunk can create an old-to-new edge. Remember these writes
        // for all enclosing evaluators; environments and spines are immutable.
        if (id.0 as usize) < self.reuse.write_floor {
            self.prefix_writes.push(id);
        }
        self.vals.get_mut(id.0)
    }

    #[inline]
    pub fn alloc_env(&mut self, e: E) -> EnvId {
        self.allocations = self.allocations.wrapping_add(1);
        EnvId(if let Some(id) = self.reuse.envs.pop() {
            *self.envs.get_mut(id) = e;
            id
        } else { self.envs.alloc(e) })
    }

    #[inline]
    pub fn get_env(&self, id: EnvId) -> &E {
        self.envs.get(id.0)
    }

    #[inline]
    pub fn alloc_spine(&mut self, s: S) -> SpineId {
        self.allocations = self.allocations.wrapping_add(1);
        SpineId(if let Some(id) = self.reuse.spines.pop() {
            *self.spines.get_mut(id) = s;
            id
        } else { self.spines.alloc(s) })
    }

    pub(crate) fn allocations(&self) -> u64 { self.allocations }

    pub(crate) fn begin_reuse_scope(&mut self) -> ReuseSlots {
        let previous = std::mem::take(&mut self.reuse);
        self.reuse.write_floor = self.vals.len();
        self.reuse.write_start = self.prefix_writes.len();
        previous
    }

    pub(crate) fn end_reuse_scope(&mut self, previous: ReuseSlots) {
        // Preserve inner writes to an outer prefix, compacting only the child
        // tail so enclosing collectors' journal marks remain valid.
        let start = self.reuse.write_start.min(self.prefix_writes.len());
        let mut out = start;
        for i in start..self.prefix_writes.len() {
            let id = self.prefix_writes[i];
            if (id.0 as usize) < previous.write_floor {
                self.prefix_writes[out] = id;
                out += 1;
            }
        }
        self.prefix_writes.truncate(out);
        self.reuse = previous;
    }

    pub(crate) fn mutation_mark(&self) -> usize { self.prefix_writes.len() }

    pub(crate) fn prefix_writes_since(&self, mark: usize) -> &[ValId] {
        let mark = mark.min(self.prefix_writes.len());
        &self.prefix_writes[mark..]
    }

    pub(crate) fn reuse_slots(&mut self) -> &mut ReuseSlots { &mut self.reuse }

    #[inline]
    pub fn get_spine(&self, id: SpineId) -> &S {
        self.spines.get(id.0)
    }

    #[inline]
    pub fn mark(&self) -> TypedBumpMark {
        TypedBumpMark {
            vals: self.vals.mark(),
            envs: self.envs.mark(),
            spines: self.spines.mark(),
        }
    }

    #[inline]
    pub fn rollback(&mut self, mark: TypedBumpMark) {
        let old_start = self.reuse.write_start.min(self.prefix_writes.len());
        let mut new_start = 0usize;
        let mut out = 0usize;
        for i in 0..self.prefix_writes.len() {
            let id = self.prefix_writes[i];
            if (id.0 as usize) < mark.vals {
                self.prefix_writes[out] = id;
                out += 1;
                if i < old_start {
                    new_start += 1;
                }
            }
        }
        self.prefix_writes.truncate(out);
        self.reuse.write_floor = self.reuse.write_floor.min(mark.vals);
        self.reuse.write_start = new_start;
        self.reuse.vals.retain(|&id| (id as usize) < mark.vals);
        self.reuse.envs.retain(|&id| (id as usize) < mark.envs);
        self.reuse.spines.retain(|&id| (id as usize) < mark.spines);
        self.vals.rollback(mark.vals);
        self.envs.rollback(mark.envs);
        self.spines.rollback(mark.spines);
    }

    #[inline]
    pub fn clear(&mut self) {
        self.clear_preserving_values(0);
    }

    // A nonempty prefix is permitted only for immutable scalar leaves with no
    // cross-pool references, installed before any invocation-local marks.
    #[inline]
    fn clear_preserving_values(&mut self, keep: usize) {
        debug_assert!(keep <= self.vals.len());
        self.reuse.vals.clear();
        self.prefix_writes.clear();
        self.reuse.envs.clear();
        self.reuse.spines.clear();
        self.reuse.write_floor = 0;
        self.reuse.write_start = 0;
        self.vals.rollback(keep);
        self.envs.clear();
        self.spines.clear();
    }

    pub fn shrink_if_bloated(&mut self) {
        self.shrink_preserving_values(0);
    }

    fn shrink_preserving_values(&mut self, keep: usize) {
        // If any backing pool exceeds the threshold and will be cleared/shrunk,
        // clear all three pools and reuse/journal metadata together so no surviving
        // Env/Spine/Val holds dangling cross-pool handles (`ValId`/`EnvId`/`SpineId`).
        if self.vals.capacity() > 65_536
            || self.envs.capacity() > 65_536
            || self.spines.capacity() > 65_536
        {
            self.clear_preserving_values(keep);
            if self.vals.capacity() > 65_536 {
                self.vals.items.shrink_to(16_384);
            }
            self.envs.shrink_to_if_gt(65_536, 16_384);
            self.spines.shrink_to_if_gt(65_536, 16_384);
        }
        if self.prefix_writes.capacity() > 65_536 {
            self.prefix_writes.clear();
            self.reuse.write_start = 0;
            self.prefix_writes.shrink_to(16_384);
        }
        for free in [&mut self.reuse.vals, &mut self.reuse.envs, &mut self.reuse.spines] {
            if free.capacity() > 65_536 {
                free.clear();
                free.shrink_to(16_384);
            }
        }
    }
}

/// Checkpoint handle for `ScratchArena` bump buffers.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ScratchMark {
    pub expr_len: usize,
    pub level_len: usize,
    pub val_len: usize,
    pub byte_len: usize,
}

/// Thread-local lock-free scratch workspace reused across declarations on a worker thread.
///
/// Combines reusable bump buffers (with O(1) mark/rollback) and O(1)-clearable `GenMap` caches.
#[derive(Debug)]
pub struct ScratchArena {
    /// Reusable scratch storage for temporary `ExprId` sequences (args, spines, local ctx).
    pub expr_buf: Vec<ExprId>,
    /// Reusable scratch storage for temporary `LevelId` sequences (universe instantiation).
    pub level_buf: Vec<LevelId>,
    /// Reusable scratch storage for temporary `ValId` sequences (NbE envs/spines).
    pub val_buf: Vec<ValId>,
    /// Reusable raw byte bump buffer for scratch encoding/serialization.
    pub bytes: Vec<u8>,
    /// Externalized `BigUint` pool backing `NbeVal::LitNatBig(u32)` so `NbeVal: Copy`.
    pub big_nats: Vec<BigUint>,
    /// Invocation-local cold slots; suspended together with nested NbE reuse.
    pub(crate) big_nat_free: Vec<u32>,
    /// Cumulative allocation pressure, rounded to 64-bit limbs. This counts
    /// used digits, not BigUint's private allocator capacity; never reset by
    /// rollback so nested evaluators can independently measure their delta.
    pub(crate) big_nat_allocated_bytes: u64,
    /// O(1)-clearable local definitional-equality cache.
    pub defeq_cache: GenMap<(u32, u32), bool>,
    /// O(1)-clearable local WHNF reduction cache.
    pub whnf_cache: GenMap<u32, u32>,
    /// O(1)-clearable local type-inference cache.
    pub infer_cache: GenMap<u32, u32>,
    /// O(1)-clearable per-declaration closed `is_prop` cache.
    pub(crate) prop_cache: GenMap<u32, bool>,
    /// Reusable pair buffer for value-level `defeq` iterative congruence frames.
    pub(crate) defeq_val_pair_buf: Vec<(ValId, ValId)>,
    /// Pool of reusable WHNF evaluation scratch workspaces (re-entrancy safe).
    pub(crate) whnf_eval_pool: Vec<WhnfEvalScratch>,
    /// Pool of reusable NbE readback scratch workspaces (re-entrancy safe).
    pub(crate) rb_pool: Vec<ReadbackScratch>,
    /// Pool of reusable value-level DefEq scratch workspaces (re-entrancy safe).
    pub(crate) defeq_val_pool: Vec<DefEqValScratch>,
    /// Pool of reusable type-inference scratch workspaces (re-entrancy safe).
    pub(crate) infer_pool: Vec<InferScratch>,
    /// Compact inline/interned universe level slice & substitution store for NbE.
    pub(crate) nbe_levels: NbeLevelStore,
    /// Worker-local pre-analyzed fast-dispatch cache for safe definitions and recursor rules.
    pub(crate) nbe_fast_cache: NbeFastCache,
    /// O(1)-clearable local structural hash-consing tables for NbE `Val`/`Env`/`Spine` nodes.
    pub(crate) nbe_intern: NbeInternTables,
    reset_count: u64,
}

impl Default for ScratchArena {
    fn default() -> Self {
        Self::new()
    }
}

impl ScratchArena {
    pub const DEFAULT_DEFEQ_CAP: usize = 1 << 14; // 16384 slots
    pub const DEFAULT_WHNF_CAP: usize = 1 << 13; // 8192 slots
    pub const DEFAULT_INFER_CAP: usize = 1 << 13; // 8192 slots

    pub fn new() -> Self {
        Self {
            expr_buf: Vec::with_capacity(256),
            level_buf: Vec::with_capacity(64),
            val_buf: Vec::with_capacity(256),
            bytes: Vec::with_capacity(4096),
            big_nats: Vec::new(),
            big_nat_free: Vec::new(),
            big_nat_allocated_bytes: 0,
            defeq_cache: GenMap::with_growable_pow2(1 << 14, 1 << 21),
            whnf_cache: GenMap::with_growable_pow2(1 << 13, 1 << 20),
            infer_cache: GenMap::with_growable_pow2(1 << 14, 1 << 21),
            prop_cache: GenMap::with_growable_pow2(1 << 8, 1 << 18),
            defeq_val_pair_buf: Vec::with_capacity(64),
            whnf_eval_pool: Vec::new(),
            rb_pool: Vec::new(),
            defeq_val_pool: Vec::new(),
            infer_pool: Vec::new(),
            nbe_levels: NbeLevelStore::new(),
            nbe_fast_cache: NbeFastCache::new(),
            nbe_intern: NbeInternTables::new(),
            reset_count: 0,
        }
    }

    pub fn with_cache_capacities(defeq_cap: usize, whnf_cap: usize, infer_cap: usize) -> Self {
        Self {
            expr_buf: Vec::with_capacity(256),
            level_buf: Vec::with_capacity(64),
            val_buf: Vec::with_capacity(256),
            bytes: Vec::with_capacity(4096),
            big_nats: Vec::new(),
            big_nat_free: Vec::new(),
            big_nat_allocated_bytes: 0,
            defeq_cache: GenMap::with_capacity_pow2(defeq_cap),
            whnf_cache: GenMap::with_capacity_pow2(whnf_cap),
            infer_cache: GenMap::with_capacity_pow2(infer_cap),
            prop_cache: GenMap::with_capacity_pow2(infer_cap.max(16)),
            defeq_val_pair_buf: Vec::with_capacity(64),
            whnf_eval_pool: Vec::new(),
            rb_pool: Vec::new(),
            defeq_val_pool: Vec::new(),
            infer_pool: Vec::new(),
            nbe_levels: NbeLevelStore::new(),
            nbe_fast_cache: NbeFastCache::new(),
            nbe_intern: NbeInternTables::new(),
            reset_count: 0,
        }
    }

    #[inline]
    pub(crate) fn alloc_big_nat(&mut self, value: BigUint) -> u32 {
        let bytes = value.bits().div_ceil(64).saturating_mul(8);
        self.big_nat_allocated_bytes = self.big_nat_allocated_bytes.wrapping_add(bytes);
        if let Some(id) = self.big_nat_free.pop() {
            self.big_nats[id as usize] = value;
            id
        } else {
            let id = u32::try_from(self.big_nats.len()).expect("ScratchArena::big_nats overflow");
            self.big_nats.push(value);
            id
        }
    }

    /// Snapshot current bump-buffer lengths for O(1) scoped rollback.
    #[inline]
    pub fn mark(&self) -> ScratchMark {
        ScratchMark {
            expr_len: self.expr_buf.len(),
            level_len: self.level_buf.len(),
            val_len: self.val_buf.len(),
            byte_len: self.bytes.len(),
        }
    }

    /// Roll back all bump buffers to a previously captured `ScratchMark`.
    #[inline]
    pub fn rollback(&mut self, mark: ScratchMark) {
        debug_assert!(mark.expr_len <= self.expr_buf.len());
        debug_assert!(mark.level_len <= self.level_buf.len());
        debug_assert!(mark.val_len <= self.val_buf.len());
        debug_assert!(mark.byte_len <= self.bytes.len());
        self.expr_buf.truncate(mark.expr_len);
        self.level_buf.truncate(mark.level_len);
        self.val_buf.truncate(mark.val_len);
        self.bytes.truncate(mark.byte_len);
    }

    /// Clear all `GenMap` caches in strict O(1) time.
    #[inline]
    pub fn clear_caches_o1(&mut self) {
        self.defeq_cache.clear_o1();
        self.whnf_cache.clear_o1();
        self.infer_cache.clear_o1();
        self.prop_cache.clear_o1();
    }

    /// Reset all scratch buffers (keeping capacity) and clear all `GenMap` caches in O(1).
    #[inline]
    pub fn reset_o1(&mut self) {
        self.expr_buf.clear();
        self.level_buf.clear();
        self.val_buf.clear();
        self.bytes.clear();
        self.big_nats.clear();
        self.big_nat_free.clear();
        self.defeq_val_pair_buf.clear();
        self.nbe_levels.clear();
        self.nbe_intern.clear_o1();
        self.nbe_intern.enabled = true;
        self.clear_caches_o1();
        self.reset_count += 1;
    }

    /// Shrink thread-local scratch buffers and `GenMap` tables if a single extreme declaration
    /// bloated them past steady-state bounds.
    pub fn shrink_if_bloated(&mut self) {
        if self.expr_buf.capacity() > 65_536 {
            self.expr_buf.clear();
            self.expr_buf.shrink_to(16_384);
        }
        if self.level_buf.capacity() > 65_536 {
            self.level_buf.clear();
            self.level_buf.shrink_to(16_384);
        }
        if self.val_buf.capacity() > 65_536 {
            self.val_buf.clear();
            self.val_buf.shrink_to(16_384);
        }
        if self.bytes.capacity() > 65_536 {
            self.bytes.clear();
            self.bytes.shrink_to(16_384);
        }
        if self.big_nats.capacity() > 4_096 {
            self.big_nats.clear();
            self.big_nat_free.clear();
            self.big_nats.shrink_to(1_024);
        }
        if self.big_nat_free.capacity() > 4_096 {
            self.big_nat_free.shrink_to(1_024);
        }
        if self.defeq_val_pair_buf.capacity() > 65_536 {
            self.defeq_val_pair_buf.clear();
            self.defeq_val_pair_buf.shrink_to(16_384);
        }
        self.nbe_levels.shrink_if_bloated();
        self.nbe_intern.shrink_if_bloated();
        self.nbe_fast_cache.shrink_if_bloated();
        self.defeq_cache.shrink_to_if_gt(1 << 17, 1 << 14);
        self.whnf_cache.shrink_to_if_gt(1 << 17, 1 << 13);
        self.infer_cache.shrink_to_if_gt(1 << 17, 1 << 14);
        self.prop_cache.shrink_to_if_gt(1 << 16, 1 << 8);
        if self.whnf_eval_pool.len() > 2 {
            self.whnf_eval_pool.truncate(2);
        }
        for s in &mut self.whnf_eval_pool {
            s.shrink_if_bloated();
        }
        if self.rb_pool.len() > 2 {
            self.rb_pool.truncate(2);
        }
        for s in &mut self.rb_pool {
            s.shrink_if_bloated();
        }
        if self.defeq_val_pool.len() > 2 {
            self.defeq_val_pool.truncate(2);
        }
        for s in &mut self.defeq_val_pool {
            s.shrink_if_bloated();
        }
        if self.infer_pool.len() > 2 {
            self.infer_pool.truncate(2);
        }
        for s in &mut self.infer_pool {
            s.shrink_if_bloated();
        }
    }

    #[inline]
    pub(crate) fn take_whnf_eval_scratch(&mut self) -> WhnfEvalScratch {
        self.whnf_eval_pool.pop().unwrap_or_else(WhnfEvalScratch::new)
    }

    #[inline]
    pub(crate) fn return_whnf_eval_scratch(&mut self, mut ws: WhnfEvalScratch) {
        ws.clear_o1();
        if self.whnf_eval_pool.len() < 8 {
            self.whnf_eval_pool.push(ws);
        }
    }

    #[inline]
    pub(crate) fn take_rb_scratch(&mut self) -> ReadbackScratch {
        self.rb_pool.pop().unwrap_or_else(ReadbackScratch::new)
    }

    #[inline]
    pub(crate) fn return_rb_scratch(&mut self, mut rs: ReadbackScratch) {
        rs.clear();
        if self.rb_pool.len() < 8 {
            self.rb_pool.push(rs);
        }
    }

    #[inline]
    pub(crate) fn take_defeq_val_scratch(&mut self) -> DefEqValScratch {
        self.defeq_val_pool.pop().unwrap_or_else(DefEqValScratch::new)
    }

    #[inline]
    pub(crate) fn return_defeq_val_scratch(&mut self, mut ds: DefEqValScratch) {
        ds.clear_o1();
        if self.defeq_val_pool.len() < 8 {
            self.defeq_val_pool.push(ds);
        }
    }

    #[inline]
    pub(crate) fn take_infer_scratch(&mut self) -> InferScratch {
        self.infer_pool.pop().unwrap_or_else(InferScratch::new)
    }

    #[inline]
    pub(crate) fn return_infer_scratch(&mut self, mut is: InferScratch) {
        is.clear();
        if self.infer_pool.len() < 8 {
            self.infer_pool.push(is);
        }
    }

    #[inline]
    pub fn reset_count(&self) -> u64 {
        self.reset_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_map_basic_insert_get_update_clear() {
        let mut map: GenMap<(u32, u32), bool> = GenMap::with_capacity_pow2(16);
        assert!(map.is_empty());
        assert_eq!(map.capacity(), 16);
        assert_eq!(map.generation(), 1);

        assert_eq!(map.insert((1, 2), true), None);
        assert_eq!(map.insert((3, 4), false), None);
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&(1, 2)), Some(&true));
        assert_eq!(map.get(&(3, 4)), Some(&false));
        assert_eq!(map.get(&(5, 6)), None);

        // Update existing key.
        assert_eq!(map.insert((1, 2), false), Some(true));
        assert_eq!(map.len(), 2);
        assert_eq!(map.get(&(1, 2)), Some(&false));

        if let Some(v) = map.get_mut(&(3, 4)) {
            *v = true;
        }
        assert_eq!(map.get(&(3, 4)), Some(&true));

        // O(1) clear invalidates all previous entries.
        map.clear_o1();
        assert!(map.is_empty());
        assert_eq!(map.generation(), 2);
        assert_eq!(map.get(&(1, 2)), None);
        assert_eq!(map.get(&(3, 4)), None);

        // Re-inserting after clear works cleanly.
        assert_eq!(map.insert((1, 2), true), None);
        assert_eq!(map.len(), 1);
        assert_eq!(map.get(&(1, 2)), Some(&true));
    }

    #[test]
    fn gen_map_full_table_and_eviction_no_infinite_loop() {
        let mut map: GenMap<u32, u32> = GenMap::with_capacity_pow2(4);
        for k in 0..4 {
            assert_eq!(map.try_insert(k, k * 10), Ok(None));
        }
        assert_eq!(map.len(), 4);
        for k in 0..4 {
            assert_eq!(map.get(&k), Some(&(k * 10)));
        }
        // `try_insert` rejects a 5th distinct key cleanly.
        assert_eq!(map.try_insert(99, 990), Err((99, 990)));
        // Updating an existing key still succeeds even when full.
        assert_eq!(map.try_insert(2, 200), Ok(Some(20)));
        assert_eq!(map.get(&2), Some(&200));

        // `insert` evicts home slot instead of looping or panicking.
        assert_eq!(map.insert(99, 990), None);
        assert_eq!(map.get(&99), Some(&990));
        // Lookup of missing key terminates cleanly even when 100% full.
        assert_eq!(map.get(&12345), None);
    }

    #[test]
    fn gen_map_generation_wraparound() {
        let mut map: GenMap<u32, u32> = GenMap::with_capacity_pow2(8);
        map.gen = u32::MAX;
        map.insert(7, 77);
        assert_eq!(map.get(&7), Some(&77));
        // Wrapping u32::MAX -> 0 resets slots and sets gen = 1.
        map.clear_o1();
        assert_eq!(map.generation(), 1);
        assert_eq!(map.get(&7), None);
        assert!(map.is_empty());
    }

    #[test]
    fn scratch_arena_mark_rollback_and_reset() {
        let mut scratch = ScratchArena::with_cache_capacities(16, 16, 16);
        scratch.expr_buf.push(ExprId(1));
        scratch.level_buf.push(LevelId(2));
        scratch.val_buf.push(ValId(3));
        scratch.bytes.extend_from_slice(b"abc");

        let m = scratch.mark();
        scratch.expr_buf.push(ExprId(10));
        scratch.level_buf.push(LevelId(20));
        scratch.val_buf.push(ValId(30));
        scratch.bytes.extend_from_slice(b"xyz");

        scratch.rollback(m);
        assert_eq!(scratch.expr_buf, vec![ExprId(1)]);
        assert_eq!(scratch.level_buf, vec![LevelId(2)]);
        assert_eq!(scratch.val_buf, vec![ValId(3)]);
        assert_eq!(scratch.bytes, b"abc");

        scratch.defeq_cache.insert((1, 2), true);
        scratch.whnf_cache.insert(1, 9);
        scratch.infer_cache.insert(1, 5);
        scratch.prop_cache.insert(7, true);
        scratch.big_nats.push(BigUint::from(99u64));
        scratch.defeq_val_pair_buf.push((ValId(1), ValId(2)));

        scratch.reset_o1();
        assert_eq!(scratch.reset_count(), 1);
        assert!(scratch.expr_buf.is_empty());
        assert!(scratch.big_nats.is_empty());
        assert!(scratch.defeq_val_pair_buf.is_empty());
        assert!(scratch.defeq_cache.is_empty());
        assert_eq!(scratch.defeq_cache.get(&(1, 2)), None);
        assert_eq!(scratch.whnf_cache.get(&1), None);
        assert_eq!(scratch.infer_cache.get(&1), None);
        assert_eq!(scratch.prop_cache.get(&7), None);
    }

    #[test]
    fn typed_bump_rollback_drops_truncated_prefix_writes() {
        let mut bump: TypedBumpArena<u64, u32, u16> = TypedBumpArena::new();
        let mark = bump.mark();
        let val = bump.alloc_val(7);
        let outer = bump.begin_reuse_scope();
        *bump.get_val_mut(val) = 9;
        assert_eq!(bump.prefix_writes, vec![val]);
        bump.rollback(mark);
        assert!(bump.prefix_writes.is_empty());
        bump.end_reuse_scope(outer);
        assert_eq!(bump.alloc_val(11).0, 0);
    }

    #[test]
    fn typed_bump_shrink_discards_free_handles_and_excess_capacity() {
        let mut bump: TypedBumpArena<u64, u32, u16> = TypedBumpArena::new();
        for i in 0..70_000 {
            let v = bump.alloc_val(i);
            let e = bump.alloc_env(i as u32);
            let s = bump.alloc_spine(i as u16);
            // Publish free handles only after all allocations are complete.
            assert_eq!(v.0, e.0);
            assert_eq!(v.0, s.0);
        }
        bump.reuse.vals.extend(0..70_000);
        bump.reuse.envs.extend(0..70_000);
        bump.reuse.spines.extend(0..70_000);
        bump.shrink_if_bloated(); // Deliberately no preceding clear().
        assert!(bump.reuse.vals.is_empty() && bump.reuse.envs.is_empty() && bump.reuse.spines.is_empty());
        assert!(bump.reuse.vals.capacity() <= 65_536);
        assert!(bump.reuse.envs.capacity() <= 65_536);
        assert!(bump.reuse.spines.capacity() <= 65_536);
        assert_eq!(bump.alloc_val(7).0, 0);
        assert_eq!(bump.alloc_env(8).0, 0);
        assert_eq!(bump.alloc_spine(9).0, 0);
    }

    #[test]
    fn typed_bump_arena_alloc_and_rollback() {
        let mut bump: TypedBumpArena<u64, u32, u16> = TypedBumpArena::with_capacities(8, 8, 8);
        let v0 = bump.alloc_val(100);
        let e0 = bump.alloc_env(200);
        let s0 = bump.alloc_spine(300);
        assert_eq!(*bump.get_val(v0), 100);
        assert_eq!(*bump.get_env(e0), 200);
        assert_eq!(*bump.get_spine(s0), 300);

        let mark = bump.mark();
        let v1 = bump.alloc_val(999);
        assert_eq!(*bump.get_val(v1), 999);
        bump.rollback(mark);
        assert_eq!(bump.vals.len(), 1);
        assert_eq!(*bump.get_val(v0), 100);
    }

    #[test]
    fn gen_map_growable_preserves_entries_and_caps_load() {
        let mut map: GenMap<u32, u32> = GenMap::with_growable_pow2(4, 64);
        assert_eq!(map.capacity(), 4);

        for k in 0..40 {
            assert_eq!(map.insert(k, k * 7), None);
        }
        assert_eq!(map.capacity(), 64);
        assert_eq!(map.len(), 40);
        for k in 0..40 {
            assert_eq!(map.get(&k), Some(&(k * 7)));
        }

        map.clear_o1();
        assert!(map.is_empty());
        assert_eq!(map.capacity(), 64);
        assert_eq!(map.get(&0), None);
        assert_eq!(map.insert(123, 456), None);
        assert_eq!(map.get(&123), Some(&456));

        // At max_cap > 64, reaching 75% load triggers O(1) clear before probing.
        let mut capped: GenMap<u32, u32> = GenMap::with_growable_pow2(64, 128);
        for k in 0..96 {
            assert_eq!(capped.insert(k, k), None);
        }
        assert_eq!(capped.capacity(), 128);
        assert_eq!(capped.len(), 96);
        assert_eq!(capped.insert(96, 96), None);
        assert_eq!(capped.len(), 1);
        assert_eq!(capped.get(&96), Some(&96));
        assert_eq!(capped.get(&0), None);
    }

    #[test]
    fn issue269_typed_bump_clear_rollback_and_partial_bloat_shrink_invariants() {
        // 1. clear() inside an active reuse scope must reset write_floor and write_start to 0.
        let mut bump: TypedBumpArena<u64, u32, u16> = TypedBumpArena::new();
        let v0 = bump.alloc_val(1);
        let v1 = bump.alloc_val(2);
        let _outer = bump.begin_reuse_scope();
        *bump.get_val_mut(v0) = 10;
        let _inner = bump.begin_reuse_scope();
        *bump.get_val_mut(v1) = 20;
        assert!(bump.reuse.write_floor > 0);
        assert!(bump.reuse.write_start > 0);
        bump.clear();
        assert_eq!(bump.reuse.write_floor, 0);
        assert_eq!(bump.reuse.write_start, 0);
        assert!(bump.prefix_writes.is_empty());

        // 2. rollback(mark) must adjust write_floor and write_start when prefix_writes shrinks.
        let mut bump2: TypedBumpArena<u64, u32, u16> = TypedBumpArena::new();
        let a0 = bump2.alloc_val(1);
        let mark = bump2.mark();
        let a1 = bump2.alloc_val(2);
        let scope1 = bump2.begin_reuse_scope();
        *bump2.get_val_mut(a0) = 11; // kept (< mark.vals == 1)
        *bump2.get_val_mut(a1) = 22; // dropped (>= mark.vals == 1)
        let scope2 = bump2.begin_reuse_scope();
        *bump2.get_val_mut(a1) = 33; // dropped
        assert_eq!(bump2.reuse.write_start, 2);
        assert_eq!(bump2.reuse.write_floor, 2);
        bump2.rollback(mark);
        assert_eq!(bump2.prefix_writes, vec![a0]);
        assert_eq!(bump2.reuse.write_floor, 1);
        assert_eq!(bump2.reuse.write_start, 1);
        bump2.end_reuse_scope(scope2);
        bump2.end_reuse_scope(scope1);

        // 3. shrink_if_bloated() when ONLY vals is bloated must clear ALL THREE pools
        //    (preventing dangling ValIds inside surviving envs/spines) and reset write_floor/start.
        let mut bump3: TypedBumpArena<u64, u32, u16> = TypedBumpArena::new();
        for i in 0..70_000u64 {
            bump3.alloc_val(i);
        }
        bump3.alloc_env(42);
        bump3.alloc_spine(7);
        let _scope = bump3.begin_reuse_scope();
        *bump3.get_val_mut(ValId(0)) = 999;
        bump3.shrink_if_bloated();
        assert!(bump3.vals.is_empty());
        assert!(
            bump3.envs.is_empty(),
            "envs must be cleared when vals shrinks to avoid dangling ValIds"
        );
        assert!(
            bump3.spines.is_empty(),
            "spines must be cleared when vals shrinks to avoid dangling ValIds"
        );
        assert_eq!(bump3.reuse.write_floor, 0);
        assert_eq!(bump3.reuse.write_start, 0);
    }
}

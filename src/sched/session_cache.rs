//! Shared positive results for a single declaration environment.
use crate::arena::intern::GlobalArena;
use crate::kernel::CheckPolicy;
use crate::types::{expr_flags::HAS_FVAR, DeclId, ExprId};
use rustc_hash::{FxBuildHasher, FxHashMap};
use std::{
    cell::Cell,
    collections::VecDeque,
    hash::{BuildHasher, Hash},
    sync::{
        atomic::{
            AtomicU64, AtomicUsize,
            Ordering::{AcqRel, Acquire, Relaxed, Release},
        },
        RwLock,
    },
};

/// A closed expression in a specific, immutably borrowed global arena.
#[derive(Clone, Copy, Debug)]
pub struct ClosedExprId<'a> {
    arena: &'a GlobalArena,
    id: ExprId,
}
impl<'a> ClosedExprId<'a> {
    pub fn try_from_arena(arena: &'a GlobalArena, id: ExprId) -> Option<Self> {
        if id.0 >= 0x8000_0000 {
            return None;
        }
        let hot = arena.expr_hot.get(id.0 as usize)?;
        (hot.loose_bvar_range == 0 && hot.flags & HAS_FVAR == 0).then_some(Self { arena, id })
    }
    pub fn expr_id(self) -> ExprId {
        self.id
    }
}
impl PartialEq for ClosedExprId<'_> {
    fn eq(&self, rhs: &Self) -> bool {
        self.id == rhs.id && self.arena.arena_id() == rhs.arena.arena_id()
    }
}
impl Eq for ClosedExprId<'_> {}

const SHARDS: usize = 64;
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    /// New resident entries, including reinsertions after eviction.
    pub inserts: u64,
    pub evictions: u64,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableCacheStats {
    pub tls_hits: u64,
    pub rwlock_hits: u64,
    pub misses: u64,
    /// New resident entries, including reinsertions after eviction.
    pub inserts: u64,
    pub evictions: u64,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetailedCacheStats {
    pub whnf: TableCacheStats,
    pub infer_type: TableCacheStats,
    pub defeq_true: TableCacheStats,
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainStats {
    pub shards_scanned: usize,
    pub entries_visited: usize,
    pub entries_evicted: usize,
}

impl RetainStats {
    #[inline]
    fn add_assign(&mut self, other: Self) {
        self.shards_scanned += other.shards_scanned;
        self.entries_visited += other.entries_visited;
        self.entries_evicted += other.entries_evicted;
    }
}

#[derive(Clone, Copy)]
struct Entry {
    valid_from: DeclId,
    value: ExprId,
}

trait MemoKey: Copy + Eq + Hash {
    fn bits(self) -> u64;
}
impl MemoKey for ExprId {
    fn bits(self) -> u64 {
        self.0.into()
    }
}
impl MemoKey for (ExprId, ExprId) {
    fn bits(self) -> u64 {
        (u64::from(self.0 .0) << 32) | u64::from(self.1 .0)
    }
}

#[derive(Clone, Copy)]
enum TableKind {
    Whnf,
    InferType,
    DefeqTrue,
}
impl TableKind {
    fn with_memo<R>(self, f: impl FnOnce(&[Cell<Option<Memo>>; MEMOS]) -> R) -> R {
        match self {
            Self::Whnf => WHNF_MEMO.with(f),
            Self::InferType => INFER_MEMO.with(f),
            Self::DefeqTrue => DEFEQ_MEMO.with(f),
        }
    }
}

// No borrowed data survives on a thread. A memo must match the exact key,
// the lifetime-unique table ID, and the shard's current revision.
#[derive(Clone, Copy)]
struct Memo {
    table: u64,
    key: u64,
    revision: u64,
    entry: Entry,
}
const MEMOS: usize = 64;
thread_local! {
    static WHNF_MEMO: [Cell<Option<Memo>>; MEMOS] = const { [const { Cell::new(None) }; MEMOS] };
    static INFER_MEMO: [Cell<Option<Memo>>; MEMOS] = const { [const { Cell::new(None) }; MEMOS] };
    static DEFEQ_MEMO: [Cell<Option<Memo>>; MEMOS] = const { [const { Cell::new(None) }; MEMOS] };
    static STRIPE: usize = {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        NEXT.fetch_add(1, Relaxed) % SHARDS
    };
}

enum LookupOutcome {
    TlsHit(ExprId),
    RwLockHit(ExprId),
    Miss,
}

struct Entries<K> {
    map: FxHashMap<K, Entry>,
    fifo: VecDeque<K>,
    inserts: u64,
    evictions: u64,
}
#[repr(align(64))]
struct Revision(AtomicU64);
#[repr(align(64))]
struct Shard<K> {
    entries: RwLock<Entries<K>>,
    revision: Revision,
    len: AtomicUsize,
}
#[derive(Default)]
#[repr(align(64))]
struct ReadStats {
    tls_hits: AtomicU64,
    rwlock_hits: AtomicU64,
    misses: AtomicU64,
}

struct Table<K> {
    id: u64,
    kind: TableKind,
    shards: Box<[Shard<K>]>,
    readers: Box<[ReadStats]>,
    limit: usize,
    base_cutoff: u32,
    dirty_shards: AtomicU64,
}
impl<K: MemoKey> Table<K> {
    fn new(kind: TableKind, limit: usize, base_cutoff: u32) -> Self {
        static NEXT_TABLE: std::sync::Mutex<u64> = std::sync::Mutex::new(1);
        // On exhaustion disable memoization for new tables, never reuse an ID.
        let id = {
            let mut next = NEXT_TABLE.lock().unwrap();
            let id = *next;
            if id != 0 {
                *next = id.checked_add(1).unwrap_or(0);
            }
            id
        };
        let shards = (0..SHARDS)
            .map(|_| Shard {
                entries: RwLock::new(Entries {
                    map: FxHashMap::default(),
                    fifo: VecDeque::new(),
                    inserts: 0,
                    evictions: 0,
                }),
                revision: Revision(AtomicU64::new(0)),
                len: AtomicUsize::new(0),
            })
            .collect();
        Self {
            id,
            kind,
            shards,
            readers: (0..SHARDS).map(|_| ReadStats::default()).collect(),
            limit,
            base_cutoff,
            dirty_shards: AtomicU64::new(0),
        }
    }
    fn mark_base_cutoff(&mut self, base_decl_id: u32) {
        self.base_cutoff = base_decl_id;
        if self.limit == 0 {
            *self.dirty_shards.get_mut() = 0;
            return;
        }
        // Exclusive `&mut self` statically guarantees no concurrent worker inserts while
        // recomputing exact dirty bits for pre-existing `valid_from >= base_decl_id` entries.
        let mut mask = 0u64;
        for (shard_idx, shard) in self.shards.iter_mut().enumerate() {
            if *shard.len.get_mut() == 0 {
                continue;
            }
            let entries = shard.entries.get_mut().expect("session cache cutoff scan");
            if entries.map.values().any(|e| e.valid_from.0 >= base_decl_id) {
                mask |= 1u64 << shard_idx;
            }
        }
        *self.dirty_shards.get_mut() = mask;
    }
    fn get(&self, key: K, current: DeclId, same_arena: bool) -> Option<ExprId> {
        let outcome = if same_arena && self.limit != 0 {
            let hash = FxBuildHasher.hash_one(key) as usize;
            let shard = &self.shards[hash % SHARDS];
            let key_bits = key.bits();
            self.kind.with_memo(|slots| {
                let slot = &slots[hash % MEMOS];
                if let Some(m) = slot.get() {
                    if m.table == self.id
                        && m.key == key_bits
                        && m.revision == shard.revision.0.load(Acquire)
                    {
                        return if m.entry.valid_from <= current {
                            LookupOutcome::TlsHit(m.entry.value)
                        } else {
                            LookupOutcome::Miss
                        };
                    }
                }
                if shard.len.load(Acquire) == 0 {
                    return LookupOutcome::Miss;
                }
                let entries = shard.entries.read().expect("session cache reader");
                let Some(&entry) = entries.map.get(&key) else {
                    return LookupOutcome::Miss;
                };
                // Capture the witness and revision under the same read lock.
                let revision = shard.revision.0.load(Relaxed);
                if self.id != 0 && revision != u64::MAX {
                    slot.set(Some(Memo {
                        table: self.id,
                        key: key_bits,
                        revision,
                        entry,
                    }));
                }
                if entry.valid_from <= current {
                    LookupOutcome::RwLockHit(entry.value)
                } else {
                    LookupOutcome::Miss
                }
            })
        } else {
            LookupOutcome::Miss
        };
        STRIPE.with(|&idx| {
            let stats = &self.readers[idx];
            match outcome {
                LookupOutcome::TlsHit(_) => &stats.tls_hits,
                LookupOutcome::RwLockHit(_) => &stats.rwlock_hits,
                LookupOutcome::Miss => &stats.misses,
            }
            .fetch_add(1, Relaxed);
        });
        match outcome {
            LookupOutcome::TlsHit(v) | LookupOutcome::RwLockHit(v) => Some(v),
            LookupOutcome::Miss => None,
        }
    }
    fn insert(&self, key: K, value: ExprId, valid_from: DeclId) {
        if self.limit == 0 {
            return;
        }
        let hash = FxBuildHasher.hash_one(key) as usize;
        let shard_idx = hash % SHARDS;
        let shard = &self.shards[shard_idx];
        let key_bits = key.bits();
        let covered_by_tls = self.kind.with_memo(|slots| {
            if let Some(m) = slots[hash % MEMOS].get() {
                m.table == self.id
                    && m.key == key_bits
                    && m.revision == shard.revision.0.load(Acquire)
                    && m.entry.valid_from <= valid_from
            } else {
                false
            }
        });
        if covered_by_tls {
            return;
        }
        if shard.len.load(Acquire) != 0 {
            let entries = shard.entries.read().expect("session cache reader");
            if let Some(&old) = entries.map.get(&key) {
                if valid_from >= old.valid_from {
                    return;
                }
            }
        }
        let mut entries = shard.entries.write().expect("session cache writer");
        let revised = if let Some(old) = entries.map.get_mut(&key) {
            if valid_from >= old.valid_from {
                return;
            }
            *old = Entry { valid_from, value };
            true
        } else {
            let full = entries.map.len() == self.limit;
            if full {
                let oldest = entries
                    .fifo
                    .pop_front()
                    .expect("full shard has an oldest entry");
                entries.map.remove(&oldest);
                entries.evictions += 1;
            }
            entries.map.insert(key, Entry { valid_from, value });
            entries.fifo.push_back(key);
            entries.inserts += 1;
            if !full {
                shard.len.store(entries.map.len(), Release);
            }
            full
        };
        if valid_from.0 >= self.base_cutoff {
            let bit = 1u64 << shard_idx;
            if (self.dirty_shards.load(Acquire) & bit) == 0 {
                self.dirty_shards.fetch_or(bit, Release);
            }
        }
        if revised {
            // Only positive lookups are memoized. An insertion without eviction
            // leaves all existing witnesses valid. Saturation permanently disables hits.
            let revision = shard.revision.0.load(Relaxed).saturating_add(1);
            shard.revision.0.store(revision, Release);
        }
    }
    fn retain_below_with_stats(&mut self, base_decl_id: u32) -> RetainStats {
        let mut stats = RetainStats::default();
        if self.limit == 0 {
            return stats;
        }
        const _: () = assert!(SHARDS == 64);
        let cutoff = self.base_cutoff;
        let mut mask = if base_decl_id >= cutoff {
            self.dirty_shards.swap(0, AcqRel)
        } else {
            self.dirty_shards.store(0, Release);
            u64::MAX
        };
        while mask != 0 {
            let shard_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let shard = &self.shards[shard_idx];
            if shard.len.load(Acquire) == 0 {
                continue;
            }
            let mut guard = shard.entries.write().expect("session cache retain");
            stats.shards_scanned += 1;
            let Entries {
                map,
                fifo,
                evictions,
                ..
            } = &mut *guard;
            let before = map.len();
            if before == 0 {
                continue;
            }
            stats.entries_visited += before;
            map.retain(|_, entry| entry.valid_from.0 < base_decl_id);
            let after = map.len();
            let removed = before - after;
            if removed > 0 {
                fifo.retain(|k| map.contains_key(k));
                *evictions += removed as u64;
                stats.entries_evicted += removed;
                shard.len.store(after, Release);
                let revision = shard.revision.0.load(Relaxed).saturating_add(1);
                shard.revision.0.store(revision, Release);
            }
            // Partial cleanup (`base_decl_id > cutoff`) can retain entries with
            // `cutoff <= valid_from < base_decl_id`; keep this shard's dirty bit set so
            // a subsequent tighter `retain_below(cutoff)` will still evict them.
            if base_decl_id > cutoff && map.values().any(|entry| entry.valid_from.0 >= cutoff) {
                self.dirty_shards.fetch_or(1u64 << shard_idx, Release);
            }
        }
        stats
    }
    fn stats(&self) -> TableCacheStats {
        let mut s = TableCacheStats::default();
        for stripe in &self.readers {
            s.tls_hits += stripe.tls_hits.load(Relaxed);
            s.rwlock_hits += stripe.rwlock_hits.load(Relaxed);
            s.misses += stripe.misses.load(Relaxed);
        }
        for shard in &self.shards {
            let entries = shard.entries.read().expect("session cache stats");
            s.inserts += entries.inserts;
            s.evictions += entries.evictions;
        }
        s
    }
}

pub struct MonotonicSessionCache {
    arena_id: u64,
    policy: Option<CheckPolicy>,
    whnf: Table<ExprId>,
    infer_type: Table<ExprId>,
    defeq_true: Table<(ExprId, ExprId)>,
}
impl MonotonicSessionCache {
    /// Each of the three tables has 64 independent, FIFO-bounded shards.
    /// A zero capacity disables storage while retaining lookup statistics.
    ///
    /// Bound to `arena.arena_id()` rather than borrowing `&GlobalArena`, allowing
    /// persistent daemon sessions to mutably append/roll back `GlobalArena` between
    /// requests while retaining `< base_decl_id` cache entries via `retain_below`.
    pub fn new(arena: &GlobalArena, max_entries_per_shard: usize) -> Self {
        Self::build(arena.arena_id(), None, max_entries_per_shard, u32::MAX)
    }

    /// Create a session cache tagged with a specific `CheckPolicy` so mismatched
    /// policy reuse is rejected when attached to a `KernelEnv`.
    pub fn new_with_policy(
        arena: &GlobalArena,
        max_entries_per_shard: usize,
        policy: CheckPolicy,
    ) -> Self {
        Self::build(arena.arena_id(), Some(policy), max_entries_per_shard, u32::MAX)
    }

    /// Create a policy-tagged session cache with a known base declaration boundary so
    /// base inserts (`valid_from < base_decl_id`) never mark delta dirty bits.
    pub fn new_with_policy_and_base_cutoff(
        arena: &GlobalArena,
        max_entries_per_shard: usize,
        policy: CheckPolicy,
        base_decl_id: u32,
    ) -> Self {
        Self::build(
            arena.arena_id(),
            Some(policy),
            max_entries_per_shard,
            base_decl_id,
        )
    }

    fn build(
        arena_id: u64,
        policy: Option<CheckPolicy>,
        max_entries_per_shard: usize,
        base_cutoff: u32,
    ) -> Self {
        Self {
            arena_id,
            policy,
            whnf: Table::new(TableKind::Whnf, max_entries_per_shard, base_cutoff),
            infer_type: Table::new(TableKind::InferType, max_entries_per_shard, base_cutoff),
            defeq_true: Table::new(TableKind::DefeqTrue, max_entries_per_shard, base_cutoff),
        }
    }

    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.arena_id
    }

    #[inline]
    pub fn policy(&self) -> Option<CheckPolicy> {
        self.policy
    }

    fn owns(&self, id: ClosedExprId<'_>) -> bool {
        self.arena_id == id.arena.arena_id()
    }
    pub fn get_whnf<'a>(
        &self,
        key: ClosedExprId<'a>,
        current_decl: DeclId,
    ) -> Option<ClosedExprId<'a>> {
        self.whnf
            .get(key.id, current_decl, self.owns(key))
            .and_then(|id| ClosedExprId::try_from_arena(key.arena, id))
    }
    pub fn insert_whnf(&self, key: ClosedExprId<'_>, value: ClosedExprId<'_>, valid_from: DeclId) {
        if self.owns(key) && self.owns(value) {
            self.whnf.insert(key.id, value.id, valid_from)
        }
    }
    pub fn get_infer_type<'a>(
        &self,
        key: ClosedExprId<'a>,
        current_decl: DeclId,
    ) -> Option<ClosedExprId<'a>> {
        self.infer_type
            .get(key.id, current_decl, self.owns(key))
            .and_then(|id| ClosedExprId::try_from_arena(key.arena, id))
    }
    pub fn insert_infer_type(
        &self,
        key: ClosedExprId<'_>,
        value: ClosedExprId<'_>,
        valid_from: DeclId,
    ) {
        if self.owns(key) && self.owns(value) {
            self.infer_type.insert(key.id, value.id, valid_from)
        }
    }
    pub fn get_defeq_true(
        &self,
        a: ClosedExprId<'_>,
        b: ClosedExprId<'_>,
        current_decl: DeclId,
    ) -> bool {
        self.defeq_true
            .get(
                (a.id.min(b.id), a.id.max(b.id)),
                current_decl,
                self.owns(a) && self.owns(b),
            )
            .is_some()
    }
    pub fn insert_defeq_true(&self, a: ClosedExprId<'_>, b: ClosedExprId<'_>, valid_from: DeclId) {
        if self.owns(a) && self.owns(b) {
            self.defeq_true
                .insert((a.id.min(b.id), a.id.max(b.id)), a.id, valid_from)
        }
    }
    /// Record the verified base declaration boundary so subsequent `retain_below(base_decl_id)`
    /// calls only lock and scan shards that received entries with `valid_from >= base_decl_id`.
    ///
    /// Takes `&mut self` to statically enforce exclusive access (no concurrent worker inserts)
    /// while recomputing the dirty-shard bitmask against pre-existing entries.
    pub fn mark_base_cutoff(&mut self, base_decl_id: u32) {
        self.whnf.mark_base_cutoff(base_decl_id);
        self.infer_type.mark_base_cutoff(base_decl_id);
        self.defeq_true.mark_base_cutoff(base_decl_id);
    }
    /// Retain cached entries with `valid_from < DeclId(base_decl_id)` across all
    /// three tables, evicting entries with `valid_from >= DeclId(base_decl_id)` and
    /// bumping modified shard revisions to invalidate stale worker TLS memos.
    ///
    /// Takes `&mut self` to statically enforce exclusive access (no active worker threads).
    pub fn retain_below(&mut self, base_decl_id: u32) {
        let _ = self.retain_below_with_stats(base_decl_id);
    }
    /// Like `retain_below`, returning cleanup scan/eviction counters.
    pub fn retain_below_with_stats(&mut self, base_decl_id: u32) -> RetainStats {
        let mut total = self.whnf.retain_below_with_stats(base_decl_id);
        total.add_assign(self.infer_type.retain_below_with_stats(base_decl_id));
        total.add_assign(self.defeq_true.retain_below_with_stats(base_decl_id));
        total
    }
    /// Evict all cached entries across all three tables and invalidate TLS memos.
    pub fn clear(&mut self) {
        self.retain_below(0);
    }
    /// Per-table, per-counter relaxed snapshots; exact once workers have joined.
    pub fn detailed_stats(&self) -> DetailedCacheStats {
        DetailedCacheStats {
            whnf: self.whnf.stats(),
            infer_type: self.infer_type.stats(),
            defeq_true: self.defeq_true.stats(),
        }
    }
    /// Per-counter relaxed snapshots; exact once workers have joined.
    pub fn stats(&self) -> CacheStats {
        let d = self.detailed_stats();
        let mut s = CacheStats::default();
        for t in [d.whnf, d.infer_type, d.defeq_true] {
            s.hits += t.tls_hits + t.rwlock_hits;
            s.misses += t.misses;
            s.inserts += t.inserts;
            s.evictions += t.evictions;
        }
        s
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn shards_are_cache_line_aligned() {
        assert!(std::mem::align_of::<Shard<ExprId>>() >= 64);
    }

    #[test]
    fn empty_shard_fast_path_skips_rwlock() {
        let mut arena = GlobalArena::new();
        let raw_a = arena.intern_nat_u64(1);
        let raw_b = arena.intern_nat_u64(2);
        let a = ClosedExprId::try_from_arena(&arena, raw_a).unwrap();
        let b = ClosedExprId::try_from_arena(&arena, raw_b).unwrap();
        let mut cache = MonotonicSessionCache::new(&arena, 8);

        let whnf_shard = FxBuildHasher.hash_one(a.id) as usize % SHARDS;
        let defeq_key = (a.id.min(b.id), a.id.max(b.id));
        let defeq_shard = FxBuildHasher.hash_one(defeq_key) as usize % SHARDS;

        // Holding write guards on empty shards proves get_* never touches RwLock::read().
        {
            let _whnf_w = cache.whnf.shards[whnf_shard].entries.write().unwrap();
            let _infer_w = cache.infer_type.shards[whnf_shard].entries.write().unwrap();
            let _defeq_w = cache.defeq_true.shards[defeq_shard]
                .entries
                .write()
                .unwrap();
            assert_eq!(cache.get_whnf(a, DeclId(10)), None);
            assert_eq!(cache.get_infer_type(a, DeclId(10)), None);
            assert!(!cache.get_defeq_true(a, b, DeclId(10)));
        }

        let d = cache.detailed_stats();
        for t in [d.whnf, d.infer_type, d.defeq_true] {
            assert_eq!(t.tls_hits, 0);
            assert_eq!(t.rwlock_hits, 0);
            assert_eq!(t.misses, 1);
            assert_eq!(t.inserts, 0);
            assert_eq!(t.evictions, 0);
        }
        assert_eq!(cache.stats().misses, 3);

        // Emptying a shard via retain_below also restores the zero-lock empty-shard fast path
        // and invalidates any previously warmed TLS memo.
        cache.insert_whnf(a, b, DeclId(10));
        assert_eq!(cache.get_whnf(a, DeclId(10)), Some(b));
        cache.retain_below(10);
        {
            let _whnf_w = cache.whnf.shards[whnf_shard].entries.write().unwrap();
            assert_eq!(cache.get_whnf(a, DeclId(20)), None);
        }
        let d2 = cache.detailed_stats();
        assert_eq!(d2.whnf.tls_hits, 0);
        assert_eq!(d2.whnf.rwlock_hits, 1);
        assert_eq!(d2.whnf.misses, 2);
        assert_eq!(d2.whnf.inserts, 1);
        assert_eq!(d2.whnf.evictions, 1);
    }

    #[test]
    fn per_table_tls_isolation_and_detailed_stats_accuracy() {
        let mut arena = GlobalArena::new();
        let raw_a = arena.intern_nat_u64(10);
        let raw_b = arena.intern_nat_u64(20);
        let raw_c = arena.intern_nat_u64(30);
        let a = ClosedExprId::try_from_arena(&arena, raw_a).unwrap();
        let b = ClosedExprId::try_from_arena(&arena, raw_b).unwrap();
        let c = ClosedExprId::try_from_arena(&arena, raw_c).unwrap();
        let cache = MonotonicSessionCache::new(&arena, 8);

        cache.insert_whnf(a, b, DeclId(5));
        cache.insert_infer_type(a, c, DeclId(5));
        cache.insert_defeq_true(a, b, DeclId(5));

        // First lookup in each table hits RwLock and warms that table's isolated TLS slot.
        assert_eq!(cache.get_whnf(a, DeclId(5)), Some(b));
        assert_eq!(cache.get_infer_type(a, DeclId(5)), Some(c));
        assert!(cache.get_defeq_true(a, b, DeclId(5)));

        // Interleaved lookups on identical ExprId `a` do not evict one another across tables.
        for d in 5..15 {
            assert_eq!(cache.get_whnf(a, DeclId(d)), Some(b));
            assert_eq!(cache.get_infer_type(a, DeclId(d)), Some(c));
            assert!(cache.get_defeq_true(b, a, DeclId(d)));
        }

        // TLS slot matches (table, key, revision) with valid_from > current -> miss, not hit.
        assert_eq!(cache.get_whnf(a, DeclId(4)), None);

        let d = cache.detailed_stats();
        assert_eq!(
            d.whnf,
            TableCacheStats {
                tls_hits: 10,
                rwlock_hits: 1,
                misses: 1,
                inserts: 1,
                evictions: 0,
            }
        );
        assert_eq!(
            d.infer_type,
            TableCacheStats {
                tls_hits: 10,
                rwlock_hits: 1,
                misses: 0,
                inserts: 1,
                evictions: 0,
            }
        );
        assert_eq!(
            d.defeq_true,
            TableCacheStats {
                tls_hits: 10,
                rwlock_hits: 1,
                misses: 0,
                inserts: 1,
                evictions: 0,
            }
        );
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 33,
                misses: 1,
                inserts: 3,
                evictions: 0,
            }
        );

        // Verify insert avoids RwLock::write() on both TLS hit and read-lock hit.
        let shard_idx = FxBuildHasher.hash_one(a.id) as usize % SHARDS;
        let b1 = Barrier::new(2);
        let b2 = Barrier::new(2);
        let b3 = Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                // Warm worker TLS memo, then verify insert runs while write guard is held.
                assert_eq!(cache.get_whnf(a, DeclId(5)), Some(b));
                b1.wait();
                b2.wait();
                cache.insert_whnf(a, c, DeclId(5));
                cache.insert_whnf(a, c, DeclId(12));
                b3.wait();
            });
            b1.wait();
            let write_guard = cache.whnf.shards[shard_idx].entries.write().unwrap();
            b2.wait();
            b3.wait();
            drop(write_guard);
        });

        // Cold-TLS worker avoids write() via read() check while main thread holds read guard.
        std::thread::scope(|s| {
            let _read_guard = cache.whnf.shards[shard_idx].entries.read().unwrap();
            s.spawn(|| {
                cache.insert_whnf(a, c, DeclId(9));
            })
            .join()
            .unwrap();
        });

        // Earlier valid_from still updates the entry.
        cache.insert_whnf(a, c, DeclId(3));
        assert_eq!(cache.get_whnf(a, DeclId(3)), Some(c));
        let d_after = cache.detailed_stats();
        assert_eq!(d_after.whnf.inserts, 1);
        assert_eq!(d_after.whnf.evictions, 0);
    }

    #[test]
    fn retain_below_multi_thread_soundness() {
        let mut arena = GlobalArena::new();
        let raw_ids: Vec<_> = (0..512).map(|n| arena.intern_nat_u64(n)).collect();
        let all_ids: Vec<_> = raw_ids
            .into_iter()
            .map(|id| ClosedExprId::try_from_arena(&arena, id).unwrap())
            .collect();
        // Pick 16 keys with distinct TLS slots for whnf/infer_type, and 16 pairs with
        // distinct TLS slots for defeq_true, so every entry sits in TLS before retain_below.
        let mut used_slots = [false; MEMOS];
        let mut ids = Vec::with_capacity(16);
        for &id in &all_ids {
            let slot = FxBuildHasher.hash_one(id.id) as usize % MEMOS;
            if !used_slots[slot] {
                used_slots[slot] = true;
                ids.push(id);
                if ids.len() == 16 {
                    break;
                }
            }
        }
        assert_eq!(ids.len(), 16);

        let mut used_pair_slots = [false; MEMOS];
        let mut pairs = Vec::with_capacity(16);
        for (i, &a) in all_ids.iter().enumerate() {
            for &b in all_ids.iter().skip(i + 1) {
                let key = (a.id.min(b.id), a.id.max(b.id));
                let slot = FxBuildHasher.hash_one(key) as usize % MEMOS;
                if !used_pair_slots[slot] {
                    used_pair_slots[slot] = true;
                    pairs.push((a, b));
                    break;
                }
            }
            if pairs.len() == 16 {
                break;
            }
        }
        assert_eq!(pairs.len(), 16);

        let cache = RwLock::new(MonotonicSessionCache::new(&arena, 8));
        let base = 50u32;
        let expected_kept = 7u64;
        let expected_evicted = 9u64;
        {
            let cache_r = cache.read().unwrap();
            for i in 0..16 {
                let vf = DeclId((i as u32) * 5 + 15); // 0..7 => <50 (15..45), 7..16 => >=50 (50..90)
                let val = ids[(i + 1) % ids.len()];
                cache_r.insert_whnf(ids[i], val, vf);
                cache_r.insert_infer_type(ids[i], val, vf);
                cache_r.insert_defeq_true(pairs[i].0, pairs[i].1, vf);
            }
        }

        let workers = 4;
        let b_warmed = Barrier::new(workers + 1);
        let b_retained = Barrier::new(workers + 1);
        std::thread::scope(|s| {
            for _ in 0..workers {
                let (ids, pairs, cache, b_warmed, b_retained) =
                    (&ids, &pairs, &cache, &b_warmed, &b_retained);
                s.spawn(move || {
                    // Phase 1: two passes guarantee every worker holds all 16 entries in TLS.
                    {
                        let cache = cache.read().unwrap();
                        for _ in 0..2 {
                            for i in 0..16 {
                                let val = ids[(i + 1) % ids.len()];
                                assert_eq!(cache.get_whnf(ids[i], DeclId(200)), Some(val));
                                assert_eq!(cache.get_infer_type(ids[i], DeclId(200)), Some(val));
                                assert!(cache.get_defeq_true(pairs[i].0, pairs[i].1, DeclId(200)));
                            }
                        }
                    }
                    b_warmed.wait();
                    b_retained.wait();

                    // Phase 2: entries < base survive; entries >= base are invalidated even in TLS.
                    let cache = cache.read().unwrap();
                    for round in 0..2 {
                        for i in 0..16 {
                            let vf = (i as u32) * 5 + 15;
                            let val = ids[(i + 1) % ids.len()];
                            if vf < base {
                                assert_eq!(
                                    cache.get_whnf(ids[i], DeclId(200)),
                                    Some(val),
                                    "whnf round {round} idx {i}"
                                );
                                assert_eq!(
                                    cache.get_infer_type(ids[i], DeclId(200)),
                                    Some(val),
                                    "infer round {round} idx {i}"
                                );
                                assert!(
                                    cache.get_defeq_true(pairs[i].0, pairs[i].1, DeclId(200)),
                                    "defeq round {round} idx {i}"
                                );
                            } else {
                                assert_eq!(
                                    cache.get_whnf(ids[i], DeclId(200)),
                                    None,
                                    "whnf stale round {round} idx {i}"
                                );
                                assert_eq!(
                                    cache.get_infer_type(ids[i], DeclId(200)),
                                    None,
                                    "infer stale round {round} idx {i}"
                                );
                                assert!(
                                    !cache.get_defeq_true(pairs[i].0, pairs[i].1, DeclId(200)),
                                    "defeq stale round {round} idx {i}"
                                );
                            }
                        }
                    }
                });
            }
            b_warmed.wait();
            cache.write().unwrap().retain_below(base);
            b_retained.wait();
        });

        let mut cache = cache.into_inner().unwrap();

        let d = cache.detailed_stats();
        for t in [d.whnf, d.infer_type, d.defeq_true] {
            assert_eq!(t.inserts, 16);
            assert_eq!(t.evictions, expected_evicted);
            assert_eq!(t.inserts - t.evictions, expected_kept);
            assert_eq!(t.misses, (workers as u64) * 2 * expected_evicted);
            assert_eq!(
                t.tls_hits + t.rwlock_hits,
                (workers as u64) * (2 * 16 + 2 * expected_kept)
            );
            assert!(t.tls_hits >= (workers as u64) * (16 + expected_kept));
        }

        // retain_below(0) evicts all remaining entries across all 3 tables.
        cache.retain_below(0);
        let d0 = cache.detailed_stats();
        for t in [d0.whnf, d0.infer_type, d0.defeq_true] {
            assert_eq!(t.evictions, 16);
        }
        for i in 0..16 {
            assert_eq!(cache.get_whnf(ids[i], DeclId(200)), None);
            assert_eq!(cache.get_infer_type(ids[i], DeclId(200)), None);
            assert!(!cache.get_defeq_true(pairs[i].0, pairs[i].1, DeclId(200)));
        }
    }

    #[test]
    fn retain_below_preserves_fifo_order_for_subsequent_evictions() {
        let mut arena = GlobalArena::new();
        let raw_ids: Vec<_> = (0..512).map(|n| arena.intern_nat_u64(n)).collect();
        let ids: Vec<_> = raw_ids
            .into_iter()
            .map(|id| ClosedExprId::try_from_arena(&arena, id).unwrap())
            .collect();
        // Pick 3 keys mapping to the exact same shard.
        let target_shard = FxBuildHasher.hash_one(ids[0].id) as usize % SHARDS;
        let same_shard: Vec<_> = ids
            .iter()
            .copied()
            .filter(|k| FxBuildHasher.hash_one(k.id) as usize % SHARDS == target_shard)
            .take(3)
            .collect();
        assert_eq!(same_shard.len(), 3);
        let [k0, k1, k2] = [same_shard[0], same_shard[1], same_shard[2]];

        let mut cache = MonotonicSessionCache::new(&arena, 2);
        cache.insert_whnf(k0, k0, DeclId(5));
        cache.insert_whnf(k1, k1, DeclId(20));
        // Evict k1 (>= 10), keep k0 (< 10).
        cache.retain_below(10);
        assert_eq!(cache.get_whnf(k0, DeclId(50)), Some(k0));
        assert_eq!(cache.get_whnf(k1, DeclId(50)), None);
        // Shard now has len 1 (< limit 2), so inserting k2 does not evict k0.
        cache.insert_whnf(k2, k2, DeclId(8));
        assert_eq!(cache.get_whnf(k0, DeclId(50)), Some(k0));
        assert_eq!(cache.get_whnf(k2, DeclId(50)), Some(k2));
        // Inserting k1 now fills past limit 2 and must evict oldest surviving key k0.
        cache.insert_whnf(k1, k1, DeclId(9));
        assert_eq!(cache.get_whnf(k0, DeclId(50)), None);
        assert_eq!(cache.get_whnf(k1, DeclId(50)), Some(k1));
        assert_eq!(cache.get_whnf(k2, DeclId(50)), Some(k2));
        let w = cache.detailed_stats().whnf;
        assert_eq!(w.inserts, 4);
        assert_eq!(w.evictions, 2);
    }

    #[test]
    fn decoupled_cache_survives_arena_mutation_and_rollback() {
        let mut arena = GlobalArena::new();
        let base_a = arena.intern_nat_u64(100);
        let base_b = arena.intern_nat_u64(200);
        let base_ckpt = arena.checkpoint();

        let mut cache = MonotonicSessionCache::new_with_policy(&arena, 8, CheckPolicy::OleanLibrary);
        assert_eq!(cache.arena_id(), arena.arena_id());
        assert_eq!(cache.policy(), Some(CheckPolicy::OleanLibrary));

        {
            let ca = ClosedExprId::try_from_arena(&arena, base_a).unwrap();
            let cb = ClosedExprId::try_from_arena(&arena, base_b).unwrap();
            cache.insert_whnf(ca, cb, DeclId(3));
            cache.insert_infer_type(ca, cb, DeclId(3));
            cache.insert_defeq_true(ca, cb, DeclId(3));
        }

        // Mutate `arena` while `cache` remains alive (impossible when `cache` borrowed `&arena`).
        let delta_x = arena.intern_nat_u64(999);
        {
            let ca = ClosedExprId::try_from_arena(&arena, base_a).unwrap();
            let cb = ClosedExprId::try_from_arena(&arena, base_b).unwrap();
            let cx = ClosedExprId::try_from_arena(&arena, delta_x).unwrap();
            cache.insert_whnf(cx, cb, DeclId(10));
            cache.insert_defeq_true(ca, cx, DeclId(10));
            assert_eq!(cache.get_whnf(ca, DeclId(12)), Some(cb));
            assert_eq!(cache.get_whnf(cx, DeclId(12)), Some(cb));
            assert!(cache.get_defeq_true(ca, cx, DeclId(12)));
        }

        // Roll back delta declarations and arena while keeping base cache entries.
        cache.retain_below(10);
        arena.rollback(base_ckpt);

        let ca = ClosedExprId::try_from_arena(&arena, base_a).unwrap();
        let cb = ClosedExprId::try_from_arena(&arena, base_b).unwrap();
        assert_eq!(cache.get_whnf(ca, DeclId(12)), Some(cb));
        assert_eq!(cache.get_infer_type(ca, DeclId(12)), Some(cb));
        assert!(cache.get_defeq_true(ca, cb, DeclId(12)));
        assert!(ClosedExprId::try_from_arena(&arena, delta_x).is_none());

        cache.clear();
        assert_eq!(cache.get_whnf(ca, DeclId(12)), None);
        assert_eq!(cache.get_infer_type(ca, DeclId(12)), None);
        assert!(!cache.get_defeq_true(ca, cb, DeclId(12)));
    }
}

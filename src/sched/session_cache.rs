//! Shared positive results for a single immutable declaration environment.
use crate::arena::intern::GlobalArena;
use crate::types::{expr_flags::HAS_FVAR, DeclId, ExprId};
use rustc_hash::{FxBuildHasher, FxHashMap};
use std::{
    cell::Cell,
    collections::VecDeque,
    hash::{BuildHasher, Hash},
    sync::{
        atomic::{
            AtomicU64, AtomicUsize,
            Ordering::{Acquire, Relaxed, Release},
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
        self.id == rhs.id && std::ptr::eq(self.arena, rhs.arena)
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
    static MEMO: [Cell<Option<Memo>>; MEMOS] = const { [const { Cell::new(None) }; MEMOS] };
    static STRIPE: usize = {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        NEXT.fetch_add(1,Relaxed) % SHARDS
    };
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
}
#[derive(Default)]
#[repr(align(64))]
struct ReadStats {
    hits: AtomicU64,
    misses: AtomicU64,
}

struct Table<K> {
    id: u64,
    shards: Box<[Shard<K>]>,
    readers: Box<[ReadStats]>,
    limit: usize,
}
impl<K: MemoKey> Table<K> {
    fn new(limit: usize) -> Self {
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
            })
            .collect();
        Self {
            id,
            shards,
            readers: (0..SHARDS).map(|_| ReadStats::default()).collect(),
            limit,
        }
    }
    fn get(&self, key: K, current: DeclId, same_arena: bool) -> Option<ExprId> {
        let value = if same_arena && self.limit != 0 {
            let hash = FxBuildHasher.hash_one(key) as usize;
            let shard = &self.shards[hash % SHARDS];
            MEMO.with(|slots| {
                let slot = &slots[hash % MEMOS];
                if let Some(m) = slot.get() {
                    if m.table == self.id
                        && m.key == key.bits()
                        && m.revision == shard.revision.0.load(Acquire)
                    {
                        return (m.entry.valid_from <= current).then_some(m.entry.value);
                    }
                }
                let entries = shard.entries.read().expect("session cache reader");
                let entry = *entries.map.get(&key)?;
                // Capture the witness and revision under the same read lock.
                let revision = shard.revision.0.load(Relaxed);
                if self.id != 0 && revision != u64::MAX {
                    slot.set(Some(Memo {
                        table: self.id,
                        key: key.bits(),
                        revision,
                        entry,
                    }));
                }
                (entry.valid_from <= current).then_some(entry.value)
            })
        } else {
            None
        };
        STRIPE.with(|&idx| {
            let stats = &self.readers[idx];
            if value.is_some() {
                &stats.hits
            } else {
                &stats.misses
            }
            .fetch_add(1, Relaxed);
        });
        value
    }
    fn insert(&self, key: K, value: ExprId, valid_from: DeclId) {
        if self.limit == 0 {
            return;
        }
        let shard = &self.shards[FxBuildHasher.hash_one(key) as usize % SHARDS];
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
            full
        };
        if revised {
            // Only positive lookups are memoized. An insertion without eviction
            // leaves all existing witnesses valid. Saturation permanently disables hits.
            let revision = shard.revision.0.load(Relaxed).saturating_add(1);
            shard.revision.0.store(revision, Release);
        }
    }
    fn add_stats(&self, s: &mut CacheStats) {
        for stripe in &self.readers {
            s.hits += stripe.hits.load(Relaxed);
            s.misses += stripe.misses.load(Relaxed);
        }
        for shard in &self.shards {
            let entries = shard.entries.read().expect("session cache stats");
            s.inserts += entries.inserts;
            s.evictions += entries.evictions;
        }
    }
}

pub struct MonotonicSessionCache<'a> {
    arena: &'a GlobalArena,
    whnf: Table<ExprId>,
    infer_type: Table<ExprId>,
    defeq_true: Table<(ExprId, ExprId)>,
}
impl<'a> MonotonicSessionCache<'a> {
    /// Each of the three tables has 64 independent, FIFO-bounded shards.
    /// A zero capacity disables storage while retaining lookup statistics.
    pub fn new(arena: &'a GlobalArena, max_entries_per_shard: usize) -> Self {
        Self {
            arena,
            whnf: Table::new(max_entries_per_shard),
            infer_type: Table::new(max_entries_per_shard),
            defeq_true: Table::new(max_entries_per_shard),
        }
    }
    fn owns(&self, id: ClosedExprId<'_>) -> bool {
        std::ptr::eq(self.arena, id.arena)
    }
    fn closed(&self, id: ExprId) -> ClosedExprId<'a> {
        ClosedExprId {
            arena: self.arena,
            id,
        }
    }
    pub fn get_whnf(
        &self,
        key: ClosedExprId<'_>,
        current_decl: DeclId,
    ) -> Option<ClosedExprId<'a>> {
        self.whnf
            .get(key.id, current_decl, self.owns(key))
            .map(|id| self.closed(id))
    }
    pub fn insert_whnf(&self, key: ClosedExprId<'_>, value: ClosedExprId<'_>, valid_from: DeclId) {
        if self.owns(key) && self.owns(value) {
            self.whnf.insert(key.id, value.id, valid_from)
        }
    }
    pub fn get_infer_type(
        &self,
        key: ClosedExprId<'_>,
        current_decl: DeclId,
    ) -> Option<ClosedExprId<'a>> {
        self.infer_type
            .get(key.id, current_decl, self.owns(key))
            .map(|id| self.closed(id))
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
    /// Per-counter relaxed snapshots; exact once workers have joined.
    pub fn stats(&self) -> CacheStats {
        let mut s = CacheStats::default();
        self.whnf.add_stats(&mut s);
        self.infer_type.add_stats(&mut s);
        self.defeq_true.add_stats(&mut s);
        s
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shards_are_cache_line_aligned() {
        assert!(std::mem::align_of::<Shard<ExprId>>() >= 64);
    }
}

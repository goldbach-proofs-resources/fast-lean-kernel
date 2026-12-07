//! Shared positive results for a single immutable declaration environment.
use crate::arena::intern::GlobalArena;
use crate::types::{expr_flags::HAS_FVAR, DeclId, ExprId};
use rustc_hash::{FxBuildHasher, FxHashMap};
use std::{
    collections::VecDeque,
    hash::{BuildHasher, Hash},
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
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

struct Entry<V> {
    valid_from: DeclId,
    value: V,
}
struct Entries<K, V> {
    map: FxHashMap<K, Entry<V>>,
    fifo: VecDeque<K>,
}
#[repr(align(64))]
struct Shard<K, V> {
    entries: RwLock<Entries<K, V>>,
    hits: AtomicU64,
    misses: AtomicU64,
    inserts: AtomicU64,
    evictions: AtomicU64,
}

struct Table<K, V> {
    shards: Box<[Shard<K, V>]>,
    limit: usize,
}
impl<K: Copy + Eq + Hash, V: Copy> Table<K, V> {
    fn new(limit: usize) -> Self {
        let shards = (0..SHARDS)
            .map(|_| Shard {
                entries: RwLock::new(Entries {
                    map: FxHashMap::default(),
                    fifo: VecDeque::new(),
                }),
                hits: 0.into(),
                misses: 0.into(),
                inserts: 0.into(),
                evictions: 0.into(),
            })
            .collect();
        Self { shards, limit }
    }
    fn shard(&self, key: K) -> &Shard<K, V> {
        &self.shards[FxBuildHasher.hash_one(key) as usize % SHARDS]
    }
    fn get(&self, key: K, current: DeclId, same_arena: bool) -> Option<V> {
        let shard = self.shard(key);
        let value = if same_arena {
            let entries = shard.entries.read().expect("session cache reader");
            entries
                .map
                .get(&key)
                .filter(|e| e.valid_from <= current)
                .map(|e| e.value)
        } else {
            None
        };
        if value.is_some() {
            &shard.hits
        } else {
            &shard.misses
        }
        .fetch_add(1, Relaxed);
        value
    }
    fn insert(&self, key: K, value: V, valid_from: DeclId) {
        if self.limit == 0 {
            return;
        }
        let shard = self.shard(key);
        let mut entries = shard.entries.write().expect("session cache writer");
        if let Some(old) = entries.map.get_mut(&key) {
            // Keep witness and timestamp together: a later result cannot be backdated.
            if valid_from < old.valid_from {
                *old = Entry { valid_from, value }
            }
            return;
        }
        if entries.map.len() == self.limit {
            let oldest = entries
                .fifo
                .pop_front()
                .expect("full shard has an oldest entry");
            entries.map.remove(&oldest);
            shard.evictions.fetch_add(1, Relaxed);
        }
        entries.map.insert(key, Entry { valid_from, value });
        entries.fifo.push_back(key);
        shard.inserts.fetch_add(1, Relaxed);
    }
    fn add_stats(&self, s: &mut CacheStats) {
        for shard in &self.shards {
            s.hits += shard.hits.load(Relaxed);
            s.misses += shard.misses.load(Relaxed);
            s.inserts += shard.inserts.load(Relaxed);
            s.evictions += shard.evictions.load(Relaxed);
        }
    }
}

pub struct MonotonicSessionCache<'a> {
    arena: &'a GlobalArena,
    whnf: Table<ExprId, ExprId>,
    infer_type: Table<ExprId, ExprId>,
    defeq_true: Table<(ExprId, ExprId), ()>,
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
                .insert((a.id.min(b.id), a.id.max(b.id)), (), valid_from)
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
        assert!(std::mem::align_of::<Shard<ExprId, ExprId>>() >= 64);
    }
}

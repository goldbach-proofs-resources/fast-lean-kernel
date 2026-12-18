//! Compact hash tables for one bounded-lifetime worker `Heap`.
//!
//! All hash fingerprints are lookup hints only; every hit checks full key equality.

use super::{Val, V};

pub(crate) trait Fingerprint: Eq {
    fn fingerprint(self) -> u32;
}

#[inline(always)]
pub(crate) fn fold(x: u32, y: u32) -> u32 {
    x.wrapping_mul(0x9e37_79b1).rotate_left(11) ^ y
}

#[inline(always)]
pub(crate) fn mix(x: u32, y: u32) -> u32 {
    fold(x, y).wrapping_mul(0x85eb_ca6b)
}

impl Fingerprint for Val {
    #[inline(always)]
    fn fingerprint(self) -> u32 {
        let (x, y) = match self {
            Val::App(..) => unreachable!("App nodes are interned via Check::reg"),
            Val::Pi(d, s) => (fold(d, s.0) ^ 0x172d_7111, s.1),
            Val::Lam(d, s) => (fold(d, s.0) ^ 0x537a_dc47, s.1),
            Val::Let(d, v, b) => (fold(d, v) ^ 0xed4e_7789, b),
            Val::Proj(n, i, v) => (fold(n, i) ^ 0xfb77_836d, v),
            Val::Const(n, l) => (n ^ 0x615b_e7ab, l),
            Val::Local(i, t) => (i ^ 0x3972_5e09, t),
            Val::Small(n) => (((n >> 32) as u32) ^ 0x1423_3e5d, n as u32),
            Val::Big(i) => (2, i),
            Val::Str(i) => (3, i),
            Val::Sort(u) => (4, u),
        };
        mix(x, y)
    }
}

/// Open-addressing index storing `(id << 32) | hash32` per slot so resizing
/// never revisits the backing value vector. Slot value `0` denotes empty
/// (value ID `0` is reserved and never inserted).
#[derive(Default)]
pub(crate) struct Index {
    entries: Vec<u64>,
    len: usize,
    shift: u32,
}

impl Index {
    pub(crate) fn with_capacity(expected_items: usize) -> Self {
        if expected_items == 0 {
            return Self::default();
        }
        let min_slots = (expected_items.saturating_mul(4) / 3)
            .saturating_add(1)
            .max(64);
        let Some(cap) = min_slots.checked_next_power_of_two() else {
            return Self::default();
        };
        let mut entries = Vec::new();
        if entries.try_reserve_exact(cap).is_err() {
            return Self::default();
        }
        entries.resize(cap, 0);
        let shift = cap.leading_zeros() + 1 - (usize::BITS - 32);
        Self {
            entries,
            len: 0,
            shift,
        }
    }

    #[cold]
    fn grow_with_min(&mut self, min_n: usize) {
        let n = (self.entries.len() * 2).max(min_n);
        let mut dest = vec![0u64; n];
        let shift = n.leading_zeros() + 1 - (usize::BITS - 32);
        let mask = n - 1;
        for &slot in &self.entries {
            if slot == 0 {
                continue;
            }
            let mut j = ((slot as u32) >> shift) as usize;
            while dest[j] != 0 {
                j = (j + 1) & mask;
            }
            dest[j] = slot;
        }
        self.entries = dest;
        self.shift = shift;
    }

    #[cold]
    fn grow(&mut self) {
        self.grow_with_min(16_384);
    }

    pub(crate) fn clear_and_shrink(&mut self, max_len: usize) {
        self.len = 0;
        if self.entries.len() > max_len {
            self.entries = Vec::new();
            self.shift = 0;
        } else {
            self.entries.fill(0);
        }
    }

    #[inline]
    pub(crate) fn is_empty_storage(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn drop_storage(&mut self) {
        self.entries = Vec::new();
        self.len = 0;
        self.shift = 0;
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, hash: u32, same: impl Fn(usize) -> bool) -> Option<u32> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut pos = (hash >> self.shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn register(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        if (self.len + 1) * 4 >= self.entries.len() * 3 {
            self.grow();
        }
        let mask = self.entries.len() - 1;
        let mut pos = (hash >> self.shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                self.entries[pos] = u64::from(hash) | ((next_id as u64) << 32);
                self.len += 1;
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline(always)]
    pub(crate) fn register_small(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        if (self.len + 1) * 4 >= self.entries.len() * 3 {
            self.grow_with_min(64);
        }
        let mask = self.entries.len() - 1;
        let mut pos = (hash >> self.shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                self.entries[pos] = u64::from(hash) | ((next_id as u64) << 32);
                self.len += 1;
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }

    /// O(probe) backward-shift deletion for `(id, hash)` without rebuilding the table.
    pub(crate) fn remove(&mut self, id: usize, hash: u32) {
        if self.entries.is_empty() {
            return;
        }
        let target = u64::from(hash) | ((id as u64) << 32);
        let mask = self.entries.len() - 1;
        let mut pos = (hash >> self.shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                return;
            }
            if slot == target {
                break;
            }
            pos = (pos + 1) & mask;
        }
        self.len = self.len.saturating_sub(1);
        let mut hole = pos;
        let mut cur = (hole + 1) & mask;
        loop {
            let slot = self.entries[cur];
            if slot == 0 {
                self.entries[hole] = 0;
                return;
            }
            let home = ((slot as u32) >> self.shift) as usize;
            let dist_cur = cur.wrapping_sub(home) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            if dist_hole < dist_cur {
                self.entries[hole] = slot;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }
}

/// Dense open-addressing index for append-only tables without deletion or skipped IDs
/// (used exclusively by `Heap::ids`, where `val` IDs are strictly dense `1..val.len()`).
/// Keeps `Index` (with `len` tracking and `remove()`) strictly separated for sparse callers
/// like `Heap::eids`.
#[derive(Default)]
pub(crate) struct DenseIndex {
    entries: Vec<u64>,
    shift: u32,
}

impl DenseIndex {
    #[cold]
    fn grow(&mut self) {
        let n = (self.entries.len() * 2).max(16_384);
        let mut dest = vec![0u64; n];
        let shift = n.leading_zeros() + 1 - (usize::BITS - 32);
        let mask = n - 1;
        for &slot in &self.entries {
            if slot == 0 {
                continue;
            }
            let mut j = ((slot as u32) >> shift) as usize;
            while dest[j] != 0 {
                j = (j + 1) & mask;
            }
            dest[j] = slot;
        }
        self.entries = dest;
        self.shift = shift;
    }

    pub(crate) fn clear_and_shrink(&mut self, max_len: usize) {
        if self.entries.len() > max_len {
            self.entries = Vec::new();
            self.shift = 0;
        } else {
            self.entries.fill(0);
        }
    }

    #[inline]
    pub(crate) fn insert<T: Fingerprint + Copy>(&mut self, keys: &[T], k: T) -> Option<u32> {
        self.register(keys.len(), k.fingerprint(), |id| keys[id] == k)
    }

    #[inline]
    pub(crate) fn register(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        if next_id * 4 >= self.entries.len() * 3 {
            self.grow();
        }
        let mask = self.entries.len() - 1;
        let mut pos = (hash >> self.shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                self.entries[pos] = u64::from(hash) | ((next_id as u64) << 32);
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// Fixed-size direct-mapped evaluation cache `(src_expr, env_key) -> V`.
/// Packs a 5-bit non-zero generation (`1..=31`, bits 59..64), 28-bit `src_expr`
/// (`< MAX_28BIT`, bits 31..59), and 31-bit `env_key` (`< ABS`, bits 0..31) into
/// a single `u64` key. Gives single-compare `get()` (zero second branch) while
/// making 31 consecutive `clear()` calls O(1) before zeroing the backing array.
pub(crate) struct ValueCache {
    slots: Box<[(u64, V); 1 << Self::BITS]>,
    gen_tag: u64,
    writes: usize,
}

impl Default for ValueCache {
    fn default() -> Self {
        Self {
            slots: vec![(0u64, 0u32); 1 << Self::BITS]
                .into_boxed_slice()
                .try_into()
                .expect("fixed ValueCache slot count"),
            gen_tag: Self::GEN_STEP,
            writes: 0,
        }
    }
}

impl ValueCache {
    const BITS: u32 = 18;
    const GEN_SHIFT: u32 = 59;
    const GEN_STEP: u64 = 1u64 << Self::GEN_SHIFT;
    const MAX_A: u32 = 1 << 28;
    const MAX_B: u32 = 1 << 31;

    #[inline(always)]
    fn pos(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - Self::BITS)) as usize
    }

    #[inline(always)]
    pub(crate) fn get(&self, a: u32, b: u32) -> V {
        debug_assert!(a < Self::MAX_A && b < Self::MAX_B);
        let key = self.gen_tag | ((a as u64) << 31) | (b as u64);
        let (k, v) = self.slots[Self::pos(key)];
        if k == key {
            v
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn put(&mut self, a: u32, b: u32, v: V) {
        debug_assert!(a < Self::MAX_A && b < Self::MAX_B);
        self.writes = self.writes.saturating_add(1);
        let key = self.gen_tag | ((a as u64) << 31) | (b as u64);
        self.slots[Self::pos(key)] = (key, v);
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.writes
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if self.writes == 0 {
            return;
        }
        self.writes = 0;
        self.gen_tag = self.gen_tag.wrapping_add(Self::GEN_STEP);
        if self.gen_tag == 0 {
            self.slots.fill((0, 0));
            self.gen_tag = Self::GEN_STEP;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_sparse_next_id_does_not_bloat_table_and_tracks_len() {
        let mut idx = Index::default();
        // Simulate `Heap::eids` where `env.len()` jumps due to skipped root/pad bindings.
        for k in 0..32usize {
            let sparse_id = (k + 1) * 100_000;
            let hash = fold(sparse_id as u32, 7);
            assert_eq!(idx.register(sparse_id, hash, |_| false), None);
        }
        assert_eq!(idx.len, 32);
        assert_eq!(
            idx.entries.len(),
            16_384,
            "sparse next_id must not trigger spurious grow() rehashes (got {})",
            idx.entries.len()
        );
        // Removing an entry keeps `len` accurate.
        let id0 = 100_000usize;
        idx.remove(id0, fold(id0 as u32, 7));
        assert_eq!(idx.len, 31);
    }

    #[test]
    fn value_cache_o1_clear_and_generation_wraparound() {
        let mut cache = ValueCache::default();
        assert_eq!(cache.get(0, 0), 0);
        // Empty clear is a no-op and preserves generation.
        let gen0 = cache.gen_tag;
        cache.clear();
        assert_eq!(cache.gen_tag, gen0);

        cache.put(0, 0, 42);
        cache.put(7, 9, 123);
        assert_eq!(cache.get(0, 0), 42);
        assert_eq!(cache.get(7, 9), 123);
        assert_eq!(cache.len(), 2);

        // O(1) generation-bumped clear invalidates prior entries without touching slots.
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.get(0, 0), 0);
        assert_eq!(cache.get(7, 9), 0);

        // Cycle through all remaining 30 non-zero generations to verify wraparound zeroing.
        for i in 1..=31u32 {
            cache.put(5, 6, 70 + i);
            assert_eq!(cache.get(5, 6), 70 + i);
            cache.clear();
            assert_eq!(cache.get(5, 6), 0);
        }
        assert_eq!(cache.gen_tag, ValueCache::GEN_STEP * 2);

        // `writes` must saturate instead of wrapping back to 0 (critical on 32-bit wasm32).
        cache.writes = usize::MAX;
        cache.put(9, 10, 55);
        assert_eq!(cache.len(), usize::MAX);
        assert_eq!(cache.get(9, 10), 55);
        cache.clear();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.get(9, 10), 0);
    }
}

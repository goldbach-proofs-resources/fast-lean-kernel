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

/// Fixed-size direct-mapped evaluation cache `(src_expr, env_key) -> V`.
/// Packs `(a, b)` into one `u64` key so `get()` uses a single 64-bit compare
/// (2 branches total, zero generation reload). `V = 0` is reserved sentinel,
/// so cleared `(0, 0)` slots return `0` even for `(a = 0, b = 0)`.
pub(crate) struct ValueCache {
    slots: Box<[(u64, V); 1 << Self::BITS]>,
    writes: usize,
}

impl Default for ValueCache {
    fn default() -> Self {
        Self {
            slots: vec![(0u64, 0u32); 1 << Self::BITS]
                .into_boxed_slice()
                .try_into()
                .expect("fixed ValueCache slot count"),
            writes: 0,
        }
    }
}

impl ValueCache {
    const BITS: u32 = 18;

    #[inline(always)]
    fn pos(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - Self::BITS)) as usize
    }

    #[inline(always)]
    pub(crate) fn get(&self, a: u32, b: u32) -> V {
        let key = ((a as u64) << 32) | (b as u64);
        let (k, v) = self.slots[Self::pos(key)];
        if k == key {
            v
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn put(&mut self, a: u32, b: u32, v: V) {
        self.writes += 1;
        let key = ((a as u64) << 32) | (b as u64);
        self.slots[Self::pos(key)] = (key, v);
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.writes
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.slots.fill((0, 0));
        self.writes = 0;
    }
}

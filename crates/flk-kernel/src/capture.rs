//! Exact `uses`-guided closure environment trimming for `kernel_v2`.
//!
//! Keeps only the free de Bruijn slots actually referenced by a binder body,
//! replacing unused intermediate slots with canonical placeholder `V = 1` and
//! preserving the exact universe substitution root. For bodies referencing
//! `BVar(k)` with `k >= 14` (`HIGH_USE`), resolves the exact sparse-word bitset
//! iteratively on the source DAG.

use rustc_hash::FxHashMap as Map;

use super::source::{
    ProgramView, BVAR_MASK, E, HIGH_USE, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_LAM, TAG_LET, TAG_PI,
    TAG_PROJ,
};
use super::{Check, Env, Scope, V2Error, R, V};

#[derive(Clone, Copy)]
struct Word {
    base: u32,
    bits: u32,
}

impl Word {
    #[inline]
    fn singleton(slot: u32) -> Self {
        let bit = slot % u32::BITS;
        Self {
            base: slot - bit,
            bits: 1u32 << bit,
        }
    }

    fn slots(mut self) -> impl Iterator<Item = usize> {
        std::iter::from_fn(move || {
            if self.bits == 0 {
                return None;
            }
            let i = self.base + self.bits.trailing_zeros();
            self.bits &= self.bits - 1;
            Some(i as usize)
        })
    }
}

#[derive(Clone)]
enum WordMask {
    Inline { words: [Word; 2], len: u8 },
    Heap(Vec<Word>),
}

impl WordMask {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            words: [Word { base: 0, bits: 0 }; 2],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Word] {
        match self {
            Self::Inline { words, len } => &words[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, w: Word) {
        match self {
            Self::Inline { words, len } => {
                let l = *len as usize;
                for existing in &mut words[..l] {
                    if existing.base == w.base {
                        existing.bits |= w.bits;
                        return;
                    }
                }
                if l < 2 {
                    words[l] = w;
                    *len = (l + 1) as u8;
                    if *len == 2 && words[0].base > words[1].base {
                        words.swap(0, 1);
                    }
                } else {
                    let mut v = Vec::with_capacity(4);
                    v.extend_from_slice(words);
                    v.push(w);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(w),
        }
    }

    fn normalize(&mut self) {
        if let Self::Heap(v) = self {
            v.sort_unstable_by_key(|w| w.base);
            v.dedup_by(|later, earlier| {
                if earlier.base != later.base {
                    return false;
                }
                earlier.bits |= later.bits;
                true
            });
        }
    }
}

#[derive(Default)]
pub(crate) struct Captures {
    // One word is sufficient for most masks even after HIGH_USE has
    // propagated through many binders. The top bit selects a sparse mask.
    masks: Map<E, u32>,
    wide: Vec<WordMask>,
    pending: Vec<E>,
    slots: Vec<V>,
}

const SPARSE: u32 = 1 << 31;

impl Captures {
    pub(crate) fn clear(&mut self) {
        // A transaction may reuse this heap with a different program.
        // Keep bounded storage but never retain expression IDs or spill indices.
        if self.masks.capacity() > 131_072 {
            self.masks = Map::default();
        } else {
            self.masks.clear();
        }
        if self.pending.capacity() > 4096 {
            self.pending = Vec::new();
        }
        self.wide.clear();
        if self.wide.capacity() > 4096 {
            self.wide = Vec::new();
        }
        self.slots.clear();
        if self.slots.capacity() > 4_096 {
            self.slots.shrink_to(256);
        }
    }

    fn resolve(&mut self, p: &ProgramView<'_>, root: E) {
        let mut pending = std::mem::take(&mut self.pending);
        pending.push(root);
        'visit: while let Some(&e) = pending.last() {
            let node = p.expr(e);
            let (a, b) = (node.a(), node.b());
            let mut children = [(0u32, false); 3];
            let child_len = match node.tag() {
                TAG_APP => {
                    children[0] = (a, false);
                    children[1] = (b, false);
                    2
                }
                TAG_PI | TAG_LAM => {
                    children[0] = (a, false);
                    children[1] = (b, true);
                    2
                }
                TAG_PROJ => {
                    children[0] = (b, false);
                    1
                }
                TAG_LET => {
                    let (ty, val) = p.lets[a as usize];
                    children[0] = (ty, false);
                    children[1] = (val, false);
                    children[2] = (b, true);
                    3
                }
                TAG_BVAR => 0,
                _ => 0,
            };
            let slice = &children[..child_len];
            let mut bits = 0;
            let mut sparse = false;
            if node.tag() == TAG_BVAR {
                if b < 31 {
                    bits = 1 << b;
                } else {
                    sparse = true;
                }
            }
            for &(child, bind) in slice {
                let uses = p.uses[child as usize];
                let code = if uses & HIGH_USE == 0 {
                    u32::from(uses & BVAR_MASK)
                } else if let Some(&code) = self.masks.get(&child) {
                    code
                } else {
                    pending.push(child);
                    continue 'visit;
                };
                // An out-of-line index cannot be shifted like a bitmask.
                // Resolve every child first, then merge sparse words below.
                sparse |= code & SPARSE != 0;
                bits |= code >> u32::from(bind);
            }
            if sparse {
                bits = self.resolve_sparse(p, node, slice);
            }
            self.masks.insert(e, bits);
            pending.pop();
        }
        self.pending = pending;
    }

    fn resolve_sparse(
        &mut self,
        p: &ProgramView<'_>,
        node: super::source::SrcExpr,
        children: &[(E, bool)],
    ) -> u32 {
        let mut mask = WordMask::new();
        if node.tag() == TAG_BVAR {
            mask.push(Word::singleton(node.b()));
        }
        for &(child, bind) in children {
            let uses = p.uses[child as usize];
            let code = if uses & HIGH_USE == 0 {
                u32::from(uses & BVAR_MASK)
            } else {
                self.masks[&child]
            };
            let short = [Word {
                base: 0,
                bits: code,
            }];
            let words = if code & SPARSE == 0 {
                &short[..]
            } else {
                self.wide[(code & !SPARSE) as usize].as_slice()
            };
            for &Word { base, bits } in words {
                if bind && base != 0 && (bits & 1) != 0 {
                    mask.push(Word::singleton(base - 1));
                }
                let shifted = bits >> u32::from(bind);
                if shifted != 0 {
                    mask.push(Word {
                        base,
                        bits: shifted,
                    });
                }
            }
        }
        mask.normalize();
        match mask.as_slice() {
            [] => 0,
            [Word { base: 0, bits }] if *bits < SPARSE => *bits,
            _ => {
                let index = self.wide.len();
                assert!(index < SPARSE as usize);
                self.wide.push(mask);
                SPARSE | index as u32
            }
        }
    }
}

impl Check<'_> {
    pub(crate) fn capture(&mut self, e: E, env: Env) -> R<Scope> {
        if env == 0 {
            return Ok(Scope(e, 0));
        }
        let needs = self.p.uses[e as usize];
        let top = self.h.env[env as usize];
        let sub = if (needs & OPEN_LEVELS) != 0 {
            top.sub
        } else {
            0
        };
        let root = self.h.roots[sub as usize];
        if top.slot == 0 || (needs & BVAR_MASK) < 2 {
            return Ok(Scope(e, root));
        }
        let mut bits = u32::from(needs & BVAR_MASK) >> 1;
        if needs & HIGH_USE != 0 {
            let captures = &mut self.h.captures;
            let code = match captures.masks.get(&e) {
                Some(&code) => code,
                None => {
                    captures.resolve(self.p, e);
                    captures.masks[&e]
                }
            };
            if code & SPARSE != 0 {
                return self.capture_sparse(e, env, root, code);
            }
            bits = code >> 1;
        }
        // Bit zero of the original mask is bound here. Retain the oldest
        // unchanged suffix of the surrounding environment when possible.
        let mut xs = [1; u32::BITS as usize - 1];
        let mut old = env;
        let mut scope = root;
        let mut last = 0;
        let mut len = 0;
        while bits != 0 {
            let row = &self.h.env[old as usize];
            if row.slot == 0 {
                return Err(V2Error::invalid("LOOSE_BVAR", "escaping bound variable"));
            }
            old = row.parent();
            if bits & 1 != 0 {
                xs[len] = row.slot;
            } else if row.slot != 1 {
                last = len + 1;
                scope = old;
            }
            bits >>= 1;
            len += 1;
        }
        if old != root {
            scope = root;
            last = len;
        } else if last == 0 {
            return Ok(Scope(e, env));
        }
        for &slot in xs[..last].iter().rev() {
            scope = self.push(scope, slot);
        }
        Ok(Scope(e, scope))
    }

    fn capture_sparse(&mut self, e: E, env: Env, root: Env, code: u32) -> R<Scope> {
        let captures = &mut self.h.captures;
        let words = captures.wide[(code & !SPARSE) as usize].as_slice();
        let xs = &mut captures.slots;
        xs.clear();
        let mut scope = root;
        let mut old = env;
        let mut last = 0usize;
        // Slot 0 belongs to the binder being built; slot i > 0 maps to
        // position i - 1 in the surrounding environment.
        for i in words.iter().copied().flat_map(Word::slots) {
            while xs.len() < i {
                let row = self.h.env[old as usize];
                if row.slot == 0 {
                    return Err(V2Error::invalid("LOOSE_BVAR", "escaping bound variable"));
                }
                let slot = if xs.len() + 1 == i { row.slot } else { 1 };
                xs.push(slot);
                old = row.parent();
                if slot != row.slot {
                    last = xs.len();
                    scope = old;
                }
            }
        }
        if old != root {
            last = xs.len();
            scope = root;
        } else if last == 0 {
            return Ok(Scope(e, env));
        }
        for i in (0..last).rev() {
            let slot = self.h.captures.slots[i];
            scope = self.push(scope, slot);
        }
        Ok(Scope(e, scope))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::{ExprInput, GlobalArena};
    use crate::types::{BinderInfo, LevelId, NameId};
    use crate::{CheckPolicy, OwnedProgram, Primitives, SharedNaturals, Val};

    #[test]
    fn projected_scopes_match_explicit_slots_across_word_boundaries() {
        let mut arena = GlobalArena::new();
        let ty = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let mut cases = Vec::new();
        for slots in [
            &[14u32][..],
            &[30],
            &[31],
            &[32],
            &[63],
            &[64],
            &[95],
            &[96],
            &[0, 1, 3, 14, 17, 30, 31, 32, 63, 64, 96],
            &[1, 32, 64, 128, 160],
        ] {
            let mut body = ty;
            for &slot in slots.iter().rev() {
                let arg_id = arena.intern_expr(ExprInput::BVar(slot));
                body = arena.intern_expr(ExprInput::App {
                    fn_id: body,
                    arg_id,
                });
            }
            for depth in 0..=slots.last().copied().unwrap() + 1 {
                let remaining: Vec<_> = slots
                    .iter()
                    .filter_map(|s| s.checked_sub(depth + 1))
                    .collect();
                cases.push((body.0, remaining));
                body = arena.intern_expr(ExprInput::Lam {
                    binder_name: NameId::ANONYMOUS,
                    domain_ty: ty,
                    body,
                    binder_info: BinderInfo::Default,
                });
            }
        }
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&arena);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        for offset in [20, 500] {
            let mut rows = vec![0];
            for i in 0..165 {
                let x = c.v(Val::Small(offset + i));
                rows.push(c.push(*rows.last().unwrap(), x));
            }
            for (body, slots) in &cases {
                let len = slots.last().map_or(0, |n| *n + 1);
                let env = rows[165];
                let mut expected = 0;
                for i in (0..len).rev() {
                    let v = if slots.contains(&i) {
                        c.slot(env, i).unwrap()
                    } else {
                        1
                    };
                    expected = c.push(expected, v);
                }
                assert_eq!(c.capture(*body, env).unwrap(), Scope(*body, expected));
                if len > 1 {
                    assert!(c.capture(*body, rows[len as usize - 1]).is_err());
                }
            }
            c.h.clear();
        }
    }
}

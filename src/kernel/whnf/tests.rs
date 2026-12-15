use super::*;
use crate::arena::intern::GlobalArena;
use crate::types::{LevelNode, QuotKind, ReducibilityHints};

#[test]
fn sparse_decl_analysis_caches_only_unfolded_definitions() {
    let mut arena = GlobalArena::new();
    let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let ty = arena.intern_sort(one);
    let low = arena.intern_sort(LevelId::ZERO);
    let two = arena.intern_level(LevelNode::Succ(one));
    let high_ty = arena.intern_sort(two);
    let mut defs = Vec::new();
    for i in 0..1025 {
        let name = arena.intern_name_str(NameId::ANONYMOUS, &format!("sparse{i}"));
        if i == 0 || i == 1024 {
            let (ty, val) = if i == 0 { (ty, low) } else { (high_ty, ty) };
            let did = arena.push_decl(Decl::Definition {
                name, level_params: Box::new([]), ty, val,
                hints: ReducibilityHints::Abbrev, safety: DefinitionSafety::Safe, all: Box::new([name]),
            });
            defs.push((did, val));
        } else {
            arena.push_decl(Decl::Axiom { name, level_params: Box::new([]), ty, is_unsafe: false });
        }
    }
    let (env, mut tc) = setup_env(&arena);
    for (did, val) in [defs[1], defs[0], defs[1], defs[0]] {
        let fd = get_or_analyze_fast_decl(&env, &mut tc, did, &[], val);
        assert!(matches!(fd, FastDecl::ZeroArity { body, .. } if body == val));
    }
    let cache = &mut tc.scratch.nbe_fast_cache;
    assert_eq!(cache.decls.len(), 2);
    assert_eq!(cache.decl_index[1024], 1);
    assert_eq!(cache.decl_index[0], 2);
    assert!(cache.decl_index[1..1024].iter().all(|&s| s == 0));
    cache.ensure_arena(arena.arena_id(), arena.mutation_epoch().wrapping_add(1));
    assert!(cache.decls.is_empty() && cache.decl_index.is_empty());
}

#[test]
fn suspended_frame_args_restore_nested_slices_above_the_caller() {
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let caller = [ValId(1), ValId(2)];
    tc.scratch.val_buf.extend(caller);
    let mut frames = Vec::new();
    for n in [4, 0, 1, 63, 0, 257, 2] {
        let mut spine = EMPTY_SPINE;
        for i in (0..n).rev() {
            spine = tc.nbe.alloc_spine(NbeSpine { arg: ValId(i % 32), prev: spine });
        }
        let slice = push_spine_to_val_buf(&mut tc, spine);
        frames.push((FrameArgs::save(slice, &tc.scratch.val_buf), slice));
    }
    for (saved, original) in frames.into_iter().rev() {
        let restored = saved.restore(&tc.scratch.val_buf);
        assert_eq!((restored.start, restored.len), (original.start, original.len));
        for i in 0..restored.len {
            assert_eq!(tc.scratch.val_buf[(restored.start + i) as usize], ValId(i % 32));
        }
        pop_val_slice(&mut tc.scratch.val_buf, restored);
    }
    assert_eq!(tc.scratch.val_buf, caller);
}

#[test]
fn arena_index_preserves_collisions_threshold_hits_and_recycled_handles() {
    assert_eq!(std::mem::size_of::<InternSlot<ValId>>(), 8);
    let mut index = ArenaIndex::<ValId>::new(4, 128);
    let mut nodes = Vec::<u32>::new();
    let insert = |index: &mut ArenaIndex<ValId>, nodes: &mut Vec<u32>, key: u32| {
        // Every key has the same tag and wraps through bucket zero.
        index.intern(
            nodes,
            u16::MAX,
            |a, id| a[id.0 as usize] == key,
            |a| {
                let id = ValId(a.len() as u32);
                a.push(key);
                id
            },
        )
    };
    for k in 0..96 {
        assert_eq!(insert(&mut index, &mut nodes, k), (ValId(k), true));
        let cap = index.slots.len();
        for j in 0..=k {
            assert_eq!(insert(&mut index, &mut nodes, j), (ValId(j), false));
        }
        assert_eq!(index.slots.len(), cap);
        assert_eq!(index.generation, 1);
    }
    assert_eq!(insert(&mut index, &mut nodes, 96), (ValId(96), true));
    assert_eq!(index.generation, 2);
    assert_eq!(index.len, 1);
    index.generation = u16::MAX;
    index.clear_o1();
    nodes.clear();
    assert_eq!(index.generation, 1);
    assert_eq!(insert(&mut index, &mut nodes, 99), (ValId(0), true));
    assert_eq!(insert(&mut index, &mut nodes, 1), (ValId(1), true));
    index.shrink_to_if_gt(64, 4);
    assert_eq!(index.slots.len(), 4);
    assert_eq!(insert(&mut index, &mut nodes, 1), (ValId(2), true));
}

#[test]
fn arena_index_keeps_full_width_values_and_original_thunk_keys() {
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let mut ids = Vec::new();
    for i in 0..1024u64 {
        let v = NbeVal::LitNatSmall((i << 48) | u32::MAX as u64);
        let id = intern_val(&mut tc, v);
        assert_eq!(*tc.nbe.get_val(id), v);
        ids.push((v, id));
    }
    for (v, id) in ids {
        assert_eq!(intern_val(&mut tc, v), id);
    }
    let thunk = NbeVal::Thunk {
        expr: ExprId(1),
        env: EMPTY_ENV,
        lsubst: EMPTY_LEVEL_SUBST,
        alloc_delta: DeltaMode::Off,
    };
    let id = intern_val(&mut tc, thunk);
    let forced = NbeVal::Sort(LevelId(7));
    *tc.nbe.get_val_mut(id) = forced;
    assert_eq!(intern_val(&mut tc, thunk), id);
    assert_ne!(intern_val(&mut tc, forced), id);
    tc.scratch.nbe_intern.clear_o1();
    assert_ne!(intern_val(&mut tc, thunk), id);
}

#[test]
fn recursive_memo_preserves_high_natural_bits_and_live_values() {
    use std::hash::{Hash, Hasher};
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let mut map = GenMap::with_growable_pow2(2, 64);
    let mut keys = Vec::new();
    for n in [0, 1, 1 << 32, (1 << 32) | 1, 1 << 63, u64::MAX] {
        let v = tc.nbe.alloc_val(NbeVal::LitNatSmall(n));
        let leaf = canonicalize_val_leaf(&tc, v);
        let SmallValLeaf::Nat(bits) = leaf else {
            panic!("expected a natural key");
        };
        let mut before = rustc_hash::FxHasher::default();
        let mut after = rustc_hash::FxHasher::default();
        n.hash(&mut before);
        bits.hash(&mut after);
        assert_eq!(before.finish(), after.finish());
        let key = ValAppMemoKey {
            name: NameId::ANONYMOUS,
            levels: EMPTY_LEVEL_SLICE,
            arity: 1,
            args: [
                SmallValKey::Closure2(
                    0, ExprId(1), EMPTY_LEVEL_SUBST, leaf, SmallValLeaf::Val(ValId(9)),
                ),
                SmallValKey::Unused,
                SmallValKey::Unused,
                SmallValKey::Unused,
            ],
        };
        let prepared = Prehashed::new(key);
        assert_eq!(map.insert_prehashed(prepared, v), None);
        keys.push((key, v));
    }
    for (key, v) in keys {
        assert_eq!(map.get(&key), Some(&v));
        assert!(key.all_vals_live(|id| id == ValId(9)));
        assert!(!key.all_vals_live(|_| false));
    }
}

#[test]
fn reintern_preserves_shared_children_and_counts_only_unmarked_nodes() {
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let arg = tc.nbe.alloc_val(NbeVal::LitNatSmall(u64::MAX));
    let env = tc.nbe.alloc_env(NbeEnvFrame { val: arg, prev: EMPTY_ENV, len: 1 });
    let thunk = tc.nbe.alloc_val(NbeVal::Thunk {
        alloc_delta: DeltaMode::Full,
        expr: ExprId(3),
        lsubst: EMPTY_LEVEL_SUBST,
        env,
    });
    let sp = tc.nbe.alloc_spine(NbeSpine { arg: thunk, prev: EMPTY_SPINE });
    let head = tc.nbe.alloc_val(NbeVal::MemoConst {
        alloc_delta: DeltaMode::Full,
        name: NameId::ANONYMOUS,
        levels: EMPTY_LEVEL_SLICE,
        spine: sp,
    });
    let root = alloc_projection(&mut tc, NameId::ANONYMOUS, 7, head, sp, false);
    let mut work = ReinternScratch::default();
    assert_eq!(work.walk(&mut tc, root, 5), root);
    work.clear();
    let result = work.walk(&mut tc, root, 6);
    assert_ne!(result, root);
    assert_eq!(reintern_val_dag(&mut tc, root), result);
    let NbeVal::NeutralProj { pair, field_idx: 7, .. } = *tc.nbe.get_val(result) else {
        panic!("lost projection");
    };
    let NbeSpine { arg: obj, prev } = *tc.nbe.get_spine(pair);
    let NbeVal::ConstLazy { spine, .. } = *tc.nbe.get_val(obj) else {
        panic!("expected lazy constant");
    };
    assert_eq!(prev, spine);
    let arg = tc.nbe.get_spine(spine).arg;
    let NbeVal::Thunk { alloc_delta: DeltaMode::Off, env, .. } = *tc.nbe.get_val(arg) else {
        panic!("expected Off thunk");
    };
    let frame = *tc.nbe.get_env(env);
    assert_eq!(frame.prev, EMPTY_ENV);
    assert_eq!(frame.len, 1);
    assert!(matches!(*tc.nbe.get_val(frame.val), NbeVal::LitNatSmall(u64::MAX)));
    work.clear();
    assert_eq!(work.walk(&mut tc, result, 0), result);
}

#[test]
fn reintern_invalidates_after_forcing_a_nested_thunk() {
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let arg = tc.nbe.alloc_val(NbeVal::Thunk {
        expr: ExprId(3),
        env: EMPTY_ENV,
        lsubst: EMPTY_LEVEL_SUBST,
        alloc_delta: DeltaMode::Full,
    });
    let mut sp = EMPTY_SPINE;
    for _ in 0..192 {
        sp = tc.nbe.alloc_spine(NbeSpine { arg, prev: sp });
    }
    let root = tc.nbe.alloc_val(NbeVal::NeutralBVar { idx: 7, spine: sp });
    let before = reintern_val_dag(&mut tc, root);
    assert_ne!(before, root);
    let mut work = tc.scratch.nbe_intern.reintern.take().unwrap();
    assert!(work.valid);
    // Even with no remaining traversal budget, an unchanged root is a hit.
    assert_eq!(work.walk(&mut tc, root, 0), before);
    tc.scratch.nbe_intern.reintern = Some(work);
    *tc.nbe.get_val_mut(arg) = NbeVal::LitNatSmall(19);
    let after = reintern_val_dag(&mut tc, root);
    assert_ne!(before, after);
    let NbeVal::NeutralBVar { idx: 7, spine } = *tc.nbe.get_val(after) else {
        panic!("lost application");
    };
    assert_eq!(*tc.nbe.get_val(tc.nbe.get_spine(spine).arg), NbeVal::LitNatSmall(19));
    tc.scratch.nbe_intern.clear_o1();
    let work = tc.scratch.nbe_intern.reintern.as_ref().unwrap();
    assert!(!work.valid);
}

#[test]
fn reintern_spine_bound_detects_reuse_after_truncation() {
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let first = tc.nbe.alloc_val(NbeVal::LitNatSmall(40));
    let second = tc.nbe.alloc_val(NbeVal::LitNatSmall(41));
    let sp = tc.nbe.alloc_spine(NbeSpine { arg: first, prev: EMPTY_SPINE });
    let root = tc.nbe.alloc_val(NbeVal::NeutralBVar { idx: 3, spine: sp });
    let _ = reintern_val_dag(&mut tc, root);
    assert!(tc.scratch.nbe_intern.reintern.as_ref().unwrap().valid);
    let mark = tc.nbe.mark();
    let tmp = tc.nbe.alloc_spine(NbeSpine { arg: second, prev: sp });
    tc.nbe.rollback_spines(mark.spines);
    assert!(!tc.nbe.reintern_dirty());
    assert_eq!(tc.nbe.alloc_spine(NbeSpine { arg: first, prev: sp }), tmp);
    tc.nbe.rollback_spines(mark.spines - 1);
    assert!(tc.nbe.reintern_dirty());
    tc.nbe.alloc_spine(NbeSpine { arg: second, prev: sp });
    assert!(tc.nbe.reintern_dirty());
    tc.nbe.mark_reintern_clean();
    tc.nbe.rollback(mark);
    assert!(tc.nbe.reintern_dirty());
}

#[test]
fn reintern_budget_exit_keeps_only_completed_subgraphs() {
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let a = tc.nbe.alloc_val(NbeVal::LitNatSmall(45));
    let b = tc.nbe.alloc_val(NbeVal::LitNatSmall(46));
    let tail = tc.nbe.alloc_spine(NbeSpine { arg: a, prev: EMPTY_SPINE });
    let spine = tc.nbe.alloc_spine(NbeSpine { arg: b, prev: tail });
    let root = tc.nbe.alloc_val(NbeVal::NeutralBVar { idx: 3, spine });
    let mut work = ReinternScratch::default();
    assert_eq!(work.walk(&mut tc, root, 4), root);
    assert!(work.vals.get(a.0).is_some());
    assert!(work.spines.get(tail.0).is_some());
    assert!(work.vals.get(root.0).is_none());
    work.finish();
    assert!(work.stack.is_empty());
    assert!(work.valid);
    assert!(work.vals.get(a.0).is_some());
    assert!(work.spines.get(tail.0).is_some());
    assert!(work.vals.get(root.0).is_none());
    assert_ne!(work.walk(&mut tc, root, 5), root);
}

#[test]
fn reintern_spilled_results_do_not_survive_rollback() {
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let mark = tc.nbe.mark();
    let mut first = None;
    for value in [999, u64::MAX] {
        let arg = tc.nbe.alloc_val(NbeVal::LitNatSmall(value));
        let mut spine = EMPTY_SPINE;
        for _ in 0..2048 {
            spine = tc.nbe.alloc_spine(NbeSpine { arg, prev: spine });
        }
        let root = tc.nbe.alloc_val(NbeVal::NeutralBVar { idx: 5, spine });
        assert_eq!(root, *first.get_or_insert(root));
        let v = reintern_val_dag(&mut tc, root);
        let NbeVal::NeutralBVar { idx: 5, mut spine } = *tc.nbe.get_val(v) else {
            panic!("expected open application");
        };
        for _ in 0..2048 {
            let sp = *tc.nbe.get_spine(spine);
            assert!(matches!(*tc.nbe.get_val(sp.arg), NbeVal::LitNatSmall(n) if n == value));
            spine = sp.prev;
        }
        assert_eq!(spine, EMPTY_SPINE);
        let work = tc.scratch.nbe_intern.reintern.as_ref().unwrap();
        assert!(work.valid);
        assert!(work.spines.sparse.is_empty());
        assert!(work.stack.capacity() <= 512);
        tc.nbe.rollback(mark);
        tc.scratch.nbe_intern.clear_o1();
    }
}

#[test]
fn reintern_memo_invalidates_ancestors_when_a_mapped_thunk_is_forced() {
    let arena = GlobalArena::new();
    let (env, mut tc) = setup_env(&arena);
    let thunk = NbeVal::Thunk {
        expr: tc.pool.mk_nat_u64(117),
        env: EMPTY_ENV,
        lsubst: EMPTY_LEVEL_SUBST,
        alloc_delta: DeltaMode::Full,
    };
    let child = tc.nbe.alloc_val(thunk);
    let closure_env = tc.nbe.alloc_env(NbeEnvFrame {
        val: child,
        prev: EMPTY_ENV,
        len: 1,
    });
    let closure = tc.nbe.alloc_val(NbeVal::Thunk {
        expr: tc.pool.mk_bvar(0),
        env: closure_env,
        lsubst: EMPTY_LEVEL_SUBST,
        alloc_delta: DeltaMode::Full,
    });
    let spine = tc.nbe.alloc_spine(NbeSpine {
        arg: closure,
        prev: EMPTY_SPINE,
    });
    let parent = tc.nbe.alloc_val(NbeVal::NeutralBVar { idx: 0, spine });
    let first = reintern_val_dag(&mut tc, parent);
    let stamp = tc.scratch.nbe_intern.reintern.as_ref().unwrap().vals.stamp;
    let unrelated = tc.nbe.alloc_val(thunk);
    eval_val_to_whnf(&env, &mut tc, unrelated, DeltaMode::Full, None, None).unwrap();
    assert_eq!(reintern_val_dag(&mut tc, parent), first);
    assert_eq!(
        tc.scratch.nbe_intern.reintern.as_ref().unwrap().vals.stamp,
        stamp
    );

    eval_val_to_whnf(&env, &mut tc, child, DeltaMode::Full, None, None).unwrap();
    assert!(matches!(tc.nbe.get_val(child), NbeVal::LitNatSmall(117)));
    let second = reintern_val_dag(&mut tc, parent);
    assert_ne!(first, second);
    let NbeVal::NeutralBVar { spine, .. } = *tc.nbe.get_val(second) else {
        panic!()
    };
    let NbeVal::Thunk { env, .. } = *tc.nbe.get_val(tc.nbe.get_spine(spine).arg) else {
        panic!()
    };
    assert!(matches!(
        tc.nbe.get_val(tc.nbe.get_env(env).val),
        NbeVal::LitNatSmall(117)
    ));
}

#[test]
fn reintern_memo_is_not_a_gc_root_and_cannot_alias_recycled_slots() {
    let arena = GlobalArena::new();
    let (_, mut tc) = setup_env(&arena);
    let scope = tc.nbe.begin_reuse_scope();
    let mut gc = NbeCollector::new(&tc);
    let arg = tc.nbe.alloc_val(NbeVal::LitNatSmall(107));
    let spine = tc.nbe.alloc_spine(NbeSpine {
        arg,
        prev: EMPTY_SPINE,
    });
    let root = tc.nbe.alloc_val(NbeVal::NeutralBVar { idx: 3, spine });
    let old = reintern_val_dag(&mut tc, root);
    assert_ne!(root, old);
    let empty = GenMap::with_capacity_pow2(16);
    gc.collect(&mut tc, &EvalState::ReturnVal(root), &[], &empty, &empty);
    assert!(tc.nbe.reuse_slots().vals.contains(&old.0));
    while !tc.nbe.reuse_slots().vals.is_empty() {
        tc.nbe.alloc_val(NbeVal::LitNatSmall(99));
    }
    let new = reintern_val_dag(&mut tc, root);
    assert_ne!(old, new);
    let NbeVal::NeutralBVar { idx: 3, spine } = *tc.nbe.get_val(new) else {
        panic!()
    };
    assert!(matches!(
        tc.nbe.get_val(tc.nbe.get_spine(spine).arg),
        NbeVal::LitNatSmall(107)
    ));
    tc.nbe.end_reuse_scope(scope);
}

#[test]
fn reintern_memo_collisions_preserve_full_handles() {
    let mut memo = ReinternMemo::default();
    let keys = [63, 127, (1 << 31) | 63, u32::MAX];
    for k in keys {
        memo.insert(k, ValId(!k));
    }
    for k in keys {
        assert_eq!(memo.get(k), Some(ValId(!k)));
    }
    memo.clear();
    for k in keys {
        assert_eq!(memo.get(k), None);
    }
}

#[test]
fn delta_keys_preserve_all_id_bits_and_modes_across_reuse() {
    use std::hash::{Hash, Hasher};
    let mut memo = GenMap::with_growable_pow2(2, 128);
    let ids = [0, 1, 1 << 30, 1 << 31, (1 << 31) | 1, u32::MAX];
    let modes = [
        DeltaMode::Off,
        DeltaMode::AbbrevNat,
        DeltaMode::AbbrevStrict,
        DeltaMode::Full,
    ];
    let mut entries = Vec::new();
    for id in ids {
        for mode in modes {
            let key = closed_memo_key(ExprId(id), mode);
            let mut old = rustc_hash::FxHasher::default();
            let mut new = rustc_hash::FxHasher::default();
            ((u64::from(id) << 2) | mode as u64).hash(&mut old);
            key.hash(&mut new);
            assert_eq!(old.finish(), new.finish());
            let val = ValId(entries.len() as u32);
            assert_eq!(memo.insert(key, val), None);
            entries.push((key, val));
        }
    }
    assert_eq!(memo.len(), entries.len());
    for (key, val) in &entries {
        assert_eq!(memo.get(key), Some(val));
    }
    memo.clear_o1();
    for (key, _) in entries {
        assert_eq!(memo.get(&key), None);
    }
    assert_eq!(memo.values_current().count(), 0);
}

#[test]
fn small_nat_prefix_is_shared_across_modes_and_never_recycled() {
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    let reuse = tc.nbe.begin_reuse_scope();
    let mut collector = gc::Collector::new(&tc);
    let before = tc.nbe.mark();
    for n in 0..32 {
        let expected = ValId(n as u32);
        for _ in 0..100 {
            assert_eq!(alloc_val_mode::<false>(&mut tc, NbeVal::LitNatSmall(n)), expected);
            assert_eq!(alloc_val_mode::<true>(&mut tc, NbeVal::LitNatSmall(n)), expected);
            assert_eq!(intern_val(&mut tc, NbeVal::LitNatSmall(n)), expected);
            assert_eq!(alloc_nat_val(&mut tc, NatVal::Small(n)), expected);
        }
    }
    assert_eq!(tc.nbe.mark(), before);
    let outside = tc.nbe.alloc_small_nat(32);
    assert_ne!(tc.nbe.alloc_small_nat(32), outside);
    let largest = tc.nbe.alloc_small_nat(u64::MAX);
    assert!(matches!(tc.nbe.get_val(largest), NbeVal::LitNatSmall(u64::MAX)));
    for _ in 0..1_000 {
        tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
    }
    let empty = GenMap::with_capacity_pow2(16);
    collector.collect(&mut tc, &EvalState::ReturnVal(ValId(7)), &[], &empty, &empty);
    for id in 0..SMALL_NAT_COUNT as u32 {
        assert!(!tc.nbe.reuse_slots().vals.contains(&id));
    }
    for _ in 0..1_100 {
        tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
    }
    for n in 0..32 {
        assert!(matches!(tc.nbe.get_val(ValId(n)), NbeVal::LitNatSmall(m) if *m == n as u64));
    }
    tc.nbe.end_reuse_scope(reuse);
}

#[test]
fn small_nat_prefix_survives_nested_error_rollback_and_decl_reset() {
    let arena = GlobalArena::new();
    let (env, mut tc) = setup_env(&arena);
    let prefix = tc.nbe.mark();
    let outer = tc.nbe.begin_reuse_scope();
    let mark = tc.nbe.mark();
    let inner = tc.nbe.begin_reuse_scope();
    let seven = tc.nbe.alloc_small_nat(7);
    let temporary = tc.nbe.alloc_small_nat(32);
    assert!(eval_and_readback_with_rollback(
        &env, &mut tc, DeltaMode::Full, ExprId(u32::MAX),
    ).is_err());
    tc.nbe.end_reuse_scope(inner);
    tc.nbe.rollback(mark);
    assert_eq!(tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO)), temporary);
    assert_eq!(tc.nbe.alloc_small_nat(7), seven);
    assert!(matches!(tc.nbe.get_val(seven), NbeVal::LitNatSmall(7)));
    tc.nbe.end_reuse_scope(outer);
    // Also exercise the bloat-shrink path, which clears the pools again.
    for _ in 0..70_000 {
        tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
    }
    let allocations = tc.nbe.allocations();
    tc.reset_for_decl(&env, &[]);
    assert_eq!(tc.nbe.allocations(), allocations, "reset must not rebuild numeric leaves");
    assert_eq!(tc.nbe.mark(), prefix);
    for n in 0..32 {
        assert_eq!(tc.nbe.alloc_small_nat(n), ValId(n as u32));
        assert!(matches!(tc.nbe.get_val(ValId(n as u32)), NbeVal::LitNatSmall(m) if *m == n));
    }
    // Bloat in either non-value pool must still preserve the scalar prefix,
    // while dropping every environment/spine and their free/journal metadata.
    for pool in 0..2 {
        for _ in 0..70_000 {
            if pool == 0 {
                tc.nbe.alloc_env(NbeEnvFrame { val: seven, prev: EMPTY_ENV, len: 1 });
            } else {
                tc.nbe.alloc_spine(NbeSpine { arg: seven, prev: EMPTY_SPINE });
            }
        }
        let allocations = tc.nbe.allocations();
        tc.reset_for_decl(&env, &[]);
        assert_eq!(tc.nbe.mark(), prefix);
        assert_eq!(tc.nbe.allocations(), allocations);
        assert!(tc.nbe.reuse_slots().vals.is_empty());
        assert!(tc.nbe.reuse_slots().envs.is_empty());
        assert!(tc.nbe.reuse_slots().spines.is_empty());
    }
    let allocations = tc.nbe.allocations();
    for _ in 0..1_000 {
        tc.reset_for_decl(&env, &[]);
        assert_eq!(tc.nbe.alloc_small_nat(7), seven);
    }
    assert_eq!(tc.nbe.allocations(), allocations);
}

fn big_nat_pressure_probe(node_only: bool) {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let add = arena.intern_name_str(nat, "add");
    let ty = arena.intern_const(nat, &[]);
    let arrow = arena.intern_forall(NameId::ANONYMOUS, ty, ty, BinderInfo::Default);
    let add_ty = arena.intern_forall(NameId::ANONYMOUS, ty, arrow, BinderInfo::Default);
    arena.push_decl(Decl::Axiom {
        name: nat,
        level_params: Box::new([]),
        ty: sort1,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: add,
        level_params: Box::new([]),
        ty: add_ty,
        is_unsafe: false,
    });
    let (env, mut tc) = setup_env(&arena);
    let large = (BigUint::from(1u64) << 524_287usize) + 17u64;
    let lit = tc.pool.mk_nat(NatVal::Big(large.clone()));
    let fv = tc.local_ctx.push_let(ty, lit, BinderInfo::Default);
    let source = tc.pool.mk_fvar(fv);
    let add_c = tc.pool.mk_const(add, &[]);
    let step = tc.pool.mk_app(add_c, source);
    let mut root = tc.pool.mk_nat_u64(0);
    for _ in 0..2_000 {
        root = tc.pool.mk_app(step, root);
    }
    gc::take_samples();
    gc::node_only_reference(node_only);
    let before = tc.nbe.allocations();
    let result = eval_to_val(&env, &mut tc, DeltaMode::Full, root, false).unwrap();
    gc::node_only_reference(false);
    let NbeVal::LitNatBig(id) = *tc.nbe.get_val(result) else {
        panic!("expected big Nat")
    };
    assert_eq!(tc.scratch.big_nats[id as usize], &large * 2_000u32);
    let allocations = tc.nbe.allocations().wrapping_sub(before);
    assert!(allocations < 65_536, "must stay below the node trigger");
    let samples = gc::take_samples();
    let final_bytes = tc
        .scratch
        .big_nats
        .iter()
        .map(|n| n.bits().div_ceil(64) * 8)
        .sum::<u64>();
    let peak_used_bytes = samples
        .iter()
        .map(|s| s.used_limb_bytes_before)
        .max()
        .unwrap_or(0)
        .max(final_bytes);
    if node_only {
        assert!(samples.is_empty());
        assert!(peak_used_bytes > 100 * 1024 * 1024);
    } else {
        assert!(!samples.is_empty());
        assert!(peak_used_bytes < 20 * 1024 * 1024);
    }
}

#[test]
fn masked_shift_elides_only_the_private_quotient() {
    let mut arena = GlobalArena::new();
    let nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let shr = arena.intern_name_str(nat, "shiftRight");
    let land = arena.intern_name_str(nat, "land");
    let add = arena.intern_name_str(nat, "add");
    let level = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort = arena.intern_sort(level);
    let ty = arena.intern_const(nat, &[]);
    let arrow = arena.intern_forall(NameId::ANONYMOUS, ty, ty, BinderInfo::Default);
    let bin = arena.intern_forall(NameId::ANONYMOUS, ty, arrow, BinderInfo::Default);
    for (name, ty) in [(nat, sort), (shr, bin), (land, bin), (add, bin)] {
        arena.push_decl(Decl::Axiom { name, level_params: Box::new([]), ty, is_unsafe: false });
    }
    let (env, mut tc) = setup_env(&arena);
    let big = (BigUint::from(1u64) << 65535usize) + (37u64 << 9);
    let input = tc.pool.mk_nat_big(&big);
    let b = tc.pool.mk_bvar(0);
    let shr = tc.pool.mk_const(shr, &[]);
    let land = tc.pool.mk_const(land, &[]);
    let add = tc.pool.mk_const(add, &[]);
    let shift = tc.pool.mk_nat_u64(9);
    let mask = tc.pool.mk_nat_u64(15);
    let base = tc.pool.mk_app(shr, b);
    let quotient = tc.pool.mk_app(base, shift);
    let apply_mask = tc.pool.mk_app(land, quotient);
    let low = tc.pool.mk_app(apply_mask, mask);
    let lam = tc.pool.mk_lam(NameId::ANONYMOUS, ty, low, BinderInfo::Default);
    let expr = tc.pool.mk_app(lam, input);
    let before = tc.scratch.big_nat_allocated_bytes;
    let value = eval_to_val(&env, &mut tc, DeltaMode::Full, expr, false).unwrap();
    assert!(matches!(tc.nbe.get_val(value), NbeVal::LitNatSmall(5)));
    assert_eq!(tc.scratch.big_nat_allocated_bytes - before, 8192);

    // (fun q => q + (q &&& 15)) (x >>> 9) needs the full shared value.
    let apply_mask = tc.pool.mk_app(land, b);
    let masked = tc.pool.mk_app(apply_mask, mask);
    let lhs = tc.pool.mk_app(add, b);
    let sum = tc.pool.mk_app(lhs, masked);
    let inner = tc.pool.mk_lam(NameId::ANONYMOUS, ty, sum, BinderInfo::Default);
    let body = tc.pool.mk_app(inner, quotient);
    let outer = tc.pool.mk_lam(NameId::ANONYMOUS, ty, body, BinderInfo::Default);
    let expr = tc.pool.mk_app(outer, input);
    let value = eval_to_val(&env, &mut tc, DeltaMode::Full, expr, false).unwrap();
    let NbeVal::LitNatBig(id) = *tc.nbe.get_val(value) else { panic!("expected full sum") };
    assert_eq!(tc.scratch.big_nats[id as usize], (big >> 9usize) + 5u64);
}

#[test]
fn automatic_big_nat_byte_pressure() {
    big_nat_pressure_probe(false);
}

#[test]
fn automatic_big_nat_node_only_reference() {
    big_nat_pressure_probe(true);
}

#[test]
fn automatic_gc_crosses_threshold_with_suspended_outer_prefix() {
    let mut arena = GlobalArena::new();
    let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let domain = arena.intern_sort(one);
    let zero = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);
    let identity = arena.intern_lam(NameId::ANONYMOUS, domain, b0, BinderInfo::Default);
    let mut root = zero;
    for _ in 0..70_000 {
        root = arena.intern_app(identity, root);
    }
    let env = KernelEnv::new(&arena);
    let mut tc = TcState::new(&arena);
    for _ in 0..200_000 {
        let val = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
        tc.nbe.alloc_env(NbeEnvFrame {
            val,
            prev: EMPTY_ENV,
            len: 1,
        });
        tc.nbe.alloc_spine(NbeSpine {
            arg: val,
            prev: EMPTY_SPINE,
        });
    }
    let outer = tc.nbe.begin_reuse_scope();
    gc::take_samples();
    let result = eval_to_val(&env, &mut tc, DeltaMode::Full, root, false).unwrap();
    assert!(matches!(
        tc.nbe.get_val(result),
        NbeVal::Sort(LevelId::ZERO)
    ));
    let samples = gc::take_samples();
    assert!(!samples.is_empty(), "must cross the automatic GC threshold");
    for sample in &samples {
        assert_eq!(sample.prefix_protected, 600_032);
        assert_eq!(sample.prefix_scanned, 0);
        assert!(sample.live_slots <= sample.suffix_slots);
        assert_eq!(sample.used_limb_bytes_before, 0);
    }
    tc.nbe.end_reuse_scope(outer);
}

#[test]
fn empty_spine_append_preserves_handles_without_allocating() {
    let arena = GlobalArena::new();
    for len in [0, 1, 17, 1024] {
        let mut tc = TcState::new(&arena);
        let mut spine = EMPTY_SPINE;
        for i in 0..len {
            let arg = tc.nbe.alloc_val(NbeVal::LitNatSmall(i as u64));
            spine = tc.nbe.alloc_spine(NbeSpine { arg, prev: spine });
        }
        let before = tc.nbe.mark();
        let (result, result_len) = concat_spines(&mut tc, spine, EMPTY_SPINE, 0);
        assert_eq!(result, spine);
        assert_eq!(result_len, len);
        assert_eq!(tc.nbe.mark(), before);
    }
}

#[test]
fn open_application_descent_preserves_capture_metadata_and_universe_instantiation() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
    for name in [p, q] {
        arena.push_decl(Decl::Axiom { name, level_params: Box::new([]), ty: prop, is_unsafe: false });
    }
    let p_expr = arena.intern_const(p, &[]);
    let q_expr = arena.intern_const(q, &[]);
    let b0 = arena.intern_bvar(0);
    let mut roots = Vec::new();
    for selected in [2, 1, 0] {
        let mut function = arena.intern_bvar(selected);
        for _ in 0..3 { function = arena.intern_lam(NameId::ANONYMOUS, prop, function, BinderInfo::Default); }
        let mut body = arena.intern_app(function, b0);
        body = arena.intern_mdata(body);
        body = arena.intern_app(body, q_expr);
        body = arena.intern_app(body, b0);
        let outer = arena.intern_lam(NameId::ANONYMOUS, prop, body, BinderInfo::Default);
        roots.push((arena.intern_app(outer, p_expr), if selected == 1 { q_expr } else { p_expr }));
    }
    let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let param = arena.intern_level(LevelNode::Param(u));
    let succ = arena.intern_level(LevelNode::Succ(param));
    let domain = arena.intern_sort(succ);
    let argument = arena.intern_sort(param);
    let b1 = arena.intern_bvar(1);
    let inner = arena.intern_lam(NameId::ANONYMOUS, domain, b1, BinderInfo::Default);
    let function = arena.intern_lam(NameId::ANONYMOUS, domain, inner, BinderInfo::Default);
    let applied = arena.intern_app(function, argument);
    let applied = arena.intern_app(applied, argument);
    let poly = arena.intern_name_str(NameId::ANONYMOUS, "polyApplication");
    arena.push_decl(Decl::Definition {
        name: poly, level_params: Box::new([u]), ty: domain, val: applied,
        hints: ReducibilityHints::Abbrev, safety: DefinitionSafety::Safe, all: Box::new([poly]),
    });
    assert!(matches!(crate::kernel::decl::check_arena(&arena), crate::types::KernelOutcome::Accepted));
    let poly_zero = arena.intern_const(poly, &[LevelId::ZERO]);
    let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort_one = arena.intern_sort(one);
    let poly_one = arena.intern_const(poly, &[one]);
    let (env, mut tc) = setup_env(&arena);
    for (root, expected) in roots {
        let inferred = infer::infer_type(&env, &mut tc, root).unwrap();
        assert_expr_struct_eq(&tc.pool, inferred, prop);
        let reduced = whnf(&env, &mut tc, root).unwrap();
        assert_expr_struct_eq(&tc.pool, reduced, expected);
        let reduced = whnf_core(&env, &mut tc, root).unwrap();
        assert_expr_struct_eq(&tc.pool, reduced, expected);
    }
    for (root, expected) in [(poly_zero, prop), (poly_one, sort_one)] {
        let reduced = whnf(&env, &mut tc, root).unwrap();
        assert_expr_struct_eq(&tc.pool, reduced, expected);
    }
}

#[test]
fn closed_prefix_resumes_the_callers_spine_across_metadata_and_modes() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let domain = arena.intern_sort(one);
    let ident = arena.intern_bvar(0);
    let inner = arena.intern_lam(NameId::ANONYMOUS, domain, ident, BinderInfo::Default);
    let outer = arena.intern_lam(NameId::ANONYMOUS, domain, inner, BinderInfo::Default);
    let prefix = arena.intern_app(outer, prop);
    let wrapped = arena.intern_mdata(prefix);
    let q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
    arena.push_decl(Decl::Axiom {
        name: q, level_params: Box::new([]), ty: domain, is_unsafe: false,
    });
    let q_expr = arena.intern_const(q, &[]);
    let first = arena.intern_app(wrapped, prop);
    let second = arena.intern_app(wrapped, q_expr);
    let (env, mut tc) = setup_env(&arena);
    let mut ws = WhnfEvalScratch::new();
    for mode in [DeltaMode::Off, DeltaMode::Full] {
        assert!(ws.closed_memo.get(&closed_memo_key(prefix, mode)).is_none());
        for expr in [first, second] {
            let initial = EvalState::EvalExpr {
                expr, env: EMPTY_ENV, env_len: 0, lsubst: EMPTY_LEVEL_SUBST,
                spine: EMPTY_SPINE, spine_len: 0,
            };
            let result = eval_state_to_val::<true>(
                &env, &mut tc, mode, initial, false, None, &mut ws, None,
            ).unwrap();
            let &cached = ws.closed_memo.get(&closed_memo_key(prefix, mode)).unwrap();
            assert!(matches!(tc.nbe.get_val(cached), NbeVal::Lam { .. }));
            if expr == first {
                assert!(matches!(tc.nbe.get_val(result), NbeVal::Sort(LevelId::ZERO)));
            } else {
                assert!(matches!(
                    tc.nbe.get_val(result),
                    NbeVal::ConstLazy { name, spine: EMPTY_SPINE, .. } if *name == q
                ));
            }
        }
    }
}

#[test]
fn bound_variable_closure_projects_without_extending_the_environment() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let lams = [0, 1, 2].map(|i| {
        let body = arena.intern_bvar(i);
        arena.intern_lam(NameId::ANONYMOUS, prop, body, BinderInfo::Default)
    });
    let (env, mut tc) = setup_env(&arena);
    let outer = tc.nbe.alloc_val(NbeVal::LitNatSmall(70));
    let arg = tc.nbe.alloc_val(NbeVal::LitNatSmall(71));
    let captured = tc.nbe.alloc_env(NbeEnvFrame { val: outer, prev: EMPTY_ENV, len: 1 });
    let spine = tc.nbe.alloc_spine(NbeSpine { arg, prev: EMPTY_SPINE });
    for mode in [DeltaMode::Off, DeltaMode::Full] {
        for (idx, expr) in lams.into_iter().enumerate() {
            let val = tc.nbe.alloc_val(NbeVal::Lam { expr, env: captured, lsubst: EMPTY_LEVEL_SUBST });
            let state = EvalState::ApplySpine { val, spine, spine_len: 1 };
            let before = tc.nbe.envs.len();
            let result = eval_state_to_val::<true>(
                &env, &mut tc, mode, state, false, None, &mut WhnfEvalScratch::new(), None,
            ).unwrap();
            if idx < 2 {
                assert_eq!(result, [arg, outer][idx]);
                assert_eq!(tc.nbe.envs.len(), before);
            } else {
                assert!(matches!(*tc.nbe.get_val(result), NbeVal::NeutralBVar { idx: 0, .. }));
            }
        }
    }
}

#[test]
fn immediate_beta_releases_only_private_spine_nodes() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let id = arena.intern_lam(NameId::ANONYMOUS, prop, b0, BinderInfo::Default);
    let app = arena.intern_app(b0, b1);
    let extended = arena.intern_app(app, b1);
    let (env, mut tc) = setup_env(&arena);
    let neutral = tc.nbe.alloc_val(NbeVal::NeutralFVar { fvar: FVarId(11), spine: EMPTY_SPINE });
    let lam = tc.nbe.alloc_val(NbeVal::Lam { expr: id, env: EMPTY_ENV, lsubst: EMPTY_LEVEL_SUBST });
    let prev = tc.nbe.alloc_env(NbeEnvFrame { val: neutral, prev: EMPTY_ENV, len: 1 });
    let context = tc.nbe.alloc_env(NbeEnvFrame { val: lam, prev, len: 2 });
    let tail = tc.nbe.alloc_spine(NbeSpine { arg: lam, prev: EMPTY_SPINE });
    let mut ws = WhnfEvalScratch::new();
    for (expr, mode) in [(app, DeltaMode::Full), (extended, DeltaMode::Full), (app, DeltaMode::Off)] {
        let initial = EvalState::EvalExpr {
            expr, env: context, env_len: 2, lsubst: EMPTY_LEVEL_SUBST,
            spine: tail, spine_len: 1,
        };
        let before = tc.nbe.spines.len();
        let result = eval_state_to_val::<true>(
            &env, &mut tc, mode, initial, false, None, &mut ws, None,
        ).unwrap();
        let NbeVal::NeutralFVar { fvar: FVarId(11), spine } = *tc.nbe.get_val(result) else {
            panic!("expected a neutral head");
        };
        if expr == extended {
            let remaining = tc.nbe.get_spine(spine);
            assert_eq!((remaining.arg, remaining.prev), (neutral, tail));
        } else {
            assert_eq!(spine, tail);
        }
        assert_eq!(tc.nbe.get_spine(tail).arg, lam);
        if mode == DeltaMode::Full {
            assert_eq!(tc.nbe.spines.len(), before + usize::from(expr == extended));
        } else {
            let shared = intern_spine(&mut tc, neutral, tail);
            assert_eq!(tc.nbe.get_spine(shared).prev, tail);
            assert!(tc.scratch.nbe_intern.is_spine_interned(shared));
        }
    }
}

#[test]
fn recycled_beta_preserves_caller_tails_partial_applications_and_interned_ids() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let id = arena.intern_lam(NameId::ANONYMOUS, prop, b0, BinderInfo::Default);
    let app = arena.intern_app(b0, b1);
    let extended = arena.intern_app(app, b1);
    for (expr, mode) in [(app, DeltaMode::Full), (extended, DeltaMode::Full), (app, DeltaMode::Off)] {
        let (env, mut tc) = setup_env(&arena);
        let neutral = tc.nbe.alloc_val(NbeVal::NeutralFVar { fvar: FVarId(11), spine: EMPTY_SPINE });
        let lam = tc.nbe.alloc_val(NbeVal::Lam { expr: id, env: EMPTY_ENV, lsubst: EMPTY_LEVEL_SUBST });
        let prev = tc.nbe.alloc_env(NbeEnvFrame { val: neutral, prev: EMPTY_ENV, len: 1 });
        let context = tc.nbe.alloc_env(NbeEnvFrame { val: lam, prev, len: 2 });
        let tail = tc.nbe.alloc_spine(NbeSpine { arg: lam, prev: EMPTY_SPINE });
        let outer = tc.nbe.begin_reuse_scope();
        let mut gc = gc::Collector::new(&tc);
        for _ in 0..7 {
            tc.nbe.alloc_spine(NbeSpine { arg: neutral, prev: EMPTY_SPINE });
        }
        let initial = EvalState::EvalExpr {
            expr, env: context, env_len: 2, lsubst: EMPTY_LEVEL_SUBST, spine: tail, spine_len: 1,
        };
        let empty = GenMap::with_capacity_pow2(16);
        gc.collect(&mut tc, &initial, &[], &empty, &empty);
        let mut ws = WhnfEvalScratch::new();
        let result = eval_state_to_val::<true>(
            &env, &mut tc, mode, initial, false, Some(&mut gc), &mut ws, None,
        ).unwrap();
        let NbeVal::NeutralFVar { fvar: FVarId(11), spine } = *tc.nbe.get_val(result) else {
            panic!("expected neutral head");
        };
        let shared = if mode == DeltaMode::Off { Some(intern_spine(&mut tc, neutral, tail)) } else { None };
        let free = &tc.nbe.reuse_slots().spines;
        assert!(!free.contains(&tail.0));
        if expr == extended {
            assert!(!free.contains(&spine.0));
            assert_eq!(tc.nbe.get_spine(spine).prev, tail);
        } else {
            assert_eq!(spine, tail);
        }
        if let Some(shared) = shared {
            assert!(!tc.nbe.reuse_slots().spines.contains(&shared.0));
            assert!(tc.scratch.nbe_intern.is_spine_interned(shared));
        } else {
            let next = tc.nbe.alloc_spine(NbeSpine { arg: lam, prev: EMPTY_SPINE });
            assert_eq!(next, SpineId(if expr == extended { 6 } else { 7 }));
        }
        assert_eq!(tc.nbe.get_spine(tail).arg, lam);
        tc.nbe.end_reuse_scope(outer);
    }
}

#[test]
fn head_dispatch_collects_after_the_last_argument_before_beta() {
    let mut arena = GlobalArena::new();
    let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let domain = arena.intern_sort(one);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let id = arena.intern_lam(NameId::ANONYMOUS, domain, b0, BinderInfo::Default);
    let ty = arena.intern_forall(NameId::ANONYMOUS, domain, domain, BinderInfo::Default);
    let name = arena.intern_name_str(NameId::ANONYMOUS, "boundaryId");
    arena.push_decl(Decl::Definition {
        name, level_params: Box::new([]), ty, val: id,
        hints: ReducibilityHints::Abbrev, safety: DefinitionSafety::Safe, all: Box::new([name]),
    });
    let constant = arena.intern_const(name, &[]);
    for head in [b0, constant] {
        let wrapped = arena.intern_mdata(head);
        let expr = arena.intern_app(wrapped, b1);
        let (env, mut tc) = setup_env(&arena);
        let mut ws = WhnfEvalScratch::new();
        let mut gc = gc::Collector::new(&tc);
        let arg = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
        let fun = tc.nbe.alloc_val(NbeVal::Lam { expr: id, env: EMPTY_ENV, lsubst: EMPTY_LEVEL_SUBST });
        let prev = tc.nbe.alloc_env(NbeEnvFrame { val: arg, prev: EMPTY_ENV, len: 1 });
        let context = tc.nbe.alloc_env(NbeEnvFrame { val: fun, prev, len: 2 });
        // The only allocation during descent is the spine cell. It must be
        // published with its environment before the head consumes the cell.
        for _ in 4..65_535 {
            tc.nbe.alloc_val(NbeVal::Sort(one));
        }
        assert!(!gc.due(&tc));
        gc::take_samples();
        let initial = EvalState::EvalExpr {
            expr, env: context, env_len: 2, lsubst: EMPTY_LEVEL_SUBST,
            spine: EMPTY_SPINE, spine_len: 0,
        };
        let result = eval_state_to_val::<false>(
            &env, &mut tc, DeltaMode::Full, initial, false, Some(&mut gc), &mut ws, None,
        ).unwrap();
        let samples = gc::take_samples();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].suffix_slots, 65_536);
        assert_eq!(samples[0].live_slots, 5);
        assert_eq!(result, arg);
        assert_eq!(tc.nbe.spines.len(), 1, "collection cancels private ownership");
    }
}

#[test]
fn short_nat_binding_matches_substitution_beneath_a_lambda() {
    let arena = GlobalArena::new();
    let mut pool = ExprPool::new(&arena);
    let ty = pool.mk_sort(LevelId::ZERO);
    let zero = pool.mk_bvar(0);
    let one = pool.mk_bvar(1);
    let mut body = pool.mk_app(one, zero);
    for i in 2..=16 {
        let var = pool.mk_bvar(i * 7);
        body = if i & 1 == 0 { pool.mk_app(var, body) } else { pool.mk_app(body, var) };
        let lam = pool.mk_lam(NameId::ANONYMOUS, ty, body, BinderInfo::Default);
        for n in [0, 1, 31] {
            let lit = pool.mk_nat_u64(n);
            let expected = pool.try_instantiate_bvar0(lam, lit).unwrap();
            let got = pool.bind_outer_nat(body, n);
            if i < 16 {
                assert_eq!(got, lam_body(&pool, expected));
            } else {
                assert_eq!(got, None);
            }
        }
    }
    let nested = pool.mk_lam(NameId::ANONYMOUS, ty, one, BinderInfo::Default);
    let unsupported = pool.mk_app(nested, one);
    assert_eq!(pool.bind_outer_nat(unsupported, 2), None);
}

#[test]
fn applied_nat_pair_preserves_captures_and_pending_arguments() {
    let mut arena = GlobalArena::new();
    let ty = arena.intern_sort(LevelId::ZERO);
    let a = arena.intern_bvar(0);
    let b = arena.intern_bvar(1);
    let f = arena.intern_bvar(2);
    let fb = arena.intern_app(f, b);
    let body = arena.intern_app(fb, a);
    let inner = arena.intern_lam(NameId::ANONYMOUS, ty, body, BinderInfo::Default);
    let lam = arena.intern_lam(NameId::ANONYMOUS, ty, inner, BinderInfo::Default);
    let (env, mut tc) = setup_env(&arena);
    for n in [0, 1, 31, 32, u64::MAX] {
        let fun = tc.nbe.alloc_val(NbeVal::NeutralFVar { fvar: FVarId(23), spine: EMPTY_SPINE });
        let captured = tc.nbe.alloc_env(NbeEnvFrame { val: fun, prev: EMPTY_ENV, len: 1 });
        let closure = tc.nbe.alloc_val(NbeVal::Lam { expr: lam, env: captured, lsubst: EMPTY_LEVEL_SUBST });
        let first = tc.nbe.alloc_val(NbeVal::LitNatSmall(n));
        let second = tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
        let tail = tc.nbe.alloc_spine(NbeSpine { arg: fun, prev: EMPTY_SPINE });
        let args = tc.nbe.alloc_spine(NbeSpine { arg: second, prev: tail });
        let spine = tc.nbe.alloc_spine(NbeSpine { arg: first, prev: args });
        let before = tc.nbe.envs.len();
        let state = EvalState::ApplySpine { val: closure, spine, spine_len: 3 };
        let got = eval_state_to_val::<false>(
            &env, &mut tc, DeltaMode::Full, state, false, None, &mut WhnfEvalScratch::new(), None,
        ).unwrap();
        let NbeVal::NeutralFVar { fvar: FVarId(23), spine } = *tc.nbe.get_val(got) else {
            panic!("wrong captured function");
        };
        let first = *tc.nbe.get_spine(spine);
        assert_eq!(*tc.nbe.get_val(first.arg), NbeVal::LitNatSmall(n));
        let rest = *tc.nbe.get_spine(first.prev);
        assert_eq!((rest.arg, rest.prev), (second, tail));
        assert_eq!(tc.nbe.envs.len() - before, if n < SMALL_NAT_COUNT as u64 { 1 } else { 2 });
    }
}

#[test]
fn forwarded_arguments_preserve_order_across_blocks_and_collection() {
    let mut arena = GlobalArena::new();
    let indices = [96, 65, 97, 63, 0, 64, 95, 96, 64, 98, 127, 128, 129];
    let mut expr = arena.intern_bvar(130);
    for index in indices {
        let arg = arena.intern_bvar(index);
        expr = arena.intern_app(expr, arg);
    }
    for depth in [130, 300] {
        let (env, mut tc) = setup_env(&arena);
        let mut gc = gc::Collector::new(&tc);
        let mut root = EMPTY_ENV;
        let mut expected = Vec::new();
        for len in 1..=depth {
            let val = tc.nbe.alloc_val(NbeVal::LitNatSmall(u64::from(len)));
            root = tc.nbe.alloc_env(NbeEnvFrame { val, prev: root, len });
            expected.push(val);
            // Adjacent binders need not have adjacent storage slots.
            tc.nbe.alloc_env(NbeEnvFrame { val, prev: EMPTY_ENV, len: 1 });
        }
        // Use the same open expression with both compact and wide frames.
        let mut body = expr;
        if depth > 130 {
            body = tc.pool.mk_bvar(depth);
            for index in indices {
                let arg = tc.pool.mk_bvar(index);
                body = tc.pool.mk_app(body, arg);
            }
        }
        // Trigger collection five arguments into the application descent.
        for _ in (3 * depth)..65_531 {
            tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO));
        }
        gc::take_samples();
        let state = EvalState::EvalExpr {
            expr: body, env: root, env_len: depth, lsubst: EMPTY_LEVEL_SUBST,
            spine: EMPTY_SPINE, spine_len: 0,
        };
        let result = eval_state_to_val::<false>(
            &env, &mut tc, DeltaMode::Full, state, false, Some(&mut gc),
            &mut WhnfEvalScratch::new(), None,
        ).unwrap();
        assert!(!gc::take_samples().is_empty());
        let NbeVal::NeutralBVar { idx: 0, mut spine } = *tc.nbe.get_val(result) else {
            panic!("expected an open application");
        };
        for index in indices {
            let node = *tc.nbe.get_spine(spine);
            assert_eq!(node.arg, expected[(depth - 1 - index) as usize]);
            spine = node.prev;
        }
        assert_eq!(spine, EMPTY_SPINE);
    }
}

#[test]
fn long_open_application_descent_collects_before_finishing_the_spine() {
    const ARITY: usize = 70_000;
    let mut arena = GlobalArena::new();
    let one = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let domain = arena.intern_sort(one);
    let prop = arena.intern_sort(LevelId::ZERO);
    let name = arena.intern_name_str(NameId::ANONYMOUS, "longFunction");
    let mut ty = domain;
    for _ in 0..ARITY { ty = arena.intern_forall(NameId::ANONYMOUS, domain, ty, BinderInfo::Default); }
    arena.push_decl(Decl::Axiom { name, level_params: Box::new([]), ty, is_unsafe: false });
    let mut body = arena.intern_const(name, &[]);
    let b0 = arena.intern_bvar(0);
    for i in 0..ARITY {
        body = arena.intern_app(body, b0);
        if i % 4096 == 0 { body = arena.intern_mdata(body); }
    }
    let function = arena.intern_lam(NameId::ANONYMOUS, domain, body, BinderInfo::Default);
    let root = arena.intern_app(function, prop);
    let (env, mut tc) = setup_env(&arena);
    for _ in 0..17 { tc.nbe.alloc_val(NbeVal::Sort(LevelId::ZERO)); }
    gc::take_samples();
    let result = eval_to_val(&env, &mut tc, DeltaMode::Full, root, false).unwrap();
    let NbeVal::ConstLazy { name: got_name, mut spine, .. } = *tc.nbe.get_val(result) else {
        panic!("expected a neutral application");
    };
    assert_eq!(got_name, name);
    for _ in 0..ARITY {
        let frame = tc.nbe.get_spine(spine);
        assert!(matches!(tc.nbe.get_val(frame.arg), NbeVal::Sort(LevelId::ZERO)));
        spine = frame.prev;
    }
    assert_eq!(spine, EMPTY_SPINE);
    let samples = gc::take_samples();
    assert!(!samples.is_empty(), "batch descent must respect GC pressure");
    assert!(samples[0].suffix_slots < ARITY, "collect before the whole spine is allocated");
    assert_eq!(samples[0].prefix_protected, SMALL_NAT_COUNT + 17);
}

fn finalize_arena(mut arena: GlobalArena, decls: Vec<Decl>) -> GlobalArena {
    for d in decls {
        arena.push_decl(d);
    }
    arena
}

fn setup_env<'a>(arena: &'a GlobalArena) -> (KernelEnv<'a>, TcState<'a>) {
    let mut env = KernelEnv::new(arena);
    for (i, d) in arena.decls.iter().enumerate() {
        let did = crate::types::DeclId(i as u32);
        env.registered.insert(d.name(), did);
        match d {
            Decl::Constructor(c) => {
                env.ctors.insert(c.name, c.clone());
            }
            Decl::Recursor(r) => {
                env.recs.insert(r.name, r.clone());
            }
            Decl::Quot { name, kind, .. } => match kind {
                QuotKind::Type => env.quot_state.quot_type = Some(*name),
                QuotKind::Ctor => env.quot_state.quot_ctor = Some(*name),
                QuotKind::Lift => env.quot_state.quot_lift = Some(*name),
                QuotKind::Ind => env.quot_state.quot_ind = Some(*name),
            },
            _ => {}
        }
    }
    let tc = TcState::new(arena);
    (env, tc)
}

fn assert_expr_struct_eq(pool: &ExprPool<'_>, a: ExprId, b: ExprId) {
    let mut stack = vec![(a, b)];
    while let Some((x, y)) = stack.pop() {
        let x = pool.strip_mdata(x);
        let y = pool.strip_mdata(y);
        if x == y {
            continue;
        }
        let hx = pool.get_expr(x).expect("valid x");
        let hy = pool.get_expr(y).expect("valid y");
        assert_eq!(hx.tag, hy.tag, "tag mismatch: {:?} vs {:?}", hx.tag, hy.tag);
        match hx.tag {
            ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => assert_eq!(hx.a, hy.a),
            ExprTag::Const => {
                assert_eq!(hx.a, hy.a);
                assert_eq!(pool.get_const_levels(x), pool.get_const_levels(y));
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.push((ExprId(hx.a), ExprId(hy.a)));
                stack.push((ExprId(hx.b), ExprId(hy.b)));
            }
            ExprTag::LetE => {
                stack.push((ExprId(hx.a), ExprId(hy.a)));
                stack.push((ExprId(hx.b), ExprId(hy.b)));
                stack.push((ExprId(hx.c), ExprId(hy.c)));
            }
            ExprTag::LitNat => assert_eq!(pool.get_nat_val(x), pool.get_nat_val(y)),
            ExprTag::LitStr => assert_eq!(pool.get_str(x), pool.get_str(y)),
            ExprTag::Proj => {
                assert_eq!(hx.a, hy.a);
                assert_eq!(hx.b, hy.b);
                stack.push((ExprId(hx.c), ExprId(hy.c)));
            }
            ExprTag::MData => unreachable!(),
        }
    }
}

#[test]
fn whnf_vs_whnf_core_and_cache_isolation() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_id = arena.intern_name_str(NameId::ANONYMOUS, "myId");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = arena.intern_bvar(0);
    let lam_id = arena.intern_lam(n_x, sort1, b0, BinderInfo::Default);
    let ty_id = arena.intern_forall(n_x, sort1, sort1, BinderInfo::Default);

    let d_id = Decl::Definition {
        name: n_id,
        level_params: Box::new([]),
        ty: ty_id,
        val: lam_id,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([n_id]),
    };
    let arena = finalize_arena(arena, vec![d_id]);
    let (env, mut tc) = setup_env(&arena);

    let c_id = tc.pool.mk_const(n_id, &[]);
    let app_e = tc.pool.mk_app(c_id, prop);

    // `whnf_core` must NOT unfold `myId` head, and must NOT pollute `whnf_cache`!
    let core_res = whnf_core(&env, &mut tc, app_e).unwrap();
    assert_eq!(core_res, app_e);
    assert!(tc.scratch.whnf_cache.get(&app_e.0).is_none());

    // `whnf` DOES unfold `myId` head and caches ONLY full `whnf` result.
    let full_res = whnf(&env, &mut tc, app_e).unwrap();
    assert_expr_struct_eq(&tc.pool, full_res, prop);
    assert_eq!(tc.scratch.whnf_cache.get(&app_e.0), Some(&full_res.0));

    // Subsequent `whnf_core` MUST still NOT return the cached `whnf` result!
    let core_res2 = whnf_core(&env, &mut tc, app_e).unwrap();
    assert_eq!(core_res2, app_e);
}

#[test]
fn whnf_let_fvar_and_open_bvar_and_closure_level_subst() {
    let mut arena = GlobalArena::new();
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);
    let sort0 = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);

    let n_fam = arena.intern_name_str(NameId::ANONYMOUS, "Family");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    // Family.{u} : Sort u -> Sort (succ u) := fun (_ : Sort u) => Sort u
    let fam_val = arena.intern_lam(nx, sort_u, sort_u, BinderInfo::Default);
    let succ_lu = arena.intern_level(LevelNode::Succ(lu));
    let sort_succ_u = arena.intern_sort(succ_lu);
    let fam_ty = arena.intern_forall(nx, sort_u, sort_succ_u, BinderInfo::Default);
    let d_fam = Decl::Definition {
        name: n_fam,
        level_params: Box::new([nu]),
        ty: fam_ty,
        val: fam_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([n_fam]),
    };

    let arena = finalize_arena(arena, vec![d_fam]);
    let (env, mut tc) = setup_env(&arena);

    // 1. Closure level_subst (Defense #3): Family.{1} vs Family.{0} must read back with distinct level_subst!
    let f1 = tc.pool.mk_const(n_fam, &[l1]);
    let f0 = tc.pool.mk_const(n_fam, &[LevelId::ZERO]);
    let w1 = whnf(&env, &mut tc, f1).unwrap();
    let w0 = whnf(&env, &mut tc, f0).unwrap();
    assert_ne!(w1, w0);
    let exp1 = tc.pool.mk_lam(nx, sort1, sort1, BinderInfo::Default);
    let exp0 = tc.pool.mk_lam(nx, sort0, sort0, BinderInfo::Default);
    assert_expr_struct_eq(&tc.pool, w1, exp1);
    assert_expr_struct_eq(&tc.pool, w0, exp0);

    // 2. Let-bound FVar zeta-unfolding in `whnf_core`
    let fv = tc.local_ctx.push_let(sort1, sort0, BinderInfo::Default);
    let fv_e = tc.pool.mk_fvar(fv);
    let w_fv = whnf_core(&env, &mut tc, fv_e).unwrap();
    assert_expr_struct_eq(&tc.pool, w_fv, sort0);

    // 3. Open-term `whnf`: `(fun _ : Sort 0 => #1) (Sort 0)` -> `#0` (shifted properly!)
    let b1 = tc.pool.mk_bvar(1);
    let lam_open = tc.pool.mk_lam(nx, sort0, b1, BinderInfo::Default);
    let app_open = tc.pool.mk_app(lam_open, sort0);
    let res_open = whnf(&env, &mut tc, app_open).unwrap();
    assert_eq!(res_open, tc.pool.mk_bvar(0));

    // Open-term under binder: `(fun _ : Sort 0 => fun _ : Sort 0 => #2) (Sort 0)` -> `fun _ => #1`
    let b2 = tc.pool.mk_bvar(2);
    let inner_lam = tc.pool.mk_lam(nx, sort0, b2, BinderInfo::Default);
    let outer_lam = tc.pool.mk_lam(nx, sort0, inner_lam, BinderInfo::Default);
    let app_open2 = tc.pool.mk_app(outer_lam, sort0);
    let res_open2 = whnf(&env, &mut tc, app_open2).unwrap();
    let sb1 = tc.pool.mk_bvar(1);
    let expected_open2 = tc.pool.mk_lam(nx, sort0, sb1, BinderInfo::Default);
    assert_eq!(res_open2, expected_open2);
}

#[test]
fn whnf_nat_1_plus_14_and_excludes_log2_pred() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_beq = arena.intern_name_str(n_nat, "beq");
    let n_log2 = arena.intern_name_str(n_nat, "log2");
    let n_pred = arena.intern_name_str(n_nat, "pred");
    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_true = arena.intern_name_str(n_bool, "true");
    let n_false = arena.intern_name_str(n_bool, "false");

    let nat_c = arena.intern_const(n_nat, &[]);
    let bool_c = arena.intern_const(n_bool, &[]);
    let b0 = arena.intern_bvar(0);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let id_nat = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let nat_to_bool = arena.intern_forall(nx, nat_c, bool_c, BinderInfo::Default);
    let nat2_to_bool = arena.intern_forall(nx, nat_c, nat_to_bool, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_succ,
            level_params: Box::new([]),
            ty: nat_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_beq,
            level_params: Box::new([]),
            ty: nat2_to_bool,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_bool,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_true,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_false,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        },
        // Custom `Nat.log2 := fun n => n` (attack `nat-log2-not-native-bad`)
        Decl::Definition {
            name: n_log2,
            level_params: Box::new([]),
            ty: nat_to_nat,
            val: id_nat,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_log2]),
        },
        // Custom `Nat.pred := fun n => n`
        Decl::Definition {
            name: n_pred,
            level_params: Box::new([]),
            ty: nat_to_nat,
            val: id_nat,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pred]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let lit8 = tc.pool.mk_nat_u64(8);
    let lit3 = tc.pool.mk_nat_u64(3);
    let succ_c = tc.pool.mk_const(n_succ, &[]);
    let add_c = tc.pool.mk_const(n_add, &[]);
    let beq_c = tc.pool.mk_const(n_beq, &[]);
    let log2_c = tc.pool.mk_const(n_log2, &[]);
    let pred_c = tc.pool.mk_const(n_pred, &[]);

    // `Nat.succ 8` -> `9`
    let s8 = tc.pool.mk_app(succ_c, lit8);
    assert_eq!(whnf_core(&env, &mut tc, s8).unwrap(), tc.pool.mk_nat_u64(9));

    // `Nat.add 8 3` -> `11`
    let add_8 = tc.pool.mk_app(add_c, lit8);
    let add_8_3 = tc.pool.mk_app(add_8, lit3);
    assert_eq!(
        whnf_core(&env, &mut tc, add_8_3).unwrap(),
        tc.pool.mk_nat_u64(11)
    );

    // `Nat.beq 8 8` -> `Bool.true`
    let beq_8 = tc.pool.mk_app(beq_c, lit8);
    let beq_8_8 = tc.pool.mk_app(beq_8, lit8);
    assert_eq!(
        whnf_core(&env, &mut tc, beq_8_8).unwrap(),
        tc.pool.mk_const(n_true, &[])
    );

    // `Nat.log2 8` MUST unfold `Nat.log2` -> `8` (NOT natively compute `3`!)
    let log2_8 = tc.pool.mk_app(log2_c, lit8);
    assert_eq!(whnf(&env, &mut tc, log2_8).unwrap(), lit8);

    // `Nat.pred 8` MUST unfold `Nat.pred` -> `8` (NOT natively compute `7`!)
    let pred_8 = tc.pool.mk_app(pred_c, lit8);
    assert_eq!(whnf(&env, &mut tc, pred_8).unwrap(), lit8);
}

#[test]
fn whnf_quot_and_utf8_litstr_expansion() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let prop = arena.intern_sort(LevelId::ZERO);

    let n_quot = arena.intern_name_str(NameId::ANONYMOUS, "Quot");
    let n_qmk = arena.intern_name_str(n_quot, "mk");
    let n_qlift = arena.intern_name_str(n_quot, "lift");
    let n_qind = arena.intern_name_str(n_quot, "ind");

    let n_a = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let n_r = arena.intern_name_str(NameId::ANONYMOUS, "r");
    let n_b = arena.intern_name_str(NameId::ANONYMOUS, "B");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let n_h = arena.intern_name_str(NameId::ANONYMOUS, "h");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_str = arena.intern_name_str(NameId::ANONYMOUS, "String");
    let n_str_of_list = arena.intern_name_str(n_str, "ofList");
    let n_list = arena.intern_name_str(NameId::ANONYMOUS, "List");
    let n_nil = arena.intern_name_str(n_list, "nil");
    let n_cons = arena.intern_name_str(n_list, "cons");
    let n_char = arena.intern_name_str(NameId::ANONYMOUS, "Char");
    let n_char_mk = arena.intern_name_str(n_char, "mk");
    let n_char_of_nat = arena.intern_name_str(n_char, "ofNat");
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");

    let nat_e = arena.intern_const(n_nat, &[]);
    let char_e = arena.intern_const(n_char, &[]);
    let str_e = arena.intern_const(n_str, &[]);
    let list0_e = arena.intern_const(n_list, &[LevelId::ZERO]);
    let list_char_e = arena.intern_app(list0_e, char_e);
    let char_of_nat_ty = arena.intern_forall(NameId::ANONYMOUS, nat_e, char_e, BinderInfo::Default);
    let str_of_list_ty =
        arena.intern_forall(NameId::ANONYMOUS, list_char_e, str_e, BinderInfo::Default);

    let decls = vec![
        Decl::Quot {
            name: n_quot,
            level_params: Box::new([]),
            ty: prop,
            kind: QuotKind::Type,
        },
        Decl::Quot {
            name: n_qmk,
            level_params: Box::new([]),
            ty: prop,
            kind: QuotKind::Ctor,
        },
        Decl::Quot {
            name: n_qlift,
            level_params: Box::new([]),
            ty: prop,
            kind: QuotKind::Lift,
        },
        Decl::Quot {
            name: n_qind,
            level_params: Box::new([]),
            ty: prop,
            kind: QuotKind::Ind,
        },
        Decl::Axiom {
            name: n_a,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_r,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_b,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_h,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_x,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_str,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_str_of_list,
            level_params: Box::new([]),
            ty: str_of_list_ty,
            is_unsafe: false,
        },
        Decl::Inductive(crate::types::InductiveInfo {
            name: n_list,
            level_params: Box::new([n_u]),
            ty: sort1,
            num_params: 1,
            num_indices: 0,
            all: Box::new([n_list]),
            ctors: Box::new([n_nil, n_cons]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_nil,
            level_params: Box::new([n_u]),
            ty: prop,
            indep_ind: n_list,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_cons,
            level_params: Box::new([n_u]),
            ty: prop,
            indep_ind: n_list,
            cidx: 1,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        }),
        Decl::Inductive(crate::types::InductiveInfo {
            name: n_char,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_char]),
            ctors: Box::new([n_char_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Axiom {
            name: n_char_of_nat,
            level_params: Box::new([]),
            ty: char_of_nat_ty,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    // `Quot.lift A r B f h (Quot.mk A r x)` -> `f x`
    let a_c = tc.pool.mk_const(n_a, &[]);
    let r_c = tc.pool.mk_const(n_r, &[]);
    let b_c = tc.pool.mk_const(n_b, &[]);
    let f_c = tc.pool.mk_const(n_f, &[]);
    let h_c = tc.pool.mk_const(n_h, &[]);
    let x_c = tc.pool.mk_const(n_x, &[]);
    let qmk_c = tc.pool.mk_const(n_qmk, &[]);
    let qlift_c = tc.pool.mk_const(n_qlift, &[]);

    let q1 = tc.pool.mk_app(qmk_c, a_c);
    let q2 = tc.pool.mk_app(q1, r_c);
    let qmk_app = tc.pool.mk_app(q2, x_c);
    let mut lift_app = tc.pool.mk_app(qlift_c, a_c);
    lift_app = tc.pool.mk_app(lift_app, r_c);
    lift_app = tc.pool.mk_app(lift_app, b_c);
    lift_app = tc.pool.mk_app(lift_app, f_c);
    lift_app = tc.pool.mk_app(lift_app, h_c);
    lift_app = tc.pool.mk_app(lift_app, qmk_app);

    let reduced = whnf_core(&env, &mut tc, lift_app).unwrap();
    assert_eq!(reduced, tc.pool.mk_app(f_c, x_c));

    // UTF-8 Unicode scalar expansion: `"é"` -> `[Char.ofNat 0xE9]` (NOT 0xC3, 0xA9!)
    let lit_e_acute = tc.pool.mk_str("é");
    let expanded = expand_lit_str(&env, &mut tc, lit_e_acute).unwrap();
    let char_ty = tc.pool.mk_const(n_char, &[]);
    let nil_c = tc.pool.mk_const(n_nil, &[LevelId::ZERO]);
    let nil_e = tc.pool.mk_app(nil_c, char_ty);
    let cons_c = tc.pool.mk_const(n_cons, &[LevelId::ZERO]);
    let cons_e = tc.pool.mk_app(cons_c, char_ty);
    let char_of_nat_c = tc.pool.mk_const(n_char_of_nat, &[]);
    let lit_e9 = tc.pool.mk_nat_u64(0xE9);
    let ch_e = tc.pool.mk_app(char_of_nat_c, lit_e9);
    let cons_ch = tc.pool.mk_app(cons_e, ch_e);
    let expected_list = tc.pool.mk_app(cons_ch, nil_e);
    let str_of_list_c = tc.pool.mk_const(n_str_of_list, &[]);
    let expected_str = tc.pool.mk_app(str_of_list_c, expected_list);
    assert_eq!(expanded, expected_str);
}

#[test]
fn whnf_deep_beta_chain_no_stack_overflow() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);
    let id_lam = arena.intern_lam(NameId::ANONYMOUS, prop, b0, BinderInfo::Default);
    let mut term = prop;
    for _ in 0..12_000 {
        term = arena.intern_app(id_lam, term);
    }
    let env = KernelEnv::new(&arena);
    let mut tc = TcState::new(&arena);
    let res_deep = whnf(&env, &mut tc, term).unwrap();
    assert_expr_struct_eq(&tc.pool, res_deep, prop);
}

#[test]
fn whnf_structure_eta_rec_reduction_type_singleton_and_1_field_struct() {
    use crate::kernel::inductive::{InductiveMetadata, StructureEtaInfo};
    use crate::types::{ConstructorInfo, RecursorRule};

    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    // 1. Unit-like Type singleton (`Single : Type`, 0 fields, `is_unit_like = true`)
    let n_single = arena.intern_name_str(NameId::ANONYMOUS, "Single");
    let n_single_mk = arena.intern_name_str(n_single, "mk");
    let n_single_rec = arena.intern_name_str(n_single, "rec");
    let n_s_ax = arena.intern_name_str(NameId::ANONYMOUS, "s");

    // 2. 1-field structure (`Wrap : Type`, ctor `Wrap.mk : Nat -> Wrap`)
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_wrap = arena.intern_name_str(NameId::ANONYMOUS, "Wrap");
    let n_wrap_mk = arena.intern_name_str(n_wrap, "mk");
    let n_wrap_rec = arena.intern_name_str(n_wrap, "rec");
    let n_w_ax = arena.intern_name_str(NameId::ANONYMOUS, "w");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let single_c = arena.intern_const(n_single, &[]);
    let single_mk_c = arena.intern_const(n_single_mk, &[]);
    let nat_c = arena.intern_const(n_nat, &[]);
    let wrap_c = arena.intern_const(n_wrap, &[]);
    let wrap_mk_c = arena.intern_const(n_wrap_mk, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);

    // Single.rec rule RHS: fun motive minor => minor
    let s_motive_ty = arena.intern_forall(nx, single_c, sort_u, BinderInfo::Default);
    let s_minor_ty = arena.intern_app(b0, single_mk_c);
    let s_app = arena.intern_app(b1, b0);
    let s_rec_t2 = arena.intern_forall(nx, single_c, s_app, BinderInfo::Default);
    let s_rec_t1 = arena.intern_forall(nx, s_minor_ty, s_rec_t2, BinderInfo::Default);
    let s_rec_ty = arena.intern_forall(nx, s_motive_ty, s_rec_t1, BinderInfo::Default);
    let s_rhs_inner = arena.intern_lam(nx, s_minor_ty, b0, BinderInfo::Default);
    let s_rhs = arena.intern_lam(nx, s_motive_ty, s_rhs_inner, BinderInfo::Default);

    // Wrap.rec rule RHS: fun motive minor n => minor n
    let w_mk_ty = arena.intern_forall(nx, nat_c, wrap_c, BinderInfo::Default);
    let w_motive_ty = arena.intern_forall(nx, wrap_c, sort_u, BinderInfo::Default);
    let w_mk_b0 = arena.intern_app(wrap_mk_c, b0);
    let w_m_mk = arena.intern_app(b1, w_mk_b0);
    let w_minor_ty = arena.intern_forall(nx, nat_c, w_m_mk, BinderInfo::Default);
    let w_m_b0 = arena.intern_app(b1, b0);
    let w_rec_t2 = arena.intern_forall(nx, wrap_c, w_m_b0, BinderInfo::Default);
    let w_rec_t1 = arena.intern_forall(nx, w_minor_ty, w_rec_t2, BinderInfo::Default);
    let w_rec_ty = arena.intern_forall(nx, w_motive_ty, w_rec_t1, BinderInfo::Default);
    let w_app = arena.intern_app(b1, b0);
    let w_rhs_n = arena.intern_lam(nx, nat_c, w_app, BinderInfo::Default);
    let w_rhs_min = arena.intern_lam(nx, w_minor_ty, w_rhs_n, BinderInfo::Default);
    let w_rhs = arena.intern_lam(nx, w_motive_ty, w_rhs_min, BinderInfo::Default);

    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: nat_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_single,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_single_mk,
            level_params: Box::new([]),
            ty: single_c,
            indep_ind: n_single,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_single_rec,
            level_params: Box::new([nu]),
            ty: s_rec_ty,
            all: Box::new([n_single]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_single_mk,
                nfields: 0,
                rhs: s_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_s_ax,
            level_params: Box::new([]),
            ty: single_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_wrap,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_wrap_mk,
            level_params: Box::new([]),
            ty: w_mk_ty,
            indep_ind: n_wrap,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_wrap_rec,
            level_params: Box::new([nu]),
            ty: w_rec_ty,
            all: Box::new([n_wrap]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_wrap_mk,
                nfields: 1,
                rhs: w_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_w_ax,
            level_params: Box::new([]),
            ty: wrap_c,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_single,
        InductiveMetadata {
            name: n_single,
            level_params: Box::new([]),
            all: Box::new([n_single]),
            ctors: Box::new([n_single_mk]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: l1,
            is_rec: false,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: true,
                ctor_name: Some(n_single_mk),
                num_params: 0,
                num_fields: 0,
                is_unit_like: true,
            },
        },
    );
    env.ind_metas.insert(
        n_wrap,
        InductiveMetadata {
            name: n_wrap,
            level_params: Box::new([]),
            all: Box::new([n_wrap]),
            ctors: Box::new([n_wrap_mk]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: l1,
            is_rec: false,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: true,
                ctor_name: Some(n_wrap_mk),
                num_params: 0,
                num_fields: 1,
                is_unit_like: false,
            },
        },
    );

    // `Single.rec motive minor s` -> `minor` (even though `s` is an axiom, `k = false`)
    let s_rec_c = tc.pool.mk_const(n_single_rec, &[l1]);
    let s_motive = tc
        .pool
        .mk_lam(nx, single_c, nat_to_nat, BinderInfo::Default);
    let f_c = tc.pool.mk_const(n_f, &[]);
    let s_ax = tc.pool.mk_const(n_s_ax, &[]);
    let sr1 = tc.pool.mk_app(s_rec_c, s_motive);
    let sr2 = tc.pool.mk_app(sr1, f_c);
    let sr3 = tc.pool.mk_app(sr2, s_ax);
    let got_sr = whnf_core(&env, &mut tc, sr3).unwrap();
    assert_expr_struct_eq(&tc.pool, got_sr, f_c);

    // `Wrap.rec motive f w` -> `f (Proj(Wrap, 0, w))`
    let w_rec_c = tc.pool.mk_const(n_wrap_rec, &[l1]);
    let w_motive = tc.pool.mk_lam(nx, wrap_c, nat_c, BinderInfo::Default);
    let w_ax = tc.pool.mk_const(n_w_ax, &[]);
    let wr1 = tc.pool.mk_app(w_rec_c, w_motive);
    let wr2 = tc.pool.mk_app(wr1, f_c);
    let wr3 = tc.pool.mk_app(wr2, w_ax);
    let proj_w = tc.pool.mk_proj(n_wrap, 0, w_ax);
    let expected_w = tc.pool.mk_app(f_c, proj_w);
    let got_wr = whnf_core(&env, &mut tc, wr3).unwrap();
    assert_expr_struct_eq(&tc.pool, got_wr, expected_w);
}

#[test]
fn whnf_structure_eta_rec_blocks_indexed_recursive_and_prop() {
    use crate::kernel::inductive::{InductiveMetadata, StructureEtaInfo};
    use crate::types::{ConstructorInfo, RecursorRule};

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    // Recursive or indexed structure with `eligible = false` (like `Acc` / `IndexedUnit`)
    // and `PUnit.{u}` (`eligible = true`, `can_apply_at_runtime(true) == false` when `u = 0`).
    let n_idx = arena.intern_name_str(NameId::ANONYMOUS, "IdxStruct");
    let n_idx_mk = arena.intern_name_str(n_idx, "mk");
    let n_idx_rec = arena.intern_name_str(n_idx, "rec");
    let n_ix = arena.intern_name_str(NameId::ANONYMOUS, "ix");
    let n_punit = arena.intern_name_str(NameId::ANONYMOUS, "PUnit");
    let n_punit_mk = arena.intern_name_str(n_punit, "unit");
    let n_punit_rec = arena.intern_name_str(n_punit, "rec");
    let n_pu = arena.intern_name_str(NameId::ANONYMOUS, "pu");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let idx_c = arena.intern_const(n_idx, &[]);
    let idx_mk_c = arena.intern_const(n_idx_mk, &[]);
    let punit0_c = arena.intern_const(n_punit, &[LevelId::ZERO]);
    let punitu_c = arena.intern_const(n_punit, &[lu]);
    let punitu_mk_c = arena.intern_const(n_punit_mk, &[lu]);
    let nat_c = arena.intern_const(n_nat, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);

    let idx_motive_ty = arena.intern_forall(nx, idx_c, sort_u, BinderInfo::Default);
    let idx_minor_ty = arena.intern_app(b0, idx_mk_c);
    let idx_app = arena.intern_app(b1, b0);
    let idx_rec_t2 = arena.intern_forall(nx, idx_c, idx_app, BinderInfo::Default);
    let idx_rec_t1 = arena.intern_forall(nx, idx_minor_ty, idx_rec_t2, BinderInfo::Default);
    let idx_rec_ty = arena.intern_forall(nx, idx_motive_ty, idx_rec_t1, BinderInfo::Default);
    let idx_rhs_in = arena.intern_lam(nx, idx_minor_ty, b0, BinderInfo::Default);
    let idx_rhs = arena.intern_lam(nx, idx_motive_ty, idx_rhs_in, BinderInfo::Default);

    let nv = arena.intern_name_str(NameId::ANONYMOUS, "v");
    let lv = arena.intern_level(LevelNode::Param(nv));
    let sort_v = arena.intern_sort(lv);
    let pu_motive_ty = arena.intern_forall(nx, punitu_c, sort_v, BinderInfo::Default);
    let pu_minor_ty = arena.intern_app(b0, punitu_mk_c);
    let pu_app = arena.intern_app(b1, b0);
    let pu_rec_t2 = arena.intern_forall(nx, punitu_c, pu_app, BinderInfo::Default);
    let pu_rec_t1 = arena.intern_forall(nx, pu_minor_ty, pu_rec_t2, BinderInfo::Default);
    let pu_rec_ty = arena.intern_forall(nx, pu_motive_ty, pu_rec_t1, BinderInfo::Default);
    let pu_rhs_in = arena.intern_lam(nx, pu_minor_ty, b0, BinderInfo::Default);
    let pu_rhs = arena.intern_lam(nx, pu_motive_ty, pu_rhs_in, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_idx,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_idx_mk,
            level_params: Box::new([]),
            ty: idx_c,
            indep_ind: n_idx,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_idx_rec,
            level_params: Box::new([nu]),
            ty: idx_rec_ty,
            all: Box::new([n_idx]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_idx_mk,
                nfields: 0,
                rhs: idx_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_ix,
            level_params: Box::new([]),
            ty: idx_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_punit,
            level_params: Box::new([nu]),
            ty: sort_u,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_punit_mk,
            level_params: Box::new([nu]),
            ty: punitu_c,
            indep_ind: n_punit,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_punit_rec,
            level_params: Box::new([nv, nu]),
            ty: pu_rec_ty,
            all: Box::new([n_punit]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_punit_mk,
                nfields: 0,
                rhs: pu_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_pu,
            level_params: Box::new([]),
            ty: punit0_c,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_idx,
        InductiveMetadata {
            name: n_idx,
            level_params: Box::new([]),
            all: Box::new([n_idx]),
            ctors: Box::new([n_idx_mk]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: l1,
            is_rec: true,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: Some(n_idx_mk),
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_punit,
        InductiveMetadata {
            name: n_punit,
            level_params: Box::new([nu]),
            all: Box::new([n_punit]),
            ctors: Box::new([n_punit_mk]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: lu,
            is_rec: false,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: true,
                ctor_name: Some(n_punit_mk),
                num_params: 0,
                num_fields: 0,
                is_unit_like: true,
            },
        },
    );

    let zero_c = tc.pool.mk_const(n_zero, &[]);
    // Ineligible (`eligible = false`): must stay stuck!
    let idx_rec_c = tc.pool.mk_const(n_idx_rec, &[l1]);
    let idx_motive = tc.pool.mk_lam(nx, idx_c, nat_c, BinderInfo::Default);
    let ix_c = tc.pool.mk_const(n_ix, &[]);
    let ir1 = tc.pool.mk_app(idx_rec_c, idx_motive);
    let ir2 = tc.pool.mk_app(ir1, zero_c);
    let ir3 = tc.pool.mk_app(ir2, ix_c);
    let got_ir = whnf(&env, &mut tc, ir3).unwrap();
    assert_expr_struct_eq(&tc.pool, got_ir, ir3);

    // `PUnit.{0} : Prop` (`inst_is_prop = true`, `k = false`): must stay stuck!
    let pu_rec_c = tc.pool.mk_const(n_punit_rec, &[l1, LevelId::ZERO]);
    let pu_motive = tc.pool.mk_lam(nx, punit0_c, nat_c, BinderInfo::Default);
    let pu_ax = tc.pool.mk_const(n_pu, &[]);
    let pr1 = tc.pool.mk_app(pu_rec_c, pu_motive);
    let pr2 = tc.pool.mk_app(pr1, zero_c);
    let pr3 = tc.pool.mk_app(pr2, pu_ax);
    let got_pr = whnf(&env, &mut tc, pr3).unwrap();
    assert_expr_struct_eq(&tc.pool, got_pr, pr3);
    let _ = prop;
}

#[test]
fn whnf_structure_eta_nested_aux_recursor_uses_ctor_indep_ind() {
    use crate::kernel::inductive::{InductiveMetadata, StructureEtaInfo};
    use crate::types::{ConstructorInfo, RecursorRule};

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let nv = arena.intern_name_str(NameId::ANONYMOUS, "v");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let lv = arena.intern_level(LevelNode::Param(nv));
    let sort_u = arena.intern_sort(lu);

    // Outer recursive inductive (`Outer`, `eligible = false`) whose auxiliary recursor
    // `Outer.rec_2` eliminates a nested 1-field Type structure `Wrap` (`eligible = true`),
    // matching Lean 4 `to_ctor_when_structure` (e.g. `ArgReorder._sizeOf_3_eq` / `Trie.rec_2`).
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let n_outer = arena.intern_name_str(NameId::ANONYMOUS, "Outer");
    let n_outer_rec2 = arena.intern_name_str(n_outer, "rec_2");
    let n_outer_rec3 = arena.intern_name_str(n_outer, "rec_3");
    let n_wrap = arena.intern_name_str(NameId::ANONYMOUS, "Wrap");
    let n_wrap_mk = arena.intern_name_str(n_wrap, "mk");
    let n_w_ax = arena.intern_name_str(NameId::ANONYMOUS, "w");
    let n_pwrap = arena.intern_name_str(NameId::ANONYMOUS, "PWrap");
    let n_pwrap_mk = arena.intern_name_str(n_pwrap, "mk");
    let n_pw_ax = arena.intern_name_str(NameId::ANONYMOUS, "pw");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let nat_c = arena.intern_const(n_nat, &[]);
    let wrap_c = arena.intern_const(n_wrap, &[]);
    let wrap_mk_c = arena.intern_const(n_wrap_mk, &[]);
    let pwrap_c = arena.intern_const(n_pwrap, &[]);
    let pwrap_mk_c = arena.intern_const(n_pwrap_mk, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);

    let w_mk_ty = arena.intern_forall(nx, nat_c, wrap_c, BinderInfo::Default);
    let w_motive_ty = arena.intern_forall(nx, wrap_c, sort_u, BinderInfo::Default);
    let w_mk_b0 = arena.intern_app(wrap_mk_c, b0);
    let w_m_mk = arena.intern_app(b1, w_mk_b0);
    let w_minor_ty = arena.intern_forall(nx, nat_c, w_m_mk, BinderInfo::Default);
    let w_m_b0 = arena.intern_app(b1, b0);
    let w_rec_t2 = arena.intern_forall(nx, wrap_c, w_m_b0, BinderInfo::Default);
    let w_rec_t1 = arena.intern_forall(nx, w_minor_ty, w_rec_t2, BinderInfo::Default);
    let w_rec_ty = arena.intern_forall(nx, w_motive_ty, w_rec_t1, BinderInfo::Default);
    let w_app = arena.intern_app(b1, b0);
    let w_rhs_n = arena.intern_lam(nx, nat_c, w_app, BinderInfo::Default);
    let w_rhs_min = arena.intern_lam(nx, w_minor_ty, w_rhs_n, BinderInfo::Default);
    let w_rhs = arena.intern_lam(nx, w_motive_ty, w_rhs_min, BinderInfo::Default);

    let pw_mk_ty = arena.intern_forall(nx, nat_c, pwrap_c, BinderInfo::Default);
    let pw_motive_ty = arena.intern_forall(nx, pwrap_c, sort_u, BinderInfo::Default);
    let pw_mk_b0 = arena.intern_app(pwrap_mk_c, b0);
    let pw_m_mk = arena.intern_app(b1, pw_mk_b0);
    let pw_minor_ty = arena.intern_forall(nx, nat_c, pw_m_mk, BinderInfo::Default);
    let pw_m_b0 = arena.intern_app(b1, b0);
    let pw_rec_t2 = arena.intern_forall(nx, pwrap_c, pw_m_b0, BinderInfo::Default);
    let pw_rec_t1 = arena.intern_forall(nx, pw_minor_ty, pw_rec_t2, BinderInfo::Default);
    let pw_rec_ty = arena.intern_forall(nx, pw_motive_ty, pw_rec_t1, BinderInfo::Default);
    let pw_rhs_n = arena.intern_lam(nx, nat_c, w_app, BinderInfo::Default);
    let pw_rhs_min = arena.intern_lam(nx, pw_minor_ty, pw_rhs_n, BinderInfo::Default);
    let pw_rhs = arena.intern_lam(nx, pw_motive_ty, pw_rhs_min, BinderInfo::Default);

    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: nat_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_outer,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_wrap,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_wrap_mk,
            level_params: Box::new([]),
            ty: w_mk_ty,
            indep_ind: n_wrap,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        // Note: `all = [n_outer]` (differs from `Wrap`) and `level_params = [u, v]` (2 != Wrap's 0).
        Decl::Recursor(RecursorInfo {
            name: n_outer_rec2,
            level_params: Box::new([nu, nv]),
            ty: w_rec_ty,
            all: Box::new([n_outer]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_wrap_mk,
                nfields: 1,
                rhs: w_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_w_ax,
            level_params: Box::new([]),
            ty: wrap_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_pwrap,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_pwrap_mk,
            level_params: Box::new([]),
            ty: pw_mk_ty,
            indep_ind: n_pwrap,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_outer_rec3,
            level_params: Box::new([nu, nv]),
            ty: pw_rec_ty,
            all: Box::new([n_outer]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_pwrap_mk,
                nfields: 1,
                rhs: pw_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_pw_ax,
            level_params: Box::new([]),
            ty: pwrap_c,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (mut env, mut tc) = setup_env(&arena);

    env.ind_metas.insert(
        n_outer,
        InductiveMetadata {
            name: n_outer,
            level_params: Box::new([]),
            all: Box::new([n_outer]),
            ctors: Box::new([]),
            num_params: 0,
            num_indices: 0,
            num_nested: 1,
            result_level: l1,
            is_rec: true,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_wrap,
        InductiveMetadata {
            name: n_wrap,
            level_params: Box::new([]),
            all: Box::new([n_wrap]),
            ctors: Box::new([n_wrap_mk]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: l1,
            is_rec: false,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: true,
                ctor_name: Some(n_wrap_mk),
                num_params: 0,
                num_fields: 1,
                is_unit_like: false,
            },
        },
    );
    env.ind_metas.insert(
        n_pwrap,
        InductiveMetadata {
            name: n_pwrap,
            level_params: Box::new([]),
            all: Box::new([n_pwrap]),
            ctors: Box::new([n_pwrap_mk]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: LevelId::ZERO,
            is_rec: false,
            is_reflexive: false,
            is_prop: true,
            can_elim_to_type: false,
            is_k: false,
            is_unsafe: false,
            structure_eta: StructureEtaInfo {
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );

    let f_c = tc.pool.mk_const(n_f, &[]);

    // Positive: `Outer.rec_2.{1, 1} motive f w` -> `f (Proj(Wrap, 0, w))`
    let rec2_c = tc.pool.mk_const(n_outer_rec2, &[l1, l1]);
    let w_motive = tc.pool.mk_lam(nx, wrap_c, nat_c, BinderInfo::Default);
    let w_ax = tc.pool.mk_const(n_w_ax, &[]);
    let r1 = tc.pool.mk_app(rec2_c, w_motive);
    let r2 = tc.pool.mk_app(r1, f_c);
    let r3 = tc.pool.mk_app(r2, w_ax);
    let proj_w = tc.pool.mk_proj(n_wrap, 0, w_ax);
    let expected_w = tc.pool.mk_app(f_c, proj_w);
    let got_r = whnf_core(&env, &mut tc, r3).unwrap();
    assert_expr_struct_eq(&tc.pool, got_r, expected_w);

    // Negative (Soundness): `Outer.rec_3.{1, 1} motive f pw` on `PWrap : Prop` MUST stay stuck!
    let rec3_c = tc.pool.mk_const(n_outer_rec3, &[l1, l1]);
    let pw_motive = tc.pool.mk_lam(nx, pwrap_c, nat_c, BinderInfo::Default);
    let pw_ax = tc.pool.mk_const(n_pw_ax, &[]);
    let p1 = tc.pool.mk_app(rec3_c, pw_motive);
    let p2 = tc.pool.mk_app(p1, f_c);
    let p3 = tc.pool.mk_app(p2, pw_ax);
    let got_p = whnf(&env, &mut tc, p3).unwrap();
    assert_expr_struct_eq(&tc.pool, got_p, p3);
    let _ = lv;
}

#[test]
fn whnf_p2a_is_already_whnf_fast_and_p3a_p4a_contracts() {
    use crate::types::ConstructorInfo;

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_sub = arena.intern_name_str(n_nat, "sub");
    let n_pow = arena.intern_name_str(n_nat, "pow");
    let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "Pair");
    let n_pair_mk = arena.intern_name_str(n_pair, "mk");
    let n_reg = arena.intern_name_str(NameId::ANONYMOUS, "regVal");
    let n_abb = arena.intern_name_str(NameId::ANONYMOUS, "abbVal");
    let n_reg_pair = arena.intern_name_str(NameId::ANONYMOUS, "regPair");
    let n_abb_pair = arena.intern_name_str(NameId::ANONYMOUS, "abbPair");
    let n_ax = arena.intern_name_str(NameId::ANONYMOUS, "ax");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let nat_c = arena.intern_const(n_nat, &[]);
    let pair_c = arena.intern_const(n_pair, &[]);
    let pair_mk_c = arena.intern_const(n_pair_mk, &[]);
    let lit7 = arena.intern_nat_u64(7);
    let lit9 = arena.intern_nat_u64(9);
    let pair_7 = arena.intern_app(pair_mk_c, lit7);
    let pair_7_9 = arena.intern_app(pair_7, lit9);
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let nat_to_pair = arena.intern_forall(nx, nat_c, pair_c, BinderInfo::Default);
    let pair_mk_ty = arena.intern_forall(nx, nat_c, nat_to_pair, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_succ,
            level_params: Box::new([]),
            ty: nat_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_sub,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_pow,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_ax,
            level_params: Box::new([]),
            ty: nat_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_pair,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_pair_mk,
            level_params: Box::new([]),
            ty: pair_mk_ty,
            indep_ind: n_pair,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_reg,
            level_params: Box::new([]),
            ty: nat_c,
            val: lit7,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_reg]),
        },
        Decl::Definition {
            name: n_abb,
            level_params: Box::new([]),
            ty: nat_c,
            val: lit9,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_abb]),
        },
        Decl::Definition {
            name: n_reg_pair,
            level_params: Box::new([]),
            ty: pair_c,
            val: pair_7_9,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_reg_pair]),
        },
        Decl::Definition {
            name: n_abb_pair,
            level_params: Box::new([]),
            ty: pair_c,
            val: pair_7_9,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_abb_pair]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let ax_c = tc.pool.mk_const(n_ax, &[]);
    let reg_c = tc.pool.mk_const(n_reg, &[]);
    let abb_c = tc.pool.mk_const(n_abb, &[]);
    let add_c = tc.pool.mk_const(n_add, &[]);
    let sub_c = tc.pool.mk_const(n_sub, &[]);
    let pow_c = tc.pool.mk_const(n_pow, &[]);
    let lit2 = tc.pool.mk_nat_u64(2);
    let lit3 = tc.pool.mk_nat_u64(3);
    let lit5 = tc.pool.mk_nat_u64(5);

    // 1. P2a `is_already_whnf_fast` checks
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Full, prop),
        Some(prop)
    );
    let mdata_prop = tc.pool.mk_mdata(prop);
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Full, mdata_prop),
        Some(prop)
    );
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Off, reg_c),
        Some(reg_c)
    );
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::AbbrevStrict, reg_c),
        Some(reg_c)
    );
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Full, reg_c),
        None
    );
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Off, abb_c),
        Some(abb_c)
    );
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::AbbrevStrict, abb_c),
        None
    );
    // MData on `fn` chain must NOT fast-path.
    let mdata_ax = tc.pool.mk_mdata(ax_c);
    let mdata_fn_app = tc.pool.mk_app(mdata_ax, lit2);
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Full, mdata_fn_app),
        None
    );
    // LetE and Proj must NEVER fast-path.
    let b0 = tc.pool.mk_bvar(0);
    let let_e = tc.pool.mk_let(nx, nat_c, lit2, b0, false);
    assert_eq!(is_already_whnf_fast(&env, &tc, DeltaMode::Off, let_e), None);
    let reg_pair_c = tc.pool.mk_const(n_reg_pair, &[]);
    let abb_pair_c = tc.pool.mk_const(n_abb_pair, &[]);
    let proj_reg = tc.pool.mk_proj(n_pair, 0, reg_pair_c);
    let proj_abb = tc.pool.mk_proj(n_pair, 1, abb_pair_c);
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Off, proj_reg),
        None
    );

    // Non-let FVar fast-paths; let FVar does NOT.
    let fv_local = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
    let fv_local_e = tc.pool.mk_fvar(fv_local);
    let fv_let = tc.local_ctx.push_let(nat_c, lit2, BinderInfo::Default);
    let fv_let_e = tc.pool.mk_fvar(fv_let);
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Off, fv_local_e),
        Some(fv_local_e)
    );
    assert_eq!(
        is_already_whnf_fast(&env, &tc, DeltaMode::Off, fv_let_e),
        None
    );

    // 2. P3a `NatBinOp` arg1-first operand order preservation (`sub`, `pow`)
    let add_2 = tc.pool.mk_app(add_c, lit2);
    let two_plus_three = tc.pool.mk_app(add_2, lit3);
    let sub_lhs = tc.pool.mk_app(sub_c, two_plus_three);
    let sub_expr = tc.pool.mk_app(sub_lhs, lit2);
    assert_eq!(whnf_core(&env, &mut tc, sub_expr).unwrap(), lit3);
    let lit1 = tc.pool.mk_nat_u64(1);
    let add_1 = tc.pool.mk_app(add_c, lit1);
    let one_plus_one = tc.pool.mk_app(add_1, lit1);
    let pow_lhs = tc.pool.mk_app(pow_c, one_plus_one);
    let pow_expr = tc.pool.mk_app(pow_lhs, lit3);
    let lit8 = tc.pool.mk_nat_u64(8);
    assert_eq!(whnf_core(&env, &mut tc, pow_expr).unwrap(), lit8);
    // `arg0` already `LitNat`
    let sub_5 = tc.pool.mk_app(sub_c, lit5);
    let sub_lit = tc.pool.mk_app(sub_5, lit2);
    assert_eq!(whnf_core(&env, &mut tc, sub_lit).unwrap(), lit3);

    // 3. P3a `NatBinOp` stuck FVar guard & `AbbrevStrict` in `whnf_core`
    let add_fv = tc.pool.mk_app(add_c, fv_local_e);
    let stuck_add = tc.pool.mk_app(add_fv, two_plus_three);
    assert_eq!(whnf_core(&env, &mut tc, stuck_add).unwrap(), stuck_add);
    let add_reg = tc.pool.mk_app(add_c, reg_c);
    let stuck_add_r = tc.pool.mk_app(add_reg, fv_local_e);
    assert_eq!(whnf_core(&env, &mut tc, stuck_add_r).unwrap(), stuck_add_r);
    let reg_plus_2 = tc.pool.mk_app(add_reg, lit2);
    assert_eq!(whnf_core(&env, &mut tc, reg_plus_2).unwrap(), reg_plus_2);
    let add_abb = tc.pool.mk_app(add_c, abb_c);
    let abb_plus_2 = tc.pool.mk_app(add_abb, lit2);
    let lit11 = tc.pool.mk_nat_u64(11);
    assert_eq!(whnf_core(&env, &mut tc, abb_plus_2).unwrap(), lit11);

    // 4. P4a `cheap_proj`: `whnf_core` keeps `Off` and `whnf_abbrev` keeps `AbbrevStrict` on `Proj`
    assert_eq!(whnf_core(&env, &mut tc, proj_reg).unwrap(), proj_reg);
    assert_eq!(whnf_abbrev(&env, &mut tc, proj_reg).unwrap(), proj_reg);
    assert_eq!(whnf_abbrev(&env, &mut tc, proj_abb).unwrap(), lit9);
    assert_eq!(whnf(&env, &mut tc, proj_reg).unwrap(), lit7);

    // 5. P3a `whnf_cache` probe inside `eval_to_val` (Full only, isolated from Off/AbbrevStrict)
    let lit42 = tc.pool.mk_nat_u64(42);
    tc.scratch.whnf_cache.insert(ax_c.0, lit42.0);
    let add_ax = tc.pool.mk_app(add_c, ax_c);
    let ax_plus_1 = tc.pool.mk_app(add_ax, lit1);
    assert_eq!(whnf_core(&env, &mut tc, ax_plus_1).unwrap(), ax_plus_1);
    assert_eq!(whnf_abbrev(&env, &mut tc, ax_plus_1).unwrap(), ax_plus_1);
    let lit43 = tc.pool.mk_nat_u64(43);
    assert_eq!(whnf(&env, &mut tc, ax_plus_1).unwrap(), lit43);
}

#[test]
fn whnf_core_reduces_nat_add_ofnat_regular_inst() {
    use crate::types::ConstructorInfo;

    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_ofnat_cls = arena.intern_name_str(NameId::ANONYMOUS, "OfNat");
    let n_ofnat_mk = arena.intern_name_str(n_ofnat_cls, "mk");
    let n_ofnat_fn = arena.intern_name_str(n_ofnat_cls, "ofNat");
    let n_inst_nat = arena.intern_name_str(NameId::ANONYMOUS, "instOfNatNat");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let nat_c = arena.intern_const(n_nat, &[]);
    let ofnat_cls_c = arena.intern_const(n_ofnat_cls, &[]);
    let ofnat_mk_c = arena.intern_const(n_ofnat_mk, &[]);
    let b0 = arena.intern_bvar(0);

    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let ofnat_app_nat = arena.intern_app(ofnat_cls_c, nat_c);
    let ofnat_app_nat_n = arena.intern_app(ofnat_app_nat, b0);
    let inst_ty = arena.intern_forall(nx, nat_c, ofnat_app_nat_n, BinderInfo::Default);
    let ofnat_mk_app_b0 = arena.intern_app(ofnat_mk_c, b0);
    let inst_val = arena.intern_lam(nx, nat_c, ofnat_mk_app_b0, BinderInfo::Default);

    // `OfNat.ofNat : (α : Type) -> (n : Nat) -> OfNat α n -> α := fun α n inst => Proj(OfNat, 0, inst)`
    let ofnat_proj = arena.intern_proj(n_ofnat_cls, 0, b0);
    let ofnat_lam_inst = arena.intern_lam(nx, sort1, ofnat_proj, BinderInfo::Default);
    let ofnat_lam_n = arena.intern_lam(nx, nat_c, ofnat_lam_inst, BinderInfo::Default);
    let ofnat_val = arena.intern_lam(nx, sort1, ofnat_lam_n, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_succ,
            level_params: Box::new([]),
            ty: nat_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_ofnat_cls,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_ofnat_mk,
            level_params: Box::new([]),
            ty: sort1,
            indep_ind: n_ofnat_cls,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_ofnat_fn,
            level_params: Box::new([]),
            ty: sort1,
            val: ofnat_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_ofnat_fn]),
        },
        Decl::Definition {
            name: n_inst_nat,
            level_params: Box::new([]),
            ty: inst_ty,
            val: inst_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_inst_nat]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let nat_e = tc.pool.mk_const(n_nat, &[]);
    let add_e = tc.pool.mk_const(n_add, &[]);
    let ofnat_e = tc.pool.mk_const(n_ofnat_fn, &[]);
    let inst_e = tc.pool.mk_const(n_inst_nat, &[]);
    let lit_a = tc.pool.mk_nat_u64(17);
    let lit_b = tc.pool.mk_nat_u64(25);
    let lit_sum = tc.pool.mk_nat_u64(42);

    let inst_a = tc.pool.mk_app(inst_e, lit_a);
    let ofnat_a1 = tc.pool.mk_app(ofnat_e, nat_e);
    let ofnat_a2 = tc.pool.mk_app(ofnat_a1, lit_a);
    let ofnat_a = tc.pool.mk_app(ofnat_a2, inst_a);

    let inst_b = tc.pool.mk_app(inst_e, lit_b);
    let ofnat_b1 = tc.pool.mk_app(ofnat_e, nat_e);
    let ofnat_b2 = tc.pool.mk_app(ofnat_b1, lit_b);
    let ofnat_b = tc.pool.mk_app(ofnat_b2, inst_b);

    let add_a = tc.pool.mk_app(add_e, ofnat_a);
    let add_ab = tc.pool.mk_app(add_a, ofnat_b);

    // `whnf_core` MUST reduce `Nat.add (OfNat.ofNat Nat 17 (instOfNatNat 17)) (OfNat.ofNat Nat 25 (instOfNatNat 25))` to `42`.
    assert_eq!(whnf_core(&env, &mut tc, add_ab).unwrap(), lit_sum);

    // `whnf_abbrev` MUST NOT unfold `Regular(1)` `instOfNatNat` inside `Proj(OfNat, 0, ...)`.
    let proj_inst_a = tc.pool.mk_proj(n_ofnat_cls, 0, inst_a);
    assert_eq!(whnf_abbrev(&env, &mut tc, ofnat_a).unwrap(), proj_inst_a);
}

#[test]
fn whnf_proj_one_step_extracts_without_unfolding_field() {
    use crate::types::ConstructorInfo;

    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_nat_add = arena.intern_name_str(n_nat, "add");
    let n_add_cls = arena.intern_name_str(NameId::ANONYMOUS, "Add");
    let n_add_mk = arena.intern_name_str(n_add_cls, "mk");
    let n_inst_add_nat = arena.intern_name_str(NameId::ANONYMOUS, "instAddNat");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let nat_c = arena.intern_const(n_nat, &[]);
    let nat_add_c = arena.intern_const(n_nat_add, &[]);
    let add_cls_c = arena.intern_const(n_add_cls, &[]);
    let add_mk_c = arena.intern_const(n_add_mk, &[]);
    let b0 = arena.intern_bvar(0);

    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let nat_add_body = arena.intern_lam(nx, nat_c, b0, BinderInfo::Default);
    let nat_add_val = arena.intern_lam(nx, nat_c, nat_add_body, BinderInfo::Default);
    let add_mk_nat_add = arena.intern_app(add_mk_c, nat_add_c);
    let add_cls_nat = arena.intern_app(add_cls_c, nat_c);

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Definition {
            name: n_nat_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            val: nat_add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_nat_add]),
        },
        Decl::Axiom {
            name: n_add_cls,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_add_mk,
            level_params: Box::new([]),
            ty: sort1,
            indep_ind: n_add_cls,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_inst_add_nat,
            level_params: Box::new([]),
            ty: add_cls_nat,
            val: add_mk_nat_add,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_inst_add_nat]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let inst_e = tc.pool.mk_const(n_inst_add_nat, &[]);
    let nat_add_e = tc.pool.mk_const(n_nat_add, &[]);
    let proj_add = tc.pool.mk_proj(n_add_cls, 0, inst_e);

    // `whnf_core` leaves `Proj(Add, 0, instAddNat)` unreduced.
    assert_eq!(whnf_core(&env, &mut tc, proj_add).unwrap(), proj_add);

    // `whnf_proj_one_step` reduces `instAddNat` and returns `Nat.add` WITHOUT unfolding `Nat.add`.
    assert_eq!(
        whnf_proj_one_step(&env, &mut tc, proj_add).unwrap(),
        nat_add_e
    );
}

#[test]
fn nbe_val_is_copy_and_compact() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<NbeVal>();
    assert_copy::<NbeEnvFrame>();
    assert_copy::<NbeSpine>();
    assert_copy::<WhnfFrame>();
    assert_copy::<RbTask>();
    assert!(
        std::mem::size_of::<NbeVal>() <= 40,
        "NbeVal grew to {} bytes",
        std::mem::size_of::<NbeVal>()
    );
    assert_eq!(std::mem::size_of::<NbeEnvFrame>(), 12);
    assert_eq!(std::mem::size_of::<NbeSpine>(), 8);

    // Verify `big_nats` O(1) rollback in `eval_and_readback_with_rollback` and BigUint arithmetic!
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let nat_c = arena.intern_const(n_nat, &[]);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_add,
                level_params: Box::new([]),
                ty: nat2_to_nat,
                is_unsafe: false,
            },
        ],
    );
    let (env, mut tc) = setup_env(&arena);
    let big_in = BigUint::from(u64::MAX) + 5u64;
    let big_expr = tc.pool.mk_nat_big(&big_in);
    let one = tc.pool.mk_nat_u64(1);
    let add_c = tc.pool.mk_const(n_add, &[]);
    let add_lhs = tc.pool.mk_app(add_c, big_expr);
    let sum_expr = tc.pool.mk_app(add_lhs, one);
    let before_len = tc.scratch.big_nats.len();
    let res = whnf_core(&env, &mut tc, sum_expr).unwrap();
    assert_eq!(tc.scratch.big_nats.len(), before_len);
    let expected = BigUint::from(u64::MAX) + 6u64;
    assert_eq!(tc.pool.get_bignat(res), Some(&expected));

    // Force the right operand first. Its value must keep the large
    // magnitude alive while evaluation of the left operand triggers GC.
    let add_one = tc.pool.mk_app(add_c, one);
    let mut chain = one;
    for _ in 0..20_000 {
        chain = tc.pool.mk_app(add_one, chain);
    }
    let left = tc.pool.mk_app(add_c, chain);
    let right = tc.pool.mk_mdata(big_expr);
    let delayed = tc.pool.mk_app(left, right);
    gc::take_samples();
    let res = whnf(&env, &mut tc, delayed).unwrap();
    assert!(!gc::take_samples().is_empty());
    assert_eq!(tc.pool.get_bignat(res), Some(&(big_in + 20_001u64)));
    assert_eq!(tc.scratch.big_nats.len(), before_len);
}

#[test]
fn whnf_k_like_skips_huge_major_unfold_and_preserves_soundness() {
    use crate::types::{ConstructorInfo, RecursorRule};

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let nv = arena.intern_name_str(NameId::ANONYMOUS, "v");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let lv = arena.intern_level(LevelNode::Param(nv));
    let sort_u = arena.intern_sort(lu);
    let sort_v = arena.intern_sort(lv);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_nat_rec = arena.intern_name_str(n_nat, "rec");
    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_true = arena.intern_name_str(n_bool, "true");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
    let n_eq_refl = arena.intern_name_str(n_eq, "refl");
    let n_eq_rec = arena.intern_name_str(n_eq, "rec");
    let n_dec = arena.intern_name_str(NameId::ANONYMOUS, "Decidable");
    let n_dec_intro = arena.intern_name_str(n_dec, "intro");
    let n_wrap = arena.intern_name_str(NameId::ANONYMOUS, "WrapEq");
    let n_wrap_mk = arena.intern_name_str(n_wrap, "mk");
    let n_wrap_rec = arena.intern_name_str(n_wrap, "rec");
    let n_huge_eq = arena.intern_name_str(NameId::ANONYMOUS, "hugeEqProof");
    let n_ax_bad_idx = arena.intern_name_str(NameId::ANONYMOUS, "axEq12");
    let n_ax_good_11 = arena.intern_name_str(NameId::ANONYMOUS, "axEq11");
    let n_ax_wrap = arena.intern_name_str(NameId::ANONYMOUS, "axWrap1");

    let nat_c = arena.intern_const(n_nat, &[]);
    let bool_c = arena.intern_const(n_bool, &[]);
    let eq_v = arena.intern_const(n_eq, &[lv]);
    let eq_1 = arena.intern_const(n_eq, &[l1]);
    let refl_v = arena.intern_const(n_eq_refl, &[lv]);
    let refl_1 = arena.intern_const(n_eq_refl, &[l1]);
    let dec_c = arena.intern_const(n_dec, &[]);
    let wrap_c = arena.intern_const(n_wrap, &[]);
    let wrap_mk_c = arena.intern_const(n_wrap_mk, &[]);

    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let b4 = arena.intern_bvar(4);

    // `Nat.rec.{u}`
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_zero_c = arena.intern_const(n_zero, &[]);
    let nat_succ_c = arena.intern_const(n_succ, &[]);
    let nat_mot_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
    let nat_m0_ty = arena.intern_app(b0, nat_zero_c);
    let nat_succ_b0 = arena.intern_app(nat_succ_c, b0);
    let nat_m_succ = arena.intern_app(b3, nat_succ_b0);
    let nat_m_b1 = arena.intern_app(b2, b1);
    let nat_ms_inner = arena.intern_forall(nx, nat_m_b1, nat_m_succ, BinderInfo::Default);
    let nat_ms_ty = arena.intern_forall(nx, nat_c, nat_ms_inner, BinderInfo::Default);
    let nat_res = arena.intern_app(b3, b0);
    let nat_rec_t3 = arena.intern_forall(nx, nat_c, nat_res, BinderInfo::Default);
    let nat_rec_t2 = arena.intern_forall(nx, nat_ms_ty, nat_rec_t3, BinderInfo::Default);
    let nat_rec_t1 = arena.intern_forall(nx, nat_m0_ty, nat_rec_t2, BinderInfo::Default);
    let nat_rec_ty = arena.intern_forall(nx, nat_mot_ty, nat_rec_t1, BinderInfo::Default);
    let nat_z_inner = arena.intern_lam(nx, nat_ms_ty, b1, BinderInfo::Default);
    let nat_z_mid = arena.intern_lam(nx, nat_m0_ty, nat_z_inner, BinderInfo::Default);
    let nat_z_rhs = arena.intern_lam(nx, nat_mot_ty, nat_z_mid, BinderInfo::Default);

    let nr_u = arena.intern_const(n_nat_rec, &[lu]);
    let nr_1 = arena.intern_app(nr_u, b3);
    let nr_2 = arena.intern_app(nr_1, b2);
    let nr_3 = arena.intern_app(nr_2, b1);
    let nr_4 = arena.intern_app(nr_3, b0);
    let ms_n = arena.intern_app(b1, b0);
    let ms_n_rec = arena.intern_app(ms_n, nr_4);
    let nat_s_0 = arena.intern_lam(nx, nat_c, ms_n_rec, BinderInfo::Default);
    let nat_s_1 = arena.intern_lam(nx, nat_ms_ty, nat_s_0, BinderInfo::Default);
    let nat_s_2 = arena.intern_lam(nx, nat_m0_ty, nat_s_1, BinderInfo::Default);
    let nat_s_rhs = arena.intern_lam(nx, nat_mot_ty, nat_s_2, BinderInfo::Default);

    // `Eq.{v} : (α : Sort v) -> α -> α -> Prop`
    let eq_t2 = arena.intern_forall(nx, b1, prop, BinderInfo::Default);
    let eq_t1 = arena.intern_forall(nx, b0, eq_t2, BinderInfo::Default);
    let eq_ty = arena.intern_forall(nx, sort_v, eq_t1, BinderInfo::Default);
    // `Eq.refl.{v} : (α : Sort v) -> (a : α) -> Eq.{v} α a a`
    let refl_body = {
        let e1 = arena.intern_app(eq_v, b1);
        let e2 = arena.intern_app(e1, b0);
        arena.intern_app(e2, b0)
    };
    let refl_ty_inner = arena.intern_forall(nx, b0, refl_body, BinderInfo::Default);
    let refl_ty = arena.intern_forall(nx, sort_v, refl_ty_inner, BinderInfo::Default);
    let mk_eq_app = |a: &mut GlobalArena, eq_c: ExprId, ty: ExprId, x: ExprId, y: ExprId| {
        let t1 = a.intern_app(eq_c, ty);
        let t2 = a.intern_app(t1, x);
        a.intern_app(t2, y)
    };
    let eq_mot_eq = mk_eq_app(&mut arena, eq_v, b2, b1, b0);
    let eq_mot_inner = arena.intern_forall(nx, eq_mot_eq, sort_u, BinderInfo::Default);
    let eq_mot_ty = arena.intern_forall(nx, b1, eq_mot_inner, BinderInfo::Default);
    let refl_a = {
        let r1 = arena.intern_app(refl_v, b2);
        arena.intern_app(r1, b1)
    };
    let eq_min_ty = {
        let m1 = arena.intern_app(b0, b1);
        arena.intern_app(m1, refl_a)
    };
    let eq_h_ty = mk_eq_app(&mut arena, eq_v, b4, b3, b0);
    let eq_res_ty = {
        let m1 = arena.intern_app(b3, b1);
        arena.intern_app(m1, b0)
    };
    let eq_r5 = arena.intern_forall(nx, eq_h_ty, eq_res_ty, BinderInfo::Default);
    let eq_r4 = arena.intern_forall(nx, b3, eq_r5, BinderInfo::Default);
    let eq_r3 = arena.intern_forall(nx, eq_min_ty, eq_r4, BinderInfo::Default);
    let eq_r2 = arena.intern_forall(nx, eq_mot_ty, eq_r3, BinderInfo::Default);
    let eq_r1 = arena.intern_forall(nx, b0, eq_r2, BinderInfo::Default);
    let eq_rec_ty = arena.intern_forall(nx, sort_v, eq_r1, BinderInfo::Default);
    let eq_rhs3 = arena.intern_lam(nx, eq_min_ty, b0, BinderInfo::Default);
    let eq_rhs2 = arena.intern_lam(nx, eq_mot_ty, eq_rhs3, BinderInfo::Default);
    let eq_rhs1 = arena.intern_lam(nx, b0, eq_rhs2, BinderInfo::Default);
    let eq_rhs = arena.intern_lam(nx, sort_v, eq_rhs1, BinderInfo::Default);

    // `Decidable (p : Prop)` with `Decidable.intro (p : Prop) (decide : Bool) (reflects : p) : Decidable p`
    let dec_ty = arena.intern_forall(nx, prop, sort1, BinderInfo::Default);
    let dec_p = arena.intern_app(dec_c, b2);
    let dec_i2 = arena.intern_forall(nx, b1, dec_p, BinderInfo::Default);
    let dec_i1 = arena.intern_forall(nx, bool_c, dec_i2, BinderInfo::Default);
    let dec_intro_ty = arena.intern_forall(nx, prop, dec_i1, BinderInfo::Default);

    // Non-`k` single-ctor `Prop` with 1 `Prop` field: `WrapEq (n : Nat) : Prop` | `mk (h : Eq Nat n n)`
    let wrap_ty = arena.intern_forall(nx, nat_c, prop, BinderInfo::Default);
    let eq_nat_b0_b0 = mk_eq_app(&mut arena, eq_1, nat_c, b0, b0);
    let wrap_b1 = arena.intern_app(wrap_c, b1);
    let wrap_mk_in = arena.intern_forall(nx, eq_nat_b0_b0, wrap_b1, BinderInfo::Default);
    let wrap_mk_ty = arena.intern_forall(nx, nat_c, wrap_mk_in, BinderInfo::Default);
    let wrap_b0 = arena.intern_app(wrap_c, b0);
    let wrap_mot_n = arena.intern_forall(nx, wrap_b0, sort_u, BinderInfo::Default);
    let wrap_mk_n_h = {
        let w1 = arena.intern_app(wrap_mk_c, b2);
        arena.intern_app(w1, b0)
    };
    let wrap_m_mk = arena.intern_app(b1, wrap_mk_n_h);
    let eq_nat_b1_b1 = mk_eq_app(&mut arena, eq_1, nat_c, b1, b1);
    let wrap_min_ty = arena.intern_forall(nx, eq_nat_b1_b1, wrap_m_mk, BinderInfo::Default);
    let wrap_b2 = arena.intern_app(wrap_c, b2);
    let wrap_m_b0 = arena.intern_app(b2, b0);
    let wrap_r3 = arena.intern_forall(nx, wrap_b2, wrap_m_b0, BinderInfo::Default);
    let wrap_r2 = arena.intern_forall(nx, wrap_min_ty, wrap_r3, BinderInfo::Default);
    let wrap_r1 = arena.intern_forall(nx, wrap_mot_n, wrap_r2, BinderInfo::Default);
    let wrap_rec_ty = arena.intern_forall(nx, nat_c, wrap_r1, BinderInfo::Default);
    let eq_nat_b2_b2 = mk_eq_app(&mut arena, eq_1, nat_c, b2, b2);
    let wrap_b1_b0 = arena.intern_app(b1, b0);
    let wrap_rhs3 = arena.intern_lam(nx, eq_nat_b2_b2, wrap_b1_b0, BinderInfo::Default);
    let wrap_rhs2 = arena.intern_lam(nx, wrap_min_ty, wrap_rhs3, BinderInfo::Default);
    let wrap_rhs1 = arena.intern_lam(nx, wrap_mot_n, wrap_rhs2, BinderInfo::Default);
    let wrap_rhs = arena.intern_lam(nx, nat_c, wrap_rhs1, BinderInfo::Default);

    // `hugeEqProof : (n : Nat) -> Eq.{1} Nat n n`
    let huge_ty = arena.intern_forall(nx, nat_c, eq_nat_b0_b0, BinderInfo::Default);
    let huge_mot = arena.intern_lam(nx, nat_c, eq_nat_b0_b0, BinderInfo::Default);
    let refl_zero = {
        let r1 = arena.intern_app(refl_1, nat_c);
        arena.intern_app(r1, nat_zero_c)
    };
    let huge_step = {
        let succ_k = arena.intern_app(nat_succ_c, b1);
        let eq_succ = mk_eq_app(&mut arena, eq_1, nat_c, succ_k, succ_k);
        let wrap_b1_arg = arena.intern_app(wrap_c, b1);
        let w_mot = arena.intern_lam(nx, wrap_b1_arg, eq_succ, BinderInfo::Default);
        let refl_succ = {
            let r1 = arena.intern_app(refl_1, nat_c);
            arena.intern_app(r1, succ_k)
        };
        let w_min = arena.intern_lam(nx, eq_nat_b2_b2, refl_succ, BinderInfo::Default);
        let w_maj = {
            let w1 = arena.intern_app(wrap_mk_c, b1);
            arena.intern_app(w1, b0)
        };
        let w_rec_0 = arena.intern_const(n_wrap_rec, &[LevelId::ZERO]);
        let t1 = arena.intern_app(w_rec_0, b1);
        let t2 = arena.intern_app(t1, w_mot);
        let t3 = arena.intern_app(t2, w_min);
        let t4 = arena.intern_app(t3, w_maj);
        let step_inner = arena.intern_lam(nx, eq_nat_b0_b0, t4, BinderInfo::Default);
        arena.intern_lam(nx, nat_c, step_inner, BinderInfo::Default)
    };
    let huge_val = {
        let nr_0 = arena.intern_const(n_nat_rec, &[LevelId::ZERO]);
        let t1 = arena.intern_app(nr_0, huge_mot);
        let t2 = arena.intern_app(t1, refl_zero);
        let t3 = arena.intern_app(t2, huge_step);
        let t4 = arena.intern_app(t3, b0);
        arena.intern_lam(nx, nat_c, t4, BinderInfo::Default)
    };

    let lit1 = arena.intern_nat_u64(1);
    let lit2 = arena.intern_nat_u64(2);
    let ax_bad_idx_ty = mk_eq_app(&mut arena, eq_1, nat_c, lit1, lit2);
    let ax_good_11_ty = mk_eq_app(&mut arena, eq_1, nat_c, lit1, lit1);
    let ax_wrap_ty = arena.intern_app(wrap_c, lit1);

    // `hugeBadEqProof : (n : Nat) -> Eq Nat 1 2` whose body runs a 10^9-step `Nat.rec`
    // returning `axBadIdx`. A mismatched-index `Eq.rec` MUST stay stuck in O(1) via
    // `KLikeResult::DefiniteStuck` without unfolding `hugeBadEqProof`.
    let n_huge_bad_eq = arena.intern_name_str(NameId::ANONYMOUS, "hugeBadEqProof");
    let ax_bad_idx_c = arena.intern_const(n_ax_bad_idx, &[]);
    let huge_bad_ty = arena.intern_forall(nx, nat_c, ax_bad_idx_ty, BinderInfo::Default);
    let huge_bad_val = {
        let nr_0 = arena.intern_const(n_nat_rec, &[LevelId::ZERO]);
        let mot = arena.intern_lam(nx, nat_c, ax_bad_idx_ty, BinderInfo::Default);
        let step_inner = arena.intern_lam(nx, ax_bad_idx_ty, b0, BinderInfo::Default);
        let step = arena.intern_lam(nx, nat_c, step_inner, BinderInfo::Default);
        let t1 = arena.intern_app(nr_0, mot);
        let t2 = arena.intern_app(t1, ax_bad_idx_c);
        let t3 = arena.intern_app(t2, step);
        let t4 = arena.intern_app(t3, b0);
        arena.intern_lam(nx, nat_c, t4, BinderInfo::Default)
    };

    let decls = vec![
        Decl::Inductive(crate::types::InductiveInfo {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            indep_ind: n_nat,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(ConstructorInfo {
            name: n_succ,
            level_params: Box::new([]),
            ty: nat_to_nat,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_nat_rec,
            level_params: Box::new([nu]),
            ty: nat_rec_ty,
            all: Box::new([n_nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: n_zero,
                    nfields: 0,
                    rhs: nat_z_rhs,
                },
                RecursorRule {
                    ctor: n_succ,
                    nfields: 1,
                    rhs: nat_s_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_bool,
            level_params: Box::new([]),
            ty: sort1,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_true,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_false,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_eq,
            level_params: Box::new([nv]),
            ty: eq_ty,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_eq_refl,
            level_params: Box::new([nv]),
            ty: refl_ty,
            indep_ind: n_eq,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_eq_rec,
            level_params: Box::new([nu, nv]),
            ty: eq_rec_ty,
            all: Box::new([n_eq]),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_eq_refl,
                nfields: 0,
                rhs: eq_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_dec,
            level_params: Box::new([]),
            ty: dec_ty,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_dec_intro,
            level_params: Box::new([]),
            ty: dec_intro_ty,
            indep_ind: n_dec,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_wrap,
            level_params: Box::new([]),
            ty: wrap_ty,
            is_unsafe: false,
        },
        Decl::Constructor(ConstructorInfo {
            name: n_wrap_mk,
            level_params: Box::new([]),
            ty: wrap_mk_ty,
            indep_ind: n_wrap,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_wrap_rec,
            level_params: Box::new([nu]),
            ty: wrap_rec_ty,
            all: Box::new([n_wrap]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_wrap_mk,
                nfields: 1,
                rhs: wrap_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Theorem {
            name: n_huge_eq,
            level_params: Box::new([]),
            ty: huge_ty,
            val: huge_val,
            all: Box::new([n_huge_eq]),
        },
        Decl::Axiom {
            name: n_ax_bad_idx,
            level_params: Box::new([]),
            ty: ax_bad_idx_ty,
            is_unsafe: false,
        },
        Decl::Theorem {
            name: n_huge_bad_eq,
            level_params: Box::new([]),
            ty: huge_bad_ty,
            val: huge_bad_val,
            all: Box::new([n_huge_bad_eq]),
        },
        Decl::Axiom {
            name: n_ax_good_11,
            level_params: Box::new([]),
            ty: ax_good_11_ty,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_ax_wrap,
            level_params: Box::new([]),
            ty: ax_wrap_ty,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let big_n = tc.pool.mk_nat_u64(1_000_000_000);
    let lit1_e = tc.pool.mk_nat_u64(1);
    let lit2_e = tc.pool.mk_nat_u64(2);
    let nat_e = tc.pool.mk_const(n_nat, &[]);
    let bool_e = tc.pool.mk_const(n_bool, &[]);
    let true_e = tc.pool.mk_const(n_true, &[]);
    let eq_1_e = tc.pool.mk_const(n_eq, &[l1]);
    let refl_1_e = tc.pool.mk_const(n_eq_refl, &[l1]);
    let eq_rec_1_1 = tc.pool.mk_const(n_eq_rec, &[l1, l1]);
    let huge_c = tc.pool.mk_const(n_huge_eq, &[]);
    let huge_n = tc.pool.mk_app(huge_c, big_n);
    let dec_e = tc.pool.mk_const(n_dec, &[]);
    let dec_intro_e = tc.pool.mk_const(n_dec_intro, &[]);

    let mk_eq_e = |pool: &mut ExprPool<'_>, a: ExprId, b: ExprId| {
        let t1 = pool.mk_app(eq_1_e, nat_e);
        let t2 = pool.mk_app(t1, a);
        pool.mk_app(t2, b)
    };
    let mk_eq_rec_e =
        |pool: &mut ExprPool<'_>, a: ExprId, mot: ExprId, min: ExprId, b: ExprId, h: ExprId| {
            let t1 = pool.mk_app(eq_rec_1_1, nat_e);
            let t2 = pool.mk_app(t1, a);
            let t3 = pool.mk_app(t2, mot);
            let t4 = pool.mk_app(t3, min);
            let t5 = pool.mk_app(t4, b);
            pool.mk_app(t5, h)
        };

    // 1. Positive: `Eq.rec Nat 1_000_000_000 mot true 1_000_000_000 (hugeEqProof 1_000_000_000)`
    // reduces in O(1) without unfolding `hugeEqProof` in both `whnf` and `whnf_core`!
    let b0_e = tc.pool.mk_bvar(0);
    let eq_big_b0 = mk_eq_e(&mut tc.pool, big_n, b0_e);
    let mot_bool_in = tc.pool.mk_lam(nx, eq_big_b0, bool_e, BinderInfo::Default);
    let mot_bool = tc.pool.mk_lam(nx, nat_e, mot_bool_in, BinderInfo::Default);
    let rec_huge = mk_eq_rec_e(&mut tc.pool, big_n, mot_bool, true_e, big_n, huge_n);
    assert_eq!(whnf(&env, &mut tc, rec_huge).unwrap(), true_e);
    assert_eq!(whnf_core(&env, &mut tc, rec_huge).unwrap(), true_e);
    assert!(defeq::is_def_eq(&env, &mut tc, rec_huge, true_e).unwrap());

    // 2. Positive: `Decidable.decide` projection over `Eq.rec` with `hugeEqProof` reduces to `true`!
    let eq_nn = mk_eq_e(&mut tc.pool, big_n, big_n);
    let dec_eq_nn = tc.pool.mk_app(dec_e, eq_nn);
    let dec_witness = {
        let t1 = tc.pool.mk_app(dec_intro_e, eq_nn);
        let t2 = tc.pool.mk_app(t1, true_e);
        tc.pool.mk_app(t2, huge_n)
    };
    let mot_dec_in = tc
        .pool
        .mk_lam(nx, eq_big_b0, dec_eq_nn, BinderInfo::Default);
    let mot_dec = tc.pool.mk_lam(nx, nat_e, mot_dec_in, BinderInfo::Default);
    let rec_dec = mk_eq_rec_e(&mut tc.pool, big_n, mot_dec, dec_witness, big_n, huge_n);
    let proj_dec = tc.pool.mk_proj(n_dec, 0, rec_dec);
    assert_eq!(whnf(&env, &mut tc, proj_dec).unwrap(), true_e);

    // 3. Positive: manifest `Eq.refl` constructor major reduces cleanly via Case A fast path.
    let refl_big = {
        let t1 = tc.pool.mk_app(refl_1_e, nat_e);
        tc.pool.mk_app(t1, big_n)
    };
    let rec_refl = mk_eq_rec_e(&mut tc.pool, big_n, mot_bool, true_e, big_n, refl_big);
    assert_eq!(whnf(&env, &mut tc, rec_refl).unwrap(), true_e);

    // 4. `AbbrevStrict` (`whnf_abbrev`) must NOT invoke `try_k_like_reduction` or unfold `hugeEqProof`.
    assert_eq!(whnf_abbrev(&env, &mut tc, rec_huge).unwrap(), rec_huge);

    // 5. Negative soundness: index mismatch (`1 != 2`) must stay stuck!
    let eq_1_b0 = mk_eq_e(&mut tc.pool, lit1_e, b0_e);
    let mot_1_bool_in = tc.pool.mk_lam(nx, eq_1_b0, bool_e, BinderInfo::Default);
    let mot_1_bool = tc
        .pool
        .mk_lam(nx, nat_e, mot_1_bool_in, BinderInfo::Default);
    let ax_bad = tc.pool.mk_const(n_ax_bad_idx, &[]);
    let rec_bad_idx = mk_eq_rec_e(&mut tc.pool, lit1_e, mot_1_bool, true_e, lit2_e, ax_bad);
    assert_eq!(whnf(&env, &mut tc, rec_bad_idx).unwrap(), rec_bad_idx);
    assert!(!defeq::is_def_eq(&env, &mut tc, rec_bad_idx, true_e).unwrap());

    // 6. Negative soundness: param mismatch (`2 != 1`) must stay stuck!
    let eq_2_b0 = mk_eq_e(&mut tc.pool, lit2_e, b0_e);
    let mot_2_bool_in = tc.pool.mk_lam(nx, eq_2_b0, bool_e, BinderInfo::Default);
    let mot_2_bool = tc
        .pool
        .mk_lam(nx, nat_e, mot_2_bool_in, BinderInfo::Default);
    let ax_good = tc.pool.mk_const(n_ax_good_11, &[]);
    let rec_bad_param = mk_eq_rec_e(&mut tc.pool, lit2_e, mot_2_bool, true_e, lit1_e, ax_good);
    assert_eq!(whnf(&env, &mut tc, rec_bad_param).unwrap(), rec_bad_param);

    // 7. Negative soundness: ill-typed major (`Nat` instead of `Eq`, and ill-typed `App`) rejected!
    let rec_wrong_ty = mk_eq_rec_e(&mut tc.pool, lit1_e, mot_1_bool, true_e, lit1_e, lit1_e);
    assert_eq!(whnf(&env, &mut tc, rec_wrong_ty).unwrap(), rec_wrong_ty);
    let refl_nat_1 = {
        let t1 = tc.pool.mk_app(refl_1_e, nat_e);
        tc.pool.mk_app(t1, lit1_e)
    };
    let bad_lam = tc.pool.mk_lam(nx, bool_e, refl_nat_1, BinderInfo::Default);
    let ill_typed_app = tc.pool.mk_app(bad_lam, lit1_e);
    let rec_ill_app = mk_eq_rec_e(
        &mut tc.pool,
        lit1_e,
        mot_1_bool,
        true_e,
        lit1_e,
        ill_typed_app,
    );
    assert!(whnf(&env, &mut tc, rec_ill_app).is_err());

    // 8. Negative soundness: non-`k` (`rec.k = false`) `WrapEq.rec` must NOT K-reduce an Axiom!
    let wrap_rec_1 = tc.pool.mk_const(n_wrap_rec, &[l1]);
    let wrap_c_e = tc.pool.mk_const(n_wrap, &[]);
    let wrap_1 = tc.pool.mk_app(wrap_c_e, lit1_e);
    let wrap_mot = tc.pool.mk_lam(nx, wrap_1, bool_e, BinderInfo::Default);
    let eq_1_1 = mk_eq_e(&mut tc.pool, lit1_e, lit1_e);
    let wrap_min = tc.pool.mk_lam(nx, eq_1_1, true_e, BinderInfo::Default);
    let ax_wrap_e = tc.pool.mk_const(n_ax_wrap, &[]);
    let wr = {
        let t1 = tc.pool.mk_app(wrap_rec_1, lit1_e);
        let t2 = tc.pool.mk_app(t1, wrap_mot);
        let t3 = tc.pool.mk_app(t2, wrap_min);
        tc.pool.mk_app(t3, ax_wrap_e)
    };
    assert_eq!(whnf(&env, &mut tc, wr).unwrap(), wr);

    // 9. Performance + soundness: mismatched-index `Eq.rec` with a `Decl::Theorem` major
    //    whose body runs a `10^9`-step `Nat.rec` must return stuck immediately via
    //    `KLikeResult::DefiniteStuck` without unfolding `hugeBadEqProof`.
    let huge_bad_c = tc.pool.mk_const(n_huge_bad_eq, &[]);
    let huge_bad_n = tc.pool.mk_app(huge_bad_c, big_n);
    let rec_huge_bad = mk_eq_rec_e(&mut tc.pool, lit1_e, mot_1_bool, true_e, lit2_e, huge_bad_n);
    assert_eq!(whnf(&env, &mut tc, rec_huge_bad).unwrap(), rec_huge_bad);
    assert_eq!(
        whnf_core(&env, &mut tc, rec_huge_bad).unwrap(),
        rec_huge_bad
    );
    assert!(!defeq::is_def_eq(&env, &mut tc, rec_huge_bad, true_e).unwrap());
}

#[test]
fn single_rec_minor_skips_unused_ih_and_direct_beta() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let sort_u = arena.intern_sort(lu);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_rec = arena.intern_name_str(n_nat, "rec");

    let nat_c = arena.intern_const(n_nat, &[]);
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let mot_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
    let zero_c = arena.intern_const(n_zero, &[]);
    let succ_c = arena.intern_const(n_succ, &[]);
    let rec_u = arena.intern_const(n_rec, &[lu]);

    // Rule zero: λ motive z s => z
    let rhs_zero_1 = arena.intern_lam(nx, nat_c, b1, BinderInfo::Default);
    let rhs_zero_2 = arena.intern_lam(nx, nat_c, rhs_zero_1, BinderInfo::Default);
    let rhs_zero = arena.intern_lam(nx, mot_ty, rhs_zero_2, BinderInfo::Default);

    // Rule succ: λ motive z s n => s n (Nat.rec.{u} motive z s n)
    let rec_call = {
        let t1 = arena.intern_app(rec_u, b3);
        let t2 = arena.intern_app(t1, b2);
        let t3 = arena.intern_app(t2, b1);
        arena.intern_app(t3, b0)
    };
    let s_app_n = arena.intern_app(b1, b0);
    let s_app_both = arena.intern_app(s_app_n, rec_call);
    let rhs_succ_1 = arena.intern_lam(nx, nat_c, s_app_both, BinderInfo::Default);
    let rhs_succ_2 = arena.intern_lam(nx, nat_c, rhs_succ_1, BinderInfo::Default);
    let rhs_succ_3 = arena.intern_lam(nx, nat_c, rhs_succ_2, BinderInfo::Default);
    let rhs_succ = arena.intern_lam(nx, mot_ty, rhs_succ_3, BinderInfo::Default);

    let rec_ty = arena.intern_forall(nx, mot_ty, nat_c, BinderInfo::Default);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Inductive(crate::types::InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(crate::types::RecursorInfo {
                name: n_rec,
                level_params: Box::new([n_u]),
                ty: rec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    crate::types::RecursorRule {
                        ctor: n_zero,
                        nfields: 0,
                        rhs: rhs_zero,
                    },
                    crate::types::RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: rhs_succ,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }),
        ],
    );
    let (env, mut tc) = setup_env(&arena);

    let rec_1 = tc.pool.mk_const(n_rec, &[l1]);
    let nat_e = tc.pool.mk_const(n_nat, &[]);
    let mot = tc.pool.mk_lam(nx, nat_e, nat_e, BinderInfo::Default);
    let lit0 = tc.pool.mk_nat_u64(0);
    let b0_e = tc.pool.mk_bvar(0);
    let b1_e = tc.pool.mk_bvar(1);

    // 1. Unused IH: `Nat.rec (λ _ => Nat) 0 (λ n _ih => n) 1_000_000_000` must return
    //    `999_999_999` in O(1) without allocating or forcing the 1B recursive chain!
    let minor_pred_in = tc.pool.mk_lam(nx, nat_e, b1_e, BinderInfo::Default);
    let minor_pred = tc
        .pool
        .mk_lam(nx, nat_e, minor_pred_in, BinderInfo::Default);
    let big = tc.pool.mk_nat_u64(1_000_000_000);
    let app_pred = {
        let t1 = tc.pool.mk_app(rec_1, mot);
        let t2 = tc.pool.mk_app(t1, lit0);
        let t3 = tc.pool.mk_app(t2, minor_pred);
        tc.pool.mk_app(t3, big)
    };
    let alloc_before = tc.nbe.allocations();
    let res_pred = whnf(&env, &mut tc, app_pred).unwrap();
    let alloc_delta = tc.nbe.allocations() - alloc_before;
    assert_eq!(res_pred, tc.pool.mk_nat_u64(999_999_999));
    assert!(
        alloc_delta < 128,
        "unused-IH SingleRecMinor should run in O(1), used {alloc_delta} allocs"
    );

    // 2. Used IH: `Nat.rec (λ _ => Nat) 0 (λ _ ih => Nat.succ ih) 5` reduces to `5`.
    let succ_ih = tc.pool.mk_app(succ_c, b0_e);
    let minor_id_in = tc.pool.mk_lam(nx, nat_e, succ_ih, BinderInfo::Default);
    let minor_id = tc.pool.mk_lam(nx, nat_e, minor_id_in, BinderInfo::Default);
    let lit5 = tc.pool.mk_nat_u64(5);
    let app_id = {
        let t1 = tc.pool.mk_app(rec_1, mot);
        let t2 = tc.pool.mk_app(t1, lit0);
        let t3 = tc.pool.mk_app(t2, minor_id);
        tc.pool.mk_app(t3, lit5)
    };
    let res_id = whnf(&env, &mut tc, app_id).unwrap();
    // `Nat.succ^5 0` reads back to `Nat.succ (... 0)` or `LitNat(5)` — check defeq to 5!
    assert!(defeq::is_def_eq(&env, &mut tc, res_id, lit5).unwrap());
    let _ = zero_c;
}

#[test]
fn val_app_memo_nonrec_exclusion_and_fvar_isolation() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let sort_u = arena.intern_sort(lu);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_rec = arena.intern_name_str(n_nat, "rec");
    let n_cases = arena.intern_name_str(NameId::ANONYMOUS, "myNatCases");
    let n_rec_id = arena.intern_name_str(NameId::ANONYMOUS, "myNatRecId");

    let nat_c = arena.intern_const(n_nat, &[]);
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let mot_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
    let succ_c = arena.intern_const(n_succ, &[]);
    let rec_u = arena.intern_const(n_rec, &[lu]);
    let rec_1 = arena.intern_const(n_rec, &[l1]);

    let rhs_zero_1 = arena.intern_lam(nx, nat_c, b1, BinderInfo::Default);
    let rhs_zero_2 = arena.intern_lam(nx, nat_c, rhs_zero_1, BinderInfo::Default);
    let rhs_zero = arena.intern_lam(nx, mot_ty, rhs_zero_2, BinderInfo::Default);

    let rec_call = {
        let t1 = arena.intern_app(rec_u, b3);
        let t2 = arena.intern_app(t1, b2);
        let t3 = arena.intern_app(t2, b1);
        arena.intern_app(t3, b0)
    };
    let s_app_n = arena.intern_app(b1, b0);
    let s_app_both = arena.intern_app(s_app_n, rec_call);
    let rhs_succ_1 = arena.intern_lam(nx, nat_c, s_app_both, BinderInfo::Default);
    let rhs_succ_2 = arena.intern_lam(nx, nat_c, rhs_succ_1, BinderInfo::Default);
    let rhs_succ_3 = arena.intern_lam(nx, nat_c, rhs_succ_2, BinderInfo::Default);
    let rhs_succ = arena.intern_lam(nx, mot_ty, rhs_succ_3, BinderInfo::Default);
    let rec_ty = arena.intern_forall(nx, mot_ty, nat_c, BinderInfo::Default);

    // Non-recursive `myNatCases`: λ n => Nat.rec (λ _ => Nat) 0 (λ k _ih => k) n
    let mot_nat = arena.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
    let lit0_a = arena.intern_nat_u64(0);
    let cases_minor_in = arena.intern_lam(nx, nat_c, b1, BinderInfo::Default);
    let cases_minor = arena.intern_lam(nx, nat_c, cases_minor_in, BinderInfo::Default);
    let cases_body = {
        let t1 = arena.intern_app(rec_1, mot_nat);
        let t2 = arena.intern_app(t1, lit0_a);
        let t3 = arena.intern_app(t2, cases_minor);
        arena.intern_app(t3, b0)
    };
    let cases_val = arena.intern_lam(nx, nat_c, cases_body, BinderInfo::Default);

    // Genuinely recursive `myNatRecId`: λ n => Nat.rec (λ _ => Nat) 0 (λ _ ih => Nat.succ ih) n
    let succ_b0 = arena.intern_app(succ_c, b0);
    let rec_minor_in = arena.intern_lam(nx, nat_c, succ_b0, BinderInfo::Default);
    let rec_minor = arena.intern_lam(nx, nat_c, rec_minor_in, BinderInfo::Default);
    let rec_id_body = {
        let t1 = arena.intern_app(rec_1, mot_nat);
        let t2 = arena.intern_app(t1, lit0_a);
        let t3 = arena.intern_app(t2, rec_minor);
        arena.intern_app(t3, b0)
    };
    let rec_id_val = arena.intern_lam(nx, nat_c, rec_id_body, BinderInfo::Default);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Inductive(crate::types::InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(crate::types::RecursorInfo {
                name: n_rec,
                level_params: Box::new([n_u]),
                ty: rec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    crate::types::RecursorRule {
                        ctor: n_zero,
                        nfields: 0,
                        rhs: rhs_zero,
                    },
                    crate::types::RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: rhs_succ,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }),
            Decl::Definition {
                name: n_cases,
                level_params: Box::new([]),
                ty: nat_to_nat,
                val: cases_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_cases]),
            },
            Decl::Definition {
                name: n_rec_id,
                level_params: Box::new([]),
                ty: nat_to_nat,
                val: rec_id_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_rec_id]),
            },
        ],
    );
    let (mut env, mut tc) = setup_env(&arena);
    env.ind_metas.insert(
        n_nat,
        crate::kernel::inductive::InductiveMetadata {
            name: n_nat,
            level_params: Box::new([]),
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: l1,
            is_rec: true,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: crate::kernel::inductive::StructureEtaInfo {
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );

    // 1. Non-recursive `myNatCases` must have `memoize == false`; recursive `myNatRecId` must have `memoize == true`.
    let did_cases = env.get_registered(tc.decl_cutoff, n_cases).unwrap();
    let did_rec_id = env.get_registered(tc.decl_cutoff, n_rec_id).unwrap();
    assert!(matches!(
        analyze_fast_decl(&env, &tc.pool, did_cases, &[], cases_val),
        FastDecl::PeeledBody { memoize: false, .. }
    ));
    assert!(matches!(
        analyze_fast_decl(&env, &tc.pool, did_rec_id, &[], rec_id_val),
        FastDecl::PeeledBody { memoize: true, .. }
    ));

    // 2. FVar isolation: `val_app_memo` / `lam_nat_memo` never leak across local_ctx changes.
    let rec_id_c = tc.pool.mk_const(n_rec_id, &[]);
    let lit3 = tc.pool.mk_nat_u64(3);
    let lit4 = tc.pool.mk_nat_u64(4);
    let fv1 = tc.local_ctx.push_let(nat_c, lit3, BinderInfo::Default);
    let fv1_e = tc.pool.mk_fvar(fv1);
    let app_fv1 = tc.pool.mk_app(rec_id_c, fv1_e);
    let r1 = whnf(&env, &mut tc, app_fv1).unwrap();
    assert!(defeq::is_def_eq(&env, &mut tc, r1, lit3).unwrap());
    tc.local_ctx.pop_to(0);

    let fv2 = tc.local_ctx.push_let(nat_c, lit4, BinderInfo::Default);
    let fv2_e = tc.pool.mk_fvar(fv2);
    let app_fv2 = tc.pool.mk_app(rec_id_c, fv2_e);
    let r2 = whnf(&env, &mut tc, app_fv2).unwrap();
    assert!(defeq::is_def_eq(&env, &mut tc, r2, lit4).unwrap());
    assert!(!defeq::is_def_eq(&env, &mut tc, r2, lit3).unwrap());
    tc.local_ctx.pop_to(0);
}

#[test]
fn nbe_level_store_standalone_shrink_if_bloated_and_fast_cache_shrink() {
    // Bloat ONLY `overflow_buf` (> 16,384) while keeping `overflow_slices` and `substs`
    // below their individual 4,096 thresholds, then call `shrink_if_bloated` WITHOUT a
    // preceding `clear()`. All 4 coupled buffers must clear together so no dangling
    // slice/subst indices remain.
    let mut store = NbeLevelStore::new();
    let long_slice: Vec<LevelId> = (0..200u32).map(LevelId).collect();
    for i in 0..100u32 {
        let mut slice = long_slice.clone();
        slice[0] = LevelId(i + 1_000);
        let s_id = store.intern_levels(&slice);
        let _ = store.intern_subst(s_id, s_id);
    }
    assert!(store.overflow_buf.capacity() > 16_384);
    assert!(store.overflow_slices.capacity() <= 4_096);
    assert!(store.substs.capacity() <= 4_096);

    store.shrink_if_bloated();
    assert!(store.overflow_buf.is_empty());
    assert!(store.overflow_slices.is_empty());
    assert!(store.substs.is_empty());
    assert!(store.subst_intern.is_empty());

    // Subsequent interning and lookups must stay completely consistent.
    let fresh = [LevelId(1), LevelId(2), LevelId(3)];
    let fresh_id = store.intern_levels(&fresh);
    let fresh_sub = store.intern_subst(fresh_id, fresh_id);
    assert_eq!(store.get_levels(fresh_id).as_slice(), &fresh);
    assert_eq!(store.get_subst(fresh_sub), (fresh_id, fresh_id));

    // Verify `ScratchArena::shrink_if_bloated` reclaims bloated `NbeFastCache` maps.
    let arena = GlobalArena::new();
    let mut tc = TcState::new(&arena);
    tc.scratch.nbe_fast_cache.expr_used_bvars.reserve(40_000);
    tc.scratch.nbe_fast_cache.minor_lam_info.reserve(20_000);
    assert!(tc.scratch.nbe_fast_cache.expr_used_bvars.capacity() > 32_768);
    assert!(tc.scratch.nbe_fast_cache.minor_lam_info.capacity() > 16_384);
    tc.scratch.shrink_if_bloated();
    assert_eq!(tc.scratch.nbe_fast_cache.expr_used_bvars.capacity(), 0);
    assert_eq!(tc.scratch.nbe_fast_cache.minor_lam_info.capacity(), 0);
}

#[test]
fn eval_val_to_whnf_none_collector_runs_scoped_gc() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_add = arena.intern_name_str(n_nat, "add");
    let nat_c = arena.intern_const(n_nat, &[]);
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_bin_ty = arena.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);

    let arena = finalize_arena(
        arena,
        vec![
            Decl::Axiom {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                is_unsafe: false,
            },
            Decl::Axiom {
                name: n_add,
                level_params: Box::new([]),
                ty: nat_bin_ty,
                is_unsafe: false,
            },
        ],
    );
    let (env, mut tc) = setup_env(&arena);

    // Simulate an enclosing `is_def_eq_val` reuse scope holding protected prefix values.
    let outer_scope = tc.nbe.begin_reuse_scope();
    let protected_outer = tc.nbe.alloc_val(NbeVal::LitNatSmall(42));

    let add_c = tc.pool.mk_const(n_add, &[]);
    let lit1 = tc.pool.mk_nat_u64(1);
    let add1 = tc.pool.mk_app(add_c, lit1);
    let mut chain = tc.pool.mk_nat_u64(0);
    for _ in 0..20_000 {
        chain = tc.pool.mk_app(add1, chain);
    }
    let chain_val = intern_expr_to_val(&env, &mut tc, chain).unwrap();

    let _ = gc::take_samples();
    let res = eval_val_to_whnf(&env, &mut tc, chain_val, DeltaMode::Full, None, None).unwrap();
    let samples = gc::take_samples();

    assert!(
        matches!(*tc.nbe.get_val(res), NbeVal::LitNatSmall(20_000)),
        "expected LitNatSmall(20_000), got {:?}",
        tc.nbe.get_val(res)
    );
    assert!(
        !samples.is_empty(),
        "eval_val_to_whnf(..., None, None) should trigger scoped local NbE GC"
    );
    assert!(matches!(
        *tc.nbe.get_val(protected_outer),
        NbeVal::LitNatSmall(42)
    ));
    tc.nbe.end_reuse_scope(outer_scope);
}

#[test]
fn issue239_fast_beta_whnf_does_not_swallow_invalid_expr_after_step() {
    use crate::types::ExprHot;
    let mut arena = GlobalArena::new();
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let prop = arena.intern_sort(LevelId::ZERO);
    // Push a malformed `App(ExprId(999_999), Prop)` directly into `arena.expr_hot`
    // (out-of-bounds fn ExprId), then wrap it in `(fun (x : Prop) => invalid_app) Prop`.
    let bad_app_id = ExprId(arena.expr_hot.len() as u32);
    arena.expr_hot.push(ExprHot {
        tag: ExprTag::App,
        flags: 0,
        loose_bvar_range: 0,
        a: 999_999,
        b: prop.0,
        c: 0,
    });
    let lam = arena.intern_lam(n_x, prop, bad_app_id, BinderInfo::Default);
    let redex = arena.intern_app(lam, prop);

    let env = KernelEnv::new(&arena);
    let mut tc = TcState::new(&arena);
    let err = whnf(&env, &mut tc, redex)
        .expect_err("try_fast_beta_whnf must not swallow INVALID_EXPR after taking a beta step");
    assert_eq!(err.code, "INVALID_EXPR", "err={err:?}");
}

#[test]
fn p0_1_analyze_decl_prop_info_resolves_persisted_level_without_caching_scratch_id() {
    use crate::kernel::inductive::{ExternalInductiveView, InductiveMetadata, StructureEtaInfo};
    use crate::kernel::CheckPolicy;
    use crate::kernel::ParallelEnv;
    use crate::types::{DeclId, InductiveInfo};

    // Build an `eval_arena` with `levels.len() == 1` (`[Zero]`) containing two inductives
    // and two definitions returning them, simulating a wave where `ParallelEnv` has persisted
    // non-zero universe levels beyond `eval_arena.levels.len()`.
    let mut scratch_arena = GlobalArena::new();
    let nu = scratch_arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = scratch_arena.intern_level(LevelNode::Param(nu));
    let l_succ_u = scratch_arena.intern_level(LevelNode::Succ(lu));
    let lpool_src = crate::kernel::level::LevelPool::from_slice(&scratch_arena.levels);

    let mut eval_arena = GlobalArena::new();
    let nu2 = eval_arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_poly2 = eval_arena.intern_name_str(NameId::ANONYMOUS, "PolySort");
    let n_box2 = eval_arena.intern_name_str(NameId::ANONYMOUS, "PolyBox");
    let n_fn_poly = eval_arena.intern_name_str(NameId::ANONYMOUS, "mkPolyFn");
    let n_fn_box = eval_arena.intern_name_str(NameId::ANONYMOUS, "mkBoxFn");
    let prop = eval_arena.intern_sort(LevelId::ZERO);
    let poly_c = eval_arena.intern_const(n_poly2, &[]);
    let box_c = eval_arena.intern_const(n_box2, &[]);
    eval_arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_poly2,
        level_params: Box::new([nu2]),
        ty: prop,
        num_params: 0,
        num_indices: 0,
        all: Box::new([n_poly2]),
        ctors: Box::new([]),
        num_nested: 0,
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
    }));
    eval_arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_box2,
        level_params: Box::new([nu2]),
        ty: prop,
        num_params: 0,
        num_indices: 0,
        all: Box::new([n_box2]),
        ctors: Box::new([]),
        num_nested: 0,
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
    }));
    eval_arena.push_decl(Decl::Axiom {
        name: n_fn_poly,
        level_params: Box::new([]),
        ty: poly_c,
        is_unsafe: false,
    });
    eval_arena.push_decl(Decl::Axiom {
        name: n_fn_box,
        level_params: Box::new([]),
        ty: box_c,
        is_unsafe: false,
    });
    assert_eq!(eval_arena.levels.len(), 1);

    let penv = ParallelEnv::new(&eval_arena);
    let persisted_u = penv.persist_level(&lpool_src, lu);
    let persisted_succ_u = penv.persist_level(&lpool_src, l_succ_u);
    assert!(persisted_u.0 >= 1 && persisted_succ_u.0 >= 2);

    let mk_meta = |name, result_level| InductiveMetadata {
        name,
        level_params: Box::new([nu2]),
        all: Box::new([name]),
        ctors: Box::new([]),
        num_params: 0,
        num_indices: 0,
        num_nested: 0,
        result_level,
        is_rec: false,
        is_reflexive: false,
        is_prop: false,
        can_elim_to_type: true,
        is_k: false,
        is_unsafe: false,
        structure_eta: StructureEtaInfo {
            eligible: false,
            ctor_name: None,
            num_params: 0,
            num_fields: 0,
            is_unit_like: false,
        },
    };
    let mk_ext = |name| ExternalInductiveView {
        name,
        level_params: Box::new([nu2]),
        num_params: 0,
        num_indices: 0,
        is_unsafe: false,
        positive_params: None,
    };
    penv.publish_inductive(DeclId(0), mk_meta(n_poly2, persisted_u), mk_ext(n_poly2));
    penv.publish_inductive(DeclId(1), mk_meta(n_box2, persisted_succ_u), mk_ext(n_box2));

    let env = KernelEnv::new_parallel(&eval_arena, &penv, None, CheckPolicy::StrictArena);
    let mut tc = TcState::new(&eval_arena);

    // 1. `mkBoxFn : PolyBox` has persisted `Succ(u)`, which is always non-zero after resolving
    //    persisted level into `tc.pool.levels`, so `analyze_decl_prop_info` yields `AlwaysNonProp`.
    let box_info = get_or_analyze_decl_prop_info(&env, &mut tc, DeclId(3));
    assert!(matches!(box_info, DeclPropInfo::AlwaysNonProp { .. }));

    // 2. `mkPolyFn : PolySort` has persisted `Param(u)`, which resolved to a scratch `LevelId >= 1`
    //    (not in `eval_arena.levels`), so `analyze_decl_prop_info` MUST NOT cache a scratch
    //    `LevelId` inside `NbeFastCache` across pool resets!
    let poly_info = get_or_analyze_decl_prop_info(&env, &mut tc, DeclId(2));
    assert!(matches!(poly_info, DeclPropInfo::Unknown));
    let arena_levels_len = env.arena.levels.len();
    for info in &tc.scratch.nbe_fast_cache.decl_prop_info {
        if let DeclPropInfo::NonPropIfLevelNonZero { level_expr, .. } = *info {
            assert!(
                (level_expr.0 as usize) < arena_levels_len,
                "scratch LevelId {} leaked into NbeFastCache (arena_levels_len={arena_levels_len})",
                level_expr.0
            );
        }
    }
}

#[test]
fn p1_2_gc_inside_full_whnf_preserves_disabled_nbe_intern() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let add = arena.intern_name_str(nat, "add");
    let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "Pair");
    let n_mk = arena.intern_name_str(n_pair, "mk");
    let ty = arena.intern_const(nat, &[]);
    let arrow = arena.intern_forall(NameId::ANONYMOUS, ty, ty, BinderInfo::Default);
    let add_ty = arena.intern_forall(NameId::ANONYMOUS, ty, arrow, BinderInfo::Default);
    let pair_ty_c = arena.intern_const(n_pair, &[]);
    let mk_inner_ty = arena.intern_forall(NameId::ANONYMOUS, ty, pair_ty_c, BinderInfo::Default);
    let mk_ty = arena.intern_forall(NameId::ANONYMOUS, ty, mk_inner_ty, BinderInfo::Default);
    arena.push_decl(Decl::Axiom {
        name: nat,
        level_params: Box::new([]),
        ty: sort1,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: add,
        level_params: Box::new([]),
        ty: add_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Inductive(crate::types::InductiveInfo {
        name: n_pair,
        level_params: Box::new([]),
        ty: sort1,
        num_params: 0,
        num_indices: 0,
        all: Box::new([n_pair]),
        ctors: Box::new([n_mk]),
        num_nested: 0,
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena.push_decl(Decl::Constructor(crate::types::ConstructorInfo {
        name: n_mk,
        level_params: Box::new([]),
        ty: mk_ty,
        indep_ind: n_pair,
        cidx: 0,
        num_params: 0,
        num_fields: 2,
        is_unsafe: false,
    }));

    let (env, mut tc) = setup_env(&arena);
    // Build a huge beta-redex chain wrapped in `Proj(Pair, 0, Pair.mk _ 0)` so forcing
    // `Pair.mk`'s first field inside `DeltaMode::Full` triggers automatic GC mid-Full evaluation.
    let add_c = tc.pool.mk_const(add, &[]);
    let one = tc.pool.mk_nat_u64(1);
    let zero = tc.pool.mk_nat_u64(0);
    let add_one = tc.pool.mk_app(add_c, one);
    let mut big_expr = zero;
    let b0 = tc.pool.mk_bvar(0);
    for _ in 0..70_000 {
        let lam = tc
            .pool
            .mk_lam(NameId::ANONYMOUS, ty, b0, BinderInfo::Default);
        let applied = tc.pool.mk_app(lam, big_expr);
        big_expr = tc.pool.mk_app(add_one, applied);
    }
    let mk_c = tc.pool.mk_const(n_mk, &[]);
    let pair_first = tc.pool.mk_app(mk_c, big_expr);
    let pair_e = tc.pool.mk_app(pair_first, zero);
    let proj_e = tc.pool.mk_proj(n_pair, 0, pair_e);

    tc.scratch.nbe_intern.enabled = false;
    tc.scratch.nbe_intern.clear_o1();
    assert!(
        !tc.scratch.nbe_intern.enabled,
        "NbeInternTables::clear_o1 must NOT re-enable nbe_intern while inside DeltaMode::Full"
    );

    gc::take_samples();
    let v_root = intern_expr_to_val(&env, &mut tc, proj_e).unwrap();
    let out = eval_val_to_whnf(&env, &mut tc, v_root, DeltaMode::Full, None, None).unwrap();
    let samples = gc::take_samples();
    assert!(
        !samples.is_empty(),
        "expected automatic GC to run inside DeltaMode::Full evaluation"
    );
    assert!(
        !tc.scratch.nbe_intern.enabled,
        "GC inside DeltaMode::Full must keep tc.scratch.nbe_intern.enabled == false"
    );
    assert!(matches!(*tc.nbe.get_val(out), NbeVal::LitNatSmall(70_000)));

    // Only session-level `ScratchArena::reset_o1()` restores `nbe_intern.enabled = true`.
    tc.scratch.reset_o1();
    assert!(tc.scratch.nbe_intern.enabled);
}

#[test]
fn p1_3_whnf_core_and_abbrev_do_not_leak_full_reduction_into_outer_pair_and_p2_2_slot_reuse() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_rec = arena.intern_name_str(n_nat, "rec");
    let n_pair = arena.intern_name_str(NameId::ANONYMOUS, "Pair");
    let n_pmk = arena.intern_name_str(n_pair, "mk");
    let n_mydef = arena.intern_name_str(NameId::ANONYMOUS, "myDef");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");

    let nat_c = arena.intern_const(n_nat, &[]);
    let zero_c = arena.intern_const(n_zero, &[]);
    let succ_c = arena.intern_const(n_succ, &[]);
    let pair_c = arena.intern_const(n_pair, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);

    let succ_ty = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let motive_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
    let z_ty = arena.intern_app(b0, zero_c);
    let succ_b0 = arena.intern_app(succ_c, b0);
    let m_succ_b0 = arena.intern_app(b2, succ_b0);
    let m_b1 = arena.intern_app(b1, b0);
    let s_inner = arena.intern_forall(ny, m_b1, m_succ_b0, BinderInfo::Default);
    let s_ty = arena.intern_forall(nx, nat_c, s_inner, BinderInfo::Default);
    let m_b0 = arena.intern_app(b2, b0);
    let rec_t4 = arena.intern_forall(nx, nat_c, m_b0, BinderInfo::Default);
    let rec_t3 = arena.intern_forall(nx, s_ty, rec_t4, BinderInfo::Default);
    let rec_t2 = arena.intern_forall(nx, z_ty, rec_t3, BinderInfo::Default);
    let rec_ty = arena.intern_forall(nx, motive_ty, rec_t2, BinderInfo::Default);
    let z_r3 = arena.intern_lam(nx, s_ty, b1, BinderInfo::Default);
    let z_r2 = arena.intern_lam(nx, z_ty, z_r3, BinderInfo::Default);
    let zero_rhs = arena.intern_lam(nx, motive_ty, z_r2, BinderInfo::Default);
    let rec_u = arena.intern_const(n_rec, &[lu]);
    let r_a1 = arena.intern_app(rec_u, b3);
    let r_a2 = arena.intern_app(r_a1, b2);
    let r_a3 = arena.intern_app(r_a2, b1);
    let r_a4 = arena.intern_app(r_a3, b0);
    let s_fn = arena.intern_app(b1, b0);
    let s_app = arena.intern_app(s_fn, r_a4);
    let s_l4 = arena.intern_lam(nx, nat_c, s_app, BinderInfo::Default);
    let s_l3 = arena.intern_lam(nx, s_ty, s_l4, BinderInfo::Default);
    let s_l2 = arena.intern_lam(nx, z_ty, s_l3, BinderInfo::Default);
    let succ_rhs = arena.intern_lam(nx, motive_ty, s_l2, BinderInfo::Default);
    let pair_mk_inner = arena.intern_forall(ny, nat_c, pair_c, BinderInfo::Default);
    let pair_mk_ty = arena.intern_forall(nx, nat_c, pair_mk_inner, BinderInfo::Default);
    let mydef_ty = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let mydef_val = arena.intern_lam(nx, nat_c, zero_c, BinderInfo::Default);

    for d in [
        Decl::Inductive(crate::types::InductiveInfo {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            indep_ind: n_nat,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_succ,
            level_params: Box::new([]),
            ty: succ_ty,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(crate::types::RecursorInfo {
            name: n_rec,
            level_params: Box::new([nu]),
            ty: rec_ty,
            all: Box::new([n_nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                crate::types::RecursorRule {
                    ctor: n_zero,
                    nfields: 0,
                    rhs: zero_rhs,
                },
                crate::types::RecursorRule {
                    ctor: n_succ,
                    nfields: 1,
                    rhs: succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Inductive(crate::types::InductiveInfo {
            name: n_pair,
            level_params: Box::new([]),
            ty: sort1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_pair]),
            ctors: Box::new([n_pmk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }),
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_pmk,
            level_params: Box::new([]),
            ty: pair_mk_ty,
            indep_ind: n_pair,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_mydef,
            level_params: Box::new([]),
            ty: mydef_ty,
            val: mydef_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_mydef]),
        },
    ] {
        arena.push_decl(d);
    }

    let (env, mut tc) = setup_env(&arena);
    let nat_arrow_pair = tc.pool.mk_forall(ny, nat_c, pair_c, BinderInfo::Default);
    let rec_1 = tc.pool.mk_const(n_rec, &[l1]);
    let motive = tc
        .pool
        .mk_lam(nx, nat_c, nat_arrow_pair, BinderInfo::Default);
    let pair_mk_p = tc.pool.mk_const(n_pmk, &[]);
    let pair_yy_inner = {
        let f = tc.pool.mk_app(pair_mk_p, b0);
        tc.pool.mk_app(f, b0)
    };
    let z_minor = tc
        .pool
        .mk_lam(ny, nat_c, pair_yy_inner, BinderInfo::Default);
    let step_inner = tc
        .pool
        .mk_lam(ny, nat_arrow_pair, z_minor, BinderInfo::Default);
    let step = tc.pool.mk_lam(nx, nat_c, step_inner, BinderInfo::Default);

    // Build `inner_pair_rec x : Pair` returning `Pair.mk 0 0` when major `x` reduces to `0`.
    let pair_zz = {
        let f = tc.pool.mk_app(pair_mk_p, zero_c);
        tc.pool.mk_app(f, zero_c)
    };
    let inner_motive = tc.pool.mk_lam(nx, nat_c, pair_c, BinderInfo::Default);
    let inner_step_in = tc.pool.mk_lam(ny, pair_c, pair_zz, BinderInfo::Default);
    let inner_step = tc
        .pool
        .mk_lam(nx, nat_c, inner_step_in, BinderInfo::Default);
    let inner_rec_m = tc.pool.mk_app(rec_1, inner_motive);
    let inner_rec_z = tc.pool.mk_app(inner_rec_m, pair_zz);
    let inner_rec_s = tc.pool.mk_app(inner_rec_z, inner_step);

    let mydef_c = tc.pool.mk_const(n_mydef, &[]);
    let mydef_zero = tc.pool.mk_app(mydef_c, zero_c);
    let b0_p = tc.pool.mk_bvar(0);
    // `Proj(Pair, 0, inner_rec x)` evaluates `inner_rec x` under `DeltaMode::Full` even inside `whnf_abbrev`!
    let inner_rec_x = tc.pool.mk_app(inner_rec_s, b0_p);
    let proj_zero_from_x = tc.pool.mk_proj(n_pair, 0, inner_rec_x);

    let rec_m = tc.pool.mk_app(rec_1, motive);
    let rec_z = tc.pool.mk_app(rec_m, z_minor);
    let rec_s = tc.pool.mk_app(rec_z, step);
    let rec_maj = tc.pool.mk_app(rec_s, proj_zero_from_x);
    let body = tc.pool.mk_app(rec_maj, b0_p);
    let lam = tc.pool.mk_lam(nx, nat_c, body, BinderInfo::Default);
    let redex = tc.pool.mk_app(lam, mydef_zero);
    let exp_first = tc.pool.mk_app(pair_mk_p, mydef_zero);
    let expected = tc.pool.mk_app(exp_first, mydef_zero);

    assert_eq!(
        whnf_core(&env, &mut tc, redex).unwrap(),
        expected,
        "whnf_core must not leak Full major reduction of shared x into Pair.mk fields"
    );
    // Under `whnf_abbrev` (`DeltaMode::AbbrevStrict`), Regular `myDef` is NOT unfolded even in
    // major/proj positions, so `Nat.rec` stays neutral and `myDef 0` does not leak either;
    // furthermore, evaluating an `AbbrevStrict`-allocated thunk under `DeltaMode::Full` must
    // store in `thunk_delta_memo` and never overwrite the original thunk readback.
    let w_abbrev = whnf_abbrev(&env, &mut tc, redex).unwrap();
    assert_ne!(
        w_abbrev, pair_zz,
        "whnf_abbrev must not unfold Regular myDef"
    );
    let abbrev_thunk = tc.nbe.alloc_val(NbeVal::Thunk {
        expr: mydef_zero,
        env: EMPTY_ENV,
        lsubst: EMPTY_LEVEL_SUBST,
        alloc_delta: DeltaMode::AbbrevStrict,
    });
    let full_res =
        eval_val_to_whnf(&env, &mut tc, abbrev_thunk, DeltaMode::Full, None, None).unwrap();
    assert!(matches!(*tc.nbe.get_val(full_res), NbeVal::ConstLazy { name, .. } if name == n_zero));
    assert_eq!(
        readback_val(&env, &mut tc, abbrev_thunk).unwrap(),
        mydef_zero,
        "DeltaMode::Full evaluation must not mutate an AbbrevStrict-allocated thunk in place"
    );

    // P2-2: Allocate an `Off` thunk at slot `S`, roll back to reuse slot `S`, then allocate a
    // `Full` thunk at the exact same `ValId` and verify `DeltaMode::Full` overwrites it in place
    // (`alloc_delta == Full`) instead of spilling into `thunk_delta_memo`.
    tc.scratch.reset_o1();
    let off_mark = tc.nbe.mark();
    let off_thunk = tc.nbe.alloc_val(NbeVal::Thunk {
        expr: mydef_zero,
        env: EMPTY_ENV,
        lsubst: EMPTY_LEVEL_SUBST,
        alloc_delta: DeltaMode::Off,
    });
    tc.nbe.rollback(off_mark);
    let full_thunk = tc.nbe.alloc_val(NbeVal::Thunk {
        expr: mydef_zero,
        env: EMPTY_ENV,
        lsubst: EMPTY_LEVEL_SUBST,
        alloc_delta: DeltaMode::Full,
    });
    assert_eq!(
        full_thunk, off_thunk,
        "rollback must recycle Off thunk ValId slot"
    );
    let ws = tc.scratch.take_whnf_eval_scratch();
    let memo_before = ws.thunk_delta_memo.len();
    tc.scratch.return_whnf_eval_scratch(ws);
    let res = eval_val_to_whnf(&env, &mut tc, full_thunk, DeltaMode::Full, None, None).unwrap();
    let ws = tc.scratch.take_whnf_eval_scratch();
    let memo_after = ws.thunk_delta_memo.len();
    tc.scratch.return_whnf_eval_scratch(ws);
    assert_eq!(
        memo_after, memo_before,
        "Full thunk with alloc_delta == Full must not spill into thunk_delta_memo"
    );
    assert!(matches!(*tc.nbe.get_val(res), NbeVal::ConstLazy { name, .. } if name == n_zero));
    assert!(
        matches!(
            *tc.nbe.get_val(full_thunk),
            NbeVal::ConstLazy { name, .. } if name == n_zero
        ),
        "Full thunk reusing freed slot must be overwritten in place"
    );
}

#[test]
fn p1_4_nbe_level_store_overflow_dedup_rollback_and_arena_epoch_invalidation() {
    let mut store = NbeLevelStore::new();
    let base_ids: Vec<LevelSliceId> = (0u32..100)
        .map(|k| store.intern_levels(&[LevelId::ZERO, LevelId(1), LevelId(k + 2)]))
        .collect();
    let count_after_first = store.overflow_slices.len();
    assert_eq!(count_after_first, 100);
    // Re-interning all 100 slices beyond the legacy <=64 cap MUST deduplicate in O(1).
    for (k, &expected) in base_ids.iter().enumerate() {
        let again = store.intern_levels(&[LevelId::ZERO, LevelId(1), LevelId(k as u32 + 2)]);
        assert_eq!(again, expected);
    }
    assert_eq!(store.overflow_slices.len(), count_after_first);

    let mark = store.mark();
    let extra_ids: Vec<LevelSliceId> = (100u32..120)
        .map(|k| store.intern_levels(&[LevelId::ZERO, LevelId(2), LevelId(k + 2)]))
        .collect();
    let subst_a = store.intern_subst(extra_ids[0], EMPTY_LEVEL_SLICE);
    assert_eq!(store.overflow_slices.len(), 120);
    store.rollback(mark);
    assert_eq!(store.overflow_slices.len(), 100);
    // Original 100 remain deduplicated after rollback; rolled-back entries can be cleanly re-interned.
    assert_eq!(
        store.intern_levels(&[LevelId::ZERO, LevelId(1), LevelId(99)]),
        base_ids[97]
    );
    let new_extra = store.intern_levels(&[LevelId::ZERO, LevelId(2), LevelId(102)]);
    assert_eq!(new_extra, extra_ids[0]);
    let subst_b = store.intern_subst(new_extra, EMPTY_LEVEL_SLICE);
    assert_eq!(subst_b, subst_a);

    // GlobalArena::rollback must bump `mutation_epoch` and invalidate `NbeFastCache`
    // even when DeclId / ExprId slots are recycled with different definition bodies.
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_one = arena.intern_name_str(n_nat, "one");
    let n_val = arena.intern_name_str(NameId::ANONYMOUS, "rolledDef");
    let nat_c = arena.intern_const(n_nat, &[]);
    let zero_c = arena.intern_const(n_zero, &[]);
    let one_c = arena.intern_const(n_one, &[]);
    let val_c = arena.intern_const(n_val, &[]);
    arena.push_decl(Decl::Axiom {
        name: n_nat,
        level_params: Box::new([]),
        ty: sort1,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_zero,
        level_params: Box::new([]),
        ty: nat_c,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_one,
        level_params: Box::new([]),
        ty: nat_c,
        is_unsafe: false,
    });

    let ckpt = arena.checkpoint();
    let epoch0 = arena.mutation_epoch();
    arena.push_decl(Decl::Definition {
        name: n_val,
        level_params: Box::new([]),
        ty: nat_c,
        val: zero_c,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_val]),
    });
    let saved_scratch = {
        let mut tc0 = TcState::new(&arena);
        let env0 = setup_env(&arena).0;
        assert_eq!(whnf(&env0, &mut tc0, val_c).unwrap(), zero_c);
        tc0.scratch
    };

    // Roll back and push a DIFFERENT definition occupying the same DeclId.
    arena.rollback(ckpt);
    assert!(arena.mutation_epoch() > epoch0);
    arena.push_decl(Decl::Definition {
        name: n_val,
        level_params: Box::new([]),
        ty: nat_c,
        val: one_c,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_val]),
    });
    // Reuse the SAME `ScratchArena` (`nbe_fast_cache`) across `reset_for_decl`:
    // `whnf` must NOT return stale `zero_c` from persistent `nbe_fast_cache`!
    let (env1, mut tc1) = setup_env(&arena);
    tc1.scratch = saved_scratch;
    tc1.reset_for_decl(&env1, &[]);
    assert_eq!(
        whnf(&env1, &mut tc1, val_c).unwrap(),
        one_c,
        "GlobalArena::rollback mutation_epoch must invalidate stale NbeFastCache entries"
    );
}

#[test]
fn theorem_delta_unfolds_like_opaque_hint_and_decl_opaque_never_unfolds() {
    let mut arena = GlobalArena::new();
    let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
    let n_intro = arena.intern_name_str(n_true, "intro");
    let n_thm = arena.intern_name_str(NameId::ANONYMOUS, "myThm");
    let n_thm_fn = arena.intern_name_str(NameId::ANONYMOUS, "myThmFn");
    let n_opq = arena.intern_name_str(NameId::ANONYMOUS, "myOpaque");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let prop = arena.intern_sort(LevelId::ZERO);
    let true_c = arena.intern_const(n_true, &[]);
    let intro_c = arena.intern_const(n_intro, &[]);
    let b0 = arena.intern_bvar(0);
    let fn_ty = arena.intern_forall(n_x, true_c, true_c, BinderInfo::Default);
    let fn_val = arena.intern_lam(n_x, true_c, b0, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_true,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_intro,
            level_params: Box::new([]),
            ty: true_c,
            is_unsafe: false,
        },
        Decl::Theorem {
            name: n_thm,
            level_params: Box::new([]),
            ty: true_c,
            val: intro_c,
            all: Box::new([n_thm]),
        },
        Decl::Theorem {
            name: n_thm_fn,
            level_params: Box::new([]),
            ty: fn_ty,
            val: fn_val,
            all: Box::new([n_thm_fn]),
        },
        Decl::Opaque {
            name: n_opq,
            level_params: Box::new([]),
            ty: true_c,
            val: intro_c,
            is_unsafe: false,
            all: Box::new([n_opq]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let thm_c = tc.pool.mk_const(n_thm, &[]);
    let thm_fn_c = tc.pool.mk_const(n_thm_fn, &[]);
    let thm_fn_app = tc.pool.mk_app(thm_fn_c, intro_c);
    let opq_c = tc.pool.mk_const(n_opq, &[]);
    let beta_thm = {
        let lam = tc.pool.mk_lam(n_x, prop, thm_c, BinderInfo::Default);
        tc.pool.mk_app(lam, prop)
    };

    // Matching official Lean 4 (`constant_info::has_value(false)` + `get_hints() == Opaque`):
    // `whnf_core` and `whnf_abbrev` do NOT unfold `Decl::Theorem`,
    // whereas full `whnf` and `unfold_definition_step` DO unfold `Decl::Theorem`.
    assert_eq!(whnf_core(&env, &mut tc, thm_c).unwrap(), thm_c);
    assert_eq!(whnf_abbrev(&env, &mut tc, thm_c).unwrap(), thm_c);
    assert_eq!(whnf(&env, &mut tc, thm_c).unwrap(), intro_c);
    assert_eq!(whnf(&env, &mut tc, thm_fn_app).unwrap(), intro_c);
    assert_eq!(whnf(&env, &mut tc, beta_thm).unwrap(), intro_c);
    assert_eq!(
        unfold_definition_step(&env, &mut tc, thm_c).unwrap(),
        Some(intro_c)
    );
    assert!(unfold_definition_step(&env, &mut tc, thm_fn_app)
        .unwrap()
        .is_some());

    // `Decl::Opaque` must NEVER be delta-unfolded even in full `whnf` or `unfold_definition_step`.
    assert_eq!(whnf(&env, &mut tc, opq_c).unwrap(), opq_c);
    assert_eq!(unfold_definition_step(&env, &mut tc, opq_c).unwrap(), None);

    // `is_def_eq` still equates `myThm`, `myOpaque`, and `True.intro` via Proof Irrelevance.
    assert!(defeq::is_def_eq(&env, &mut tc, thm_c, intro_c).unwrap());
    assert!(defeq::is_def_eq(&env, &mut tc, thm_fn_app, intro_c).unwrap());
    assert!(defeq::is_def_eq(&env, &mut tc, opq_c, intro_c).unwrap());
}

fn mk_arena_apps(arena: &mut GlobalArena, mut f: ExprId, args: &[ExprId]) -> ExprId {
    for &a in args {
        f = arena.intern_app(f, a);
    }
    f
}

fn mk_pool_apps(pool: &mut ExprPool<'_>, mut f: ExprId, args: &[ExprId]) -> ExprId {
    for &a in args {
        f = pool.mk_app(f, a);
    }
    f
}

#[test]
fn issue270_cross_module_reentry_depth_limit_returns_err() {
    let mut arena = GlobalArena::new();
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_v = arena.intern_name_str(NameId::ANONYMOUS, "v");
    let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
    let n_t0 = arena.intern_name_str(NameId::ANONYMOUS, "t0");
    let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
    let n_eq_refl = arena.intern_name_str(n_eq, "refl");
    let n_eq_rec = arena.intern_name_str(n_eq, "rec");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let lv = arena.intern_level(LevelNode::Param(n_v));
    let sort_u = arena.intern_sort(lu);
    let sort_v = arena.intern_sort(lv);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let b4 = arena.intern_bvar(4);

    let t_c = arena.intern_const(n_t, &[]);
    let t0_c = arena.intern_const(n_t0, &[]);
    let eq_u = arena.intern_const(n_eq, &[lu]);
    let refl_u = arena.intern_const(n_eq_refl, &[lu]);
    let eq_ty = {
        let p1 = arena.intern_forall(n_x, b1, prop, BinderInfo::Default);
        let p2 = arena.intern_forall(n_x, b0, p1, BinderInfo::Default);
        arena.intern_forall(n_x, sort_u, p2, BinderInfo::Default)
    };
    let refl_ty = {
        let e = mk_arena_apps(&mut arena, eq_u, &[b1, b0, b0]);
        let p1 = arena.intern_forall(n_x, b0, e, BinderInfo::Default);
        arena.intern_forall(n_x, sort_u, p1, BinderInfo::Default)
    };
    let eq_in_mot = mk_arena_apps(&mut arena, eq_u, &[b2, b1, b0]);
    let mot_ty = {
        let p1 = arena.intern_forall(n_x, eq_in_mot, sort_v, BinderInfo::Default);
        arena.intern_forall(n_x, b1, p1, BinderInfo::Default)
    };
    let refl_in_min = mk_arena_apps(&mut arena, refl_u, &[b2, b1]);
    let minor_ty = mk_arena_apps(&mut arena, b0, &[b1, refl_in_min]);
    let eq_major = mk_arena_apps(&mut arena, eq_u, &[b4, b3, b0]);
    let rec_ret = mk_arena_apps(&mut arena, b3, &[b1, b0]);
    let eq_rec_ty = {
        let p5 = arena.intern_forall(n_x, eq_major, rec_ret, BinderInfo::Default);
        let p4 = arena.intern_forall(n_x, b3, p5, BinderInfo::Default);
        let p3 = arena.intern_forall(n_x, minor_ty, p4, BinderInfo::Default);
        let p2 = arena.intern_forall(n_x, mot_ty, p3, BinderInfo::Default);
        let p1 = arena.intern_forall(n_x, b0, p2, BinderInfo::Default);
        arena.intern_forall(n_x, sort_u, p1, BinderInfo::Default)
    };
    let eq_rhs = {
        let l4 = arena.intern_lam(n_x, minor_ty, b0, BinderInfo::Default);
        let l3 = arena.intern_lam(n_x, mot_ty, l4, BinderInfo::Default);
        let l2 = arena.intern_lam(n_x, b0, l3, BinderInfo::Default);
        arena.intern_lam(n_x, sort_u, l2, BinderInfo::Default)
    };

    let eq_1 = arena.intern_const(n_eq, &[l1]);
    let eq_rec_1_1 = arena.intern_const(n_eq_rec, &[l1, l1]);
    let eq_t_t0_b0 = mk_arena_apps(&mut arena, eq_1, &[t_c, t0_c, b0]);
    let mot_in = arena.intern_lam(n_x, eq_t_t0_b0, t_c, BinderInfo::Default);
    let mot = arena.intern_lam(n_x, t_c, mot_in, BinderInfo::Default);

    let mut decls = vec![
        Decl::Axiom {
            name: n_t,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_t0,
            level_params: Box::new([]),
            ty: t_c,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_eq,
            level_params: Box::new([n_u]),
            ty: eq_ty,
            is_unsafe: false,
        },
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_eq_refl,
            level_params: Box::new([n_u]),
            ty: refl_ty,
            indep_ind: n_eq,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_eq_rec,
            level_params: Box::new([n_v, n_u]),
            ty: eq_rec_ty,
            all: Box::new([n_eq]),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([crate::types::RecursorRule {
                ctor: n_eq_refl,
                nfields: 0,
                rhs: eq_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }),
    ];

    // Build a 200-deep nested K-like `Eq.rec` chain:
    // `h_k : Eq T t0 e_{k-1}` and `e_k = Eq.rec T t0 mot t0 e_{k-1} h_k`.
    // Evaluating `e_k` enters `whnf -> try_k_like_reduction -> is_def_eq(e_{k-1}, t0) -> ...`
    // adding 2 reentry frames per level (200 levels => 400 > MAX_REENTRY_DEPTH).
    let mut chain = vec![t0_c];
    for k in 1..=200u32 {
        let prev = *chain.last().unwrap();
        let hk_name = arena.intern_name_num(NameId::ANONYMOUS, k as u64);
        let hk_ty = mk_arena_apps(&mut arena, eq_1, &[t_c, t0_c, prev]);
        decls.push(Decl::Axiom {
            name: hk_name,
            level_params: Box::new([]),
            ty: hk_ty,
            is_unsafe: false,
        });
        let hk_c = arena.intern_const(hk_name, &[]);
        let rec_app = mk_arena_apps(&mut arena, eq_rec_1_1, &[t_c, t0_c, mot, t0_c, prev, hk_c]);
        chain.push(rec_app);
    }

    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    // Shallow nesting (depth 5 => ~10 reentry frames) must succeed cleanly!
    assert_eq!(whnf(&env, &mut tc, chain[5]).unwrap(), t0_c);

    // Deep nesting (depth 200 => ~400 reentry frames > MAX_REENTRY_DEPTH) must fail cleanly
    // with `REENTRY_LIMIT` instead of overflowing the OS stack!
    let err = whnf(&env, &mut tc, chain[200])
        .expect_err("deep whnf<->defeq reentry chain must return Err(REENTRY_LIMIT)");
    assert_eq!(err.code, "REENTRY_LIMIT", "err={err:?}");

    // After error unwind, RAII guard must restore reentry_depth so subsequent calls succeed.
    assert_eq!(whnf(&env, &mut tc, chain[5]).unwrap(), t0_c);
}

#[test]
fn issue270_fast_beta_whnf_invalid_expr_ids_no_panic() {
    use crate::types::ExprHot;

    let mut arena = GlobalArena::new();
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let prop = arena.intern_sort(LevelId::ZERO);
    let f_c = arena.intern_const(n_f, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let f_b0 = arena.intern_app(f_c, b0);
    let lam1 = arena.intern_lam(n_x, prop, f_b0, BinderInfo::Default);
    let f_b1_b0 = mk_arena_apps(&mut arena, f_c, &[b1, b0]);
    let lam2_in = arena.intern_lam(n_x, prop, f_b1_b0, BinderInfo::Default);
    let lam2 = arena.intern_lam(n_x, prop, lam2_in, BinderInfo::Default);

    let push_raw = |a: &mut GlobalArena, hot: ExprHot| -> ExprId {
        let id = ExprId(a.expr_hot.len() as u32);
        a.expr_hot.push(hot);
        id
    };

    // Case A: single-arg beta with invalid App.b (`ExprId(999_999)`).
    let bad_app1 = push_raw(
        &mut arena,
        ExprHot {
            tag: ExprTag::App,
            flags: 0,
            loose_bvar_range: 0,
            a: lam1.0,
            b: 999_999,
            c: 0,
        },
    );
    // Case B: multi-arg beta (`instantiate_bvars`) with invalid App.b.
    let app2_first = arena.intern_app(lam2, prop);
    let bad_app2 = push_raw(
        &mut arena,
        ExprHot {
            tag: ExprTag::App,
            flags: 0,
            loose_bvar_range: 0,
            a: app2_first.0,
            b: 999_999,
            c: 0,
        },
    );
    // Case C: `LetE` with invalid `val` (`LetE.b = 999_999`).
    let bad_let_val = push_raw(
        &mut arena,
        ExprHot {
            tag: ExprTag::LetE,
            flags: 0,
            loose_bvar_range: 0,
            a: prop.0,
            b: 999_999,
            c: f_b0.0,
        },
    );
    // Case D: nested invalid `ExprId(999_999)` inside `body` (`f (App(999_999, #0))`).
    let bad_inner = push_raw(
        &mut arena,
        ExprHot {
            tag: ExprTag::App,
            flags: 0,
            loose_bvar_range: 1,
            a: 999_999,
            b: b0.0,
            c: 0,
        },
    );
    let f_bad_inner = push_raw(
        &mut arena,
        ExprHot {
            tag: ExprTag::App,
            flags: 0,
            loose_bvar_range: 1,
            a: f_c.0,
            b: bad_inner.0,
            c: 0,
        },
    );
    let lam_bad_body = arena.intern_lam(n_x, prop, f_bad_inner, BinderInfo::Default);
    let bad_nested_body_app = arena.intern_app(lam_bad_body, prop);
    // Case E: `LetE` with invalid `body` (`LetE.c = 999_999`).
    let bad_let_body = push_raw(
        &mut arena,
        ExprHot {
            tag: ExprTag::LetE,
            flags: 0,
            loose_bvar_range: 0,
            a: prop.0,
            b: prop.0,
            c: 999_999,
        },
    );
    // Case F: trailing invalid arg after peeled lambda (`((fun x => f x) Prop) 999_999`).
    let lam1_prop = arena.intern_app(lam1, prop);
    let bad_trailing_arg = push_raw(
        &mut arena,
        ExprHot {
            tag: ExprTag::App,
            flags: 0,
            loose_bvar_range: 0,
            a: lam1_prop.0,
            b: 999_999,
            c: 0,
        },
    );

    let env = KernelEnv::new(&arena);
    let mut tc = TcState::new(&arena);
    for (label, expr) in [
        ("bad_app1", bad_app1),
        ("bad_app2", bad_app2),
        ("bad_let_val", bad_let_val),
        ("bad_nested_body_app", bad_nested_body_app),
        ("bad_let_body", bad_let_body),
        ("bad_trailing_arg", bad_trailing_arg),
    ] {
        match whnf(&env, &mut tc, expr) {
            Err(err) => assert_eq!(err.code, "INVALID_EXPR", "{label}: err={err:?}"),
            Ok(ok) => panic!("{label}: expected Err(INVALID_EXPR), got Ok({ok:?})"),
        }
    }
}

#[test]
fn issue270_whnf_does_not_publish_session_cache_while_temp_inds_non_empty() {
    use crate::sched::session_cache::{ClosedExprId, MonotonicSessionCache};
    use crate::types::{DeclId, InductiveInfo};

    let mut arena = GlobalArena::new();
    let n_def = arena.intern_name_str(NameId::ANONYMOUS, "myPropDef");
    let n_tmp = arena.intern_name_str(NameId::ANONYMOUS, "TempInd");
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let d_def = arena.push_decl(Decl::Definition {
        name: n_def,
        level_params: Box::new([]),
        ty: type0,
        val: prop,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_def]),
    });
    let def_c = arena.intern_const(n_def, &[]);

    let cache = MonotonicSessionCache::new(&arena, 1024);
    let mut env = KernelEnv::new(&arena);
    env.registered.insert(n_def, d_def);
    env.session_cache = Some(&cache);
    let mut tc = TcState::new(&arena);
    tc.set_decl_context(1, DeclId(1));
    tc.temp_inds.insert(
        n_tmp,
        InductiveInfo {
            name: n_tmp,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_tmp]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        },
    );

    assert_eq!(whnf(&env, &mut tc, def_c).unwrap(), prop);
    let ce = ClosedExprId::try_from_arena(&arena, def_c).unwrap();
    assert!(
        cache.get_whnf(ce, DeclId(1)).is_none(),
        "whnf must NOT publish into MonotonicSessionCache while temp_inds is non-empty"
    );
}

#[test]
fn issue270_nat_beq_unfolds_when_bool_unregistered() {
    let mut arena = GlobalArena::new();
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_beq = arena.intern_name_str(n_nat, "beq");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_custom = arena.intern_name_str(NameId::ANONYMOUS, "CustomBool");
    let n_custom_true = arena.intern_name_str(n_custom, "yes");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let nat_c = arena.intern_const(n_nat, &[]);
    let custom_c = arena.intern_const(n_custom, &[]);
    let custom_true_c = arena.intern_const(n_custom_true, &[]);
    let nat_to_custom = arena.intern_forall(n_x, nat_c, custom_c, BinderInfo::Default);
    let nat2_to_custom = arena.intern_forall(n_x, nat_c, nat_to_custom, BinderInfo::Default);
    let beq_in = arena.intern_lam(n_x, nat_c, custom_true_c, BinderInfo::Default);
    let beq_val = arena.intern_lam(n_x, nat_c, beq_in, BinderInfo::Default);
    let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(n_x, nat_c, nat_to_nat, BinderInfo::Default);

    // Intentionally DO NOT declare/register `Bool`, `Bool.true`, or `Bool.false`!
    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_custom,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_custom_true,
            level_params: Box::new([]),
            ty: custom_c,
            is_unsafe: false,
        },
        Decl::Definition {
            name: n_beq,
            level_params: Box::new([]),
            ty: nat2_to_custom,
            val: beq_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_beq]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let beq_c = tc.pool.mk_const(n_beq, &[]);
    let add_c = tc.pool.mk_const(n_add, &[]);
    let lit1 = tc.pool.mk_nat_u64(1);
    let lit0 = tc.pool.mk_nat_u64(0);
    // 1. Direct literal args (ApplyConst path): must fall back to DeltaUnfold -> CustomBool.yes
    let beq_direct = mk_pool_apps(&mut tc.pool, beq_c, &[lit1, lit1]);
    assert_eq!(
        whnf(&env, &mut tc, beq_direct).unwrap(),
        custom_true_c,
        "Nat.beq with literal args must fall back to DeltaUnfold when Bool is unregistered"
    );
    // 2. Non-literal args reducing to literals (NatBinOp1 -> NatBinOp2 path):
    let add_0_1 = mk_pool_apps(&mut tc.pool, add_c, &[lit0, lit1]);
    let beq_eval = mk_pool_apps(&mut tc.pool, beq_c, &[add_0_1, add_0_1]);
    assert_eq!(
        whnf(&env, &mut tc, beq_eval).unwrap(),
        custom_true_c,
        "Nat.beq via NatBinOp2 must fall back to DeltaUnfold when Bool is unregistered"
    );
}

#[test]
fn issue270_whnf_core_never_writes_whnf_cache() {
    let mut arena = GlobalArena::new();
    let n_box = arena.intern_name_str(NameId::ANONYMOUS, "Box");
    let n_box_mk = arena.intern_name_str(n_box, "mk");
    let n_box_rec = arena.intern_name_str(n_box, "rec");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let n_id = arena.intern_name_str(NameId::ANONYMOUS, "myId");
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let sort_u = arena.intern_sort(lu);
    let box_c = arena.intern_const(n_box, &[]);
    let box_mk_c = arena.intern_const(n_box_mk, &[]);
    let f_c = arena.intern_const(n_f, &[]);
    let b0 = arena.intern_bvar(0);
    let id_ty = arena.intern_forall(n_x, box_c, box_c, BinderInfo::Default);
    let id_val = arena.intern_lam(n_x, box_c, b0, BinderInfo::Default);
    let mot_ty = arena.intern_forall(n_x, box_c, sort_u, BinderInfo::Default);
    // `Box.rec` with 0-field ctor `Box.mk : Box`, rule returns minor (`#0`).
    let rec_rhs = {
        let l1 = arena.intern_lam(n_x, type0, b0, BinderInfo::Default);
        arena.intern_lam(n_x, mot_ty, l1, BinderInfo::Default)
    };

    let decls = vec![
        Decl::Axiom {
            name: n_box,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        },
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_box_mk,
            level_params: Box::new([]),
            ty: box_c,
            indep_ind: n_box,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_box_rec,
            level_params: Box::new([n_u]),
            ty: type0,
            all: Box::new([n_box]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([crate::types::RecursorRule {
                ctor: n_box_mk,
                nfields: 0,
                rhs: rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: id_ty,
            is_unsafe: false,
        },
        Decl::Definition {
            name: n_id,
            level_params: Box::new([]),
            ty: id_ty,
            val: id_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_id]),
        },
    ];

    // `major = myId (myId (... (myId Box.mk)))` (24 nested closed Apps):
    // Under `whnf_core(Box.rec mot (f Box.mk) major)` (`mode == DeltaMode::Off`),
    // `RecursorMajor` temporarily enters `DeltaMode::Full`, inserting 24 closed Apps ->
    // `ConstLazy(Box.mk, EMPTY_SPINE)` into `ws.closed_memo`, and returns non-trivial `f Box.mk`.
    // `eval_and_readback_with_rollback_impl` must NOT harvest into `tc.scratch.whnf_cache`
    // when `mode != DeltaMode::Full`!
    let id_c = arena.intern_const(n_id, &[]);
    let mut major = box_mk_c;
    for _ in 0..24 {
        major = arena.intern_app(id_c, major);
    }
    let rec_c = arena.intern_const(n_box_rec, &[l1]);
    let mot = arena.intern_lam(n_x, box_c, box_c, BinderInfo::Default);
    let f_mk = arena.intern_app(f_c, box_mk_c);
    let root = mk_arena_apps(&mut arena, rec_c, &[mot, f_mk, major]);

    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    assert_eq!(whnf_core(&env, &mut tc, root).unwrap(), f_mk);
    assert!(
        tc.scratch.whnf_cache.is_empty(),
        "whnf_core (DeltaMode::Off) must NEVER write to tc.scratch.whnf_cache, got len={}",
        tc.scratch.whnf_cache.len()
    );
}

#[test]
fn issue270_partial_nat_binop_memoization_in_whnf_core_and_full() {
    let mut arena = GlobalArena::new();
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_rec = arena.intern_name_str(n_nat, "rec");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_h = arena.intern_name_str(NameId::ANONYMOUS, "h");
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let sort_u = arena.intern_sort(lu);
    let nat_c = arena.intern_const(n_nat, &[]);
    let b1 = arena.intern_bvar(1);
    let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(n_x, nat_c, nat_to_nat, BinderInfo::Default);
    let add_in = arena.intern_lam(n_x, nat_c, b1, BinderInfo::Default);
    let add_body = arena.intern_lam(n_x, nat_c, add_in, BinderInfo::Default);
    let mot_ty = arena.intern_forall(n_x, nat_c, sort_u, BinderInfo::Default);
    let rec_rhs_zero = {
        let l2 = arena.intern_lam(n_x, type0, b1, BinderInfo::Default);
        let l1 = arena.intern_lam(n_x, type0, l2, BinderInfo::Default);
        arena.intern_lam(n_x, mot_ty, l1, BinderInfo::Default)
    };
    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        },
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            indep_ind: n_nat,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_succ,
            level_params: Box::new([]),
            ty: nat_to_nat,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_rec,
            level_params: Box::new([n_u]),
            ty: type0,
            all: Box::new([n_nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([crate::types::RecursorRule {
                ctor: n_zero,
                nfields: 0,
                rhs: rec_rhs_zero,
            }]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            val: add_body,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_add]),
        },
        Decl::Axiom {
            name: n_h,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    // 1. In `DeltaMode::Full`, `let f := Nat.add` used first as `f 0 0` (native eval via
    //    pending spine on MemoFVar) and then returned bare as `f` must STILL delta-unfold `f`
    //    to `add_body` (must NOT poison `fvar_memo` with un-unfolded `ConstLazy(Nat.add)`!).
    let add_c = tc.pool.mk_const(n_add, &[]);
    let f_fv = tc
        .local_ctx
        .push_let(nat2_to_nat, add_c, BinderInfo::Default);
    let f_e = tc.pool.mk_fvar(f_fv);
    let lit0 = tc.pool.mk_nat_u64(0);
    let f_0_0 = mk_pool_apps(&mut tc.pool, f_e, &[lit0, lit0]);
    let rec_c = tc.pool.mk_const(n_rec, &[l1]);
    let mot = tc.pool.mk_lam(n_x, nat_c, nat2_to_nat, BinderInfo::Default);
    let rec_expr = mk_pool_apps(&mut tc.pool, rec_c, &[mot, f_e, f_e, f_0_0]);
    assert_eq!(
        whnf(&env, &mut tc, rec_expr).unwrap(),
        add_body,
        "bare `f` returned after `f 0 0` must still delta-unfold in DeltaMode::Full"
    );

    // 2. In `DeltaMode::Off`, `MemoFVar` MUST memoize partial `Nat.add 1`!
    let lit1 = tc.pool.mk_nat_u64(1);
    let partial_add = tc.pool.mk_app(add_c, lit1);
    let v0_fv = tc
        .local_ctx
        .push_let(nat_to_nat, partial_add, BinderInfo::Default);
    let v0_e = tc.pool.mk_fvar(v0_fv);
    let mut ws = WhnfEvalScratch::new();
    let initial_state = EvalState::EvalExpr {
        expr: v0_e,
        env: EMPTY_ENV,
        env_len: 0,
        lsubst: EMPTY_LEVEL_SUBST,
        spine: EMPTY_SPINE,
        spine_len: 0,
    };
    let _ = eval_state_to_val::<false>(
        &env,
        &mut tc,
        DeltaMode::Off,
        initial_state,
        false,
        None,
        &mut ws,
        None,
    )
    .unwrap();
    assert!(
        ws.fvar_memo
            .get(&fvar_memo_key(v0_fv, DeltaMode::Off))
            .is_some(),
        "DeltaMode::Off must memoize partial Nat.add 1 in fvar_memo"
    );
}

#[test]
fn issue270_polymorphic_reduction_loop_bounds_level_buf() {
    let mut arena = GlobalArena::new();
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_v = arena.intern_name_str(NameId::ANONYMOUS, "v");
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_rec = arena.intern_name_str(n_nat, "rec");
    let n_step = arena.intern_name_str(NameId::ANONYMOUS, "polyStep");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let sort_u = arena.intern_sort(lu);
    let nat_c = arena.intern_const(n_nat, &[]);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
    let step_ty = arena.intern_forall(n_x, sort_u, sort_u, BinderInfo::Default);
    let step_val = arena.intern_lam(n_x, sort_u, b0, BinderInfo::Default);
    let mot_ty = arena.intern_forall(n_x, nat_c, sort_u, BinderInfo::Default);
    let rec_c_u = arena.intern_const(n_rec, &[lu]);
    let rec_rhs_zero = {
        let l2 = arena.intern_lam(n_x, type0, b1, BinderInfo::Default);
        let l1 = arena.intern_lam(n_x, type0, l2, BinderInfo::Default);
        arena.intern_lam(n_x, mot_ty, l1, BinderInfo::Default)
    };
    let ih = mk_arena_apps(&mut arena, rec_c_u, &[b3, b2, b1, b0]);
    let succ_body = mk_arena_apps(&mut arena, b1, &[b0, ih]);
    let rec_rhs_succ = {
        let l3 = arena.intern_lam(n_x, nat_c, succ_body, BinderInfo::Default);
        let l2 = arena.intern_lam(n_x, type0, l3, BinderInfo::Default);
        let l1 = arena.intern_lam(n_x, type0, l2, BinderInfo::Default);
        arena.intern_lam(n_x, mot_ty, l1, BinderInfo::Default)
    };

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        },
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_zero,
            level_params: Box::new([]),
            ty: nat_c,
            indep_ind: n_nat,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }),
        Decl::Constructor(crate::types::ConstructorInfo {
            name: n_succ,
            level_params: Box::new([]),
            ty: nat_to_nat,
            indep_ind: n_nat,
            cidx: 1,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }),
        Decl::Recursor(RecursorInfo {
            name: n_rec,
            level_params: Box::new([n_u]),
            ty: type0,
            all: Box::new([n_nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                crate::types::RecursorRule {
                    ctor: n_zero,
                    nfields: 0,
                    rhs: rec_rhs_zero,
                },
                crate::types::RecursorRule {
                    ctor: n_succ,
                    nfields: 1,
                    rhs: rec_rhs_succ,
                },
            ]),
            k: false,
            is_unsafe: false,
        }),
        Decl::Definition {
            name: n_step,
            level_params: Box::new([n_u, n_v]),
            ty: step_ty,
            val: step_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_step]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let l2 = tc.pool.levels.mk_succ(l1);
    let type1 = tc.pool.mk_sort(l2);
    let prop = tc.pool.mk_sort(LevelId::ZERO);
    let rec_2 = tc.pool.mk_const(n_rec, &[l2]);
    let step_2_1 = tc.pool.mk_const(n_step, &[l2, l1]);
    let mot = tc.pool.mk_lam(n_x, nat_c, type1, BinderInfo::Default);
    let step_ih = tc.pool.mk_app(step_2_1, b0);
    let minor_in = tc.pool.mk_lam(n_x, type1, step_ih, BinderInfo::Default);
    let minor_succ = tc.pool.mk_lam(n_x, nat_c, minor_in, BinderInfo::Default);
    let iters = tc.pool.mk_nat_u64(40_000);
    let root = mk_pool_apps(&mut tc.pool, rec_2, &[mot, prop, minor_succ, iters]);

    let prefix = [LevelId(777), LevelId(888)];
    tc.scratch.level_buf.extend_from_slice(&prefix);
    let prefix_len = tc.scratch.level_buf.len();

    let val = eval_to_val(&env, &mut tc, DeltaMode::Full, root, false).unwrap();
    assert!(matches!(*tc.nbe.get_val(val), NbeVal::Sort(LevelId::ZERO)));
    assert_eq!(&tc.scratch.level_buf[..prefix_len], &prefix);
    assert!(
        tc.scratch.level_buf.len() < 120_000,
        "level_buf grew unboundedly during polymorphic loop: len={}",
        tc.scratch.level_buf.len()
    );
}

#[test]
fn issue270_nat_pow_cap_exceeded_stays_stuck_without_unfold_or_double_eval() {
    let mut arena = GlobalArena::new();
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_pow = arena.intern_name_str(n_nat, "pow");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_sentinel = arena.intern_name_str(NameId::ANONYMOUS, "sentinelNat");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let nat_c = arena.intern_const(n_nat, &[]);
    let sentinel_c = arena.intern_const(n_sentinel, &[]);
    let nat_to_nat = arena.intern_forall(n_x, nat_c, nat_c, BinderInfo::Default);
    let nat2_to_nat = arena.intern_forall(n_x, nat_c, nat_to_nat, BinderInfo::Default);
    let pow_in = arena.intern_lam(n_x, nat_c, sentinel_c, BinderInfo::Default);
    let pow_body = arena.intern_lam(n_x, nat_c, pow_in, BinderInfo::Default);

    let decls = vec![
        Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_add,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            is_unsafe: false,
        },
        Decl::Axiom {
            name: n_sentinel,
            level_params: Box::new([]),
            ty: nat_c,
            is_unsafe: false,
        },
        // Register `Nat.pow` as a `Definition` with sentinel body: if `CapExceeded` ever fell
        // back to `DeltaUnfold`, `whnf` would return `sentinelNat` instead of staying stuck!
        Decl::Definition {
            name: n_pow,
            level_params: Box::new([]),
            ty: nat2_to_nat,
            val: pow_body,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pow]),
        },
    ];
    let arena = finalize_arena(arena, decls);
    let (env, mut tc) = setup_env(&arena);

    let pow_c = tc.pool.mk_const(n_pow, &[]);
    let add_c = tc.pool.mk_const(n_add, &[]);
    let lit3 = tc.pool.mk_nat_u64(3);
    let lit1 = tc.pool.mk_nat_u64(1);
    let lit2 = tc.pool.mk_nat_u64(2);
    let exp_over_cap = tc.pool.mk_nat_u64(11_000_000);
    let exp_a = tc.pool.mk_nat_u64(5_000_000);
    let exp_b = tc.pool.mk_nat_u64(6_000_000);

    // 1. Direct literal args (`ApplyConst` path): `3 ^ 11_000_000` exceeds 16M-bit cap.
    //    Must immediately return stuck `Nat.pow 3 11_000_000` without falling through to
    //    `NatBinOp1/NatBinOp2` (no double eval) and without `DeltaUnfold` to `sentinelNat`.
    let pow_direct = mk_pool_apps(&mut tc.pool, pow_c, &[lit3, exp_over_cap]);
    let res_direct = whnf(&env, &mut tc, pow_direct).unwrap();
    assert_eq!(
        res_direct, pow_direct,
        "ApplyConst CapExceeded must stay stuck without delta-unfolding"
    );

    // 2. Non-literal args (`NatBinOp1 -> NatBinOp2` path): `Nat.pow (1 + 2) (5M + 6M)`.
    let base_expr = mk_pool_apps(&mut tc.pool, add_c, &[lit1, lit2]);
    let exp_expr = mk_pool_apps(&mut tc.pool, add_c, &[exp_a, exp_b]);
    let pow_indirect = mk_pool_apps(&mut tc.pool, pow_c, &[base_expr, exp_expr]);
    let res_indirect = whnf(&env, &mut tc, pow_indirect).unwrap();
    assert_eq!(
        res_indirect, pow_direct,
        "NatBinOp2 CapExceeded must stay stuck with reduced args and NOT delta-unfold"
    );
}

#[test]
fn canonicalize_val_guards_has_fvar_thunks_and_closures() {
    let mut arena = GlobalArena::new();
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let prop = arena.intern_sort(LevelId::ZERO);
    let f_c = arena.intern_const(n_f, &[]);
    let f_ty = arena.intern_forall(n_x, prop, prop, BinderInfo::Default);
    let arena = finalize_arena(
        arena,
        vec![Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: f_ty,
            is_unsafe: false,
        }],
    );
    let (_env, mut tc) = setup_env(&arena);

    let fv = tc.local_ctx.push_local(prop, BinderInfo::Default);
    let fv_e = tc.pool.mk_fvar(fv);
    let app_fv = tc.pool.mk_app(f_c, fv_e);
    let app_closed = tc.pool.mk_app(f_c, prop);

    // 1. Thunk with `loose_bvar_range == 0` containing an FVar must NOT collapse to `ClosedThunk`.
    let fv_thunk = intern_val(
        &mut tc,
        NbeVal::Thunk {
            expr: app_fv,
            env: EMPTY_ENV,
            lsubst: EMPTY_LEVEL_SUBST,
            alloc_delta: DeltaMode::Off,
        },
    );
    assert_eq!(
        fast_decl::canonicalize_val_leaf(&tc, fv_thunk),
        SmallValLeaf::Val(fv_thunk)
    );
    assert_eq!(
        fast_decl::canonicalize_val_key(&mut tc, fv_thunk),
        SmallValKey::Leaf(SmallValLeaf::Val(fv_thunk))
    );

    // Control: truly closed thunk without FVar still canonicalizes to `ClosedThunk`.
    let closed_thunk = intern_val(
        &mut tc,
        NbeVal::Thunk {
            expr: app_closed,
            env: EMPTY_ENV,
            lsubst: EMPTY_LEVEL_SUBST,
            alloc_delta: DeltaMode::Off,
        },
    );
    assert_eq!(
        fast_decl::canonicalize_val_leaf(&tc, closed_thunk),
        SmallValLeaf::ClosedThunk(app_closed, EMPTY_LEVEL_SUBST)
    );

    // 2. Closure (`Lam` / `Pi`) containing an FVar with 0 used BVars must NOT collapse to `Closure0`.
    let lam_fv = tc.pool.mk_lam(n_x, prop, app_fv, BinderInfo::Default);
    let lam_fv_val = intern_val(
        &mut tc,
        NbeVal::Lam {
            expr: lam_fv,
            env: EMPTY_ENV,
            lsubst: EMPTY_LEVEL_SUBST,
        },
    );
    assert_eq!(
        fast_decl::canonicalize_val_key(&mut tc, lam_fv_val),
        SmallValKey::Leaf(SmallValLeaf::Val(lam_fv_val))
    );

    // Control: FVar-free closure with 0 used BVars still canonicalizes to `Closure0`.
    let lam_closed = tc.pool.mk_lam(n_x, prop, app_closed, BinderInfo::Default);
    let lam_closed_val = intern_val(
        &mut tc,
        NbeVal::Lam {
            expr: lam_closed,
            env: EMPTY_ENV,
            lsubst: EMPTY_LEVEL_SUBST,
        },
    );
    assert_eq!(
        fast_decl::canonicalize_val_key(&mut tc, lam_closed_val),
        SmallValKey::Closure0(0, lam_closed, EMPTY_LEVEL_SUBST)
    );

    tc.local_ctx.pop_to(0);
}

#[test]
fn intern_marks_isolate_neighbors_across_gc_and_generation_wrap() {
    let mut tables = NbeInternTables::new();
    for id in [0, 1, 30, 31, 32, 63, 64, 65_537] {
        tables.mark_val_interned(ValId(id));
        tables.mark_env_interned(EnvId(id));
        tables.mark_spine_interned(SpineId(id));
    }
    for id in [0, 1, 30, 31, 32, 63, 64, 65_537] {
        assert!(tables.is_val_interned(ValId(id)));
        assert!(tables.is_env_interned(EnvId(id)));
        assert!(tables.is_spine_interned(SpineId(id)));
    }
    tables.clear_o1();
    tables.mark_val_interned(ValId(31));
    tables.mark_spine_interned(SpineId(30));
    tables.mark_env_interned(EnvId(0));
    for id in 0..=64 {
        assert_eq!(tables.is_val_interned(ValId(id)), id == 31);
        assert_eq!(tables.is_spine_interned(SpineId(id)), id == 30);
        assert_eq!(tables.is_env_interned(EnvId(id)), id == 0);
    }

    // The distant block still has stamp 1. A counter wrap must retire it.
    tables.intern_gen = u32::MAX;
    tables.clear_o1();
    assert_eq!(tables.intern_gen, 1);
    assert!(!tables.is_val_interned(ValId(65_537)));
    assert!(!tables.is_env_interned(EnvId(65_537)));
    assert!(!tables.is_spine_interned(SpineId(65_537)));
    tables.mark_env_interned(EMPTY_ENV);
    tables.mark_spine_interned(EMPTY_SPINE);
    assert!(tables.is_env_interned(EMPTY_ENV));
    assert!(tables.is_spine_interned(EMPTY_SPINE));
    tables.shrink_if_bloated();
    assert!(tables.val_marks.blocks.is_empty());
    assert!(tables.env_marks.blocks.is_empty());
    assert!(tables.spine_marks.blocks.is_empty());
}

fn dec13_set_nat_rec_metadata(
    env: &mut KernelEnv<'_>,
    n_nat: NameId,
    n_zero: NameId,
    n_succ: NameId,
    l1: LevelId,
) {
    env.ind_metas.insert(
        n_nat,
        crate::kernel::inductive::InductiveMetadata {
            name: n_nat,
            level_params: Box::new([]),
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
            num_params: 0,
            num_indices: 0,
            num_nested: 0,
            result_level: l1,
            is_rec: true,
            is_reflexive: false,
            is_prop: false,
            can_elim_to_type: true,
            is_k: false,
            is_unsafe: false,
            structure_eta: crate::kernel::inductive::StructureEtaInfo {
                eligible: false,
                ctor_name: None,
                num_params: 0,
                num_fields: 0,
                is_unit_like: false,
            },
        },
    );
}

fn dec13_nat_rec_fixture() -> GlobalArena {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let sort1 = arena.intern_sort(l1);
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_rec = arena.intern_name_str(n_nat, "rec");
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let nat_c = arena.intern_const(n_nat, &[]);
    let nat_to_nat = arena.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let mot_ty = arena.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
    let rec_u = arena.intern_const(n_rec, &[lu]);

    // Rule zero: λ motive z s => z
    let rhs_zero_1 = arena.intern_lam(nx, nat_c, b1, BinderInfo::Default);
    let rhs_zero_2 = arena.intern_lam(nx, nat_c, rhs_zero_1, BinderInfo::Default);
    let rhs_zero = arena.intern_lam(nx, mot_ty, rhs_zero_2, BinderInfo::Default);

    // Rule succ: λ motive z s n => s n (Nat.rec.{u} motive z s n)
    let r1 = arena.intern_app(rec_u, b3);
    let r2 = arena.intern_app(r1, b2);
    let r3 = arena.intern_app(r2, b1);
    let r4 = arena.intern_app(r3, b0);
    let s_n = arena.intern_app(b1, b0);
    let s_n_ih = arena.intern_app(s_n, r4);
    let rhs_succ_1 = arena.intern_lam(nx, nat_c, s_n_ih, BinderInfo::Default);
    let rhs_succ_2 = arena.intern_lam(nx, nat_c, rhs_succ_1, BinderInfo::Default);
    let rhs_succ_3 = arena.intern_lam(nx, nat_c, rhs_succ_2, BinderInfo::Default);
    let rhs_succ = arena.intern_lam(nx, mot_ty, rhs_succ_3, BinderInfo::Default);

    let rec_ty = arena.intern_forall(nx, mot_ty, nat_c, BinderInfo::Default);

    finalize_arena(
        arena,
        vec![
            Decl::Inductive(crate::types::InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort1,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }),
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_zero,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }),
            Decl::Constructor(crate::types::ConstructorInfo {
                name: n_succ,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }),
            Decl::Recursor(RecursorInfo {
                name: n_rec,
                level_params: Box::new([nu]),
                ty: rec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    crate::types::RecursorRule {
                        ctor: n_zero,
                        nfields: 0,
                        rhs: rhs_zero,
                    },
                    crate::types::RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: rhs_succ,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }),
        ],
    )
}

#[test]
fn level_subst_rollback_keeps_outer_ids_and_discards_recycled_ids() {
    let mut store = NbeLevelStore::new();
    let p = store.intern_levels(&[LevelId(1)]);
    let a = store.intern_levels(&[LevelId(2)]);
    let b = store.intern_levels(&[LevelId(3)]);
    let outer = store.mark();
    let first = store.intern_subst(p, a);
    let nested = store.mark();
    let second = store.intern_subst(p, b);
    store.rollback(nested);
    assert_eq!(store.intern_subst(p, a), first);
    assert_eq!(store.intern_subst(p, b), second);
    store.rollback(outer);
    assert!(store.subst_intern.is_empty());
    assert_eq!(store.intern_subst(p, b), first);
    assert_eq!(store.get_subst(first), (p, b));
    assert_eq!(store.intern_subst(p, a), second);
    assert_eq!(store.get_subst(second), (p, a));
}

#[test]
fn reintern_closure_keeps_used_slots_under_binders_and_open_tail() {
    let arena = GlobalArena::new();
    let (env, mut tc) = setup_env(&arena);
    let mut captured = EMPTY_ENV;
    for len in 1..=65 {
        let val = tc.nbe.alloc_val(NbeVal::LitNatSmall(len as u64));
        captured = tc.nbe.alloc_env(NbeEnvFrame {
            val,
            prev: captured,
            len,
        });
    }
    let b0 = tc.pool.mk_bvar(0);
    let b2 = tc.pool.mk_bvar(2);
    let b3 = tc.pool.mk_bvar(3);
    let body = tc.pool.mk_app(b3, b0);
    let lam = tc
        .pool
        .mk_lam(NameId::ANONYMOUS, b0, body, BinderInfo::Default);
    let pi = tc
        .pool
        .mk_forall(NameId::ANONYMOUS, b0, body, BinderInfo::Default);
    let app = tc.pool.mk_app(b2, b0);
    let lsubst = EMPTY_LEVEL_SUBST;
    let thunk = |expr| NbeVal::Thunk {
        expr,
        env: captured,
        lsubst,
        alloc_delta: DeltaMode::Full,
    };
    let mut short = captured;
    while compute_env_len(&tc, short) > 2 {
        short = tc.nbe.get_env(short).prev;
    }
    for (value, expected_len) in [
        (
            NbeVal::Lam {
                expr: lam,
                env: captured,
                lsubst,
            },
            3,
        ),
        (
            NbeVal::Pi {
                expr: pi,
                env: captured,
                lsubst,
            },
            3,
        ),
        (thunk(app), 3),
        (
            NbeVal::Thunk {
                expr: b3,
                env: short,
                lsubst,
                alloc_delta: DeltaMode::Full,
            },
            2,
        ),
        (thunk(tc.pool.mk_bvar(63)), 64),
        (thunk(tc.pool.mk_bvar(64)), 65),
        (thunk(tc.pool.mk_bvar(66)), 65),
        (thunk(tc.pool.mk_nat_u64(2)), 0),
    ] {
        let original = tc.nbe.alloc_val(value);
        let before = readback_val(&env, &mut tc, original).unwrap();
        let mapped = reintern_val_dag(&mut tc, original);
        assert_eq!(readback_val(&env, &mut tc, mapped).unwrap(), before);
        let (NbeVal::Lam { env, .. }
        | NbeVal::Pi { env, .. }
        | NbeVal::Thunk {
            env,
            alloc_delta: DeltaMode::Off,
            ..
        }) = *tc.nbe.get_val(mapped)
        else {
            panic!("wrong closure kind or delta mode");
        };
        assert_eq!(compute_env_len(&tc, env), expected_len);
    }
}

#[test]
fn nat_cases_literal_matches_generic_reduction_and_preserves_trailing_args() {
    let mut arena = dec13_nat_rec_fixture();
    let nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let rec = arena.intern_name_str(nat, "rec");
    let wrapper = arena.intern_name_str(NameId::ANONYMOUS, "switch");
    let x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let level = arena.intern_level(LevelNode::Param(u));
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let nat_ty = arena.intern_const(nat, &[]);
    let arrow = arena.intern_forall(x, nat_ty, nat_ty, BinderInfo::Default);
    let motive = arena.intern_lam(x, nat_ty, arrow, BinderInfo::Default);
    let b = [0, 1, 2, 3].map(|i| arena.intern_bvar(i));
    let zero = arena.intern_lam(x, nat_ty, b[0], BinderInfo::Default);
    let pred = arena.intern_lam(x, nat_ty, b[1], BinderInfo::Default);
    let succ = arena.intern_lam(x, nat_ty, pred, BinderInfo::Default);
    let mut make_body = |arg| {
        let call = arena.intern_app(b[2], arg);
        let inner = arena.intern_lam(x, nat_ty, call, BinderInfo::Default);
        let step = arena.intern_lam(x, nat_ty, inner, BinderInfo::Default);
        let r = arena.intern_const(rec, &[level]);
        [b[3], b[1], step, b[2]]
            .into_iter()
            .fold(r, |f, a| arena.intern_app(f, a))
    };
    let body = make_body(b[1]);
    let uses_ih = make_body(b[0]);
    let val = (0..4).fold(body, |e, _| {
        arena.intern_lam(x, nat_ty, e, BinderInfo::Default)
    });
    arena.push_decl(Decl::Definition {
        name: wrapper,
        level_params: Box::new([u]),
        ty: arrow,
        val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrapper]),
    });
    let (mut env, mut tc) = setup_env(&arena);
    assert_eq!(nat_cases_rec_name(&tc.pool, uses_ih, &[u]), None);
    assert_eq!(nat_cases_rec_name(&tc.pool, body, &[x]), None);
    let did = env.get_registered(tc.decl_cutoff, wrapper).unwrap();
    let fast = get_or_analyze_fast_decl(&env, &mut tc, did, &[u], val);
    let mut generic = fast;
    let FastDecl::PeeledBody { nat_cases, .. } = &mut generic else {
        panic!()
    };
    assert_eq!(nat_cases.take(), Some(rec));
    let levels = tc.scratch.nbe_levels.intern_levels(&[l1]);
    let mut ws = WhnfEvalScratch::new();
    for n in [0, 1, 37, u64::MAX] {
        let lit = tc.pool.mk_nat_u64(n);
        let tail = tc.pool.mk_nat_u64(42);
        let mut spine = EMPTY_SPINE;
        for expr in [tail, succ, zero, lit, motive] {
            let arg = intern_expr_to_val(&env, &mut tc, expr).unwrap();
            spine = tc.nbe.alloc_spine(NbeSpine { arg, prev: spine });
        }
        let mut allocations = Vec::new();
        for plan in [fast, generic] {
            let slot = tc.scratch.nbe_fast_cache.decl_index[did.0 as usize] as usize - 1;
            tc.scratch.nbe_fast_cache.decls[slot] = plan;
            let before = tc.nbe.allocations();
            let state = EvalState::ApplyConst {
                name: wrapper,
                const_ls: levels,
                spine,
                spine_len: 5,
            };
            let result = eval_state_to_val::<false>(
                &env,
                &mut tc,
                DeltaMode::Full,
                state,
                false,
                None,
                &mut ws,
                None,
            )
            .unwrap();
            let expected = if n == 0 { 42 } else { n - 1 };
            assert!(matches!(tc.nbe.get_val(result), NbeVal::LitNatSmall(v) if *v == expected));
            allocations.push(tc.nbe.allocations() - before);
            ws.clear_o1();
        }
        assert!(allocations[0] < allocations[1]);
        assert!(try_nat_cases(&KernelEnv::new(&arena), &mut tc, rec, spine, 5).is_none());
    }

    // Matching constructor names do not authorize a forged computation rule.
    let mut forged = env.get_rec(tc.decl_cutoff, rec).unwrap().clone();
    forged.rules[1].rhs = forged.rules[0].rhs;
    env.recs.insert(rec, forged);
    let mut tc = TcState::new(&arena);
    let mut spine = EMPTY_SPINE;
    for n in [0, 0, 37, 0] {
        let arg = tc.nbe.alloc_val(NbeVal::LitNatSmall(n));
        spine = tc.nbe.alloc_spine(NbeSpine { arg, prev: spine });
    }
    assert!(try_nat_cases(&env, &mut tc, rec, spine, 4).is_none());
}

#[test]
fn symbolic_large_subtraction_preserves_operands_and_trailing_spine() {
    let mut arena = dec13_nat_rec_fixture();
    let anon = NameId::ANONYMOUS;
    let nat = arena.intern_name_str(anon, "Nat");
    let n_zero = arena.intern_name_str(nat, "zero");
    let n_succ = arena.intern_name_str(nat, "succ");
    let n_rec = arena.intern_name_str(nat, "rec");
    let u = arena.intern_name_str(anon, "u");
    let lu = arena.intern_level(LevelNode::Param(u));
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let max = arena.intern_level(LevelNode::Max(l1, lu));
    let sub = arena.intern_name_str(nat, "sub");
    let brec = arena.intern_name_str(nat, "brecOn");
    let go = arena.intern_name_str(brec, "go");
    let step = arena.intern_name_str(sub, "_f");
    let pred = arena.intern_name_str(nat, "pred");
    let mul = arena.intern_name_str(nat, "mul");
    let matcher = arena.intern_name_str(mul, "match_1");
    let prod = arena.intern_name_str(anon, "PProd");
    let nat_c = arena.intern_const(nat, &[]);
    let sub_c = arena.intern_const(sub, &[]);
    let rec_c = arena.intern_const(n_rec, &[max]);
    let go_c = arena.intern_const(go, &[lu]);
    let brec_c = arena.intern_const(brec, &[l1]);
    let step_c = arena.intern_const(step, &[]);
    let pred_c = arena.intern_const(pred, &[]);
    let matcher_c = arena.intern_const(matcher, &[l1]);
    let zero = arena.intern_const(n_zero, &[]);
    let [b0, b1, b2] = [0, 1, 2].map(|i| arena.intern_bvar(i));
    let lam = |ar: &mut GlobalArena, arity, body| {
        (0..arity).fold(body, |b, _| {
            ar.intern_lam(anon, nat_c, b, BinderInfo::Default)
        })
    };
    let ignore = lam(&mut arena, 1, zero);
    let pair = arena.intern_name_str(prod, "mk");
    let v = arena.intern_name_str(anon, "v");
    arena.push_decl(Decl::Constructor(crate::types::ConstructorInfo {
        name: pair,
        level_params: Box::new([u, v]),
        ty: nat_c,
        indep_ind: prod,
        cidx: 0,
        num_params: 2,
        num_fields: 2,
        is_unsafe: false,
    }));
    let pair_c = arena.intern_const(pair, &[lu, max]);
    let succ_c = arena.intern_const(n_succ, &[]);
    let sk = arena.intern_app(succ_c, b1);
    let call_f = mk_arena_apps(&mut arena, b2, &[sk, b0]);
    let pair_body = mk_arena_apps(&mut arena, pair_c, &[nat_c, nat_c, call_f, b0]);
    let minor = lam(&mut arena, 2, pair_body);
    let make_go = |ar: &mut GlobalArena, major| {
        let body = mk_arena_apps(ar, rec_c, &[nat_c, zero, minor, major]);
        lam(ar, 3, body)
    };
    let go_body = make_go(&mut arena, b1);
    let constant_major = make_go(&mut arena, zero);
    let call = mk_arena_apps(&mut arena, go_c, &[b2, b1, b0]);
    let proj = arena.intern_proj(prod, 0, call);
    let brec_body = lam(&mut arena, 3, proj);
    let fst = arena.intern_proj(prod, 0, b0);
    let previous = arena.intern_app(fst, b2);
    let pred_call = arena.intern_app(pred_c, previous);
    let succ_arm = lam(&mut arena, 3, pred_call);
    let match_call = mk_arena_apps(&mut arena, matcher_c, &[nat_c, b0, b2, zero, succ_arm, b1]);
    let step_body = lam(&mut arena, 3, match_call);
    let constant_step = lam(&mut arena, 3, zero);
    let sub_call = mk_arena_apps(&mut arena, brec_c, &[nat_c, b0, step_c, b1]);
    let sub_body = lam(&mut arena, 2, sub_call);
    let fake_sub = lam(&mut arena, 2, b1);
    let b3 = arena.intern_bvar(3);
    let b4 = arena.intern_bvar(4);
    let cases = arena.intern_name_str(nat, "casesOn");
    let pow = arena.intern_name_str(nat, "pow");
    let pow_match = arena.intern_name_str(pow, "match_1");
    let unit = arena.intern_name_str(anon, "Unit");
    let unit_val = arena.intern_name_str(unit, "unit");
    let unit_c = arena.intern_const(unit_val, &[]);
    let rec_u = arena.intern_const(n_rec, &[lu]);
    let cases_u = arena.intern_const(cases, &[lu]);
    let pow_c = arena.intern_const(pow_match, &[l1]);
    let pred_succ = lam(&mut arena, 1, b0);
    let pred_call = mk_arena_apps(&mut arena, pow_c, &[nat_c, b0, ignore, pred_succ]);
    let pred_val = lam(&mut arena, 1, pred_call);
    let pzero = arena.intern_app(b1, unit_c);
    let pcall = arena.intern_app(b1, b0);
    let psucc = lam(&mut arena, 1, pcall);
    let pbody = mk_arena_apps(&mut arena, cases_u, &[nat_c, b2, pzero, psucc]);
    let pow_val = lam(&mut arena, 4, pbody);
    let mzero = arena.intern_app(b1, b3);
    let mcall = mk_arena_apps(&mut arena, b1, &[b4, b0]);
    let msucc = lam(&mut arena, 1, mcall);
    let mbody = mk_arena_apps(&mut arena, cases_u, &[nat_c, b2, mzero, msucc]);
    let mul_val = lam(&mut arena, 5, mbody);
    let ccall = arena.intern_app(b2, b1);
    let cstep = lam(&mut arena, 2, ccall);
    let cbody = mk_arena_apps(&mut arena, rec_u, &[b3, b1, cstep, b2]);
    let cases_val = lam(&mut arena, 4, cbody);
    let mut fixture = |name, val, poly: bool| {
        let idx = arena.decls.len();
        arena.push_decl(Decl::Definition {
            name,
            level_params: if poly { Box::new([u]) } else { Box::new([]) },
            ty: nat_c,
            val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([name]),
        });
        idx
    };
    let cases_id = fixture(cases, cases_val, true);
    let pow_id = fixture(pow_match, pow_val, true);
    let pred_id = fixture(pred, pred_val, false);
    let mul_id = fixture(matcher, mul_val, true);
    let go_id = fixture(go, go_body, true);
    let brec_id = fixture(brec, brec_body, true);
    let step_id = fixture(step, step_body, false);
    let sub_id = fixture(sub, sub_body, false);
    {
        let (mut env, mut tc) = setup_env(&arena);
        assert!(!is_brec_sub(&env, &tc, sub));
        dec13_set_nat_rec_metadata(&mut env, nat, n_zero, n_succ, l1);
        assert!(is_brec_sub(&env, &tc, sub));
        let fv = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
        let a = tc.pool.mk_fvar(fv);
        let small = tc.pool.mk_nat_u64(7);
        let huge = tc.pool.mk_nat_u64(1 << 63);
        let big = tc.pool.mk_nat_big(&(BigUint::from(1u64) << 100usize));
        let just_over = tc.pool.mk_nat_u64(u32::MAX as u64 + 1);
        for n in [just_over, huge, big] {
            let wrapped = tc.pool.mk_let(anon, nat_c, n, b0, false);
            let e = mk_pool_apps(&mut tc.pool, sub_c, &[a, wrapped, small]);
            let expected = mk_pool_apps(&mut tc.pool, sub_c, &[a, n, small]);
            assert_eq!(whnf(&env, &mut tc, e).unwrap(), expected);
            let closed = mk_pool_apps(&mut tc.pool, sub_c, &[small, wrapped]);
            let zero = tc.pool.mk_nat_u64(0);
            assert_eq!(whnf(&env, &mut tc, closed).unwrap(), zero);
        }
        // Check the exact boundary without actually requesting four billion
        // predecessor frames from the evaluator.
        assert!(!exceeds_subtraction_spine(NatArg::Small(u32::MAX.into())));
        assert!(exceeds_subtraction_spine(NatArg::Small(1u64 << 32)));
        let constructors = std::mem::take(&mut env.ctors);
        assert!(!is_brec_sub(&env, &tc, sub));
        env.ctors = constructors;
        env.ctors.get_mut(&pair).unwrap().num_fields = 1;
        assert!(!is_brec_sub(&env, &tc, sub));
    }
    // Neither a recursive call with a different major nor a constant
    // step warrants deferring this application.
    for (idx, replacement) in [
        (pred_id, ignore),
        (cases_id, ignore),
        (pow_id, ignore),
        (mul_id, ignore),
        (go_id, constant_major),
        (brec_id, rec_c),
        (step_id, constant_step),
        (sub_id, fake_sub),
    ] {
        let Decl::Definition { val, .. } = &mut arena.decls[idx] else {
            panic!()
        };
        let saved = std::mem::replace(val, replacement);
        let (mut env, mut tc) = setup_env(&arena);
        dec13_set_nat_rec_metadata(&mut env, nat, n_zero, n_succ, l1);
        assert!(!is_brec_sub(&env, &tc, sub));
        if idx == sub_id {
            let fv = tc.local_ctx.push_local(nat_c, BinderInfo::Default);
            let a = tc.pool.mk_fvar(fv);
            let huge = tc.pool.mk_nat_u64(1 << 63);
            let e = mk_pool_apps(&mut tc.pool, sub_c, &[a, huge]);
            assert_eq!(whnf(&env, &mut tc, e).unwrap(), a);
        }
        drop(tc);
        drop(env);
        let Decl::Definition { val, .. } = &mut arena.decls[idx] else {
            panic!()
        };
        *val = saved;
    }
}

#[test]
fn repeated_open_recursors_preserve_the_major_and_bound_allocations() {
    let mut arena = dec13_nat_rec_fixture();
    let nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let name = arena.intern_name_str(nat, "rec");
    let ty = arena.intern_const(nat, &[]);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let mot = arena.intern_lam(NameId::ANONYMOUS, ty, ty, BinderInfo::Default);
    let b1 = arena.intern_bvar(1);
    let inner = arena.intern_lam(NameId::ANONYMOUS, ty, b1, BinderInfo::Default);
    let step = arena.intern_lam(NameId::ANONYMOUS, ty, inner, BinderInfo::Default);
    let (env, mut tc) = setup_env(&arena);
    let levels = tc.scratch.nbe_levels.intern_levels(&[l1]);
    let fv = tc.local_ctx.push_local(ty, BinderInfo::Default);
    let base = intern_val(
        &mut tc,
        NbeVal::NeutralFVar {
            fvar: fv,
            spine: EMPTY_SPINE,
        },
    );
    let z = intern_val(&mut tc, NbeVal::LitNatSmall(0));
    let m = intern_val(
        &mut tc,
        NbeVal::Lam {
            expr: mot,
            env: EMPTY_ENV,
            lsubst: EMPTY_LEVEL_SUBST,
        },
    );
    let s = intern_val(
        &mut tc,
        NbeVal::Lam {
            expr: step,
            env: EMPTY_ENV,
            lsubst: EMPTY_LEVEL_SUBST,
        },
    );
    let mut root = base;
    for _ in 0..512 {
        let mut spine = EMPTY_SPINE;
        for v in [root, s, z, m] {
            spine = intern_spine(&mut tc, v, spine);
        }
        root = intern_val(
            &mut tc,
            NbeVal::ConstLazy {
                name,
                levels,
                spine,
            },
        );
    }
    let start = tc.nbe.allocations();
    for _ in 0..512 {
        let ret = eval_val_to_whnf(&env, &mut tc, root, DeltaMode::Off, None, None).unwrap();
        let NbeVal::ConstLazy { name: c, spine, .. } = *tc.nbe.get_val(ret) else {
            panic!("expected a stuck recursor")
        };
        assert_eq!(name, c);
        root = spine_exact_len_get(&tc, spine, 4, 3).unwrap();
    }
    assert_eq!(root, base);
    assert!(tc.nbe.allocations() - start < 512 * 10);
    assert!(!tc.scratch.nbe_intern.stuck_chains.is_empty());
    tc.scratch.nbe_intern.clear_o1();
    assert!(tc.scratch.nbe_intern.stuck_chains.is_empty());
}

#[test]
fn blocked_major_does_not_bypass_reduction_or_invalid_universe_arity() {
    let mut arena = dec13_nat_rec_fixture();
    let nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let name = arena.intern_name_str(nat, "rec");
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let (env, mut tc) = setup_env(&arena);
    let levels = tc.scratch.nbe_levels.intern_levels(&[l1]);
    let z = intern_val(&mut tc, NbeVal::LitNatSmall(0));
    let mk = |tc: &mut TcState<'_>, major: ValId, ls: LevelSliceId| {
        let mut spine = EMPTY_SPINE;
        for v in [major, z, z, z] {
            spine = intern_spine(tc, v, spine);
        }
        intern_val(
            tc,
            NbeVal::ConstLazy {
                name,
                levels: ls,
                spine,
            },
        )
    };
    let mut val = z;
    for _ in 0..32 {
        val = mk(&mut tc, val, levels);
    }
    let out = eval_val_to_whnf(&env, &mut tc, val, DeltaMode::Off, None, None).unwrap();
    assert!(matches!(tc.nbe.get_val(out), NbeVal::LitNatSmall(0)));
    let neutral = intern_val(
        &mut tc,
        NbeVal::NeutralBVar {
            idx: 0,
            spine: EMPTY_SPINE,
        },
    );
    let bad = mk(&mut tc, neutral, EMPTY_LEVEL_SLICE);
    let nested = mk(&mut tc, bad, levels);
    let err = eval_val_to_whnf(&env, &mut tc, nested, DeltaMode::Off, None, None).unwrap_err();
    assert_eq!(err.code, "CONST_LEVEL_ARITY");
}

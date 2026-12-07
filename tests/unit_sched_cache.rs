use fast_lean_kernel::{
    arena::intern::GlobalArena,
    sched::{ClosedExprId, MonotonicSessionCache},
    types::{expr_flags::HAS_FVAR, DeclId, ExprId},
};
#[test]
fn admission_and_arena_identity() {
    let mut a = GlobalArena::new();
    let closed = a.intern_nat_u64(9);
    let loose = a.intern_bvar(0);
    let fv = a.intern_nat_u64(12);
    a.expr_hot[fv.0 as usize].flags |= HAS_FVAR;
    for bad in [
        loose,
        fv,
        ExprId(0x8000_0000),
        ExprId(u32::MAX),
        ExprId(4096),
    ] {
        assert!(ClosedExprId::try_from_arena(&a, bad).is_none())
    }
    let x = ClosedExprId::try_from_arena(&a, closed).unwrap();
    let mut b = GlobalArena::new();
    let other = b.intern_nat_u64(11);
    assert_eq!(other, closed);
    let y = ClosedExprId::try_from_arena(&b, other).unwrap();
    let cache = MonotonicSessionCache::new(&a, 16);
    cache.insert_whnf(x, y, DeclId(0));
    assert_eq!(cache.get_whnf(x, DeclId(0)), None);
    cache.insert_whnf(x, x, DeclId(0));
    assert_eq!(cache.get_whnf(y, DeclId(0)), None);
}
#[test]
fn visibility_tightens_with_the_witness_and_pairs_are_exact() {
    let mut arena = GlobalArena::new();
    let ids = [1, 2, 3].map(|n| arena.intern_nat_u64(n));
    let [a, b, c] = ids.map(|id| ClosedExprId::try_from_arena(&arena, id).unwrap());
    let cache = MonotonicSessionCache::new(&arena, 16);
    cache.insert_whnf(a, b, DeclId(10));
    for d in [10, 20] {
        assert_eq!(cache.get_whnf(a, DeclId(d)), Some(b));
    }
    assert_eq!(cache.get_whnf(a, DeclId(5)), None);
    assert_eq!(cache.get_infer_type(a, DeclId(20)), None);
    cache.insert_whnf(a, c, DeclId(5));
    cache.insert_whnf(a, b, DeclId(12));
    assert_eq!(cache.get_whnf(a, DeclId(5)), Some(c));
    cache.insert_infer_type(a, b, DeclId(20));
    assert_eq!(cache.get_infer_type(a, DeclId(19)), None);
    cache.insert_defeq_true(a, b, DeclId(10));
    cache.insert_defeq_true(b, c, DeclId(1));
    assert!(!cache.get_defeq_true(b, a, DeclId(9)));
    assert!(cache.get_defeq_true(b, a, DeclId(20)));
    assert!(!cache.get_defeq_true(a, c, DeclId(20)));
    cache.insert_defeq_true(b, a, DeclId(3));
    assert!(cache.get_defeq_true(a, b, DeclId(3)));
    let disabled = MonotonicSessionCache::new(&arena, 0);
    disabled.insert_whnf(a, a, DeclId(0));
    assert_eq!(disabled.get_whnf(a, DeclId(10)), None);
}
#[test]
fn eight_workers_race_visibility_and_eviction() {
    let mut arena = GlobalArena::new();
    let exprs: Vec<_> = (0..1024).map(|n| arena.intern_nat_u64(n)).collect();
    let ids: Vec<_> = exprs
        .into_iter()
        .map(|id| ClosedExprId::try_from_arena(&arena, id).unwrap())
        .collect();
    let cache = MonotonicSessionCache::new(&arena, 2);
    let barrier = std::sync::Barrier::new(8);
    std::thread::scope(|s| {
        for worker in 0..8 {
            let (ids, cache, barrier) = (&ids, &cache, &barrier);
            s.spawn(move || {
                barrier.wait();
                for j in 0..8192 {
                    let k = ids[(j + worker * 17) % ids.len()];
                    let v = ids[0];
                    let d = DeclId(worker as u32 + 1);
                    cache.insert_whnf(k, v, d);
                    cache.insert_infer_type(k, k, d);
                    cache.insert_defeq_true(k, v, d);
                    if let Some(x) = cache.get_whnf(k, d) {
                        assert_eq!(x, v)
                    }
                    assert!(cache.get_infer_type(k, DeclId(0)).is_none());
                    assert!(!cache.get_defeq_true(v, k, DeclId(0)));
                }
            });
        }
    });
    let s = cache.stats();
    assert_eq!(s.hits + s.misses, 8 * 8192 * 3);
    assert!(s.evictions > 0);
    assert!(s.inserts - s.evictions <= 3 * 64 * 2);
}

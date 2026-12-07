use fast_lean_kernel::kernel::{level::LevelPool, nat_fast::NatVal};
use fast_lean_kernel::types::{LevelNode, NameId};
use num_bigint::BigUint;

#[test]
fn nat_arithmetic_across_word_boundaries() {
    let mut values = vec![BigUint::from(0u8), BigUint::from(1u8)];
    for bits in [32, 63, 64, 128] {
        let power = BigUint::from(1u8) << bits as usize;
        values.extend([&power - 1u8, power.clone(), &power + 1u8]);
    }
    for a in &values {
        for b in &values {
            let lhs = NatVal::from_biguint(a.clone());
            let rhs = NatVal::from_biguint(b.clone());
            let zero = BigUint::default();
            for (op, actual, expected) in [
                ("add", lhs.add(&rhs), a + b),
                (
                    "sub",
                    lhs.sub(&rhs),
                    if a < b { zero.clone() } else { a - b },
                ),
                ("mul", lhs.mul(&rhs), a * b),
                (
                    "div",
                    lhs.div(&rhs),
                    if b == &zero { zero.clone() } else { a / b },
                ),
                (
                    "mod",
                    lhs.mod_(&rhs),
                    if b == &zero { a.clone() } else { a % b },
                ),
            ] {
                assert_eq!(actual.is_small(), expected.bits() <= 64, "{a} {op} {b}");
                assert_eq!(actual.into_biguint(), expected, "{a} {op} {b}");
            }
        }
    }
}

#[test]
fn decimal_parsing_across_chunks_and_word_boundaries() {
    for text in [
        "0",
        "18446744073709551615",
        "18446744073709551616",
        "340282366920938463463374607431768211455",
        "340282366920938463463374607431768211456",
    ] {
        let padded = format!("{}{text}", "0".repeat(20));
        let parsed = NatVal::from_decimal_bytes(padded.as_bytes()).expect(text);
        let expected = BigUint::parse_bytes(text.as_bytes(), 10).expect(text);
        assert_eq!(parsed.is_small(), expected.bits() <= 64, "{text}");
        assert_eq!(parsed.into_biguint(), expected, "{text}");
    }
    let decimal = b"340282366920938463463374607431768211456";
    for index in [0, 18, 19, 37, 38] {
        let mut invalid = *decimal;
        invalid[index] = b':';
        assert!(
            NatVal::from_decimal_bytes(&invalid).is_none(),
            "byte {index}"
        );
    }
}

#[test]
fn nested_imax_instantiation_matches_concrete_levels() {
    let mut pool = LevelPool::new();
    let names = [NameId(1), NameId(2), NameId(3)];
    let [u, v, w] = names.map(|name| pool.mk_param(name));
    let succ_u = pool.mk_succ(u);
    let inner = pool.mk_imax_raw(succ_u, v);
    let root = pool.mk_imax_raw(inner, w);
    for a in 0..=3 {
        for b in 0..=3 {
            for c in 0..=3 {
                let args = [a, b, c].map(|n| pool.mk_const(n));
                let result = pool.instantiate_level_params(root, &names, &args);
                let inner_value = if b == 0 { 0 } else { (a + 1).max(b) };
                let expected = if c == 0 { 0 } else { inner_value.max(c) };
                let canonical = pool.mk_const(expected);
                assert_eq!(pool.normalize(result), canonical, "levels {a}, {b}, {c}");
            }
        }
    }
    assert!(pool.is_leq(w, root));
    assert!(!pool.is_leq(root, w));
    assert!(!pool.is_leq(inner, root));
}

#[test]
fn clearing_scratch_keeps_base_and_refreshes_normalization_cache() {
    let name = NameId(1);
    let base = [LevelNode::Zero, LevelNode::Param(name)];
    let mut pool = LevelPool::from_slice(&base);
    let param = fast_lean_kernel::types::LevelId(1);
    let zero = pool.mk_zero();
    let first = pool.mk_imax_raw(param, zero);
    assert_eq!(pool.normalize(first), zero);
    pool.clear_scratch();
    assert_eq!(pool.scratch_len(), 0);
    assert_eq!(pool.get(param), LevelNode::Param(name));
    let second = pool.mk_succ(param);
    assert_eq!(pool.normalize(second), second);
    assert!(!pool.is_leq(second, param));
}

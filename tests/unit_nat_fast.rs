//! Comprehensive differential test suite for `fast_lean_kernel::kernel::nat_fast`.
//!
//! Verifies all 1+14 native Lean 4 `Nat` operations (`succ`, `add`, `sub`, `mul`, `pow`,
//! `gcd`, `mod`, `div`, `beq`, `ble`, `land`, `lor`, `xor`, `shiftLeft`, `shiftRight`),
//! plus `pred`, `gcd_u64`, `from_decimal_bytes`, and `from_decimal_str` against an
//! independent pure-`BigUint` reference oracle across:
//! - Exhaustive Cartesian product of required word/limb boundary values
//! - 12,000+ deterministic pseudo-random differential vectors (Small/Big combinations up to 768 bits)
//! - Worst-case stress tests for Möller–Granlund 2-by-1 preinv, Lehmer Fibonacci GCD, and SWAR parsing
//! - Huge exponent / shift DoS guard tests (`None` without OOM or panic)

use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use fast_lean_kernel::kernel::nat_fast::{gcd_u64, NatVal};
use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};

/// Deterministic SplitMix64 PRNG (zero external dependencies).
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_biguint_bits(&mut self, bits: usize) -> BigUint {
        if bits == 0 {
            return BigUint::zero();
        }
        let u32_limbs = bits.div_ceil(32);
        let mut digits = Vec::with_capacity(u32_limbs);
        for _ in 0..u32_limbs {
            digits.push(self.next_u64() as u32);
        }
        let rem = bits % 32;
        if rem != 0 {
            let mask = (1u32 << rem) - 1;
            *digits.last_mut().unwrap() &= mask;
        }
        BigUint::new(digits)
    }

    fn next_varied_biguint(&mut self, bucket: usize) -> BigUint {
        match bucket % 12 {
            0 => BigUint::from(self.next_u64() % 64),
            1 => BigUint::from(self.next_u64() & 0xFFFF_FFFF),
            2 => BigUint::from(self.next_u64()),
            3 => BigUint::from(1u64 << (self.next_u64() % 64)),
            4 => {
                // Around u64::MAX boundary
                let delta = self.next_u64() % 32;
                if self.next_u64() & 1 == 0 {
                    BigUint::from(u64::MAX - delta)
                } else {
                    BigUint::from((u64::MAX as u128) + 1 + (delta as u128))
                }
            }
            5 => {
                let bits = 65 + (self.next_u64() as usize % 64);
                self.next_biguint_bits(bits)
            }
            6 => {
                let bits = 129 + (self.next_u64() as usize % 64);
                self.next_biguint_bits(bits)
            }
            7 => {
                let bits = 193 + (self.next_u64() as usize % 64);
                self.next_biguint_bits(bits)
            }
            8 => {
                let bits = 257 + (self.next_u64() as usize % 128);
                self.next_biguint_bits(bits)
            }
            9 => {
                let bits = 385 + (self.next_u64() as usize % 128);
                self.next_biguint_bits(bits)
            }
            10 => {
                let bits = 513 + (self.next_u64() as usize % 256);
                self.next_biguint_bits(bits)
            }
            _ => {
                // Exact power of 2 or power of 2 +/- 1
                let shift = self.next_u64() as usize % 260;
                let p = BigUint::one() << shift;
                match self.next_u64() % 3 {
                    0 => p,
                    1 => p + 1u8,
                    _ => {
                        if shift == 0 {
                            BigUint::zero()
                        } else {
                            p - 1u8
                        }
                    }
                }
            }
        }
    }
}

/// Independent pure-`BigUint` Euclidean GCD oracle (shares zero code with `nat_fast`).
fn ref_gcd(mut a: BigUint, mut b: BigUint) -> BigUint {
    while !b.is_zero() {
        let r = &a % &b;
        a = b;
        b = r;
    }
    a
}

/// Independent pure-`BigUint` Lean 4 `Nat` oracle assertions + canonical invariant check.
fn assert_canonical_eq(actual: &NatVal, expected: &BigUint, ctx: &str) {
    assert_eq!(
        actual.is_small(),
        expected.bits() <= 64,
        "canonical invariant violated for {ctx}: actual={actual:?}, expected={expected}"
    );
    assert_eq!(
        actual.to_biguint(),
        *expected,
        "value mismatch for {ctx}: actual={actual}, expected={expected}"
    );
    assert_eq!(actual.to_u64(), expected.to_u64(), "to_u64 mismatch for {ctx}");
    assert_eq!(
        actual.to_u128(),
        expected.to_u128(),
        "to_u128 mismatch for {ctx}"
    );
    assert_eq!(actual.bit_len(), expected.bits(), "bit_len mismatch for {ctx}");
    assert_eq!(actual.is_zero(), expected.is_zero(), "is_zero mismatch for {ctx}");
    assert_eq!(actual.is_one(), expected.is_one(), "is_one mismatch for {ctx}");
}

/// Verify all 14 binary ops (with bounded pow/shl where specified) + comparisons against `BigUint`.
fn verify_pair(a: &BigUint, b: &BigUint, check_pow_and_shl: bool) {
    let na = NatVal::from_biguint(a.clone());
    let nb = NatVal::from_biguint(b.clone());
    assert_canonical_eq(&na, a, "from_biguint(a)");
    assert_canonical_eq(&nb, b, "from_biguint(b)");

    // 1. add
    assert_canonical_eq(&na.add(&nb), &(a + b), "add");

    // 2. sub (Lean 4 truncating subtraction)
    let exp_sub = if a <= b { BigUint::zero() } else { a - b };
    assert_canonical_eq(&na.sub(&nb), &exp_sub, "sub");

    // 3. mul
    assert_canonical_eq(&na.mul(&nb), &(a * b), "mul");

    // 4. div (Lean 4 total: a / 0 = 0)
    let exp_div = if b.is_zero() {
        BigUint::zero()
    } else {
        a / b
    };
    let q = na.div(&nb);
    assert_canonical_eq(&q, &exp_div, "div");

    // 5. mod_ (Lean 4 total: a % 0 = a)
    let exp_mod = if b.is_zero() { a.clone() } else { a % b };
    let r = na.mod_(&nb);
    assert_canonical_eq(&r, &exp_mod, "mod_");

    // Fundamental Lean 4 Euclidean identity: b * (a / b) + a % b == a
    assert_eq!(nb.mul(&q).add(&r), na, "Euclidean div_add_mod failed");

    // 6. gcd
    let exp_gcd = ref_gcd(a.clone(), b.clone());
    assert_canonical_eq(&na.gcd(&nb), &exp_gcd, "gcd");

    // 7. beq & 8. ble & Ord
    assert_eq!(na.beq(&nb), a == b, "beq");
    assert_eq!(na.ble(&nb), a <= b, "ble");
    assert_eq!(na.cmp(&nb), a.cmp(b), "Ord::cmp");

    // 9. land
    assert_canonical_eq(&na.land(&nb), &(a & b), "land");

    // 10. lor
    assert_canonical_eq(&na.lor(&nb), &(a | b), "lor");

    // 11. xor
    assert_canonical_eq(&na.xor(&nb), &(a ^ b), "xor");

    // 12. shift_right (total for any rhs, including Big)
    let exp_shr = match b.to_u64() {
        Some(s) if s < a.bits() => a >> (s as usize),
        _ => BigUint::zero(),
    };
    assert_canonical_eq(&na.shift_right(&nb), &exp_shr, "shift_right");

    // 13. checked_pow & 14. checked_shift_left (when result size is bounded)
    if check_pow_and_shl {
        // Safe exponent check: always test if base <= 1 or exp <= 1, or small bounded result
        let pow_safe = b.is_zero()
            || a.is_zero()
            || a.is_one()
            || b.is_one()
            || b.to_u32().is_some_and(|e| a.bits().saturating_mul(e as u64) <= 2048);
        if pow_safe {
            let exp_pow = if b.is_zero() || a.is_one() {
                BigUint::one()
            } else if a.is_zero() {
                BigUint::zero()
            } else {
                a.pow(b.to_u32().unwrap())
            };
            let actual_pow = na.checked_pow(&nb).expect("bounded checked_pow must return Some");
            assert_canonical_eq(&actual_pow, &exp_pow, "checked_pow");
            assert_eq!(na.pow(&nb), actual_pow, "pow == checked_pow.unwrap()");
        }

        let shl_safe = a.is_zero()
            || b.is_zero()
            || b.to_u32().is_some_and(|s| a.bits() + (s as u64) <= 2048);
        if shl_safe {
            let exp_shl = if a.is_zero() || b.is_zero() {
                a.clone()
            } else {
                a << (b.to_u32().unwrap() as usize)
            };
            let actual_shl = na
                .checked_shift_left(&nb)
                .expect("bounded checked_shift_left must return Some");
            assert_canonical_eq(&actual_shl, &exp_shl, "checked_shift_left");
            assert_eq!(
                na.shift_left(&nb),
                actual_shl,
                "shift_left == checked_shift_left.unwrap()"
            );
        }
    }
}

fn boundary_values() -> Vec<BigUint> {
    let one = BigUint::one();
    let pow2 = |k: usize| &one << k;
    vec![
        // Required Issue #102 explicit boundaries:
        BigUint::zero(),                 // 0
        one.clone(),                     // 1
        BigUint::from(2u64),             // 2
        BigUint::from(u32::MAX),         // u32::MAX
        BigUint::from(u64::MAX - 1),     // u64::MAX - 1
        BigUint::from(u64::MAX),         // u64::MAX
        pow2(64),                        // u64::MAX + 1 == 2^64
        pow2(128) - &one,                // 2^128 - 1
        pow2(128),                       // 2^128
        pow2(256) + BigUint::from(17u8), // 2^256 + 17
        // Additional critical word/limb/shift/preinv boundaries:
        BigUint::from(3u64),
        BigUint::from(4u64),
        BigUint::from(7u64),
        BigUint::from(8u64),
        BigUint::from(10u64),
        BigUint::from(16u64),
        BigUint::from(63u64),
        BigUint::from(64u64),
        BigUint::from(65u64),
        BigUint::from(127u64),
        BigUint::from(128u64),
        BigUint::from(u32::MAX as u64 + 1),
        BigUint::from((1u64 << 63) - 1),
        BigUint::from(1u64 << 63),
        BigUint::from((1u64 << 63) + 1),
        pow2(64) + &one,
        pow2(64) + BigUint::from(3u8),
        pow2(65) - &one,
        pow2(65),
        pow2(128) + &one,
        pow2(192) - &one,
        pow2(256) - &one,
        pow2(256),
        pow2(512) + BigUint::from(99u8),
        pow2(640) - &one,
    ]
}

#[test]
fn differential_exhaustive_boundary_cartesian_matrix() {
    let vals = boundary_values();

    // Unary ops + decimal roundtrip on every boundary value
    for a in &vals {
        let na = NatVal::from_biguint(a.clone());
        assert_canonical_eq(&na.succ(), &(a + 1u8), "boundary succ");
        let exp_pred = if a.is_zero() {
            BigUint::zero()
        } else {
            a - 1u8
        };
        assert_canonical_eq(&na.pred(), &exp_pred, "boundary pred");

        let s = a.to_string();
        let parsed = NatVal::from_decimal_bytes(s.as_bytes()).expect("valid decimal");
        assert_canonical_eq(&parsed, a, "boundary from_decimal_bytes");
        assert_eq!(NatVal::from_decimal_str(&s), Some(parsed));
    }

    // Full Cartesian product (35 x 35 = 1,225 pairs across all 14 binary ops)
    for a in &vals {
        for b in &vals {
            verify_pair(a, b, true);
        }
    }
}

#[test]
fn differential_12000_deterministic_random_vectors_all_ops() {
    let mut rng = SplitMix64::new(0x0102_0304_0506_0708);

    // 12,000 deterministic pseudo-random pairs covering Small×Small, Small×Big,
    // Big×Small, Big×Big (up to 768 bits), plus forced high-limb-matching pairs for
    // demotion paths (sub, land, xor, div, mod, gcd).
    for i in 0..12_000usize {
        let a = rng.next_varied_biguint(i);
        let b = if i % 15 == 0 && a.bits() > 64 {
            // Same high prefix, differing only in low 64 bits -> forces Big-Big demotion on sub/xor!
            ((&a >> 64usize) << 64usize) | BigUint::from(rng.next_u64())
        } else if i % 15 == 1 && a.bits() > 64 {
            // Disjoint high limbs -> forces Big & Big demotion to Small!
            let shift = ((a.bits() as usize / 64) + 1) * 64;
            (BigUint::one() << shift) | BigUint::from(rng.next_u64())
        } else if i % 15 == 2 {
            // Share a common factor (Small or Big) -> exercises non-trivial GCD!
            let factor = rng.next_varied_biguint(i / 3);
            let k = BigUint::from((rng.next_u64() % 1_000_000) + 1);
            &factor * &k
        } else {
            rng.next_varied_biguint(i.wrapping_mul(7) + 3)
        };

        // Unary succ/pred
        let na = NatVal::from_biguint(a.clone());
        assert_canonical_eq(&na.succ(), &(a.clone() + 1u8), "rand succ");
        let exp_pred = if a.is_zero() {
            BigUint::zero()
        } else {
            &a - 1u8
        };
        assert_canonical_eq(&na.pred(), &exp_pred, "rand pred");

        // All 14 binary ops (including bounded pow/shl where safe)
        verify_pair(&a, &b, true);

        // Additional bounded pow & shift_left checks on every iteration so every
        // pow/shl regime (Small->Small, Small->u128, pow2->Big, even->Big, Big^k) is heavily exercised
        let exp_small = if a.bits() <= 64 {
            (rng.next_u64() % 48) as u32
        } else if a.bits() <= 128 {
            (rng.next_u64() % 8) as u32
        } else {
            (rng.next_u64() % 4) as u32
        };
        if a.bits().saturating_mul(exp_small as u64) <= 2048 {
            let e_val = NatVal::from_u64(exp_small as u64);
            let exp_pow = if exp_small == 0 || a.is_one() {
                BigUint::one()
            } else if a.is_zero() {
                BigUint::zero()
            } else {
                a.pow(exp_small)
            };
            let actual = na.checked_pow(&e_val).expect("bounded pow must succeed");
            assert_canonical_eq(&actual, &exp_pow, "rand bounded checked_pow");
        }

        let shl_amt = (rng.next_u64() % 260) as u32;
        let s_val = NatVal::from_u64(shl_amt as u64);
        let exp_shl = if a.is_zero() {
            BigUint::zero()
        } else {
            &a << (shl_amt as usize)
        };
        let actual_shl = na
            .checked_shift_left(&s_val)
            .expect("bounded shift_left must succeed");
        assert_canonical_eq(&actual_shl, &exp_shl, "rand bounded checked_shift_left");

        // Verify shift_right inverse identity: (a << s) >> s == a
        assert_eq!(actual_shl.shift_right(&s_val), na, "(a << s) >> s == a");
    }
}

#[test]
fn stress_moller_granlund_big_rem_u64_every_leading_zero_and_edge() {
    let mut rng = SplitMix64::new(0xDEAD_BEEF_CAFE_BABEu64);

    // Exhaustive leading-zero sweep (lz in 0..=31 for b > u32::MAX, plus <= u32::MAX and pow2).
    let mut divisors: Vec<u64> = vec![
        1,
        2,
        3,
        u32::MAX as u64,
        u32::MAX as u64 + 1,
        u32::MAX as u64 + 2,
        (1u64 << 63) - 1,
        1u64 << 63,
        (1u64 << 63) + 1,
        u64::MAX - 2,
        u64::MAX - 1,
        u64::MAX,
    ];
    for shift in 32..64u32 {
        let base = 1u64 << shift;
        divisors.push(base);
        divisors.push(base + 1);
        divisors.push(base + (rng.next_u64() & (base - 1)));
        divisors.push((base - 1) | base);
    }

    // Worst-case multi-limb dividends (including all-1s limbs triggering q1 wraparound in rem_2by1!)
    let mut dividends: Vec<BigUint> = vec![
        (BigUint::one() << 128) - 1u8,
        (BigUint::one() << 192) - 1u8,
        (BigUint::one() << 256) - 1u8,
        (BigUint::one() << 512) - 1u8,
        (BigUint::from(u64::MAX - 2) << 128usize)
            | (BigUint::from(u64::MAX) << 64usize)
            | BigUint::from(u64::MAX),
    ];
    for limbs in 2..=10 {
        for _ in 0..8 {
            dividends.push(rng.next_biguint_bits(limbs * 64) | (BigUint::one() << (limbs * 64 - 1)));
        }
    }

    for a in &dividends {
        let na = NatVal::from_biguint(a.clone());
        for &b in &divisors {
            let nb = NatVal::from_u64(b);
            let exp_rem = a % BigUint::from(b);
            let exp_div = a / BigUint::from(b);
            let exp_gcd = ref_gcd(a.clone(), BigUint::from(b));

            assert_canonical_eq(&na.mod_(&nb), &exp_rem, "preinv mod_");
            assert_canonical_eq(&na.div(&nb), &exp_div, "preinv div");
            assert_canonical_eq(&na.gcd(&nb), &exp_gcd, "preinv gcd(Big, Small)");
            assert_canonical_eq(&nb.gcd(&na), &exp_gcd, "preinv gcd(Small, Big)");
        }
    }
}

#[test]
fn stress_lehmer_gcd_fibonacci_and_scaled_big_gcds() {
    // Consecutive Fibonacci numbers are the worst case for Euclidean/Lehmer GCD (all quotients == 1).
    let mut fibs = Vec::with_capacity(1100);
    fibs.push(BigUint::zero());
    fibs.push(BigUint::one());
    for i in 2..1100 {
        let next = &fibs[i - 1] + &fibs[i - 2];
        fibs.push(next);
    }

    // Verify coprimality gcd(F_n, F_{n+1}) == 1 all the way past 750 bits (>8 limbs heap path!)
    for n in [10, 50, 93, 94, 150, 185, 186, 250, 370, 500, 740, 900, 1098] {
        let a = NatVal::from_biguint(fibs[n].clone());
        let b = NatVal::from_biguint(fibs[n + 1].clone());
        let g = a.gcd(&b);
        assert_canonical_eq(&g, &BigUint::one(), "gcd(F_n, F_{n+1})");
        assert_eq!(b.gcd(&a), g);
    }

    // Verify classical identity gcd(F_m, F_n) == F_{gcd(m, n)} for large m, n
    for &(m, n) in &[
        (300usize, 450usize), // gcd = 150 (104-bit Big)
        (600, 900),           // gcd = 300 (208-bit Big -> 4 limbs!)
        (720, 1080),          // gcd = 360 (250-bit Big -> 4 limbs!)
        (800, 1000),          // gcd = 200 (138-bit Big -> 3 limbs!)
        (999, 666),           // gcd = 333 (231-bit Big)
        (1050, 700),          // gcd = 350 (243-bit Big)
        (1024, 512),          // gcd = 512 (355-bit Big -> 6 limbs!)
    ] {
        let fm = NatVal::from_biguint(fibs[m].clone());
        let fn_ = NatVal::from_biguint(fibs[n].clone());
        let gm = gcd_u64(m as u64, n as u64) as usize;
        let expected = &fibs[gm];
        let g = fm.gcd(&fn_);
        assert_canonical_eq(&g, expected, "gcd(F_m, F_n) == F_{gcd(m,n)}");
        assert_eq!(fn_.gcd(&fm), g);
    }

    // Verify gcd_u64 directly on 20,000 random pairs against ref_gcd
    let mut rng = SplitMix64::new(0x55AA_33CC_11EE_7799);
    for _ in 0..20_000 {
        let a = rng.next_u64();
        let b = rng.next_u64();
        let g = gcd_u64(a, b);
        let exp = ref_gcd(BigUint::from(a), BigUint::from(b)).to_u64().unwrap();
        assert_eq!(g, exp, "gcd_u64 mismatch for ({a}, {b})");
    }
}

#[test]
fn differential_10000_decimal_parsing_and_swar_corruption_matrix() {
    let mut rng = SplitMix64::new(0x1357_9BDF_2468_ACE0);

    // 1. 10,000 valid decimal strings across lengths 1..=120 with optional leading zeros
    for i in 0..10_000usize {
        let digits_len = (i % 120) + 1;
        let lead_zeros = if i % 5 == 0 { (i / 5) % 25 } else { 0 };
        let mut buf = Vec::with_capacity(lead_zeros + digits_len);
        buf.resize(lead_zeros, b'0');
        if digits_len == 1 && i % 10 == 0 {
            buf.push(b'0');
        } else {
            buf.push(b'1' + (rng.next_u64() % 9) as u8);
            for _ in 1..digits_len {
                buf.push(b'0' + (rng.next_u64() % 10) as u8);
            }
        }
        let expected = BigUint::parse_bytes(&buf, 10).expect("valid digits");
        let parsed = NatVal::from_decimal_bytes(&buf).expect("from_decimal_bytes must succeed");
        assert_canonical_eq(&parsed, &expected, "rand decimal parse");

        if i < 500 {
            let s = std::str::from_utf8(&buf).unwrap();
            assert_eq!(NatVal::from_decimal_str(s), Some(parsed));
        }
    }

    // 2. Exact u64::MAX and u128::MAX boundaries with and without leading zeros
    for (text, should_be_small) in [
        ("0", true),
        ("00000000000000000000000000", true),
        ("9", true),
        ("99999999", true),
        ("9999999999999999", true),
        ("9999999999999999999", true),
        ("18446744073709551614", true),
        ("18446744073709551615", true),
        ("18446744073709551616", false),
        ("18446744073709551617", false),
        ("99999999999999999999", false),
        ("100000000000000000000", false),
        ("99999999999999999999999999999999999999", false), // 38 nines
        ("340282366920938463463374607431768211455", false), // u128::MAX (39 digits)
        ("340282366920938463463374607431768211456", false), // 2^128
    ] {
        let expected = BigUint::parse_bytes(text.as_bytes(), 10).unwrap();
        let v = NatVal::from_decimal_str(text).expect(text);
        assert_eq!(v.is_small(), should_be_small, "is_small for {text}");
        assert_canonical_eq(&v, &expected, text);

        let padded = format!("0000000000{text}");
        let vp = NatVal::from_decimal_str(&padded).expect(&padded);
        assert_eq!(vp, v);
    }

    // 3. Exhaustive SWAR single-byte corruption matrix across every byte class
    let bad_bytes: [u8; 13] = [
        0x00, 0x09, 0x20, b'+', b'-', b'/', // 0x2F = '0' - 1
        b':', // 0x3A = '9' + 1
        b'A', 0x7F, 0x80, 0xB0, // '0' | 0x80
        0xB9, // '9' | 0x80
        0xFF,
    ];
    for len in [1usize, 2, 4, 7, 8, 9, 12, 15, 16, 18, 19, 20, 21, 37, 38, 39, 57, 58, 100] {
        let base = vec![b'5'; len];
        for pos in 0..len {
            for &bad in &bad_bytes {
                let mut corrupted = base.clone();
                corrupted[pos] = bad;
                assert_eq!(
                    NatVal::from_decimal_bytes(&corrupted),
                    None,
                    "SWAR missed invalid byte 0x{bad:02X} at pos {pos}/{len}"
                );
            }
        }
    }
    assert_eq!(NatVal::from_decimal_bytes(b""), None);
    assert_eq!(NatVal::from_decimal_str(""), None);
}

#[test]
fn overflow_and_huge_exponent_shift_dos_guards() {
    let over_u32 = NatVal::from_u64(u32::MAX as u64 + 1);
    let max_u64 = NatVal::from_u64(u64::MAX);
    let two64 = NatVal::from_u128(1u128 << 64);
    let two128 = NatVal::from_biguint(BigUint::one() << 128usize);
    let huge = NatVal::from_biguint((BigUint::one() << 256usize) + BigUint::from(17u8));

    let huge_exps = [&over_u32, &max_u64, &two64, &two128, &huge];

    // 0 ^ 0 == 1, 0 ^ huge == 0, 1 ^ huge == 1, x ^ 0 == 1, x ^ 1 == x (never None, never OOM)
    assert_eq!(NatVal::ZERO.checked_pow(&NatVal::ZERO), Some(NatVal::ONE));
    for e in &huge_exps {
        assert_eq!(NatVal::ZERO.checked_pow(e), Some(NatVal::ZERO));
        assert_eq!(NatVal::ONE.checked_pow(e), Some(NatVal::ONE));
        assert_eq!(e.checked_pow(&NatVal::ZERO), Some(NatVal::ONE));
        assert_eq!(e.checked_pow(&NatVal::ONE), Some((*e).clone()));
    }

    // base >= 2 with exp > u32::MAX MUST return None cleanly (no panic, no OOM)
    let bases_ge_2 = [
        NatVal::from_u64(2),
        NatVal::from_u64(3),
        NatVal::from_u64(4),
        NatVal::from_u64(10),
        max_u64.clone(),
        two64.clone(),
        two128.clone(),
        huge.clone(),
    ];
    for base in &bases_ge_2 {
        for e in &huge_exps {
            assert_eq!(
                base.checked_pow(e),
                None,
                "checked_pow({base}, {e}) must return None"
            );
        }
    }

    // shiftLeft DoS guards: 0 << huge == Some(0), x << 0 == Some(x), x>0 << (>u32::MAX) == None
    for s in &huge_exps {
        let z = NatVal::ZERO.checked_shift_left(s);
        assert_eq!(z, Some(NatVal::ZERO));
        assert!(z.unwrap().is_small());
        assert_eq!(s.checked_shift_left(&NatVal::ZERO), Some((*s).clone()));
    }
    let non_zero_vals = [
        NatVal::ONE,
        NatVal::from_u64(2),
        max_u64.clone(),
        two64.clone(),
        two128.clone(),
        huge.clone(),
    ];
    for v in &non_zero_vals {
        for s in &huge_exps {
            assert_eq!(
                v.checked_shift_left(s),
                None,
                "checked_shift_left({v}, {s}) must return None"
            );
        }
    }

    // shiftRight with huge shifts ALWAYS returns canonical Small(0) without panic or OOM
    for v in &non_zero_vals {
        for s in &huge_exps {
            let r = v.shift_right(s);
            assert!(r.is_small());
            assert_eq!(r, NatVal::ZERO);
        }
    }
}

#[test]
fn hash_eq_ord_and_bitwise_identities_across_demotion_edges() {
    fn hash_of<T: Hash>(v: &T) -> u64 {
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    let max = NatVal::from_u64(u64::MAX);
    let two64 = NatVal::from_u128(1u128 << 64);

    // Operations that cross u64::MAX in both directions must produce identical Eq/Ord/Hash
    let via_pred = two64.pred();
    let via_sub = two64.sub(&NatVal::ONE);
    let via_shr = NatVal::from_u128((u64::MAX as u128) << 1).shift_right(&NatVal::ONE);
    let via_dec = NatVal::from_decimal_str("18446744073709551615").unwrap();
    for v in [&via_pred, &via_sub, &via_shr, &via_dec] {
        assert!(v.is_small());
        assert_eq!(*v, max);
        assert_eq!(v.cmp(&max), Ordering::Equal);
        assert_eq!(hash_of(v), hash_of(&max));
    }

    let via_succ = max.succ();
    let via_add = max.add(&NatVal::ONE);
    let via_pow = NatVal::from_u64(2).pow(&NatVal::from_u64(64));
    let via_shl = NatVal::ONE.shift_left(&NatVal::from_u64(64));
    let via_dec2 = NatVal::from_decimal_str("18446744073709551616").unwrap();
    for v in [&via_succ, &via_add, &via_pow, &via_shl, &via_dec2] {
        assert!(!v.is_small());
        assert_eq!(*v, two64);
        assert_eq!(v.cmp(&two64), Ordering::Equal);
        assert_eq!(hash_of(v), hash_of(&two64));
    }
}

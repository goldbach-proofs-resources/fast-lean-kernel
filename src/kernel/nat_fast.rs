//! Fast Nat arithmetic: inline u64 register fast-path + BigUint overflow fallback.
//! OWNER: Role 2 (`nbe-defeq`).
//!
//! Semantics strictly match the Lean 4 kernel (`src/kernel/type_checker.cpp` `reduce_nat`
//! and `Init/Prelude.lean` / `Init/Data/Nat/`):
//! - Truncating subtraction: `a - b = 0` when `a <= b`; `pred 0 = 0`
//! - Total division by zero: `a / 0 = 0`
//! - Total modulo by zero: `a % 0 = a` (preserving `b * (a / b) + a % b = a`)
//! - Total exponentiation at zero: `0 ^ 0 = 1`, `0 ^ n = 0` (`n >= 1`), `1 ^ n = 1`
//! - Canonical representation invariant: `NatVal::Big(b)` ALWAYS satisfies `b > u64::MAX`.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};

/// Lookup table of `10^k` for `k in 0..=19` (all fit in `u64`).
const POW10_U64: [u64; 20] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
    10_000_000_000_000_000_000,
];

/// Validate and parse 8 ASCII decimal digits simultaneously via SWAR (zero `unsafe`).
#[inline(always)]
fn parse_8_digits_swar(chunk: [u8; 8]) -> Option<u64> {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let raw = u64::from_le_bytes(chunk);
    // All 8 bytes lie in 0x30..=0x39 iff:
    // - none has bit 7 set (`raw & HIGH_BITS == 0`),
    // - none exceeds 0x39 (`(raw + 0x46..) & HIGH_BITS == 0`, no cross-lane carry when < 0x80),
    // - none is below 0x30 (`((raw | HIGH_BITS) - 0x30..) & HIGH_BITS == HIGH_BITS`, no borrow).
    let invalid = (raw
        | raw.wrapping_add(0x4646_4646_4646_4646)
        | !(raw | HIGH_BITS).wrapping_sub(0x3030_3030_3030_3030))
        & HIGH_BITS;
    if invalid != 0 {
        return None;
    }
    let val = raw - 0x3030_3030_3030_3030;
    let val = (val * 10 + (val >> 8)) & 0x00FF_00FF_00FF_00FF;
    let val = (val * 100 + (val >> 16)) & 0x0000_FFFF_0000_FFFF;
    Some(((val as u32) as u64) * 10_000 + (val >> 32))
}

/// Validate and parse 4 ASCII decimal digits simultaneously via SWAR (zero `unsafe`).
#[inline(always)]
fn parse_4_digits_swar(chunk: [u8; 4]) -> Option<u64> {
    const HIGH_BITS: u32 = 0x8080_8080;
    let raw = u32::from_le_bytes(chunk);
    let invalid = (raw
        | raw.wrapping_add(0x4646_4646)
        | !(raw | HIGH_BITS).wrapping_sub(0x3030_3030))
        & HIGH_BITS;
    if invalid != 0 {
        return None;
    }
    let val = raw - 0x3030_3030;
    let val = (val * 10 + (val >> 8)) & 0x00FF_00FF;
    Some(((val as u16) as u64) * 100 + (val >> 16) as u64)
}

/// Branchless parser for an exact 19-byte ASCII decimal chunk (`< 10^19 < u64::MAX`).
#[inline(always)]
fn parse_19_digits_exact(bytes: &[u8]) -> Option<u64> {
    debug_assert_eq!(bytes.len(), 19);
    let c0: [u8; 8] = bytes[0..8].try_into().unwrap();
    let c1: [u8; 8] = bytes[8..16].try_into().unwrap();
    let v0 = parse_8_digits_swar(c0)?;
    let v1 = parse_8_digits_swar(c1)?;
    let d16 = bytes[16].wrapping_sub(b'0');
    let d17 = bytes[17].wrapping_sub(b'0');
    let d18 = bytes[18].wrapping_sub(b'0');
    if d16 > 9 || d17 > 9 || d18 > 9 {
        return None;
    }
    let tail = (d16 as u64) * 100 + (d17 as u64) * 10 + (d18 as u64);
    Some((v0 * 100_000_000 + v1) * 1_000 + tail)
}

/// Parse `1..=19` ASCII decimal digits into `u64` with SWAR 8/4-digit acceleration.
/// Caller must ensure `bytes.len() <= 19` so `acc` can never overflow `u64`.
#[inline]
fn parse_u64_up_to_19(mut bytes: &[u8]) -> Option<u64> {
    if bytes.len() == 19 {
        return parse_19_digits_exact(bytes);
    }
    let mut acc: u64 = 0;
    while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
        let v = parse_8_digits_swar(*chunk)?;
        acc = acc * 100_000_000 + v;
        bytes = rest;
    }
    if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
        let v = parse_4_digits_swar(*chunk)?;
        acc = acc * 10_000 + v;
        bytes = rest;
    }
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc * 10 + d as u64;
    }
    Some(acc)
}

/// Fast, zero-allocation conversion of a `BigUint` to `u128` when it fits in `<= 2` 64-bit limbs.
#[inline(always)]
fn big_to_u128(b: &BigUint) -> Option<u128> {
    let mut it = b.iter_u64_digits();
    match it.len() {
        2 => {
            let lo = it.next().unwrap();
            let hi = it.next().unwrap();
            Some((lo as u128) | ((hi as u128) << 64))
        }
        0 => Some(0),
        1 => Some(it.next().unwrap() as u128),
        _ => None,
    }
}

/// Extract `(a >> s) as u64` with zero heap allocation.
/// Caller must guarantee `a.bits() - s <= 64` (i.e., `a >> s <= u64::MAX`).
#[inline(always)]
fn big_shr_to_u64(a: &BigUint, s: u64) -> u64 {
    let word = (s / 64) as usize;
    let bit = (s % 64) as u32;
    let mut it = a.iter_u64_digits();
    let lo = it.nth(word).unwrap_or(0);
    if bit == 0 {
        lo
    } else {
        let hi = it.next().unwrap_or(0);
        (lo >> bit) | (hi << (64 - bit))
    }
}

/// Extract `(a >> s) as u128` with zero heap allocation.
/// Caller must guarantee `a.bits() - s <= 128` (i.e., `a >> s <= u128::MAX`).
#[inline(always)]
fn big_shr_to_u128(a: &BigUint, s: u64) -> u128 {
    let word = (s / 64) as usize;
    let bit = (s % 64) as u32;
    let mut it = a.iter_u64_digits();
    let d0 = it.nth(word).unwrap_or(0);
    let d1 = it.next().unwrap_or(0);
    if bit == 0 {
        (d0 as u128) | ((d1 as u128) << 64)
    } else {
        let d2 = it.next().unwrap_or(0);
        let lo = (d0 >> bit) | (d1 << (64 - bit));
        let hi = (d1 >> bit) | (d2 << (64 - bit));
        (lo as u128) | ((hi as u128) << 64)
    }
}

/// Zero-allocation exact remainder `a % b` for `a: &BigUint`, `b: u64` (`b > 0`).
///
/// Avoids `num-bigint`'s `BigUint % u64` path which clones `a` on the heap to compute
/// and immediately discard the full quotient. Uses:
/// - 1-instruction bitmask for power-of-two `b`,
/// - direct `u128` remainder for 2-limb `BigUint`,
/// - `num-bigint`'s zero-alloc `Rem<u32> for &BigUint` (`rem_digit`) when `b <= u32::MAX`,
/// - normalized Möller–Granlund 2-by-1 reciprocal reduction (zero `unsafe`, zero heap alloc)
///   for multi-limb `a` and `b > u32::MAX`.
#[inline]
fn big_rem_u64(a: &BigUint, b: u64) -> u64 {
    debug_assert!(b != 0);
    if b == 1 {
        return 0;
    }
    if b.is_power_of_two() {
        return a.iter_u64_digits().next().unwrap_or(0) & (b - 1);
    }
    if let Some(a128) = big_to_u128(a) {
        return (a128 % (b as u128)) as u64;
    }
    if b <= u32::MAX as u64 {
        return (a % (b as u32)).to_u64().unwrap_or(0);
    }
    big_rem_u64_preinv(a, b)
}

/// Möller–Granlund (2011) Algorithm 4 normalized 2-by-1 reciprocal remainder step.
#[inline(always)]
fn rem_2by1_preinv(u1: u64, u0: u64, dn: u64, v: u64) -> u64 {
    debug_assert!(u1 < dn);
    let q = (u1 as u128) * (v as u128) + (((u1 as u128) << 64) | (u0 as u128));
    let q1 = ((q >> 64) as u64).wrapping_add(1);
    let mut r = u0.wrapping_sub(q1.wrapping_mul(dn));
    if r > (q as u64) {
        r = r.wrapping_add(dn);
    }
    if r >= dn {
        r = r.wrapping_sub(dn);
    }
    r
}

/// Möller–Granlund (2011) Algorithm 4 normalized 2-by-1 reciprocal remainder:
/// computes `a % b` over 64-bit limbs with ONE reciprocal division and 2 `u128`
/// multiplies per limb (zero heap allocations, zero `unsafe`).
fn big_rem_u64_preinv(a: &BigUint, b: u64) -> u64 {
    debug_assert!(b > u32::MAX as u64);
    let lz = b.leading_zeros();
    let dn = b << lz; // normalized divisor: MSB is 1 (dn >= 2^63)

    // Reciprocal v = floor((2^128 - 1) / dn) - 2^64 = floor(((!dn) << 64 | u64::MAX) / dn).
    let v = ((((!dn) as u128) << 64) | (u64::MAX as u128)) / (dn as u128);
    let v = v as u64;

    let mut rem: u64 = 0;
    if lz == 0 {
        for d in a.iter_u64_digits().rev() {
            rem = rem_2by1_preinv(rem, d, dn, v);
        }
        rem
    } else {
        // Shift `a` left by `lz` bits on the fly while streaming limbs MSB -> LSB.
        let rshift = 64 - lz;
        let mut it = a.iter_u64_digits().rev();
        if let Some(mut prev) = it.next() {
            // Top `lz` bits of the most-significant limb are strictly < 2^lz <= 2^63 <= dn.
            rem = prev >> rshift;
            for d in it {
                let shifted = (prev << lz) | (d >> rshift);
                rem = rem_2by1_preinv(rem, shifted, dn, v);
                prev = d;
            }
            rem = rem_2by1_preinv(rem, prev << lz, dn, v);
        }
        rem >> lz
    }
}

/// Zero-allocation exact remainder `limbs % b` on a little-endian `u64` limb slice (`b > 0`).
#[inline]
fn limbs_rem_u64(limbs: &[u64], b: u64) -> u64 {
    debug_assert!(b != 0);
    if b == 1 || limbs.is_empty() {
        return 0;
    }
    if b.is_power_of_two() {
        return limbs[0] & (b - 1);
    }
    if limbs.len() == 1 {
        return limbs[0] % b;
    }
    if limbs.len() == 2 {
        let v = (limbs[0] as u128) | ((limbs[1] as u128) << 64);
        return (v % (b as u128)) as u64;
    }
    let lz = b.leading_zeros();
    let dn = b << lz;
    let v = ((((!dn) as u128) << 64) | (u64::MAX as u128)) / (dn as u128);
    let v = v as u64;
    let mut rem: u64 = 0;
    if lz == 0 {
        for &d in limbs.iter().rev() {
            rem = rem_2by1_preinv(rem, d, dn, v);
        }
        rem
    } else {
        let rshift = 64 - lz;
        let mut it = limbs.iter().rev();
        if let Some(&first) = it.next() {
            let mut prev = first;
            rem = prev >> rshift;
            for &d in it {
                let shifted = (prev << lz) | (d >> rshift);
                rem = rem_2by1_preinv(rem, shifted, dn, v);
                prev = d;
            }
            rem = rem_2by1_preinv(rem, prev << lz, dn, v);
        }
        rem >> lz
    }
}

/// Binary GCD (Stein's algorithm) on `u128` registers with parallel `sub`/`tzcnt`
/// and instant drop-in to `gcd_u64`.
#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    b >>= b.trailing_zeros();
    while a != b {
        if (a | b) <= u64::MAX as u128 {
            return (gcd_u64(a as u64, b as u64) as u128) << shift;
        }
        let d1 = a.wrapping_sub(b);
        let d2 = b.wrapping_sub(a);
        let tz = d1.trailing_zeros();
        let diff = if a > b { d1 } else { d2 };
        a = a.min(b);
        b = diff >> tz;
    }
    a << shift
}

/// Hybrid `u128 -> BigUint` binary exponentiation for `base_u64 >= 3, exp >= 2`
/// followed by a left shift of `shift` bits (handling even bases `a = odd * 2^k`).
fn pow_odd_u64_shifted(base_u64: u64, mut exp: u32, shift: usize) -> BigUint {
    let mut base: u128 = base_u64 as u128;
    let mut acc: u128 = 1;

    loop {
        if exp & 1 == 1 {
            match acc.checked_mul(base) {
                Some(next_acc) => acc = next_acc,
                None => {
                    let acc_big = BigUint::from(acc) * BigUint::from(base);
                    let rem_exp = exp >> 1;
                    let res = if rem_exp == 0 {
                        acc_big
                    } else {
                        let b_big = BigUint::from(base);
                        let b_sq = &b_big * &b_big;
                        finish_pow_big(acc_big, b_sq, rem_exp)
                    };
                    return if shift == 0 { res } else { res << shift };
                }
            }
        }
        exp >>= 1;
        if exp == 0 {
            return if shift == 0 {
                BigUint::from(acc)
            } else if shift < 128 && (acc.leading_zeros() as usize) >= shift {
                BigUint::from(acc << shift)
            } else {
                BigUint::from(acc) << shift
            };
        }
        match base.checked_mul(base) {
            Some(next_base) => base = next_base,
            None => {
                let b_big = BigUint::from(base);
                let b_sq = &b_big * &b_big;
                let res = finish_pow_big(BigUint::from(acc), b_sq, exp);
                return if shift == 0 { res } else { res << shift };
            }
        }
    }
}

/// Continue binary exponentiation `acc * base^exp` in `BigUint` (`exp >= 1`).
fn finish_pow_big(mut acc: BigUint, mut base: BigUint, mut exp: u32) -> BigUint {
    while exp > 1 {
        if exp & 1 == 1 {
            if acc.is_one() {
                acc = base.clone();
            } else {
                acc *= &base;
            }
        }
        exp >>= 1;
        base = &base * &base;
    }
    if acc.is_one() {
        base
    } else {
        acc * base
    }
}

/// Compute `dst = u * cu - v * cv` in a single fused pass over little-endian `u64` limbs
/// with zero heap allocation (caller guarantees `u * cu >= v * cv`).
/// Returns the normalized limb length of `dst`.
#[inline]
fn limbs_lincomb_sub(dst: &mut [u64], u: &[u64], cu: u64, v: &[u64], cv: u64) -> usize {
    let max_len = u.len().max(v.len());
    let mut c_pos: u64 = 0;
    let mut c_neg: u64 = 0;
    let mut borrow: u64 = 0;

    for (i, slot) in dst.iter_mut().enumerate().take(max_len) {
        let ui = *u.get(i).unwrap_or(&0) as u128;
        let vi = *v.get(i).unwrap_or(&0) as u128;
        let p = ui * (cu as u128) + (c_pos as u128);
        let q = vi * (cv as u128) + (c_neg as u128);
        let p_lo = p as u64;
        let q_lo = q as u64;
        c_pos = (p >> 64) as u64;
        c_neg = (q >> 64) as u64;

        let (d1, b1) = p_lo.overflowing_sub(q_lo);
        let (d2, b2) = d1.overflowing_sub(borrow);
        *slot = d2;
        borrow = (b1 as u64) + (b2 as u64);
    }

    let mut len = max_len;
    let top = c_pos - c_neg - borrow;
    if top != 0 {
        dst[max_len] = top;
        len = max_len + 1;
    }
    while len > 0 && dst[len - 1] == 0 {
        len -= 1;
    }
    len
}

#[inline(always)]
fn limbs_bit_len(limbs: &[u64]) -> u64 {
    match limbs.last() {
        None => 0,
        Some(&top) => ((limbs.len() - 1) as u64) * 64 + (64 - top.leading_zeros()) as u64,
    }
}

#[inline(always)]
fn limbs_shr_to_u64(limbs: &[u64], s: u64) -> u64 {
    let word = (s / 64) as usize;
    let bit = (s % 64) as u32;
    let lo = *limbs.get(word).unwrap_or(&0);
    if bit == 0 {
        lo
    } else {
        let hi = *limbs.get(word + 1).unwrap_or(&0);
        (lo >> bit) | (hi << (64 - bit))
    }
}

fn limbs_to_biguint(limbs: &[u64]) -> BigUint {
    let mut u32_digits = Vec::with_capacity(limbs.len() * 2);
    for &d in limbs {
        u32_digits.push(d as u32);
        u32_digits.push((d >> 32) as u32);
    }
    BigUint::new(u32_digits)
}

fn limbs_to_natval(limbs: &[u64]) -> NatVal {
    match limbs {
        [] => NatVal::ZERO,
        [d0] => NatVal::Small(*d0),
        [d0, d1] => NatVal::Big(BigUint::from((*d0 as u128) | ((*d1 as u128) << 64))),
        _ => NatVal::Big(limbs_to_biguint(limbs)),
    }
}

/// Core in-place Lehmer GCD over pre-allocated limb slices (stack `[u64; 9]` for `<= 512`-bit
/// inputs, zero heap allocation inside the entire loop!).
/// Caller guarantees `x[..x_len] >= y[..y_len] > 0`, normalized (top limb non-zero).
fn gcd_limbs_in_place<'a>(
    mut x: &'a mut [u64],
    mut x_len: usize,
    mut y: &'a mut [u64],
    mut y_len: usize,
    mut t1: &'a mut [u64],
    mut t2: &'a mut [u64],
) -> NatVal {
    loop {
        if y_len == 0 {
            return limbs_to_natval(&x[..x_len]);
        }
        if y_len == 1 {
            let yu = y[0];
            return NatVal::Small(gcd_u64(yu, limbs_rem_u64(&x[..x_len], yu)));
        }
        if x_len <= 2 && y_len <= 2 {
            let xu = (x[0] as u128) | ((x[1] as u128) << 64);
            let yu = (y[0] as u128) | ((y[1] as u128) << 64);
            return NatVal::from_u128(gcd_u128(xu, yu));
        }

        let x_bits = limbs_bit_len(&x[..x_len]);
        let y_bits = limbs_bit_len(&y[..y_len]);

        // Unbalanced sizes: 1 exact Euclidean reduction shrinks x_bits - y_bits immediately.
        if x_bits - y_bits >= 32 {
            let rem = limbs_to_biguint(&x[..x_len]) % limbs_to_biguint(&y[..y_len]);
            let mut r_len = 0usize;
            for d in rem.iter_u64_digits() {
                t1[r_len] = d;
                r_len += 1;
            }
            std::mem::swap(&mut x, &mut y);
            x_len = y_len;
            std::mem::swap(&mut y, &mut t1);
            y_len = r_len;
            continue;
        }

        // 63-bit Lehmer co-factor loop with single-division certification:
        //   even == true  => X_cur = ca*x - cb*y, Y_cur = cd*y - cc*x
        //   even == false => X_cur = cb*y - ca*x, Y_cur = cc*x - cd*y
        let shift = x_bits - 63;
        let mut xh = limbs_shr_to_u64(&x[..x_len], shift);
        let mut yh = limbs_shr_to_u64(&y[..y_len], shift);

        let mut ca: u64 = 1;
        let mut cb: u64 = 0;
        let mut cc: u64 = 0;
        let mut cd: u64 = 1;
        let mut even = true;

        loop {
            let q = if even {
                if yh <= cc || xh < cb {
                    break;
                }
                let q = (xh - cb) / (yh + cd);
                let denom_hi = yh - cc;
                if (xh + ca) - q * denom_hi >= denom_hi {
                    break;
                }
                q
            } else {
                if yh <= cd || xh < ca {
                    break;
                }
                let q = (xh - ca) / (yh + cc);
                let denom_hi = yh - cd;
                if (xh + cb) - q * denom_hi >= denom_hi {
                    break;
                }
                q
            };

            let next_c = ca + q * cc;
            let next_d = cb + q * cd;
            ca = cc;
            cb = cd;
            cc = next_c;
            cd = next_d;

            let next_yh = xh - q * yh;
            xh = yh;
            yh = next_yh;
            even = !even;
        }

        if cb == 0 {
            // No Lehmer step certified; fall back to 1 exact Euclidean reduction.
            let rem = limbs_to_biguint(&x[..x_len]) % limbs_to_biguint(&y[..y_len]);
            let mut r_len = 0usize;
            for d in rem.iter_u64_digits() {
                t1[r_len] = d;
                r_len += 1;
            }
            std::mem::swap(&mut x, &mut y);
            x_len = y_len;
            std::mem::swap(&mut y, &mut t1);
            y_len = r_len;
        } else if !even && ca == 0 {
            // Single certified step (ca = 0, cb = 1, cc = 1, cd = q): (y, x - q*y).
            let ny_len = limbs_lincomb_sub(t2, &x[..x_len], 1, &y[..y_len], cd);
            std::mem::swap(&mut x, &mut y);
            x_len = y_len;
            std::mem::swap(&mut y, &mut t2);
            y_len = ny_len;
        } else {
            let (nx_len, ny_len) = if even {
                (
                    limbs_lincomb_sub(t1, &x[..x_len], ca, &y[..y_len], cb),
                    limbs_lincomb_sub(t2, &y[..y_len], cd, &x[..x_len], cc),
                )
            } else {
                (
                    limbs_lincomb_sub(t1, &y[..y_len], cb, &x[..x_len], ca),
                    limbs_lincomb_sub(t2, &x[..x_len], cc, &y[..y_len], cd),
                )
            };
            std::mem::swap(&mut x, &mut t1);
            x_len = nx_len;
            std::mem::swap(&mut y, &mut t2);
            y_len = ny_len;
        }
    }
}

/// Fast `Big × Big` GCD using stack-allocated Lehmer co-factor acceleration (zero heap
/// allocations for `<= 512`-bit inputs), single-step Euclidean reduction for unbalanced sizes,
/// and instant `u64` / `u128` register drop-in.
fn gcd_big_big(a: &BigUint, b: &BigUint) -> NatVal {
    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
        return NatVal::from_u128(gcd_u128(av, bv));
    }

    let (hi, lo) = match a.cmp(b) {
        Ordering::Equal => return NatVal::Big(a.clone()),
        Ordering::Greater => (a, b),
        Ordering::Less => (b, a),
    };

    // If operand sizes are far apart, shrink `hi` by one exact `%` before entering Lehmer.
    let y_owned: BigUint;
    let (x_src, y_src): (&BigUint, &BigUint) = if hi.bits() - lo.bits() >= 32 {
        let r = hi % lo;
        if r.is_zero() {
            return NatVal::Big(lo.clone());
        }
        if let Some(ru) = r.to_u64() {
            return NatVal::Small(gcd_u64(ru, big_rem_u64(lo, ru)));
        }
        if let (Some(lu), Some(ru)) = (big_to_u128(lo), big_to_u128(&r)) {
            return NatVal::from_u128(gcd_u128(lu, ru));
        }
        y_owned = r;
        (lo, &y_owned)
    } else {
        (hi, lo)
    };

    let x_limbs_len = x_src.iter_u64_digits().len();
    let y_limbs_len = y_src.iter_u64_digits().len();

    // Stack-allocated fast path for all operands up to 512 bits (<= 8 u64 limbs): zero mallocs!
    if x_limbs_len <= 8 {
        let mut x_buf = [0u64; 9];
        let mut y_buf = [0u64; 9];
        let mut t1_buf = [0u64; 9];
        let mut t2_buf = [0u64; 9];
        for (dst, d) in x_buf.iter_mut().zip(x_src.iter_u64_digits()) {
            *dst = d;
        }
        for (dst, d) in y_buf.iter_mut().zip(y_src.iter_u64_digits()) {
            *dst = d;
        }
        gcd_limbs_in_place(
            &mut x_buf,
            x_limbs_len,
            &mut y_buf,
            y_limbs_len,
            &mut t1_buf,
            &mut t2_buf,
        )
    } else {
        let cap = x_limbs_len + 1;
        let mut x_buf = vec![0u64; cap];
        let mut y_buf = vec![0u64; cap];
        let mut t1_buf = vec![0u64; cap];
        let mut t2_buf = vec![0u64; cap];
        for (dst, d) in x_buf.iter_mut().zip(x_src.iter_u64_digits()) {
            *dst = d;
        }
        for (dst, d) in y_buf.iter_mut().zip(y_src.iter_u64_digits()) {
            *dst = d;
        }
        gcd_limbs_in_place(
            &mut x_buf,
            x_limbs_len,
            &mut y_buf,
            y_limbs_len,
            &mut t1_buf,
            &mut t2_buf,
        )
    }
}

#[inline]
fn add_big_small(b: &BigUint, a: u64) -> NatVal {
    if a == 0 {
        return NatVal::Big(b.clone());
    }
    if let Some(bv) = big_to_u128(b) {
        if let Some(s) = bv.checked_add(a as u128) {
            return NatVal::Big(BigUint::from(s));
        }
    }
    NatVal::Big(b + a)
}

#[inline]
fn add_big_big(a: &BigUint, b: &BigUint) -> NatVal {
    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
        if let Some(s) = av.checked_add(bv) {
            return NatVal::Big(BigUint::from(s));
        }
    }
    NatVal::Big(a + b)
}

#[inline]
fn sub_big_big(a: &BigUint, b: &BigUint) -> NatVal {
    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
        return NatVal::from_u128(av.saturating_sub(bv));
    }
    if a <= b {
        NatVal::ZERO
    } else {
        NatVal::from_biguint(a - b)
    }
}

#[inline]
fn mul_big_small(b: &BigUint, a: u64) -> NatVal {
    if a == 0 {
        return NatVal::ZERO;
    }
    if a == 1 {
        return NatVal::Big(b.clone());
    }
    if a.is_power_of_two() {
        let shift = a.trailing_zeros();
        if let Some(bv) = big_to_u128(b) {
            if bv.leading_zeros() >= shift {
                return NatVal::Big(BigUint::from(bv << shift));
            }
        }
        return NatVal::Big(b << (shift as usize));
    }
    if let Some(bv) = big_to_u128(b) {
        if let Some(p) = bv.checked_mul(a as u128) {
            return NatVal::Big(BigUint::from(p));
        }
    }
    NatVal::Big(b * a)
}

#[inline(never)]
fn shift_left_u64_overflow(a: u64, s_u32: u32) -> NatVal {
    if s_u32 < 128 && (a as u128).leading_zeros() >= s_u32 {
        NatVal::Big(BigUint::from((a as u128) << s_u32))
    } else {
        let big = BigUint::from(a) << (s_u32 as usize);
        debug_assert!(big.to_u64().is_none());
        NatVal::Big(big)
    }
}

#[inline(never)]
fn shift_left_big_u32(a: &BigUint, s_u32: u32) -> NatVal {
    if s_u32 < 64 {
        if let Some(av) = big_to_u128(a) {
            if av.leading_zeros() >= s_u32 {
                return NatVal::Big(BigUint::from(av << s_u32));
            }
        }
    }
    let big = a << (s_u32 as usize);
    debug_assert!(big.to_u64().is_none());
    NatVal::Big(big)
}

/// Out-of-line `Big(a).checked_pow(e)` helper so `Small × Small` `checked_pow` stays register-only.
#[inline(never)]
fn pow_big_u32(a: &BigUint, e: u32) -> Option<NatVal> {
    if e == 2 {
        return Some(NatVal::Big(a * a));
    }
    let bits = a.bits();
    if a.trailing_zeros() == Some(bits - 1) {
        let shift = (bits - 1)
            .checked_mul(e as u64)
            .and_then(|s| usize::try_from(s).ok())?;
        return Some(NatVal::Big(BigUint::ONE << shift));
    }
    let big = a.pow(e);
    debug_assert!(big.to_u64().is_none());
    Some(NatVal::Big(big))
}

/// Overflow path for `Small(a).checked_pow(e)` when `a^e > u64::MAX` (`a >= 2, e >= 2`).
#[cold]
#[inline(never)]
fn pow_u64_overflow(a: u64, e: u32) -> Option<NatVal> {
    if a.is_power_of_two() {
        let shift = (a.trailing_zeros() as u64) * (e as u64);
        if shift < 128 {
            return Some(NatVal::Big(BigUint::from(1u128 << shift)));
        }
        let shift_usize = usize::try_from(shift).ok()?;
        return Some(NatVal::Big(BigUint::ONE << shift_usize));
    }
    if e == 2 {
        return Some(NatVal::Big(BigUint::from((a as u128) * (a as u128))));
    }
    if e == 3 {
        let sq = (a as u128) * (a as u128);
        return Some(match sq.checked_mul(a as u128) {
            Some(cube) => NatVal::Big(BigUint::from(cube)),
            None => NatVal::Big(BigUint::from(sq) * a),
        });
    }
    let tz = a.trailing_zeros();
    let odd = a >> tz;
    let shift = if tz == 0 {
        0usize
    } else {
        usize::try_from((tz as u64) * (e as u64)).ok()?
    };
    let big = pow_odd_u64_shifted(odd, e, shift);
    debug_assert!(big.to_u64().is_none());
    Some(NatVal::Big(big))
}

/// Natural number with inline `u64` fast-path and `BigUint` overflow fallback.
///
/// Canonical invariant: `NatVal::Big(b)` strictly satisfies `b > u64::MAX`.
/// Every constructor and operation demotes results `<= u64::MAX` back to `NatVal::Small`.
#[derive(Clone, Debug)]
pub enum NatVal {
    Small(u64),
    Big(BigUint),
}

impl Default for NatVal {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl NatVal {
    pub const ZERO: Self = Self::Small(0);
    pub const ONE: Self = Self::Small(1);

    /// Construct from `u64` (zero-cost).
    #[inline(always)]
    pub const fn from_u64(v: u64) -> Self {
        Self::Small(v)
    }

    /// Construct from `u128`, preserving the canonical invariant.
    #[inline]
    pub fn from_u128(v: u128) -> Self {
        if v <= u64::MAX as u128 {
            Self::Small(v as u64)
        } else {
            Self::Big(BigUint::from(v))
        }
    }

    /// Construct from `BigUint`, demoting to `Small(u64)` whenever it fits.
    #[inline]
    pub fn from_biguint(b: BigUint) -> Self {
        match b.to_u64() {
            Some(v) => Self::Small(v),
            None => Self::Big(b),
        }
    }

    /// Decode directly from `ExprHot` `LitNat` layout (`a = low32`, `b = high32`,
    /// `c == 0` => inline `u64`, else `c - 1` => index in `cold_bignats`).
    #[inline]
    pub fn from_lit_parts(a: u32, b: u32, c: u32, cold_bignats: &[BigUint]) -> Self {
        if c == 0 {
            Self::Small((a as u64) | ((b as u64) << 32))
        } else {
            Self::from_biguint(cold_bignats[(c - 1) as usize].clone())
        }
    }

    /// Parse an ASCII decimal string slice (e.g. `"0"`, `"18446744073709551616"`).
    ///
    /// Convenience wrapper over [`Self::from_decimal_bytes`].
    #[inline]
    pub fn from_decimal_str(s: &str) -> Option<Self> {
        Self::from_decimal_bytes(s.as_bytes())
    }

    /// Parse an ASCII decimal byte slice (e.g. `b"0"`, `b"18446744073709551616"`).
    ///
    /// Returns `None` on empty input or any non-ASCII-digit byte.
    /// Fast-paths single digits, uses SWAR 8/4-digit chunk parsing for `<= 19`-digit `u64`
    /// and `20..=38`-digit `u128` inputs, and accumulates longer inputs in-place by `10^19`.
    pub fn from_decimal_bytes(bytes: &[u8]) -> Option<Self> {
        let orig_len = bytes.len();
        if orig_len == 0 {
            return None;
        }
        // Ultra-hot single-digit fast path ("0".."9").
        if orig_len == 1 {
            let d = bytes[0].wrapping_sub(b'0');
            return if d <= 9 {
                Some(Self::Small(d as u64))
            } else {
                None
            };
        }

        // Skip leading ASCII zeros; avoid loop entirely when first byte is non-'0'.
        let trimmed = if bytes[0] != b'0' {
            bytes
        } else {
            let mut start = 1usize;
            while start < orig_len && bytes[start] == b'0' {
                start += 1;
            }
            if start == orig_len {
                return Some(Self::ZERO);
            }
            &bytes[start..]
        };

        let len = trimmed.len();

        // <= 19 digits: strictly < 10^19 < u64::MAX, cannot overflow u64.
        if len <= 19 {
            return Some(Self::Small(parse_u64_up_to_19(trimmed)?));
        }

        // Exactly 20 digits: may fit in u64 (up to 18_446_744_073_709_551_615).
        if len == 20 {
            let hi = parse_19_digits_exact(&trimmed[..19])?;
            let last = trimmed[19].wrapping_sub(b'0');
            if last > 9 {
                return None;
            }
            return match hi.checked_mul(10).and_then(|v| v.checked_add(last as u64)) {
                Some(v) => Some(Self::Small(v)),
                None => Some(Self::Big(BigUint::from(
                    (hi as u128) * 10 + (last as u128),
                ))),
            };
        }

        // 21..=38 digits: guaranteed > u64::MAX and < 10^38 < u128::MAX.
        // Pure u128 fast path with a single BigUint::from allocation.
        if len <= 38 {
            let hi = parse_19_digits_exact(&trimmed[..19])?;
            let tail = &trimmed[19..];
            let lo = parse_u64_up_to_19(tail)?;
            let val = (hi as u128) * (POW10_U64[tail.len()] as u128) + (lo as u128);
            return Some(Self::Big(BigUint::from(val)));
        }

        // >= 39 significant digits: seed with first 38 digits in u128, then accumulate
        // remaining 19-digit chunks in-place using MulAssign<u64> + AddAssign<u64>.
        let hi = parse_19_digits_exact(&trimmed[..19])?;
        let mid = parse_19_digits_exact(&trimmed[19..38])?;
        let seed = (hi as u128) * (POW10_U64[19] as u128) + (mid as u128);
        let mut big = BigUint::from(seed);

        let mut rest = &trimmed[38..];
        while rest.len() >= 19 {
            let chunk_val = parse_19_digits_exact(&rest[..19])?;
            big *= POW10_U64[19];
            big += chunk_val;
            rest = &rest[19..];
        }
        if !rest.is_empty() {
            let chunk_val = parse_u64_up_to_19(rest)?;
            big *= POW10_U64[rest.len()];
            big += chunk_val;
        }

        debug_assert!(big.to_u64().is_none());
        Some(Self::Big(big))
    }

    #[inline(always)]
    pub const fn is_zero(&self) -> bool {
        matches!(self, Self::Small(0))
    }

    #[inline(always)]
    pub const fn is_one(&self) -> bool {
        matches!(self, Self::Small(1))
    }

    #[inline(always)]
    pub const fn is_small(&self) -> bool {
        matches!(self, Self::Small(_))
    }

    #[inline(always)]
    pub const fn to_u64(&self) -> Option<u64> {
        match self {
            Self::Small(v) => Some(*v),
            Self::Big(_) => None,
        }
    }

    #[inline]
    pub fn to_u128(&self) -> Option<u128> {
        match self {
            Self::Small(v) => Some(*v as u128),
            Self::Big(b) => big_to_u128(b),
        }
    }

    #[inline(always)]
    pub const fn to_u32_parts(&self) -> Option<(u32, u32)> {
        match self {
            Self::Small(v) => Some((*v as u32, (*v >> 32) as u32)),
            Self::Big(_) => None,
        }
    }

    #[inline]
    pub fn to_biguint(&self) -> BigUint {
        match self {
            Self::Small(v) => BigUint::from(*v),
            Self::Big(b) => b.clone(),
        }
    }

    #[inline]
    pub fn into_biguint(self) -> BigUint {
        match self {
            Self::Small(v) => BigUint::from(v),
            Self::Big(b) => b,
        }
    }

    /// Number of bits required to represent `self` (`0` for `0`).
    #[inline]
    pub fn bit_len(&self) -> u64 {
        match self {
            Self::Small(v) => (64 - v.leading_zeros()) as u64,
            Self::Big(b) => b.bits(),
        }
    }

    /// `Nat.succ n = n + 1`.
    #[inline]
    pub fn succ(&self) -> Self {
        match self {
            Self::Small(a) => match a.checked_add(1) {
                Some(s) => Self::Small(s),
                None => Self::Big(BigUint::from(u64::MAX as u128 + 1)),
            },
            Self::Big(a) => {
                if let Some(v) = big_to_u128(a) {
                    if let Some(s) = v.checked_add(1) {
                        return Self::Big(BigUint::from(s));
                    }
                }
                Self::Big(a + 1u64)
            }
        }
    }

    /// `Nat.pred n = max(0, n - 1)` (saturates at `0`, demotes `2^64 - 1` to `Small(u64::MAX)`).
    #[inline]
    pub fn pred(&self) -> Self {
        match self {
            Self::Small(a) => Self::Small(a.saturating_sub(1)),
            Self::Big(a) => {
                if let Some(v) = big_to_u128(a) {
                    return Self::from_u128(v - 1);
                }
                Self::from_biguint(a - 1u64)
            }
        }
    }

    /// `Nat.add a b = a + b`.
    #[inline]
    pub fn add(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => match a.checked_add(*b) {
                Some(s) => Self::Small(s),
                None => Self::Big(BigUint::from(*a as u128 + *b as u128)),
            },
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => add_big_small(b, *a),
            (Self::Big(a), Self::Big(b)) => add_big_big(a, b),
        }
    }

    /// `Nat.sub a b = max(0, a - b)` (truncating subtraction).
    #[inline]
    pub fn sub(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(a.saturating_sub(*b)),
            // Canonical invariant: Small <= u64::MAX < Big, so Small - Big == 0.
            (Self::Small(_), Self::Big(_)) => Self::ZERO,
            (Self::Big(a), Self::Small(0)) => Self::Big(a.clone()),
            (Self::Big(a), Self::Small(b)) => {
                if let Some(av) = big_to_u128(a) {
                    return Self::from_u128(av - (*b as u128));
                }
                Self::from_biguint(a - *b)
            }
            (Self::Big(a), Self::Big(b)) => sub_big_big(a, b),
        }
    }

    /// `Nat.mul a b = a * b`.
    #[inline]
    pub fn mul(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => {
                let prod = (*a as u128) * (*b as u128);
                if prod <= u64::MAX as u128 {
                    Self::Small(prod as u64)
                } else {
                    Self::Big(BigUint::from(prod))
                }
            }
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => mul_big_small(b, *a),
            (Self::Big(a), Self::Big(b)) => Self::Big(a * b),
        }
    }

    /// `Nat.div a b`: Euclidean quotient with Lean 4's total rule `a / 0 = 0`.
    #[inline]
    pub fn div(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(_), Self::Small(0)) | (Self::Big(_), Self::Small(0)) => Self::ZERO,
            (Self::Small(a), Self::Small(b)) => Self::Small(*a / *b),
            // Canonical invariant: Small < Big, so Small / Big == 0.
            (Self::Small(_), Self::Big(_)) => Self::ZERO,
            (Self::Big(a), Self::Small(1)) => Self::Big(a.clone()),
            (Self::Big(a), Self::Small(b)) => {
                if b.is_power_of_two() {
                    let s = b.trailing_zeros() as u64;
                    let bits = a.bits();
                    if bits - s <= 64 {
                        return Self::Small(big_shr_to_u64(a, s));
                    }
                    if bits - s <= 128 {
                        return Self::Big(BigUint::from(big_shr_to_u128(a, s)));
                    }
                    return Self::Big(a >> (s as usize));
                }
                if let Some(av) = big_to_u128(a) {
                    return Self::from_u128(av / (*b as u128));
                }
                if *b <= u32::MAX as u64 {
                    Self::from_biguint(a / (*b as u32))
                } else {
                    Self::from_biguint(a / *b)
                }
            }
            (Self::Big(a), Self::Big(b)) => {
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return Self::from_u128(av / bv);
                }
                if a < b {
                    Self::ZERO
                } else {
                    Self::from_biguint(a / b)
                }
            }
        }
    }

    /// `Nat.mod a b`: Euclidean remainder with Lean 4's total rule `a % 0 = a`.
    #[inline]
    pub fn mod_(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(0)) => Self::Small(*a),
            (Self::Big(a), Self::Small(0)) => Self::Big(a.clone()),
            (Self::Small(a), Self::Small(b)) => Self::Small(*a % *b),
            // Canonical invariant: Small < Big, so Small % Big == Small.
            (Self::Small(a), Self::Big(_)) => Self::Small(*a),
            (Self::Big(_), Self::Small(1)) => Self::ZERO,
            // Zero-allocation Big % Small fast path!
            (Self::Big(a), Self::Small(b)) => Self::Small(big_rem_u64(a, *b)),
            (Self::Big(a), Self::Big(b)) => {
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return Self::from_u128(av % bv);
                }
                if a < b {
                    Self::Big(a.clone())
                } else {
                    Self::from_biguint(a % b)
                }
            }
        }
    }

    /// Checked `Nat.pow self exp` matching Lean 4 C++ kernel `nat_pow`:
    /// - `a ^ 0 = 1` (including `0 ^ 0 = 1`)
    /// - `0 ^ e = 0` for all `e >= 1` (even huge `Big` exponents)
    /// - `1 ^ e = 1` for all `e` (even huge `Big` exponents)
    /// - For `self >= 2`, returns `None` if `exp > u32::MAX` (prevents OOM DoS in kernel).
    #[inline]
    pub fn checked_pow(&self, exp: &Self) -> Option<Self> {
        match (self, exp) {
            (Self::Small(a), Self::Small(e_u64)) => {
                if *e_u64 == 0 || *a == 1 {
                    return Some(Self::ONE);
                }
                if *a == 0 {
                    return Some(Self::ZERO);
                }
                if *e_u64 == 1 {
                    return Some(Self::Small(*a));
                }
                let e = u32::try_from(*e_u64).ok()?;
                if *a == 2 && e < 64 {
                    return Some(Self::Small(1u64 << e));
                }
                if let Some(res) = a.checked_pow(e) {
                    return Some(Self::Small(res));
                }
                pow_u64_overflow(*a, e)
            }
            (Self::Small(0), Self::Big(_)) => Some(Self::ZERO),
            (Self::Small(1), Self::Big(_)) => Some(Self::ONE),
            (Self::Small(_), Self::Big(_)) => None,
            (Self::Big(_), Self::Small(0)) => Some(Self::ONE),
            (Self::Big(a), Self::Small(1)) => Some(Self::Big(a.clone())),
            (Self::Big(a), Self::Small(e_u64)) => {
                let e = u32::try_from(*e_u64).ok()?;
                pow_big_u32(a, e)
            }
            (Self::Big(_), Self::Big(_)) => None,
        }
    }

    /// `Nat.pow self exp`.
    ///
    /// Panics if `self >= 2` and `exp > u32::MAX` (use [`Self::checked_pow`] in kernel WHNF).
    #[inline]
    pub fn pow(&self, exp: &Self) -> Self {
        self.checked_pow(exp)
            .expect("NatVal::pow: exponent exceeds u32::MAX for base >= 2")
    }

    /// `Nat.gcd a b`: branchless Binary GCD (Stein's algorithm) for `u64`,
    /// zero-allocation modular reduction + `gcd_u64` for mixed `Big`/`Small`,
    /// `u128` Binary GCD for 65..=128-bit `Big`/`Big`, and Lehmer-accelerated
    /// Euclidean GCD with instant `u64`/`u128` drop-in for larger `Big`/`Big`.
    pub fn gcd(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(gcd_u64(*a, *b)),
            (Self::Small(0), Self::Big(b)) => Self::Big(b.clone()),
            (Self::Big(a), Self::Small(0)) => Self::Big(a.clone()),
            (Self::Small(a), Self::Big(b)) => Self::Small(gcd_u64(*a, big_rem_u64(b, *a))),
            (Self::Big(a), Self::Small(b)) => Self::Small(gcd_u64(*b, big_rem_u64(a, *b))),
            (Self::Big(a), Self::Big(b)) => gcd_big_big(a, b),
        }
    }

    /// `Nat.beq a b` (`a == b`).
    #[inline(always)]
    pub fn beq(&self, rhs: &Self) -> bool {
        self == rhs
    }

    /// `Nat.ble a b` (`a <= b`).
    #[inline(always)]
    pub fn ble(&self, rhs: &Self) -> bool {
        self <= rhs
    }

    /// `Nat.land a b` (bitwise AND).
    ///
    /// Fast-paths `Small & Big` by masking only the least-significant 64-bit digit of `Big`,
    /// and demotes `Big & Big` to `Small` with zero heap allocation whenever all high limbs cancel.
    #[inline]
    pub fn land(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(*a & *b),
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => {
                let lo = b.iter_u64_digits().next().unwrap_or(0);
                Self::Small(*a & lo)
            }
            (Self::Big(a), Self::Big(b)) => {
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return Self::from_u128(av & bv);
                }
                let mut ia = a.iter_u64_digits();
                let mut ib = b.iter_u64_digits();
                let lo = ia.next().unwrap_or(0) & ib.next().unwrap_or(0);
                if ia.zip(ib).all(|(da, db)| (da & db) == 0) {
                    return Self::Small(lo);
                }
                Self::Big(a & b)
            }
        }
    }

    /// `Nat.lor a b` (bitwise OR).
    #[inline]
    pub fn lor(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(*a | *b),
            (Self::Small(0), Self::Big(b)) | (Self::Big(b), Self::Small(0)) => {
                Self::Big(b.clone())
            }
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => {
                Self::Big(b | &BigUint::from(*a))
            }
            (Self::Big(a), Self::Big(b)) => Self::Big(a | b),
        }
    }

    /// `Nat.xor a b` (bitwise XOR).
    #[inline]
    pub fn xor(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(*a ^ *b),
            (Self::Small(0), Self::Big(b)) | (Self::Big(b), Self::Small(0)) => {
                Self::Big(b.clone())
            }
            // Big has at least one bit at position >= 64; XOR with Small leaves all bits >= 64 intact.
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => {
                Self::Big(b ^ &BigUint::from(*a))
            }
            (Self::Big(a), Self::Big(b)) => {
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return Self::from_u128(av ^ bv);
                }
                let mut ia = a.iter_u64_digits();
                let mut ib = b.iter_u64_digits();
                if ia.len() == ib.len() {
                    let lo = ia.next().unwrap_or(0) ^ ib.next().unwrap_or(0);
                    if ia.eq(ib) {
                        return Self::Small(lo);
                    }
                }
                Self::from_biguint(a ^ b)
            }
        }
    }

    /// Checked `Nat.shiftLeft self rhs` matching Lean 4 C++ kernel `nat_shiftl`:
    /// - `0 << anything = 0` (even for huge `Big` shifts)
    /// - `a << 0 = a`
    /// - For `self > 0`, returns `None` if `rhs > u32::MAX` (prevents OOM DoS in kernel).
    #[inline]
    pub fn checked_shift_left(&self, rhs: &Self) -> Option<Self> {
        match (self, rhs) {
            (Self::Small(0), _) => Some(Self::ZERO),
            (Self::Small(a), Self::Small(0)) => Some(Self::Small(*a)),
            (Self::Small(a), Self::Small(s_u64)) => {
                let s_u32 = u32::try_from(*s_u64).ok()?;
                if s_u32 < 64 && a.leading_zeros() >= s_u32 {
                    Some(Self::Small(*a << s_u32))
                } else {
                    Some(shift_left_u64_overflow(*a, s_u32))
                }
            }
            (Self::Small(_), Self::Big(_)) => None,
            (Self::Big(a), Self::Small(0)) => Some(Self::Big(a.clone())),
            (Self::Big(a), Self::Small(s_u64)) => {
                let s_u32 = u32::try_from(*s_u64).ok()?;
                Some(shift_left_big_u32(a, s_u32))
            }
            (Self::Big(_), Self::Big(_)) => None,
        }
    }

    /// `Nat.shiftLeft self rhs`.
    ///
    /// Panics if `self > 0` and `rhs > u32::MAX` (use [`Self::checked_shift_left`] in kernel WHNF).
    #[inline]
    pub fn shift_left(&self, rhs: &Self) -> Self {
        self.checked_shift_left(rhs)
            .expect("NatVal::shift_left: shift amount exceeds u32::MAX for non-zero value")
    }

    /// `Nat.shiftRight self rhs` (logical right shift; never panics on `rhs >= 64` or `Big`).
    #[inline]
    pub fn shift_right(&self, rhs: &Self) -> Self {
        if rhs.is_zero() {
            return self.clone();
        }
        match (self, rhs) {
            (Self::Small(a), Self::Small(s)) => {
                if *s >= 64 {
                    Self::ZERO
                } else {
                    Self::Small(*a >> *s)
                }
            }
            (Self::Small(_), Self::Big(_)) => Self::ZERO,
            (Self::Big(a), Self::Small(s)) => {
                let bits = a.bits();
                if *s >= bits {
                    Self::ZERO
                } else if bits - *s <= 64 {
                    // Zero-allocation direct extraction into Small(u64).
                    Self::Small(big_shr_to_u64(a, *s))
                } else if bits - *s <= 128 {
                    Self::Big(BigUint::from(big_shr_to_u128(a, *s)))
                } else {
                    Self::Big(a >> (*s as usize))
                }
            }
            // BigUint::bits() returns u64, and rhs > u64::MAX >= a.bits(), so shift yields 0.
            (Self::Big(_), Self::Big(_)) => Self::ZERO,
        }
    }
}

/// Branchless Binary GCD (Stein's algorithm) on `u64` registers — zero division
/// instructions, parallel `sub`/`tzcnt`, and bare `bsf`/`tzcnt` without zero-guard.
#[inline]
pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    b >>= b.trailing_zeros();
    while a != b {
        let d1 = a.wrapping_sub(b);
        let d2 = b.wrapping_sub(a);
        let tz = d1.trailing_zeros();
        let diff = if a > b { d1 } else { d2 };
        a = a.min(b);
        b = diff >> tz;
    }
    a << shift
}

impl PartialEq for NatVal {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a == b,
            (Self::Big(a), Self::Big(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for NatVal {}

impl PartialOrd for NatVal {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NatVal {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a.cmp(b),
            (Self::Small(_), Self::Big(_)) => Ordering::Less,
            (Self::Big(_), Self::Small(_)) => Ordering::Greater,
            (Self::Big(a), Self::Big(b)) => a.cmp(b),
        }
    }
}

impl Hash for NatVal {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Small(v) => {
                0u8.hash(state);
                v.hash(state);
            }
            Self::Big(b) => {
                1u8.hash(state);
                b.hash(state);
            }
        }
    }
}

impl fmt::Display for NatVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Small(v) => write!(f, "{v}"),
            Self::Big(b) => write!(f, "{b}"),
        }
    }
}

impl From<u64> for NatVal {
    #[inline(always)]
    fn from(v: u64) -> Self {
        Self::Small(v)
    }
}

impl From<u128> for NatVal {
    #[inline]
    fn from(v: u128) -> Self {
        Self::from_u128(v)
    }
}

impl From<BigUint> for NatVal {
    #[inline]
    fn from(b: BigUint) -> Self {
        Self::from_biguint(b)
    }
}

// ============================================================================
// Unit Tests (25 cases covering 0, 1, u64::MAX, BigUint overflow/demotion,
// div/mod by 0, pow/shift bounds, bitwise ops, GCD, and decimal parsing)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn n(v: u64) -> NatVal {
        NatVal::Small(v)
    }

    fn n128(v: u128) -> NatVal {
        NatVal::from_u128(v)
    }

    fn dec(s: &str) -> NatVal {
        NatVal::from_decimal_bytes(s.as_bytes()).expect("valid decimal")
    }

    #[test]
    fn test_01_canonical_invariant_and_conversions() {
        let max = n(u64::MAX);
        assert!(max.is_small());
        assert_eq!(max.to_u64(), Some(u64::MAX));
        assert_eq!(max.to_u32_parts(), Some((u32::MAX, u32::MAX)));

        let max_from_big = NatVal::from_biguint(BigUint::from(u64::MAX));
        assert!(max_from_big.is_small());
        assert_eq!(max_from_big, max);

        let two64 = n128(1u128 << 64);
        assert!(!two64.is_small());
        assert_eq!(two64.to_u64(), None);
        assert_eq!(two64.to_u128(), Some(1u128 << 64));
        assert_eq!(two64.bit_len(), 65);
        assert_eq!(NatVal::ZERO.bit_len(), 0);
        assert_eq!(NatVal::ONE.bit_len(), 1);
    }

    #[test]
    fn test_02_succ_and_pred_boundaries() {
        assert_eq!(NatVal::ZERO.pred(), NatVal::ZERO);
        assert_eq!(NatVal::ZERO.succ(), NatVal::ONE);
        assert_eq!(NatVal::ONE.pred(), NatVal::ZERO);

        let max = n(u64::MAX);
        let two64 = max.succ();
        assert!(!two64.is_small());
        assert_eq!(two64, n128(u64::MAX as u128 + 1));

        // Demotion back to Small(u64::MAX)
        let back = two64.pred();
        assert!(back.is_small());
        assert_eq!(back, max);

        // Big succ stays Big
        let two64_plus_1 = two64.succ();
        assert!(!two64_plus_1.is_small());
        assert_eq!(two64_plus_1.pred(), two64);
    }

    #[test]
    fn test_03_add_small_and_overflow_to_big() {
        assert_eq!(n(0).add(&n(0)), n(0));
        assert_eq!(n(123).add(&n(456)), n(579));
        assert_eq!(n(u64::MAX).add(&n(0)), n(u64::MAX));

        // Overflow u64::MAX + 1 -> 2^64 (Big)
        let r1 = n(u64::MAX).add(&n(1));
        assert!(!r1.is_small());
        assert_eq!(r1, n128(1u128 << 64));

        // u64::MAX + u64::MAX = 2^65 - 2
        let r2 = n(u64::MAX).add(&n(u64::MAX));
        assert_eq!(r2, n128((u64::MAX as u128) * 2));

        // Mixed Small/Big and Big/Big
        assert_eq!(r1.add(&n(0)), r1);
        assert_eq!(n(0).add(&r1), r1);
        assert_eq!(n(5).add(&r1), n128((1u128 << 64) + 5));
        assert_eq!(r1.add(&r1), n128(1u128 << 65));
    }

    #[test]
    fn test_04_sub_truncating_and_demotion() {
        assert_eq!(n(0).sub(&n(0)), n(0));
        assert_eq!(n(0).sub(&n(1)), n(0));
        assert_eq!(n(5).sub(&n(10)), n(0));
        assert_eq!(n(10).sub(&n(3)), n(7));
        assert_eq!(n(u64::MAX).sub(&n(u64::MAX)), n(0));

        let two64 = n128(1u128 << 64);
        let two64_plus_5 = n128((1u128 << 64) + 5);

        // Small - Big == 0 always
        assert_eq!(n(u64::MAX).sub(&two64), n(0));

        // Big - Small demoting to Small
        let d1 = two64.sub(&n(1));
        assert!(d1.is_small());
        assert_eq!(d1, n(u64::MAX));

        // Big - Big demoting to Small
        let d2 = two64_plus_5.sub(&two64);
        assert!(d2.is_small());
        assert_eq!(d2, n(5));

        // Big - bigger Big == 0
        assert_eq!(two64.sub(&two64_plus_5), n(0));
        assert_eq!(two64.sub(&two64), n(0));
    }

    #[test]
    fn test_05_mul_small_overflow_and_zero_identities() {
        assert_eq!(n(0).mul(&n(u64::MAX)), n(0));
        assert_eq!(n(u64::MAX).mul(&n(0)), n(0));
        assert_eq!(n(1).mul(&n(u64::MAX)), n(u64::MAX));
        assert_eq!(n(1u64 << 32).mul(&n((1u64 << 32) - 1)), n((1u64 << 32) * ((1u64 << 32) - 1)));

        // Exact overflow boundary: 2^32 * 2^32 = 2^64 (Big)
        let r = n(1u64 << 32).mul(&n(1u64 << 32));
        assert!(!r.is_small());
        assert_eq!(r, n128(1u128 << 64));

        // u64::MAX * u64::MAX
        let sq = n(u64::MAX).mul(&n(u64::MAX));
        assert_eq!(sq, n128((u64::MAX as u128) * (u64::MAX as u128)));

        // Big * 0 == 0, Big * 1 == Big, Big * Big
        assert_eq!(r.mul(&n(0)), n(0));
        assert_eq!(n(0).mul(&r), n(0));
        assert_eq!(r.mul(&n(1)), r);
        assert_eq!(n(1).mul(&r), r);
        assert_eq!(r.mul(&r), dec("340282366920938463463374607431768211456")); // 2^128
    }

    #[test]
    fn test_06_div_by_zero_returns_zero() {
        assert_eq!(n(0).div(&n(0)), n(0));
        assert_eq!(n(1).div(&n(0)), n(0));
        assert_eq!(n(u64::MAX).div(&n(0)), n(0));

        let big = dec("123456789012345678901234567890");
        assert_eq!(big.div(&n(0)), n(0));
    }

    #[test]
    fn test_07_mod_by_zero_returns_dividend() {
        assert_eq!(n(0).mod_(&n(0)), n(0));
        assert_eq!(n(42).mod_(&n(0)), n(42));
        assert_eq!(n(u64::MAX).mod_(&n(0)), n(u64::MAX));

        let big = dec("9999999999999999999999999999999");
        assert_eq!(big.mod_(&n(0)), big);
    }

    #[test]
    fn test_08_div_and_mod_euclidean_identity() {
        let two64 = n128(1u128 << 64);
        let big_a = dec("340282366920938463463374607431768211457"); // 2^128 + 1
        let big_b = dec("18446744073709551619"); // 2^64 + 3

        let pairs = [
            (n(0), n(5)),
            (n(17), n(5)),
            (n(u64::MAX), n(1)),
            (n(u64::MAX), n(u64::MAX)),
            (n(42), two64.clone()),
            (two64.clone(), n(2)),
            (two64.clone(), n(3)),
            (big_a.clone(), n(0)),
            (big_a.clone(), n(1)),
            (big_a.clone(), n(97)),
            (big_a.clone(), big_b.clone()),
            (big_b.clone(), big_a.clone()),
        ];

        for (a, b) in pairs {
            let q = a.div(&b);
            let r = a.mod_(&b);
            // Lean 4 fundamental theorem `Nat.div_add_mod`: b * (a / b) + a % b = a (even when b = 0!)
            assert_eq!(b.mul(&q).add(&r), a, "div_add_mod failed for {a}, {b}");
            if !b.is_zero() {
                assert!(r < b, "remainder must be < divisor for {a}, {b}");
            }
        }

        // Verify demotion on Big / Small: 2^64 / 2 = 2^63 (Small)
        let half = two64.div(&n(2));
        assert!(half.is_small());
        assert_eq!(half, n(1u64 << 63));
    }

    #[test]
    fn test_09_pow_zero_one_and_overflow() {
        // 0 ^ 0 == 1 in Lean 4!
        assert_eq!(n(0).pow(&n(0)), n(1));
        assert_eq!(n(1).pow(&n(0)), n(1));
        assert_eq!(n(u64::MAX).pow(&n(0)), n(1));

        // 0 ^ k == 0 for k >= 1, even huge Big exponent
        let huge = dec("999999999999999999999999999999999999999999");
        assert_eq!(n(0).pow(&n(1)), n(0));
        assert_eq!(n(0).pow(&huge), n(0));

        // 1 ^ k == 1 for any k, even huge Big exponent
        assert_eq!(n(1).pow(&huge), n(1));

        // Powers of 2 across u64 boundary
        assert_eq!(n(2).pow(&n(63)), n(1u64 << 63));
        assert!(n(2).pow(&n(63)).is_small());
        let p64 = n(2).pow(&n(64));
        assert!(!p64.is_small());
        assert_eq!(p64, n128(1u128 << 64));

        // 3 ^ 40 fits in u64; 3 ^ 41 overflows u64 into Big
        assert!(n(3).pow(&n(40)).is_small());
        let p3_41 = n(3).pow(&n(41));
        assert!(!p3_41.is_small());
        assert_eq!(p3_41, n(3).pow(&n(40)).mul(&n(3)));

        // Big ^ 2
        assert_eq!(p64.pow(&n(2)), n(2).pow(&n(128)));

        // checked_pow rejects > u32::MAX for base >= 2 (kernel DoS guard)
        assert_eq!(n(2).checked_pow(&n(u32::MAX as u64 + 1)), None);
        assert_eq!(n(2).checked_pow(&huge), None);
    }

    #[test]
    fn test_10_gcd_small_mixed_and_big() {
        assert_eq!(n(0).gcd(&n(0)), n(0));
        assert_eq!(n(0).gcd(&n(17)), n(17));
        assert_eq!(n(17).gcd(&n(0)), n(17));
        assert_eq!(n(48).gcd(&n(18)), n(6));
        assert_eq!(n(18).gcd(&n(48)), n(6));
        assert_eq!(n(17).gcd(&n(31)), n(1));
        assert_eq!(n(u64::MAX).gcd(&n(u64::MAX)), n(u64::MAX));
        assert_eq!(n(u64::MAX).gcd(&n(u64::MAX - 1)), n(1));

        // Big with 0
        let big = n(2).pow(&n(100));
        assert_eq!(big.gcd(&n(0)), big);
        assert_eq!(n(0).gcd(&big), big);

        // Mixed Big & Small
        assert_eq!(big.gcd(&n(1u64 << 40)), n(1u64 << 40));
        assert_eq!(n(1u64 << 40).gcd(&big), n(1u64 << 40));
        assert_eq!(big.add(&n(1)).gcd(&n(2)), n(1));

        // Big & Big: gcd(6 * 2^80, 9 * 2^70) = 3 * 2^70 (still Big!)
        let g1 = n(6).mul(&n(2).pow(&n(80)));
        let g2 = n(9).mul(&n(2).pow(&n(70)));
        let expected_big = n(3).mul(&n(2).pow(&n(70)));
        assert_eq!(g1.gcd(&g2), expected_big);

        // Big & Big demoting to Small:
        // 2^80 ≡ 6 (mod 10), so 2^80 + 9 ≡ 5 (mod 10) and 2^80 + 19 ≡ 5 (mod 10);
        // difference is 10, both odd and divisible by 5 => gcd == 5!
        let h1 = n(2).pow(&n(80)).add(&n(9));
        let h2 = n(2).pow(&n(80)).add(&n(19));
        let res = h1.gcd(&h2);
        assert!(res.is_small());
        assert_eq!(res, n(5));
    }

    #[test]
    fn test_11_beq_and_ble_total_order() {
        let vals = [
            n(0),
            n(1),
            n(42),
            n(u64::MAX - 1),
            n(u64::MAX),
            n128(1u128 << 64),
            n128((1u128 << 64) + 1),
            n(2).pow(&n(128)),
        ];

        for (i, a) in vals.iter().enumerate() {
            for (j, b) in vals.iter().enumerate() {
                assert_eq!(a.beq(b), i == j);
                assert_eq!(a.ble(b), i <= j);
            }
        }
    }

    #[test]
    fn test_12_bitwise_land_small_mixed_big() {
        assert_eq!(n(0b1100).land(&n(0b1010)), n(0b1000));
        assert_eq!(n(u64::MAX).land(&n(0)), n(0));
        assert_eq!(n(u64::MAX).land(&n(u64::MAX)), n(u64::MAX));

        // Small & Big: zero-alloc low-64 fast path
        let big = n128((0xDEAD_BEEFu128 << 64) | 0xF0F0_1234u128);
        assert_eq!(n(0xFFFF_00FF).land(&big), n(0xF0F0_0034));
        assert_eq!(big.land(&n(0xFFFF_00FF)), n(0xF0F0_0034));

        // Big & Big demoting to Small
        let b1 = n128((1u128 << 64) | 0xAA);
        let b2 = n128((2u128 << 64) | 0xFF);
        let r = b1.land(&b2);
        assert!(r.is_small());
        assert_eq!(r, n(0xAA));

        // Big & Big staying Big
        let b3 = n128((3u128 << 64) | 0x0F);
        let r2 = b1.land(&b3);
        assert!(!r2.is_small());
        assert_eq!(r2, n128((1u128 << 64) | 0x0A));
    }

    #[test]
    fn test_13_bitwise_lor_small_mixed_big() {
        assert_eq!(n(0b1100).lor(&n(0b1010)), n(0b1110));
        assert_eq!(n(0).lor(&n(u64::MAX)), n(u64::MAX));

        let two64 = n128(1u128 << 64);
        assert_eq!(two64.lor(&n(0)), two64);
        assert_eq!(n(0).lor(&two64), two64);
        assert_eq!(two64.lor(&n(0x1234)), n128((1u128 << 64) | 0x1234));
        assert_eq!(n(0x1234).lor(&two64), n128((1u128 << 64) | 0x1234));
        assert_eq!(two64.lor(&n128(2u128 << 64)), n128(3u128 << 64));
    }

    #[test]
    fn test_14_bitwise_xor_small_mixed_big_and_demotion() {
        assert_eq!(n(0b1100).xor(&n(0b1010)), n(0b0110));
        assert_eq!(n(u64::MAX).xor(&n(u64::MAX)), n(0));

        let b1 = n128((1u128 << 64) | 0xF0);
        let b2 = n128((1u128 << 64) | 0x0F);

        // Mixed Big ^ Small always stays Big
        let m = b1.xor(&n(0xFF));
        assert!(!m.is_small());
        assert_eq!(m, b2);
        assert_eq!(n(0xFF).xor(&b1), b2);

        // Big ^ Big cancelling top bit MUST demote to Small!
        let d = b1.xor(&b2);
        assert!(d.is_small());
        assert_eq!(d, n(0xFF));

        // Big ^ same Big == 0 (Small)
        let z = b1.xor(&b1);
        assert!(z.is_small());
        assert_eq!(z, n(0));
    }

    #[test]
    fn test_15_shift_left_boundaries_and_overflow() {
        let huge = dec("99999999999999999999999999999");
        // 0 << anything == 0
        assert_eq!(n(0).shift_left(&n(0)), n(0));
        assert_eq!(n(0).shift_left(&n(100)), n(0));
        assert_eq!(n(0).shift_left(&huge), n(0));

        // x << 0 == x
        assert_eq!(n(u64::MAX).shift_left(&n(0)), n(u64::MAX));
        assert_eq!(n128(1u128 << 64).shift_left(&n(0)), n128(1u128 << 64));

        // Exact u64 bit-width edge: 1 << 63 fits in u64; 1 << 64 overflows to Big
        let s63 = n(1).shift_left(&n(63));
        assert!(s63.is_small());
        assert_eq!(s63, n(1u64 << 63));

        let s64 = n(1).shift_left(&n(64));
        assert!(!s64.is_small());
        assert_eq!(s64, n128(1u128 << 64));

        // 3 << 62 fits in u64; 3 << 63 overflows to Big
        assert!(n(3).shift_left(&n(62)).is_small());
        assert_eq!(n(3).shift_left(&n(62)), n(3u64 << 62));
        assert!(!n(3).shift_left(&n(63)).is_small());
        assert_eq!(n(3).shift_left(&n(63)), n128(3u128 << 63));

        // u64::MAX << 1 overflows to Big
        assert_eq!(n(u64::MAX).shift_left(&n(1)), n128((u64::MAX as u128) << 1));

        // Big << 64
        assert_eq!(s64.shift_left(&n(64)), n(2).pow(&n(128)));

        // checked_shift_left DoS guard
        assert_eq!(n(1).checked_shift_left(&n(u32::MAX as u64 + 1)), None);
        assert_eq!(n(1).checked_shift_left(&huge), None);
    }

    #[test]
    fn test_16_shift_right_boundaries_and_demotion() {
        let huge = dec("99999999999999999999999999999");

        // Small >> s with s >= 64 or Big must yield 0 without panic!
        assert_eq!(n(u64::MAX).shift_right(&n(0)), n(u64::MAX));
        assert_eq!(n(u64::MAX).shift_right(&n(1)), n(u64::MAX >> 1));
        assert_eq!(n(u64::MAX).shift_right(&n(63)), n(1));
        assert_eq!(n(u64::MAX).shift_right(&n(64)), n(0));
        assert_eq!(n(u64::MAX).shift_right(&n(1000)), n(0));
        assert_eq!(n(u64::MAX).shift_right(&n(u64::MAX)), n(0));
        assert_eq!(n(u64::MAX).shift_right(&huge), n(0));

        // Big >> s demoting to Small
        let two64 = n128(1u128 << 64);
        let half = two64.shift_right(&n(1));
        assert!(half.is_small());
        assert_eq!(half, n(1u64 << 63));
        assert_eq!(two64.shift_right(&n(64)), n(1));
        assert_eq!(two64.shift_right(&n(65)), n(0));
        assert_eq!(two64.shift_right(&n(u64::MAX)), n(0));
        assert_eq!(two64.shift_right(&huge), n(0));
    }

    #[test]
    fn test_17_from_decimal_bytes_valid_edges() {
        assert_eq!(NatVal::from_decimal_bytes(b"0"), Some(n(0)));
        assert_eq!(NatVal::from_decimal_bytes(b"0000"), Some(n(0)));
        assert_eq!(NatVal::from_decimal_bytes(b"007"), Some(n(7)));
        assert_eq!(NatVal::from_decimal_bytes(b"1"), Some(n(1)));
        assert_eq!(
            NatVal::from_decimal_bytes(b"9999999999999999999"),
            Some(n(9_999_999_999_999_999_999))
        );

        // Exact u64::MAX (20 digits) -> Small
        let max = NatVal::from_decimal_bytes(b"18446744073709551615").unwrap();
        assert!(max.is_small());
        assert_eq!(max, n(u64::MAX));

        // u64::MAX + 1 (20 digits) -> Big
        let max_p1 = NatVal::from_decimal_bytes(b"18446744073709551616").unwrap();
        assert!(!max_p1.is_small());
        assert_eq!(max_p1, n128(1u128 << 64));

        // 21 digits (10^20) -> Big
        let p20 = NatVal::from_decimal_bytes(b"100000000000000000000").unwrap();
        assert!(!p20.is_small());
        assert_eq!(p20, n(10).pow(&n(20)));

        // Leading zeros + 40-digit number
        let big40 = NatVal::from_decimal_bytes(b"0001234567890123456789012345678901234567890").unwrap();
        assert_eq!(big40.to_string(), "1234567890123456789012345678901234567890");
    }

    #[test]
    fn test_18_from_decimal_bytes_invalid_inputs() {
        assert_eq!(NatVal::from_decimal_bytes(b""), None);
        assert_eq!(NatVal::from_decimal_bytes(b" "), None);
        assert_eq!(NatVal::from_decimal_bytes(b"-1"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"+1"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"12a34"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"00a"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"1844674407370955161a"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"1234567890123456789012345x"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"123\n"), None);
    }

    #[test]
    fn test_19_from_lit_parts_inline_and_cold_bignat() {
        let cold = vec![BigUint::from(1u128 << 64), BigUint::from(42u64)];
        // Inline u64: c == 0
        let v_inline = NatVal::from_lit_parts(0xDEAD_BEEF, 0x1234_5678, 0, &cold);
        assert_eq!(v_inline, n(0x1234_5678_DEAD_BEEF));

        // Cold BigNat: c == 1 -> cold[0] = 2^64 (stays Big)
        let v_big = NatVal::from_lit_parts(0, 0, 1, &cold);
        assert!(!v_big.is_small());
        assert_eq!(v_big, n128(1u128 << 64));

        // Cold BigNat that fits in u64: c == 2 -> cold[1] = 42 (demoted to Small)
        let v_demoted = NatVal::from_lit_parts(0, 0, 2, &cold);
        assert!(v_demoted.is_small());
        assert_eq!(v_demoted, n(42));
    }

    #[test]
    fn test_20_hash_and_eq_consistency() {
        use rustc_hash::FxHashMap;
        let mut map = FxHashMap::default();
        let a = n(u64::MAX);
        let b = n128(1u128 << 64);
        map.insert(a.clone(), "max");
        map.insert(b.clone(), "two64");

        // Reconstructed via arithmetic must hash & compare identically
        assert_eq!(map.get(&b.pred()), Some(&"max"));
        assert_eq!(map.get(&a.succ()), Some(&"two64"));
        assert_eq!(map.get(&n(2).pow(&n(64))), Some(&"two64"));
    }

    #[test]
    fn test_21_display_roundtrip_with_from_decimal_bytes() {
        let samples = [
            n(0),
            n(1),
            n(999_999),
            n(u64::MAX),
            n128(1u128 << 64),
            n(10).pow(&n(50)).sub(&n(1)),
            n(2).pow(&n(256)),
        ];
        for v in samples {
            let s = v.to_string();
            let parsed = NatVal::from_decimal_bytes(s.as_bytes()).unwrap();
            assert_eq!(parsed, v);
        }
    }

    #[test]
    fn test_22_shift_div_mul_identities_across_boundary() {
        // For all x and k: (x << k) >> k == x, x << k == x * 2^k, x >> k == x / 2^k
        let xs = [n(0), n(1), n(0xABCD_1234), n(u64::MAX), n(2).pow(&n(70)).add(&n(12345))];
        for x in &xs {
            for k in [0u64, 1, 7, 32, 63, 64, 65, 100] {
                let kv = n(k);
                let two_k = n(2).pow(&kv);
                let shl = x.shift_left(&kv);
                assert_eq!(shl, x.mul(&two_k));
                assert_eq!(shl.shift_right(&kv), *x);
                assert_eq!(x.shift_right(&kv), x.div(&two_k));
            }
        }
    }

    #[test]
    fn test_23_bitwise_de_morgan_and_identities_big() {
        let a = dec("1234567890123456789012345678901234567890");
        let b = dec("9876543210987654321098765432109876543210");
        // (a & b) + (a | b) == a + b
        assert_eq!(a.land(&b).add(&a.lor(&b)), a.add(&b));
        // (a ^ b) + 2 * (a & b) == a + b
        assert_eq!(a.xor(&b).add(&a.land(&b).mul(&n(2))), a.add(&b));
        // (a ^ b) ^ b == a
        assert_eq!(a.xor(&b).xor(&b), a);
    }

    #[test]
    fn test_24_gcd_divisibility_and_coprimality_big() {
        let a = dec("314159265358979323846264338327950288");
        let b = dec("271828182845904523536028747135266249");
        let g = a.gcd(&b);
        assert_eq!(a.mod_(&g), n(0));
        assert_eq!(b.mod_(&g), n(0));
        // (a / g) and (b / g) must be coprime!
        assert_eq!(a.div(&g).gcd(&b.div(&g)), n(1));
    }

    #[test]
    fn test_25_large_multi_chunk_decimal_parsing() {
        // 100-digit decimal string (tests 6 chunks of 19 + remainder)
        let s = "9876543210".repeat(10);
        let v = NatVal::from_decimal_bytes(s.as_bytes()).unwrap();
        assert!(!v.is_small());
        assert_eq!(v.to_string(), s);
        // Verify arithmetic on 100-digit value: (v + 1) - 1 == v
        assert_eq!(v.succ().pred(), v);
    }
}

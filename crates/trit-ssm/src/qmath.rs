//! Fixed-point primitives of the ternary SSM (v0.2 spec, section 3).
//!
//! `Qk` means value = integer / 2^k. Every operation is exact integer
//! arithmetic with no wrapping, so x86 and ARM give identical results.

/// Rounding arithmetic right shift: `x / 2^s` rounded half up (towards
/// positive infinity on ties), and `x` itself when `s == 0`.
///
/// Callers keep `s <= 62` and `|x| < 2^62`, so the rounding bias cannot
/// overflow.
#[inline]
pub const fn rshr(x: i64, s: u32) -> i64 {
    if s == 0 { x } else { (x + (1 << (s - 1))) >> s }
}

/// Clamps to `i16`.
#[inline]
pub const fn sat16(x: i64) -> i16 {
    if x > i16::MAX as i64 {
        i16::MAX
    } else if x < i16::MIN as i64 {
        i16::MIN
    } else {
        x as i16
    }
}

/// Bound of the SSM state: [`sat30`] clamps to `-SAT30_MAX..=SAT30_MAX`.
pub const SAT30_MAX: i32 = 1 << 30;

/// Clamps to `-2^30..=2^30`, the range of the Q16 SSM state.
#[inline]
pub const fn sat30(x: i64) -> i32 {
    if x > SAT30_MAX as i64 {
        SAT30_MAX
    } else if x < -(SAT30_MAX as i64) {
        -SAT30_MAX
    } else {
        x as i32
    }
}

/// Exact floor of the square root.
#[inline]
pub const fn isqrt(x: u64) -> u64 {
    x.isqrt()
}

/// Number of entries in [`EXP`]: indices `0..=4096`.
pub const EXP_LEN: usize = 4097;

/// `EXP[k] = max(1, round(65536 * e^(-k / 256)))`, u32 Q16, ties rounded up.
///
/// The softmax indexes it with the logit gap in Q8 nats, clamped to 4096.
/// The table is fixed by the spec, not stored in `.tssm` files.
pub static EXP: [u32; EXP_LEN] = exp_table();

/// Builds [`EXP`] in Q64 integer arithmetic. `r = e^(-1/256)` comes from its
/// alternating Taylor series and `e^(-k/256)` from `k` truncating
/// multiplications by `r`. Each step loses under one unit of 2^-64, so the
/// Q16 values are off by less than 2^-35, while every exact value is more
/// than 1/5000 away from a rounding tie (checked in high precision when the
/// table was written), so each rounds the same as the exact value.
const fn exp_table() -> [u32; EXP_LEN] {
    const ONE: u128 = 1 << 64;
    let mut r = ONE;
    let mut term = ONE;
    let mut n = 1;
    while n <= 12 {
        term /= 256 * n;
        if n % 2 == 1 {
            r -= term;
        } else {
            r += term;
        }
        n += 1;
    }
    let mut table = [0u32; EXP_LEN];
    let mut v = ONE;
    let mut k = 0;
    while k < EXP_LEN {
        let q16 = ((v << 16) + (1 << 63)) >> 64;
        table[k] = if q16 == 0 { 1 } else { q16 as u32 };
        v = (v * r) >> 64;
        k += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn rshr_rounds_half_up() {
        assert_eq!(rshr(5, 0), 5);
        assert_eq!(rshr(-5, 0), -5);
        assert_eq!(rshr(i64::MIN, 0), i64::MIN);
        assert_eq!(rshr(3, 1), 2);
        assert_eq!(rshr(-3, 1), -1);
        assert_eq!(rshr(-4, 1), -2);
        assert_eq!(rshr(5, 2), 1);
        assert_eq!(rshr(6, 2), 2);
        assert_eq!(rshr(-6, 2), -1);
        assert_eq!(rshr(-7, 2), -2);
        assert_eq!(rshr((1 << 62) - 1, 62), 1);
        assert_eq!(rshr(-(1 << 62), 62), -1);
        for x in -1000..1000 {
            for s in 1..8 {
                let d = 1i64 << s;
                assert_eq!(rshr(x, s), (2 * x + d).div_euclid(2 * d), "x={x} s={s}");
            }
        }
    }

    #[test]
    fn saturation_bounds() {
        assert_eq!(sat16(40_000), 32767);
        assert_eq!(sat16(-40_000), -32768);
        assert_eq!(sat16(-32768), -32768);
        assert_eq!(sat16(123), 123);
        assert_eq!(sat30(1 << 40), 1 << 30);
        assert_eq!(sat30(-(1 << 40)), -(1 << 30));
        assert_eq!(sat30((1 << 30) - 1), (1 << 30) - 1);
        assert_eq!(sat30(-(1 << 30)), -(1 << 30));
    }

    #[test]
    fn isqrt_is_floor() {
        for x in 0..100_000u64 {
            let r = isqrt(x);
            assert!(r * r <= x && (r + 1) * (r + 1) > x, "x={x}");
        }
        assert_eq!(isqrt(u64::MAX), u64::from(u32::MAX));
        assert_eq!(isqrt((1 << 62) - 1), (1 << 31) - 1);
    }

    #[test]
    fn exp_table_matches_spec() {
        assert_eq!(EXP[0], 65536);
        assert_eq!(EXP[1], 65280);
        assert_eq!(EXP[256], 24109);
        assert_eq!(EXP[1000], 1318);
        assert_eq!(EXP[2735], 2);
        assert_eq!(EXP[2736], 1);
        assert_eq!(EXP[4096], 1);
        assert!(EXP.windows(2).all(|w| w[0] >= w[1]));
        assert_eq!(EXP.iter().map(|&e| u64::from(e)).sum::<u64>(), 16_811_002);
        // Digest of the big-endian table computed independently in 60-digit
        // decimal arithmetic.
        let bytes: Vec<u8> = EXP.iter().flat_map(|e| e.to_be_bytes()).collect();
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "dfd812a4c386daa744631c9c8478f8d937f79a14b152f6f06c2f07054db0a4fb"
        );
    }
}

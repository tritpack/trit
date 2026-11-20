//! Exact integer normalization of Q8 logits.
use crate::{Dist256, qmath::EXP};

/// Converts 256 Q8 logits to positive frequencies totaling 65536.
pub fn softmax(logits: &[i16; 256]) -> Dist256 {
    let max = *logits.iter().max().unwrap();
    let argmax = logits.iter().position(|&x| x == max).unwrap();
    let e = logits.map(|x| EXP[(i32::from(max) - i32::from(x)).min(4096) as usize]);
    let sum: u64 = e.iter().map(|&x| u64::from(x)).sum();
    let reciprocal = (1u64 << 32).div_ceil(sum);
    let mut f = e.map(|x| (1 + divide(u64::from(x) * 65280, sum, reciprocal)) as u16);
    let total: u32 = f.iter().map(|&x| u32::from(x)).sum();
    f[argmax] += (65536 - total) as u16;
    f
}

// For m = ceil(2^32/d) and n < 2^32, 0 <= n*m/2^32 - n/d < 1.
// Thus q is floor(n/d) or floor(n/d)+1; one comparison corrects it.
// Here n <= 65536*65280 < 2^32 and d >= 65536+255, so n*m < 2^48.
fn divide(n: u64, d: u64, reciprocal: u64) -> u64 {
    let q = (n * reciprocal) >> 32;
    q - u64::from(q * d > n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn reciprocal_matches_division(n in 0u64..=65536*65280, d in 65791u64..=1<<24) {
            prop_assert_eq!(divide(n, d, (1u64 << 32).div_ceil(d)), n / d);
        }
        #[test]
        fn random_logits_are_valid(logits in prop::collection::vec(any::<i16>(), 256)) {
            let logits: [i16; 256] = logits.try_into().unwrap();
            let got = softmax(&logits);
            prop_assert!(crate::is_valid_dist(&got));
            let max = *logits.iter().max().unwrap();
            let e = logits.map(|x| u64::from(EXP[(i32::from(max) - i32::from(x)).min(4096) as usize]));
            let sum: u64 = e.iter().sum();
            let mut want = e.map(|v| (1 + v * 65280 / sum) as u16);
            let total: u32 = want.iter().map(|&v| u32::from(v)).sum();
            want[logits.iter().position(|&v| v == max).unwrap()] += (65536 - total) as u16;
            prop_assert_eq!(got, want);
        }
    }
    #[test]
    fn edges() {
        assert_eq!(softmax(&[0; 256]), [256; 256]);
        let mut x = [i16::MIN; 256];
        x[17] = i16::MAX;
        let d = softmax(&x);
        assert!(crate::is_valid_dist(&d));
        assert!(d[17] > 64000);
        x[18] = i16::MAX;
        let d = softmax(&x);
        assert!(d[17] >= d[18]);
        assert!(crate::is_valid_dist(&d));
    }

    #[test]
    fn reciprocal_boundary_numerators() {
        for d in 65791u64..=1 << 24 {
            let m = (1u64 << 32).div_ceil(d);
            let top = 65536 * 65280;
            let multiple = top / d * d;
            for n in [0, d - 1, d, d + 1, multiple - 1, multiple, top] {
                assert_eq!(divide(n, d, m), n / d);
            }
        }
    }
}

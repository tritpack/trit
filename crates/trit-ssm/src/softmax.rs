//! Exact integer normalization of Q8 logits.
use crate::{Dist256, qmath::EXP};

/// Converts 256 Q8 logits to positive frequencies totaling 65536.
pub fn softmax(logits: &[i16; 256]) -> Dist256 {
    let max = *logits.iter().max().unwrap();
    let argmax = logits.iter().position(|&x| x == max).unwrap();
    let e = logits.map(|x| EXP[(i32::from(max) - i32::from(x)).min(4096) as usize]);
    let sum: u64 = e.iter().map(|&x| u64::from(x)).sum();
    let mut f = e.map(|x| (1 + u64::from(x) * 65280 / sum) as u16);
    let total: u32 = f.iter().map(|&x| u32::from(x)).sum();
    f[argmax] += (65536 - total) as u16;
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn random_logits_are_valid(logits in prop::collection::vec(any::<i16>(), 256)) {
            let logits: [i16; 256] = logits.try_into().unwrap();
            prop_assert!(crate::is_valid_dist(&softmax(&logits)));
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
}

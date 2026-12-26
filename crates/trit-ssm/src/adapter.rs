//! Turns a once-per-byte [`BytePredictor`] into a per-bit [`BitModel`].

use crate::fixed::{PROB_ONE, clamp_prob};
use crate::{BitCtx, BitModel, BytePredictor};

/// Codes a byte as 8 decisions down a 256-leaf binary tree, most significant
/// bit first.
///
/// [`BytePredictor::predict`] runs once per byte, at the first bit. Its
/// distribution is summed into the masses of every tree node, and each node
/// probability is the mass of the one-branch over the mass of the node, so
/// every bit costs O(1).
/// [`BytePredictor::update`] runs once the eighth bit is known.
pub struct ByteToBit<P> {
    predictor: P,
    /// heap-ordered internal node masses, with the byte frequencies as leaves.
    mass: [u32; 256],
    leaves: crate::Dist256,
    /// Bits of the current byte seen so far, behind a leading one.
    partial: u32,
    fresh: bool,
}

impl<P: BytePredictor> ByteToBit<P> {
    pub fn new(predictor: P) -> Self {
        Self {
            predictor,
            mass: [0; 256],
            leaves: [0; 256],
            partial: 1,
            fresh: false,
        }
    }

    /// Resets the predictor and starts a new byte.
    pub fn reset(&mut self) {
        self.predictor.reset();
        self.partial = 1;
        self.fresh = false;
    }

    pub fn predictor(&self) -> &P {
        &self.predictor
    }

    pub fn predictor_mut(&mut self) -> &mut P {
        &mut self.predictor
    }

    pub fn into_inner(self) -> P {
        self.predictor
    }

    fn load_distribution(&mut self) {
        let dist = self.predictor.predict();
        debug_assert!(crate::is_valid_dist(dist));
        self.leaves = *dist;
        for (parent, &[a, b]) in self.mass[128..].iter_mut().zip(dist.as_chunks::<2>().0) {
            *parent = u32::from(a) + u32::from(b);
        }
        let mut width = 64;
        while width > 0 {
            // Level `width..2 * width` sums its children in `2 * width..4 * width`.
            let (parents, children) = self.mass.split_at_mut(2 * width);
            for (parent, pair) in parents[width..].iter_mut().zip(children.as_chunks::<2>().0) {
                *parent = pair[0] + pair[1];
            }
            width /= 2;
        }
        self.fresh = true;
    }
}

impl<P: BytePredictor> BitModel for ByteToBit<P> {
    #[inline]
    fn p1(&mut self, ctx: &BitCtx) -> u16 {
        debug_assert_eq!(
            (1u32 << ctx.bits_seen) | u32::from(ctx.prefix),
            self.partial,
            "BitCtx does not match the bits this model was updated with"
        );
        if !self.fresh {
            self.load_distribution();
        }
        let node_index = (self.partial & 0xFF) as usize;
        let node = self.mass[node_index];
        let ones = if node_index < 128 {
            self.mass[2 * node_index + 1]
        } else {
            u32::from(self.leaves[(2 * node_index + 1) & 255])
        };
        clamp_prob((ones * u32::from(PROB_ONE) + node / 2) / node)
    }

    #[inline]
    fn update(&mut self, bit: bool) {
        self.partial = (self.partial << 1) | u32::from(bit);
        if self.partial >= 256 {
            self.predictor.update(self.partial as u8);
            self.partial = 1;
            self.fresh = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dist256, ModelId};

    /// Fixed distribution that counts its calls.
    struct Fixed {
        dist: Dist256,
        predicts: usize,
        updates: Vec<u8>,
    }

    impl Fixed {
        fn new(dist: Dist256) -> Self {
            Self {
                dist,
                predicts: 0,
                updates: Vec::new(),
            }
        }
    }

    impl BytePredictor for Fixed {
        fn reset(&mut self) {}
        fn predict(&mut self) -> &Dist256 {
            self.predicts += 1;
            &self.dist
        }
        fn update(&mut self, byte: u8) {
            self.updates.push(byte);
        }
        fn model_id(&self) -> ModelId {
            ModelId {
                id: 0,
                weights_hash: [0; 32],
            }
        }
    }

    fn feed(model: &mut ByteToBit<Fixed>, byte: u8) -> Vec<u16> {
        let mut probs = Vec::new();
        for k in 0..8u8 {
            let ctx = BitCtx {
                byte_index: 0,
                bits_seen: k,
                prefix: if k == 0 { 0 } else { byte >> (8 - k) },
            };
            probs.push(model.p1(&ctx));
            model.update(byte >> (7 - k) & 1 == 1);
        }
        probs
    }

    #[test]
    fn predicts_once_per_byte() {
        let mut model = ByteToBit::new(Fixed::new([256; 256]));
        let data = b"hello, trit";
        for &b in data {
            feed(&mut model, b);
        }
        assert_eq!(model.predictor().predicts, data.len());
        assert_eq!(model.predictor().updates, data);
    }

    #[test]
    fn uniform_distribution_gives_even_bits() {
        let mut model = ByteToBit::new(Fixed::new([256; 256]));
        assert_eq!(feed(&mut model, 0xA5), vec![2048; 8]);
    }

    #[test]
    fn node_probabilities_follow_the_tree() {
        let mut dist = [1u16; 256];
        dist[b'a' as usize] = (65536 - 255 - 3 * 4096) as u16;
        dist[b'b' as usize] = 3 * 4096 + 1;
        let mut model = ByteToBit::new(Fixed::new(dist));
        // 'a' = 0110_0001, 'b' = 0110_0010: they share six bits.
        let probs = feed(&mut model, b'a');
        // Only the 128 single-count bytes above 0x7F have bit 7 set.
        assert_eq!(probs[0], 8);
        assert!(probs[1] > 4090 && probs[2] > 4090);
        assert!(probs[3] < 5 && probs[4] < 5 && probs[5] < 5);
        // Node 0110_00xx holds 1 + 'a' + 'b' + 1; its one-branch is 'b' + 1.
        assert_eq!(probs[6], 771);
        assert_eq!(probs[7], 4095);
    }

    #[test]
    fn product_of_bit_probabilities_matches_the_byte() {
        let mut dist = [0u16; 256];
        let mut seed = 0x1234_5678u32;
        let mut rest = 65536u32;
        for (i, slot) in dist.iter_mut().enumerate() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let left = 255 - i as u32;
            let f = if left == 0 {
                rest
            } else {
                1 + (seed % 400).min(rest - left - 1)
            };
            *slot = f as u16;
            rest -= f;
        }
        assert!(crate::is_valid_dist(&dist));
        let mut model = ByteToBit::new(Fixed::new(dist));
        for b in [0u8, 1, 77, 128, 200, 255] {
            let probs = feed(&mut model, b);
            // Multiply the chosen-branch probabilities in 16.16 fixed point.
            let mut p = 1u64 << 32;
            for (k, &p1) in probs.iter().enumerate() {
                let one = b >> (7 - k) & 1 == 1;
                let q = if one {
                    u64::from(p1)
                } else {
                    4096 - u64::from(p1)
                };
                p = p * q / 4096;
            }
            let expected = (u64::from(dist[b as usize]) << 32) / 65536;
            let diff = p.abs_diff(expected);
            assert!(diff * 50 <= expected, "byte {b}: {p} vs {expected}");
        }
    }
}

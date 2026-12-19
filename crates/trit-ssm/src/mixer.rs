//! Logistic mixing of bit predictions in the stretch domain.

use crate::fixed::{STRETCH_MAX, squash, stretch};

/// Default learning rate for [`Mixer::new`].
pub const DEFAULT_LEARNING_RATE: i32 = 6;

/// Match-length buckets the mixer distinguishes, see [`match_bucket`].
pub const MATCH_BUCKETS: usize = 4;
/// Weight sets needed to select by (bit position, match bucket).
pub const MIXER_CONTEXTS: usize = 8 * MATCH_BUCKETS;

/// Buckets a match length: none, short, medium, long.
#[inline]
pub const fn match_bucket(match_len: usize) -> usize {
    match match_len {
        0 => 0,
        1..16 => 1,
        16..32 => 2,
        _ => 3,
    }
}

/// Weight-set index for a bit position (`0..=7`) and the current match
/// length, in `0..MIXER_CONTEXTS`.
#[inline]
pub const fn mixer_context(bits_seen: u8, match_len: usize) -> usize {
    bits_seen as usize * MATCH_BUCKETS + match_bucket(match_len)
}

/// Weights are 16.16 fixed point.
const WEIGHT_ONE: i32 = 1 << 16;
const WEIGHT_LIMIT: i32 = 16 * WEIGHT_ONE;

/// Single-layer logistic mixer of `N` inputs with selectable weight sets.
///
/// Per bit: [`set_context`](Self::set_context), one [`add`](Self::add) per
/// input, [`mix`](Self::mix), then [`update`](Self::update) with the coded
/// bit. All arithmetic is integer, so the output is identical on every
/// platform.
#[derive(Clone, Debug)]
pub struct Mixer<const N: usize> {
    weights: Vec<[i32; N]>,
    inputs: [i32; N],
    added: usize,
    context: usize,
    pr: u16,
    learning_rate: i32,
}

impl<const N: usize> Mixer<N> {
    /// `n_contexts` weight sets of `N` weights each. Weights start at
    /// `1 / N`, so the first prediction averages the inputs' logits.
    /// `learning_rate` scales each step; [`DEFAULT_LEARNING_RATE`] suits
    /// most uses.
    pub fn new(n_contexts: usize, learning_rate: i32) -> Self {
        assert!(N > 0 && n_contexts > 0, "mixer needs inputs and contexts");
        assert!(
            (1..=1024).contains(&learning_rate),
            "learning rate out of range"
        );
        let mut mixer = Self {
            weights: vec![[0; N]; n_contexts],
            inputs: [0; N],
            added: 0,
            context: 0,
            pr: 2048,
            learning_rate,
        };
        mixer.reset();
        mixer
    }

    /// Restores the initial weights and clears pending inputs.
    pub fn reset(&mut self) {
        let w = WEIGHT_ONE / N as i32;
        self.weights.fill([w; N]);
        self.added = 0;
        self.context = 0;
        self.pr = 2048;
    }

    pub const fn n_inputs(&self) -> usize {
        N
    }

    /// Selects the weight set for the next [`mix`](Self::mix).
    #[inline]
    pub fn set_context(&mut self, context: usize) {
        assert!(context < self.weights.len(), "mixer context out of range");
        self.context = context;
    }

    /// Adds an input in the stretch domain; it is clamped to `-2047..=2047`.
    #[inline]
    pub fn add(&mut self, st: i32) {
        assert!(self.added < N, "too many mixer inputs");
        self.inputs[self.added] = st.clamp(-STRETCH_MAX, STRETCH_MAX);
        self.added += 1;
    }

    /// Adds a 12-bit probability as an input.
    #[inline]
    pub fn add_prob(&mut self, p1: u16) {
        self.add(stretch(p1));
    }

    /// Adds one 12-bit probability per input, then [`mix`](Self::mix)es them.
    #[inline(always)]
    pub fn mix_probs(&mut self, probs: [u16; N]) -> u16 {
        assert_eq!(self.added, 0, "mixer inputs already added");
        self.inputs = probs.map(stretch);
        self.added = N;
        self.mix()
    }

    /// Mixes the inputs added since the last update into a 12-bit `P(1)`.
    #[inline(always)]
    pub fn mix(&mut self) -> u16 {
        assert_eq!(self.added, N, "missing mixer inputs");
        let weights = &self.weights[self.context];
        let mut dot = 0i64;
        for (&x, &w) in self.inputs.iter().zip(weights) {
            // |x| <= 2047 and |w| <= 2^20, so each product fits in an i32.
            dot += i64::from(x * w);
        }
        let st = (dot + (1 << 15)) >> 16;
        self.pr = squash(st.clamp(-i64::from(STRETCH_MAX), i64::from(STRETCH_MAX)) as i32);
        self.pr
    }

    /// Trains the selected weight set toward `bit` and clears the inputs.
    #[inline]
    pub fn update(&mut self, bit: bool) {
        let err = (i32::from(bit) << 12) - i32::from(self.pr);
        let step = err * self.learning_rate;
        let weights = &mut self.weights[self.context];
        // the maximum magnitude including rounding is 2047 * 4095 * 256 + 8192.
        if self.learning_rate <= 256 {
            for (&x, w) in self.inputs.iter().zip(weights) {
                let delta = (x * step + (1 << 13)) >> 14;
                *w = (*w + delta).clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
            }
        } else {
            for (&x, w) in self.inputs.iter().zip(weights) {
                let delta = ((i64::from(x) * i64::from(step) + (1 << 13)) >> 14) as i32;
                *w = (*w + delta).clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
            }
        }
        self.added = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contexts_cover_bits_and_match_states() {
        assert_eq!(mixer_context(0, 0), 0);
        assert_eq!(mixer_context(0, 5), 1);
        assert_eq!(mixer_context(0, 16), 2);
        assert_eq!(mixer_context(7, 1000), MIXER_CONTEXTS - 1);
    }

    #[test]
    fn starts_by_averaging_logits() {
        let mut m = Mixer::<2>::new(1, DEFAULT_LEARNING_RATE);
        m.add_prob(3000);
        m.add_prob(3000);
        let p = m.mix();
        assert!(p.abs_diff(3000) <= 2, "{p}");
    }

    #[test]
    fn learns_to_trust_the_good_input() {
        let mut m = Mixer::<2>::new(1, DEFAULT_LEARNING_RATE);
        let mut seed = 7u32;
        for _ in 0..20_000 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let bit = seed & 1 == 1;
            // Input 0 knows the bit; input 1 claims the opposite.
            m.add_prob(if bit { 3900 } else { 196 });
            m.add_prob(if bit { 196 } else { 3900 });
            m.mix();
            m.update(bit);
        }
        m.add_prob(3900);
        m.add_prob(196);
        assert!(m.mix() > 4000);
    }

    #[test]
    fn weight_sets_are_independent() {
        let mut m = Mixer::<1>::new(2, DEFAULT_LEARNING_RATE);
        for _ in 0..1000 {
            m.set_context(1);
            m.add_prob(3000);
            m.mix();
            m.update(true);
        }
        m.set_context(0);
        m.add_prob(3000);
        assert!(m.mix().abs_diff(3000) <= 2);
        m.update(true);
        m.set_context(1);
        m.add_prob(3000);
        assert!(m.mix() > 3500);
    }

    #[test]
    fn update_matches_wide_arithmetic_across_learning_rates() {
        for rate in [1, DEFAULT_LEARNING_RATE, 256, 257, 1024] {
            for bit in [false, true] {
                let mut mixer = Mixer::<4>::new(1, rate);
                mixer.mix_probs([1, 4095, 4095, 4095]);
                let err = (i64::from(bit) << 12) - i64::from(mixer.pr);
                let expected = mixer.inputs.map(|x| {
                    let delta = (i64::from(x) * err * i64::from(rate) + (1 << 13)) >> 14;
                    (WEIGHT_ONE / 4 + delta as i32).clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT)
                });
                mixer.update(bit);
                assert_eq!(mixer.weights[0], expected);
            }
        }
    }

    #[test]
    fn saturated_inputs_stay_in_range() {
        let mut m = Mixer::<3>::new(1, 1024);
        for i in 0..10_000 {
            for _ in 0..3 {
                m.add(i32::MAX);
            }
            let p = m.mix();
            assert!((1..=4095).contains(&p));
            m.update(i % 3 == 0);
        }
    }
}

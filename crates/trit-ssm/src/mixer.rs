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

/// Single-layer logistic mixer with selectable weight sets.
///
/// Per bit: [`set_context`](Self::set_context), one [`add`](Self::add) per
/// input, [`mix`](Self::mix), then [`update`](Self::update) with the coded
/// bit. All arithmetic is integer, so the output is identical on every
/// platform.
#[derive(Clone, Debug)]
pub struct Mixer {
    n_inputs: usize,
    n_contexts: usize,
    weights: Vec<i32>,
    inputs: Vec<i32>,
    context: usize,
    pr: u16,
    learning_rate: i32,
}

impl Mixer {
    /// `n_contexts` weight sets of `n_inputs` weights each. Weights start at
    /// `1 / n_inputs`, so the first prediction averages the inputs' logits.
    /// `learning_rate` scales each step; [`DEFAULT_LEARNING_RATE`] suits
    /// most uses.
    pub fn new(n_inputs: usize, n_contexts: usize, learning_rate: i32) -> Self {
        assert!(
            n_inputs > 0 && n_contexts > 0,
            "mixer needs inputs and contexts"
        );
        assert!(
            (1..=1024).contains(&learning_rate),
            "learning rate out of range"
        );
        let mut mixer = Self {
            n_inputs,
            n_contexts,
            weights: vec![0; n_inputs * n_contexts],
            inputs: Vec::with_capacity(n_inputs),
            context: 0,
            pr: 2048,
            learning_rate,
        };
        mixer.reset();
        mixer
    }

    /// Restores the initial weights and clears pending inputs.
    pub fn reset(&mut self) {
        let w = WEIGHT_ONE / self.n_inputs as i32;
        self.weights.fill(w);
        self.inputs.clear();
        self.context = 0;
        self.pr = 2048;
    }

    pub fn n_inputs(&self) -> usize {
        self.n_inputs
    }

    /// Selects the weight set for the next [`mix`](Self::mix).
    #[inline]
    pub fn set_context(&mut self, context: usize) {
        assert!(context < self.n_contexts, "mixer context out of range");
        self.context = context;
    }

    /// Adds an input in the stretch domain; it is clamped to `-2047..=2047`.
    #[inline]
    pub fn add(&mut self, st: i32) {
        assert!(self.inputs.len() < self.n_inputs, "too many mixer inputs");
        self.inputs.push(st.clamp(-STRETCH_MAX, STRETCH_MAX));
    }

    /// Adds a 12-bit probability as an input.
    #[inline]
    pub fn add_prob(&mut self, p1: u16) {
        self.add(stretch(p1));
    }

    /// Mixes the inputs added since the last update into a 12-bit `P(1)`.
    pub fn mix(&mut self) -> u16 {
        assert_eq!(self.inputs.len(), self.n_inputs, "missing mixer inputs");
        let dot: i64 = self
            .inputs
            .iter()
            .zip(self.set())
            .map(|(&x, &w)| i64::from(x) * i64::from(w))
            .sum();
        let st = (dot + (1 << 15)) >> 16;
        self.pr = squash(st.clamp(-i64::from(STRETCH_MAX), i64::from(STRETCH_MAX)) as i32);
        self.pr
    }

    /// Trains the selected weight set toward `bit` and clears the inputs.
    pub fn update(&mut self, bit: bool) {
        let err = (i32::from(bit) << 12) - i32::from(self.pr);
        let step = i64::from(err) * i64::from(self.learning_rate);
        let start = self.context * self.n_inputs;
        let weights = &mut self.weights[start..start + self.n_inputs];
        for (w, &x) in weights.iter_mut().zip(&self.inputs) {
            let delta = (i64::from(x) * step + (1 << 13)) >> 14;
            *w = (i64::from(*w) + delta).clamp(-i64::from(WEIGHT_LIMIT), i64::from(WEIGHT_LIMIT))
                as i32;
        }
        self.inputs.clear();
    }

    fn set(&self) -> &[i32] {
        let start = self.context * self.n_inputs;
        &self.weights[start..start + self.n_inputs]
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
        let mut m = Mixer::new(2, 1, DEFAULT_LEARNING_RATE);
        m.add_prob(3000);
        m.add_prob(3000);
        let p = m.mix();
        assert!(p.abs_diff(3000) <= 2, "{p}");
    }

    #[test]
    fn learns_to_trust_the_good_input() {
        let mut m = Mixer::new(2, 1, DEFAULT_LEARNING_RATE);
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
        let mut m = Mixer::new(1, 2, DEFAULT_LEARNING_RATE);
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
    fn saturated_inputs_stay_in_range() {
        let mut m = Mixer::new(3, 1, 1024);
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

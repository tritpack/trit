//! Adaptive binary probability counter.

use crate::fixed::clamp_prob;

/// `RECIPROCAL[n] = 65536 / (n + 1.5)`, so the first updates move fast and
/// later ones settle into a running average over about `limit` events.
const RECIPROCAL: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        t[n] = (2 * 65536) / (2 * n as u32 + 3);
        n += 1;
    }
    t
};

/// A 16-bit probability of a one with an adaptation count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Counter {
    p: u16,
    n: u8,
}

impl Default for Counter {
    fn default() -> Self {
        Self::new()
    }
}

impl Counter {
    pub const fn new() -> Self {
        Self { p: 32768, n: 0 }
    }

    #[inline]
    pub(crate) const fn pack(self) -> [u8; 3] {
        let [lo, hi] = self.p.to_le_bytes();
        [lo, hi, self.n]
    }

    #[inline]
    pub(crate) const fn unpack([lo, hi, n]: [u8; 3]) -> Self {
        Self {
            p: u16::from_le_bytes([lo, hi]),
            n,
        }
    }

    #[inline]
    pub(crate) const fn pack_word(self) -> u32 {
        (self.p ^ 0x8000) as u32 | ((self.n as u32) << 16)
    }

    #[inline]
    pub(crate) const fn unpack_word(word: u32) -> Self {
        Self {
            p: word as u16 ^ 0x8000,
            n: (word >> 16) as u8,
        }
    }

    /// 12-bit `P(1)` in `1..=4095`.
    #[inline]
    pub const fn p1(self) -> u16 {
        clamp_prob(self.p as u32 >> 4)
    }

    /// Moves the probability toward `bit` at rate `1 / (n + 1.5)`, with `n`
    /// capped at `limit` (at most 255).
    #[inline]
    pub fn update(&mut self, bit: bool, limit: u8) {
        let r = RECIPROCAL[usize::from(self.n)];
        let p = u32::from(self.p);
        let p = if bit {
            p + (((65535 - p) * r) >> 16)
        } else {
            p - ((p * r) >> 16)
        };
        self.p = p as u16;
        if self.n < limit {
            self.n += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_biased_stream() {
        let mut c = Counter::new();
        assert_eq!(c.p1(), 2048);
        for i in 0..1000 {
            c.update(i % 10 != 0, 255);
        }
        assert!((3500..=3900).contains(&c.p1()), "{}", c.p1());
    }

    #[test]
    fn saturates_inside_the_codable_range() {
        let mut c = Counter::new();
        for _ in 0..100_000 {
            c.update(true, 30);
        }
        assert!(c.p1() >= 4094);
        for _ in 0..100_000 {
            c.update(false, 30);
        }
        assert_eq!(c.p1(), 1);
    }
}

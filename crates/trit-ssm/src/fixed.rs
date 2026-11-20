//! Fixed-point logistic helpers shared by every model and the mixer.
//!
//! Probabilities are 12-bit (`1..=4095` means `P(1)` in units of 1/4096).
//! The stretch domain is `ln(p / (1 - p))` scaled by 256 and clamped to
//! `-2047..=2047`. Both tables are built at compile time by `const fn`.

/// Probability scale: `P(1) = p / PROB_ONE`.
pub const PROB_ONE: u16 = 4096;
pub const PROB_MIN: u16 = 1;
pub const PROB_MAX: u16 = PROB_ONE - 1;
/// Largest magnitude in the stretch domain.
pub const STRETCH_MAX: i32 = 2047;

/// `4096 / (1 + e^(-d / 256))` at `d = -2048, -1920, ..., 2048`: the lower
/// half of lpaq1's table, mirrored so that `squash(-d) = 4096 - squash(d)`.
const SQUASH_KNOTS: [i32; 33] = [
    1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2048, 2550, 2995, 3349,
    3608, 3786, 3902, 3976, 4023, 4051, 4069, 4080, 4086, 4090, 4093, 4094, 4095,
];

const fn squash_raw(d: i32) -> i32 {
    if d > STRETCH_MAX {
        return 4095;
    }
    if d < -STRETCH_MAX {
        return 1;
    }
    let w = d & 127;
    let i = ((d >> 7) + 16) as usize;
    (SQUASH_KNOTS[i] * (128 - w) + SQUASH_KNOTS[i + 1] * w + 64) >> 7
}

const SQUASH_TABLE: [u16; 4095] = {
    let mut t = [0u16; 4095];
    let mut d = -STRETCH_MAX;
    while d <= STRETCH_MAX {
        let p = squash_raw(d);
        let p = if p < PROB_MIN as i32 {
            PROB_MIN as i32
        } else if p > PROB_MAX as i32 {
            PROB_MAX as i32
        } else {
            p
        };
        t[(d + STRETCH_MAX) as usize] = p as u16;
        d += 1;
    }
    t
};

/// Inverse of [`squash`]: the smallest `d` whose squash reaches `p`.
const STRETCH_TABLE: [i16; 4096] = {
    let mut t = [0i16; 4096];
    let mut next = 0usize;
    let mut d = -STRETCH_MAX;
    while d <= STRETCH_MAX {
        let p = squash_raw(d) as usize;
        while next <= p {
            t[next] = d as i16;
            next += 1;
        }
        d += 1;
    }
    while next < 4096 {
        t[next] = STRETCH_MAX as i16;
        next += 1;
    }
    t
};

/// Logistic function: stretch domain to a 12-bit probability in `1..=4095`.
/// Inputs outside `-2047..=2047` saturate.
#[inline]
pub const fn squash(d: i32) -> u16 {
    let d = if d > STRETCH_MAX {
        STRETCH_MAX
    } else if d < -STRETCH_MAX {
        -STRETCH_MAX
    } else {
        d
    };
    SQUASH_TABLE[(d + STRETCH_MAX) as usize]
}

/// Logit: 12-bit probability to the stretch domain, in `-2047..=2047`.
/// Values above 4095 are treated as 4095.
#[inline]
pub const fn stretch(p: u16) -> i32 {
    let p = if p > PROB_MAX { PROB_MAX } else { p };
    STRETCH_TABLE[p as usize] as i32
}

/// Clamps a probability to the codable range `1..=4095`.
#[inline]
pub const fn clamp_prob(p: u32) -> u16 {
    if p < PROB_MIN as u32 {
        PROB_MIN
    } else if p > PROB_MAX as u32 {
        PROB_MAX
    } else {
        p as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squash_is_monotonic_and_in_range() {
        let mut prev = 0;
        for d in -3000..=3000 {
            let p = squash(d);
            assert!((PROB_MIN..=PROB_MAX).contains(&p));
            assert!(p >= prev);
            prev = p;
        }
        assert_eq!(squash(0), 2048);
        assert_eq!(squash(-5000), squash(-2047));
        assert_eq!(squash(5000), squash(2047));
    }

    #[test]
    fn squash_is_symmetric() {
        for d in 0..=STRETCH_MAX {
            let sum = i32::from(squash(d)) + i32::from(squash(-d));
            assert!((4095..=4097).contains(&sum), "d={d} sum={sum}");
        }
    }

    #[test]
    fn stretch_inverts_squash() {
        for p in PROB_MIN..=PROB_MAX {
            let d = stretch(p);
            assert!((-STRETCH_MAX..=STRETCH_MAX).contains(&d));
            assert!(squash(d) >= p, "p={p} d={d}");
            if d > -STRETCH_MAX {
                assert!(squash(d - 1) < p, "p={p} d={d}");
            }
        }
        assert_eq!(stretch(2048), 0);
        let mut prev = i32::MIN;
        for p in 0..=4096 {
            let d = stretch(p);
            assert!(d >= prev);
            prev = d;
        }
    }

    #[test]
    fn clamp_prob_bounds() {
        assert_eq!(clamp_prob(0), 1);
        assert_eq!(clamp_prob(1), 1);
        assert_eq!(clamp_prob(4095), 4095);
        assert_eq!(clamp_prob(100_000), 4095);
    }
}

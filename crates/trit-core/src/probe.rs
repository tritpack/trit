const SAMPLE_LEN: usize = 8 * 1024;

pub(crate) fn likely_incompressible(raw: &[u8]) -> bool {
    let Some(prefix) = raw.get(..SAMPLE_LEN) else {
        return false;
    };

    if !noisy(prefix) {
        return false;
    }
    if raw.len() <= SAMPLE_LEN {
        return true;
    }
    let last = raw.len() - SAMPLE_LEN;
    noisy(&raw[last / 2..last / 2 + SAMPLE_LEN]) && noisy(&raw[last..])
}

fn noisy(prefix: &[u8]) -> bool {
    let mut counts = [0u32; 256];
    for &byte in prefix {
        counts[usize::from(byte)] += 1;
    }
    // Collision probability estimates order-0 Rényi entropy without logs.
    // Uniform counts minimize this sum; allow 1/16 above that minimum for noise.
    let uniform = (SAMPLE_LEN * SAMPLE_LEN / counts.len()) as u32;
    if counts.into_iter().map(|n| n * n).sum::<u32>() > uniform + uniform / 16 {
        return false;
    }

    // A flat histogram can still hide repeated sequences. Hash four-byte
    // windows and count only exact matches, not table collisions.
    let mut recent = [None; 1 << 12];
    let mut matches = 0;
    for window in prefix.windows(4) {
        let word = u32::from_le_bytes(window.try_into().unwrap());
        let slot = &mut recent[(word.wrapping_mul(0x9e37_79b1) >> 20) as usize];
        if slot.replace(word) == Some(word) {
            matches += 1;
            if matches == 4 {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Lane, SsmMode, fast_weights};

    fn random_prefix() -> Vec<u8> {
        let mut seed = 0x6a09_e667u32;
        (0..SAMPLE_LEN)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect()
    }

    #[test]
    fn detects_structure_beyond_the_prefix() {
        let noise = random_prefix();
        let data = [&noise[..], &[0; SAMPLE_LEN], &noise[..]].concat();
        assert!(!likely_incompressible(&data));
        assert!(!likely_incompressible(
            &[&noise[..], &[0; SAMPLE_LEN]].concat()
        ));
    }

    #[test]
    fn keeps_short_biased_and_repeated_inputs() {
        let random = random_prefix();
        assert!(likely_incompressible(&random));
        assert!(!likely_incompressible(&random[..SAMPLE_LEN - 1]));
        assert!(!likely_incompressible(&[0; SAMPLE_LEN]));
        assert!(!likely_incompressible(
            &b"deterministic text ".repeat(SAMPLE_LEN / 19 + 1)
        ));
        let uniform_but_periodic: Vec<_> = (0..=255u8).cycle().take(SAMPLE_LEN).collect();
        assert!(!likely_incompressible(&uniform_but_periodic));
    }

    #[test]
    fn incompressible_chunk_does_not_initialize_ssm() {
        let weights = fast_weights().unwrap();
        let mut lane = Lane::default();
        let raw = random_prefix();
        let fallback = lane.encode(&raw, None, None, false);
        for mode in [SsmMode::Full, SsmMode::Fast, SsmMode::Batch] {
            assert_eq!(
                lane.encode(&raw, Some((mode, weights)), None, false),
                fallback
            );
        }
        assert!(lane.ssm.is_none());
        assert!(lane.fast_ssm.is_none());
    }
}

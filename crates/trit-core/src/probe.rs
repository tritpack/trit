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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MatchSearch {
    Standard,
    ThreeDistances,
    LongMatches,
}

/// Choose once per chunk, using the same samples at every thread count.
/// A mixed chunk keeps the usual search unless two samples agree.
pub(crate) fn match_search(raw: &[u8]) -> MatchSearch {
    const WINDOW: usize = 2048;
    if raw.len() < 64 * 1024 {
        return MatchSearch::Standard;
    }
    let last = raw.len() - WINDOW;
    let sample = |at| classify(&raw[at..at + WINDOW]);
    let first = sample(0);
    let end = sample(last);
    if first == end {
        return first;
    }
    let middle = sample(last / 2);
    if middle == first || middle == end {
        middle
    } else {
        MatchSearch::Standard
    }
}

fn classify(bytes: &[u8]) -> MatchSearch {
    // Zero-padded binary fields can look like repeated text, but benefit
    // from short matches. Keep the standard search for these samples.
    if bytes.contains(&0) {
        return MatchSearch::Standard;
    }
    let mut recent = [0u64; 512];
    let mut hits = 0;
    for window in bytes.windows(8).step_by(2) {
        let word = u64::from_le_bytes(window.try_into().unwrap());
        let hash = word.wrapping_mul(0x9e37_79b1_85eb_ca87) >> 55;
        let old = std::mem::replace(&mut recent[hash as usize], word);
        hits += usize::from(old == word && word != 0);
    }
    // Frequent long repeats can cycle through three recent distances.
    if hits >= bytes.len() / 4 {
        return MatchSearch::ThreeDistances;
    }
    // In a small alphabet, four literals cost at most 20 bits using a
    // fixed-width code. An explicit offset alone can consume that much.
    // Require recurring longer sequences before dropping the short table.
    if hits < bytes.len() / 16 {
        return MatchSearch::Standard;
    }
    let mut seen = [false; 256];
    for &byte in bytes {
        seen[usize::from(byte)] = true;
    }
    if seen.iter().filter(|&&b| b).count() <= 32 {
        MatchSearch::LongMatches
    } else {
        MatchSearch::Standard
    }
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
    fn fast_search_requires_agreement_and_preserves_small_chunks() {
        use MatchSearch::*;
        let noise = random_prefix().repeat(8);
        let mut repeated = b"abcdefgh".repeat(8192);
        assert_eq!(match_search(&noise), Standard);
        assert_eq!(match_search(&repeated[..65535]), Standard);
        assert_eq!(match_search(&repeated), ThreeDistances);

        // Alternating repeated labels and variable fields over a small alphabet.
        let mut fields = noise.clone();
        for row in fields.as_chunks_mut::<32>().0 {
            row[..16].copy_from_slice(b"record=12345678,");
            for byte in &mut row[16..] {
                *byte = b'0' + *byte % 10;
            }
        }
        assert_eq!(match_search(&fields), LongMatches);
        let mut padded = fields.clone();
        for row in padded.as_chunks_mut::<32>().0 {
            row[15] = 0;
        }
        assert_eq!(match_search(&padded), Standard);
        assert_eq!(match_search(&b"abc\0def\0".repeat(8192)), Standard);
        repeated[..2048].copy_from_slice(&noise[..2048]);
        assert_eq!(match_search(&repeated), ThreeDistances);
        repeated[65536 - 2048..].copy_from_slice(&fields[..2048]);
        assert_eq!(match_search(&repeated), Standard);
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

//! Static byte rANS with four interleaved states and one renormalization stream.

use super::{Error, LOWER, PROB_BITS, RECIPROCALS, TOTAL, UPPER, decode_get, decode_renorm};

const CONSTANT: u8 = 0;
const RAW: u8 = 1;
const RANS: u8 = 2;
const ALPHABET: usize = 256;
const STATE_BYTES: usize = 4 * size_of::<u32>();

fn normalize(input: &[u8]) -> ([u32; ALPHABET], usize) {
    let mut counts = [[0usize; ALPHABET]; 4];
    let [a, b, c, d] = &mut counts;
    let (chunks, tail) = input.as_chunks::<4>();
    for &[w, x, y, z] in chunks {
        a[usize::from(w)] += 1;
        b[usize::from(x)] += 1;
        c[usize::from(y)] += 1;
        d[usize::from(z)] += 1;
    }
    for &byte in tail {
        a[usize::from(byte)] += 1;
    }

    let mut freqs = [0; ALPHABET];
    let mut peak = 0;
    let mut peak_count = 0;
    let mut num_symbols = 0;
    let mut sum = 0;
    for (sym, freq) in freqs.iter_mut().enumerate() {
        let count = a[sym] + b[sym] + c[sym] + d[sym];
        if count == 0 {
            continue;
        }
        if count > peak_count {
            peak = sym;
            peak_count = count;
        }
        *freq = ((count as u64 * u64::from(TOTAL)) / input.len() as u64).max(1) as u32;
        num_symbols += 1;
        sum += *freq;
    }
    if sum < TOTAL {
        freqs[peak] += TOTAL - sum;
    }
    while sum > TOTAL {
        let mut largest = 0;
        for sym in 1..ALPHABET {
            if freqs[sym] > freqs[largest] {
                largest = sym;
            }
        }
        freqs[largest] -= 1;
        sum -= 1;
    }
    (freqs, num_symbols)
}

#[derive(Clone, Copy, Default)]
struct EncodeRange {
    reciprocal: u64,
    limit: u32,
    start: u16,
    freq: u16,
}

impl EncodeRange {
    fn new(start: u32, freq: u32) -> Self {
        let reciprocal = if freq == 1 {
            u64::MAX
        } else {
            RECIPROCALS[freq as usize] - 1
        };
        Self {
            reciprocal,
            limit: ((LOWER >> PROB_BITS) << 8) * freq,
            start: start as u16,
            freq: freq as u16,
        }
    }

    #[inline]
    fn encode(self, mut state: u32, bytes: &mut Vec<u8>) -> u32 {
        while state >= self.limit {
            bytes.push(state as u8);
            state >>= 8;
        }
        // rounding the reciprocal down and the state up gives exact division,
        // including at frequency one.
        let quotient = ((u128::from(self.reciprocal) * u128::from(state + 1)) >> 64) as u32;
        (quotient << PROB_BITS) + (state - quotient * u32::from(self.freq)) + u32::from(self.start)
    }
}

/// Encode a byte slice, using no payload for empty input, two bytes for a
/// constant, or at most one byte more than the input otherwise.
pub fn encode_bytes(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }
    let (freqs, num_symbols) = normalize(input);
    if num_symbols == 1 {
        return vec![CONSTANT, input[0]];
    }

    let mut bytes = Vec::with_capacity(input.len() + 1);
    if 2 + num_symbols * 2 + STATE_BYTES < input.len() {
        bytes.push(RANS);
        bytes.push((num_symbols - 1) as u8);
        let mut start = 0;
        let mut ranges = [EncodeRange::default(); ALPHABET];
        for (sym, freq) in freqs.into_iter().enumerate() {
            if freq == 0 {
                continue;
            }
            let stored = freq - 1;
            bytes.push(sym as u8);
            if stored >= 128 {
                bytes.push(0x80 | (stored >> 8) as u8);
            }
            bytes.push(stored as u8);
            ranges[sym] = EncodeRange::new(start, freq);
            start += freq;
        }
        let states_offset = bytes.len();
        let renorm_offset = states_offset + STATE_BYTES;
        if renorm_offset < input.len() {
            bytes.resize(renorm_offset, 0);
            let mut states = [LOWER; 4];
            let (chunks, tail) = input.as_chunks::<4>();
            for (state, &sym) in states.iter_mut().zip(tail).rev() {
                *state = ranges[usize::from(sym)].encode(*state, &mut bytes);
            }
            let [a, b, c, d] = &mut states;
            for &[w, x, y, z] in chunks.iter().rev() {
                *d = ranges[usize::from(z)].encode(*d, &mut bytes);
                *c = ranges[usize::from(y)].encode(*c, &mut bytes);
                *b = ranges[usize::from(x)].encode(*b, &mut bytes);
                *a = ranges[usize::from(w)].encode(*a, &mut bytes);
            }
            if bytes.len() < input.len() {
                for (dst, state) in bytes[states_offset..renorm_offset]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(states)
                {
                    *dst = state.to_le_bytes();
                }
                bytes[renorm_offset..].reverse();
                return bytes;
            }
        }
        bytes.clear();
    }
    bytes.push(RAW);
    bytes.extend_from_slice(input);
    bytes
}

fn read_byte(bytes: &mut &[u8]) -> Result<u8, Error> {
    let (&byte, rest) = bytes.split_first().ok_or(Error::Truncated)?;
    *bytes = rest;
    Ok(byte)
}

fn read_table(bytes: &mut &[u8]) -> Result<[u32; TOTAL as usize], Error> {
    let num_symbols = usize::from(read_byte(bytes)?) + 1;
    let mut table = [0; TOTAL as usize];
    let mut prev = None;
    let mut start = 0;
    for _ in 0..num_symbols {
        let sym = read_byte(bytes)?;
        if prev.is_some_and(|p| p >= sym) {
            return Err(Error::Corrupt);
        }
        prev = Some(sym);
        let first = u32::from(read_byte(bytes)?);
        let stored = if first < 128 {
            first
        } else {
            let value = ((first & 127) << 8) | u32::from(read_byte(bytes)?);
            if value < 128 {
                return Err(Error::Corrupt);
            }
            value
        };
        let end = start + stored + 1;
        let slots = table
            .get_mut(start as usize..end as usize)
            .ok_or(Error::Corrupt)?;
        let entry = (stored << (PROB_BITS + 8)) | u32::from(sym);
        for (delta, slot) in slots.iter_mut().enumerate() {
            *slot = entry | ((delta as u32) << 8);
        }
        start = end;
    }
    if start != TOTAL {
        return Err(Error::Corrupt);
    }
    Ok(table)
}

#[inline]
fn decode_entry(state: &mut u32, table: &[u32; TOTAL as usize]) -> u8 {
    let entry = table[decode_get(*state) as usize];
    let delta = (entry >> 8) & (TOTAL - 1);
    let freq = (entry >> (PROB_BITS + 8)) + 1;
    *state = freq * (*state >> PROB_BITS) + delta;
    entry as u8
}

#[inline]
fn decode_symbol(
    state: &mut u32,
    table: &[u32; TOTAL as usize],
    bytes: &mut &[u8],
) -> Result<u8, Error> {
    let sym = decode_entry(state, table);
    *state = decode_renorm(*state, bytes)?;
    Ok(sym)
}

#[inline]
fn renorm_buffered(state: &mut u32, buffer: &mut u64) -> usize {
    // a normalized state contributes at least lower / total, so two bytes suffice.
    let count = usize::from(*state < LOWER) + usize::from(*state < (LOWER >> 8));
    let bits = count * 8;
    let next = u32::from((*buffer as u16).swap_bytes()) >> (16 - bits);
    *state = (*state << bits) | next;
    *buffer >>= bits;
    count
}

fn decode_rans(mut bytes: &[u8], output: &mut [u8]) -> Result<(), Error> {
    let table = read_table(&mut bytes)?;
    let (header, rest) = bytes
        .split_first_chunk::<STATE_BYTES>()
        .ok_or(Error::Truncated)?;
    bytes = rest;
    let words = header.as_chunks::<4>().0;
    let mut states: [u32; 4] = std::array::from_fn(|i| u32::from_le_bytes(words[i]));
    if !states.iter().all(|state| (LOWER..UPPER).contains(state)) {
        return Err(Error::Corrupt);
    }
    let (chunks, tail) = output.as_chunks_mut::<4>();
    let [a, b, c, d] = &mut states;
    for [w, x, y, z] in chunks {
        if let Some(word) = bytes.first_chunk::<8>() {
            *w = decode_entry(a, &table);
            *x = decode_entry(b, &table);
            *y = decode_entry(c, &table);
            *z = decode_entry(d, &table);
            let mut buffer = u64::from_le_bytes(*word);
            let consumed = renorm_buffered(a, &mut buffer)
                + renorm_buffered(b, &mut buffer)
                + renorm_buffered(c, &mut buffer)
                + renorm_buffered(d, &mut buffer);
            bytes = &bytes[consumed..];
        } else {
            *w = decode_symbol(a, &table, &mut bytes)?;
            *x = decode_symbol(b, &table, &mut bytes)?;
            *y = decode_symbol(c, &table, &mut bytes)?;
            *z = decode_symbol(d, &table, &mut bytes)?;
        }
    }
    for (dst, state) in tail.iter_mut().zip(&mut states) {
        *dst = decode_symbol(state, &table, &mut bytes)?;
    }
    if states != [LOWER; 4] || !bytes.is_empty() {
        return Err(Error::Corrupt);
    }
    Ok(())
}

/// Decode a byte payload into an output slice of exactly `expected_len` bytes.
///
/// The output may be partially written on error. This codec does not detect
/// arbitrary corruption; callers should use an outer checksum.
pub fn decode_bytes(payload: &[u8], expected_len: usize, output: &mut [u8]) -> Result<(), Error> {
    if output.len() != expected_len {
        return Err(Error::Corrupt);
    }
    if expected_len == 0 {
        return if payload.is_empty() {
            Ok(())
        } else {
            Err(Error::Corrupt)
        };
    }
    let (&tag, bytes) = payload.split_first().ok_or(Error::Truncated)?;
    match tag {
        CONSTANT => match bytes {
            &[sym] => {
                output.fill(sym);
                Ok(())
            }
            [] => Err(Error::Truncated),
            _ => Err(Error::Corrupt),
        },
        RAW => {
            if bytes.len() < expected_len {
                return Err(Error::Truncated);
            }
            if bytes.len() > expected_len {
                return Err(Error::Corrupt);
            }
            output.copy_from_slice(bytes);
            Ok(())
        }
        RANS => decode_rans(bytes, output),
        _ => Err(Error::Corrupt),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(input: &[u8]) -> Vec<u8> {
        let payload = encode_bytes(input);
        let mut decoded = vec![0; input.len()];
        assert_eq!(decode_bytes(&payload, input.len(), &mut decoded), Ok(()));
        assert_eq!(decoded, input);
        assert!(payload.len() <= input.len() + 1);
        payload
    }

    #[test]
    fn precomputed_encode_ranges_match_reference() {
        use crate::{encode_put, encode_renorm};

        let mut want = Vec::new();
        let mut got = Vec::new();
        for freq in 1..TOTAL {
            let start = TOTAL - freq;
            let range = EncodeRange::new(start, freq);
            for state in [LOWER, UPPER - 1, range.limit, range.limit - 1] {
                want.clear();
                got.clear();
                let expected = encode_put(encode_renorm(state, freq, &mut want), start, freq);
                assert_eq!(range.encode(state, &mut got), expected, "frequency {freq}");
                assert_eq!(got, want, "frequency {freq}");
            }
        }
    }

    #[test]
    fn empty_short_and_constant() {
        assert!(round_trip(&[]).is_empty());
        assert_eq!(round_trip(&[255]), [CONSTANT, 255]);
        for len in [2, 3, 4, 5, 7, 8] {
            let input: Vec<_> = (0..len).collect();
            assert_eq!(round_trip(&input), [&[RAW], input.as_slice()].concat());
        }
        assert_eq!(round_trip(&[42; 65_536]), [CONSTANT, 42]);
    }

    #[test]
    fn incompressible_data_uses_raw() {
        let mut seed = 0x9e37_79b9u32;
        let input: Vec<_> = (0..65_536)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect();
        let payload = round_trip(&input);
        assert_eq!(payload[0], RAW);
        assert_eq!(&payload[1..], input);
    }

    #[test]
    fn interleaved_round_trips_all_tails() {
        for len in 4096..4100 {
            let input: Vec<_> = (0..len).map(|i| (i % 19) as u8).collect();
            let payload = round_trip(&input);
            assert_eq!(payload[0], RANS);
            assert_eq!(encode_bytes(&input), payload);
        }
    }

    #[test]
    fn skewed_stream_uses_all_256_symbols() {
        let mut input = vec![42; 32_768];
        input.extend(0..=255);
        let payload = round_trip(&input);
        assert_eq!(&payload[..2], &[RANS, 255]);
    }

    #[test]
    fn normalization_breaks_ties_by_lowest_symbol() {
        let (freqs, num_symbols) = normalize(&[2, 1, 0]);
        assert_eq!(num_symbols, 3);
        assert_eq!(&freqs[..3], &[1366, 1365, 1365]);

        let mut input = vec![1; 4096];
        input.extend([0; 4096]);
        input.extend([2, 3, 4]);
        let (freqs, num_symbols) = normalize(&input);
        assert_eq!(num_symbols, 5);
        assert_eq!(&freqs[..5], &[2046, 2047, 1, 1, 1]);
    }

    #[test]
    fn decodes_four_lane_wire_fixture() {
        let payload = [
            2, 1, 11, 0x87, 0xff, 22, 0x87, 0xff, // Two symbols, 2048 each.
            0, 8, 0, 1, // 22
            0, 0, 0, 1, // 11
            0, 8, 0, 1, // 22
            0, 0, 128, 0, // Empty lane.
        ];
        let mut output = [0; 3];
        assert_eq!(decode_bytes(&payload, 3, &mut output), Ok(()));
        assert_eq!(output, [22, 11, 22]);

        let mut invalid_terminal = payload;
        invalid_terminal[12] = 1;
        assert_eq!(
            decode_bytes(&invalid_terminal, 3, &mut output),
            Err(Error::Corrupt)
        );
        let mut invalid_initial = payload;
        invalid_initial[20..24].copy_from_slice(&UPPER.to_le_bytes());
        assert_eq!(
            decode_bytes(&invalid_initial, 3, &mut output),
            Err(Error::Corrupt)
        );
    }

    #[test]
    fn rejects_truncation_and_trailing_data() {
        let input: Vec<_> = (0..1000).map(|i| (i % 9) as u8).collect();
        let mut payload = encode_bytes(&input);
        assert_eq!(payload[0], RANS);
        let mut output = vec![0; input.len()];
        for end in 0..payload.len() {
            assert_eq!(
                decode_bytes(&payload[..end], input.len(), &mut output),
                Err(Error::Truncated),
                "prefix length {end}"
            );
        }
        payload.push(0);
        assert_eq!(
            decode_bytes(&payload, input.len(), &mut output),
            Err(Error::Corrupt)
        );
    }

    #[test]
    fn rejects_invalid_frequency_tables() {
        for invalid in [
            &[1, 11, 0x87, 0xff, 11, 0x87, 0xff][..], // Duplicate.
            &[1, 22, 0x87, 0xff, 11, 0x87, 0xff],     // Out of order.
            &[0, 11, 0x8f, 0xfe],                     // Sum too low.
            &[0, 11, 0x90, 0x00],                     // Sum too high.
            &[1, 11, 0x8f, 0xff, 22, 0],              // Cumulative sum too high.
            &[1, 11, 0x80, 0, 22, 0x8f, 0xfe],        // Overlong frequency.
        ] {
            let mut bytes = invalid;
            assert!(matches!(read_table(&mut bytes), Err(Error::Corrupt)));
        }
    }

    #[test]
    fn rejects_bad_tags_and_lengths() {
        assert_eq!(decode_bytes(&[RAW], 0, &mut []), Err(Error::Corrupt));
        assert_eq!(decode_bytes(&[], 2, &mut [0]), Err(Error::Corrupt));
        for (payload, error) in [
            (&[3][..], Error::Corrupt),
            (&[CONSTANT], Error::Truncated),
            (&[CONSTANT, 1, 2], Error::Corrupt),
            (&[RAW], Error::Truncated),
            (&[RAW, 1, 2], Error::Corrupt),
        ] {
            assert_eq!(decode_bytes(payload, 1, &mut [0]), Err(error));
        }
    }
}

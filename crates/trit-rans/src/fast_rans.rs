//! 10-bit static byte rans with four interleaved states and one renormalization stream.

use super::{Error, LOWER, RECIPROCALS, UPPER, decode_renorm};

const PROB_BITS: u32 = 10;
const TOTAL: u32 = 1 << PROB_BITS;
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
    let mut num_symbols = 0;
    let mut sum = 0u32;
    for (sym, freq) in freqs.iter_mut().enumerate() {
        let count = a[sym] + b[sym] + c[sym] + d[sym];
        if count == 0 {
            continue;
        }
        let len = input.len() as u64;
        *freq = ((count as u64 * u64::from(TOTAL) + len / 2) / len).max(1) as u32;
        num_symbols += 1;
        sum += *freq;
    }
    if sum != TOTAL {
        let adjustable = sum - num_symbols as u32;
        let correction = sum.abs_diff(TOTAL);
        let reciprocal = RECIPROCALS[adjustable as usize];
        let mut carry = 0;
        for freq in freqs.iter_mut().filter(|freq| **freq > 1) {
            carry += (*freq - 1) * correction;
            let delta = ((u128::from(reciprocal) * u128::from(carry)) >> 64) as u32;
            carry -= delta * adjustable;
            if sum > TOTAL {
                *freq -= delta;
            } else {
                *freq += delta;
            }
        }
    }
    (freqs, num_symbols)
}

#[derive(Clone, Copy, Default)]
struct EncodeRange {
    reciprocal: u64,
    limit: u32,
    start: u16,
    complement: u16,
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
            complement: (TOTAL - freq) as u16,
        }
    }

    #[inline]
    fn encode(self, mut state: u32, bytes: &mut [u8], cursor: &mut usize) -> u32 {
        let count = usize::from(state >= self.limit) + usize::from(state >> 8 >= self.limit);
        // the speculative bytes below the new cursor are not part of the stream.
        bytes[*cursor - 2..*cursor].copy_from_slice(&(state as u16).to_be_bytes());
        *cursor -= count;
        state >>= count * 8;
        // rounding the reciprocal down and the state up gives exact division,
        // including at frequency one.
        let quotient = ((u128::from(self.reciprocal) * u128::from(state + 1)) >> 64) as u32;
        state + quotient * u32::from(self.complement) + u32::from(self.start)
    }
}

/// appends one encoded stream to `output`, reusing `scratch` for renormalization.
pub fn encode_bytes(input: &[u8], output: &mut Vec<u8>, scratch: &mut Vec<u8>) {
    if !try_encode_bytes(input, output, scratch) {
        output.push(RAW);
        output.extend_from_slice(input);
    }
}

/// Append the encoded stream unless it would use the raw representation.
/// On false, `output` is unchanged and the caller can keep the input in place.
pub fn try_encode_bytes(input: &[u8], output: &mut Vec<u8>, scratch: &mut Vec<u8>) -> bool {
    if input.is_empty() {
        return true;
    }
    let (freqs, num_symbols) = normalize(input);
    if num_symbols == 1 {
        output.extend_from_slice(&[CONSTANT, input[0]]);
        return true;
    }

    // When each symbol gets exactly four slots, its renormalization
    // threshold is LOWER. Each symbol emits exactly one byte, so adding a
    // table and states cannot beat RAW. Avoid a full backward pass.
    if num_symbols == ALPHABET && freqs == [TOTAL / ALPHABET as u32; ALPHABET] {
        return false;
    }
    if 2 + num_symbols * 2 + STATE_BYTES < input.len() {
        let mark = output.len();
        output.extend_from_slice(&[RANS, (num_symbols - 1) as u8]);
        let mut start = 0;
        let mut ranges = [EncodeRange::default(); ALPHABET];
        for (sym, freq) in freqs.into_iter().enumerate() {
            if freq == 0 {
                continue;
            }
            let stored = freq - 1;
            output.push(sym as u8);
            if stored >= 128 {
                output.push(0x80 | (stored >> 8) as u8);
            }
            output.push(stored as u8);
            ranges[sym] = EncodeRange::new(start, freq);
            start += freq;
        }
        let overhead = output.len() - mark + STATE_BYTES;
        if overhead < input.len() {
            let budget = input.len() - overhead;
            let end = budget + 8;
            if scratch.len() < end {
                scratch.resize(end, 0);
            }
            let (mut states, mut cursor) = ([LOWER; 4], end);
            let (chunks, tail) = input.as_chunks::<4>();
            for (state, &sym) in states.iter_mut().zip(tail).rev() {
                *state = ranges[usize::from(sym)].encode(*state, scratch, &mut cursor);
            }
            let [a, b, c, d] = &mut states;
            for &[w, x, y, z] in chunks.iter().rev() {
                if cursor <= 8 {
                    break;
                }
                *d = ranges[usize::from(z)].encode(*d, scratch, &mut cursor);
                *c = ranges[usize::from(y)].encode(*c, scratch, &mut cursor);
                *b = ranges[usize::from(x)].encode(*b, scratch, &mut cursor);
                *a = ranges[usize::from(w)].encode(*a, scratch, &mut cursor);
            }
            if cursor > 8 {
                for state in states {
                    output.extend_from_slice(&state.to_le_bytes());
                }
                output.extend_from_slice(&scratch[cursor..end]);
                return true;
            }
        }
        output.truncate(mark);
    }
    false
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
        // the stream stores freq - 1. undo it once per symbol in the table.
        let freq = stored + 1;
        let end = start + freq;
        let slots = table
            .get_mut(start as usize..end as usize)
            .ok_or(Error::Corrupt)?;
        let entry = (freq << (PROB_BITS + 8)) | u32::from(sym);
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
    let entry = table[(*state & (TOTAL - 1)) as usize];
    let delta = (entry >> 8) & (TOTAL - 1);
    let freq = entry >> (PROB_BITS + 8);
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
    // a state takes zero, one or two bytes from the top of the buffer.
    let count = usize::from(*state < LOWER) + usize::from(*state < (LOWER >> 8));
    let bits = count * 8;
    if cfg!(target_arch = "aarch64") {
        // arm64 can join the two words in one extr instruction.
        let joined = (u64::from(*state) << 16) | (*buffer >> 48);
        *state = (joined >> (16 - bits)) as u32;
    } else {
        let next = (*buffer >> 48) as u32 >> (16 - bits);
        *state = (*state << bits) | next;
    }
    *buffer <<= bits;
    count
}

fn decode_rans(mut bytes: &[u8], len: usize, output: &mut Vec<u8>) -> Result<(), Error> {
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
    output.resize(len, 0);
    let (groups, tail) = output.as_chunks_mut::<4>();
    let [a, b, c, d] = &mut states;
    for group in groups {
        let (w, x, y, z);
        if let Some(word) = bytes.first_chunk::<8>() {
            w = decode_entry(a, &table);
            x = decode_entry(b, &table);
            y = decode_entry(c, &table);
            z = decode_entry(d, &table);
            let mut buffer = u64::from_be_bytes(*word);
            let consumed = renorm_buffered(a, &mut buffer)
                + renorm_buffered(b, &mut buffer)
                + renorm_buffered(c, &mut buffer)
                + renorm_buffered(d, &mut buffer);
            bytes = &bytes[consumed..];
        } else {
            w = decode_symbol(a, &table, &mut bytes)?;
            x = decode_symbol(b, &table, &mut bytes)?;
            y = decode_symbol(c, &table, &mut bytes)?;
            z = decode_symbol(d, &table, &mut bytes)?;
        }
        *group = [w, x, y, z];
    }
    for (state, out) in states.iter_mut().zip(tail) {
        *out = decode_symbol(state, &table, &mut bytes)?;
    }
    if states != [LOWER; 4] || !bytes.is_empty() {
        return Err(Error::Corrupt);
    }
    Ok(())
}

/// replaces the contents of `output` with exactly `len` decoded bytes.
/// the output may be partially written on error.
pub fn decode_bytes(payload: &[u8], len: usize, output: &mut Vec<u8>) -> Result<(), Error> {
    if len != 0
        && let Some((&RANS, bytes)) = payload.split_first()
    {
        let result = decode_rans(bytes, len, output);
        if result.is_err() {
            output.clear();
        }
        return result;
    }
    output.clear();
    if len == 0 {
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
                output.resize(len, sym);
                Ok(())
            }
            [] => Err(Error::Truncated),
            _ => Err(Error::Corrupt),
        },
        RAW => match bytes.len().cmp(&len) {
            std::cmp::Ordering::Less => Err(Error::Truncated),
            std::cmp::Ordering::Greater => Err(Error::Corrupt),
            std::cmp::Ordering::Equal => {
                output.extend_from_slice(bytes);
                Ok(())
            }
        },
        _ => Err(Error::Corrupt),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_decode_table_preserves_the_full_frequency_range() {
        // the stream encodes 1024 as 1023, but the table needs 11 bits for it.
        let table = read_table(&mut [0, 42, 0x83, 0xff].as_slice()).unwrap();
        for mut state in [LOWER, LOWER + 1, UPPER - 1] {
            let original = state;
            assert_eq!(decode_entry(&mut state, &table), 42);
            assert_eq!(state, original);
        }
        let table = read_table(&mut [1, 42, 0, 43, 0x83, 0xfe].as_slice()).unwrap();
        let mut state = LOWER;
        assert_eq!(decode_entry(&mut state, &table), 42);
        assert_eq!(state, LOWER >> PROB_BITS);
    }

    #[test]
    fn backward_renorm_writes_only_the_bytes_consumed_by_the_decoder() {
        for (freq, state, expected) in [
            (16, LOWER, &[][..]),
            (16, UPPER - 0x1234, &[0xcc][..]),
            (1, UPPER - 0x1234, &[0xed, 0xcc][..]),
        ] {
            let mut scratch = [0; 8];
            let start = 3;
            let end = scratch.len();
            let mut cursor = end;
            let encoded = EncodeRange::new(start, freq).encode(state, &mut scratch, &mut cursor);
            assert_eq!(&scratch[cursor..], expected);
            let renormalized = state >> (8 * expected.len());
            let exact = ((renormalized / freq) << PROB_BITS) + renormalized % freq + start;
            assert_eq!(encoded, exact);
        }
    }

    #[test]
    fn streams_reuse_buffers_and_detect_truncation() {
        let mut encoded = Vec::new();
        let mut decoded = Vec::new();
        let mut scratch = Vec::new();
        let samples: [&[u8]; 4] = [
            &(0..8195).map(|i| (i % 3) as u8).collect::<Vec<_>>(),
            b"single",
            b"aaaaaa",
            b"",
        ];
        for (sample, tag) in samples
            .into_iter()
            .zip([Some(RANS), Some(RAW), Some(CONSTANT), None])
        {
            encoded.clear();
            encoded.push(42);
            encode_bytes(sample, &mut encoded, &mut scratch);
            let payload = &encoded[1..];
            assert_eq!(payload.first().copied(), tag);
            decode_bytes(payload, sample.len(), &mut decoded).unwrap();
            assert_eq!(sample, decoded);
            if !payload.is_empty() {
                assert!(
                    decode_bytes(&payload[..payload.len() - 1], sample.len(), &mut decoded)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn rans_decode_overwrites_reused_output_when_sizes_change() {
        let mut output = Vec::new();
        let mut encoded = Vec::new();
        let mut scratch = Vec::new();
        for len in [8193, 1026, 4099] {
            let sample: Vec<_> = (0..len).map(|i| ((i + len) % 3) as u8).collect();
            encoded.clear();
            encode_bytes(&sample, &mut encoded, &mut scratch);
            assert_eq!(encoded[0], RANS);
            decode_bytes(&encoded, len, &mut output).unwrap();
            assert_eq!(output, sample);
            assert!(decode_bytes(&encoded[..encoded.len() - 1], len, &mut output).is_err());
            assert!(output.is_empty());
            decode_bytes(&encoded, len, &mut output).unwrap();
        }
    }
}

#[cfg(test)]
mod normalization_tests {
    use super::*;
    #[test]
    fn declining_raw_leaves_the_prefix_intact() {
        let mut output = vec![9, 8, 7];
        let mut scratch = Vec::new();
        let uniform: Vec<u8> = (0..=255).cycle().take(65536).collect();
        for bytes in [&uniform[..], b"abc", &uniform[..1000]] {
            assert!(!try_encode_bytes(bytes, &mut output, &mut scratch));
            assert_eq!(output, [9, 8, 7]);
        }
        assert!(try_encode_bytes(b"aaaa", &mut output, &mut scratch));
        assert_eq!(output, [9, 8, 7, CONSTANT, b'a']);
    }

    #[test]
    fn uniform_alphabet_skips_the_reverse_pass() {
        let raw: Vec<u8> = (0..=255).cycle().take(16384).collect();
        let mut scratch = Vec::new();
        let mut output = vec![42];
        encode_bytes(&raw, &mut output, &mut scratch);
        assert!(scratch.is_empty());
        assert_eq!(&output[..2], &[42, RAW]);
        assert_eq!(&output[2..], raw);
    }
    #[test]
    fn buffered_renormalization_matches_scalar_for_all_widths() {
        let input = [0x31, 0x93, 0x41, 0x07, 0x11, 0xfe, 0x1a, 0xff];
        for mut pattern in 0..81 {
            let mut packed = u64::from_be_bytes(input);
            let mut rest = input.as_slice();
            for _ in 0..4 {
                let mut value = [LOWER, LOWER - 1, LOWER / 256 - 1][pattern % 3];
                pattern /= 3;
                let before = rest.len();
                let expected = decode_renorm(value, &mut rest).unwrap();
                let used = renorm_buffered(&mut value, &mut packed);
                assert_eq!((value, used), (expected, before - rest.len()));
            }
        }
    }
}

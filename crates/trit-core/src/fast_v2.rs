//! byte lz77 with repeat offsets and 10-bit rans streams

use rayon::prelude::*;
use std::io;

use trit_rans::fast_rans::{decode_bytes, encode_bytes, try_encode_bytes};

use crate::{
    fast::{BitReader, BitWriter, encode_length, match_tail},
    invalid,
    probe::MatchSearch,
};

const MIN_MATCH: usize = 3;
const LAZY_LIMIT: usize = 8;
const HASH_BITS: u32 = 14;
const POS_BITS: u32 = crate::MAX_CHUNK_LOG2 as u32;
const POS_MASK: u32 = (1 << POS_BITS) - 1;
const HEADER_LEN: usize = 7 * size_of::<u32>();

#[derive(Default)]
pub(crate) struct Encoder {
    table: Vec<[u32; 2]>,
    long: Vec<u32>,
    literals: Vec<u8>,
    ll_codes: Vec<u8>,
    ml_codes: Vec<u8>,
    of_codes: Vec<u8>,
    extra: Vec<u8>,
    entropy_scratch: Vec<u8>,
}

impl Encoder {
    // Empty output means the caller should store the original chunk.
    pub(crate) fn encode(&mut self, raw: &[u8], output: &mut Vec<u8>, search: MatchSearch) {
        // Specialize the inner loop once per chunk. Only the ordinary
        // parse changes strategy. The dense alternate keeps both tables.
        match search {
            MatchSearch::Standard => self.parse::<false, 2, false>(raw),
            MatchSearch::ThreeDistances => self.parse::<false, 3, false>(raw),
            MatchSearch::LongMatches => self.parse::<false, 2, true>(raw),
        }
        self.write_payload(raw, output);
    }

    pub(crate) fn encode_dense(&mut self, raw: &[u8], output: &mut Vec<u8>) {
        self.parse::<true, 2, false>(raw);
        self.write_payload(raw, output);
    }

    fn write_payload(&mut self, raw: &[u8], output: &mut Vec<u8>) {
        output.clear();
        // Without matches the source itself is the literal stream. If it
        // needs raw coding, even the stream alone exceeds the frame budget.
        // Leave both the literal scratch and the output payload unallocated.
        if self.ll_codes.is_empty() {
            output.resize(HEADER_LEN, 0);
            if !try_encode_bytes(raw, output, &mut self.entropy_scratch) {
                output.clear();
                return;
            }
            put_word(output, 1, raw.len());
            let len = output.len() - HEADER_LEN;
            put_word(output, 2, len);
            return;
        }
        output.resize(HEADER_LEN, 0);
        put_word(output, 0, self.ll_codes.len());
        put_word(output, 1, self.literals.len());
        for (i, stream) in [
            &self.literals,
            &self.ll_codes,
            &self.ml_codes,
            &self.of_codes,
        ]
        .into_iter()
        .enumerate()
        {
            let start = output.len();
            encode_bytes(stream, output, &mut self.entropy_scratch);
            let len = output.len() - start;
            put_word(output, i + 2, len);
        }
        put_word(output, 6, self.extra.len());
        output.extend_from_slice(&self.extra);
    }

    fn parse<const DENSE: bool, const DISTANCES: usize, const LONG_ONLY: bool>(
        &mut self,
        raw: &[u8],
    ) {
        let hash_bits = raw
            .len()
            .max(256)
            .ilog2()
            .min(if DENSE { 17 } else { HASH_BITS });
        self.table.clear();
        if !LONG_ONLY {
            self.table.resize(1 << hash_bits, [0; 2]);
        }
        self.long.clear();
        self.long.resize(1 << hash_bits, 0);
        self.literals.clear();
        self.ll_codes.clear();
        self.ml_codes.clear();
        self.of_codes.clear();
        self.extra.clear();
        let mut bits = BitWriter::new(&mut self.extra);
        let (mut anchor, mut pos, mut no_match) = (0, 0, 0);
        let mut reps = [1, 4, 8];
        let scan_end = raw.len().saturating_sub(7);
        while pos < scan_end {
            let matched = find_match::<LONG_ONLY, DISTANCES>(
                &mut self.table,
                &mut self.long,
                hash_bits,
                raw,
                pos,
                reps,
                MIN_MATCH,
            );
            if matched.len == 0 {
                no_match += 1;
                pos += if DENSE {
                    1
                } else {
                    1 + (no_match >> 6).min(15)
                };
                continue;
            }
            let mut matched = matched;
            let match_start = pos;
            if matched.len < LAZY_LIMIT && pos + 1 < scan_end {
                let next = find_match::<LONG_ONLY, 0>(
                    &mut self.table,
                    &mut self.long,
                    hash_bits,
                    raw,
                    pos + 1,
                    reps,
                    if DENSE { matched.len } else { matched.len + 2 },
                );
                // Estimate saved literal bits minus explicit distance bits.
                // The ordinary parse remains a candidate for the entire chunk.
                let prefer_next = if DENSE && next.len > 0 {
                    next.savings(pos + 1, reps) > matched.savings(pos, reps) + 6
                } else {
                    next.len > matched.len + 1
                };
                if prefer_next {
                    pos += 1;
                    matched = next;
                }
            }
            let offset = pos - matched.prev;
            while pos > anchor && pos > offset && raw[pos - offset - 1] == raw[pos - 1] {
                pos -= 1;
                matched.len += 1;
            }
            self.literals.extend_from_slice(&raw[anchor..pos]);
            self.ll_codes
                .push(encode_length(pos - anchor, 16, &mut bits));
            self.ml_codes
                .push(encode_length(matched.len - MIN_MATCH, 32, &mut bits));
            let code = if offset == reps[0] {
                0
            } else if offset == reps[1] {
                reps = [offset, reps[0], reps[2]];
                1
            } else if offset == reps[2] {
                reps = [offset, reps[0], reps[1]];
                2
            } else {
                let b = offset.ilog2();
                bits.put(offset - (1 << b), b);
                reps = [offset, reps[0], reps[1]];
                b as u8 + 3
            };
            self.of_codes.push(code);
            pos += matched.len;
            let first = match_start + 2;
            let last = pos - 1;
            for index in [first, last] {
                if index <= last && index < scan_end {
                    let word = u64::from_le_bytes(*raw[index..].first_chunk::<8>().unwrap());
                    if !LONG_ONLY {
                        insert(&mut self.table, hash_bits, index, word as u32);
                    }
                    insert_long(&mut self.long, hash_bits, index, word);
                    if index == last || matched.len < 8 {
                        break;
                    }
                }
            }
            anchor = pos;
            no_match = 0;
        }
        bits.finish();
        if anchor != 0 {
            self.literals.extend_from_slice(&raw[anchor..]);
        }
    }
}

fn put_word(output: &mut [u8], index: usize, value: usize) {
    output[index * 4..index * 4 + 4].copy_from_slice(&(value as u32).to_be_bytes());
}

#[derive(Clone, Copy, Default)]
struct Match {
    prev: usize,
    len: usize,
}

impl Match {
    fn savings(self, pos: usize, reps: [usize; 3]) -> isize {
        let offset = pos - self.prev;
        let extra = if reps.contains(&offset) {
            0
        } else {
            offset.ilog2() as isize
        };
        6 * self.len as isize - extra
    }
}

#[inline]
fn insert(table: &mut [[u32; 2]], hash_bits: u32, pos: usize, word: u32) -> ([u32; 2], u32) {
    let hash = word.wrapping_mul(0x9e37_79b1);
    let tag = hash << HASH_BITS & !POS_MASK;
    let bucket = &mut table[(hash >> (32 - hash_bits)) as usize];
    let old = *bucket;
    *bucket = [tag | (pos as u32 + 1), old[0]];
    (old, tag)
}

#[inline]
fn find_match<const LONG_ONLY: bool, const DISTANCES: usize>(
    table: &mut [[u32; 2]],
    long: &mut [u32],
    hash_bits: u32,
    raw: &[u8],
    pos: usize,
    reps: [usize; 3],
    minimum: usize,
) -> Match {
    let word = u64::from_le_bytes(*raw[pos..].first_chunk::<8>().unwrap());
    // Start the independent hash lookups before checking recent distances.
    let short = (!LONG_ONLY).then(|| insert(table, hash_bits, pos, word as u32));
    let prev = insert_long(long, hash_bits, pos, word);
    let mut best = Match::default();
    for offset in reps.into_iter().take(DISTANCES) {
        if let Some(prev) = pos.checked_sub(offset) {
            let len = match_len(raw, prev, pos, word, MIN_MATCH);
            if len > best.len {
                best = Match { prev, len };
                if len >= LAZY_LIMIT {
                    break;
                }
            }
        }
    }
    if prev < pos && best.len < LAZY_LIMIT {
        let len = match_len(raw, prev, pos, word, 8);
        if len >= minimum.max(8) && len > best.len {
            return Match { prev, len };
        }
    }
    if let Some((entries, tag)) = short
        && best.len < LAZY_LIMIT
    {
        let threshold = if best.len == 0 {
            minimum.max(4)
        } else {
            best.len + 2
        };
        for entry in entries {
            let prev = ((entry ^ tag).wrapping_sub(1)) as usize;
            if prev < pos && (best.len == 0 || best.prev != prev) {
                let len = match_len(raw, prev, pos, word, threshold);
                if len >= threshold && len > best.len {
                    best = Match { prev, len };
                    if len >= LAZY_LIMIT {
                        break;
                    }
                }
            }
        }
    }
    best
}

#[inline]
fn insert_long(table: &mut [u32], hash_bits: u32, pos: usize, word: u64) -> usize {
    let hash = (word.wrapping_mul(0x9e37_79b1_85eb_ca87) >> 32) as u32;
    let tag = hash << HASH_BITS & !POS_MASK;
    let entry = std::mem::replace(
        &mut table[(hash >> (32 - hash_bits)) as usize],
        tag | (pos as u32 + 1),
    );
    (entry ^ tag).wrapping_sub(1) as usize
}

#[inline]
fn match_len(raw: &[u8], prev: usize, pos: usize, word: u64, min: usize) -> usize {
    let diff = word ^ u64::from_le_bytes(*raw[prev..].first_chunk::<8>().unwrap());
    if diff & 0x00ff_ffff != 0 {
        0
    } else if diff == 0 {
        8 + match_tail(raw, prev + 8, pos + 8)
    } else {
        let len = (diff.trailing_zeros() >> 3) as usize;
        if len >= min { len } else { 0 }
    }
}

#[derive(Default)]
pub(crate) struct Decoder {
    literals: Vec<u8>,
    ll_codes: Vec<u8>,
    ml_codes: Vec<u8>,
    of_codes: Vec<u8>,
}

impl Decoder {
    pub(crate) fn decode(
        &mut self,
        payload: &[u8],
        raw: &mut [u8],
        parallel: bool,
    ) -> io::Result<()> {
        let (header, mut payload) = payload
            .split_first_chunk::<HEADER_LEN>()
            .ok_or_else(|| invalid("truncated fast chunk header"))?;
        let words = header.as_chunks::<4>().0;
        let [
            num_sequences,
            literals_len,
            lit_len,
            ll_len,
            ml_len,
            of_len,
            extra_len,
        ] = std::array::from_fn(|i| u32::from_be_bytes(words[i]) as usize);
        if literals_len > raw.len() || num_sequences > (raw.len() - literals_len) / MIN_MATCH {
            return Err(invalid("invalid fast chunk sequence or literal count"));
        }
        let mut streams = [&[][..]; 5];
        for (stream, len) in streams
            .iter_mut()
            .zip([lit_len, ll_len, ml_len, of_len, extra_len])
        {
            (*stream, payload) = payload
                .split_at_checked(len)
                .ok_or_else(|| invalid("invalid fast chunk stream lengths"))?;
        }
        if !payload.is_empty() {
            return Err(invalid("invalid fast chunk stream lengths"));
        }
        let [lit, ll, ml, of, extra] = streams;
        let streams = [
            (lit, literals_len, &mut self.literals),
            (ll, num_sequences, &mut self.ll_codes),
            (ml, num_sequences, &mut self.ml_codes),
            (of, num_sequences, &mut self.of_codes),
        ];
        let decode = |(stream, len, buffer): (&[u8], usize, &mut Vec<u8>)| {
            decode_bytes(stream, len, buffer).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid fast v2 chunk entropy stream: {error}"),
                )
            })
        };
        if parallel {
            let results: Vec<_> = streams.into_par_iter().map(decode).collect();
            for result in results {
                result?;
            }
        } else {
            streams.into_iter().try_for_each(decode)?;
        }
        let mut bits = BitReader::new(extra);
        let mut literals = self.literals.as_slice();
        let (mut dst, mut reps) = (0, [1, 4, 8]);
        for ((&ll, &ml), &of) in self.ll_codes.iter().zip(&self.ml_codes).zip(&self.of_codes) {
            let lit_len = bits.length(ll, 16)?;
            let match_len = bits.length(ml, 32)? + MIN_MATCH;
            let offset = match of {
                0 => reps[0],
                1 => {
                    reps.swap(0, 1);
                    reps[0]
                }
                _ => {
                    let offset = if of == 2 {
                        reps[2]
                    } else {
                        bits.value(u32::from(of - 3))?
                    };
                    reps = [offset, reps[0], reps[1]];
                    offset
                }
            };
            let end = dst + lit_len;
            if end + match_len > raw.len() {
                return Err(invalid("invalid fast chunk match length"));
            }
            let src = end
                .checked_sub(offset)
                .ok_or_else(|| invalid("invalid fast chunk match offset"))?;
            // arm64 can copy 16 literals and let the speculative suffix
            // overlap. the real match must still fit in the history.
            const ARM64: bool = cfg!(target_arch = "aarch64");
            const LITERALS: usize = if ARM64 { 16 } else { 8 };
            let min_offset = if ARM64 { match_len } else { 32 };
            if lit_len <= LITERALS
                && match_len <= 32
                && offset >= min_offset
                && end + 32 <= raw.len()
                && let Some(word) = literals.first_chunk::<LITERALS>()
            {
                raw[dst..dst + LITERALS].copy_from_slice(word);
                literals = &literals[lit_len..];
                raw.copy_within(src..src + 32, end);
                dst = end + match_len;
                continue;
            }
            if lit_len != 0 {
                let (prefix, rest) = literals
                    .split_at_checked(lit_len)
                    .ok_or_else(|| invalid("invalid fast chunk literal length"))?;
                if lit_len <= 8
                    && dst + 8 <= raw.len()
                    && let Some(word) = literals.first_chunk::<8>()
                {
                    raw[dst..dst + 8].copy_from_slice(word);
                } else {
                    raw[dst..end].copy_from_slice(prefix);
                }
                literals = rest;
            }
            copy_match(raw, src, end, match_len, offset);
            dst = end + match_len;
        }
        if literals.len() != raw.len() - dst {
            return Err(invalid("invalid fast chunk trailing literals"));
        }
        if !bits.is_finished() {
            return Err(invalid("unused fast chunk extra bits"));
        }
        raw[dst..].copy_from_slice(literals);
        Ok(())
    }
}

fn copy_match(raw: &mut [u8], src: usize, dst: usize, len: usize, offset: usize) {
    if offset >= 8 && len <= 16 && dst + len.div_ceil(8) * 8 <= raw.len() {
        raw.copy_within(src..src + 8, dst);
        if len > 8 {
            raw.copy_within(src + 8..src + 16, dst + 8);
        }
    } else if offset >= len {
        let (history, output) = raw.split_at_mut(dst);
        output[..len].copy_from_slice(&history[src..src + len]);
    } else if offset == 1 {
        let byte = raw[src];
        raw[dst..dst + len].fill(byte);
    } else {
        raw.copy_within(src..dst, dst);
        let mut copied = offset;
        while copied < len {
            let step = copied.min(len - copied);
            raw.copy_within(dst..dst + step, dst + copied);
            copied += step;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_match_parse_borrows_literals_and_discards_raw_candidates() {
        let mut encoder = Encoder::default();
        let mut output = Vec::new();
        // Every triple is unique, but a 128-symbol alphabet can still compress.
        let raw: Vec<u8> = (0..64)
            .flat_map(|i| (64..128).flat_map(move |j| [i, j]))
            .collect();
        encoder.encode(&raw, &mut output, MatchSearch::ThreeDistances);
        assert!(encoder.ll_codes.is_empty());
        assert_eq!(encoder.literals.capacity(), 0);
        assert!(!output.is_empty() && output.len() < raw.len());
        let mut decoded = vec![0; raw.len()];
        Decoder::default()
            .decode(&output, &mut decoded, false)
            .unwrap();
        assert_eq!(decoded, raw);
        // Reusing a buffer must discard the preceding compressed payload.
        let uniform: Vec<u8> = (0..=255).collect();
        encoder.encode_dense(&uniform, &mut output);
        assert!(output.is_empty());
        assert_eq!(encoder.literals.capacity(), 0);
    }

    #[test]
    fn nonoverlapping_match_copies_exactly_to_the_end_of_the_chunk() {
        let mut raw = *b"abcdefghijklmnopqrst_________";
        copy_match(&mut raw, 4, 20, 9, 16);
        assert_eq!(&raw, b"abcdefghijklmnopqrstefghijklm");
    }

    #[test]
    fn long_probe_finds_a_match_evicted_from_the_short_bucket() {
        let raw = b"ABCDabcd01234567ABCDwxyzabcdefghABCD000011112222ABCDabcd76543210";
        let mut table = [[0; 2]; 256];
        let mut long = [0; 256];
        for pos in [0, 16, 32] {
            find_match::<false, 2>(&mut table, &mut long, 8, raw, pos, [1, 4, 8], 3);
        }
        let matched = find_match::<false, 2>(&mut table, &mut long, 8, raw, 48, [1, 4, 8], 3);
        assert_eq!((matched.prev, matched.len), (0, 8));
    }

    #[test]
    fn lazy_probe_checks_short_bucket_when_long_match_is_below_minimum() {
        let raw = b"ABCDabcd12345678ABCDabcd00000000ABCDabcd12340000";
        let mut table = [[0; 2]; 256];
        let mut long = [0; 256];
        for pos in [0, 16] {
            find_match::<false, 2>(&mut table, &mut long, 8, raw, pos, [1, 4, 8], 3);
        }
        let matched = find_match::<false, 0>(&mut table, &mut long, 8, raw, 32, [1, 4, 8], 10);
        assert_eq!((matched.prev, matched.len), (0, 12));
    }

    #[test]
    fn fixed_width_copy_respects_the_match_and_output_boundaries() {
        // one literal followed by 31 repeats, then a match 32 bytes back.
        for trailing in [8u32, 15, 16, 17] {
            let suffix = &b"trailendtrailend!"[..trailing as usize];
            for len in [15, 16, 17, 23, 24, 25, 31, 32, 33] {
                let mut payload = [2, trailing + 1, trailing + 2, 3, 3, 3, 1]
                    .into_iter()
                    .flat_map(u32::to_be_bytes)
                    .collect::<Vec<_>>();
                payload.extend_from_slice(b"\x01a");
                payload.extend_from_slice(suffix);
                payload.extend_from_slice(&[1, 1, 0]);
                payload.extend_from_slice(&[1, 28, len - 3]);
                payload.extend_from_slice(&[1, 0, 8]);
                payload.push(0);
                let mut raw = vec![0x55; 32 + usize::from(len) + suffix.len()];
                Decoder::default()
                    .decode(&payload, &mut raw, false)
                    .unwrap();
                let (matches, tail) = raw.split_at(raw.len() - suffix.len());
                assert!(matches.iter().all(|&b| b == b'a'));
                assert_eq!(tail, suffix);
                *payload.last_mut().unwrap() = 1;
                assert!(
                    Decoder::default()
                        .decode(&payload, &mut raw, false)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn short_matches_can_end_at_or_cross_the_history_boundary() {
        let literals = b"abcdefghijklmnop0123456789abcdefghijklmnopqrstuv";
        for offset in 3u8..=16 {
            for len in 3..=17 {
                let mut payload = [1u32, 48, 49, 2, 2, 2, 1]
                    .into_iter()
                    .flat_map(u32::to_be_bytes)
                    .collect::<Vec<_>>();
                payload.push(1);
                payload.extend_from_slice(literals);
                // 16 literals use four zero bits. the offset follows.
                let width = offset.ilog2() as u8;
                let extra = (offset - (1 << width)) << 4;
                payload.extend_from_slice(&[0, 16, 0, len - 3, 0, 3 + width, extra]);
                let mut expected = literals[..16].to_vec();
                for _ in 0..len {
                    expected.push(expected[expected.len() - usize::from(offset)]);
                }
                expected.extend_from_slice(&literals[16..]);
                let mut raw = vec![0x55; expected.len()];
                Decoder::default()
                    .decode(&payload, &mut raw, false)
                    .unwrap();
                assert_eq!(raw, expected);
            }
        }
    }

    #[test]
    fn repeat_codes_move_the_selected_offset_to_the_front() {
        let mut payload = [6u32, 8, 9, 7, 2, 7, 1]
            .into_iter()
            .flat_map(u32::to_be_bytes)
            .collect::<Vec<_>>();
        payload.extend_from_slice(b"\x01abcdefgh");
        payload.extend_from_slice(&[1, 8, 0, 0, 0, 0, 0]);
        payload.extend_from_slice(&[0, 0]);
        payload.extend_from_slice(&[1, 2, 2, 1, 0, 6, 0]);
        payload.push(1);

        let mut decoder = Decoder::default();
        let mut raw = [0; 26];
        decoder.decode(&payload, &mut raw, false).unwrap();
        assert_eq!(&raw, b"abcdefghabchabghabchhabgha");

        *payload.last_mut().unwrap() |= 0x80;
        let error = decoder.decode(&payload, &mut raw, false).unwrap_err();
        assert_eq!(error.to_string(), "unused fast chunk extra bits");
    }
}

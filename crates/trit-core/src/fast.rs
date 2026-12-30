//! Byte LZ77 with separate static rANS streams for literals and sequence codes.

use std::io;

use trit_rans::byte_rans::{decode_bytes, encode_bytes};

use crate::{MAX_CHUNK_LOG2, invalid};

const HASH_BITS: u32 = 16;
const POS_MASK: u32 = (1 << MAX_CHUNK_LOG2) - 1;
const MIN_MATCH: usize = 4;
const HASH_MATCH: usize = 6;
const HASH_MASK: u64 = (1 << (HASH_MATCH * 8)) - 1;
const PROBE_BYTES: usize = size_of::<u64>();
const LAZY_LIMIT: usize = 9;
const HEADER_LEN: usize = 7 * size_of::<u32>();

#[derive(Default)]
pub(crate) struct FastEncoder {
    hash_table: Vec<u32>,
    literals: Vec<u8>,
    ll_codes: Vec<u8>,
    ml_codes: Vec<u8>,
    of_codes: Vec<u8>,
    extra_bits: Vec<u8>,
}

impl FastEncoder {
    pub(crate) fn encode(&mut self, raw: &[u8]) -> Vec<u8> {
        self.parse(raw);
        let streams = [
            encode_bytes(&self.literals),
            encode_bytes(&self.ll_codes),
            encode_bytes(&self.ml_codes),
            encode_bytes(&self.of_codes),
        ];
        let lengths = streams.each_ref().map(Vec::len);
        let mut payload =
            Vec::with_capacity(HEADER_LEN + lengths.iter().sum::<usize>() + self.extra_bits.len());
        for len in [self.ll_codes.len(), self.literals.len()]
            .into_iter()
            .chain(lengths)
            .chain([self.extra_bits.len()])
        {
            payload.extend_from_slice(&(len as u32).to_be_bytes());
        }
        for stream in streams {
            payload.extend_from_slice(&stream);
        }
        payload.extend_from_slice(&self.extra_bits);
        payload
    }

    fn parse(&mut self, raw: &[u8]) {
        let hash_bits = raw.len().max(256).ilog2().min(HASH_BITS);
        let hash_shift = 32 - hash_bits;
        self.hash_table.clear();
        self.hash_table.resize(1 << hash_bits, 0);
        self.literals.clear();
        self.ll_codes.clear();
        self.ml_codes.clear();
        self.of_codes.clear();
        self.extra_bits.clear();
        let mut bits = BitWriter::new(&mut self.extra_bits);
        let (mut anchor, mut pos, mut no_match) = (0, 0, 0);
        let scan_end = raw.len().saturating_sub(PROBE_BYTES - 1);
        while pos < scan_end {
            if let Some(mut matched) =
                find_match::<false>(&mut self.hash_table, hash_shift, raw, pos)
            {
                if matched.len < LAZY_LIMIT
                    && pos + 1 < scan_end
                    && let Some(next) =
                        find_match::<true>(&mut self.hash_table, hash_shift, raw, pos + 1)
                    && next.len > matched.len + 1
                {
                    pos += 1;
                    matched = next;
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
                let b = offset.ilog2();
                self.of_codes.push(b as u8);
                bits.put(offset - (1 << b), b);
                pos += matched.len;
                anchor = pos;
                no_match = 0;
            } else {
                no_match += 1;
                pos += 1 + (no_match >> 6).min(15);
            }
        }
        bits.finish();
        self.literals.extend_from_slice(&raw[anchor..]);
    }
}

struct Match {
    prev: usize,
    len: usize,
}

#[inline]
fn find_match<const LAZY: bool>(
    table: &mut [u32],
    hash_shift: u32,
    raw: &[u8],
    pos: usize,
) -> Option<Match> {
    let word = u64::from_le_bytes(*raw[pos..].first_chunk::<PROBE_BYTES>().unwrap());
    let hash = (((word & HASH_MASK).wrapping_mul(0x9e37_79b1_85eb_ca87)) >> 32) as u32;
    // the unused position bits hold a fingerprint to avoid touching history on misses.
    let tag = hash << HASH_BITS & !POS_MASK;
    let entry = std::mem::replace(
        &mut table[(hash >> hash_shift) as usize],
        tag | (pos as u32 + 1),
    );
    // untag and unbias in one check, rejecting both empty slots and other tags.
    let index = (entry ^ tag).wrapping_sub(1);
    if index >= POS_MASK {
        return None;
    }
    let prev = index as usize;
    let diff = u64::from_le_bytes(*raw[prev..].first_chunk::<PROBE_BYTES>().unwrap()) ^ word;
    // a lazy match must cover at least eight bytes to beat even a six-byte match.
    let mask = if LAZY { u64::MAX } else { HASH_MASK };
    if diff & mask != 0 {
        return None;
    }
    let len = if diff == 0 {
        PROBE_BYTES + match_tail(raw, prev + PROBE_BYTES, pos + PROBE_BYTES)
    } else {
        (diff.trailing_zeros() >> 3) as usize
    };
    Some(Match { prev, len })
}

pub(super) fn match_tail(raw: &[u8], prev: usize, pos: usize) -> usize {
    let mut a = &raw[prev..];
    let mut b = &raw[pos..];
    while let Some((word, rest)) = b.split_first_chunk::<8>() {
        let other = a.first_chunk::<8>().unwrap();
        let diff = u64::from_ne_bytes(*other) ^ u64::from_ne_bytes(*word);
        if diff != 0 {
            return raw.len() - pos - b.len() + (diff.to_le().trailing_zeros() >> 3) as usize;
        }
        b = rest;
        a = &a[8..];
    }
    let mut tail = 0;
    while tail < b.len() && a[tail] == b[tail] {
        tail += 1;
    }
    raw.len() - pos - b.len() + tail
}

pub(super) struct BitWriter<'a> {
    bytes: &'a mut Vec<u8>,
    buf: u64,
    count: u32,
}

impl<'a> BitWriter<'a> {
    pub(super) fn new(bytes: &'a mut Vec<u8>) -> Self {
        Self {
            bytes,
            buf: 0,
            count: 0,
        }
    }

    pub(super) fn put(&mut self, value: usize, width: u32) {
        // A field adds at most MAX_CHUNK_LOG2 bits to at most 31 pending
        // bits, so one 32-bit flush always leaves room for the next field.
        debug_assert!(width <= u32::from(MAX_CHUNK_LOG2));
        debug_assert!(value < (1 << width));
        self.buf |= (value as u64) << self.count;
        self.count += width;
        if self.count >= 32 {
            self.bytes
                .extend_from_slice(&(self.buf as u32).to_le_bytes());
            self.buf >>= 32;
            self.count -= 32;
        }
    }

    pub(super) fn finish(self) {
        let tail = (self.buf as u32).to_le_bytes();
        self.bytes
            .extend_from_slice(&tail[..self.count.div_ceil(8) as usize]);
    }
}

pub(super) fn encode_length(value: usize, limit: usize, bits: &mut BitWriter<'_>) -> u8 {
    if value < limit {
        value as u8
    } else {
        let b = value.ilog2();
        bits.put(value - (1 << b), b);
        (limit as u32 + b - limit.ilog2()) as u8
    }
}

// the buffered reader refills a word at a time. arm64 reads directly
// from the input instead, so it only needs a bit offset.
#[cfg(not(target_arch = "aarch64"))]
pub(super) struct BitReader<'a> {
    bytes: &'a [u8],
    buf: u64,
    count: u32,
}

#[cfg(not(target_arch = "aarch64"))]
impl<'a> BitReader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            buf: 0,
            count: 0,
        }
    }

    pub(super) fn is_finished(&self) -> bool {
        self.bytes.is_empty() && self.count < 8 && self.buf == 0
    }

    pub(super) fn value(&mut self, width: u32) -> io::Result<usize> {
        if width > u32::from(MAX_CHUNK_LOG2) {
            return Err(invalid("invalid fast chunk sequence code"));
        }
        if self.count < width {
            if let Some((word, rest)) = self.bytes.split_first_chunk::<4>() {
                self.bytes = rest;
                self.buf |= u64::from(u32::from_le_bytes(*word)) << self.count;
                self.count += 32;
            } else {
                while self.count < width {
                    let (&byte, rest) = self
                        .bytes
                        .split_first()
                        .ok_or_else(|| invalid("truncated fast chunk extra bits"))?;
                    self.bytes = rest;
                    self.buf |= u64::from(byte) << self.count;
                    self.count += 8;
                }
            }
        }
        let base = 1 << width;
        let value = base | (self.buf & (base - 1));
        self.buf >>= width;
        self.count -= width;
        Ok(value as usize)
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) struct BitReader<'a> {
    bytes: &'a [u8],
    // bits already consumed in the first byte (0..=7)
    skip: u32,
}

#[cfg(target_arch = "aarch64")]
impl<'a> BitReader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, skip: 0 }
    }

    pub(super) fn is_finished(&self) -> bool {
        // only zero padding in a partially consumed byte may remain.
        match self.bytes {
            [] => self.skip == 0,
            [last] => self.skip != 0 && last >> self.skip == 0,
            _ => false,
        }
    }

    #[inline]
    pub(super) fn value(&mut self, width: u32) -> io::Result<usize> {
        if width > u32::from(MAX_CHUNK_LOG2) {
            return Err(invalid("invalid fast chunk sequence code"));
        }
        // even at bit 7, a 22-bit field fits in a four-byte window.
        // advance by whole bytes and leave any partial byte in the slice.
        const { assert!(MAX_CHUNK_LOG2 + 7 <= 32) }
        let end = self.skip + width;
        let word = if let Some(word) = self.bytes.first_chunk::<4>() {
            u32::from_le_bytes(*word)
        } else {
            self.tail(end)?
        };
        let base = 1u32 << width;
        let value = base | ((word >> self.skip) & (base - 1));
        self.bytes = &self.bytes[(end / 8) as usize..];
        self.skip = end % 8;
        Ok(value as usize)
    }

    #[cold]
    fn tail(&self, end: u32) -> io::Result<u32> {
        if end as usize > self.bytes.len() * 8 {
            return Err(invalid("truncated fast chunk extra bits"));
        }
        let mut last = [0; 4];
        last[..self.bytes.len()].copy_from_slice(self.bytes);
        Ok(u32::from_le_bytes(last))
    }
}

impl BitReader<'_> {
    pub(super) fn length(&mut self, code: u8, limit: u32) -> io::Result<usize> {
        let code = u32::from(code);
        if code < limit {
            Ok(code as usize)
        } else {
            self.value(code - limit + limit.ilog2())
        }
    }
}

fn decode_stream(stream: &[u8], len: usize) -> io::Result<Vec<u8>> {
    let mut decoded = vec![0; len];
    decode_bytes(stream, len, &mut decoded).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid fast chunk entropy stream: {error}"),
        )
    })?;
    Ok(decoded)
}

pub(crate) fn decode(payload: &[u8], raw: &mut [u8]) -> io::Result<()> {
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
    let literals = decode_stream(lit, literals_len)?;
    let ll_codes = decode_stream(ll, num_sequences)?;
    let ml_codes = decode_stream(ml, num_sequences)?;
    let of_codes = decode_stream(of, num_sequences)?;
    let mut bits = BitReader::new(extra);
    let mut literals = literals.as_slice();
    let mut dst = 0;
    for ((ll, ml), of) in ll_codes.into_iter().zip(ml_codes).zip(of_codes) {
        let lit_len = bits.length(ll, 16)?;
        let match_len = bits.length(ml, 32)? + MIN_MATCH;
        let offset = bits.value(u32::from(of))?;
        let (prefix, rest) = literals
            .split_at_checked(lit_len)
            .ok_or_else(|| invalid("invalid fast chunk literal length"))?;
        literals = rest;
        let end = dst + lit_len;
        if end + match_len > raw.len() {
            return Err(invalid("invalid fast chunk match length"));
        }
        let src = end
            .checked_sub(offset)
            .ok_or_else(|| invalid("invalid fast chunk match offset"))?;
        raw[dst..end].copy_from_slice(prefix);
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

fn copy_match(raw: &mut [u8], src: usize, dst: usize, len: usize, offset: usize) {
    if offset >= len {
        raw.copy_within(src..src + len, dst);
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
    fn extra_bits_at_every_alignment_and_tail_length() {
        for skip in 0..8 {
            for width in 0..=u32::from(MAX_CHUNK_LOG2) {
                let base = 1u32 << width;
                let value = 0x35_a6b7 & (base - 1);
                let word = (value << skip) | ((1 << skip) - 1);
                let bytes = word.to_le_bytes();
                let used = (skip + width).div_ceil(8) as usize;
                for len in 0..=bytes.len() {
                    let mut reader = BitReader::new(&bytes[..len]);
                    let result = reader.value(skip).and_then(|_| reader.value(width));
                    if len < used {
                        assert!(result.is_err());
                    } else {
                        assert_eq!(result.unwrap(), (base | value) as usize);
                        assert_eq!(reader.is_finished(), len == used);
                    }
                }
            }
        }
    }

    #[test]
    fn extra_bits_reject_nonzero_padding_and_oversized_codes() {
        for width in 1..8 {
            let bytes = [1u8 << width];
            let mut reader = BitReader::new(&bytes);
            assert_eq!(reader.value(width).unwrap(), 1 << width);
            assert!(!reader.is_finished());
        }
        let mut reader = BitReader::new(&[0; 4]);
        assert!(reader.value(u32::from(MAX_CHUNK_LOG2) + 1).is_err());
    }

    #[test]
    fn extra_bits_match_lsb_first_packing_at_every_word_boundary() {
        for pending in 0..32 {
            for width in 0..=u32::from(MAX_CHUNK_LOG2) {
                let mut bytes = Vec::new();
                let mut writer = BitWriter::new(&mut bytes);
                let mut expected = 0u128;
                let mut position = 0u32;
                // Fill a partial word, cross it with a variable-width field,
                // then exercise the carry through several more flushes.
                for n in [pending / 2, pending - pending / 2, width, 22, 19, 21, 2] {
                    let value = 0x35_a6b7 & ((1usize << n) - 1);
                    writer.put(value, n);
                    expected |= (value as u128) << position;
                    position += n;
                }
                writer.finish();
                let len = position.div_ceil(8) as usize;
                assert_eq!(
                    bytes,
                    &expected.to_le_bytes()[..len],
                    "pending={pending}, width={width}"
                );
            }
        }
    }

    #[test]
    fn match_probe_distinguishes_short_matches_from_lazy_candidates() {
        let raw = b"abcdefX!abcdefY!abcdefX!";
        let mut table = [0; 1 << 8];
        assert!(find_match::<false>(&mut table, 24, raw, 0).is_none());
        assert!(find_match::<true>(&mut table, 24, raw, 8).is_none());

        let matched = find_match::<false>(&mut table, 24, raw, 16).unwrap();
        assert_eq!((matched.prev, matched.len), (8, 6));

        table.fill(0);
        assert!(find_match::<false>(&mut table, 24, raw, 0).is_none());
        let matched = find_match::<true>(&mut table, 24, raw, 16).unwrap();
        assert_eq!((matched.prev, matched.len), (0, 8));
    }
}

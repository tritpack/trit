//! Byte LZ77 with separate static rANS streams for literals and sequence codes.

use std::io;

use trit_rans::byte_rans::{decode_bytes, encode_bytes};

use crate::{MAX_CHUNK_LOG2, invalid};

const HASH_SIZE: usize = 1 << 16;
const MIN_MATCH: usize = 4;
const HEADER_LEN: usize = 7 * size_of::<u32>();

pub(crate) struct FastEncoder {
    hash_table: Vec<u32>,
    literals: Vec<u8>,
    ll_codes: Vec<u8>,
    ml_codes: Vec<u8>,
    of_codes: Vec<u8>,
    extra_bits: Vec<u8>,
}

impl Default for FastEncoder {
    fn default() -> Self {
        Self {
            hash_table: vec![u32::MAX; HASH_SIZE],
            literals: Vec::new(),
            ll_codes: Vec::new(),
            ml_codes: Vec::new(),
            of_codes: Vec::new(),
            extra_bits: Vec::new(),
        }
    }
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
        self.hash_table.fill(u32::MAX);
        self.literals.clear();
        self.ll_codes.clear();
        self.ml_codes.clear();
        self.of_codes.clear();
        self.extra_bits.clear();
        let mut bits = BitWriter {
            bytes: &mut self.extra_bits,
            buf: 0,
            count: 0,
        };
        let (mut anchor, mut pos, mut no_match) = (0, 0, 0);
        while pos + MIN_MATCH <= raw.len() {
            let word = u32::from_le_bytes(raw[pos..pos + MIN_MATCH].try_into().unwrap());
            let hash = (word.wrapping_mul(0x9E37_79B1) >> 16) as usize;
            let prev = self.hash_table[hash] as usize;
            self.hash_table[hash] = pos as u32;
            if prev < pos && raw[prev..prev + MIN_MATCH] == word.to_le_bytes() {
                let matched = MIN_MATCH + match_tail(raw, prev + MIN_MATCH, pos + MIN_MATCH);
                self.literals.extend_from_slice(&raw[anchor..pos]);
                self.ll_codes
                    .push(encode_length(pos - anchor, 16, &mut bits));
                self.ml_codes
                    .push(encode_length(matched - MIN_MATCH, 32, &mut bits));
                let offset = pos - prev;
                let b = offset.ilog2();
                self.of_codes.push(b as u8);
                bits.put(offset - (1 << b), b);
                pos += matched;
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

fn match_tail(raw: &[u8], prev: usize, pos: usize) -> usize {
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
    raw.len() - pos - b.len() + a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

struct BitWriter<'a> {
    bytes: &'a mut Vec<u8>,
    buf: u32,
    count: u32,
}

impl BitWriter<'_> {
    fn put(&mut self, value: usize, width: u32) {
        self.buf |= (value as u32) << self.count;
        self.count += width;
        while self.count >= 8 {
            self.bytes.push(self.buf as u8);
            self.buf >>= 8;
            self.count -= 8;
        }
    }

    fn finish(self) {
        if self.count != 0 {
            self.bytes.push(self.buf as u8);
        }
    }
}

fn encode_length(value: usize, limit: usize, bits: &mut BitWriter<'_>) -> u8 {
    if value < limit {
        value as u8
    } else {
        let b = value.ilog2();
        bits.put(value - (1 << b), b);
        (limit as u32 + b - limit.ilog2()) as u8
    }
}

struct BitReader<'a> {
    bytes: &'a [u8],
    buf: u32,
    count: u32,
}

impl BitReader<'_> {
    fn value(&mut self, width: u32) -> io::Result<usize> {
        if width > u32::from(MAX_CHUNK_LOG2) {
            return Err(invalid("invalid fast chunk sequence code"));
        }
        while self.count < width {
            let (&byte, rest) = self
                .bytes
                .split_first()
                .ok_or_else(|| invalid("truncated fast chunk extra bits"))?;
            self.bytes = rest;
            self.buf |= u32::from(byte) << self.count;
            self.count += 8;
        }
        let base = 1 << width;
        let value = base | (self.buf & (base - 1));
        self.buf >>= width;
        self.count -= width;
        Ok(value as usize)
    }

    fn length(&mut self, code: u8, limit: u32) -> io::Result<usize> {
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
    let mut bits = BitReader {
        bytes: extra,
        buf: 0,
        count: 0,
    };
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
    if !bits.bytes.is_empty() || bits.buf != 0 {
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

//! Binary rANS, compatible with Fabian Giesen's public-domain ryg_rans, and
//! four-way interleaved static rANS for byte symbols.
//!
//! Encode in reverse order and decode in forward order with the same probabilities.
//! Probabilities are clamped to `1..=4095` in both directions. The stream contains
//! neither a symbol count nor a checksum: callers must supply the count and should
//! use an outer checksum to detect arbitrary corruption.

pub mod byte_rans;
pub mod fast_rans;

/// Probability precision (a total frequency of 4096).
pub const PROB_BITS: u32 = 12;
const TOTAL: u32 = 1 << PROB_BITS;
const LOWER: u32 = 1 << 23;
const UPPER: u32 = LOWER << 8;

/// A malformed or incomplete rANS stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The payload ends before decoding can finish.
    Truncated,
    /// The payload is invalid or does not match the expected output length.
    Corrupt,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Truncated => "truncated rANS stream",
            Self::Corrupt => "corrupt rANS stream",
        })
    }
}

impl std::error::Error for Error {}

fn range(p1: u16, bit: bool) -> (u32, u32) {
    let p1 = u32::from(p1.clamp(1, 4095));
    if bit {
        (TOTAL - p1, p1)
    } else {
        (0, TOTAL - p1)
    }
}

fn encode_renorm(mut state: u32, freq: u32, bytes: &mut Vec<u8>) -> u32 {
    let max = ((LOWER >> PROB_BITS) << 8) * freq;
    while state >= max {
        bytes.push(state as u8);
        state >>= 8;
    }
    state
}

/// `ceil(2^64 / f)` for `2 <= f < TOTAL`, so `(state * RECIPROCALS[f]) >> 64`
/// is exactly `state / f` for every `u32` state (Lemire, Kaser and Kurz,
/// "Faster Remainder by Direct Computation", 2019).
static RECIPROCALS: [u64; TOTAL as usize] = {
    let mut table = [0; TOTAL as usize];
    let mut f = 2;
    while f < TOTAL as usize {
        table[f] = u64::MAX / f as u64 + 1;
        f += 1;
    }
    table
};

fn encode_put(state: u32, start: u32, freq: u32) -> u32 {
    let quotient = if freq == 1 {
        state
    } else {
        let reciprocal = RECIPROCALS[(freq & (TOTAL - 1)) as usize];
        ((u128::from(reciprocal) * u128::from(state)) >> 64) as u32
    };
    (quotient << PROB_BITS) + (state - quotient * freq) + start
}

fn decode_get(state: u32) -> u32 {
    state & (TOTAL - 1)
}

fn decode_step(state: u32, start: u32, freq: u32) -> u32 {
    freq * (state >> PROB_BITS) + decode_get(state) - start
}

fn decode_renorm(mut state: u32, bytes: &mut &[u8]) -> Result<u32, Error> {
    while state < LOWER {
        let (&byte, rest) = bytes.split_first().ok_or(Error::Truncated)?;
        state = (state << 8) | u32::from(byte);
        *bytes = rest;
    }
    Ok(state)
}

/// A single rANS state with a backwards byte stream.
pub struct RansEncoder {
    state: u32,
    bytes: Vec<u8>,
}

impl Default for RansEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl RansEncoder {
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// Reserves room for `bytes` of output, including the 4-byte state.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            state: LOWER,
            bytes: Vec::with_capacity(bytes),
        }
    }

    /// Push a bit, last bit first. `p1` is clamped to `1..=4095`.
    pub fn encode_bit(&mut self, p1: u16, bit: bool) {
        let (start, freq) = range(p1, bit);
        self.state = encode_put(
            encode_renorm(self.state, freq, &mut self.bytes),
            start,
            freq,
        );
    }

    /// length if the stream were finished now, including the 4-byte state.
    pub fn encoded_len(&self) -> usize {
        self.bytes.len() + 4
    }

    /// Flush the little-endian state and return the forward-reading stream.
    pub fn finish(mut self) -> Vec<u8> {
        self.bytes
            .extend(self.state.to_le_bytes().into_iter().rev());
        self.bytes.reverse();
        self.bytes
    }
}

impl BitEncoder for RansEncoder {
    type Error = std::convert::Infallible;
    fn encode_bit(&mut self, p1: u16, bit: bool) -> Result<(), Self::Error> {
        Self::encode_bit(self, p1, bit);
        Ok(())
    }
}

/// A single forward-reading state borrowing its compressed bytes.
pub struct RansDecoder<'a> {
    state: u32,
    bytes: &'a [u8],
}

impl<'a> RansDecoder<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self, Error> {
        let header: [u8; 4] = bytes.get(..4).ok_or(Error::Truncated)?.try_into().unwrap();
        let state = u32::from_le_bytes(header);
        if !(LOWER..UPPER).contains(&state) {
            return Err(Error::Corrupt);
        }
        Ok(Self {
            state,
            bytes: &bytes[4..],
        })
    }

    /// Pop a bit. `p1` is clamped to `1..=4095`. Errors leave the decoder unchanged.
    pub fn decode_bit(&mut self, p1: u16) -> Result<bool, Error> {
        let bit = decode_get(self.state) >= TOTAL - u32::from(p1.clamp(1, 4095));
        let (start, freq) = range(p1, bit);
        let mut bytes = self.bytes;
        let state = decode_renorm(decode_step(self.state, start, freq), &mut bytes)?;
        self.state = state;
        self.bytes = bytes;
        Ok(bit)
    }

    /// Validate termination after the externally supplied number of bits.
    pub fn finish(self) -> Result<(), Error> {
        if self.state == LOWER && self.bytes.is_empty() {
            Ok(())
        } else {
            Err(Error::Corrupt)
        }
    }
}

impl BitDecoder for RansDecoder<'_> {
    type Error = Error;
    fn decode_bit(&mut self, p1: u16) -> Result<bool, Error> {
        Self::decode_bit(self, p1)
    }
}

/// Encodes bits in reverse order, last bit first.
pub trait BitEncoder {
    type Error;

    /// `p1` is the probability of a one, in units of 1/4096 and in 1..=4095.
    fn encode_bit(&mut self, p1: u16, bit: bool) -> Result<(), Self::Error>;
}

/// Decodes bits in forward order, first bit first.
pub trait BitDecoder {
    type Error;

    /// `p1` must match the value used to encode this bit.
    fn decode_bit(&mut self, p1: u16) -> Result<bool, Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_put_matches_division() {
        let mut seed = 0x9e37_79b9u32;
        for freq in 1..TOTAL {
            let max = ((LOWER >> PROB_BITS) << 8) * freq;
            for state in [0, 1, freq - 1, freq, freq + 1, max - 1, max / 2, u32::MAX]
                .into_iter()
                .chain((0..64).map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed % max
                }))
            {
                let expected = u64::from(state / freq) << PROB_BITS;
                let expected = expected + u64::from(state % freq) + 7;
                if expected <= u64::from(u32::MAX) {
                    assert_eq!(
                        u64::from(encode_put(state, 7, freq)),
                        expected,
                        "{state} / {freq}"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_round_trip() {
        let bytes = RansEncoder::default().finish();
        assert_eq!(bytes, LOWER.to_le_bytes());
        assert_eq!(RansDecoder::new(&bytes).unwrap().finish(), Ok(()));
    }

    #[test]
    fn single_bit_round_trip() {
        for p1 in [1, 2048, 4095] {
            for bit in [false, true] {
                let mut encoder = RansEncoder::new();
                encoder.encode_bit(p1, bit);
                let bytes = encoder.finish();
                let mut decoder = RansDecoder::new(&bytes).unwrap();
                assert_eq!(decoder.decode_bit(p1), Ok(bit));
                assert_eq!(decoder.finish(), Ok(()));
            }
        }
    }
}

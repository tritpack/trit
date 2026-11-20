//! Contracts for binary rANS with 12-bit probabilities.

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

//! Contracts for deterministic bitwise and byte-level predictors.

/// Bit position within a chunk. Bytes are coded most-significant bit first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BitCtx {
    pub byte_index: usize,
    /// The number of bits already known in the current byte (0..=7).
    pub bits_seen: u8,
    /// The known bits packed into the low `bits_seen` bits, first bit highest.
    pub prefix: u8,
}

/// Distribution over bytes. Each frequency is positive, and the sum is 65536.
pub type Dist256 = [u16; 256];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelId {
    pub id: u8,
    pub weights_hash: [u8; 32],
}

pub trait BitModel {
    /// Predicts a one in units of 1/4096, returning a value in 1..=4095.
    fn p1(&mut self, ctx: &BitCtx) -> u16;
    fn update(&mut self, bit: bool);
}

pub trait BytePredictor {
    fn reset(&mut self);
    fn predict(&mut self) -> &Dist256;
    fn update(&mut self, byte: u8);
    fn model_id(&self) -> ModelId;
}

//! Deterministic bitwise and byte-level predictors and the mixer that
//! combines them.
//!
//! Every byte is coded as 8 binary decisions, most significant bit first.
//! Bit models predict each decision as a 12-bit probability; a
//! [`BytePredictor`] predicts the whole byte once and [`ByteToBit`] splits
//! its distribution along the bit tree; the [`Mixer`] combines the
//! predictions in the stretch domain. Everything is integer arithmetic, so
//! output is bit-identical across platforms.
#![deny(
    clippy::float_arithmetic,
    clippy::float_cmp,
    clippy::float_cmp_const,
    clippy::cast_precision_loss
)]

mod adapter;
mod batch;
mod counter;
pub mod fixed;
mod kernels;
pub mod micro_ssm;
mod mixer;
mod models;
pub mod qmath;
pub mod softmax;
pub mod ternary;
pub mod tssm;

pub use adapter::ByteToBit;
pub use batch::{BatchedSsmWeights, BatchedTernarySsm};
pub use counter::Counter;
pub use micro_ssm::TernarySsm;
pub use mixer::{
    DEFAULT_LEARNING_RATE, MATCH_BUCKETS, MIXER_CONTEXTS, Mixer, match_bucket, mixer_context,
};
pub use models::{BASELINE_MODEL_ID, Order0, Order1, Order2};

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

/// Returns true when every frequency is positive and they sum to 65536.
pub fn is_valid_dist(dist: &Dist256) -> bool {
    dist.iter().all(|&f| f > 0) && dist.iter().map(|&f| u32::from(f)).sum::<u32>() == 1 << 16
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelId {
    pub id: u8,
    pub weights_hash: [u8; 32],
}

/// Predicts one bit at a time.
///
/// For each bit, the caller calls [`p1`](Self::p1) once with that bit's
/// context and then [`update`](Self::update) once with its value. Models
/// track their own byte history from those updates.
pub trait BitModel {
    /// Predicts a one in units of 1/4096, returning a value in 1..=4095.
    fn p1(&mut self, ctx: &BitCtx) -> u16;
    fn update(&mut self, bit: bool);
}

/// The swappable byte-level predictor slot (the SSM).
///
/// It runs once per byte: [`predict`](Self::predict) before the byte's first
/// bit and [`update`](Self::update) after its last, never once per bit.
/// [`ByteToBit`] adapts it to a [`BitModel`].
pub trait BytePredictor {
    fn reset(&mut self);
    /// Distribution of the next byte; see [`Dist256`].
    fn predict(&mut self) -> &Dist256;
    /// Advances the state after the byte is known.
    fn update(&mut self, byte: u8);
    /// Identifies the predictor and its weights in the `.trit` header.
    fn model_id(&self) -> ModelId;
}

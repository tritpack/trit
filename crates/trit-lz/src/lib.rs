//! Deterministic LZ77 bit prediction from bytes already observed in the chunk.

use trit_ssm::{BitCtx, BitModel};

pub const DEFAULT_MIN_LEN: usize = 5;
pub const DEFAULT_TABLE_LOG2: u32 = 22;

const HALF: u16 = 2048;
const SCALE: u16 = 4096;
const INITIAL_CONFIDENCE: u16 = 3840;
const CONFIDENCE_RATE: u16 = 32;

pub trait MatchModel: BitModel {
    /// The verified length in bytes of the active match, or zero without one.
    /// A mismatch drops the length immediately, even mid-byte.
    fn match_len(&self) -> usize;
}

#[derive(Clone, Copy)]
struct CopyMatch {
    next: usize,
    len: usize,
    byte: u8,
    bucket: usize,
}

/// Matches a rolling suffix against the most recent position in its hash slot.
/// Hash hits are checked against the actual bytes before starting a copy.
///
/// Feed bits MSB first with [`BitModel::update`], whether or not a prediction
/// was requested. Call [`Self::reset`] before starting an independent chunk.
/// A chunk can contain at most `u32::MAX` bytes.
pub struct HashMatchModel {
    history: Vec<u8>,
    // End offsets of contexts; zero is reserved for an empty slot.
    table: Vec<u32>,
    table_log2: u32,
    min_len: usize,
    suffix: u64,
    suffix_mask: u64,
    active: Option<CopyMatch>,
    confidence: [u16; u32::BITS as usize],
    partial_byte: u8,
    bits_seen: u8,
}

impl HashMatchModel {
    pub fn new() -> Self {
        Self::with_config(DEFAULT_MIN_LEN, DEFAULT_TABLE_LOG2)
    }

    /// Uses `min_len` bytes of context and `2^table_log2` hash slots.
    ///
    /// # Panics
    ///
    /// Panics unless `min_len` is in `1..=8` and `table_log2` is at most
    /// [`DEFAULT_TABLE_LOG2`].
    pub fn with_config(min_len: usize, table_log2: u32) -> Self {
        assert!((1..=8).contains(&min_len));
        assert!(table_log2 <= DEFAULT_TABLE_LOG2);
        Self {
            history: Vec::new(),
            table: vec![0; 1 << table_log2],
            table_log2,
            min_len,
            suffix: 0,
            suffix_mask: u64::MAX >> (64 - 8 * min_len),
            active: None,
            confidence: [INITIAL_CONFIDENCE; u32::BITS as usize],
            partial_byte: 0,
            bits_seen: 0,
        }
    }

    /// Clears chunk-local history and confidence while retaining allocations.
    pub fn reset(&mut self) {
        // The table is zero-initialized. No entries are written before
        // a full context is available, even after a partial byte.
        if self.history.len() >= self.min_len {
            self.table.fill(0);
        }
        self.history.clear();
        self.suffix = 0;
        self.active = None;
        self.confidence.fill(INITIAL_CONFIDENCE);
        self.partial_byte = 0;
        self.bits_seen = 0;
    }

    fn finish_byte(&mut self) {
        self.history.push(self.partial_byte);
        self.suffix = ((self.suffix << 8) | u64::from(self.partial_byte)) & self.suffix_mask;
        self.partial_byte = 0;
        self.bits_seen = 0;

        let end = self.history.len();
        if end < self.min_len {
            return;
        }
        let hash = self.suffix.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let slot = (hash.rotate_left(self.table_log2) as usize) & (self.table.len() - 1);
        let prev = self.table[slot] as usize;
        self.table[slot] = u32::try_from(end).expect("chunk length exceeds u32::MAX");

        if let Some(active) = &mut self.active {
            active.next += 1;
            active.len += 1;
            active.byte = self.history[active.next];
            active.bucket = active.len.ilog2() as usize;
        } else if prev != 0
            && self.history[prev - self.min_len..prev] == self.history[end - self.min_len..end]
        {
            self.active = Some(CopyMatch {
                next: prev,
                len: self.min_len,
                byte: self.history[prev],
                bucket: self.min_len.ilog2() as usize,
            });
        }
    }

    fn predicted_bit(&self, active: CopyMatch) -> bool {
        active.byte & (0x80 >> self.bits_seen) != 0
    }
}

impl Default for HashMatchModel {
    fn default() -> Self {
        Self::new()
    }
}

impl BitModel for HashMatchModel {
    #[inline]
    fn p1(&mut self, ctx: &BitCtx) -> u16 {
        debug_assert_eq!(ctx.byte_index, self.history.len());
        debug_assert_eq!(ctx.bits_seen, self.bits_seen);
        let Some(active) = self.active else {
            return HALF;
        };
        let confidence = self.confidence[active.bucket];
        if self.predicted_bit(active) {
            confidence
        } else {
            SCALE - confidence
        }
    }

    #[inline]
    fn update(&mut self, bit: bool) {
        if let Some(active) = self.active {
            let correct = bit == self.predicted_bit(active);
            let confidence = &mut self.confidence[active.bucket];
            if correct {
                *confidence =
                    (*confidence + (SCALE - *confidence).div_ceil(CONFIDENCE_RATE)).min(SCALE - 1);
            } else {
                *confidence = (*confidence - confidence.div_ceil(CONFIDENCE_RATE)).max(HALF);
                self.active = None;
            }
        }

        self.partial_byte = (self.partial_byte << 1) | u8::from(bit);
        self.bits_seen += 1;
        if self.bits_seen == 8 {
            self.finish_byte();
        }
    }
}

impl MatchModel for HashMatchModel {
    fn match_len(&self) -> usize {
        self.active.map_or(0, |active| active.len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(byte_index: usize, bits_seen: u8, byte: u8) -> BitCtx {
        BitCtx {
            byte_index,
            bits_seen,
            prefix: (u16::from(byte) >> (8 - bits_seen)) as u8,
        }
    }

    fn observe(model: &mut HashMatchModel, bytes: &[u8]) {
        for &byte in bytes {
            for i in 0..8 {
                model.update(byte & (0x80 >> i) != 0);
            }
        }
    }

    fn assert_copy_byte(model: &mut HashMatchModel, byte_index: usize, byte: u8) {
        let len = model.match_len();
        assert!(len > 0);
        for i in 0..8 {
            let bit = byte & (0x80 >> i) != 0;
            let p1 = model.p1(&ctx(byte_index, i, byte));
            assert!((1..SCALE).contains(&p1));
            assert_ne!(p1, HALF);
            assert_eq!(p1 > HALF, bit);
            assert_eq!(model.match_len(), len);
            model.update(bit);
        }
        assert_eq!(model.match_len(), len + 1);
    }

    #[test]
    fn extends_overlapping_copies() {
        let mut model = HashMatchModel::new();
        observe(&mut model, b"ZZZZZ");
        assert_eq!(model.match_len(), 0);
        assert_eq!(model.p1(&ctx(5, 0, b'Z')), HALF);
        observe(&mut model, b"Z");
        assert_eq!(model.match_len(), DEFAULT_MIN_LEN);
        for i in 6..64 {
            assert_copy_byte(&mut model, i, b'Z');
        }
    }

    #[test]
    fn drops_the_match_mid_byte_and_refinds_it_at_the_boundary() {
        let mut model = HashMatchModel::with_config(2, 12);
        observe(&mut model, b"bqabxab");
        assert_eq!(model.match_len(), 2);

        // The copy predicts 'x', but 'q' differs on the fifth bit.
        for i in 0..8 {
            let p1 = model.p1(&ctx(7, i, b'q'));
            if i < 5 {
                assert_ne!(p1, HALF);
                assert_eq!(p1 > HALF, b'x' & (0x80 >> i) != 0);
            } else {
                assert_eq!(model.match_len(), 0);
                assert_eq!(p1, HALF);
            }
            model.update(b'q' & (0x80 >> i) != 0);
        }

        // The new 'bq' suffix points to 'a', not to the broken copy.
        assert_eq!(model.match_len(), 2);
        assert_copy_byte(&mut model, 8, b'a');
    }

    #[test]
    fn rejects_collisions_without_disabling_the_slot() {
        let mut model = HashMatchModel::with_config(2, 0);
        for (i, &byte) in b"abaxxx".iter().enumerate() {
            assert_eq!(model.match_len(), 0);
            assert_eq!(model.p1(&ctx(i, 0, byte)), HALF);
            observe(&mut model, &[byte]);
        }
        assert_eq!(model.match_len(), 2);
        assert_copy_byte(&mut model, 6, b'x');
    }

    #[test]
    fn confidence_adapts_per_length_bucket_with_bit_exact_probabilities() {
        let mut model = HashMatchModel::with_config(1, 8);
        observe(&mut model, &[0xff; 2]);
        for (i, expected) in [3840, 3848, 3856, 3864, 3872, 3879, 3886, 3893]
            .into_iter()
            .enumerate()
        {
            let ctx = ctx(2, i as u8, 0xff);
            assert_eq!(model.p1(&ctx), expected);
            assert_eq!(model.p1(&ctx), expected);
            model.update(true);
        }
        assert_eq!(model.match_len(), 2);
        assert_eq!(model.p1(&ctx(3, 0, 0)), INITIAL_CONFIDENCE);
        model.update(false);
        assert_eq!(model.match_len(), 0);
        assert_eq!(model.confidence[..2], [3900, 3720]);
    }

    #[test]
    fn reset_restarts_the_same_trace_even_mid_byte() {
        fn trace(model: &mut HashMatchModel, input: &[u8]) -> Vec<(usize, u16)> {
            let mut result = Vec::new();
            for (index, &byte) in input.iter().enumerate() {
                for i in 0..8 {
                    result.push((model.match_len(), model.p1(&ctx(index, i, byte))));
                    model.update(byte & (0x80 >> i) != 0);
                }
            }
            result
        }

        let mut model = HashMatchModel::with_config(8, 12);
        let input = b"abcdefghabcdefghabcdefghabcxefghabcdefgh";
        let expected = trace(&mut model, input);
        assert!(expected.iter().any(|&(len, _)| len > 8));
        model.update(true);
        model.reset();
        assert_eq!(trace(&mut model, input), expected);
    }
}

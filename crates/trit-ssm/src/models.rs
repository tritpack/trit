//! Baseline models: an adaptive order-1 byte predictor (the stand-in for the
//! SSM) and order-0 and hashed order-2 bit models.

use crate::counter::Counter;
use crate::{BitCtx, BitModel, BytePredictor, Dist256, ModelId};

/// Model id of the baseline predictor. Its weights hash is all zeros.
pub const BASELINE_MODEL_ID: ModelId = ModelId {
    id: 0,
    weights_hash: [0; 32],
};

/// Adaptive order-1 frequency model: one count table per previous byte.
pub struct Order1 {
    counts: Vec<u16>,
    totals: Vec<u32>,
    best: [u8; 256],
    seen: Option<Box<[SparseRow; 256]>>,
    prev: u8,
    dist: Box<Dist256>,
}

const SPARSE_LIMIT: usize = 24;

#[derive(Clone, Copy)]
struct SparseRow {
    bytes: [u8; SPARSE_LIMIT],
    len: usize,
}

impl SparseRow {
    const EMPTY: Self = Self {
        bytes: [0; SPARSE_LIMIT],
        len: 0,
    };
}

impl Order1 {
    const INCREMENT: u16 = 24;
    const TOTAL_LIMIT: u32 = 1 << 16;

    pub fn new() -> Self {
        Self {
            counts: vec![1; 256 * 256],
            totals: vec![256; 256],
            best: [0; 256],
            seen: None,
            prev: 0,
            dist: Box::new([256; 256]),
        }
    }

    /// tracks sparse successor sets to avoid scaling unseen counts individually.
    pub fn new_sparse() -> Self {
        Self {
            seen: Some(Box::new([SparseRow::EMPTY; 256])),
            ..Self::new()
        }
    }
}

impl Default for Order1 {
    fn default() -> Self {
        Self::new()
    }
}

impl BytePredictor for Order1 {
    fn reset(&mut self) {
        self.counts.fill(1);
        self.totals.fill(256);
        self.best.fill(0);
        if let Some(seen) = &mut self.seen {
            seen.fill(SparseRow::EMPTY);
        }
        self.prev = 0;
    }

    fn predict(&mut self) -> &Dist256 {
        let ctx = usize::from(self.prev);
        let counts: &[u16; 256] = self.counts[ctx * 256..ctx * 256 + 256].try_into().unwrap();
        let best = usize::from(self.best[ctx]);
        let total = self.totals[ctx];
        // Every byte gets 1, and the remaining 65280 are shared by count:
        // `f = 1 + c * SPARE / total`. With `m = ceil(2^34 * SPARE / total)`,
        // `(c * m) >> 34` overshoots `c * SPARE / total` by less than
        // `c / 2^34 <= 2^-18`, while a non-integer quotient is at least
        // `1 / total >= 2^-16` below the next integer, so the floor is exact.
        // `c * m < 2^16 * 2^42` fits in a u64 and the loop vectorizes.
        const SPARE: u64 = 65536 - 256;
        const SHIFT: u32 = 34;
        let total = u64::from(total);
        let m = (SPARE << SHIFT).div_ceil(total);
        if let Some(seen) = &self.seen
            && let Some(bytes) = seen[ctx].bytes.get(..seen[ctx].len)
        {
            let unseen = 1 + (m >> SHIFT) as u16;
            self.dist.fill(unseen);
            let mut sum = 256 * u32::from(unseen);
            for &byte in bytes {
                let sym = usize::from(byte);
                let c = counts[sym];
                let f = 1 + ((u64::from(c) * m) >> SHIFT) as u16;
                self.dist[sym] = f;
                sum += u32::from(f - unseen);
            }
            self.dist[best] += (65536 - sum) as u16;
            return &self.dist;
        }
        if crate::kernels::order1(counts, &mut self.dist, m, best) {
            return &self.dist;
        }
        for (slot, &c) in self.dist.iter_mut().zip(counts) {
            *slot = 1 + ((u64::from(c) * m) >> SHIFT) as u16;
        }
        let sum: u32 = self.dist.iter().map(|&f| u32::from(f)).sum();
        self.dist[best] += (65536 - sum) as u16;
        &self.dist
    }

    fn update(&mut self, byte: u8) {
        let ctx = usize::from(self.prev);
        let row = &mut self.counts[ctx * 256..ctx * 256 + 256];
        let count = &mut row[usize::from(byte)];
        if *count == 1
            && let Some(seen) = &mut self.seen
            && seen[ctx].len <= SPARSE_LIMIT
        {
            let seen = &mut seen[ctx];
            if seen.len < SPARSE_LIMIT {
                seen.bytes[seen.len] = byte;
            }
            seen.len += 1;
        }
        *count += Self::INCREMENT;
        let best = self.best[ctx];
        let best_count = row[usize::from(best)];
        let count = row[usize::from(byte)];
        if count > best_count || (count == best_count && byte < best) {
            self.best[ctx] = byte;
        }
        self.totals[ctx] += u32::from(Self::INCREMENT);
        if self.totals[ctx] > Self::TOTAL_LIMIT {
            let mut total = 0;
            for c in row.iter_mut() {
                *c = c.div_ceil(2);
                total += u32::from(*c);
            }
            self.totals[ctx] = total;
            // rescaling can introduce a tie with a lower byte.
            let best_count = row[usize::from(self.best[ctx])];
            self.best[ctx] = row.iter().position(|&c| c == best_count).unwrap() as u8;
            if let Some(seen) = &mut self.seen
                && let Some(bytes) = seen[ctx].bytes.get_mut(..seen[ctx].len)
            {
                let mut kept = 0;
                for i in 0..bytes.len() {
                    if row[usize::from(bytes[i])] > 1 {
                        bytes[kept] = bytes[i];
                        kept += 1;
                    }
                }
                seen[ctx].len = kept;
            }
        }
        self.prev = byte;
    }

    fn model_id(&self) -> ModelId {
        BASELINE_MODEL_ID
    }
}

/// Tracks the bits of the current byte behind a leading one, and the bytes
/// before it.
#[derive(Clone, Copy, Debug)]
struct History {
    partial: u32,
    last: u32,
}

impl History {
    const fn new() -> Self {
        Self {
            partial: 1,
            last: 0,
        }
    }

    /// Returns true when `bit` completed a byte.
    #[inline]
    fn push(&mut self, bit: bool) -> bool {
        self.partial = (self.partial << 1) | u32::from(bit);
        if self.partial < 256 {
            return false;
        }
        self.last = (self.last << 8) | (self.partial & 0xFF);
        self.partial = 1;
        true
    }

    #[inline]
    fn check(&self, ctx: &BitCtx) {
        debug_assert_eq!(
            (1u32 << ctx.bits_seen) | u32::from(ctx.prefix),
            self.partial,
            "BitCtx does not match the bits this model was updated with"
        );
    }
}

/// Order-0 bit model: one counter per node of the byte tree.
pub struct Order0 {
    counters: [Counter; 256],
    history: History,
}

impl Order0 {
    const LIMIT: u8 = 60;

    pub fn new() -> Self {
        Self {
            counters: [Counter::new(); 256],
            history: History::new(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }
}

impl Default for Order0 {
    fn default() -> Self {
        Self::new()
    }
}

impl BitModel for Order0 {
    #[inline]
    fn p1(&mut self, ctx: &BitCtx) -> u16 {
        self.history.check(ctx);
        self.counters[self.history.partial as usize].p1()
    }

    #[inline]
    fn update(&mut self, bit: bool) {
        self.counters[self.history.partial as usize].update(bit, Self::LIMIT);
        self.history.push(bit);
    }
}

/// Order-2 bit model: counters for (previous two bytes, tree node), hashed
/// into a table of `2^table_bits` entries.
pub struct Order2 {
    counters: Order2Counters,
    table_bits: u32,
    base: usize,
    history: History,
}

enum Order2Counters {
    Dense(Vec<Counter>),
    Zeroed(Vec<u32>),
    Lazy {
        slots: Vec<u16>,
        blocks: [Vec<[[u8; 3]; 32]>; 8],
    },
}

const UNALLOCATED_BLOCK: u16 = u16::MAX;

impl Order2 {
    pub const DEFAULT_TABLE_BITS: u32 = 22;
    const LIMIT: u8 = 30;

    /// `table_bits` must be in `16..=24`; 24 gives every context its own
    /// slot.
    pub fn new(table_bits: u32) -> Self {
        assert!((16..=24).contains(&table_bits), "table_bits out of range");
        Self {
            counters: Order2Counters::Dense(vec![Counter::new(); 1 << table_bits]),
            table_bits,
            base: 0,
            history: History::new(),
        }
    }

    /// uses the standard hash table, allocating blocks of counters on demand.
    pub fn new_lazy() -> Self {
        let table_bits = Self::DEFAULT_TABLE_BITS;
        Self {
            counters: Order2Counters::Lazy {
                slots: vec![UNALLOCATED_BLOCK; 1 << (table_bits - 5)],
                blocks: std::array::from_fn(|_| Vec::new()),
            },
            table_bits,
            base: 0,
            history: History::new(),
        }
    }

    /// uses a directly indexed table with zero representing a fresh counter.
    pub fn new_zeroed() -> Self {
        let table_bits = Self::DEFAULT_TABLE_BITS;
        Self {
            counters: Order2Counters::Zeroed(vec![0; 1 << table_bits]),
            table_bits,
            base: 0,
            history: History::new(),
        }
    }

    pub fn reset(&mut self) {
        match &mut self.counters {
            Order2Counters::Dense(counters) => counters.fill(Counter::new()),
            Order2Counters::Zeroed(counters) => counters.fill(0),
            Order2Counters::Lazy { slots, blocks } => {
                slots.fill(UNALLOCATED_BLOCK);
                for bank in blocks {
                    bank.clear();
                }
            }
        }
        self.history = History::new();
        self.base = self.slot_base();
    }

    fn slot_base(&self) -> usize {
        let ctx = self.history.last & 0xFFFF;
        let hash = if self.table_bits == 24 {
            ctx
        } else {
            ctx.wrapping_mul(0x9E37_79B1) >> (32 - (self.table_bits - 8))
        };
        (hash as usize) << 8
    }

    #[inline]
    fn node(&self) -> usize {
        self.history.partial as usize
    }
}

impl Default for Order2 {
    fn default() -> Self {
        Self::new(Self::DEFAULT_TABLE_BITS)
    }
}

impl BitModel for Order2 {
    #[inline]
    fn p1(&mut self, ctx: &BitCtx) -> u16 {
        self.history.check(ctx);
        let node = self.node();
        match &self.counters {
            Order2Counters::Dense(counters) => counters[self.base | node],
            Order2Counters::Zeroed(counters) => Counter::unpack_word(counters[self.base | node]),
            Order2Counters::Lazy { slots, blocks } => {
                let block = slots[(self.base | node) >> 5];
                if block == UNALLOCATED_BLOCK {
                    Counter::new()
                } else {
                    Counter::unpack(blocks[node >> 5][usize::from(block)][node & 31])
                }
            }
        }
        .p1()
    }

    #[inline]
    fn update(&mut self, bit: bool) {
        let node = self.node();
        match &mut self.counters {
            Order2Counters::Dense(counters) => counters[self.base | node].update(bit, Self::LIMIT),
            Order2Counters::Zeroed(counters) => {
                let slot = &mut counters[self.base | node];
                let mut counter = Counter::unpack_word(*slot);
                counter.update(bit, Self::LIMIT);
                *slot = counter.pack_word();
            }
            Order2Counters::Lazy { slots, blocks } => {
                let block = &mut slots[(self.base | node) >> 5];
                let bank = &mut blocks[node >> 5];
                if *block == UNALLOCATED_BLOCK {
                    *block = bank.len() as u16;
                    bank.push([Counter::new().pack(); 32]);
                }
                let slot = &mut bank[usize::from(*block)][node & 31];
                let mut counter = Counter::unpack(*slot);
                counter.update(bit, Self::LIMIT);
                *slot = counter.pack();
            }
        }
        if self.history.push(bit) {
            self.base = self.slot_base();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ByteToBit, is_valid_dist};

    fn code_byte(model: &mut impl BitModel, byte: u8, index: usize) -> u32 {
        // Returns the summed cost proxy: sum of (4096 - p_chosen).
        let mut miss = 0;
        for k in 0..8u8 {
            let ctx = BitCtx {
                byte_index: index,
                bits_seen: k,
                prefix: if k == 0 { 0 } else { byte >> (8 - k) },
            };
            let p = u32::from(model.p1(&ctx));
            let bit = byte >> (7 - k) & 1 == 1;
            miss += if bit { 4096 - p } else { p };
            model.update(bit);
        }
        miss
    }

    #[test]
    fn order1_distributions_are_valid() {
        let mut m = Order1::new();
        assert!(is_valid_dist(m.predict()));
        for i in 0..200_000u32 {
            let b = (i.wrapping_mul(2_654_435_761) >> 24) as u8 & 0x0F;
            m.update(b);
            if i % 997 == 0 {
                assert!(is_valid_dist(m.predict()));
            }
        }
        for _ in 0..100_000 {
            m.update(7);
        }
        let d = m.predict();
        assert!(is_valid_dist(d));
        assert!(d[7] > 60_000);
    }

    #[test]
    fn order1_matches_exact_division() {
        let mut m = Order1::new();
        for i in 0..300_000u32 {
            let b = (i.wrapping_mul(2_654_435_761) >> 27) as u8;
            m.update(if i % 7 == 0 { 0 } else { b });
            if i % 101 == 0 {
                let prev = usize::from(m.prev);
                let counts = &m.counts[prev * 256..prev * 256 + 256];
                let total = u64::from(m.totals[prev]);
                let mut expected = [0u16; 256];
                let mut best = 0;
                for (sym, &c) in counts.iter().enumerate() {
                    expected[sym] = (1 + u64::from(c) * 65280 / total) as u16;
                    if c > counts[best] {
                        best = sym;
                    }
                }
                let sum: u32 = expected.iter().map(|&f| u32::from(f)).sum();
                expected[best] += (65536 - sum) as u16;
                assert_eq!(m.predict(), &expected, "step {i}");
            }
        }
    }

    #[test]
    fn sparse_order1_matches_dense_through_rescaling_and_reset() {
        let mut dense = Order1::new();
        let mut sparse = Order1::new_sparse();
        for run in 0..2 {
            for i in 0..100_000u32 {
                let byte = if i % 3 == 0 {
                    (i.wrapping_mul(2_654_435_761) >> (28 - run * 3)) as u8
                } else {
                    42
                };
                assert_eq!(sparse.predict(), dense.predict());
                sparse.update(byte);
                dense.update(byte);
            }
            sparse.reset();
            dense.reset();
        }
    }

    #[test]
    fn order1_learns_successors() {
        let mut m = Order1::new();
        for _ in 0..100 {
            for &b in b"ab" {
                m.update(b);
            }
        }
        // After 'b' comes 'a'.
        let d = m.predict();
        assert!(d[b'a' as usize] > 40_000);
        m.reset();
        assert_eq!(m.predict(), &[256; 256]);
    }

    #[test]
    fn models_learn_a_repeating_pattern() {
        let data: Vec<u8> = b"the quick brown fox ".repeat(50);
        let mut o0 = Order0::new();
        let mut o2 = Order2::default();
        let mut o1 = ByteToBit::new(Order1::new());
        let tail = |m: &mut dyn FnMut(u8, usize) -> u32| {
            let mut late = 0;
            for (i, &b) in data.iter().enumerate() {
                let miss = m(b, i);
                if i >= data.len() - 100 {
                    late += miss;
                }
            }
            late / 100
        };
        let o0_miss = tail(&mut |b, i| code_byte(&mut o0, b, i));
        let o1_miss = tail(&mut |b, i| code_byte(&mut o1, b, i));
        let o2_miss = tail(&mut |b, i| code_byte(&mut o2, b, i));
        // Order-2 determines every byte of this text; order-1 nearly so.
        assert!(o2_miss < 300, "order2 {o2_miss}");
        assert!(o1_miss < o0_miss, "order1 {o1_miss} order0 {o0_miss}");
    }

    #[test]
    fn order2_reset_forgets() {
        let mut m = Order2::new(16);
        for i in 0..1000 {
            code_byte(&mut m, b'x', i);
        }
        m.reset();
        let fresh = code_byte(&mut m, b'x', 0);
        assert_eq!(fresh, code_byte(&mut Order2::new(16), b'x', 0));
    }

    #[test]
    fn lazy_order2_matches_dense_through_hash_collisions_and_reset() {
        let mut dense = Order2::default();
        let mut lazy = Order2::new_lazy();
        let mut zeroed = Order2::new_zeroed();
        let mut seed = 42u32;
        for run in 0..2 {
            for byte_index in 0..70_000 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let byte = if run == 0 {
                    seed as u8
                } else {
                    (seed & 15) as u8
                };
                let mut prefix = 0;
                for bits_seen in 0..8 {
                    let ctx = BitCtx {
                        byte_index,
                        bits_seen,
                        prefix,
                    };
                    let expected = dense.p1(&ctx);
                    assert_eq!(lazy.p1(&ctx), expected);
                    assert_eq!(zeroed.p1(&ctx), expected);
                    let bit = byte & (0x80 >> bits_seen) != 0;
                    dense.update(bit);
                    lazy.update(bit);
                    zeroed.update(bit);
                    prefix = (prefix << 1) | u8::from(bit);
                }
            }
            dense.reset();
            lazy.reset();
            zeroed.reset();
        }
    }
}

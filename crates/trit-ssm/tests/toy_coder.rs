//! Drives the baseline models and the mixer through a small binary
//! arithmetic coder (a stand-in for rANS) and checks exact round trips.

use trit_ssm::{
    BitCtx, BitModel, ByteToBit, DEFAULT_LEARNING_RATE, MIXER_CONTEXTS, Mixer, Order0, Order1,
    Order2, mixer_context,
};

/// Baseline stack: order-0, order-1 (through the byte adapter) and order-2,
/// plus a bias input, mixed per bit position.
struct Stack {
    order0: Order0,
    order1: ByteToBit<Order1>,
    order2: Order2,
    mixer: Mixer<4>,
}

impl Stack {
    fn new() -> Self {
        Self {
            order0: Order0::new(),
            order1: ByteToBit::new(Order1::new()),
            order2: Order2::new(18),
            mixer: Mixer::new(MIXER_CONTEXTS, DEFAULT_LEARNING_RATE),
        }
    }

    fn p1(&mut self, ctx: &BitCtx) -> u16 {
        self.mixer.set_context(mixer_context(ctx.bits_seen, 0));
        self.mixer.add_prob(self.order0.p1(ctx));
        self.mixer.add_prob(self.order1.p1(ctx));
        self.mixer.add_prob(self.order2.p1(ctx));
        self.mixer.add(256);
        self.mixer.mix()
    }

    fn update(&mut self, bit: bool) {
        self.order0.update(bit);
        self.order1.update(bit);
        self.order2.update(bit);
        self.mixer.update(bit);
    }
}

fn ctx(index: usize, bits_seen: u8, partial: u32) -> BitCtx {
    BitCtx {
        byte_index: index,
        bits_seen,
        prefix: (partial & 0xFF) as u8,
    }
}

/// Carry-less binary arithmetic coder from lpaq1.
fn compress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let (mut x1, mut x2) = (0u32, u32::MAX);
    let mut stack = Stack::new();
    for (i, &byte) in data.iter().enumerate() {
        let mut partial = 0u32;
        for k in 0..8u8 {
            let p = u32::from(stack.p1(&ctx(i, k, partial)));
            let bit = byte >> (7 - k) & 1 == 1;
            let mid = x1 + ((x2 - x1) >> 12) * p;
            if bit {
                x2 = mid;
            } else {
                x1 = mid + 1;
            }
            stack.update(bit);
            partial = (partial << 1) | u32::from(bit);
            while (x1 ^ x2) & 0xFF00_0000 == 0 {
                out.push((x2 >> 24) as u8);
                x1 <<= 8;
                x2 = (x2 << 8) | 0xFF;
            }
        }
    }
    out.extend_from_slice(&x1.to_be_bytes());
    out
}

fn decompress(comp: &[u8], len: usize) -> Vec<u8> {
    let mut input = comp.iter().copied().chain(std::iter::repeat(0));
    let mut next = || input.next().unwrap();
    let (mut x1, mut x2) = (0u32, u32::MAX);
    let mut x = (0..4).fold(0u32, |acc, _| (acc << 8) | u32::from(next()));
    let mut stack = Stack::new();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let mut partial = 0u32;
        for k in 0..8u8 {
            let p = u32::from(stack.p1(&ctx(i, k, partial)));
            let mid = x1 + ((x2 - x1) >> 12) * p;
            let bit = x <= mid;
            if bit {
                x2 = mid;
            } else {
                x1 = mid + 1;
            }
            stack.update(bit);
            partial = (partial << 1) | u32::from(bit);
            while (x1 ^ x2) & 0xFF00_0000 == 0 {
                x1 <<= 8;
                x2 = (x2 << 8) | 0xFF;
                x = (x << 8) | u32::from(next());
            }
        }
        out.push(partial as u8);
    }
    out
}

fn random(len: usize, mut seed: u64) -> Vec<u8> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u8
        })
        .collect()
}

fn text(len: usize) -> Vec<u8> {
    const WORDS: [&str; 16] = [
        "the",
        "model",
        "predicts",
        "each",
        "bit",
        "of",
        "a",
        "byte",
        "and",
        "mixer",
        "learns",
        "which",
        "inputs",
        "to",
        "trust",
        "compression",
    ];
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut out = Vec::new();
    while out.len() < len {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        out.extend_from_slice(WORDS[(seed >> 60) as usize].as_bytes());
        out.push(if seed & 0xF == 0 { b'\n' } else { b' ' });
    }
    out.truncate(len);
    out
}

fn fnv1a(data: &[u8]) -> u64 {
    data.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

fn round_trip(data: &[u8]) -> Vec<u8> {
    let comp = compress(data);
    assert_eq!(decompress(&comp, data.len()), data);
    comp
}

#[test]
fn round_trips_edge_cases() {
    round_trip(&[]);
    round_trip(&[0]);
    round_trip(&[255]);
    round_trip(&[0; 10_000]);
    round_trip(&[255; 10_000]);
    let all: Vec<u8> = (0..=255).cycle().take(5000).collect();
    round_trip(&all);
}

#[test]
fn random_data_barely_expands() {
    let data = random(1 << 16, 1);
    let comp = round_trip(&data);
    assert!(comp.len() < data.len() + data.len() / 100, "{}", comp.len());
}

#[test]
fn repetitive_data_shrinks_a_lot() {
    let data = b"0123456789abcdef".repeat(3000);
    let comp = round_trip(&data);
    assert!(comp.len() * 50 < data.len(), "{}", comp.len());
}

#[test]
fn text_shrinks() {
    let data = text(1 << 16);
    let comp = round_trip(&data);
    // 16 equiprobable words need about 4 bits per word, about 1 bit per byte.
    assert!(comp.len() * 4 < data.len(), "{}", comp.len());
}

/// Golden hashes of the coder output: any change to model arithmetic shows
/// up here, on every CI platform.
#[test]
fn output_is_deterministic() {
    let cases = [
        ("random", fnv1a(&compress(&random(4096, 42)))),
        ("repeat", fnv1a(&compress(&b"trit ".repeat(1000)))),
        ("text", fnv1a(&compress(&text(1 << 14)))),
    ];
    for (name, hash) in cases {
        println!("{name}: {hash:#018x}");
    }
    let expected = [
        ("random", 0x4717_f264_7b94_79e1),
        ("repeat", 0x7472_a4c9_df10_b920),
        ("text", 0x1730_a080_aac5_9b92),
    ];
    assert_eq!(cases, expected);
}

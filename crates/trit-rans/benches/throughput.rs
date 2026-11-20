use std::{hint::black_box, time::Instant};
use trit_rans::{RansDecoder, RansEncoder};

fn main() {
    let quick = std::env::args().any(|arg| arg == "--quick");
    let rounds = if quick { 5 } else { 100 };
    let mut seed = 0x12345678u32;
    let input: Vec<_> = (0..262144)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (1 + (seed % 4095) as u16, seed & 0x8000 != 0)
        })
        .collect();
    let encode = || {
        let mut encoder = RansEncoder::new();
        for &(p, bit) in input.iter().rev() {
            encoder.encode_bit(p, bit).unwrap();
        }
        encoder.finish()
    };
    let start = Instant::now();
    for _ in 0..rounds {
        black_box(encode());
    }
    let mb = (rounds * input.len()) as f64 / 8.0 / 1_000_000.0;
    println!(
        "encode: {:.2} MB/s (input bits/8, decimal MB)",
        mb / start.elapsed().as_secs_f64()
    );
    let bytes = encode();
    let start = Instant::now();
    for _ in 0..rounds {
        let mut decoder = RansDecoder::new(black_box(&bytes)).unwrap();
        for &(p, _) in &input {
            black_box(decoder.decode_bit(p).unwrap());
        }
        decoder.finish().unwrap();
    }
    println!(
        "decode: {:.2} MB/s (input bits/8, decimal MB)",
        mb / start.elapsed().as_secs_f64()
    );
}

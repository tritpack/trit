pub fn seeded_bytes(len: usize) -> Vec<u8> {
    let mut seed = 0x6a09_e667u32;
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect()
}

pub fn samples() -> [(&'static str, Vec<u8>); 6] {
    [
        ("empty", vec![]),
        ("one-byte", vec![0xff]),
        ("random", seeded_bytes(1 << 20)),
        ("zero", vec![0; 1 << 20]),
        ("repeat", b"abcd".repeat(1 << 16)),
        (
            "text",
            "trit: bit-exact round trips. Καλημέρα!\n"
                .repeat(128)
                .into_bytes(),
        ),
    ]
}

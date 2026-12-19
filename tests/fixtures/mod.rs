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

#[allow(dead_code)]
pub fn fast_ssm_records() -> String {
    use std::fmt::Write;

    let mut text = String::new();
    for i in 0..512 {
        writeln!(
            text,
            "record {i:04} points to sector {:04}, offset {:04}; the record is {}.",
            i * 313 % 1024,
            i * 733 % 2048,
            ["new", "ready", "old", "pending"][i % 4],
        )
        .unwrap();
    }
    text
}

#[allow(dead_code)]
pub fn batched_ssm_records() -> Vec<u8> {
    let mut seed = 42u32;
    let mut raw = Vec::new();
    while raw.len() < 1 << 15 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        raw.extend(seed.to_le_bytes());
        raw.extend([0; 5]);
    }
    raw.truncate(1 << 15);
    raw
}

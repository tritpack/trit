use std::io::{self, Read};

use proptest::prelude::*;
use sha2::{Digest, Sha256};
use trit_core::{DEFAULT_CHUNK_LOG2, compress, compress_with_chunk_log2, decompress};

#[path = "../../../tests/fixtures/mod.rs"]
mod fixtures;

fn assert_round_trip(raw: &[u8], archive: &[u8], sample: &str) {
    let mut restored = Vec::new();
    decompress(archive, &mut restored).unwrap();
    assert_eq!(restored, raw, "{sample}");
}

#[test]
fn fixtures_round_trip_and_match_v1_golden_hashes() {
    // SHA-256 of each archive, including header, framing, and trailer.
    let golden = [
        (
            "empty",
            "b18f4a6f0045833ad3acbef897d9906c9b21b1d6be1faa1ce36b92eb3a6ad6c0",
        ),
        (
            "one-byte",
            "e5617e326bbaae1b6520a1fbac3b835ae617aa377b7a0ef85a6977e29ab6b8af",
        ),
        (
            "random",
            "82e658f28e12881074d530c78abef941172c258f1bf520867fd0063995466a89",
        ),
        (
            "zero",
            "5831b2ec9d90584dc914921011fbb3cbb5ccbe3266f864f9bebcc7262b0e3b68",
        ),
        (
            "repeat",
            "6057e4e2e277fa364e66a3bcd777ca242edd67705a85b3821be8f9bb5a096d72",
        ),
        (
            "text",
            "4b0640783379624baeaf35b950ff4d0290cd1333ce21db99750ef9689d4fa176",
        ),
    ];

    for ((name, raw), (golden_name, expected)) in fixtures::samples().into_iter().zip(golden) {
        assert_eq!(name, golden_name);
        let mut archive = Vec::new();
        compress(raw.as_slice(), &mut archive).unwrap();
        assert_round_trip(&raw, &archive, name);
        assert_eq!(
            format!("{:x}", Sha256::digest(&archive)),
            expected,
            "{name}"
        );
    }
}

#[test]
fn framing_at_default_chunk_boundaries() {
    let size = 1 << DEFAULT_CHUNK_LOG2;
    for len in [size - 1, size, size + 1, 3 * size] {
        let raw = fixtures::seeded_bytes(len);
        let mut archive = Vec::new();
        compress(raw.as_slice(), &mut archive).unwrap();
        assert_eq!(archive.len(), 46 + len + len.div_ceil(size) * 13 + 41);
        assert_round_trip(&raw, &archive, "chunk boundary");
    }
}

#[test]
fn short_reads_do_not_change_chunk_boundaries() {
    struct ShortReads<'a>(&'a [u8]);
    impl Read for ShortReads<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let limit = buf.len().min(3);
            self.0.read(&mut buf[..limit])
        }
    }

    let bytes = fixtures::seeded_bytes(256);
    let mut a = Vec::new();
    let mut b = Vec::new();
    compress_with_chunk_log2(bytes.as_slice(), &mut a, 5).unwrap();
    compress_with_chunk_log2(ShortReads(&bytes), &mut b, 5).unwrap();
    assert_eq!(a, b);
}

proptest! {
    #[test]
    fn round_trips_arbitrary_bytes_and_chunk_sizes(
        raw in prop::collection::vec(any::<u8>(), 0..8192),
        chunk_log2 in 0..=14u8,
    ) {
        let mut archive = Vec::new();
        compress_with_chunk_log2(raw.as_slice(), &mut archive, chunk_log2).unwrap();
        let mut output = Vec::new();
        decompress(archive.as_slice(), &mut output).unwrap();
        prop_assert_eq!(output, raw);
    }
}

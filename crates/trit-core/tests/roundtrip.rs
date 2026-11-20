use std::io::{self, Read};

use proptest::prelude::*;
use sha2::{Digest, Sha256};
use trit_core::{
    compress, compress_with_chunk_log2, compress_with_threads, decompress, decompress_with_threads,
};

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
            "10b57b0b10ab4504fad9655307aa8b4fb9e630a3ca64bb6130d41359d671d227",
        ),
        (
            "one-byte",
            "acf4bf0a48b01b33d4cde221d88a7764371492645b2f08ccd2ebac4e6d7295a0",
        ),
        (
            "random",
            "7cf8e3886bc71bdd669338961999d3402ad459b31bbeadacc6d32f0ce33439ee",
        ),
        (
            "zero",
            "98c1ad93d5ad267b099e7477a31dab96378ab2e318b4b7cc16fee779e98147cb",
        ),
        (
            "repeat",
            "942c7b38b9e1abf0126e5bcb0ea8cefeaeeb9be9444cf53270a09ea03c2ef440",
        ),
        (
            "text",
            "8d14aed46f3f486eb76fb202cc81e7c8f61da77d61f568fb575fd51d227ea67c",
        ),
    ];

    for ((name, raw), (golden_name, expected)) in fixtures::samples().into_iter().zip(golden) {
        assert_eq!(name, golden_name);
        let mut archive = Vec::new();
        compress(raw.as_slice(), &mut archive).unwrap();
        assert_round_trip(&raw, &archive, name);
        let stored_size = 87 + raw.len() + usize::from(!raw.is_empty()) * 13;
        if matches!(name, "text" | "repeat" | "zero") {
            assert!(archive.len() < stored_size, "{name}");
            assert_eq!(archive[50], 1);
        } else {
            assert_eq!(archive.len(), stored_size, "{name}");
        }
        assert_eq!(
            format!("{:x}", Sha256::digest(&archive)),
            expected,
            "{name}"
        );
    }
}

#[test]
fn framing_at_small_chunk_boundaries() {
    let size = 1 << 10;
    for len in [size - 1, size, size + 1, 3 * size] {
        let raw = vec![0; len];
        let mut archive = Vec::new();
        compress_with_chunk_log2(raw.as_slice(), &mut archive, 10).unwrap();
        assert!(archive.len() < 46 + len + len.div_ceil(size) * 13 + 41);
        assert_round_trip(&raw, &archive, "chunk boundary");
    }
}

#[test]
fn decodes_v1_0_stored_archive() {
    let raw = b"legacy stored data";
    let mut archive = vec![0; 42];
    archive[..6].copy_from_slice(b"TRIT\x01\x00");
    archive[8] = 10;
    archive.extend_from_slice(&crc32c::crc32c(&archive).to_be_bytes());
    archive.extend_from_slice(&(raw.len() as u32).to_be_bytes());
    archive.push(0);
    archive.extend_from_slice(&(raw.len() as u32).to_be_bytes());
    archive.extend_from_slice(&crc32c::crc32c(raw).to_be_bytes());
    archive.extend_from_slice(raw);
    archive.push(0xff);
    archive.extend_from_slice(&(raw.len() as u64).to_be_bytes());
    archive.extend_from_slice(&Sha256::digest(raw));
    assert_round_trip(raw, &archive, "v1.0");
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

#[test]
fn every_thread_count_writes_the_same_archive() {
    let mut raw = fixtures::seeded_bytes(5000);
    raw.extend(
        "trit: bit-exact round trips. Καλημέρα!\n"
            .repeat(200)
            .bytes(),
    );
    raw.extend(b"abcd".repeat(3000));
    for chunk_log2 in [9, 12, 22] {
        let mut expected = Vec::new();
        compress_with_chunk_log2(raw.as_slice(), &mut expected, chunk_log2).unwrap();
        for threads in [0, 2, 3, 8] {
            let mut archive = Vec::new();
            compress_with_threads(raw.as_slice(), &mut archive, chunk_log2, threads).unwrap();
            assert_eq!(
                archive, expected,
                "chunk_log2 {chunk_log2}, {threads} threads"
            );
            let mut output = Vec::new();
            decompress_with_threads(archive.as_slice(), &mut output, threads).unwrap();
            assert_eq!(output, raw, "chunk_log2 {chunk_log2}, {threads} threads");
        }
    }
}

#[test]
fn threaded_fixtures_match_golden_archives() {
    for (name, raw) in fixtures::samples() {
        let mut sequential = Vec::new();
        compress(raw.as_slice(), &mut sequential).unwrap();
        let mut threaded = Vec::new();
        compress_with_threads(raw.as_slice(), &mut threaded, 22, 4).unwrap();
        assert_eq!(threaded, sequential, "{name}");
    }
}

proptest! {
    #[test]
    fn round_trips_arbitrary_bytes_and_chunk_sizes(
        raw in prop::collection::vec(any::<u8>(), 0..2048),
        chunk_log2 in 4..=10u8,
    ) {
        let mut archive = Vec::new();
        compress_with_chunk_log2(raw.as_slice(), &mut archive, chunk_log2).unwrap();
        let mut output = Vec::new();
        decompress(archive.as_slice(), &mut output).unwrap();
        prop_assert_eq!(output, raw);
    }
}

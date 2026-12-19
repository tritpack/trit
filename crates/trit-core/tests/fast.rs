use std::io;

use crc32c::crc32c;
use proptest::prelude::*;
use sha2::{Digest, Sha256};
use trit_core::{
    DEFAULT_FAST_CHUNK_LOG2, MAX_CHUNK_LOG2, compress_fast, compress_fast_with_threads, decompress,
    decompress_with_threads,
};
use trit_rans::byte_rans::encode_bytes;

#[path = "../../../tests/fixtures/mod.rs"]
mod fixtures;

const HEADER: usize = 46;
const FRAME: usize = 13;
const PAYLOAD: usize = HEADER + FRAME;

fn encode(raw: &[u8], chunk_log2: u8, threads: usize) -> Vec<u8> {
    let mut archive = Vec::new();
    compress_fast_with_threads(raw, &mut archive, chunk_log2, threads).unwrap();
    archive
}

fn round_trip(raw: &[u8], archive: &[u8], threads: usize) {
    let mut decoded = Vec::new();
    decompress_with_threads(archive, &mut decoded, threads).unwrap();
    assert_eq!(decoded, raw);
}

#[test]
fn fixtures_round_trip_and_choose_expected_modes() {
    for (name, raw) in fixtures::samples() {
        let mut archive = Vec::new();
        compress_fast(raw.as_slice(), &mut archive).unwrap();
        assert_eq!(
            &archive[..10],
            &[
                b'T',
                b'R',
                b'I',
                b'T',
                1,
                3,
                0,
                2,
                DEFAULT_FAST_CHUNK_LOG2,
                0
            ]
        );
        assert_eq!(&archive[10..42], &[0; 32]);
        match name {
            "empty" => assert_eq!(archive[HEADER], 0xff),
            "one-byte" | "random" => assert_eq!(archive[HEADER + 4], 0, "{name}"),
            _ => assert_eq!(archive[HEADER + 4], 3, "{name}"),
        }
        round_trip(&raw, &archive, 1);
    }
}

#[test]
fn decodes_v1_3_archive_from_previous_encoder() {
    let raw = fixtures::fast_ssm_records();
    let archive = include_bytes!("v13-records.trit");
    assert_eq!(archive[HEADER + 4], 3);
    round_trip(&raw.as_bytes()[..1024], archive, 1);
}

#[test]
fn v1_3_encoder_matches_golden_hash() {
    let raw = fixtures::fast_ssm_records();
    let archive = encode(&raw.as_bytes()[..1024], DEFAULT_FAST_CHUNK_LOG2, 1);
    assert_eq!(
        format!("{:x}", Sha256::digest(&archive)),
        "d11a24125bf89f944a7cc30419d82f95e55e408169ed2ba092fe562325c10235"
    );
}

#[test]
fn thread_counts_write_identical_archives_at_multiple_chunk_sizes() {
    let mut raw = fixtures::seeded_bytes(16_000);
    raw.extend(b"literals, matches, and chunk boundaries.".repeat(4_000));
    raw.extend(fixtures::seeded_bytes(700));
    for chunk_log2 in [9, 12, 15] {
        let expected = encode(&raw, chunk_log2, 1);
        for threads in [0, 1, 2, 4, 8] {
            let archive = encode(&raw, chunk_log2, threads);
            assert_eq!(
                archive, expected,
                "chunk_log2 {chunk_log2}, {threads} threads"
            );
            round_trip(&raw, &archive, threads);
        }
    }
}

fn mode_three_archive(raw: &[u8], payload: &[u8]) -> Vec<u8> {
    assert!(payload.len() < raw.len());
    let mut archive = encode(&[], 10, 1);
    archive.truncate(HEADER);
    archive.extend_from_slice(&(raw.len() as u32).to_be_bytes());
    archive.push(3);
    archive.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    archive.extend_from_slice(&crc32c(raw).to_be_bytes());
    archive.extend_from_slice(payload);
    archive.push(0xff);
    archive.extend_from_slice(&(raw.len() as u64).to_be_bytes());
    archive.extend_from_slice(&Sha256::digest(raw));
    archive
}

fn one_sequence(literals: &[u8], ll: u8, ml: u8, of: u8, extra: &[u8]) -> Vec<u8> {
    let streams = [
        encode_bytes(literals),
        encode_bytes(&[ll]),
        encode_bytes(&[ml]),
        encode_bytes(&[of]),
    ];
    let mut payload = Vec::new();
    for value in [1, literals.len()]
        .into_iter()
        .chain(streams.iter().map(Vec::len))
        .chain([extra.len()])
    {
        payload.extend_from_slice(&(value as u32).to_be_bytes());
    }
    for stream in streams {
        payload.extend_from_slice(&stream);
    }
    payload.extend_from_slice(extra);
    payload
}

#[test]
fn overlap_repeats_the_exact_history_at_offsets_one_two_and_three() {
    for (prefix, of, extra) in [(&b"a"[..], 0, 8), (b"ab", 1, 8), (b"abc", 1, 72)] {
        // Match length is 76: v=72, code=27+6, six low bits encode 8.
        let mut raw: Vec<_> = prefix
            .iter()
            .copied()
            .cycle()
            .take(prefix.len() + 76)
            .collect();
        raw.push(b'!');
        let mut literals = prefix.to_vec();
        literals.push(b'!');
        let payload = one_sequence(&literals, prefix.len() as u8, 33, of, &[extra]);
        round_trip(&raw, &mode_three_archive(&raw, &payload), 1);

        let archive = encode(&raw, 10, 1);
        assert_eq!(archive[HEADER + 4], 3);
        round_trip(&raw, &archive, 1);
    }
}

#[test]
fn nonoverlapping_match_with_long_literal_prefix_and_trailing_literals() {
    let mut literals: Vec<_> = (0..17).collect();
    literals.extend([b'x'; 100]);
    let mut raw = literals.clone();
    raw.splice(17..17, 1..5);
    let payload = one_sequence(&literals, 16, 0, 4, &[1]);
    round_trip(&raw, &mode_three_archive(&raw, &payload), 1);
}

fn assert_invalid(archive: &[u8], reason: &str) {
    let error = decompress(archive, io::sink()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(
        error.to_string().contains(reason),
        "{error} (expected {reason})"
    );
}

fn fix_header_crc(archive: &mut [u8]) {
    let crc = crc32c(&archive[..42]).to_be_bytes();
    archive[42..HEADER].copy_from_slice(&crc);
}

#[test]
fn validates_version_1_3_header_and_rejects_mode_three_in_legacy_versions() {
    let archive = encode(&[0; 128], 10, 1);
    assert_eq!(archive[HEADER + 4], 3);
    for (index, value, reason) in [
        (5, 5, "version"),
        (7, 0, "version"),
        (7, 3, "version"),
        (8, MAX_CHUNK_LOG2 + 1, "chunk_log2"),
        (9, 1, "model ID"),
        (10, 1, "weights hash"),
    ] {
        let mut corrupt = archive.clone();
        corrupt[index] = value;
        fix_header_crc(&mut corrupt);
        assert_invalid(&corrupt, reason);
    }
    let mut corrupt = archive.clone();
    corrupt[42] ^= 1;
    assert_invalid(&corrupt, "header CRC32C");

    for minor in 0..=2 {
        let mut legacy = archive.clone();
        legacy[5] = minor;
        legacy[7] = u8::from(minor == 2);
        legacy[9] = u8::from(minor == 2);
        fix_header_crc(&mut legacy);
        assert_invalid(&legacy[..PAYLOAD], "chunk mode");
    }
    let mut wrong_mode = archive;
    wrong_mode[HEADER + 4] = 4;
    assert_invalid(&wrong_mode[..PAYLOAD], "chunk mode");
}

#[test]
fn rejects_truncated_archives_and_invalid_mode_three_streams() {
    let mut raw = [b'a'; 78];
    raw[77] = b'!';
    let mut payload = one_sequence(b"a!", 1, 33, 0, &[8]);
    let archive = mode_three_archive(&raw, &payload);
    for end in 0..archive.len() {
        let error = decompress(&archive[..end], io::sink()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof, "prefix {end}");
    }
    for (index, value, reason) in [
        (0, 255, "sequence or literal count"),
        (11, 255, "stream lengths"),
        (28, 255, "entropy stream"),
    ] {
        let mut corrupt = archive.clone();
        corrupt[PAYLOAD + index] = value;
        assert_invalid(&corrupt, reason);
    }
    assert_invalid(&mode_three_archive(&raw, &payload[..27]), "chunk header");
    payload.push(0);
    assert_invalid(&mode_three_archive(&raw, &payload), "stream lengths");
    for (ll, ml, of, extra, reason) in [
        (3, 33, 0, &[8][..], "literal length"),
        (1, 33, 1, &[8], "match offset"),
        (1, 33, 0, &[], "truncated fast chunk extra bits"),
        (1, 33, 0, &[0x88], "unused fast chunk extra bits"),
        (1, 33, 0, &[8, 0], "unused fast chunk extra bits"),
        (1, 33, 0, &[8, 0, 0, 0], "unused fast chunk extra bits"),
        (1, 34, 0, &[8], "match length"),
        (1, 32, 0, &[8], "trailing literals"),
        (1, 33, 255, &[8], "sequence code"),
    ] {
        let payload = one_sequence(b"a!", ll, ml, of, extra);
        assert_invalid(&mode_three_archive(&raw, &payload), reason);
    }
}

proptest! {
    #[test]
    fn arbitrary_bytes_and_chunk_sizes_round_trip(
        raw in prop::collection::vec(any::<u8>(), 0..4096),
        chunk_log2 in 4..=12u8,
    ) {
        let archive = encode(&raw, chunk_log2, 1);
        let mut decoded = Vec::new();
        decompress(archive.as_slice(), &mut decoded).unwrap();
        prop_assert_eq!(decoded, raw);
    }
}

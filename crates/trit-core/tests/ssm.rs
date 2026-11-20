use std::io::{self, ErrorKind};

use crc32c::crc32c;
use sha2::{Digest, Sha256};
use trit_core::{
    DEFAULT_CHUNK_LOG2, SsmWeights, compress_with_threads, compress_with_weights, decompress,
    decompress_with_weights,
};

#[path = "../../../tests/fixtures/mod.rs"]
mod fixtures;

const TINY: &[u8] = include_bytes!("../../trit-ssm/tests/data/tiny.tssm");
const SMOKE: &[u8] = include_bytes!("../../trit-bench/data/cpu-smoke.tssm");
const HEADER_LEN: usize = 46;

fn encode(raw: &[u8], chunk_log2: u8, threads: usize, weights: &SsmWeights) -> Vec<u8> {
    let mut archive = Vec::new();
    compress_with_weights(raw, &mut archive, chunk_log2, threads, weights).unwrap();
    archive
}

fn assert_header(archive: &[u8], version: u8, weights: Option<&SsmWeights>) {
    assert_eq!(&archive[..6], &[b'T', b'R', b'I', b'T', 1, version]);
    let ssm = u8::from(weights.is_some());
    assert_eq!(&archive[6..8], &[0, ssm]);
    assert_eq!(archive[9], ssm);
    assert_eq!(
        &archive[10..42],
        &weights.map_or([0; 32], SsmWeights::weights_hash)
    );
    assert_eq!(&archive[42..46], &crc32c(&archive[..42]).to_be_bytes());
}

fn modes(mut frames: &[u8]) -> Vec<u8> {
    let mut modes = Vec::new();
    while frames[0] != 0xff {
        modes.push(frames[4]);
        let len = u32::from_be_bytes(frames[5..9].try_into().unwrap()) as usize;
        frames = &frames[13 + len..];
    }
    modes
}

#[test]
fn seeded_weights_match_golden_mode_2_archives() {
    let weights = SsmWeights::parse(TINY).unwrap();
    let [(_, empty), _, (_, random), _, (_, repeat), (_, text)] = fixtures::samples();
    for (name, raw, mode, hash) in [
        (
            "empty",
            empty,
            None,
            "10b57b0b10ab4504fad9655307aa8b4fb9e630a3ca64bb6130d41359d671d227",
        ),
        (
            "random",
            random[..256].to_vec(),
            Some(0),
            "afdaa887f210da63580bc6866511d984203553c23a48d085cc18ccc1babbe2c0",
        ),
        (
            "repeat",
            repeat[..512].to_vec(),
            Some(2),
            "acce160ee7f39024b77ed8315a99f6ebfbbd01bda7cd4e60788ca6af8ac9d821",
        ),
        (
            "text",
            text[..text.len() / 8].to_vec(),
            Some(2),
            "9d09a43e6285f22c05a2619b7435b8026e51c0f681bc28c6fc57feef1e237f90",
        ),
    ] {
        let archive = encode(&raw, DEFAULT_CHUNK_LOG2, 1, &weights);
        let uses_ssm = mode == Some(2);
        assert_header(
            &archive,
            if uses_ssm { 2 } else { 1 },
            uses_ssm.then_some(&weights),
        );
        assert_eq!(modes(&archive[HEADER_LEN..]), mode.as_slice(), "{name}");
        assert_eq!(format!("{:x}", Sha256::digest(&archive)), hash, "{name}");
        for threads in [0, 1, 2, 3, 8] {
            assert_eq!(
                archive,
                encode(&raw, DEFAULT_CHUNK_LOG2, threads, &weights),
                "{name}"
            );
            let mut output = Vec::new();
            decompress_with_weights(archive.as_slice(), &mut output, threads, Some(&weights))
                .unwrap();
            assert_eq!(output, raw, "{name}");
        }
        if !uses_ssm {
            let mut baseline = Vec::new();
            compress_with_threads(raw.as_slice(), &mut baseline, DEFAULT_CHUNK_LOG2, 1).unwrap();
            assert_eq!(archive, baseline, "{name}");
            let mut output = Vec::new();
            decompress(archive.as_slice(), &mut output).unwrap();
            assert_eq!(output, raw, "{name}");
        }
    }
}

#[test]
fn stored_prefix_and_ssm_frames_are_thread_count_independent() {
    let weights = SsmWeights::parse(TINY).unwrap();
    let mut raw = fixtures::seeded_bytes(512);
    raw.extend(b"abcd".repeat(256));
    raw.extend(
        "trit: bit-exact round trips. Καλημέρα!\n"
            .repeat(20)
            .bytes(),
    );
    raw.extend(fixtures::seeded_bytes(256));
    let archive = encode(&raw, 8, 1, &weights);
    let modes = modes(&archive[HEADER_LEN..]);
    assert_eq!(&modes[..2], &[0, 0]);
    assert_eq!(&modes[2..6], &[2; 4]);
    assert_eq!(modes.last(), Some(&0));
    for threads in [0, 1, 2, 3, 8] {
        assert_eq!(archive, encode(&raw, 8, threads, &weights), "{threads}");
        let mut output = Vec::new();
        decompress_with_weights(archive.as_slice(), &mut output, threads, Some(&weights)).unwrap();
        assert_eq!(output, raw, "{threads}");
    }
}

#[test]
fn mode_2_requires_matching_weights_flag_and_model() {
    let weights = SsmWeights::parse(TINY).unwrap();
    let wrong = SsmWeights::parse(SMOKE).unwrap();
    let archive = encode(&b"abcd".repeat(128), 9, 1, &weights);
    let hash = format!("{:x}", Sha256::digest(TINY));
    let assert_error = |archive: &[u8], weights, reason: &str| {
        let error = decompress_with_weights(archive, io::sink(), 2, weights).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert!(error.to_string().contains(reason), "{error}");
        assert!(error.to_string().contains(&hash), "{error}");
    };
    assert_error(&archive, None, "missing or mismatched SSM weights");
    assert_error(&archive, Some(&wrong), "missing or mismatched SSM weights");
    for (offset, value, reason) in [
        (6, 1, "flags"),
        (7, 0, "flags"),
        (7, 3, "flags"),
        (9, 0, "model ID"),
        (9, 2, "model ID"),
    ] {
        let mut corrupt = archive.clone();
        corrupt[offset] = value;
        let crc = crc32c(&corrupt[..42]);
        corrupt[42..46].copy_from_slice(&crc.to_be_bytes());
        assert_error(&corrupt, Some(&weights), reason);
    }
}

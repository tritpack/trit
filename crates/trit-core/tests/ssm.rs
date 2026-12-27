use std::io::{self, ErrorKind};

use crc32c::crc32c;
use sha2::{Digest, Sha256};
use trit_core::{
    DEFAULT_CHUNK_LOG2, SsmWeights, compress_best, compress_with_threads, compress_with_weights,
    decompress, decompress_with_bundled_weights, decompress_with_weights,
};

#[path = "../../../tests/fixtures/mod.rs"]
mod fixtures;

const TINY: &[u8] = include_bytes!("../../trit-ssm/tests/data/tiny.tssm");
const SMOKE: &[u8] = include_bytes!("../../trit-bench/data/cpu-smoke.tssm");
const HEADER_LEN: usize = 46;
const SSM_WINNER: &[u8] = b"# .trit format, version 1.2\n\nAll framing integers are unsigned a";
const V14_RECORDS: &[u8] = include_bytes!("v14-records.trit");

#[test]
fn embedded_weights_have_pinned_hash() {
    assert_eq!(trit_core::BEST_WEIGHTS.len(), 77_268);
    assert_eq!(
        format!("{:x}", Sha256::digest(trit_core::BEST_WEIGHTS)),
        "2f60ea45ce5d1bfdd33671db045447b526c81f176b4680c0c407c521a5580589"
    );
    SsmWeights::parse(trit_core::BEST_WEIGHTS).unwrap();
}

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
fn fast_best_round_trips_empty_random_repetitive_and_text() {
    let [(_, empty), _, (_, random), _, (_, repeat), (_, text)] = fixtures::samples();
    for (name, raw) in [
        ("empty", empty),
        ("one byte", vec![0xff]),
        ("two bytes", vec![0xff, 0]),
        ("three bytes", vec![0xff, 0, 0]),
        ("random", random[..4096].to_vec()),
        ("repetitive", repeat[..4096].to_vec()),
        ("text", text),
    ] {
        let mut archive = Vec::new();
        compress_best(raw.as_slice(), &mut archive, 10, 1).unwrap();
        let mut parallel = Vec::new();
        compress_best(raw.as_slice(), &mut parallel, 10, 3).unwrap();
        assert_eq!(archive, parallel, "{name}");
        let mut restored = Vec::new();
        decompress_with_bundled_weights(archive.as_slice(), &mut restored, 3, None).unwrap();
        assert_eq!(restored, raw, "{name}");
        if raw.is_empty() {
            assert_header(&archive, 1, None);
        }
    }
}

#[test]
fn incompressible_chunks_use_the_ordinary_fallback() {
    let weights = SsmWeights::parse(TINY).unwrap();
    let chunk_log2 = 14;
    let random = fixtures::seeded_bytes(1 << chunk_log2);
    let mut media_like = random.clone();
    media_like[..12].copy_from_slice(b"RIFF\x00\x00\x00\x00WEBP");
    for raw in [random, media_like] {
        let mut baseline = Vec::new();
        compress_with_threads(raw.as_slice(), &mut baseline, chunk_log2, 1).unwrap();
        assert_header(&baseline, 1, None);
        assert_eq!(modes(&baseline[HEADER_LEN..]), [0]);

        assert_eq!(encode(&raw, chunk_log2, 2, &weights), baseline);
        let mut best = Vec::new();
        compress_best(raw.as_slice(), &mut best, chunk_log2, 2).unwrap();
        assert_eq!(best, baseline);
        let mut restored = Vec::new();
        decompress(best.as_slice(), &mut restored).unwrap();
        assert_eq!(restored, raw);
    }
}

#[test]
fn fast_mode_requires_its_header_and_matching_weights() {
    let raw = fixtures::fast_ssm_records();
    let raw = raw.as_bytes();
    let archive = V14_RECORDS.to_vec();
    assert_eq!(&archive[..10], b"TRIT\x01\x04\x00\x04\x0e\x01");
    assert_eq!(modes(&archive[HEADER_LEN..]), [4, 4, 1]);
    assert_eq!(
        format!("{:x}", Sha256::digest(&archive)),
        "c5509d26ff6dbae044da47c0c738c74e0e25c61395a5dd7c5c77e74348aa2aa5"
    );
    let mut restored = Vec::new();
    decompress_with_bundled_weights(archive.as_slice(), &mut restored, 4, None).unwrap();
    assert_eq!(restored, raw);

    let wrong = SsmWeights::parse(TINY).unwrap();
    let hash: String = archive[10..42]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(
        hash,
        "fdb8863aa7bd585f3e4b996d5195294d0be1de2f168851f41e6ef7b0e0a466e0"
    );
    for weights in [None, Some(&wrong)] {
        let err = decompress_with_weights(archive.as_slice(), io::sink(), 1, weights).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(
            err.to_string()
                .contains("missing or mismatched SSM weights"),
            "{err}"
        );
        assert!(err.to_string().contains(&hash), "{err}");
    }

    for (offset, value, reason) in [
        (7, 1, "flags"),
        (9, 0, "model ID"),
        (50, 2, "chunk mode"),
        (50, 3, "chunk mode"),
    ] {
        let mut corrupt = archive.clone();
        corrupt[offset] = value;
        let crc = crc32c(&corrupt[..42]);
        corrupt[42..46].copy_from_slice(&crc.to_be_bytes());
        let err =
            decompress_with_bundled_weights(corrupt.as_slice(), io::sink(), 1, None).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains(reason), "{err}");
    }
}

#[test]
fn batched_mode_round_trips_and_enforces_framing() {
    let raw = fixtures::batched_ssm_records();
    let raw = raw.as_slice();
    let mut archive = Vec::new();
    compress_best(raw, &mut archive, 15, 1).unwrap();
    let mut parallel = Vec::new();
    compress_best(raw, &mut parallel, 15, 4).unwrap();
    assert_eq!(archive, parallel);
    assert_eq!(&archive[..10], b"TRIT\x01\x05\x00\x08\x0f\x01");
    assert_eq!(archive[50], 5);
    assert_eq!(
        format!("{:x}", Sha256::digest(&archive)),
        "3b0f647fd8b077d2ff6f3bda000565cfe50108f78d30a98dcf48371847b2a7f4"
    );
    for threads in [1, 4] {
        let mut restored = Vec::new();
        decompress_with_bundled_weights(archive.as_slice(), &mut restored, threads, None).unwrap();
        assert_eq!(restored, raw);
    }
    let multi = raw.repeat(2);
    let mut single = Vec::new();
    let mut parallel = Vec::new();
    compress_best(multi.as_slice(), &mut single, 15, 1).unwrap();
    compress_best(multi.as_slice(), &mut parallel, 15, 4).unwrap();
    assert_eq!(modes(&single[HEADER_LEN..]), [5, 5]);
    assert_eq!(single, parallel);
    let mut restored = Vec::new();
    decompress_with_bundled_weights(single.as_slice(), &mut restored, 4, None).unwrap();
    assert_eq!(restored, multi);

    let across_batches = raw.repeat(5);
    let mut parallel = Vec::new();
    compress_best(across_batches.as_slice(), &mut parallel, 15, 8).unwrap();
    assert_eq!(modes(&parallel[HEADER_LEN..]), [5; 5]);
    let mut restored = Vec::new();
    decompress_with_bundled_weights(parallel.as_slice(), &mut restored, 8, None).unwrap();
    assert_eq!(restored, across_batches);

    for (offset, value, reason) in [
        (7, 4, "flags"),
        (50, 4, "chunk mode"),
        (59, 0xff, "stream lengths"),
    ] {
        let mut corrupt = archive.clone();
        corrupt[offset] = value;
        let crc = crc32c(&corrupt[..42]);
        corrupt[42..46].copy_from_slice(&crc.to_be_bytes());
        let err =
            decompress_with_bundled_weights(corrupt.as_slice(), io::sink(), 1, None).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains(reason), "{err}");
    }
    let mut wrong_version = archive.clone();
    wrong_version[5..8].copy_from_slice(&[4, 0, 4]);
    let crc = crc32c(&wrong_version[..42]);
    wrong_version[42..46].copy_from_slice(&crc.to_be_bytes());
    let err =
        decompress_with_bundled_weights(wrong_version.as_slice(), io::sink(), 1, None).unwrap_err();
    assert!(
        err.to_string().contains("requires a version 1.5 header"),
        "{err}"
    );
}

#[test]
fn weighted_archives_match_goldens() {
    let weights = SsmWeights::parse(TINY).unwrap();
    let smoke = SsmWeights::parse(SMOKE).unwrap();
    let [(_, empty), _, (_, random), _, (_, repeat), (_, text)] = fixtures::samples();
    for (name, raw, weights, mode, hash) in [
        (
            "empty",
            empty,
            &weights,
            None,
            "10b57b0b10ab4504fad9655307aa8b4fb9e630a3ca64bb6130d41359d671d227",
        ),
        (
            "random",
            random[..256].to_vec(),
            &weights,
            Some(0),
            "afdaa887f210da63580bc6866511d984203553c23a48d085cc18ccc1babbe2c0",
        ),
        (
            "repeat",
            repeat[..512].to_vec(),
            &weights,
            Some(1),
            "da085836cefcc18d271ee13b412f207314662b0737048610f14a517be0a55c03",
        ),
        (
            "text",
            text[..text.len() / 8].to_vec(),
            &weights,
            Some(1),
            "d1d0382e4a1c2a89a8061b9c138f8245e3f162edb3aac7b497540eb160984cbf",
        ),
        (
            "ssm winner",
            SSM_WINNER.to_vec(),
            &smoke,
            Some(2),
            "3ce0c3a5c0a90ce32a01205740436199f2495d094e752f107df991676e404164",
        ),
    ] {
        let archive = encode(&raw, DEFAULT_CHUNK_LOG2, 1, weights);
        let uses_ssm = mode == Some(2);
        assert_header(
            &archive,
            if uses_ssm { 2 } else { 1 },
            uses_ssm.then_some(weights),
        );
        assert_eq!(modes(&archive[HEADER_LEN..]), mode.as_slice(), "{name}");
        assert_eq!(format!("{:x}", Sha256::digest(&archive)), hash, "{name}");
        for threads in [0, 1, 2, 3, 8] {
            assert_eq!(
                archive,
                encode(&raw, DEFAULT_CHUNK_LOG2, threads, weights),
                "{name}"
            );
            let mut output = Vec::new();
            decompress_with_weights(archive.as_slice(), &mut output, threads, Some(weights))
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
fn stored_baseline_and_ssm_frames_are_thread_count_independent() {
    let weights = SsmWeights::parse(SMOKE).unwrap();
    let mut raw = vec![0; 64];
    raw.extend(fixtures::seeded_bytes(64));
    raw.extend(SSM_WINNER);
    raw.extend(fixtures::seeded_bytes(64));
    let archive = encode(&raw, 6, 1, &weights);
    assert_header(&archive, 2, Some(&weights));
    assert_eq!(modes(&archive[HEADER_LEN..]), &[1, 0, 2, 0]);
    for threads in [0, 1, 2, 3, 8] {
        assert_eq!(archive, encode(&raw, 6, threads, &weights), "{threads}");
        let mut output = Vec::new();
        decompress_with_weights(archive.as_slice(), &mut output, threads, Some(&weights)).unwrap();
        assert_eq!(output, raw, "{threads}");
    }
}

#[test]
fn baseline_wins_ties_with_ssm() {
    let weights = SsmWeights::parse(SMOKE).unwrap();
    let raw = b"orical 1.0\nwriters emitted only stored chunks. Writers emit 1.1 ";
    let mut baseline = Vec::new();
    compress_with_threads(raw.as_slice(), &mut baseline, 6, 1).unwrap();
    assert_eq!(baseline.len(), 148);
    assert_eq!(modes(&baseline[HEADER_LEN..]), &[1]);
    assert_eq!(encode(raw, 6, 1, &weights), baseline);
}

#[test]
fn mode_2_requires_matching_weights_flag_and_model() {
    let weights = SsmWeights::parse(SMOKE).unwrap();
    let wrong = SsmWeights::parse(TINY).unwrap();
    let archive = encode(SSM_WINNER, 6, 1, &weights);
    let hash = format!("{:x}", Sha256::digest(SMOKE));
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

#[test]
fn parallel_streams_preserve_uneven_lanes_and_check_each_state() {
    use std::fmt::Write;
    let mut records = String::new();
    for i in 0..2500 {
        writeln!(
            records,
            r#"{{"id":{i},"status":"ok","group":{},"message":"job complete"}}"#,
            i % 37
        )
        .unwrap();
    }
    let raw = &records.as_bytes()[..(1 << 17) + 3];
    let mut reference = Vec::new();
    compress_best(raw, &mut reference, DEFAULT_CHUNK_LOG2, 1).unwrap();
    assert_eq!(modes(&reference[HEADER_LEN..]), [5]);
    for threads in [2, 4] {
        let mut archive = Vec::new();
        compress_best(raw, &mut archive, DEFAULT_CHUNK_LOG2, threads).unwrap();
        assert_eq!(archive, reference);
        let mut decoded = Vec::new();
        decompress_with_bundled_weights(&archive[..], &mut decoded, threads, None).unwrap();
        assert_eq!(decoded, raw);
    }
    let lengths = HEADER_LEN + 13;
    let mut pos = lengths + 12;
    for i in 0..4 {
        let mut bad = reference.clone();
        bad[pos..pos + 4].fill(0);
        let mut output = Vec::new();
        let err = decompress_with_bundled_weights(&bad[..], &mut output, 4, None).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(output.is_empty());
        if i < 3 {
            let start = lengths + i * 4;
            pos += u32::from_be_bytes(reference[start..start + 4].try_into().unwrap()) as usize;
        }
    }
}

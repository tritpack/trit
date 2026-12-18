use std::{fs, time::Instant};

use assert_cmd::cargo::cargo_bin_cmd;
use tempfile::tempdir;
use trit_core::{DEFAULT_CHUNK_LOG2, DEFAULT_FAST_CHUNK_LOG2, compress, decompress};

const CHUNK_SIZE: usize = 1 << DEFAULT_CHUNK_LOG2;
const HEADER_LEN: usize = 46;
const CHUNK_FIELDS_LEN: usize = 13;
const TRAILER_LEN: usize = 41;

fn mixed_bytes(len: usize) -> Vec<u8> {
    let mut seed = 0x6a09_e667u32;
    (0..len)
        .map(|i| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            if i < 4096 { seed as u8 } else { 0 }
        })
        .collect()
}

fn library_round_trip(len: usize) {
    let raw = vec![0; len];
    let mut encoded = Vec::new();
    compress(raw.as_slice(), &mut encoded).unwrap();
    let mut restored = Vec::new();
    decompress(encoded.as_slice(), &mut restored).unwrap();
    assert_eq!(restored, raw, "library length {len}");
}

#[test]
fn empty_and_one_byte_round_trip() {
    library_round_trip(0);
    library_round_trip(1);
}

#[test]
fn one_byte_below_default_chunk_boundary_round_trips() {
    library_round_trip(CHUNK_SIZE - 1);
}

#[test]
fn exact_default_chunk_boundary_round_trips() {
    library_round_trip(CHUNK_SIZE);
}

#[test]
fn multi_chunk_archives_are_bit_identical_across_thread_counts() {
    let started = Instant::now();
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let chunk_size = 1 << DEFAULT_FAST_CHUNK_LOG2;
    let raw = mixed_bytes(chunk_size + 1);
    fs::write(&source, &raw).unwrap();
    std::thread::scope(|scope| {
        for threads in ["1", "4", "8"] {
            let source = &source;
            let archive = dir.path().join(format!("{threads}.trit"));
            scope.spawn(move || {
                cargo_bin_cmd!("trit")
                    .args(["--threads", threads, "-c"])
                    .arg(source)
                    .arg(archive)
                    .assert()
                    .success();
            });
        }
    });
    std::thread::scope(|scope| {
        for threads in ["1", "4", "8"] {
            let archive = dir.path().join(format!("{threads}.trit"));
            let output = dir.path().join(format!("{threads}.restored"));
            let raw = &raw;
            scope.spawn(move || {
                cargo_bin_cmd!("trit")
                    .args(["--threads", threads, "-d"])
                    .arg(archive)
                    .arg(&output)
                    .assert()
                    .success();
                assert_eq!(&fs::read(output).unwrap(), raw, "--threads {threads}");
            });
        }
    });
    let mut expected = None;
    for threads in ["1", "4", "8"] {
        let archive = dir.path().join(format!("{threads}.trit"));
        let encoded = fs::read(&archive).unwrap();
        assert_eq!(encoded[8], DEFAULT_FAST_CHUNK_LOG2);
        let first_payload_len = u32::from_be_bytes(encoded[51..55].try_into().unwrap()) as usize;
        let second_chunk = HEADER_LEN + CHUNK_FIELDS_LEN + first_payload_len;
        assert_eq!(&encoded[46..50], &(chunk_size as u32).to_be_bytes());
        assert_eq!(
            &encoded[second_chunk..second_chunk + 4],
            &1u32.to_be_bytes()
        );
        if let Some(expected) = &expected {
            assert_eq!(&encoded, expected, "--threads {threads}");
        } else {
            expected = Some(encoded);
        }
    }
    eprintln!("multi-chunk thread determinism: {:?}", started.elapsed());
}

#[test]
fn corrupt_and_truncated_archives_fail_cleanly_without_publishing_output() {
    let started = Instant::now();
    let dir = tempdir().unwrap();
    let archive = dir.path().join("damaged.trit");
    let output = dir.path().join("restored");
    let mut valid = Vec::new();
    compress(b"compressible payload\n".repeat(256).as_slice(), &mut valid).unwrap();
    assert_eq!(valid[50], 1, "exercise a modeled, not stored, payload");
    let payload_start = HEADER_LEN + CHUNK_FIELDS_LEN;
    let trailer_start = valid.len() - TRAILER_LEN;
    let mut cases = Vec::new();
    for (name, offset, expected_error) in [
        ("header", 10, "header CRC32C mismatch"),
        ("chunk CRC32C", HEADER_LEN + 9, "chunk CRC32C mismatch"),
        (
            "compressed payload",
            payload_start + (trailer_start - payload_start) / 2,
            "invalid modeled rANS payload",
        ),
        (
            "SHA-256 trailer",
            valid.len() - 1,
            "trailer SHA-256 mismatch",
        ),
    ] {
        let mut damaged = valid.clone();
        damaged[offset] ^= 1;
        cases.push((name.to_owned(), damaged, expected_error));
    }
    for cut in [
        0,
        HEADER_LEN / 2,
        HEADER_LEN,
        HEADER_LEN + 6,
        payload_start + (trailer_start - payload_start) / 2,
        trailer_start,
        valid.len() - 1,
    ] {
        cases.push((
            format!("truncated at {cut}"),
            valid[..cut].to_vec(),
            "failed to fill whole buffer",
        ));
    }
    for (name, damaged, expected_error) in cases {
        fs::write(&archive, damaged).unwrap();
        for threads in ["1", "4", "8"] {
            let result = cargo_bin_cmd!("trit")
                .args(["--threads", threads, "-d"])
                .arg(&archive)
                .arg(&output)
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert_eq!(
                result.status.code(),
                Some(1),
                "{name}, threads {threads}: {stderr}"
            );
            assert!(
                !stderr.to_lowercase().contains("panicked"),
                "{name}: {stderr}"
            );
            assert!(stderr.contains("trit:"), "{name}: {stderr}");
            assert!(
                stderr.contains(expected_error),
                "{name}, threads {threads}: expected {expected_error:?}, got {stderr}"
            );
            assert!(!output.exists(), "{name}: corrupt output was published");
            assert_eq!(
                fs::read_dir(dir.path()).unwrap().count(),
                1,
                "{name}: leaked temporary output"
            );
        }
    }
    eprintln!("corruption and truncation: {:?}", started.elapsed());
}

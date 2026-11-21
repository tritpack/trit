use std::{fs, path::Path, process::Output, time::Instant};

use assert_cmd::cargo::cargo_bin_cmd;
use tempfile::tempdir;
use trit_core::{DEFAULT_CHUNK_LOG2, SsmWeights, compress_with_chunk_log2, compress_with_weights};

#[path = "../../../tests/fixtures/v02.rs"]
mod fixtures;

fn assert_failure(result: Output, expected: &str, output: &Path) {
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("trit:"), "{stderr}");
    assert!(!stderr.to_lowercase().contains("panicked"), "{stderr}");
    assert!(stderr.contains(expected), "expected {expected:?}: {stderr}");
    assert!(!output.exists(), "published output: {}", output.display());
}

fn patch_header(archive: &mut [u8], offset: usize, value: u8) {
    archive[offset] = value;
    let mut crc = !0u32;
    for &byte in &archive[..42] {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0x82f6_3b78 & 0u32.wrapping_sub(crc & 1));
        }
    }
    archive[42..46].copy_from_slice(&(!crc).to_be_bytes());
}

#[test]
fn corrupt_weights_fail_cleanly_before_publishing_output() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let weights = dir.path().join("weights.tssm");
    let output = dir.path().join("output.trit");
    fs::write(&source, b"input").unwrap();
    for (name, bytes, expected) in fixtures::corrupt_weights() {
        fs::write(&weights, bytes).unwrap();
        let result = cargo_bin_cmd!("trit")
            .arg("--weights")
            .arg(&weights)
            .arg("-c")
            .arg(&source)
            .arg(&output)
            .output()
            .unwrap();
        assert_failure(result, expected, &output);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2, "{name}");
    }
}

#[test]
fn v12_header_and_weights_hash_are_enforced() {
    let dir = tempdir().unwrap();
    let weights_path = dir.path().join("weights.tssm");
    let wrong_path = dir.path().join("wrong.tssm");
    fs::write(&weights_path, fixtures::TINY).unwrap();
    let wrong_bytes = include_bytes!("../../trit-bench/data/cpu-smoke.tssm");
    fs::write(&wrong_path, wrong_bytes).unwrap();
    let weights = SsmWeights::parse(fixtures::TINY).unwrap();
    assert_ne!(
        weights.weights_hash(),
        SsmWeights::parse(wrong_bytes).unwrap().weights_hash()
    );
    let mut valid = Vec::new();
    compress_with_weights(b"abcd".repeat(128).as_slice(), &mut valid, 9, 1, &weights).unwrap();
    assert_eq!(valid[5], 2);
    assert_eq!(valid[50], 2);
    let archive = dir.path().join("archive.trit");
    let output = dir.path().join("restored");
    for (bytes, selected, expected) in [
        (valid.clone(), None, "missing or mismatched SSM weights"),
        (
            valid.clone(),
            Some(&wrong_path),
            "missing or mismatched SSM weights",
        ),
        (
            {
                let mut bytes = valid.clone();
                patch_header(&mut bytes, 7, 0);
                bytes
            },
            Some(&weights_path),
            "unsupported header flags for .trit version 1.2",
        ),
        (
            {
                let mut bytes = valid.clone();
                patch_header(&mut bytes, 9, 2);
                bytes
            },
            Some(&weights_path),
            "unsupported SSM model ID",
        ),
    ] {
        fs::write(&archive, bytes).unwrap();
        let mut cmd = cargo_bin_cmd!("trit");
        cmd.arg("-d").arg(&archive).arg(&output);
        if let Some(path) = selected {
            cmd.arg("--weights").arg(path);
        }
        let result = cmd.output().unwrap();
        let hash: String = weights
            .weights_hash()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert!(
            String::from_utf8_lossy(&result.stderr)
                .contains(&format!("expected weights SHA-256 {hash}"))
        );
        assert_failure(result, expected, &output);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 3);
    }
}

fn first_frame_end(archive: &[u8]) -> usize {
    46 + 13 + u32::from_be_bytes(archive[51..55].try_into().unwrap()) as usize
}

#[test]
fn mixed_baseline_and_ssm_chunks_are_allowed() {
    let dir = tempdir().unwrap();
    let weights_path = dir.path().join("weights.tssm");
    fs::write(&weights_path, fixtures::TINY).unwrap();
    let weights = SsmWeights::parse(fixtures::TINY).unwrap();
    let raw = b"abcd".repeat(128);
    let mut baseline = Vec::new();
    let mut ssm = Vec::new();
    compress_with_chunk_log2(raw.as_slice(), &mut baseline, 8).unwrap();
    compress_with_weights(raw.as_slice(), &mut ssm, 8, 1, &weights).unwrap();
    assert_eq!(baseline[50], 1);
    assert_eq!(ssm[50], 2);
    let mut mixed = ssm[..46].to_vec();
    mixed.extend_from_slice(&baseline[46..first_frame_end(&baseline)]);
    mixed.extend_from_slice(&ssm[first_frame_end(&ssm)..]);
    assert_eq!(mixed[50], 1);
    assert_eq!(mixed[first_frame_end(&mixed) + 4], 2);
    let archive = dir.path().join("mixed.trit");
    fs::write(&archive, mixed).unwrap();
    for threads in ["1", "4", "8"] {
        let output = dir.path().join(format!("{threads}.restored"));
        cargo_bin_cmd!("trit")
            .args(["--threads", threads, "--weights"])
            .arg(&weights_path)
            .arg("-d")
            .arg(&archive)
            .arg(&output)
            .assert()
            .success();
        assert_eq!(fs::read(output).unwrap(), raw);
    }
}

#[test]
fn mode_2_multi_chunk_thread_determinism_and_round_trip() {
    let started = Instant::now();
    let dir = tempdir().unwrap();
    let weights = dir.path().join("weights.tssm");
    fs::write(&weights, fixtures::TINY).unwrap();
    let source = dir.path().join("source");
    let mut seed = 0x6a09_e667u32;
    let mut raw: Vec<u8> = (0..1 << DEFAULT_CHUNK_LOG2)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    // A stored prefix keeps decoding cheap; the compressible tail exercises mode 2.
    raw.extend_from_slice(&[0; 256]);
    fs::write(&source, &raw).unwrap();
    std::thread::scope(|scope| {
        for threads in ["1", "4", "8"] {
            let weights = &weights;
            let source = &source;
            let raw = &raw;
            let archive = dir.path().join(format!("{threads}.trit"));
            let output = dir.path().join(format!("{threads}.restored"));
            scope.spawn(move || {
                cargo_bin_cmd!("trit")
                    .args(["--threads", threads, "--weights"])
                    .arg(weights)
                    .arg("-c")
                    .arg(source)
                    .arg(&archive)
                    .assert()
                    .success();
                cargo_bin_cmd!("trit")
                    .args(["--threads", threads, "--weights"])
                    .arg(weights)
                    .arg("-d")
                    .arg(&archive)
                    .arg(&output)
                    .assert()
                    .success();
                assert_eq!(&fs::read(output).unwrap(), raw, "threads {threads}");
            });
        }
    });
    let expected = fs::read(dir.path().join("1.trit")).unwrap();
    assert_eq!(expected[5], 2);
    assert_eq!(expected[50], 0);
    assert_eq!(
        &expected[46..50],
        &(1u32 << DEFAULT_CHUNK_LOG2).to_be_bytes()
    );
    let second = first_frame_end(&expected);
    assert_eq!(&expected[second..second + 4], &256u32.to_be_bytes());
    assert_eq!(expected[second + 4], 2);
    for threads in ["4", "8"] {
        assert_eq!(
            fs::read(dir.path().join(format!("{threads}.trit"))).unwrap(),
            expected
        );
    }
    eprintln!(
        "mode-2 multi-chunk determinism and round trips: {:?}",
        started.elapsed()
    );
}

use std::fs;

use assert_cmd::cargo::cargo_bin_cmd;
use tempfile::tempdir;

#[path = "../../../tests/fixtures/mod.rs"]
mod fixtures;

#[test]
fn best_round_trips_every_fixture_without_decoder_flags() {
    let dir = tempdir().unwrap();
    for (name, raw) in fixtures::samples().into_iter().chain([
        ("fast", fixtures::fast_ssm_records().into_bytes()),
        ("batch", fixtures::batched_ssm_records()),
    ]) {
        let source = dir.path().join(name);
        let archive = dir.path().join(format!("{name}.trit"));
        let output = dir.path().join(format!("{name}.out"));
        fs::write(&source, &raw).unwrap();
        cargo_bin_cmd!("trit")
            .arg("--best")
            .arg("-c")
            .arg(&source)
            .arg(&archive)
            .assert()
            .success();
        if name == "batch" {
            let bytes = fs::read(&archive).unwrap();
            assert_eq!(&bytes[5..8], &[5, 0, 8]);
            assert_eq!(bytes[50], 5);
        }
        cargo_bin_cmd!("trit")
            .arg("-d")
            .arg(&archive)
            .arg(&output)
            .assert()
            .success();
        assert_eq!(fs::read(output).unwrap(), raw, "{name}");
    }
}

#[test]
fn bundled_v1_2_archives_still_decode_and_reject_wrong_weights() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let archive = dir.path().join("archive");
    let output = dir.path().join("output");
    let wrong = dir.path().join("wrong.tssm");
    fs::write(&source, include_bytes!("../../../FORMAT.md")).unwrap();
    fs::write(
        &wrong,
        include_bytes!("../../trit-bench/data/cpu-smoke.tssm"),
    )
    .unwrap();
    let weights = trit_core::SsmWeights::parse(trit_core::BEST_WEIGHTS).unwrap();
    trit_core::compress_with_weights(
        fs::File::open(&source).unwrap(),
        fs::File::create(&archive).unwrap(),
        trit_core::DEFAULT_CHUNK_LOG2,
        1,
        &weights,
    )
    .unwrap();
    let bytes = fs::read(&archive).unwrap();
    assert_eq!(bytes[5], 2, "fixture must select SSM");
    cargo_bin_cmd!("trit")
        .arg("--weights")
        .arg(&wrong)
        .arg("-d")
        .arg(&archive)
        .arg(&output)
        .assert()
        .code(1);
    assert!(!output.exists());
    cargo_bin_cmd!("trit")
        .arg("-d")
        .arg(&archive)
        .arg(&output)
        .assert()
        .success();
    assert_eq!(fs::read(&output).unwrap(), fs::read(&source).unwrap());
    cargo_bin_cmd!("trit")
        .args(["--best", "--weights"])
        .arg(&wrong)
        .args(["-c", "a", "b"])
        .assert()
        .code(2);
}

#[test]
fn best_threads_one_and_eight_are_identical_across_real_chunks() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let raw = b"trit archival text and repeated records.\n"
        .iter()
        .copied()
        .cycle()
        .take(9 << 20)
        .collect::<Vec<_>>();
    fs::write(&source, &raw).unwrap();
    let mut archives = Vec::new();
    for threads in ["1", "8"] {
        let archive = dir.path().join(format!("{threads}.trit"));
        let output = dir.path().join(format!("{threads}.out"));
        cargo_bin_cmd!("trit")
            .args(["--best", "--threads", threads, "-c"])
            .arg(&source)
            .arg(&archive)
            .assert()
            .success();
        cargo_bin_cmd!("trit")
            .args(["--threads", threads, "-d"])
            .arg(&archive)
            .arg(&output)
            .assert()
            .success();
        assert_eq!(fs::read(output).unwrap(), raw);
        archives.push(fs::read(archive).unwrap());
    }
    assert_eq!(archives[0], archives[1]);
}

#[test]
fn round_trips_every_fixture() {
    let dir = tempdir().unwrap();
    for (name, raw) in fixtures::samples() {
        let source = dir.path().join(name);
        let archive = dir.path().join(format!("{name}.trit"));
        let output = dir.path().join(format!("{name}.restored"));
        fs::write(&source, &raw).unwrap();

        cargo_bin_cmd!("trit")
            .arg("-c")
            .arg(&source)
            .arg(&archive)
            .assert()
            .success();
        cargo_bin_cmd!("trit")
            .arg("-d")
            .arg(&archive)
            .arg(&output)
            .assert()
            .success();

        assert_eq!(fs::read(output).unwrap(), raw, "{name}");
    }
}

#[test]
fn default_and_baseline_write_their_respective_versions() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let raw = b"trit: old and new archives both decode.\n".repeat(8);
    fs::write(&source, &raw).unwrap();
    for (flags, minor) in [(&[][..], 3), (&["--baseline"][..], 1)] {
        let archive = dir.path().join(format!("{minor}.trit"));
        let output = dir.path().join(format!("{minor}.restored"));
        cargo_bin_cmd!("trit")
            .args(flags)
            .arg("-c")
            .arg(&source)
            .arg(&archive)
            .assert()
            .success();
        assert_eq!(fs::read(&archive).unwrap()[5], minor);
        cargo_bin_cmd!("trit")
            .arg("-d")
            .arg(&archive)
            .arg(&output)
            .assert()
            .success();
        assert_eq!(fs::read(output).unwrap(), raw);
    }
}

#[test]
fn baseline_conflicts_with_best_and_weights() {
    for flags in [&["--best"][..], &["--weights", "model.tssm"][..]] {
        cargo_bin_cmd!("trit")
            .args(flags)
            .args(["--baseline", "-c", "input", "output"])
            .assert()
            .code(2);
    }
}

#[test]
fn threads_flag_writes_identical_archives() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let raw = "trit: bit-exact round trips.\n".repeat(400).into_bytes();
    fs::write(&source, &raw).unwrap();
    let mut archives = Vec::new();
    for threads in ["1", "0", "4"] {
        let archive = dir.path().join(format!("{threads}.trit"));
        let output = dir.path().join(format!("{threads}.out"));
        cargo_bin_cmd!("trit")
            .args(["--threads", threads, "-c"])
            .arg(&source)
            .arg(&archive)
            .assert()
            .success();
        cargo_bin_cmd!("trit")
            .args(["-d"])
            .arg(&archive)
            .arg(&output)
            .args(["--threads", threads])
            .assert()
            .success();
        assert_eq!(fs::read(output).unwrap(), raw);
        archives.push(fs::read(archive).unwrap());
    }
    assert!(archives.iter().all(|a| *a == archives[0]));
    cargo_bin_cmd!("trit")
        .args(["--threads", "x", "-c", "a", "b"])
        .assert()
        .code(2);
}

#[test]
fn external_weights_round_trip_and_errors_leave_no_partial_file() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let archive = dir.path().join("archive.trit");
    let output = dir.path().join("output");
    let weights = dir.path().join("model.tssm");
    let wrong = dir.path().join("wrong.tssm");
    let raw: &[u8] = b"# .trit format, version 1.2\n\nAll framing integers are unsigned a";
    let valid = include_bytes!("../../trit-bench/data/cpu-smoke.tssm");
    fs::write(&source, raw).unwrap();
    fs::write(&weights, valid).unwrap();
    fs::write(
        &wrong,
        include_bytes!("../../trit-ssm/tests/data/tiny.tssm"),
    )
    .unwrap();

    cargo_bin_cmd!("trit")
        .args(["--threads", "2", "--weights"])
        .arg(&weights)
        .arg("-c")
        .arg(&source)
        .arg(&archive)
        .assert()
        .success();
    let bytes = fs::read(&archive).unwrap();
    assert_eq!(bytes[5], 2);
    assert_eq!(bytes[50], 2);

    for selected in [None, Some(&wrong)] {
        let mut cmd = cargo_bin_cmd!("trit");
        cmd.arg("-d").arg(&archive).arg(&output);
        if let Some(selected) = selected {
            cmd.arg("--weights").arg(selected);
        }
        let failure = cmd.assert().code(1);
        assert!(
            String::from_utf8_lossy(&failure.get_output().stderr).contains(
                "expected weights SHA-256 a8ead8327808eb94e5ae9797379b1094c8f65f0710a8a3b91be6b3e46b498ed8"
            )
        );
        assert!(!output.exists());
    }

    fs::write(&wrong, &valid[..valid.len() - 1]).unwrap();
    let failure = cargo_bin_cmd!("trit")
        .arg("-d")
        .arg(&archive)
        .arg(&output)
        .arg("--weights")
        .arg(&wrong)
        .assert()
        .code(1);
    assert!(String::from_utf8_lossy(&failure.get_output().stderr).contains("invalid weights"));
    assert!(!output.exists());

    cargo_bin_cmd!("trit")
        .args(["--threads", "3", "-d"])
        .arg(&archive)
        .arg(&output)
        .arg("--weights")
        .arg(&weights)
        .assert()
        .success();
    assert_eq!(fs::read(output).unwrap(), raw);
}

#[test]
fn corruption_discovered_in_the_trailer_leaves_no_partial_file() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let archive = dir.path().join("archive.trit");
    let output = dir.path().join("out");
    fs::write(&source, b"not an empty chunk").unwrap();
    cargo_bin_cmd!("trit")
        .arg("-c")
        .arg(&source)
        .arg(&archive)
        .assert()
        .success();

    let mut bytes = fs::read(&archive).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&archive, bytes).unwrap();
    cargo_bin_cmd!("trit")
        .arg("-d")
        .arg(&archive)
        .arg(&output)
        .assert()
        .code(1);
    assert!(!output.exists());
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
}

#[test]
fn refuses_to_overwrite_an_existing_destination() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let archive = dir.path().join("archive.trit");
    fs::write(&source, b"input").unwrap();
    fs::write(&archive, b"leave this alone").unwrap();

    cargo_bin_cmd!("trit")
        .arg("-c")
        .arg(&source)
        .arg(&archive)
        .assert()
        .code(1);
    assert_eq!(fs::read(&archive).unwrap(), b"leave this alone");
}

#[test]
fn requires_exactly_one_mode_and_two_paths() {
    cargo_bin_cmd!("trit").assert().code(2);
    cargo_bin_cmd!("trit")
        .args(["-c", "input"])
        .assert()
        .code(2);
    cargo_bin_cmd!("trit")
        .args(["-c", "a", "b", "-d", "c", "d"])
        .assert()
        .code(2);
    cargo_bin_cmd!("trit")
        .args(["-c", "a", "b", "-c", "c", "d"])
        .assert()
        .code(2);
}

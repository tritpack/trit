use std::fs;

use assert_cmd::cargo::cargo_bin_cmd;
use tempfile::tempdir;

#[path = "../../../tests/fixtures/mod.rs"]
mod fixtures;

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

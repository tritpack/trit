use std::fs;

use assert_cmd::cargo::cargo_bin_cmd;
use tempfile::tempdir;

#[test]
fn piped_archives_match_file_mode_and_round_trip() {
    let dir = tempdir().unwrap();
    let source = dir.path().join("source");
    let mut state = 0x1234_5678_u32;
    let random: Vec<u8> = (0..1024)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect();
    let samples = [
        ("empty", &[][..]),
        ("random", &random),
        ("repetitive", &[b'a'; 1024]),
        ("text", b"first line\nsecond line\nthird line\n"),
    ];
    for (mode, flags) in [
        ("fast", &[][..]),
        ("baseline", &["--baseline"][..]),
        ("best", &["--best"][..]),
    ] {
        for (sample, raw) in samples {
            let archive = dir.path().join(format!("{mode}-{sample}.trit"));
            fs::write(&source, raw).unwrap();
            cargo_bin_cmd!("trit")
                .args(flags)
                .arg("-c")
                .arg(&source)
                .arg(&archive)
                .assert()
                .success()
                .stdout("")
                .stderr("");
            let expected = fs::read(&archive).unwrap();

            cargo_bin_cmd!("trit")
                .args(flags)
                .args(["-c", "-", "-"])
                .write_stdin(raw)
                .assert()
                .success()
                .stdout(expected.clone())
                .stderr("");
            cargo_bin_cmd!("trit")
                .args(flags)
                .arg("-c")
                .arg(&source)
                .arg("-")
                .assert()
                .success()
                .stdout(expected.clone())
                .stderr("");
            cargo_bin_cmd!("trit")
                .args(["-d", "-", "-"])
                .write_stdin(expected)
                .assert()
                .success()
                .stdout(raw.to_vec())
                .stderr("");
            cargo_bin_cmd!("trit")
                .arg("-d")
                .arg(&archive)
                .arg("-")
                .assert()
                .success()
                .stdout(raw.to_vec())
                .stderr("");
        }
    }
}

#[test]
fn stdin_to_file_uses_the_normal_file_output_path() {
    let dir = tempdir().unwrap();
    let archive = dir.path().join("archive.trit");
    let restored = dir.path().join("restored");
    let raw = b"hello from stdin";
    cargo_bin_cmd!("trit")
        .args(["-c", "-"])
        .arg(&archive)
        .write_stdin(raw.as_slice())
        .assert()
        .success()
        .stdout("")
        .stderr("");
    let bytes = fs::read(&archive).unwrap();
    cargo_bin_cmd!("trit")
        .args(["-d", "-"])
        .arg(&restored)
        .write_stdin(bytes)
        .assert()
        .success()
        .stdout("")
        .stderr("");
    assert_eq!(fs::read(restored).unwrap(), raw);
}

#[test]
fn stats_report_both_sizes_on_stderr_for_each_direction() {
    for raw in [&b""[..], &b"all stats belong on stderr\n".repeat(64)] {
        let encoded = cargo_bin_cmd!("trit")
            .args(["--stats", "-c", "-", "-"])
            .write_stdin(raw)
            .assert()
            .success();
        let archive = &encoded.get_output().stdout;
        assert!(archive.starts_with(b"TRIT"));
        let prefix = format!(
            "original: {} bytes, compressed: {} bytes, ratio: {}, speed: ",
            raw.len(),
            archive.len(),
            if raw.is_empty() {
                "n/a".to_owned()
            } else {
                format!("{:.2}%", 100.0 * archive.len() as f64 / raw.len() as f64)
            }
        );
        let decoded = cargo_bin_cmd!("trit")
            .args(["-v", "-d", "-", "-"])
            .write_stdin(archive.clone())
            .assert()
            .success()
            .stdout(raw.to_vec());
        for result in [encoded.get_output(), decoded.get_output()] {
            let stderr = std::str::from_utf8(&result.stderr).unwrap();
            let speed = stderr
                .strip_prefix(&prefix)
                .and_then(|line| line.strip_suffix(" MB/s\n"))
                .unwrap_or_else(|| panic!("unexpected stats: {stderr:?}"));
            assert!(
                speed
                    .parse::<f64>()
                    .is_ok_and(|n| n.is_finite() && n >= 0.0)
            );
        }
    }
}

#[test]
fn missing_input_and_empty_archive_produce_only_an_error() {
    let dir = tempdir().unwrap();
    let missing = cargo_bin_cmd!("trit")
        .args(["--stats", "-c"])
        .arg(dir.path().join("missing"))
        .arg("-")
        .assert()
        .code(1)
        .stdout("");
    let empty = cargo_bin_cmd!("trit")
        .args(["--stats", "-d", "-", "-"])
        .write_stdin([])
        .assert()
        .code(1)
        .stdout("");
    for (result, error) in [
        (missing.get_output(), "input file not found"),
        (empty.get_output(), "empty input; expected a .trit archive"),
    ] {
        let stderr = std::str::from_utf8(&result.stderr).unwrap();
        assert!(stderr.trim_end().ends_with(error), "{stderr}");
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn stdout_refuses_to_write_to_a_terminal() {
    for mode in ["-c", "-d"] {
        let output = std::process::Command::new("script")
            .args([
                "-qec",
                "exec \"$TRIT_TEST_BIN\" \"$TRIT_TEST_MODE\" - -",
                "/dev/null",
            ])
            .env("TRIT_TEST_BIN", env!("CARGO_BIN_EXE_trit"))
            .env("TRIT_TEST_MODE", mode)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert_eq!(
            output.stdout,
            b"trit: - -> -: refusing to write to a terminal; redirect stdout or specify an output file\r\n"
        );
    }
}

#[test]
fn help_describes_pipes_and_compression_modes() {
    let result = cargo_bin_cmd!("trit")
        .arg("--help")
        .assert()
        .success()
        .stderr("");
    let help = std::str::from_utf8(&result.get_output().stdout).unwrap();
    for text in [
        "fast everyday mode",
        "archival mode",
        "--stats",
        "stdin or stdout",
        "show help",
        "show version",
        "default 0, or 1 with --best, --weights, or --baseline",
    ] {
        assert!(help.contains(text), "{help}");
    }
    assert!(!help.contains(['–', '—']), "{help}");
}

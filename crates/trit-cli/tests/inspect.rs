use assert_cmd::cargo::cargo_bin_cmd;

#[test]
fn verify_list_and_reject_corruption() {
    let raw = b"trit!".repeat(20000);
    let output = cargo_bin_cmd!("trit")
        .args(["-1", "-c", "-", "-"])
        .write_stdin(raw)
        .assert()
        .success();
    let data = &output.get_output().stdout;
    cargo_bin_cmd!("trit")
        .args(["-t", "-"])
        .write_stdin(data.clone())
        .assert()
        .success()
        .stdout("OK\n");
    let list = cargo_bin_cmd!("trit")
        .args(["--json", "-l", "-"])
        .write_stdin(data.clone())
        .assert()
        .success();
    let json = std::str::from_utf8(&list.get_output().stdout).unwrap();
    assert!(json.contains(r#""original":100000"#) && json.contains(r#""fast":2"#));
    assert!(json.contains(r#""format":"1.7""#));
    for idx in [0, 60, data.len() - 1] {
        let mut bad = data.clone();
        bad[idx] ^= 1;
        for flag in ["-t", "-l"] {
            cargo_bin_cmd!("trit")
                .args([flag, "-"])
                .write_stdin(bad.clone())
                .assert()
                .failure()
                .stdout("");
        }
    }
}

#[test]
fn presets_and_auto_round_trip_pipes() {
    let raw = include_bytes!("../../../FORMAT.md").repeat(4);
    for mode in [
        "-1", "-2", "-3", "-4", "-5", "-6", "-7", "-8", "-9", "--auto",
    ] {
        let out = cargo_bin_cmd!("trit")
            .args([mode, "--memory-limit", "256M", "--json", "-c", "-", "-"])
            .write_stdin(raw.clone())
            .assert()
            .success();
        assert!(out.get_output().stderr.starts_with(b"{"));
        cargo_bin_cmd!("trit")
            .args(["-d", "-", "-"])
            .write_stdin(out.get_output().stdout.clone())
            .assert()
            .success()
            .stdout(raw.clone());
    }
}

#[test]
fn rejects_bad_options_and_checks_benchmark() {
    for pair in [
        ["-2", "-9"],
        ["--best", "--auto"],
        ["--memory-limit", "0"],
        ["--memory-limit", "1M"],
        ["--progress", "--json"],
    ] {
        cargo_bin_cmd!("trit")
            .args(pair)
            .args(["-c", "-", "-"])
            .assert()
            .failure();
    }
    let out = cargo_bin_cmd!("trit")
        .args(["--json", "--benchmark", "Cargo.toml"])
        .assert()
        .success();
    assert_eq!(
        std::str::from_utf8(&out.get_output().stdout)
            .unwrap()
            .lines()
            .count(),
        3
    );
}

#[test]
fn progress_and_auto_respect_small_worker_budget() {
    let raw = include_bytes!("../../../FORMAT.md").repeat(5);
    let output = cargo_bin_cmd!("trit")
        .args([
            "--auto",
            "--progress",
            "--memory-limit",
            "16M",
            "-c",
            "-",
            "-",
        ])
        .write_stdin(raw.clone())
        .assert()
        .success();
    assert!(output.get_output().stderr.ends_with(b"(done)\n"));
    assert_eq!(output.get_output().stdout[5], 7);
    cargo_bin_cmd!("trit")
        .args(["-d", "-", "-"])
        .write_stdin(output.get_output().stdout.clone())
        .assert()
        .success()
        .stdout(raw);
}

#[test]
fn compatibility_writer_selects_v16_and_rejects_other_codecs() {
    let raw = b"legacy archive".repeat(9000);
    let output = cargo_bin_cmd!("trit")
        .args(["--compat", "-1", "-c", "-", "-"])
        .write_stdin(raw.clone())
        .assert()
        .success();
    let data = &output.get_output().stdout;
    assert_eq!(&data[4..9], &[1, 6, 0, 16, 16]);
    cargo_bin_cmd!("trit")
        .args(["-d", "-", "-"])
        .write_stdin(data.clone())
        .assert()
        .success()
        .stdout(raw);
    for mode in ["--best", "--baseline", "--auto", "-6", "-7", "-8", "-9"] {
        cargo_bin_cmd!("trit")
            .args(["--compat", mode, "-c", "-", "-"])
            .assert()
            .failure();
    }
}

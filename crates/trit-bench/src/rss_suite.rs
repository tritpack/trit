//! isolated codec comparison with peak rss measurement.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::{Report, Sample};

pub fn generated() -> Vec<Sample> {
    let mut samples = crate::fixtures(16 << 10);
    samples.push(Sample {
        name: "generated/mixed".into(),
        data: crate::multi_chunk(10 * (64 << 10)),
    });
    samples
}

const CATEGORIES: [&str; 4] = ["text/code", "mixed", "binary", "overall"];

fn category(name: &str) -> usize {
    match name {
        "generated/text" => return 0,
        "generated/mixed" | "generated/multi-chunk" | crate::MULTI_CHUNK_NAME => return 1,
        _ => {}
    }
    match Path::new(name)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("txt" | "html" | "c" | "lsp" | "1" | "rs" | "md" | "json" | "log") => 0,
        Some("xls") => 1,
        _ => 2,
    }
}

#[derive(Clone, Copy)]
enum Timer {
    Linux,
    Mac,
}

impl Timer {
    fn platform() -> io::Result<Self> {
        match std::env::consts::OS {
            "linux" => Ok(Self::Linux),
            "macos" => Ok(Self::Mac),
            _ => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the rss suite requires linux or macos",
            )),
        }
    }

    fn flag(self) -> &'static str {
        match self {
            Self::Linux => "-v",
            Self::Mac => "-l",
        }
    }

    fn rss_mib(self, stderr: &str) -> io::Result<f64> {
        let rss = stderr.lines().rev().find_map(|line| {
            let line = line.trim();
            match self {
                Self::Linux => line.strip_prefix("Maximum resident set size (kbytes):"),
                Self::Mac => line.strip_suffix("maximum resident set size"),
            }?
            .trim()
            .parse::<u64>()
            .ok()
        });
        let rss = rss.ok_or_else(|| io::Error::other("missing peak rss from /usr/bin/time"))?;
        Ok(rss as f64
            / match self {
                Self::Linux => 1024.0,
                Self::Mac => 1048576.0,
            })
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = std::path::absolute(std::env::temp_dir())?;
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        for _ in 0..64 {
            let path = parent.join(format!(
                "trit-bench-rss-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::other(
            "could not create an rss suite scratch directory",
        ))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn is_executable(path: &Path) -> bool {
    let Ok(meta) = path.metadata() else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    meta.is_file()
}

fn on_path(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH")
        .into_iter()
        .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>())
        .map(|dir| dir.join(name))
        .find(|path| is_executable(path))
}

fn resolve_trit(explicit: Option<&Path>) -> io::Result<PathBuf> {
    let path = if let Some(path) = explicit {
        path.to_owned()
    } else {
        let sibling = std::env::current_exe()?.with_file_name("trit");
        if is_executable(&sibling) {
            sibling
        } else {
            on_path("trit").ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "trit not found; pass --trit-bin path",
                )
            })?
        }
    };
    if !is_executable(&path) {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("trit executable not found: {}", path.display()),
        ));
    }
    std::path::absolute(path)
}

#[derive(Clone, Copy)]
enum Codec {
    Trit(Option<&'static str>),
    Zstd(&'static str),
    Xz(&'static str),
}

#[derive(Clone, Copy, Default)]
struct Measurement {
    elapsed: Duration,
    peak_mib: f64,
}

impl Codec {
    fn run(
        self,
        timer: Timer,
        bin: &Path,
        threads: usize,
        encode: bool,
        input: &Path,
        output: &Path,
    ) -> io::Result<Measurement> {
        let mut cmd = Command::new("/usr/bin/time");
        cmd.arg(timer.flag())
            .arg(bin)
            .env("LC_ALL", "C")
            .stdin(Stdio::null())
            .stdout(Stdio::null());
        match self {
            Self::Trit(mode) => {
                if let (true, Some(mode)) = (encode, mode) {
                    cmd.arg(mode);
                }
                cmd.arg("--threads")
                    .arg(threads.to_string())
                    .arg(if encode { "-c" } else { "-d" })
                    .arg(input)
                    .arg(output);
            }
            Self::Zstd(level) => {
                if encode {
                    cmd.args([level, "--single-thread"]);
                } else {
                    cmd.arg("-d");
                }
                cmd.env_remove("ZSTD_CLEVEL")
                    .env_remove("ZSTD_NBTHREADS")
                    .args(["-q", "-f", "-o"])
                    .arg(output)
                    .arg(input);
            }
            Self::Xz(level) => {
                cmd.env_remove("XZ_DEFAULTS")
                    .env_remove("XZ_OPT")
                    .args(["-T1", if encode { level } else { "-d" }, "-c"])
                    .arg(input)
                    .stdout(File::create(output)?);
            }
        }
        let start = Instant::now();
        let result = cmd.output().map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("could not run /usr/bin/time: {error}"),
            )
        })?;
        let elapsed = start.elapsed();
        let stderr = String::from_utf8_lossy(&result.stderr);
        if !result.status.success() {
            return Err(io::Error::other(format!(
                "process exited with {}: {}",
                result.status,
                stderr.trim()
            )));
        }
        Ok(Measurement {
            elapsed,
            peak_mib: timer.rss_mib(&stderr)?,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Totals {
    raw: u64,
    packed: u64,
    enc: Measurement,
    dec: Measurement,
    files: usize,
}

impl Totals {
    fn add(&mut self, other: Self) {
        self.raw += other.raw;
        self.packed += other.packed;
        self.enc.elapsed += other.enc.elapsed;
        self.dec.elapsed += other.dec.elapsed;
        self.enc.peak_mib = self.enc.peak_mib.max(other.enc.peak_mib);
        self.dec.peak_mib = self.dec.peak_mib.max(other.dec.peak_mib);
        self.files += other.files;
    }
}

fn measure_sample(
    timer: Timer,
    codec: Codec,
    bin: &Path,
    sample: &Sample,
    scratch: &Path,
    runs: usize,
    threads: usize,
) -> io::Result<Totals> {
    let input = scratch.join("input");
    let packed = scratch.join("archive");
    let output = scratch.join("restored");
    fs::write(&input, &sample.data)?;
    let mut size = None;
    let (mut enc, mut dec) = (Vec::new(), Vec::new());
    for _ in 0..runs {
        enc.push(codec.run(timer, bin, threads, true, &input, &packed)?);
        dec.push(codec.run(timer, bin, threads, false, &packed, &output)?);
        crate::verify(&sample.data, &fs::read(&output)?)?;
        let compressed = packed.metadata()?.len();
        if size
            .replace(compressed)
            .is_some_and(|last| compressed != last)
        {
            return Err(io::Error::other("non-deterministic compressed size"));
        }
        fs::remove_file(&packed)?;
        fs::remove_file(&output)?;
    }
    let summarize = |values: Vec<Measurement>| Measurement {
        elapsed: crate::median(&mut values.iter().map(|m| m.elapsed).collect::<Vec<_>>()),
        peak_mib: values.iter().map(|m| m.peak_mib).fold(0.0, f64::max),
    };
    Ok(Totals {
        raw: sample.data.len() as u64,
        packed: size.unwrap_or(0),
        enc: summarize(enc),
        dec: summarize(dec),
        files: 1,
    })
}

fn render(rows: &[Vec<(&str, Totals)>; 4], skipped: &[&str]) -> Report {
    let columns = [
        "category",
        "codec",
        "original bytes",
        "compressed bytes",
        "ratio",
        "encode mb/s",
        "decode mb/s",
        "encode peak rss mib",
        "decode peak rss mib",
    ];
    let mut report = Report {
        markdown: format!(
            "| {} |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
            columns.join(" | ")
        ),
        csv: format!("{}\n", columns.join(",")),
    };
    for (category, totals) in CATEGORIES.into_iter().zip(rows) {
        for &(codec, t) in totals {
            let ratio = if t.raw == 0 {
                "n/a".into()
            } else {
                format!("{:.4}", t.packed as f64 / t.raw as f64)
            };
            let speed = |time: Duration| {
                if time.is_zero() {
                    0.0
                } else {
                    t.raw as f64 / 1e6 / time.as_secs_f64()
                }
            };
            let fields = [
                category.into(),
                codec.into(),
                t.raw.to_string(),
                t.packed.to_string(),
                ratio,
                format!("{:.2}", speed(t.enc.elapsed)),
                format!("{:.2}", speed(t.dec.elapsed)),
                format!("{:.2}", t.enc.peak_mib),
                format!("{:.2}", t.dec.peak_mib),
            ];
            writeln!(report.markdown, "| {} |", fields.join(" | ")).unwrap();
            writeln!(report.csv, "{}", fields.join(",")).unwrap();
        }
    }
    if !skipped.is_empty() {
        writeln!(
            report.markdown,
            "\nskipped: {} not found on the executable search path.",
            skipped.join(", ")
        )
        .unwrap();
    }
    report
}

/// measure median end-to-end durations and maximum child peak rss.
/// report each nonempty category and the overall total for every available codec.
pub fn benchmark(
    samples: &[Sample],
    runs: usize,
    threads: usize,
    trit_bin: Option<&Path>,
) -> io::Result<Report> {
    if runs == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "runs must be positive",
        ));
    }
    let timer = Timer::platform()?;
    let trit = resolve_trit(trit_bin)?;
    let zstd = on_path("zstd").map(std::path::absolute).transpose()?;
    let xz = on_path("xz").map(std::path::absolute).transpose()?;
    let mut skipped = Vec::new();
    if zstd.is_none() {
        skipped.push("zstd");
    }
    if xz.is_none() {
        skipped.push("xz");
    }
    let scratch = Scratch::new()?;
    let mut rows = std::array::from_fn(|_| Vec::new());
    for (label, codec, bin) in [
        ("trit", Codec::Trit(None), Some(trit.as_path())),
        (
            "trit --baseline",
            Codec::Trit(Some("--baseline")),
            Some(&trit),
        ),
        ("trit --best", Codec::Trit(Some("--best")), Some(&trit)),
        ("zstd -3", Codec::Zstd("-3"), zstd.as_deref()),
        ("zstd -19", Codec::Zstd("-19"), zstd.as_deref()),
        ("xz -6", Codec::Xz("-6"), xz.as_deref()),
        ("xz -9e", Codec::Xz("-9e"), xz.as_deref()),
    ] {
        let Some(bin) = bin else { continue };
        let mut totals = [Totals::default(); 4];
        for sample in samples {
            let measured = measure_sample(timer, codec, bin, sample, &scratch.0, runs, threads)
                .map_err(|error| {
                    io::Error::new(error.kind(), format!("{label} on {}: {error}", sample.name))
                })?;
            totals[category(&sample.name)].add(measured);
            totals[3].add(measured);
        }
        for (rows, total) in rows.iter_mut().zip(totals) {
            if total.files > 0 {
                rows.push((label, total));
            }
        }
    }
    Ok(render(&rows, &skipped))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_canterbury_and_generated_samples() {
        for name in [
            "corpus/alice29.txt",
            "corpus/asyoulik.txt",
            "corpus/cp.html",
            "corpus/fields.c",
            "corpus/grammar.lsp",
            "corpus/lcet10.txt",
            "corpus/plrabn12.txt",
            "corpus/xargs.1",
            "corpus/code.RS",
            "corpus/readme.md",
            "corpus/data.json",
            "corpus/events.log",
            "generated/text",
        ] {
            assert_eq!(category(name), 0, "{name}");
        }
        for name in [
            "corpus/kennedy.xls",
            "generated/mixed",
            "generated/multi-chunk",
            crate::MULTI_CHUNK_NAME,
        ] {
            assert_eq!(category(name), 1, "{name}");
        }
        for name in [
            "corpus/ptt5",
            "corpus/sum",
            "corpus/example.bin",
            "corpus/example.exe",
            "corpus/unknown",
            "generated/random",
            "generated/zero",
            "generated/repeat",
            "generated/one-byte",
            "generated/empty",
        ] {
            assert_eq!(category(name), 2, "{name}");
        }
        let mut categories: Vec<_> = generated().iter().map(|s| category(&s.name)).collect();
        categories.sort_unstable();
        categories.dedup();
        assert_eq!(categories, [0, 1, 2]);
    }

    #[test]
    fn parses_linux_and_macos_peak_rss() {
        assert_eq!(
            Timer::Linux
                .rss_mib("\tMaximum resident set size (kbytes): 1536\n\tAverage resident set size (kbytes): 0\n")
                .unwrap(),
            1.5
        );
        assert_eq!(
            Timer::Mac
                .rss_mib("        0.01 real         0.00 user         0.01 sys\n  1572864  maximum resident set size\n       0  average shared memory size")
                .unwrap(),
            1.5
        );
        assert!(
            Timer::Linux
                .rss_mib("Maximum resident set size (kbytes): invalid")
                .is_err()
        );
        assert!(Timer::Mac.rss_mib("no measurement").is_err());
    }

    #[test]
    fn formats_totals_in_both_reports() {
        let first = Totals {
            raw: 1_000_000,
            packed: 250_000,
            enc: Measurement {
                elapsed: Duration::from_secs(1),
                peak_mib: 4.0,
            },
            dec: Measurement {
                elapsed: Duration::from_millis(500),
                peak_mib: 3.0,
            },
            files: 1,
        };
        let empty = Totals {
            packed: 100,
            enc: Measurement {
                elapsed: Duration::from_secs(1),
                peak_mib: 2.0,
            },
            dec: Measurement {
                elapsed: Duration::from_millis(500),
                peak_mib: 5.0,
            },
            files: 1,
            ..Totals::default()
        };
        let mut overall = first;
        overall.add(empty);
        let report = render(
            &[
                vec![("trit", first)],
                vec![],
                vec![("trit", empty)],
                vec![("trit", overall)],
            ],
            &["xz"],
        );
        assert!(report.markdown.contains(
            "| text/code | trit | 1000000 | 250000 | 0.2500 | 1.00 | 2.00 | 4.00 | 3.00 |"
        ));
        assert!(report.markdown.contains("skipped: xz not found"));
        assert!(report.csv.starts_with("category,codec,original bytes,compressed bytes,ratio,encode mb/s,decode mb/s,encode peak rss mib,decode peak rss mib\n"));
        assert!(
            report
                .csv
                .contains("binary,trit,0,100,n/a,0.00,0.00,2.00,5.00\n")
        );
        assert!(
            report
                .csv
                .ends_with("overall,trit,1000000,250100,0.2501,0.50,1.00,4.00,5.00\n")
        );
    }

    #[test]
    fn rejects_zero_runs() {
        assert_eq!(
            benchmark(&[], 0, 1, None).err().unwrap().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn suite_round_trips_tiny_files_and_rejects_failed_children() {
        use std::os::unix::fs::PermissionsExt;

        let scratch = Scratch::new().unwrap();
        let fake_trit = scratch.0.join("trit test");
        fs::write(
            &fake_trit,
            "#!/bin/sh\ncase \"$1\" in --baseline|--best) shift;; esac\n\
             [ \"$1\" = --threads ] && [ \"$2\" = 1 ] && [ ! -e \"$5\" ] || exit 1\n\
             case \"$3\" in -c|-d) /bin/cp \"$4\" \"$5\";; *) exit 1;; esac\n",
        )
        .unwrap();
        fs::set_permissions(&fake_trit, fs::Permissions::from_mode(0o700)).unwrap();
        let samples = [
            Sample {
                name: "generated/text".into(),
                data: b"tiny text fixture\n".to_vec(),
            },
            Sample {
                name: "generated/mixed".into(),
                data: b"n\0\xff".to_vec(),
            },
            Sample {
                name: "generated/empty".into(),
                data: vec![],
            },
        ];
        let report = benchmark(&samples, 2, 1, Some(&fake_trit)).unwrap();
        for label in ["trit", "trit --baseline", "trit --best"] {
            assert!(
                report
                    .csv
                    .contains(&format!("text/code,{label},18,18,1.0000"))
            );
            assert!(report.csv.contains(&format!("mixed,{label},3,3,1.0000")));
            assert!(report.csv.contains(&format!("binary,{label},0,0,n/a")));
            assert!(
                report
                    .csv
                    .contains(&format!("overall,{label},21,21,1.0000"))
            );
        }
        assert_eq!(
            benchmark(&samples, 1, 1, Some(&scratch.0.join("missing")))
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::NotFound
        );
        let error = benchmark(&samples, 1, 1, Some(Path::new("/usr/bin/false")))
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("trit on generated/text: process exited"),
            "{error}"
        );
    }
}

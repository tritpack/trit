//! Single-threaded in-process codec comparison; see README.md.
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

pub struct Sample {
    pub name: String,
    pub data: Vec<u8>,
}

pub fn generated() -> Vec<Sample> {
    fixtures(1 << 20)
}

fn fixtures(size: usize) -> Vec<Sample> {
    let mut seed = 0x6a09_e667u32;
    let random = (0..size)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    [
        ("empty", vec![]),
        ("one-byte", vec![0xff]),
        ("random", random),
        ("zero", vec![0; size]),
        ("repeat", b"abcd".repeat(size / 16)),
        (
            "text",
            "trit: bit-exact round trips. Καλημέρα!\n"
                .repeat(128)
                .into_bytes(),
        ),
    ]
    .into_iter()
    .map(|(name, data)| Sample {
        name: format!("generated/{name}"),
        data,
    })
    .collect()
}

pub fn load_corpus(dir: &Path) -> io::Result<Vec<Sample>> {
    let mut entries = std::fs::read_dir(dir)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    entries
        .into_iter()
        .map(|e| {
            if !e.file_type()?.is_file() {
                return Err(io::Error::other("corpus must contain only regular files"));
            }
            Ok(Sample {
                name: format!("corpus/{}", e.file_name().to_string_lossy()),
                data: std::fs::read(e.path())?,
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Codec {
    Trit,
    Zstd(i32),
    Xz(u32),
}
impl Codec {
    fn name(self) -> &'static str {
        match self {
            Self::Trit => "trit",
            Self::Zstd(3) => "zstd -3",
            Self::Zstd(_) => "zstd -19",
            Self::Xz(6) => "xz -6",
            Self::Xz(_) => "xz -9",
        }
    }
    fn compress(self, input: &[u8]) -> io::Result<Vec<u8>> {
        match self {
            Self::Trit => {
                let mut out = Vec::new();
                trit_core::compress(input, &mut out)?;
                Ok(out)
            }
            Self::Zstd(level) => zstd::stream::encode_all(input, level),
            Self::Xz(level) => {
                let mut enc = xz2::write::XzEncoder::new(Vec::new(), level);
                enc.write_all(input)?;
                enc.finish()
            }
        }
    }
    fn decompress(self, input: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        match self {
            Self::Trit => trit_core::decompress(input, &mut out)?,
            Self::Zstd(_) => return zstd::stream::decode_all(input),
            Self::Xz(_) => {
                xz2::read::XzDecoder::new(input).read_to_end(&mut out)?;
            }
        }
        Ok(out)
    }
}

pub struct Report {
    pub markdown: String,
    pub csv: String,
}
fn median(values: &mut [Duration]) -> Duration {
    values.sort_unstable();
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2
    } else {
        values[mid]
    }
}
fn verify(expected: &[u8], actual: &[u8]) -> io::Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "round-trip mismatch",
        ))
    }
}
impl Report {
    fn row(&mut self, file: &str, codec: &str, sizes: (usize, usize), times: (Duration, Duration)) {
        let (raw, packed) = sizes;
        let ratio = if raw == 0 {
            "N/A".into()
        } else {
            format!("{:.4}", packed as f64 / raw as f64)
        };
        let speed = |t: Duration| {
            if t.is_zero() {
                0.0
            } else {
                raw as f64 / 1e6 / t.as_secs_f64()
            }
        };
        let safe = file
            .replace('&', "&amp;")
            .replace('|', "&#124;")
            .replace(['\n', '\r'], " ");
        writeln!(
            self.markdown,
            "| {safe} | {codec} | {raw} | {packed} | {ratio} | {:.2} | {:.2} |",
            speed(times.0),
            speed(times.1)
        )
        .unwrap();
        writeln!(
            self.csv,
            "\"{}\",{codec},{raw},{packed},{ratio},{:.2},{:.2}",
            file.replace('"', "\"\""),
            speed(times.0),
            speed(times.1)
        )
        .unwrap();
    }
}

/// Warm up once, then independently median compression and decompression times.
/// Totals sum per-file medians; MB/s uses decimal MB of original data.
pub fn benchmark(samples: &[Sample], runs: usize) -> io::Result<Report> {
    if runs == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "runs must be positive",
        ));
    }
    let mut report = Report {
        markdown: "| File | Codec | Original bytes | Compressed bytes | Ratio (compressed/original) | Compress MB/s | Decompress MB/s |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |\n".into(),
        csv: "file,codec,original_bytes,compressed_bytes,ratio_compressed_over_original,compress_MB_s,decompress_MB_s\n".into(),
    };
    for codec in [
        Codec::Trit,
        Codec::Zstd(3),
        Codec::Zstd(19),
        Codec::Xz(6),
        Codec::Xz(9),
    ] {
        let (mut raw, mut packed, mut enc_total, mut dec_total) =
            (0, 0, Duration::ZERO, Duration::ZERO);
        for sample in samples {
            let warm = codec.compress(&sample.data)?;
            verify(&sample.data, &codec.decompress(&warm)?)?;
            let mut enc = Vec::with_capacity(runs);
            let mut dec = Vec::with_capacity(runs);
            for _ in 0..runs {
                let start = Instant::now();
                let compressed = codec.compress(std::hint::black_box(&sample.data))?;
                enc.push(start.elapsed());
                let start = Instant::now();
                let restored = codec.decompress(std::hint::black_box(&compressed))?;
                dec.push(start.elapsed());
                verify(&sample.data, &restored)?;
                if compressed.len() != warm.len() {
                    return Err(io::Error::other("non-deterministic compressed size"));
                }
            }
            let times = (median(&mut enc), median(&mut dec));
            report.row(
                &sample.name,
                codec.name(),
                (sample.data.len(), warm.len()),
                times,
            );
            raw += sample.data.len();
            packed += warm.len();
            enc_total += times.0;
            dec_total += times.1;
        }
        report.row("TOTAL", codec.name(), (raw, packed), (enc_total, dec_total));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generated_round_trips_and_reports() {
        let report = benchmark(&fixtures(4096), 1).unwrap();
        assert_eq!(report.markdown.lines().count(), 37);
        assert_eq!(report.csv.lines().count(), 36);
        assert_eq!(report.markdown.matches("| TOTAL |").count(), 5);
        assert_eq!(report.markdown.matches("| N/A |").count(), 5);
        assert!(report.csv.contains("ratio_compressed_over_original"));
    }
    #[test]
    fn empty_and_errors() {
        assert_eq!(benchmark(&[], 1).unwrap().markdown.lines().count(), 7);
        assert!(benchmark(&[], 0).is_err());
        assert!(verify(b"a", b"b").is_err());
        for codec in [Codec::Trit, Codec::Zstd(3), Codec::Xz(6)] {
            assert!(codec.decompress(b"invalid").is_err());
        }
    }
}

//! In-process codec comparison; see README.md.
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

pub mod rss_suite;

pub struct Sample {
    pub name: String,
    pub data: Vec<u8>,
}

pub fn generated() -> Vec<Sample> {
    let mut samples = fixtures(1 << 20);
    samples.push(Sample {
        name: MULTI_CHUNK_NAME.into(),
        data: multi_chunk(MULTI_CHUNK_LEN),
    });
    samples
}

/// Measures trit thread scaling only, so slow baselines skip it.
pub const MULTI_CHUNK_NAME: &str = "generated/multi-chunk-32m";

/// Eight full 4 MiB chunks, so every thread of an 8-core run gets one.
pub const MULTI_CHUNK_LEN: usize = 32 << 20;

/// Seeded mixed content: 64 KiB blocks of word text, fixed-width records and
/// random bytes, in a 6:3:1 rotation.
pub fn multi_chunk(len: usize) -> Vec<u8> {
    const WORDS: [&str; 24] = [
        "the",
        "chunk",
        "model",
        "predicts",
        "every",
        "bit",
        "of",
        "trit",
        "and",
        "rANS",
        "codes",
        "it",
        "with",
        "a",
        "mixer",
        "over",
        "order",
        "two",
        "match",
        "lengths",
        "Καλημέρα",
        "archive",
        "stream",
        "byte",
    ];
    let mut seed = 0xbb67_ae85u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut data = Vec::with_capacity(len + 64);
    let mut block = 0u32;
    while data.len() < len {
        let end = (data.len() + (64 << 10)).min(len);
        let mut record = 0u32;
        while data.len() < end {
            match block % 10 {
                0..=5 => {
                    let r = next();
                    data.extend_from_slice(WORDS[r as usize % WORDS.len()].as_bytes());
                    data.push(if r >> 28 == 0 { b'\n' } else { b' ' });
                }
                6..=8 => {
                    record += 1;
                    data.extend_from_slice(&record.to_le_bytes());
                    data.extend_from_slice(&(next() & 0x0f0f).to_le_bytes());
                    data.extend_from_slice(b"rec\0");
                }
                _ => data.extend_from_slice(&next().to_le_bytes()),
            }
        }
        data.truncate(end);
        block += 1;
    }
    data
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
    /// v1.1 baseline with this many threads; 1 is sequential.
    TritBaseline(usize),
    Trit(usize),
    TritSsm,
    Zstd(i32),
    Xz(u32),
    Zpaq(&'static str),
}
impl Codec {
    fn name(self) -> String {
        match self {
            Self::TritBaseline(1) => "trit --baseline".into(),
            Self::TritBaseline(threads) => format!("trit --baseline --threads {threads}"),
            Self::Trit(1) => "trit".into(),
            Self::Trit(threads) => format!("trit --threads {threads}"),
            Self::TritSsm => "trit SSM (CPU smoke)".into(),
            Self::Zstd(3) => "zstd -3".into(),
            Self::Zstd(_) => "zstd -19".into(),
            Self::Xz(6) => "xz -6".into(),
            Self::Xz(_) => "xz -9".into(),
            Self::Zpaq(_) => "zpaq -m5".into(),
        }
    }
    fn compress(self, input: &[u8], smoke: &trit_core::SsmWeights) -> io::Result<Vec<u8>> {
        match self {
            Self::TritBaseline(threads) => {
                let mut out = Vec::new();
                trit_core::compress_with_threads(
                    input,
                    &mut out,
                    trit_core::DEFAULT_CHUNK_LOG2,
                    threads,
                )?;
                Ok(out)
            }
            Self::Trit(threads) => {
                let mut out = Vec::new();
                trit_core::compress_default_with_threads(
                    input,
                    &mut out,
                    trit_core::DEFAULT_FAST_CHUNK_LOG2,
                    threads,
                )?;
                Ok(out)
            }
            Self::TritSsm => {
                let mut out = Vec::new();
                trit_core::compress_with_weights(
                    input,
                    &mut out,
                    trit_core::DEFAULT_CHUNK_LOG2,
                    1,
                    smoke,
                )?;
                Ok(out)
            }
            Self::Zstd(level) => zstd::stream::encode_all(input, level),
            Self::Xz(level) => {
                let mut enc = xz2::write::XzEncoder::new(Vec::new(), level);
                enc.write_all(input)?;
                enc.finish()
            }
            Self::Zpaq(method) => trit_bench_zpaq::compress(input, method),
        }
    }
    fn runs_on(self, sample: &Sample) -> bool {
        !matches!(self, Self::Zpaq(_) | Self::TritSsm) || sample.name != MULTI_CHUNK_NAME
    }
    fn decompress(self, input: &[u8], smoke: &trit_core::SsmWeights) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        match self {
            Self::Trit(threads) | Self::TritBaseline(threads) => {
                trit_core::decompress_with_threads(input, &mut out, threads)?;
            }
            Self::TritSsm => trit_core::decompress_with_weights(input, &mut out, 1, Some(smoke))?,
            Self::Zstd(_) => return zstd::stream::decode_all(input),
            Self::Zpaq(_) => return trit_bench_zpaq::decompress(input),
            Self::Xz(_) => {
                xz2::read::XzDecoder::new(input).read_to_end(&mut out)?;
            }
        }
        Ok(out)
    }
}

fn smoke_weights() -> io::Result<trit_core::SsmWeights> {
    trit_core::SsmWeights::parse(include_bytes!("../data/cpu-smoke.tssm")).map_err(io::Error::other)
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
/// `threads` above 1 adds multi-threaded rows for the fast and baseline codecs.
pub fn benchmark(samples: &[Sample], runs: usize, threads: usize) -> io::Result<Report> {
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
    let threaded = (threads > 1).then_some([Codec::Trit(threads), Codec::TritBaseline(threads)]);
    let codecs = [Codec::Trit(1), Codec::TritBaseline(1)]
        .into_iter()
        .chain(threaded.into_iter().flatten())
        .chain([
            Codec::TritSsm,
            Codec::Zstd(3),
            Codec::Zstd(19),
            Codec::Xz(6),
            Codec::Xz(9),
            Codec::Zpaq("5"),
        ]);
    let smoke = smoke_weights()?;
    for codec in codecs {
        let (mut raw, mut packed, mut enc_total, mut dec_total) =
            (0, 0, Duration::ZERO, Duration::ZERO);
        for sample in samples.iter().filter(|s| codec.runs_on(s)) {
            let warm = codec.compress(&sample.data, &smoke)?;
            verify(&sample.data, &codec.decompress(&warm, &smoke)?)?;
            let mut enc = Vec::with_capacity(runs);
            let mut dec = Vec::with_capacity(runs);
            for _ in 0..runs {
                let start = Instant::now();
                let compressed = codec.compress(std::hint::black_box(&sample.data), &smoke)?;
                enc.push(start.elapsed());
                let start = Instant::now();
                let restored = codec.decompress(std::hint::black_box(&compressed), &smoke)?;
                dec.push(start.elapsed());
                verify(&sample.data, &restored)?;
                if compressed.len() != warm.len() {
                    return Err(io::Error::other("non-deterministic compressed size"));
                }
            }
            let times = (median(&mut enc), median(&mut dec));
            report.row(
                &sample.name,
                &codec.name(),
                (sample.data.len(), warm.len()),
                times,
            );
            raw += sample.data.len();
            packed += warm.len();
            enc_total += times.0;
            dec_total += times.1;
        }
        report.row(
            "TOTAL",
            &codec.name(),
            (raw, packed),
            (enc_total, dec_total),
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generated_round_trips_and_reports() {
        let report = benchmark(&fixtures(4096), 1, 1).unwrap();
        assert_eq!(report.markdown.lines().count(), 58);
        assert_eq!(report.csv.lines().count(), 57);
        assert_eq!(report.markdown.matches("| TOTAL |").count(), 8);
        assert_eq!(report.markdown.matches("| N/A |").count(), 8);
        assert_eq!(report.markdown.matches("| trit |").count(), 7);
        assert_eq!(report.markdown.matches("| trit --baseline |").count(), 7);
        assert_eq!(report.markdown.matches("| zpaq -m5 |").count(), 7);
        assert_eq!(
            report.markdown.matches("| trit SSM (CPU smoke) |").count(),
            7
        );
        let report = benchmark(&fixtures(4096), 1, 3).unwrap();
        assert_eq!(report.markdown.matches("| TOTAL |").count(), 10);
        assert_eq!(report.markdown.matches("| trit --threads 3 |").count(), 7);
        assert_eq!(
            report
                .markdown
                .matches("| trit --baseline --threads 3 |")
                .count(),
            7
        );
        assert!(report.csv.contains("ratio_compressed_over_original"));
    }
    #[test]
    fn multi_chunk_sample_is_seeded_and_spans_chunks() {
        let data = multi_chunk(MULTI_CHUNK_LEN);
        assert_eq!(data.len(), 8 << trit_core::DEFAULT_CHUNK_LOG2);
        assert_eq!(multi_chunk(1 << 20), data[..1 << 20]);
        let mut archive = Vec::new();
        trit_core::compress(&data[..1 << 20], &mut archive).unwrap();
        assert!(archive.len() < data.len() / 8 / 2);
    }

    #[test]
    fn zpaq_skips_multi_chunk_sample() {
        let samples = [Sample {
            name: MULTI_CHUNK_NAME.into(),
            data: multi_chunk(1 << 12),
        }];
        let report = benchmark(&samples, 1, 1).unwrap();
        assert_eq!(report.markdown.matches(MULTI_CHUNK_NAME).count(), 6);
        assert!(
            report
                .markdown
                .contains("| generated/multi-chunk-32m | trit |")
        );
        assert!(report.markdown.contains("| TOTAL | zpaq -m5 | 0 | 0 |"));
        assert!(
            report
                .markdown
                .contains("| TOTAL | trit SSM (CPU smoke) | 0 | 0 |")
        );
    }

    #[test]
    fn empty_and_errors() {
        assert_eq!(benchmark(&[], 1, 1).unwrap().markdown.lines().count(), 10);
        assert!(benchmark(&[], 0, 1).is_err());
        assert!(verify(b"a", b"b").is_err());
        let smoke = smoke_weights().unwrap();
        for codec in [
            Codec::Trit(1),
            Codec::Trit(2),
            Codec::TritBaseline(1),
            Codec::TritBaseline(2),
            Codec::TritSsm,
            Codec::Zstd(3),
            Codec::Xz(6),
            Codec::Zpaq("5"),
        ] {
            assert!(codec.decompress(b"invalid", &smoke).is_err());
        }
    }
}

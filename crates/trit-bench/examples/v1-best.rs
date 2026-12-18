use std::{
    io,
    path::Path,
    time::{Duration, Instant},
};

use trit_bench::{MULTI_CHUNK_LEN, MULTI_CHUNK_NAME, Sample};
use trit_core::{BEST_WEIGHTS, DEFAULT_CHUNK_LOG2, DEFAULT_FAST_CHUNK_LOG2, SsmWeights};

#[derive(Clone, Copy)]
enum Mode {
    Default,
    FastDefault,
    V1Best,
    FastBest,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Default => "default (v1.0)",
            Self::FastDefault => "default (v1.3)",
            Self::V1Best => "--best (v1.0)",
            Self::FastBest => "--best (fast)",
        }
    }
}

fn pair(
    sample: &Sample,
    mode: Mode,
    threads: usize,
    weights: &SsmWeights,
) -> io::Result<(usize, Duration, Duration)> {
    let mut archive = Vec::new();
    let start = Instant::now();
    match mode {
        Mode::V1Best => trit_core::compress_with_weights(
            sample.data.as_slice(),
            &mut archive,
            DEFAULT_CHUNK_LOG2,
            threads,
            weights,
        )?,
        Mode::Default => trit_core::compress_with_threads(
            sample.data.as_slice(),
            &mut archive,
            DEFAULT_CHUNK_LOG2,
            threads,
        )?,
        Mode::FastDefault => trit_core::compress_fast_with_threads(
            sample.data.as_slice(),
            &mut archive,
            DEFAULT_FAST_CHUNK_LOG2,
            threads,
        )?,
        Mode::FastBest => trit_core::compress_best(
            sample.data.as_slice(),
            &mut archive,
            DEFAULT_CHUNK_LOG2,
            threads,
        )?,
    }
    let enc = start.elapsed();
    let mut restored = Vec::new();
    let start = Instant::now();
    let weights = matches!(mode, Mode::V1Best).then_some(weights);
    trit_core::decompress_with_bundled_weights(
        archive.as_slice(),
        &mut restored,
        threads,
        weights,
    )?;
    let dec = start.elapsed();
    if restored != sample.data {
        return Err(io::Error::other("round-trip mismatch"));
    }
    Ok((archive.len(), enc, dec))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: v1-best CORPUS_DIR [--fast-only | --current]";
    let corpus = args.next().ok_or(usage)?;
    let modes = match (args.next().as_deref(), args.next()) {
        (None, None) => [
            Mode::Default,
            Mode::V1Best,
            Mode::FastDefault,
            Mode::FastBest,
        ]
        .as_slice(),
        (Some("--fast-only"), None) => [Mode::FastBest].as_slice(),
        (Some("--current"), None) => [Mode::FastDefault, Mode::FastBest].as_slice(),
        _ => return Err(usage.into()),
    };
    let threads = std::thread::available_parallelism()?.get();
    let weights = SsmWeights::parse(BEST_WEIGHTS)?;
    let samples = trit_bench::load_corpus(Path::new(&corpus))?;
    let multi = Sample {
        name: MULTI_CHUNK_NAME.into(),
        data: trit_bench::multi_chunk(MULTI_CHUNK_LEN),
    };
    println!(
        "Threads: {threads}; chunk bytes: {} (v1.3 default), {} (other modes); one warm-up + one timed pair; MB = 1,000,000 bytes",
        1 << DEFAULT_FAST_CHUNK_LOG2,
        1 << DEFAULT_CHUNK_LOG2,
    );
    println!(
        "| File | Mode | Original bytes | Compressed bytes | Ratio | Encode MB/s | Decode MB/s |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: |");
    for &mode in modes {
        for (name, group) in [
            ("Canterbury total", samples.as_slice()),
            (MULTI_CHUNK_NAME, std::slice::from_ref(&multi)),
        ] {
            let (mut raw, mut packed, mut enc, mut dec) = (0, 0, Duration::ZERO, Duration::ZERO);
            for sample in group {
                eprintln!("{}: {}", mode.name(), sample.name);
                let warm = pair(sample, mode, threads, &weights)?;
                let timed = pair(sample, mode, threads, &weights)?;
                if warm.0 != timed.0 {
                    return Err("non-deterministic compressed size".into());
                }
                raw += sample.data.len();
                packed += timed.0;
                enc += timed.1;
                dec += timed.2;
            }
            println!(
                "| {name} | {} | {raw} | {packed} | {:.4} | {:.3} | {:.3} |",
                mode.name(),
                packed as f64 / raw as f64,
                raw as f64 / 1e6 / enc.as_secs_f64(),
                raw as f64 / 1e6 / dec.as_secs_f64()
            );
        }
    }
    Ok(())
}

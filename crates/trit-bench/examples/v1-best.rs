use std::{
    io,
    path::Path,
    time::{Duration, Instant},
};

use trit_bench::{MULTI_CHUNK_LEN, MULTI_CHUNK_NAME, Sample};
use trit_core::{BEST_WEIGHTS, DEFAULT_CHUNK_LOG2, SsmWeights};

fn pair(
    sample: &Sample,
    best: bool,
    threads: usize,
    weights: &SsmWeights,
) -> io::Result<(usize, Duration, Duration)> {
    let mut archive = Vec::new();
    let start = Instant::now();
    if best {
        trit_core::compress_with_weights(
            sample.data.as_slice(),
            &mut archive,
            DEFAULT_CHUNK_LOG2,
            threads,
            weights,
        )?;
    } else {
        trit_core::compress_with_threads(
            sample.data.as_slice(),
            &mut archive,
            DEFAULT_CHUNK_LOG2,
            threads,
        )?;
    }
    let enc = start.elapsed();
    let mut restored = Vec::new();
    let start = Instant::now();
    trit_core::decompress_with_weights(archive.as_slice(), &mut restored, threads, Some(weights))?;
    let dec = start.elapsed();
    if restored != sample.data {
        return Err(io::Error::other("round-trip mismatch"));
    }
    Ok((archive.len(), enc, dec))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let corpus = std::env::args().nth(1).ok_or("usage: v1-best CORPUS_DIR")?;
    let threads = std::thread::available_parallelism()?.get();
    let weights = SsmWeights::parse(BEST_WEIGHTS)?;
    let samples = trit_bench::load_corpus(Path::new(&corpus))?;
    let multi = Sample {
        name: MULTI_CHUNK_NAME.into(),
        data: trit_bench::multi_chunk(MULTI_CHUNK_LEN),
    };
    println!(
        "Threads: {threads}; chunk bytes: {}; one warm-up + one timed pair; MB = 1,000,000 bytes",
        1 << DEFAULT_CHUNK_LOG2
    );
    println!(
        "| File | Mode | Original bytes | Compressed bytes | Ratio | Encode MB/s | Decode MB/s |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: |");
    for best in [false, true] {
        for (name, group) in [
            ("Canterbury total", samples.as_slice()),
            (MULTI_CHUNK_NAME, std::slice::from_ref(&multi)),
        ] {
            let (mut raw, mut packed, mut enc, mut dec) = (0, 0, Duration::ZERO, Duration::ZERO);
            for sample in group {
                eprintln!("{}: {}", if best { "best" } else { "default" }, sample.name);
                let warm = pair(sample, best, threads, &weights)?;
                let timed = pair(sample, best, threads, &weights)?;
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
                if best { "--best" } else { "default" },
                packed as f64 / raw as f64,
                raw as f64 / 1e6 / enc.as_secs_f64(),
                raw as f64 / 1e6 / dec.as_secs_f64()
            );
        }
    }
    Ok(())
}

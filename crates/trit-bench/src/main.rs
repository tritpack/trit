use std::{io, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut runs = 5;
    let mut threads = None;
    let (mut corpus, mut md, mut csv) = (None, None, None);
    let (mut rss_suite, mut trit_bin) = (false, None);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            println!(
                "trit-bench [--runs n] [--threads n] [--corpus-dir dir] [--md path] [--csv path]\n\
                 trit-bench --rss-suite [--trit-bin path] [--runs n] [--threads n] [--corpus-dir dir] [--md path] [--csv path]"
            );
            return Ok(());
        }
        if arg == "--rss-suite" {
            rss_suite = true;
            continue;
        }
        if ![
            "--runs",
            "--threads",
            "--corpus-dir",
            "--md",
            "--csv",
            "--trit-bin",
        ]
        .contains(&arg.as_str())
        {
            return Err(io::Error::other(format!("unknown argument: {arg}")).into());
        }
        let value = args
            .next()
            .ok_or_else(|| io::Error::other(format!("missing value for {arg}")))?;
        match arg.as_str() {
            "--runs" => runs = value.parse()?,
            "--threads" => threads = Some(value.parse()?),
            "--corpus-dir" => corpus = Some(PathBuf::from(value)),
            "--md" => md = Some(PathBuf::from(value)),
            "--csv" => csv = Some(PathBuf::from(value)),
            "--trit-bin" => trit_bin = Some(PathBuf::from(value)),
            _ => unreachable!(),
        }
    }
    let report = if rss_suite {
        let samples = match corpus {
            Some(dir) => trit_bench::load_corpus(&dir)?,
            None => trit_bench::rss_suite::generated(),
        };
        trit_bench::rss_suite::benchmark(&samples, runs, threads.unwrap_or(1), trit_bin.as_deref())?
    } else {
        if trit_bin.is_some() {
            return Err(io::Error::other("--trit-bin requires --rss-suite").into());
        }
        let mut samples = trit_bench::generated();
        if let Some(dir) = corpus {
            samples.extend(trit_bench::load_corpus(&dir)?);
        }
        let threads =
            threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
        trit_bench::benchmark(&samples, runs, threads)?
    };
    print!("{}", report.markdown);
    if let Some(path) = md {
        std::fs::write(path, &report.markdown)?;
    }
    if let Some(path) = csv {
        std::fs::write(path, &report.csv)?;
    }
    Ok(())
}

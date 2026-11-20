use std::{io, path::PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut runs = 5;
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let (mut corpus, mut md, mut csv) = (None, None, None);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            println!(
                "trit-bench [--runs N] [--threads N] [--corpus-dir DIR] [--md PATH] [--csv PATH]"
            );
            return Ok(());
        }
        if !["--runs", "--threads", "--corpus-dir", "--md", "--csv"].contains(&arg.as_str()) {
            return Err(io::Error::other(format!("unknown argument: {arg}")).into());
        }
        let value = args
            .next()
            .ok_or_else(|| io::Error::other(format!("missing value for {arg}")))?;
        match arg.as_str() {
            "--runs" => runs = value.parse()?,
            "--threads" => threads = value.parse()?,
            "--corpus-dir" => corpus = Some(PathBuf::from(value)),
            "--md" => md = Some(PathBuf::from(value)),
            "--csv" => csv = Some(PathBuf::from(value)),
            _ => unreachable!(),
        }
    }
    let mut samples = trit_bench::generated();
    if let Some(dir) = corpus {
        samples.extend(trit_bench::load_corpus(&dir)?);
    }
    let report = trit_bench::benchmark(&samples, runs, threads)?;
    print!("{}", report.markdown);
    if let Some(path) = md {
        std::fs::write(path, &report.markdown)?;
    }
    if let Some(path) = csv {
        std::fs::write(path, &report.csv)?;
    }
    Ok(())
}

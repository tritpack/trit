use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::Parser;
use tempfile::NamedTempFile;
use trit_core::SsmWeights;

#[derive(Parser)]
#[command(version, about = "Write or read a .trit archive")]
#[command(group(clap::ArgGroup::new("mode").required(true).args(["compress", "decompress"])))]
struct Args {
    /// Write a .trit archive.
    #[arg(short = 'c', action = clap::ArgAction::Set, num_args = 2, value_names = ["IN", "OUT.TRIT"])]
    compress: Option<Vec<PathBuf>>,

    /// Extract a .trit archive.
    #[arg(short = 'd', action = clap::ArgAction::Set, num_args = 2, value_names = ["IN.TRIT", "OUT"])]
    decompress: Option<Vec<PathBuf>>,

    /// Chunks to process in parallel; 0 uses every core. Output is identical
    /// for every value.
    #[arg(long, value_name = "N", default_value_t = 0)]
    threads: usize,

    /// Try SSM mode when compressing, or provide the archive's model when decoding.
    #[arg(long, value_name = "FILE.TSSM")]
    weights: Option<PathBuf>,

    /// Try the embedded archival SSM model (slow). Conflicts with --weights.
    #[arg(long, conflicts_with = "weights")]
    best: bool,

    /// Use the v1.1 bit-level codec when compressing.
    #[arg(long, conflicts_with_all = ["best", "weights"])]
    baseline: bool,
}

fn main() -> ExitCode {
    let Args {
        compress,
        decompress,
        threads,
        weights,
        best,
        baseline,
    } = Args::parse();
    let encode = compress.is_some();
    let paths = compress.or(decompress).expect("clap requires a mode");
    let source = &paths[0];
    let destination = &paths[1];

    match run(
        encode,
        threads,
        source,
        destination,
        weights.as_deref(),
        best,
        baseline,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!(
                "trit: {} -> {}: {error}",
                source.display(),
                destination.display()
            );
            ExitCode::FAILURE
        }
    }
}

fn run(
    encode: bool,
    threads: usize,
    source: &Path,
    destination: &Path,
    weights: Option<&Path>,
    best: bool,
    baseline: bool,
) -> io::Result<()> {
    let input = BufReader::new(File::open(source)?);
    let weights = weights
        .map(|path| {
            let bytes = std::fs::read(path)?;
            SsmWeights::parse(&bytes).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid weights {}: {error}", path.display()),
                )
            })
        })
        .transpose()?;
    let weights = if weights.is_none() && (best || !encode) {
        Some(SsmWeights::parse(trit_core::BEST_WEIGHTS).map_err(io::Error::other)?)
    } else {
        weights
    };
    let directory = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = NamedTempFile::new_in(directory)?;
    {
        let mut output = BufWriter::new(temp.as_file_mut());
        match (encode, &weights) {
            (true, Some(weights)) => trit_core::compress_with_weights(
                input,
                &mut output,
                trit_core::DEFAULT_CHUNK_LOG2,
                threads,
                weights,
            )?,
            (true, None) if baseline => trit_core::compress_with_threads(
                input,
                &mut output,
                trit_core::DEFAULT_CHUNK_LOG2,
                threads,
            )?,
            (true, None) => trit_core::compress_fast_with_threads(
                input,
                &mut output,
                trit_core::DEFAULT_FAST_CHUNK_LOG2,
                threads,
            )?,
            (false, _) => {
                trit_core::decompress_with_weights(input, &mut output, threads, weights.as_ref())?;
            }
        }
        output.flush()?;
    }
    temp.persist_noclobber(destination)
        .map_err(|err| err.error)?;
    Ok(())
}

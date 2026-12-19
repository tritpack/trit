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

    /// Chunks to process in parallel; 0 uses every core. Defaults to 0
    /// unless --best, --weights, or --baseline is set (default 1).
    /// Output is identical for every value.
    #[arg(long, value_name = "N")]
    threads: Option<usize>,

    /// Try SSM mode when compressing, or provide the archive's model when decoding.
    #[arg(long, value_name = "FILE.TSSM")]
    weights: Option<PathBuf>,

    /// Try the embedded four-stream SSM model. Conflicts with --weights.
    #[arg(long, conflicts_with = "weights")]
    best: bool,

    /// Use the v1.1 bit-level codec when compressing.
    #[arg(long, conflicts_with_all = ["best", "weights"])]
    baseline: bool,
}

impl Args {
    fn resolved_threads(&self) -> usize {
        self.threads
            .unwrap_or(if self.best || self.baseline || self.weights.is_some() {
                1
            } else {
                0
            })
    }
}

fn main() -> ExitCode {
    let args = Args::parse();
    let threads = args.resolved_threads();
    let Args {
        compress,
        decompress,
        weights,
        best,
        baseline,
        ..
    } = args;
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
    let directory = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = NamedTempFile::new_in(directory)?;
    {
        let mut output = BufWriter::new(temp.as_file_mut());
        match (encode, best, &weights) {
            (true, true, _) => trit_core::compress_best(
                input,
                &mut output,
                trit_core::DEFAULT_CHUNK_LOG2,
                threads,
            )?,
            (true, false, Some(weights)) => trit_core::compress_with_weights(
                input,
                &mut output,
                trit_core::DEFAULT_CHUNK_LOG2,
                threads,
                weights,
            )?,
            (true, false, None) if baseline => trit_core::compress_with_threads(
                input,
                &mut output,
                trit_core::DEFAULT_CHUNK_LOG2,
                threads,
            )?,
            (true, false, None) => trit_core::compress_fast_with_threads(
                input,
                &mut output,
                trit_core::DEFAULT_FAST_CHUNK_LOG2,
                threads,
            )?,
            (false, _, _) => {
                trit_core::decompress_with_bundled_weights(
                    input,
                    &mut output,
                    threads,
                    weights.as_ref(),
                )?;
            }
        }
        output.flush()?;
    }
    temp.persist_noclobber(destination)
        .map_err(|err| err.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_defaults_depend_on_the_selected_mode() {
        for (flags, expected) in [
            (&["-c", "in", "out"][..], 0),
            (&["-d", "in", "out"], 0),
            (&["--best", "-c", "in", "out"], 1),
            (&["--baseline", "-c", "in", "out"], 1),
            (&["--weights", "model", "-c", "in", "out"], 1),
            (&["--weights", "model", "-d", "in", "out"], 1),
        ] {
            let args =
                Args::try_parse_from(["trit"].into_iter().chain(flags.iter().copied())).unwrap();
            assert_eq!(args.resolved_threads(), expected, "{flags:?}");
        }
    }

    #[test]
    fn explicit_thread_counts_override_the_mode_default() {
        let args =
            Args::try_parse_from(["trit", "--best", "--threads", "0", "-c", "in", "out"]).unwrap();
        assert_eq!(args.resolved_threads(), 0);
        let args = Args::try_parse_from(["trit", "--threads", "4", "-c", "in", "out"]).unwrap();
        assert_eq!(args.resolved_threads(), 4);
    }
}

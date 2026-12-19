use std::{
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, IsTerminal, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

use clap::Parser;
use tempfile::NamedTempFile;
use trit_core::SsmWeights;

#[derive(Parser)]
#[command(
    version,
    about = "compress or extract .trit archives",
    disable_help_flag = true,
    disable_version_flag = true,
    arg(clap::Arg::new("help").short('h').long("help").action(clap::ArgAction::Help).help("show help")),
    arg(clap::Arg::new("version").short('V').long("version").action(clap::ArgAction::Version).help("show version")),
    help_template = "{about-with-newline}\nusage: {usage}\n\noptions:\n{options}{after-help}",
    after_help = "use '-' for stdin or stdout; redirect stdout away from the terminal.\nexample: tar cf - dir | trit -c - - > dir.tar.trit\nfile output is published only on success; stdout can contain partial output on error."
)]
#[command(group(clap::ArgGroup::new("mode").required(true).args(["compress", "decompress"])))]
struct Args {
    /// compress using the fast everyday mode by default
    #[arg(short = 'c', action = clap::ArgAction::Set, num_args = 2, value_names = ["IN", "OUT.TRIT"])]
    compress: Option<Vec<PathBuf>>,

    /// extract a .trit archive
    #[arg(short = 'd', action = clap::ArgAction::Set, num_args = 2, value_names = ["IN.TRIT", "OUT"])]
    decompress: Option<Vec<PathBuf>>,

    /// chunks to process in parallel; 0 uses every core. defaults to 0
    /// unless --best, --weights, or --baseline is set (default 1).
    /// output is identical for every value.
    #[arg(long, value_name = "N")]
    threads: Option<usize>,

    /// try an external model when compressing or supply it when extracting
    #[arg(long, value_name = "FILE.TSSM")]
    weights: Option<PathBuf>,

    /// use the slower archival mode for better compression
    #[arg(long, conflicts_with = "weights")]
    best: bool,

    /// use the v1.1 bit-level codec when compressing
    #[arg(long, conflicts_with_all = ["best", "weights"])]
    baseline: bool,

    /// report byte sizes, compressed/original ratio, and speed on stderr
    #[arg(short = 'v', long)]
    stats: bool,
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
    let paths = args
        .compress
        .as_ref()
        .or(args.decompress.as_ref())
        .expect("clap requires a mode");
    let source = &paths[0];
    let destination = &paths[1];

    match run(&args, source, destination) {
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

fn run(args: &Args, source: &Path, destination: &Path) -> io::Result<()> {
    let started = Instant::now();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let to_stdout = destination.as_os_str() == "-";
    if to_stdout && stdout.is_terminal() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing to write to a terminal; redirect stdout or specify an output file",
        ));
    }

    let mut input: Box<dyn Read> = if source.as_os_str() == "-" {
        let mut input = stdin.lock();
        if args.decompress.is_some() && input.fill_buf()?.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "empty input; expected a .trit archive",
            ));
        }
        Box::new(input)
    } else {
        let file = File::open(source).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                io::Error::new(error.kind(), "input file not found")
            } else {
                error
            }
        })?;
        Box::new(BufReader::new(file))
    };
    let weights = args
        .weights
        .as_deref()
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
    let (read, written) = if to_stdout {
        transfer(args, &mut input, stdout.lock(), weights.as_ref())?
    } else {
        let directory = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut temp = NamedTempFile::new_in(directory)?;
        let sizes = transfer(args, &mut input, temp.as_file_mut(), weights.as_ref())?;
        temp.persist_noclobber(destination)
            .map_err(|err| match err.error.kind() {
                io::ErrorKind::AlreadyExists => {
                    io::Error::new(err.error.kind(), "output file already exists")
                }
                _ => err.error,
            })?;
        sizes
    };
    if args.stats {
        let (original, compressed) = if args.compress.is_some() {
            (read, written)
        } else {
            (written, read)
        };
        let ratio = if original == 0 {
            "n/a".to_owned()
        } else {
            format!("{:.2}%", 100.0 * compressed as f64 / original as f64)
        };
        let seconds = started.elapsed().as_secs_f64().max(1e-9);
        let speed = original as f64 / (seconds * 1_000_000.0);
        eprintln!(
            "original: {original} bytes, compressed: {compressed} bytes, ratio: {ratio}, speed: {speed:.2} MB/s"
        );
    }
    Ok(())
}

fn transfer(
    args: &Args,
    input: impl Read,
    output: impl Write,
    weights: Option<&SsmWeights>,
) -> io::Result<(u64, u64)> {
    let mut input = Counted::new(input);
    let mut output = Counted::new(BufWriter::new(output));
    let threads = args.resolved_threads();
    match (args.compress.is_some(), args.best, weights) {
        (true, true, _) => trit_core::compress_best(
            &mut input,
            &mut output,
            trit_core::DEFAULT_CHUNK_LOG2,
            threads,
        )?,
        (true, false, Some(weights)) => trit_core::compress_with_weights(
            &mut input,
            &mut output,
            trit_core::DEFAULT_CHUNK_LOG2,
            threads,
            weights,
        )?,
        (true, false, None) if args.baseline => trit_core::compress_with_threads(
            &mut input,
            &mut output,
            trit_core::DEFAULT_CHUNK_LOG2,
            threads,
        )?,
        (true, false, None) => trit_core::compress_fast_with_threads(
            &mut input,
            &mut output,
            trit_core::DEFAULT_FAST_CHUNK_LOG2,
            threads,
        )?,
        (false, _, _) => {
            trit_core::decompress_with_bundled_weights(&mut input, &mut output, threads, weights)?;
        }
    }
    output.flush()?;
    Ok((input.bytes, output.bytes))
}

struct Counted<T> {
    inner: T,
    bytes: u64,
}

impl<T> Counted<T> {
    fn new(inner: T) -> Self {
        Self { inner, bytes: 0 }
    }
}

impl<T: Read> Read for Counted<T> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let bytes = self.inner.read(buf)?;
        self.bytes += bytes as u64;
        Ok(bytes)
    }
}

impl<T: Write> Write for Counted<T> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let bytes = self.inner.write(buf)?;
        self.bytes += bytes as u64;
        Ok(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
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

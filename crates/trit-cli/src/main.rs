use std::{
    fs::File,
    io::{self, BufRead, BufReader, BufWriter, IsTerminal, Read, Seek, Write},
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
#[command(group(clap::ArgGroup::new("mode").required(true).args(["compress", "decompress", "test", "list", "benchmark"])))]
struct Args {
    /// compress using the fast everyday mode by default
    #[arg(short = 'c', action = clap::ArgAction::Set, num_args = 2, value_names = ["IN", "OUT.TRIT"])]
    compress: Option<Vec<PathBuf>>,

    /// extract a .trit archive
    #[arg(short = 'd', action = clap::ArgAction::Set, num_args = 2, value_names = ["IN.TRIT", "OUT"])]
    decompress: Option<Vec<PathBuf>>,

    /// verify the complete archive without extracting
    #[arg(short = 't', long, value_name = "ARCHIVE")]
    test: Option<PathBuf>,
    /// verify and list codec counts and sizes
    #[arg(short = 'l', long, value_name = "ARCHIVE")]
    list: Option<PathBuf>,
    /// time three verified round trips (one per codec) on a regular file
    #[arg(long, conflicts_with_all=["weights","progress","stats"])]
    benchmark: Option<PathBuf>,
    /// choose fast or best from a 64 KiB sample
    #[arg(long, requires="compress", conflicts_with_all=["best","baseline","weights","level"])]
    auto: bool,
    /// write fast format 1.6 for older readers
    #[arg(long, requires="compress", conflicts_with_all=["auto","best","baseline","weights","level6","level7","level8","level9"])]
    compat: bool,
    /// print machine-readable statistics
    #[arg(long, conflicts_with = "progress")]
    json: bool,
    /// periodically report input bytes on stderr
    #[arg(long, conflicts_with_all=["test","list"])]
    progress: bool,
    /// soft worker budget in MiB, e.g. 256M (not a hard RSS cap)
    #[arg(long, value_parser=parse_budget)]
    memory_limit: Option<usize>,
    /// fast 64 KiB
    #[arg(short='1', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level1: bool,
    /// fast 128 KiB
    #[arg(short='2', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level2: bool,
    /// fast 256 KiB
    #[arg(short='3', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level3: bool,
    /// fast 512 KiB
    #[arg(short='4', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level4: bool,
    /// fast 1 MiB (default)
    #[arg(short='5', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level5: bool,
    /// dense two-pass fast codec, 4 MiB
    #[arg(short='6', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level6: bool,
    /// baseline 1 MiB
    #[arg(short='7', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level7: bool,
    /// baseline 4 MiB
    #[arg(short='8', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level8: bool,
    /// best 4 MiB
    #[arg(short='9', group="level", requires="compress", conflicts_with_all=["weights","best","baseline"])]
    level9: bool,

    /// chunks to process in parallel; 0 uses every core (default 0, or 1 with
    /// --best, --weights, or --baseline).
    /// output is identical for every value.
    #[arg(long, value_name = "N")]
    threads: Option<usize>,

    /// try an external model when compressing or supply it when extracting
    #[arg(long, value_name = "FILE.TSSM")]
    weights: Option<PathBuf>,

    /// use the slower archival mode for better compression
    #[arg(long, requires = "compress", conflicts_with = "weights")]
    best: bool,

    /// use the v1.1 bit-level codec when compressing
    #[arg(long, requires="compress", conflicts_with_all = ["best", "weights"])]
    baseline: bool,

    /// report byte sizes, compressed/original ratio, and speed on stderr
    #[arg(short = 'v', long)]
    stats: bool,
}

fn parse_budget(s: &str) -> Result<usize, String> {
    s.strip_suffix('M')
        .unwrap_or(s)
        .parse::<usize>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| "expected a positive MiB budget such as 256M".into())
}

impl Args {
    fn chunk_log(&self) -> u8 {
        [
            self.level1,
            self.level2,
            self.level3,
            self.level4,
            self.level5,
            self.level6,
            self.level7,
            self.level8,
            self.level9,
        ]
        .iter()
        .position(|&b| b)
        .map(|i| [16, 17, 18, 19, 20, 22, 20, 22, 22][i])
        .unwrap_or(if self.best || self.baseline || self.weights.is_some() {
            22
        } else {
            20
        })
    }

    fn workers(&self) -> io::Result<usize> {
        let per_lane = if self.compress.is_none() {
            128
        } else if self.best || self.baseline || self.weights.is_some() {
            192
        } else {
            8 + (8usize << self.chunk_log()) / (1 << 20)
        };
        self.budget(self.resolved_threads(), per_lane)
    }

    fn budget(&self, n: usize, per_lane: usize) -> io::Result<usize> {
        let Some(mib) = self.memory_limit else {
            return Ok(n);
        };
        let limit = mib / per_lane;
        if limit == 0 {
            return Err(io::Error::other(format!(
                "allow at least {per_lane} MiB for one worker"
            )));
        }
        Ok(limit.min(if n == 0 {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            n
        }))
    }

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
    let mut args = Args::parse();
    args.best |= args.level9;
    args.baseline |= args.level7 || args.level8;
    if let Some(path) = &args.benchmark {
        return match benchmark(&args, path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("trit: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let (source, destination) = if let Some(path) = args.list.as_ref().or(args.test.as_ref()) {
        (path.as_path(), None)
    } else {
        let paths = args
            .compress
            .as_ref()
            .or(args.decompress.as_ref())
            .expect("clap requires a mode");
        (paths[0].as_path(), Some(paths[1].as_path()))
    };
    match run(&args, source, destination) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if let Some(path) = destination {
                eprintln!("trit: {} -> {}: {error}", source.display(), path.display());
            } else {
                eprintln!("trit: {}: {error}", source.display());
            }
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args, source: &Path, destination: Option<&Path>) -> io::Result<()> {
    let started = Instant::now();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let to_stdout = destination.is_some_and(|p| p.as_os_str() == "-");
    if to_stdout && stdout.is_terminal() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing to write to a terminal; redirect stdout or specify an output file",
        ));
    }

    let mut total = None;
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
        if args.progress {
            total = file
                .metadata()
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len());
        }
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
    if args.test.is_some() || args.list.is_some() {
        let mut reader = Counted::new(input);
        let info = trit_core::inspect(&mut reader, args.workers()?, weights.as_ref())?;
        let trit_core::ArchiveInfo {
            minor,
            max_chunk,
            original,
            stored,
            baseline,
            fast,
            ssm,
        } = info;
        let compressed = reader.bytes;
        if args.json {
            writeln!(
                stdout.lock(),
                r#"{{"verified":true,"format":"1.{minor}","max_chunk":{max_chunk},"original":{original},"compressed":{compressed},"stored":{stored},"baseline":{baseline},"fast":{fast},"ssm":{ssm}}}"#
            )?;
        } else if args.list.is_some() || args.stats {
            writeln!(
                stdout.lock(),
                "verified .trit 1.{minor}, max chunk {max_chunk} bytes\noriginal {original} bytes, compressed {compressed} bytes\nchunks: stored {stored}, baseline {baseline}, fast {fast}, ssm {ssm}"
            )?;
        } else {
            writeln!(stdout.lock(), "OK")?;
        }
        return Ok(());
    }
    let (read, written) = if to_stdout {
        transfer(args, total, &mut input, stdout.lock(), weights.as_ref())?
    } else {
        let destination = destination.expect("transfer requires destination");
        let directory = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut temp = NamedTempFile::new_in(directory)?;
        let sizes = transfer(
            args,
            total,
            &mut input,
            temp.as_file_mut(),
            weights.as_ref(),
        )?;
        temp.persist_noclobber(destination)
            .map_err(|err| match err.error.kind() {
                io::ErrorKind::AlreadyExists => {
                    io::Error::new(err.error.kind(), "output file already exists")
                }
                _ => err.error,
            })?;
        sizes
    };
    if args.progress {
        eprintln!("read {read} bytes (done)");
    }
    if args.stats || args.json {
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
        if args.json {
            let ratio = if original == 0 {
                "null".into()
            } else {
                (compressed as f64 / original as f64).to_string()
            };
            eprintln!(
                r#"{{"original":{original},"compressed":{compressed},"ratio":{ratio},"mb_s":{speed:.4}}}"#
            );
            return Ok(());
        }
        eprintln!(
            "original: {original} bytes, compressed: {compressed} bytes, ratio: {ratio}, speed: {speed:.2} MB/s"
        );
    }
    Ok(())
}

fn transfer(
    args: &Args,
    total: Option<u64>,
    input: impl Read,
    output: impl Write,
    weights: Option<&SsmWeights>,
) -> io::Result<(u64, u64)> {
    let mut input = Counted::new(input);
    input.progress = args.progress.then(|| Progress {
        start: Instant::now(),
        last: Instant::now(),
        total,
    });
    let mut sample = Vec::new();
    let mut best = args.best;
    if args.auto {
        input.by_ref().take(65536).read_to_end(&mut sample)?;
        let mut trial = Vec::new();
        trit_core::compress_default_with_threads(&sample[..], &mut trial, 16, 1)?;
        best = sample.len() >= 8192
            && trial.len() * 5 > sample.len()
            && trial.len() * 20 < sample.len() * 19
            && args.memory_limit.is_none_or(|mib| mib >= 192);
    }
    let mut stream = sample.as_slice().chain(&mut input);
    let log = if best { 22 } else { args.chunk_log() };
    let mut output = Counted::new(BufWriter::new(output));
    let threads = if args.auto && best {
        args.budget(args.threads.unwrap_or(1), 192)?
    } else {
        args.workers()?
    };
    match (args.compress.is_some(), best, weights) {
        (true, true, _) => trit_core::compress_best(&mut stream, &mut output, log, threads)?,
        (true, false, Some(weights)) => {
            trit_core::compress_with_weights(&mut stream, &mut output, log, threads, weights)?
        }
        (true, false, None) if args.baseline => {
            trit_core::compress_with_threads(&mut stream, &mut output, log, threads)?
        }
        (true, false, None) if args.compat => {
            trit_core::compress_fast_v2_with_threads(&mut stream, &mut output, log, threads)?
        }
        (true, false, None) if args.level6 => {
            trit_core::compress_dense(&mut stream, &mut output, log, threads)?
        }
        (true, false, None) => {
            trit_core::compress_default_with_threads(&mut stream, &mut output, log, threads)?
        }
        (false, _, _) => {
            trit_core::decompress_with_bundled_weights(&mut stream, &mut output, threads, weights)?;
        }
    }
    output.flush()?;
    Ok((input.bytes, output.bytes))
}

struct Progress {
    start: Instant,
    last: Instant,
    total: Option<u64>,
}

struct Counted<T> {
    inner: T,
    bytes: u64,
    progress: Option<Progress>,
}

impl<T> Counted<T> {
    fn new(inner: T) -> Self {
        Self {
            inner,
            bytes: 0,
            progress: None,
        }
    }
}

impl<T: Read> Read for Counted<T> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let bytes = self.inner.read(buf)?;
        self.bytes += bytes as u64;
        if let Some(t) = &mut self.progress
            && t.last.elapsed().as_millis() >= 500
        {
            if let Some(total) = t.total
                && self.bytes > 0
                && self.bytes < total
            {
                let fraction = self.bytes as f64 / total as f64;
                let eta = t.start.elapsed().as_secs_f64() * (1.0 - fraction) / fraction;
                eprintln!(
                    "read {:.1}% ({}/{total} bytes), estimated {:.0}s to read remaining input",
                    100.0 * fraction,
                    self.bytes,
                    eta
                );
            } else {
                eprintln!("read {} bytes", self.bytes);
            }
            t.last = Instant::now();
        }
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

fn benchmark(args: &Args, path: &Path) -> io::Result<()> {
    let mut source = File::open(path)?;
    if !source.metadata()?.is_file() {
        return Err(io::Error::other("benchmark requires a regular file"));
    }
    let threads = args.budget(args.threads.unwrap_or(1), 192)?;
    for mode in ["fast", "baseline", "best"] {
        source.rewind()?;
        let mut temp = tempfile::tempfile()?;
        let start = Instant::now();
        match mode {
            "fast" => {
                trit_core::compress_default_with_threads(&mut source, &mut temp, 20, threads)?
            }
            "baseline" => trit_core::compress_with_threads(&mut source, &mut temp, 22, threads)?,
            _ => trit_core::compress_best(&mut source, &mut temp, 22, threads)?,
        }
        let encode = start.elapsed().as_secs_f64().max(1e-9);
        let compressed = temp.stream_position()?;
        temp.rewind()?;
        let start = Instant::now();
        let info = trit_core::inspect(temp, threads, None)?;
        let decode = start.elapsed().as_secs_f64().max(1e-9);
        let original = info.original;
        let mb = original as f64 / 1e6;
        let (enc, dec, ssm) = (mb / encode, mb / decode, info.ssm);
        if args.json {
            writeln!(
                io::stdout(),
                r#"{{"mode":"{mode}","original":{original},"compressed":{compressed},"encode_mb_s":{enc:.4},"decode_mb_s":{dec:.4},"ssm_chunks":{ssm}}}"#
            )?;
        } else {
            writeln!(
                io::stdout(),
                "{mode}: {original} -> {compressed} bytes, encode {enc:.2} MB/s, decode {dec:.2} MB/s, {ssm} SSM chunks"
            )?;
        }
    }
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

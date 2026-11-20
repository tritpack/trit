use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::Parser;
use tempfile::NamedTempFile;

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

    /// Chunks to model in parallel; 0 uses every core. Output is identical
    /// for every value.
    #[arg(long, value_name = "N", default_value_t = 1)]
    threads: usize,
}

fn main() -> ExitCode {
    let Args {
        compress,
        decompress,
        threads,
    } = Args::parse();
    let encode = compress.is_some();
    let paths = compress.or(decompress).expect("clap requires a mode");
    let source = &paths[0];
    let destination = &paths[1];

    match run(encode, threads, source, destination) {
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

fn run(encode: bool, threads: usize, source: &Path, destination: &Path) -> io::Result<()> {
    let input = BufReader::new(File::open(source)?);
    let directory = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = NamedTempFile::new_in(directory)?;
    {
        let mut output = BufWriter::new(temp.as_file_mut());
        if encode {
            trit_core::compress_with_threads(
                input,
                &mut output,
                trit_core::DEFAULT_CHUNK_LOG2,
                threads,
            )?;
        } else {
            trit_core::decompress_with_threads(input, &mut output, threads)?;
        }
        output.flush()?;
    }
    temp.persist_noclobber(destination)
        .map_err(|err| err.error)?;
    Ok(())
}

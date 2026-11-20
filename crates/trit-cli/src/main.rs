use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::Parser;
use tempfile::NamedTempFile;

#[derive(Parser)]
#[command(version, about = "Write or read a stored .trit archive")]
#[command(group(clap::ArgGroup::new("mode").required(true).args(["compress", "decompress"])))]
struct Args {
    /// Write a .trit archive.
    #[arg(short = 'c', action = clap::ArgAction::Set, num_args = 2, value_names = ["IN", "OUT.TRIT"])]
    compress: Option<Vec<PathBuf>>,

    /// Extract a .trit archive.
    #[arg(short = 'd', action = clap::ArgAction::Set, num_args = 2, value_names = ["IN.TRIT", "OUT"])]
    decompress: Option<Vec<PathBuf>>,
}

fn main() -> ExitCode {
    let Args {
        compress,
        decompress,
    } = Args::parse();
    let encode = compress.is_some();
    let paths = compress.or(decompress).expect("clap requires a mode");
    let source = &paths[0];
    let destination = &paths[1];

    match run(encode, source, destination) {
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

fn run(encode: bool, source: &Path, destination: &Path) -> io::Result<()> {
    let input = BufReader::new(File::open(source)?);
    let directory = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut temp = NamedTempFile::new_in(directory)?;
    {
        let mut output = BufWriter::new(temp.as_file_mut());
        if encode {
            trit_core::compress(input, &mut output)?;
        } else {
            trit_core::decompress(input, &mut output)?;
        }
        output.flush()?;
    }
    temp.persist_noclobber(destination)
        .map_err(|err| err.error)?;
    Ok(())
}

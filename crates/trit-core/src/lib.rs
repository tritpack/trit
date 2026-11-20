//! Streaming reader and writer for .trit v1 archives.

mod modeled;

use std::io::{self, Read, Write};

use crc32c::crc32c;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use trit_ssm::BASELINE_MODEL_ID;

pub const DEFAULT_CHUNK_LOG2: u8 = 22;
pub const MAX_CHUNK_LOG2: u8 = 22;

const MAGIC: &[u8; 4] = b"TRIT";
const VERSION: [u8; 2] = [1, 1];
const HEADER_LEN: usize = 42;
const FRAME_FIELDS_LEN: usize = 9;
const STORED: u8 = 0;
const MODELED: u8 = 1;
const END: u8 = 0xff;

/// Writes a deterministic archive in independent chunks of up to 4 MiB.
pub fn compress(input: impl Read, output: impl Write) -> io::Result<()> {
    compress_with_chunk_log2(input, output, DEFAULT_CHUNK_LOG2)
}

/// Like [compress], with a maximum chunk size of `2^chunk_log2` bytes.
pub fn compress_with_chunk_log2(
    input: impl Read,
    output: impl Write,
    chunk_log2: u8,
) -> io::Result<()> {
    compress_with_threads(input, output, chunk_log2, 1)
}

/// Like [compress_with_chunk_log2], modeling up to `threads` chunks at once.
///
/// `threads == 0` uses one thread per available core. The archive is
/// byte-identical for every thread count. Each thread holds its own model
/// state and up to two chunk buffers.
pub fn compress_with_threads(
    mut input: impl Read,
    mut output: impl Write,
    chunk_log2: u8,
    threads: usize,
) -> io::Result<()> {
    let max_chunk = chunk_size(chunk_log2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid chunk_log2"))?;
    let mut workers = Workers::new(threads)?;

    let mut header = [0; HEADER_LEN];
    header[..4].copy_from_slice(MAGIC);
    header[4..6].copy_from_slice(&VERSION);
    header[8] = chunk_log2;
    header[9] = BASELINE_MODEL_ID.id;
    header[10..].copy_from_slice(&BASELINE_MODEL_ID.weights_hash);
    output.write_all(&header)?;
    output.write_all(&crc32c(&header).to_be_bytes())?;

    let mut jobs: Vec<EncodeJob> = Vec::new();
    let mut sha = Sha256::new();
    let mut total_len = 0;
    loop {
        let mut batch = 0;
        while batch < workers.width() {
            if jobs.len() == batch {
                jobs.push(EncodeJob::default());
            }
            let job = &mut jobs[batch];
            job.raw.resize(max_chunk, 0);
            let len = fill_chunk(&mut input, &mut job.raw)?;
            job.raw.truncate(len);
            if len == 0 {
                break;
            }
            batch += 1;
        }
        if batch == 0 {
            break;
        }

        workers.run(&mut jobs[..batch], |pipeline, job| {
            job.modeled = pipeline.encode(&job.raw);
        });

        for job in &jobs[..batch] {
            let payload = job.raw.as_slice();
            let len = payload.len();
            total_len = add_length(total_len, len)?;
            sha.update(payload);

            let (mode, encoded) = if job.modeled.len() < len {
                (MODELED, job.modeled.as_slice())
            } else {
                (STORED, payload)
            };

            let len_bytes = (len as u32).to_be_bytes();
            let mut frame = [0; 4 + FRAME_FIELDS_LEN];
            frame[..4].copy_from_slice(&len_bytes);
            frame[4] = mode;
            frame[5..9].copy_from_slice(&(encoded.len() as u32).to_be_bytes());
            frame[9..13].copy_from_slice(&crc32c(payload).to_be_bytes());
            output.write_all(&frame)?;
            output.write_all(encoded)?;
        }
        if batch < workers.width() {
            break;
        }
    }

    let mut trailer = [0; 41];
    trailer[0] = END;
    trailer[1..9].copy_from_slice(&total_len.to_be_bytes());
    trailer[9..].copy_from_slice(&sha.finalize());
    output.write_all(&trailer)
}

/// Reads and verifies one archive, rejecting any trailing bytes.
///
/// The writer can receive verified chunks before a later error. Use a
/// temporary destination if output must only become visible on success.
pub fn decompress(input: impl Read, output: impl Write) -> io::Result<()> {
    decompress_with_threads(input, output, 1)
}

/// Like [decompress], decoding up to `threads` chunks at once.
///
/// `threads == 0` uses one thread per available core. Output, error order and
/// the verified chunks written before an error match [decompress].
pub fn decompress_with_threads(
    mut input: impl Read,
    mut output: impl Write,
    threads: usize,
) -> io::Result<()> {
    let max_chunk = read_header(&mut input)?;
    let mut workers = Workers::new(threads)?;
    let mut jobs: Vec<DecodeJob> = Vec::new();
    let mut sha = Sha256::new();
    let mut total_len = 0;

    loop {
        let mut batch = 0;
        let mut stop = Ok(false);
        while batch < workers.width() {
            if jobs.len() == batch {
                jobs.push(DecodeJob::default());
            }
            match read_frame(&mut input, max_chunk, &mut jobs[batch]) {
                Ok(true) => batch += 1,
                end_or_error => {
                    stop = end_or_error.map(|_| true);
                    break;
                }
            }
        }

        workers.run(&mut jobs[..batch], |pipeline, job| {
            job.result = if job.mode == MODELED {
                pipeline.decode(&job.payload, &mut job.chunk)
            } else {
                Ok(())
            };
        });

        for job in &mut jobs[..batch] {
            std::mem::replace(&mut job.result, Ok(()))?;
            if crc32c(&job.chunk) != job.raw_crc {
                return Err(invalid("chunk CRC32C mismatch"));
            }
            total_len = add_length(total_len, job.chunk.len())?;
            sha.update(&job.chunk);
            output.write_all(&job.chunk)?;
        }
        if stop? {
            return verify_trailer(&mut input, total_len, sha);
        }
    }
}

#[derive(Default)]
struct EncodeJob {
    raw: Vec<u8>,
    modeled: Vec<u8>,
}

struct DecodeJob {
    mode: u8,
    raw_crc: u32,
    payload: Vec<u8>,
    chunk: Vec<u8>,
    result: io::Result<()>,
}

impl Default for DecodeJob {
    fn default() -> Self {
        Self {
            mode: STORED,
            raw_crc: 0,
            payload: Vec::new(),
            chunk: Vec::new(),
            result: Ok(()),
        }
    }
}

/// Reads one frame into `job`, decoding stored chunks in place. Returns
/// `false` at the end marker.
fn read_frame(input: &mut impl Read, max_chunk: usize, job: &mut DecodeJob) -> io::Result<bool> {
    let mut raw_len_bytes = [0; 4];
    input.read_exact(&mut raw_len_bytes[..1])?;
    if raw_len_bytes[0] == END {
        return Ok(false);
    }
    input.read_exact(&mut raw_len_bytes[1..])?;
    let raw_len = u32::from_be_bytes(raw_len_bytes) as usize;
    if raw_len == 0 || raw_len > max_chunk {
        return Err(invalid("invalid raw chunk length"));
    }

    let fields = read_array::<FRAME_FIELDS_LEN>(input)?;
    if fields[0] != STORED && fields[0] != MODELED {
        return Err(invalid("unsupported chunk mode"));
    }
    let comp_len = u32::from_be_bytes(fields[1..5].try_into().unwrap());
    if fields[0] == STORED && comp_len as usize != raw_len {
        return Err(invalid("stored chunk lengths do not match"));
    }
    if fields[0] == MODELED && (comp_len == 0 || comp_len as usize >= raw_len) {
        return Err(invalid("invalid modeled chunk length"));
    }
    job.mode = fields[0];
    job.raw_crc = u32::from_be_bytes(fields[5..9].try_into().unwrap());

    job.chunk.resize(raw_len, 0);
    if job.mode == STORED {
        input.read_exact(&mut job.chunk)?;
    } else {
        job.payload.resize(comp_len as usize, 0);
        input.read_exact(&mut job.payload)?;
    }
    Ok(true)
}

/// One model pipeline per thread, created on first use and reused across
/// chunks. A single thread runs jobs inline without a pool.
struct Workers {
    pool: Option<rayon::ThreadPool>,
    width: usize,
    pipelines: Vec<modeled::Pipeline>,
}

impl Workers {
    fn new(threads: usize) -> io::Result<Self> {
        if threads == 1 {
            return Ok(Self {
                pool: None,
                width: 1,
                pipelines: Vec::new(),
            });
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(io::Error::other)?;
        Ok(Self {
            width: pool.current_num_threads(),
            pool: Some(pool),
            pipelines: Vec::new(),
        })
    }

    fn width(&self) -> usize {
        self.width
    }

    fn run<J: Send>(
        &mut self,
        jobs: &mut [J],
        work: impl Fn(&mut modeled::Pipeline, &mut J) + Sync,
    ) {
        while self.pipelines.len() < jobs.len() {
            self.pipelines.push(modeled::Pipeline::new());
        }
        let pipelines = &mut self.pipelines[..jobs.len()];
        match &self.pool {
            None => {
                for (pipeline, job) in pipelines.iter_mut().zip(jobs) {
                    work(pipeline, job);
                }
            }
            Some(pool) => pool.install(|| {
                pipelines
                    .par_iter_mut()
                    .zip(jobs.par_iter_mut())
                    .for_each(|(pipeline, job)| work(pipeline, job));
            }),
        }
    }
}

fn fill_chunk(input: &mut impl Read, chunk: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < chunk.len() {
        match input.read(&mut chunk[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

fn read_header(input: &mut impl Read) -> io::Result<usize> {
    let header = read_array::<HEADER_LEN>(input)?;
    let header_crc = u32::from_be_bytes(read_array(input)?);
    if crc32c(&header) != header_crc {
        return Err(invalid("header CRC32C mismatch"));
    }
    if &header[..4] != MAGIC {
        return Err(invalid("invalid .trit magic"));
    }
    if header[4] != 1 || header[5] > VERSION[1] {
        return Err(invalid("unsupported .trit version"));
    }
    if header[6..8] != [0; 2] {
        return Err(invalid("unsupported header flags"));
    }
    if header[9..] != [0; 33] {
        return Err(invalid("unsupported model ID or weights hash"));
    }
    chunk_size(header[8]).ok_or_else(|| invalid("invalid chunk_log2"))
}

fn verify_trailer(input: &mut impl Read, total_len: u64, sha: Sha256) -> io::Result<()> {
    let expected_len = u64::from_be_bytes(read_array(input)?);
    let expected_hash = read_array::<32>(input)?;
    if total_len != expected_len {
        return Err(invalid("trailer uncompressed length mismatch"));
    }
    if sha.finalize()[..] != expected_hash {
        return Err(invalid("trailer SHA-256 mismatch"));
    }
    if fill_chunk(input, &mut [0])? != 0 {
        return Err(invalid("trailing bytes after .trit trailer"));
    }
    Ok(())
}

fn read_array<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut buf = [0; N];
    input.read_exact(&mut buf)?;
    Ok(buf)
}

fn chunk_size(log2: u8) -> Option<usize> {
    (log2 <= MAX_CHUNK_LOG2).then(|| 1 << log2)
}

fn add_length(total: u64, len: usize) -> io::Result<u64> {
    total
        .checked_add(len as u64)
        .ok_or_else(|| invalid("uncompressed length exceeds u64"))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

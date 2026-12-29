//! Streaming reader and writer for .trit v1 archives.

mod fast;
mod fast_v2;
mod modeled;
mod probe;

use std::{
    collections::VecDeque,
    fs::File,
    io::{self, Read, Seek, Write},
    sync::mpsc,
};

use crc32c::crc32c;
use ring::digest::{Context, SHA256};
use trit_ssm::{BASELINE_MODEL_ID, BatchedSsmWeights, Order1, TernarySsm};

pub use trit_ssm::tssm::Tssm as SsmWeights;

/// Embedded v1.0 archival model, in .tssm format.
pub const BEST_WEIGHTS: &[u8] = include_bytes!("../data/continued-best.tssm");
const FAST_WEIGHTS: &[u8] = include_bytes!("../data/fast-best.tssm");

pub const DEFAULT_CHUNK_LOG2: u8 = 22;
pub const DEFAULT_FAST_CHUNK_LOG2: u8 = 20;
pub const MAX_CHUNK_LOG2: u8 = 22;

const MAGIC: &[u8; 4] = b"TRIT";
const VERSION: [u8; 2] = [1, 1];
const SSM_MINOR: u8 = 2;
const FAST_SSM_MINOR: u8 = 4;
const BATCH_SSM_MINOR: u8 = 5;
const SSM_FLAG: u16 = 1;
const FAST_SSM_FLAG: u16 = 4;
const BATCH_SSM_FLAG: u16 = 8;
const SSM_MODEL_ID: u8 = 1;
const FAST_MINOR: u8 = 3;
const FAST_FLAG: u16 = 2;
const FAST_V2_MINOR: u8 = 6;
const FAST_V2_FLAG: u16 = 16;
const FAST_V2_BLAKE3_MINOR: u8 = 7;
const FAST_V2_BLAKE3_FLAG: u16 = 32;
const HEADER_LEN: usize = 42;
const FRAME_FIELDS_LEN: usize = 9;
const STORED: u8 = 0;
const MODELED: u8 = 1;
const SSM_MODELED: u8 = 2;
const FAST_LZ_RANS: u8 = 3;
const FAST_SSM_MODELED: u8 = 4;
const BATCH_SSM_MODELED: u8 = 5;
const FAST_V2_LZ_RANS: u8 = 6;
const FAST_V2_BLAKE3_LZ_RANS: u8 = 7;
const END: u8 = 0xff;
const PARALLEL_MIN: usize = 64 * 1024;

#[derive(Clone, Copy)]
enum SsmMode {
    Full,
    Fast,
    Batch,
}

impl SsmMode {
    fn header(self) -> (u8, u16) {
        match self {
            Self::Full => (SSM_MINOR, SSM_FLAG),
            Self::Fast => (FAST_SSM_MINOR, FAST_SSM_FLAG),
            Self::Batch => (BATCH_SSM_MINOR, BATCH_SSM_FLAG),
        }
    }

    fn frame(self) -> u8 {
        match self {
            Self::Full => SSM_MODELED,
            Self::Fast => FAST_SSM_MODELED,
            Self::Batch => BATCH_SSM_MODELED,
        }
    }
}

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
    input: impl Read,
    output: impl Write,
    chunk_log2: u8,
    threads: usize,
) -> io::Result<()> {
    compress_inner(input, output, chunk_log2, threads, None)
}

/// Tries baseline modeling for every chunk and SSM modeling unless a multi-region
/// probe suggests the chunk is incompressible. The smallest payload wins,
/// preferring stored, then baseline, then SSM on ties. The archive references
/// the external weights only if an SSM chunk is emitted.
pub fn compress_with_weights(
    input: impl Read,
    output: impl Write,
    chunk_log2: u8,
    threads: usize,
    weights: &SsmWeights,
) -> io::Result<()> {
    compress_inner(
        input,
        output,
        chunk_log2,
        threads,
        Some((SsmMode::Full, weights)),
    )
}

/// Tries four streams of the embedded SSM model alongside stored and baseline.
pub fn compress_best(
    input: impl Read,
    output: impl Write,
    chunk_log2: u8,
    threads: usize,
) -> io::Result<()> {
    let weights = fast_weights()?;
    compress_inner(
        input,
        output,
        chunk_log2,
        threads,
        Some((SsmMode::Batch, weights)),
    )
}

fn fast_weights() -> io::Result<&'static SsmWeights> {
    static WEIGHTS: std::sync::OnceLock<Result<SsmWeights, trit_ssm::tssm::TssmError>> =
        std::sync::OnceLock::new();
    WEIGHTS
        .get_or_init(|| SsmWeights::parse(FAST_WEIGHTS))
        .as_ref()
        .map_err(|error| io::Error::other(error.to_string()))
}

/// Writes a fast v1.3 archive in independent chunks of up to 1 MiB, using
/// all available cores.
pub fn compress_fast(input: impl Read, output: impl Write) -> io::Result<()> {
    compress_fast_with_threads(input, output, DEFAULT_FAST_CHUNK_LOG2, 0)
}

/// Like [compress_fast], with chunks of up to `2^chunk_log2` bytes.
///
/// `threads == 0` uses one thread per available core. The archive is
/// byte-identical for every thread count.
pub fn compress_fast_with_threads(
    input: impl Read,
    output: impl Write,
    chunk_log2: u8,
    threads: usize,
) -> io::Result<()> {
    compress_lz(input, output, chunk_log2, threads, FastMode::V1, false)
}

/// writes a deterministic v1.7 archive in independent chunks.
pub fn compress_default(input: impl Read, output: impl Write) -> io::Result<()> {
    compress_default_with_threads(input, output, DEFAULT_FAST_CHUNK_LOG2, 0)
}

/// like [compress_default], with up to `threads` chunks of `2^chunk_log2` bytes.
///
/// `threads == 0` uses one thread per available core. the archive is
/// byte-identical for every thread count.
pub fn compress_default_with_threads(
    input: impl Read,
    output: impl Write,
    chunk_log2: u8,
    threads: usize,
) -> io::Result<()> {
    compress_lz(
        input,
        output,
        chunk_log2,
        threads,
        FastMode::V2Blake3,
        false,
    )
}

/// writes a v1.6 archive for compatibility with older readers.
pub fn compress_fast_v2_with_threads(
    input: impl Read,
    output: impl Write,
    chunk_log2: u8,
    threads: usize,
) -> io::Result<()> {
    compress_lz(input, output, chunk_log2, threads, FastMode::V2, false)
}

#[derive(Clone, Copy)]
enum FastMode {
    V1,
    V2,
    V2Blake3,
}

impl FastMode {
    fn header(self) -> (u8, u16) {
        match self {
            Self::V1 => (FAST_MINOR, FAST_FLAG),
            Self::V2 => (FAST_V2_MINOR, FAST_V2_FLAG),
            Self::V2Blake3 => (FAST_V2_BLAKE3_MINOR, FAST_V2_BLAKE3_FLAG),
        }
    }

    fn frame(self) -> u8 {
        match self {
            Self::V1 => FAST_LZ_RANS,
            Self::V2 => FAST_V2_LZ_RANS,
            Self::V2Blake3 => FAST_V2_BLAKE3_LZ_RANS,
        }
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "keep legacy sha-256 allocation-free"
)]
enum TrailerDigest {
    Sha256(Context),
    Blake3(Box<blake3::Hasher>),
}

impl TrailerDigest {
    fn new(mode: Option<FastMode>) -> Self {
        match mode {
            Some(FastMode::V2Blake3) => Self::Blake3(Box::default()),
            _ => Self::Sha256(Context::new(&SHA256)),
        }
    }

    fn update(&mut self, raw: &[u8], pool: Option<&rayon::ThreadPool>) {
        match self {
            Self::Sha256(hash) => hash.update(raw),
            Self::Blake3(hash) => {
                // Keep hashing within the worker limit. Small inputs and
                // single-threaded streams avoid the scheduling round trip.
                if let Some(pool) =
                    pool.filter(|p| p.current_num_threads() >= 3 && raw.len() >= 512 * 1024)
                {
                    pool.install(|| {
                        hash.update_rayon(raw);
                    });
                } else {
                    hash.update(raw);
                }
            }
        }
    }

    fn finish(self) -> [u8; 32] {
        match self {
            Self::Sha256(hash) => hash.finish().as_ref().try_into().unwrap(),
            Self::Blake3(hash) => *hash.finalize().as_bytes(),
        }
    }
}

fn write_trailer(output: &mut impl Write, total_len: u64, digest: TrailerDigest) -> io::Result<()> {
    let mut trailer = [0; 41];
    trailer[0] = END;
    trailer[1..9].copy_from_slice(&total_len.to_be_bytes());
    trailer[9..].copy_from_slice(&digest.finish());
    output.write_all(&trailer)
}

/// Also try a denser cost-aware parse per chunk, retaining the smaller payload.
pub fn compress_dense(
    input: impl Read,
    output: impl Write,
    chunk_log2: u8,
    threads: usize,
) -> io::Result<()> {
    compress_lz(input, output, chunk_log2, threads, FastMode::V2Blake3, true)
}

fn compress_lz(
    mut input: impl Read,
    mut output: impl Write,
    chunk_log2: u8,
    threads: usize,
    mode: FastMode,
    dense: bool,
) -> io::Result<()> {
    let max_chunk = chunk_size(chunk_log2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid chunk_log2"))?;
    let mut header = [0; HEADER_LEN];
    header[..4].copy_from_slice(MAGIC);
    let (minor, flags) = mode.header();
    header[4..6].copy_from_slice(&[1, minor]);
    header[6..8].copy_from_slice(&flags.to_be_bytes());
    header[8] = chunk_log2;
    let mut first = LzJob::new(mode);
    let mut eof = first.read(&mut input, max_chunk)?;
    let width = Workers::new(threads).width();
    let workers = if eof || width == 1 {
        None
    } else {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(width)
                .build()
                .map_err(io::Error::other)?,
        )
    };
    output.write_all(&header)?;
    output.write_all(&crc32c(&header).to_be_bytes())?;
    let mut digest = TrailerDigest::new(Some(mode));
    let mut total_len = 0;
    let mut write = |job: &LzJob| {
        let raw_len = job.frame.raw.len();
        total_len = add_length(total_len, raw_len)?;
        digest.update(&job.frame.raw, workers.as_ref());
        job.frame.write(&mut output)
    };
    if let Some(pool) = &workers {
        pool.in_place_scope_fifo(|scope| {
            let mut pending = VecDeque::new();
            let submit = |mut job: LzJob| {
                let (sender, receiver) = mpsc::channel();
                scope.spawn_fifo(move |_| {
                    job.encode(mode, dense);
                    let _ = sender.send(job);
                });
                receiver
            };
            pending.push_back(submit(first));
            for _ in 1..pool.current_num_threads() {
                let mut job = LzJob::new(mode);
                eof = job.read(&mut input, max_chunk)?;
                if !job.frame.raw.is_empty() {
                    pending.push_back(submit(job));
                }
                if eof {
                    break;
                }
            }
            while let Some(receiver) = pending.pop_front() {
                let mut job = receiver.recv().map_err(io::Error::other)?;
                write(&job)?;
                if !eof {
                    eof = job.read(&mut input, max_chunk)?;
                    if !job.frame.raw.is_empty() {
                        pending.push_back(submit(job));
                    }
                }
            }
            Ok::<_, io::Error>(())
        })?;
    } else {
        while !first.frame.raw.is_empty() {
            first.encode(mode, dense);
            write(&first)?;
            if eof {
                break;
            }
            eof = first.read(&mut input, max_chunk)?;
        }
    }

    write_trailer(&mut output, total_len, digest)
}

enum LzEncoder {
    V1(fast::FastEncoder),
    V2(fast_v2::Encoder),
}

struct LzJob {
    encoder: LzEncoder,
    alternate: Vec<u8>,
    frame: EncodeJob,
}

impl LzJob {
    fn new(mode: FastMode) -> Self {
        Self {
            encoder: match mode {
                FastMode::V1 => LzEncoder::V1(fast::FastEncoder::default()),
                FastMode::V2 | FastMode::V2Blake3 => LzEncoder::V2(fast_v2::Encoder::default()),
            },
            frame: EncodeJob::default(),
            alternate: Vec::new(),
        }
    }

    fn read(&mut self, input: &mut impl Read, max_chunk: usize) -> io::Result<bool> {
        let raw = &mut self.frame.raw;
        raw.resize(max_chunk, 0);
        let len = fill_chunk(input, raw)?;
        raw.truncate(len);
        Ok(len < max_chunk)
    }

    fn encode(&mut self, mode: FastMode, dense: bool) {
        let job = &mut self.frame;
        match &mut self.encoder {
            LzEncoder::V1(encoder) => job.encoded = encoder.encode(&job.raw),
            LzEncoder::V2(encoder) => {
                let search = if matches!(mode, FastMode::V2Blake3) {
                    probe::match_search(&job.raw)
                } else {
                    probe::MatchSearch::Standard
                };
                encoder.encode(&job.raw, &mut job.encoded, search);
                if dense {
                    encoder.encode_dense(&job.raw, &mut self.alternate);
                    if !self.alternate.is_empty()
                        && (job.encoded.is_empty() || self.alternate.len() < job.encoded.len())
                    {
                        std::mem::swap(&mut job.encoded, &mut self.alternate);
                    }
                }
            }
        }
        job.mode = if !job.encoded.is_empty() && job.encoded.len() < job.raw.len() {
            mode.frame()
        } else {
            STORED
        };
        job.raw_crc = crc32c(&job.raw);
    }
}

fn compress_inner(
    mut input: impl Read,
    mut output: impl Write,
    chunk_log2: u8,
    threads: usize,
    ssm: Option<(SsmMode, &SsmWeights)>,
) -> io::Result<()> {
    let max_chunk = chunk_size(chunk_log2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid chunk_log2"))?;
    let mut workers = Workers::new(threads);

    let mut header_written = ssm.is_none();
    let batch_weights = ssm
        .filter(|(mode, _)| matches!(mode, SsmMode::Batch) && !use_independent_encoder())
        .map(|(_, weights)| BatchedSsmWeights::new(weights.clone()));
    if header_written {
        write_header(&mut output, chunk_log2, None)?;
    }
    let mut pending = None;

    let mut jobs: Vec<EncodeJob> = Vec::new();
    let mut digest = TrailerDigest::new(None);
    let mut total_len = 0;
    let mut eof = false;
    while !eof {
        let mut batch = 0;
        while batch < workers.width() && !eof {
            if jobs.len() == batch {
                jobs.push(EncodeJob::default());
            }
            let job = &mut jobs[batch];
            job.raw.resize(max_chunk, 0);
            let len = fill_chunk(&mut input, &mut job.raw)?;
            job.raw.truncate(len);
            eof = len < max_chunk;
            if len == 0 {
                break;
            }
            batch += 1;
        }
        if batch == 0 {
            break;
        }

        let parallel = workers.width() / batch >= 2;
        let mut tasks = batch;
        if parallel && matches!(ssm, Some((SsmMode::Batch, _))) {
            tasks += 4 * jobs[..batch]
                .iter()
                .filter(|j| j.raw.len() >= PARALLEL_MIN)
                .count();
        }
        workers.run(
            &mut jobs[..batch],
            tasks,
            |lane, job| {
                job.raw_crc = crc32c(&job.raw);
                (job.mode, job.encoded) =
                    lane.encode(&job.raw, ssm, batch_weights.as_ref(), parallel);
            },
            |job, _| {
                total_len = add_length(total_len, job.raw.len())?;
                digest.update(&job.raw, None);
                Ok(())
            },
        )?;

        // The last partial batch settles the header even when no SSM
        // frame won. Send it directly instead of spooling it to disk.
        let selected =
            ssm.filter(|(mode, _)| jobs[..batch].iter().any(|job| job.mode == mode.frame()));
        if !header_written && (eof || selected.is_some()) {
            write_header(&mut output, chunk_log2, selected)?;
            flush_pending(&mut output, pending.take())?;
            header_written = true;
        }

        for job in &jobs[..batch] {
            // A non-SSM prefix may be arbitrarily long. Spool it until the
            // header version is known instead of holding it all in memory.
            let writer: &mut dyn Write = if header_written {
                &mut output
            } else {
                if pending.is_none() {
                    pending = Some(tempfile::tempfile()?);
                }
                pending.as_mut().unwrap()
            };
            job.write(writer)?;
        }
    }

    if !header_written {
        write_header(&mut output, chunk_log2, None)?;
        flush_pending(&mut output, pending)?;
    }
    write_trailer(&mut output, total_len, digest)
}

fn flush_pending(output: &mut impl Write, pending: Option<File>) -> io::Result<()> {
    if let Some(mut pending) = pending {
        pending.rewind()?;
        io::copy(&mut pending, output)?;
    }
    Ok(())
}

fn write_header(
    output: &mut impl Write,
    chunk_log2: u8,
    ssm: Option<(SsmMode, &SsmWeights)>,
) -> io::Result<()> {
    let mut header = [0; HEADER_LEN];
    header[..4].copy_from_slice(MAGIC);
    header[4..6].copy_from_slice(&VERSION);
    header[8] = chunk_log2;
    if let Some((mode, weights)) = ssm {
        let (minor, flags) = mode.header();
        header[5] = minor;
        header[6..8].copy_from_slice(&flags.to_be_bytes());
        header[9] = SSM_MODEL_ID;
        header[10..].copy_from_slice(&weights.weights_hash());
    } else {
        header[9] = BASELINE_MODEL_ID.id;
        header[10..].copy_from_slice(&BASELINE_MODEL_ID.weights_hash);
    }
    output.write_all(&header)?;
    output.write_all(&crc32c(&header).to_be_bytes())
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
    input: impl Read,
    output: impl Write,
    threads: usize,
) -> io::Result<()> {
    decompress_with_weights(input, output, threads, None)
}

/// Like [decompress_with_threads], optionally providing external SSM weights.
/// The weights must match the header hash to decode an SSM chunk.
pub fn decompress_with_weights(
    input: impl Read,
    output: impl Write,
    threads: usize,
    weights: Option<&SsmWeights>,
) -> io::Result<()> {
    decompress_inner(input, output, threads, weights, false).map(|_| ())
}

/// Like [decompress_with_weights], using the bundled model for the archive's
/// SSM mode if no explicit weights were supplied.
pub fn decompress_with_bundled_weights(
    input: impl Read,
    output: impl Write,
    threads: usize,
    weights: Option<&SsmWeights>,
) -> io::Result<()> {
    decompress_inner(input, output, threads, weights, true).map(|_| ())
}

/// Counts from a completely verified archive. No payloads are retained.
#[derive(Debug, Default)]
pub struct ArchiveInfo {
    pub minor: u8,
    pub max_chunk: usize,
    pub original: u64,
    pub stored: u64,
    pub baseline: u64,
    pub fast: u64,
    pub ssm: u64,
}

/// Decode to a sink, verifying every chunk, the trailer and EOF.
pub fn inspect(
    input: impl Read,
    threads: usize,
    weights: Option<&SsmWeights>,
) -> io::Result<ArchiveInfo> {
    decompress_inner(input, io::sink(), threads, weights, true)
}

fn decompress_inner(
    mut input: impl Read,
    mut output: impl Write,
    threads: usize,
    weights: Option<&SsmWeights>,
    bundled: bool,
) -> io::Result<ArchiveInfo> {
    let header = read_header(&mut input)?;
    let mut info = ArchiveInfo {
        minor: header.minor,
        max_chunk: header.max_chunk,
        ..Default::default()
    };
    let legacy;
    let weights = match (weights, header.ssm, bundled) {
        (None, Some((SsmMode::Fast | SsmMode::Batch, _)), true) => Some(fast_weights()?),
        (None, Some((SsmMode::Full, _)), true) => {
            legacy = SsmWeights::parse(BEST_WEIGHTS).map_err(io::Error::other)?;
            Some(&legacy)
        }
        (weights, _, _) => weights,
    };
    let matching_weights = weights.filter(|weights| {
        header
            .ssm
            .is_some_and(|(_, hash)| hash == weights.weights_hash())
    });
    let mut workers = Workers::new(threads);
    let independent_batch = use_independent_decoder();
    let batch_weights = matching_weights
        .filter(|_| !independent_batch && matches!(header.ssm, Some((SsmMode::Batch, _))))
        .map(|weights| BatchedSsmWeights::new(weights.clone()));
    let mut jobs: Vec<DecodeJob> = Vec::new();
    let mut digest = TrailerDigest::new(header.fast);
    let mut total_len = 0;

    loop {
        let mut batch = 0;
        let mut stop = Ok(false);
        while batch < workers.width() {
            if jobs.len() == batch {
                jobs.push(DecodeJob::default());
            }
            match read_frame(
                &mut input,
                &header,
                matching_weights.is_some(),
                &mut jobs[batch],
            ) {
                Ok(true) => batch += 1,
                end_or_error => {
                    stop = end_or_error.map(|_| true);
                    break;
                }
            }
        }

        let parallel = workers.width() / batch.max(1) >= 2;
        let mut tasks = batch;
        if parallel {
            tasks += 3 * jobs[..batch]
                .iter()
                .filter(|j| j.has_parallel_streams())
                .count();
        }
        workers.run(
            &mut jobs[..batch],
            tasks,
            |lane, job| {
                let decoded = match job.mode {
                    MODELED => lane
                        .baseline
                        .get_or_insert_with(|| modeled::compact_baseline(job.chunk.len()))
                        .decode(&job.payload, &mut job.chunk),
                    SSM_MODELED => lane
                        .ssm(matching_weights.unwrap())
                        .decode(&job.payload, &mut job.chunk),
                    FAST_LZ_RANS => fast::decode(&job.payload, &mut job.chunk),
                    FAST_V2_LZ_RANS | FAST_V2_BLAKE3_LZ_RANS => {
                        let parallel = parallel && job.has_parallel_streams();
                        lane.fast_v2_decoder
                            .decode(&job.payload, &mut job.chunk, parallel)
                    }
                    FAST_SSM_MODELED => {
                        let (baseline, fast_ssm) = lane.fast_ssm(matching_weights.unwrap());
                        fast_ssm.decode(baseline, &job.payload, &mut job.chunk)
                    }
                    BATCH_SSM_MODELED if parallel && job.has_parallel_streams() => {
                        modeled::decode_parallel(
                            matching_weights.unwrap(),
                            &job.payload,
                            &mut job.chunk,
                        )
                    }
                    BATCH_SSM_MODELED if independent_batch => modeled::decode_batch_independently(
                        matching_weights.unwrap(),
                        &job.payload,
                        &mut job.chunk,
                    ),
                    BATCH_SSM_MODELED => modeled::BatchPipeline::new(
                        batch_weights.as_ref().unwrap(),
                        job.chunk.len(),
                    )
                    .decode(&job.payload, &mut job.chunk),
                    _ => Ok(()),
                };
                job.result = decoded.and_then(|()| {
                    if crc32c(&job.chunk) == job.raw_crc {
                        Ok(())
                    } else {
                        Err(invalid("chunk CRC32C mismatch"))
                    }
                });
            },
            |job, pool| {
                std::mem::replace(&mut job.result, Ok(()))?;
                total_len = add_length(total_len, job.chunk.len())?;
                match job.mode {
                    STORED => info.stored += 1,
                    MODELED => info.baseline += 1,
                    FAST_LZ_RANS | FAST_V2_LZ_RANS | FAST_V2_BLAKE3_LZ_RANS => info.fast += 1,
                    _ => info.ssm += 1,
                }
                digest.update(&job.chunk, pool);
                output.write_all(&job.chunk)
            },
        )?;
        if stop? {
            verify_trailer(&mut input, total_len, digest)?;
            info.original = total_len;
            return Ok(info);
        }
    }
}

// Single-stream NEON can share the initial predictor pass with the
// baseline candidate. Decoding has no competing candidate to score.
fn use_independent_encoder() -> bool {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return true;
    }
    use_independent_decoder()
}

fn use_independent_decoder() -> bool {
    // The single-stream AVX2 kernel can reuse one set of adaptive tables.
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return true;
    }
    false
}

#[derive(Default)]
struct EncodeJob {
    raw: Vec<u8>,
    mode: u8,
    encoded: Vec<u8>,
    raw_crc: u32,
}

impl EncodeJob {
    fn write(&self, output: &mut (impl Write + ?Sized)) -> io::Result<()> {
        let payload = if self.mode == STORED {
            &self.raw
        } else {
            &self.encoded
        };
        let mut frame = [0; 4 + FRAME_FIELDS_LEN];
        frame[..4].copy_from_slice(&(self.raw.len() as u32).to_be_bytes());
        frame[4] = self.mode;
        frame[5..9].copy_from_slice(&(payload.len() as u32).to_be_bytes());
        frame[9..].copy_from_slice(&self.raw_crc.to_be_bytes());
        output.write_all(&frame)?;
        output.write_all(payload)
    }
}

struct DecodeJob {
    mode: u8,
    raw_crc: u32,
    payload: Vec<u8>,
    chunk: Vec<u8>,
    result: io::Result<()>,
}

impl DecodeJob {
    fn has_parallel_streams(&self) -> bool {
        match self.mode {
            BATCH_SSM_MODELED => self.chunk.len() >= PARALLEL_MIN,
            FAST_V2_LZ_RANS | FAST_V2_BLAKE3_LZ_RANS => self.payload.len() >= 128 * 1024,
            _ => false,
        }
    }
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
fn read_frame(
    input: &mut impl Read,
    header: &Header,
    has_weights: bool,
    job: &mut DecodeJob,
) -> io::Result<bool> {
    let mut raw_len_bytes = [0; 4];
    input.read_exact(&mut raw_len_bytes[..1])?;
    if raw_len_bytes[0] == END {
        return Ok(false);
    }
    input.read_exact(&mut raw_len_bytes[1..])?;
    let raw_len = u32::from_be_bytes(raw_len_bytes) as usize;
    if raw_len == 0 || raw_len > header.max_chunk {
        return Err(invalid("invalid raw chunk length"));
    }

    let fields = read_array::<FRAME_FIELDS_LEN>(input)?;
    match fields[0] {
        STORED | MODELED => {}
        mode @ (FAST_LZ_RANS | FAST_V2_LZ_RANS | FAST_V2_BLAKE3_LZ_RANS)
            if header.fast.is_some_and(|fast| fast.frame() == mode) => {}
        SSM_MODELED | FAST_SSM_MODELED | BATCH_SSM_MODELED => {
            let Some((_, hash)) = header.ssm.filter(|(mode, _)| mode.frame() == fields[0]) else {
                return Err(invalid(match fields[0] {
                    SSM_MODELED => {
                        "unsupported chunk mode: SSM requires a version 1.2 header with the SSM flag"
                    }
                    FAST_SSM_MODELED => {
                        "unsupported chunk mode: fast SSM requires a version 1.4 header with the fast SSM flag"
                    }
                    _ => {
                        "unsupported chunk mode: batched SSM requires a version 1.5 header with the batched SSM flag"
                    }
                }));
            };
            if !has_weights {
                return Err(ssm_header_error("missing or mismatched SSM weights", &hash));
            }
        }
        _ => return Err(invalid("unsupported chunk mode")),
    }
    let comp_len = u32::from_be_bytes(fields[1..5].try_into().unwrap());
    if fields[0] == STORED && comp_len as usize != raw_len {
        return Err(invalid("stored chunk lengths do not match"));
    }
    if fields[0] != STORED && (comp_len == 0 || comp_len as usize >= raw_len) {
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

/// Model pipelines are created on first use and reused across chunks.
/// A single thread runs jobs inline without a pool.
struct Workers {
    pool: Option<rayon::ThreadPool>,
    width: usize,
    lanes: Vec<Lane>,
}

#[derive(Default)]
struct Lane {
    baseline: Option<modeled::Pipeline<Order1>>,
    ssm: Option<modeled::Pipeline<TernarySsm>>,
    fast_v2_decoder: fast_v2::Decoder,
    fast_ssm: Option<modeled::FastPipeline<TernarySsm>>,
    probabilities: Vec<u16>,
}

impl Lane {
    fn encode(
        &mut self,
        raw: &[u8],
        options: Option<(SsmMode, &SsmWeights)>,
        batch_weights: Option<&BatchedSsmWeights>,
        parallel: bool,
    ) -> (u8, Vec<u8>) {
        if options.is_none() {
            return modeled::encode_best_baseline(raw, raw.len().saturating_sub(1))
                .map_or_else(|| (STORED, Vec::new()), |payload| (MODELED, payload));
        }
        if let Some((SsmMode::Batch, weights)) = options {
            if raw.len() <= modeled::BatchPipeline::MIN_PAYLOAD_LEN
                || probe::likely_incompressible(raw)
            {
                return modeled::encode_best_baseline(raw, raw.len().saturating_sub(1))
                    .map_or_else(|| (STORED, Vec::new()), |payload| (MODELED, payload));
            }
            let (baseline, batched) = if parallel && raw.len() >= PARALLEL_MIN {
                modeled::encode_parallel(weights, raw)
            } else {
                match batch_weights {
                    Some(weights) => modeled::BatchPipeline::new(weights, raw.len()).encode(raw),
                    None => modeled::encode_batch_independently(weights, raw),
                }
            };
            return if let Some(baseline) = baseline {
                (MODELED, baseline)
            } else if batched.len() < raw.len() {
                (BATCH_SSM_MODELED, batched)
            } else {
                (STORED, Vec::new())
            };
        }
        let options = options.filter(|_| !probe::likely_incompressible(raw));
        let mut probabilities = std::mem::take(&mut self.probabilities);
        let baseline = self.baseline().encode(raw, &mut probabilities);
        let ssm = options.map(|(mode, weights)| {
            let payload = match mode {
                SsmMode::Full => self.ssm(weights).encode(raw, &mut probabilities),
                SsmMode::Batch => unreachable!("handled by the batched encoder"),
                SsmMode::Fast => unreachable!("legacy fast SSM is decode-only"),
            };
            (mode.frame(), payload)
        });
        self.probabilities = probabilities;
        let mut best = (STORED, Vec::new());
        let mut best_len = raw.len();
        if baseline.len() < best_len {
            best_len = baseline.len();
            best = (MODELED, baseline);
        }
        if let Some((mode, ssm)) = ssm.filter(|(_, ssm)| ssm.len() < best_len) {
            best = (mode, ssm);
        }
        best
    }

    fn baseline(&mut self) -> &mut modeled::Pipeline<Order1> {
        self.baseline
            .get_or_insert_with(|| modeled::Pipeline::new(Order1::new()))
    }

    fn ssm(&mut self, weights: &SsmWeights) -> &mut modeled::Pipeline<TernarySsm> {
        self.ssm
            .get_or_insert_with(|| modeled::Pipeline::new(TernarySsm::new(weights.clone())))
    }

    fn fast_ssm(
        &mut self,
        weights: &SsmWeights,
    ) -> (
        &mut modeled::Pipeline<Order1>,
        &mut modeled::FastPipeline<TernarySsm>,
    ) {
        let baseline = self
            .baseline
            .get_or_insert_with(|| modeled::Pipeline::new(Order1::new()));
        let fast = self
            .fast_ssm
            .get_or_insert_with(|| modeled::FastPipeline::new(TernarySsm::new(weights.clone())));
        (baseline, fast)
    }
}

impl Workers {
    fn new(threads: usize) -> Self {
        let width = if threads == 0 {
            std::env::var("RAYON_NUM_THREADS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
        } else {
            threads
        };
        Self {
            pool: None,
            width: width.min(rayon::max_num_threads()),
            lanes: Vec::new(),
        }
    }

    fn width(&self) -> usize {
        self.width
    }

    // A small input can finish before we have a full batch. Defer thread
    // creation until we know how many chunks and independent streams exist.
    fn run<J: Send>(
        &mut self,
        jobs: &mut [J],
        tasks: usize,
        work: impl Fn(&mut Lane, &mut J) + Sync,
        mut consume: impl FnMut(&mut J, Option<&rayon::ThreadPool>) -> io::Result<()>,
    ) -> io::Result<()> {
        if self.lanes.len() < jobs.len() {
            self.lanes.resize_with(jobs.len(), Lane::default);
        }
        let lanes = &mut self.lanes[..jobs.len()];
        let width = self.width.min(tasks);
        if width <= 1 {
            for (lane, job) in lanes.iter_mut().zip(jobs) {
                work(lane, job);
                consume(job, None)?;
            }
            return Ok(());
        }
        let pool = match &self.pool {
            Some(pool) => pool,
            None => self.pool.insert(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(width)
                    .build()
                    .map_err(io::Error::other)?,
            ),
        };
        // A single chunk may have several independent entropy streams.
        if jobs.len() == 1 {
            pool.install(|| work(&mut lanes[0], &mut jobs[0]));
            return consume(&mut jobs[0], Some(pool));
        }
        // Keep the file handles on the caller thread. While later chunks
        // are running, earlier chunks can already be hashed and written.
        // Each channel carries one borrow, never a copy of the payload.
        pool.in_place_scope_fifo(|scope| {
            let mut ready = Vec::with_capacity(jobs.len());
            for (lane, job) in lanes.iter_mut().zip(jobs) {
                let (send, recv) = std::sync::mpsc::sync_channel(1);
                ready.push(recv);
                let work = &work;
                scope.spawn_fifo(move |_| {
                    work(lane, job);
                    // The consumer may already have returned an I/O error.
                    let _ = send.send(job);
                });
            }
            for recv in ready {
                consume(recv.recv().map_err(io::Error::other)?, Some(pool))?;
            }
            Ok(())
        })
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

struct Header {
    minor: u8,
    max_chunk: usize,
    fast: Option<FastMode>,
    ssm: Option<(SsmMode, [u8; 32])>,
}

fn read_header(input: &mut impl Read) -> io::Result<Header> {
    let header = read_array::<HEADER_LEN>(input)?;
    let header_crc = u32::from_be_bytes(read_array(input)?);
    if crc32c(&header) != header_crc {
        return Err(invalid("header CRC32C mismatch"));
    }
    if &header[..4] != MAGIC {
        return Err(invalid("invalid .trit magic"));
    }
    if header[4] != 1 || header[5] > FAST_V2_BLAKE3_MINOR {
        return Err(invalid("unsupported .trit version"));
    }
    let flags = u16::from_be_bytes(header[6..8].try_into().unwrap());
    let fast = match header[5] {
        FAST_MINOR => Some(FastMode::V1),
        FAST_V2_MINOR => Some(FastMode::V2),
        FAST_V2_BLAKE3_MINOR => Some(FastMode::V2Blake3),
        _ => None,
    };
    let mode = match header[5] {
        SSM_MINOR => Some(SsmMode::Full),
        FAST_SSM_MINOR => Some(SsmMode::Fast),
        BATCH_SSM_MINOR => Some(SsmMode::Batch),
        _ => None,
    };
    let ssm = if let Some(mode) = mode {
        let hash = header[10..].try_into().unwrap();
        if flags != mode.header().1 {
            return Err(ssm_header_error(
                match mode {
                    SsmMode::Full => "unsupported header flags for .trit version 1.2",
                    SsmMode::Fast => "unsupported header flags for .trit version 1.4",
                    SsmMode::Batch => "unsupported header flags for .trit version 1.5",
                },
                &hash,
            ));
        }
        if header[9] != SSM_MODEL_ID {
            return Err(ssm_header_error("unsupported SSM model ID", &hash));
        }
        Some((mode, hash))
    } else {
        match fast {
            Some(mode) if flags != mode.header().1 => {
                return Err(invalid(match mode {
                    FastMode::V1 => "unsupported header flags for .trit version 1.3",
                    FastMode::V2 => "unsupported header flags for .trit version 1.6",
                    FastMode::V2Blake3 => "unsupported header flags for .trit version 1.7",
                }));
            }
            None if flags != 0 => return Err(invalid("unsupported header flags")),
            _ => {}
        }
        if header[9..] != [0; 33] {
            return Err(invalid("unsupported model ID or weights hash"));
        }
        None
    };
    let max_chunk = chunk_size(header[8]).ok_or_else(|| invalid("invalid chunk_log2"))?;
    Ok(Header {
        minor: header[5],
        max_chunk,
        fast,
        ssm,
    })
}

fn ssm_header_error(message: &str, hash: &[u8; 32]) -> io::Error {
    let hash: String = hash.iter().map(|byte| format!("{byte:02x}")).collect();
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{message}; expected weights SHA-256 {hash}"),
    )
}

fn verify_trailer(input: &mut impl Read, total_len: u64, digest: TrailerDigest) -> io::Result<()> {
    let expected_len = u64::from_be_bytes(read_array(input)?);
    let expected_hash = read_array::<32>(input)?;
    if total_len != expected_len {
        return Err(invalid("trailer uncompressed length mismatch"));
    }
    let mismatch = match &digest {
        TrailerDigest::Sha256(_) => "trailer SHA-256 mismatch",
        TrailerDigest::Blake3(_) => "trailer BLAKE3 mismatch",
    };
    if digest.finish() != expected_hash {
        return Err(invalid(mismatch));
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

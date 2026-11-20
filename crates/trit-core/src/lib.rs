//! Streaming reader and writer for .trit v1 archives.

mod modeled;

use std::io::{self, Read, Write};

use crc32c::crc32c;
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
    mut input: impl Read,
    mut output: impl Write,
    chunk_log2: u8,
) -> io::Result<()> {
    let max_chunk = chunk_size(chunk_log2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid chunk_log2"))?;

    let mut header = [0; HEADER_LEN];
    header[..4].copy_from_slice(MAGIC);
    header[4..6].copy_from_slice(&VERSION);
    header[8] = chunk_log2;
    header[9] = BASELINE_MODEL_ID.id;
    header[10..].copy_from_slice(&BASELINE_MODEL_ID.weights_hash);
    output.write_all(&header)?;
    output.write_all(&crc32c(&header).to_be_bytes())?;

    let mut chunk = vec![0; max_chunk];
    let mut sha = Sha256::new();
    let mut total_len = 0;
    let mut pipeline = modeled::Pipeline::new();
    loop {
        let len = fill_chunk(&mut input, &mut chunk)?;
        if len == 0 {
            break;
        }
        let payload = &chunk[..len];
        total_len = add_length(total_len, len)?;
        sha.update(payload);

        let modeled = pipeline.encode(payload);
        let (mode, encoded) = if modeled.len() < len {
            (MODELED, modeled.as_slice())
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
pub fn decompress(mut input: impl Read, mut output: impl Write) -> io::Result<()> {
    let max_chunk = read_header(&mut input)?;
    let mut sha = Sha256::new();
    let mut total_len = 0;
    let mut chunk = Vec::new();
    let mut payload = Vec::new();
    let mut pipeline = modeled::Pipeline::new();

    loop {
        let mut raw_len_bytes = [0; 4];
        input.read_exact(&mut raw_len_bytes[..1])?;
        if raw_len_bytes[0] == END {
            return verify_trailer(&mut input, total_len, sha);
        }
        input.read_exact(&mut raw_len_bytes[1..])?;
        let raw_len = u32::from_be_bytes(raw_len_bytes) as usize;
        if raw_len == 0 || raw_len > max_chunk {
            return Err(invalid("invalid raw chunk length"));
        }

        let fields = read_array::<FRAME_FIELDS_LEN>(&mut input)?;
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
        let raw_crc = u32::from_be_bytes(fields[5..9].try_into().unwrap());

        chunk.resize(raw_len, 0);
        if fields[0] == STORED {
            input.read_exact(&mut chunk)?;
        } else {
            payload.resize(comp_len as usize, 0);
            input.read_exact(&mut payload)?;
            pipeline.decode(&payload, &mut chunk)?;
        }
        if crc32c(&chunk) != raw_crc {
            return Err(invalid("chunk CRC32C mismatch"));
        }
        total_len = add_length(total_len, raw_len)?;
        sha.update(&chunk);
        output.write_all(&chunk)?;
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

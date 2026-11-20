use std::io::{self, Read};

use crc32c::crc32c;
use trit_core::{MAX_CHUNK_LOG2, compress, compress_with_chunk_log2, decompress};

const HEADER_BODY_LEN: usize = 42;
const HEADER_LEN: usize = 46;
const FRAME_LEN: usize = 13;

fn archive() -> Vec<u8> {
    let mut bytes = Vec::new();
    compress(&b"payload"[..], &mut bytes).unwrap();
    bytes
}

fn assert_invalid(bytes: &[u8], reason: &str) {
    let error = decompress(bytes, io::sink()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(
        error.to_string().contains(reason),
        "{error} (expected {reason})"
    );
}

#[test]
fn detects_header_payload_and_trailer_corruption() {
    let bytes = archive();
    for (index, reason) in [
        (HEADER_BODY_LEN, "header CRC32C"),
        (HEADER_LEN + FRAME_LEN, "chunk CRC32C"),
        (bytes.len() - 33, "trailer uncompressed length"),
        (bytes.len() - 1, "trailer SHA-256"),
    ] {
        let mut corrupt = bytes.clone();
        corrupt[index] ^= 1;
        assert_invalid(&corrupt, reason);
    }
}

#[test]
fn rejects_unsupported_headers_even_with_a_valid_crc() {
    for (index, value, reason) in [
        (0, b'X', "magic"),
        (4, 2, "version"),
        (5, 1, "version"),
        (7, 1, "flags"),
        (8, MAX_CHUNK_LOG2 + 1, "chunk_log2"),
        (9, 1, "model ID"),
        (10, 1, "weights hash"),
    ] {
        let mut bytes = archive();
        bytes[index] = value;
        let crc = crc32c(&bytes[..HEADER_BODY_LEN]);
        bytes[HEADER_BODY_LEN..HEADER_LEN].copy_from_slice(&crc.to_be_bytes());
        assert_invalid(&bytes, reason);
    }
}

#[test]
fn refuses_invalid_lengths_and_modes_before_reading_payload() {
    for (offset, pattern, reason) in [
        (0, &[0, 0, 0, 0][..], "raw chunk length"),
        (0, &[0x7f, 0xff, 0xff, 0xff], "raw chunk length"),
        (4, &[1], "chunk mode"),
        (5, &[0xff; 4], "chunk lengths"),
    ] {
        let mut bytes = archive();
        let start = HEADER_LEN + offset;
        bytes[start..start + pattern.len()].copy_from_slice(pattern);
        assert_invalid(&bytes[..HEADER_LEN + FRAME_LEN], reason);
    }
}

#[test]
fn rejects_every_truncation_and_any_trailing_bytes() {
    let mut bytes = archive();
    for end in 0..bytes.len() {
        let error = decompress(&bytes[..end], io::sink()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof, "length {end}");
    }

    bytes.push(0);
    assert_invalid(&bytes, "trailing bytes");
}

#[test]
fn propagates_an_input_error_when_checking_the_end_of_stream() {
    struct BrokenInput;
    impl Read for BrokenInput {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::ErrorKind::UnexpectedEof.into())
        }
    }

    let archive = archive();
    let input = archive.as_slice().chain(BrokenInput);
    let error = decompress(input, io::sink()).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn rejects_an_invalid_encoder_chunk_size_without_writing() {
    let mut bytes = Vec::new();
    let error = compress_with_chunk_log2(io::empty(), &mut bytes, u8::MAX).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    assert!(bytes.is_empty());
}

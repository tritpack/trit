use crc32c::crc32c;
use trit_core::{
    compress, compress_default, compress_default_with_threads, compress_fast,
    decompress_with_threads,
};

const HEADER: usize = 46;
const FRAME: usize = 13;

fn encode(raw: &[u8], threads: usize) -> Vec<u8> {
    let mut archive = Vec::new();
    compress_default_with_threads(raw, &mut archive, 12, threads).unwrap();
    archive
}

fn fix_header_crc(archive: &mut [u8]) {
    let crc = crc32c(&archive[..42]);
    archive[42..HEADER].copy_from_slice(&crc.to_be_bytes());
}

#[test]
fn default_round_trips_across_threads() {
    let raw = b"abcdab0123456789--abcX-1234567abcYabcdefghijk".repeat(1500);
    let archive = encode(&raw, 1);
    assert_eq!(&archive[4..10], &[1, 6, 0, 16, 12, 0]);
    assert_eq!(&archive[10..42], &[0; 32]);
    assert_eq!(archive[HEADER + 4], 6);
    for threads in [0, 1, 2, 4] {
        assert_eq!(archive, encode(&raw, threads));
        let mut decoded = Vec::new();
        decompress_with_threads(archive.as_slice(), &mut decoded, threads).unwrap();
        assert_eq!(raw, decoded);
    }
}

#[test]
fn default_empty_and_stored_archives_keep_the_v16_header() {
    for raw in [b"".as_slice(), b"x"] {
        let mut archive = Vec::new();
        compress_default(raw, &mut archive).unwrap();
        assert_eq!(&archive[4..8], &[1, 6, 0, 16]);
        if raw.is_empty() {
            assert_eq!(archive[HEADER], 0xff);
        } else {
            assert_eq!(archive[HEADER + 4], 0);
        }
        let mut decoded = Vec::new();
        decompress_with_threads(archive.as_slice(), &mut decoded, 1).unwrap();
        assert_eq!(raw, decoded);
    }
}

#[test]
fn v16_accepts_baseline_but_rejects_other_modes_and_header_fields() {
    let raw = b"the baseline model is still accepted
"
    .repeat(200);
    let mut baseline = Vec::new();
    compress(raw.as_slice(), &mut baseline).unwrap();
    assert_eq!(baseline[HEADER + 4], 1);
    baseline[5..8].copy_from_slice(&[6, 0, 16]);
    fix_header_crc(&mut baseline);
    let mut decoded = Vec::new();
    decompress_with_threads(baseline.as_slice(), &mut decoded, 1).unwrap();
    assert_eq!(raw, decoded);

    let archive = encode(&raw, 1);
    for (index, value) in [(5, 7), (7, 17), (9, 1), (10, 1), (HEADER + 4, 3)] {
        let mut invalid = archive.clone();
        invalid[index] = value;
        fix_header_crc(&mut invalid);
        let error = decompress_with_threads(invalid.as_slice(), Vec::new(), 1).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    }
    let mut legacy = Vec::new();
    compress_fast(raw.as_slice(), &mut legacy).unwrap();
    legacy[HEADER + 4] = 6;
    let error = decompress_with_threads(legacy.as_slice(), Vec::new(), 1).unwrap_err();
    assert_eq!(error.to_string(), "unsupported chunk mode");
}

#[test]
fn parallel_decode_reports_first_corrupt_chunk_in_order() {
    let mut archive = encode(&vec![b'x'; 8192], 2);
    let payload_len =
        u32::from_be_bytes(archive[HEADER + 5..HEADER + 9].try_into().unwrap()) as usize;
    let second = HEADER + FRAME + payload_len;
    assert_eq!(archive[second + 4], 6);
    archive[HEADER + 9] ^= 1;
    archive[second + FRAME] = 0xff;
    for threads in [1, 2] {
        let error = decompress_with_threads(archive.as_slice(), Vec::new(), threads).unwrap_err();
        assert_eq!(error.to_string(), "chunk CRC32C mismatch");
    }
    archive[HEADER + 9] ^= 1;
    let mut decoded = Vec::new();
    let error = decompress_with_threads(archive.as_slice(), &mut decoded, 2).unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid fast chunk sequence or literal count"
    );
    assert_eq!(decoded, vec![b'x'; 4096]);
}

#[test]
fn dense_never_exceeds_same_chunk_fast_size() {
    for raw in [
        include_bytes!("../../../FORMAT.md").repeat(5),
        b"x".repeat(9000),
        vec![],
    ] {
        let fast = encode(&raw, 1);
        let mut previous = None;
        for threads in [1, 4] {
            let mut dense = Vec::new();
            trit_core::compress_dense(&raw[..], &mut dense, 12, threads).unwrap();
            assert!(dense.len() <= fast.len());
            let mut out = Vec::new();
            decompress_with_threads(&dense[..], &mut out, threads).unwrap();
            assert_eq!(out, raw);
            if let Some(expected) = previous {
                assert_eq!(dense, expected);
            }
            previous = Some(dense);
        }
    }
}

#[test]
fn parallel_output_errors_stop_publication_in_order() {
    use std::io::{self, Write};
    struct FailAfterOne(Vec<u8>);
    impl Write for FailAfterOne {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            if !self.0.is_empty() {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            self.0.extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut raw = include_bytes!("../../../FORMAT.md").to_vec();
    raw.resize(4096 * 8, 0);
    let z = encode(&raw, 4);
    let mut sink = FailAfterOne(Vec::new());
    let error = decompress_with_threads(&z[..], &mut sink, 4).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    assert_eq!(sink.0, &raw[..4096]);
}

#[test]
fn large_entropy_streams_decode_identically() {
    let mut state = 42u32;
    let raw: Vec<u8> = (0..1 << 20)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state & 63) as u8
        })
        .collect();
    let mut archive = Vec::new();
    compress_default_with_threads(&raw[..], &mut archive, 20, 1).unwrap();
    assert_eq!(archive[HEADER + 4], 6);
    assert!(archive.len() > 128 * 1024 + HEADER + FRAME + 41);
    for workers in [1, 2, 4] {
        let mut decoded = Vec::new();
        decompress_with_threads(&archive[..], &mut decoded, workers).unwrap();
        assert_eq!(decoded, raw);
    }
}

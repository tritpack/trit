use std::{
    cell::Cell,
    io::{self, Read, Write},
};

use crc32c::crc32c;
use sha2::{Digest, Sha256};
use trit_core::{
    DEFAULT_FAST_CHUNK_LOG2, compress, compress_default, compress_default_with_threads,
    compress_fast, compress_fast_v2_with_threads, decompress_with_threads,
};

const HEADER: usize = 46;
const FRAME: usize = 13;

#[path = "../../../tests/fixtures/mod.rs"]
#[allow(dead_code)]
mod fixtures;

fn encode(raw: &[u8], threads: usize) -> Vec<u8> {
    let mut archive = Vec::new();
    compress_fast_v2_with_threads(raw, &mut archive, 12, threads).unwrap();
    archive
}

fn fix_header_crc(archive: &mut [u8]) {
    let crc = crc32c(&archive[..42]);
    archive[42..HEADER].copy_from_slice(&crc.to_be_bytes());
}

#[test]
fn v16_round_trips_across_threads() {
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
fn v16_empty_and_stored_archives_keep_the_v16_header() {
    for raw in [b"".as_slice(), b"x"] {
        let mut archive = Vec::new();
        compress_fast_v2_with_threads(raw, &mut archive, DEFAULT_FAST_CHUNK_LOG2, 0).unwrap();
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
fn v16_trailer_hashes_the_uncompressed_stream_in_order() {
    let mut raw = fixtures::seeded_bytes(4096);
    raw.extend([b'x'; 4096]);
    raw.extend(b"partial final chunk");
    let mut archive = encode(&raw, 3);
    assert_eq!(archive[HEADER + 4], 0);
    assert_eq!(archive[HEADER + FRAME + 4096 + 4], 6);
    assert!(archive.ends_with(&Sha256::digest(&raw)));

    *archive.last_mut().unwrap() ^= 1;
    for threads in [1, 3] {
        let error =
            decompress_with_threads(archive.as_slice(), std::io::sink(), threads).unwrap_err();
        assert_eq!(error.to_string(), "trailer SHA-256 mismatch");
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
    for (index, value) in [
        (5, 8),
        (7, 17),
        (9, 1),
        (10, 1),
        (HEADER + 4, 3),
        (HEADER + 4, 7),
    ] {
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
fn v16_and_v17_archives_match_golden_hashes() {
    let raw = b"trit v1.6 fixture: repeat-offset rans. ".repeat(129);
    let mut legacy = Vec::new();
    compress_fast_v2_with_threads(raw.as_slice(), &mut legacy, DEFAULT_FAST_CHUNK_LOG2, 1).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&legacy)),
        "4dccac19baaddd3bf883a51d84b600cac5e4a8932729cb93a21eb6d83395a3a2"
    );
    let mut archive = Vec::new();
    compress_default(raw.as_slice(), &mut archive).unwrap();
    assert_eq!(archive[HEADER + 4], 7);
    assert_eq!(
        format!("{:x}", Sha256::digest(&archive)),
        "ac55b66db50592009e86adc594183ebd717816795ef019818026ed3bb5b50547"
    );
}

#[test]
fn v17_digest_is_for_all_raw_bytes_in_stream_order() {
    let mut mixed = fixtures::seeded_bytes(4096);
    mixed.extend([b'x'; 4096]);
    mixed.extend(b"partial final chunk");
    for raw in [&[][..], b"x", mixed.as_slice()] {
        let mut expected = None;
        for threads in [0, 1, 3] {
            let mut archive = Vec::new();
            compress_default_with_threads(raw, &mut archive, 12, threads).unwrap();
            assert_eq!(&archive[4..10], &[1, 7, 0, 32, 12, 0]);
            assert_eq!(&archive[10..42], &[0; 32]);
            assert!(archive.ends_with(blake3::hash(raw).as_bytes()));
            if raw == mixed {
                assert_eq!(archive[HEADER + 4], 0);
                assert_eq!(archive[HEADER + FRAME + 4096 + 4], 7);
            }
            let mut decoded = Vec::new();
            decompress_with_threads(archive.as_slice(), &mut decoded, threads).unwrap();
            assert_eq!(decoded, raw);
            if let Some(expected) = &expected {
                assert_eq!(&archive, expected);
            } else {
                expected = Some(archive.clone());
            }
            *archive.last_mut().unwrap() ^= 1;
            let error =
                decompress_with_threads(archive.as_slice(), std::io::sink(), threads).unwrap_err();
            assert_eq!(error.to_string(), "trailer BLAKE3 mismatch");
        }
    }
}

#[test]
fn v17_rejects_mismatched_flag_and_v16_chunk_mode() {
    let mut archive = Vec::new();
    compress_default(&b"hello world ".repeat(100)[..], &mut archive).unwrap();
    for (index, value, message) in [
        (7, 16, "unsupported header flags for .trit version 1.7"),
        (HEADER + 4, 6, "unsupported chunk mode"),
    ] {
        let mut invalid = archive.clone();
        invalid[index] = value;
        fix_header_crc(&mut invalid);
        let error = decompress_with_threads(invalid.as_slice(), Vec::new(), 1).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
}

#[test]
fn v17_writes_the_first_frame_before_reading_past_the_worker_window() {
    struct Input<'a> {
        raw: &'a [u8],
        written: &'a Cell<usize>,
    }

    impl Read for Input<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.raw.is_empty() && self.written.get() <= HEADER {
                return Err(io::Error::other(
                    "read beyond four chunks before writing a frame",
                ));
            }
            self.raw.read(buf)
        }
    }

    struct Output<'a>(&'a Cell<usize>);

    impl Write for Output<'_> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.set(self.0.get() + buf.len());
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let written = Cell::new(0);
    let raw = vec![b'x'; 4 * 4096];
    let input = Input {
        raw: &raw,
        written: &written,
    };
    compress_default_with_threads(input, Output(&written), 12, 4).unwrap();
}

#[test]
fn v17_pipeline_preserves_archive_bytes_at_every_thread_count() {
    let mut raw = Vec::new();
    for i in 0..21 {
        let mut chunk = fixtures::seeded_bytes(4096);
        chunk[..i * 173].fill(i as u8);
        raw.extend(chunk);
    }
    raw.extend(b"partial final chunk");

    let mut expected = Vec::new();
    compress_default_with_threads(raw.as_slice(), &mut expected, 12, 1).unwrap();
    for threads in [1, 2, 4, 8] {
        let mut archive = Vec::new();
        compress_default_with_threads(raw.as_slice(), &mut archive, 12, threads).unwrap();
        assert_eq!(archive, expected);
        let mut decoded = Vec::new();
        decompress_with_threads(archive.as_slice(), &mut decoded, threads).unwrap();
        assert_eq!(decoded, raw);
    }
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
        let mut fast = Vec::new();
        compress_default_with_threads(&raw[..], &mut fast, 12, 1).unwrap();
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
    assert_eq!(archive[HEADER + 4], 7);
    assert!(archive.len() > 128 * 1024 + HEADER + FRAME + 41);
    for workers in [1, 2, 4] {
        let mut decoded = Vec::new();
        decompress_with_threads(&archive[..], &mut decoded, workers).unwrap();
        assert_eq!(decoded, raw);
    }
}

#[test]
fn v17_parallel_digest_matches_serial_across_full_and_partial_chunks() {
    let size = 1 << 19;
    let mut raw = fixtures::seeded_bytes(size);
    raw.extend(vec![b'x'; size]);
    raw.extend(fixtures::seeded_bytes(size + 73));
    let mut serial = Vec::new();
    compress_default_with_threads(&raw[..], &mut serial, 19, 1).unwrap();
    assert!(serial.ends_with(blake3::hash(&raw).as_bytes()));
    let mut parallel = Vec::new();
    compress_default_with_threads(&raw[..], &mut parallel, 19, 4).unwrap();
    assert_eq!(parallel, serial);
    let mut decoded = Vec::new();
    decompress_with_threads(&parallel[..], &mut decoded, 4).unwrap();
    assert_eq!(decoded, raw);
}

#[test]
fn repetitive_records_reuse_the_third_distance_without_changing_v16() {
    use std::fmt::Write as _;
    let mut records = String::new();
    for i in 0..10_000 {
        writeln!(
            records,
            r#"{{"id":{i},"status":"ok","group":{},"message":"job complete"}}"#,
            i % 37
        )
        .unwrap();
    }
    let raw = records.as_bytes();
    let mut legacy = Vec::new();
    compress_fast_v2_with_threads(raw, &mut legacy, 20, 1).unwrap();
    // Generated by the v1.6 compatibility writer at 24e9ec3.
    assert_eq!(
        format!("{:x}", Sha256::digest(&legacy)),
        "bd81407c6b8a86164adc8ded54c072b4ff5f2a8fed050a98e40eb7f0f2b60962"
    );
    let mut current = Vec::new();
    compress_default_with_threads(raw, &mut current, 20, 1).unwrap();
    assert!(current.len() < legacy.len());
    let mut decoded = Vec::new();
    decompress_with_threads(&current[..], &mut decoded, 2).unwrap();
    assert_eq!(decoded, raw);
}

#[test]
fn different_searches_share_buffers_and_keep_thread_determinism() {
    const SIZE: usize = 1 << 16;
    let mut fields = fixtures::seeded_bytes(SIZE);
    for row in fields.as_chunks_mut::<32>().0 {
        row[..16].copy_from_slice(b"record=12345678,");
        for byte in &mut row[16..] {
            *byte = b'0' + *byte % 10;
        }
    }
    let mut raw = fixtures::seeded_bytes(SIZE);
    raw.extend_from_slice(&fields);
    raw.extend(b"abcdefg!".repeat(SIZE / 8));
    raw.extend_from_slice(&fields);
    raw.extend(fixtures::seeded_bytes(SIZE - 1));
    let mut serial = Vec::new();
    compress_default_with_threads(&raw[..], &mut serial, 16, 1).unwrap();
    for workers in [1, 2, 4] {
        let mut archive = Vec::new();
        compress_default_with_threads(&raw[..], &mut archive, 16, workers).unwrap();
        assert_eq!(archive, serial);
        let mut restored = Vec::new();
        decompress_with_threads(&archive[..], &mut restored, workers).unwrap();
        assert_eq!(restored, raw);
    }
    let mut dense = Vec::new();
    trit_core::compress_dense(&raw[..], &mut dense, 16, 2).unwrap();
    assert!(dense.len() <= serial.len());
    let mut decoded = Vec::new();
    decompress_with_threads(&dense[..], &mut decoded, 2).unwrap();
    assert_eq!(decoded, raw);
}

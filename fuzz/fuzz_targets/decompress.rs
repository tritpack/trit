#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = trit_core::decompress(data, std::io::sink());

    // Bypass the header checksum barrier to exercise arbitrary modeled payloads.
    let mut archive = vec![0; 42];
    archive[..6].copy_from_slice(b"TRIT\x01\x01");
    archive[8] = 12;
    archive.extend_from_slice(&crc32c::crc32c(&archive).to_be_bytes());
    let payload = &data[..data.len().min(4095)];
    let raw_len = (payload.len() as u32 + 1).max(2);
    archive.extend_from_slice(&raw_len.to_be_bytes());
    archive.push(1);
    archive.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    archive.extend_from_slice(&[0; 4]);
    archive.extend_from_slice(payload);
    let _ = trit_core::decompress(archive.as_slice(), std::io::sink());
});

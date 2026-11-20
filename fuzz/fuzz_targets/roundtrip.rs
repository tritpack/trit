#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut archive = Vec::new();
    trit_core::compress(data, &mut archive).unwrap();
    let mut decoded = Vec::new();
    trit_core::decompress(archive.as_slice(), &mut decoded).unwrap();
    assert_eq!(decoded, data);
});

#![no_main]

use libfuzzer_sys::fuzz_target;
use trit_ssm::tssm::Tssm;

fuzz_target!(|data: &[u8]| {
    if let Ok(model) = Tssm::parse(data) {
        assert_eq!(model.to_bytes(), data);
    }

    // Reseal the trailer so mutations reach the field checks behind it.
    if data.len() >= 32 {
        let mut file = data[..data.len() - 32].to_vec();
        let digest = <sha2::Sha256 as sha2::Digest>::digest(&file);
        file.extend_from_slice(&digest);
        if let Ok(model) = Tssm::parse(&file) {
            assert_eq!(model.to_bytes(), file);
        }
    }
});

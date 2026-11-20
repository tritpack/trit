use proptest::prelude::*;
use trit_rans::{Error, RansDecoder, RansEncoder};

fn check(stream: &[(u16, bool)]) {
    let mut encoder = RansEncoder::new();
    for &(p, bit) in stream.iter().rev() {
        encoder.encode_bit(p, bit).unwrap();
    }
    let bytes = encoder.finish();
    let probs: Vec<_> = stream.iter().map(|x| x.0).collect();
    let bits: Vec<_> = stream.iter().map(|x| x.1).collect();
    assert_eq!(bytes, trit_rans_oracle::encode(&probs, &bits));
    let mut decoder = RansDecoder::new(&bytes).unwrap();
    for &(p, bit) in stream {
        assert_eq!(decoder.decode_bit(p), Ok(bit));
    }
    assert_eq!(decoder.finish(), Ok(()));
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 128,
        rng_seed: proptest::test_runner::RngSeed::Fixed(0x72616e73),
        ..ProptestConfig::default()
    })]
    #[test]
    fn random_oracle(stream in prop::collection::vec((1u16..=4095, any::<bool>()), 0..4096)) {
        check(&stream);
    }
}

#[test]
fn boundaries_and_skew() {
    for len in [0, 1, 2, 7, 8, 31, 256, 4096, 16384] {
        for p in [1, 2048, 4095] {
            for bit in [false, true] {
                check(&vec![(p, bit); len]);
            }
            check(&(0..len).map(|i| (p, i % 101 == 0)).collect::<Vec<_>>());
        }
    }
    assert_eq!(RansEncoder::new().finish(), [0, 0, 128, 0]);
}

#[test]
fn clamping_and_traits() {
    let mut encoder = RansEncoder::new();
    trit_rans::BitEncoder::encode_bit(&mut encoder, u16::MAX, true).unwrap();
    trit_rans::BitEncoder::encode_bit(&mut encoder, 0, false).unwrap();
    let bytes = encoder.finish();
    let mut decoder = RansDecoder::new(&bytes).unwrap();
    assert_eq!(
        trit_rans::BitDecoder::decode_bit(&mut decoder, 1),
        Ok(false)
    );
    assert_eq!(
        trit_rans::BitDecoder::decode_bit(&mut decoder, 4095),
        Ok(true)
    );
    decoder.finish().unwrap();
}

#[test]
fn malformed_input() {
    for len in 0..4 {
        assert!(matches!(
            RansDecoder::new(&[0; 4][..len]),
            Err(Error::Truncated)
        ));
    }
    for state in [0u32, (1 << 23) - 1, 1 << 31, u32::MAX] {
        assert!(matches!(
            RansDecoder::new(&state.to_le_bytes()),
            Err(Error::Corrupt)
        ));
    }
    let mut encoder = RansEncoder::new();
    for _ in 0..100 {
        encoder.encode_bit(1, true).unwrap();
    }
    let bytes = encoder.finish();
    for end in 4..bytes.len() {
        let mut decoder = RansDecoder::new(&bytes[..end]).unwrap();
        let mut failed = false;
        for _ in 0..100 {
            if decoder.decode_bit(1).is_err() {
                failed = true;
                break;
            }
        }
        assert!(failed);
    }
    let mut trailing = RansEncoder::new().finish();
    trailing.push(0);
    assert_eq!(
        RansDecoder::new(&trailing).unwrap().finish(),
        Err(Error::Corrupt)
    );
    assert_eq!(
        RansDecoder::new(&bytes).unwrap().finish(),
        Err(Error::Corrupt)
    );
}

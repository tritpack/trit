use sha2::{Digest, Sha256};
use trit_ssm::{BytePredictor, TernarySsm, is_valid_dist, tssm::Tssm};

fn predictor() -> TernarySsm {
    TernarySsm::new(Tssm::parse(include_bytes!("data/tiny.tssm")).unwrap())
}

// Same carry-less arithmetic coding equations as toy_coder.rs, with the
// byte adapter as the bit model instead of the baseline stack.
fn code(data: &[u8], len: usize, decode: bool) -> Vec<u8> {
    use trit_ssm::{BitCtx, BitModel, ByteToBit};
    let mut model = ByteToBit::new(predictor());
    let mut input = data.iter().copied().chain(std::iter::repeat(0));
    let mut value = if decode {
        (0..4).fold(0u32, |v, _| (v << 8) | u32::from(input.next().unwrap()))
    } else {
        0
    };
    let (mut lo, mut hi) = (0u32, u32::MAX);
    let mut out = Vec::new();
    for (i, byte) in data
        .iter()
        .copied()
        .chain(std::iter::repeat(0))
        .take(len)
        .enumerate()
    {
        let mut prefix = 0u8;
        for k in 0..8 {
            let p = u32::from(model.p1(&BitCtx {
                byte_index: i,
                bits_seen: k,
                prefix,
            }));
            let mid = lo + ((hi - lo) >> 12) * p;
            let bit = if decode {
                value <= mid
            } else {
                byte >> (7 - k) & 1 != 0
            };
            if bit {
                hi = mid;
            } else {
                lo = mid + 1;
            }
            model.update(bit);
            prefix = (prefix << 1) | u8::from(bit);
            while (lo ^ hi) & 0xFF00_0000 == 0 {
                if decode {
                    value = (value << 8) | u32::from(input.next().unwrap());
                } else {
                    out.push((hi >> 24) as u8);
                }
                lo <<= 8;
                hi = (hi << 8) | 0xFF;
            }
        }
        if decode {
            out.push(prefix);
        }
    }
    if !decode {
        out.extend_from_slice(&lo.to_be_bytes());
    }
    out
}

#[test]
fn byte_adapter_toy_coder_round_trips() {
    for data in [
        include_bytes!("data/empty.bin").as_slice(),
        include_bytes!("data/text.bin"),
        include_bytes!("data/random.bin"),
        include_bytes!("data/repeat.bin"),
    ] {
        let compressed = code(data, data.len(), false);
        assert_eq!(code(&compressed, data.len(), true), data);
    }
}

#[test]
fn golden_distributions_and_reset() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let mut reused = predictor();
    for line in include_str!("data/goldens.txt").lines() {
        let (name, expected) = line.split_once(' ').unwrap();
        let data = std::fs::read(root.join(name)).unwrap();
        reused.reset();
        let mut fresh = predictor();
        let mut hash = Sha256::new();
        for byte in std::iter::once(None).chain(data.iter().copied().map(Some)) {
            if let Some(b) = byte {
                reused.update(b);
                fresh.update(b);
            }
            let dist = reused.predict();
            assert_eq!(dist, fresh.predict());
            assert!(is_valid_dist(dist));
            assert_ne!(*dist, [256; 256]);
            for f in dist {
                hash.update(f.to_be_bytes());
            }
        }
        let actual = format!("{:x}", hash.finalize());
        println!("{name} {actual}");
        assert_eq!(actual, expected);
    }
    assert_eq!(reused.model_id().id, 1);
    assert_eq!(
        reused.model_id().weights_hash,
        Tssm::parse(include_bytes!("data/tiny.tssm"))
            .unwrap()
            .weights_hash()
    );
}

#[test]
#[ignore = "manual release throughput measurement with generated default weights"]
fn throughput() {
    let path = std::env::var("TSSM_BENCH_WEIGHTS").unwrap();
    let model = Tssm::parse(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(model.weights().config, trit_ssm::tssm::Config::DEFAULT);
    let bytes: usize = std::env::var("TSSM_BENCH_BYTES")
        .map(|s| s.parse().unwrap())
        .unwrap_or(100_000);
    assert!(bytes > 0);
    let mut model = TernarySsm::new(model);
    let mut best = 0;
    for trial in 1..=5 {
        model.reset();
        let start = std::time::Instant::now();
        for i in 0..bytes {
            model.update((i % 256) as u8);
            std::hint::black_box(model.predict());
        }
        let rate = bytes as u128 * 1_000_000_000 / start.elapsed().as_nanos();
        best = best.max(rate);
        println!("trial {trial}: {rate} bytes/s");
    }
    println!("best of 5: {best} bytes/s ({} KB/s, decimal)", best / 1000);
}

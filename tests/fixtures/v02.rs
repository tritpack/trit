pub const TINY: &[u8] = include_bytes!("../../crates/trit-ssm/tests/data/tiny.tssm");

fn tensor_data(id: u16) -> usize {
    let mut offset = 16;
    loop {
        let found = u16::from_be_bytes(TINY[offset..offset + 2].try_into().unwrap());
        let length_offset = offset + 4 + usize::from(TINY[offset + 3]) * 2 + 3;
        let data = length_offset + 4;
        if found == id {
            return data;
        }
        let len = u32::from_be_bytes(TINY[length_offset..data].try_into().unwrap()) as usize;
        offset = data + len;
        assert!(offset < TINY.len() - 32, "missing tensor {id:#06x}");
    }
}

pub fn corrupt_weights() -> Vec<(String, Vec<u8>, &'static str)> {
    let mut cases = Vec::new();
    for (name, offset, replacement, expected) in [
        ("magic", 0, vec![0], "not a .tssm file"),
        ("version", 4, vec![2], "unsupported .tssm version 2"),
        (
            "ternary code",
            tensor_data(0x0101),
            vec![0xff],
            "invalid ternary code 0b11",
        ),
        (
            "DECAY zero",
            tensor_data(0x0109),
            vec![0, 0],
            "tensor 0x0109: value out of range",
        ),
        (
            "DECAY above maximum",
            tensor_data(0x0109),
            vec![0x80, 0],
            "tensor 0x0109: value out of range",
        ),
        ("shape", 20, vec![0, 255], "tensor 0x0001: wrong shape"),
        (
            "too few tensors",
            14,
            vec![0, 15],
            "expected 16 tensors, found 15",
        ),
        (
            "too many tensors",
            14,
            vec![0, 17],
            "expected 16 tensors, found 17",
        ),
    ] {
        let mut bytes = TINY.to_vec();
        bytes[offset..offset + replacement.len()].copy_from_slice(&replacement);
        cases.push((name.to_owned(), bytes, expected));
    }
    for cut in [
        0,
        3,
        4,
        8,
        15,
        20,
        31,
        TINY.len() / 2,
        TINY.len() - 32,
        TINY.len() - 1,
    ] {
        cases.push((
            format!("truncated at {cut}"),
            TINY[..cut].to_vec(),
            if cut < 4 {
                "not a .tssm file"
            } else {
                "truncated .tssm file"
            },
        ));
    }
    let mut trailing = TINY.to_vec();
    trailing.push(0);
    cases.push((
        "trailing byte".to_owned(),
        trailing,
        "trailing bytes after .tssm trailer",
    ));
    let mut checksum = TINY.to_vec();
    *checksum.last_mut().unwrap() ^= 1;
    cases.push(("SHA-256".to_owned(), checksum, ".tssm checksum mismatch"));
    cases
}

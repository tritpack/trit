//! The coding path must be integer-only, so no source file in this crate
//! may mention a float type or float literal.

use std::fs;
use std::path::Path;

fn scan(dir: &Path, offenders: &mut Vec<String>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            scan(&path, offenders);
            continue;
        }
        if path.extension().is_none_or(|e| e != "rs") || path.ends_with("no_floats.rs") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        for (n, line) in text.lines().enumerate() {
            let code = line.split("//").next().unwrap();
            if has_float(code) {
                offenders.push(format!("{}:{}: {}", path.display(), n + 1, line.trim()));
            }
        }
    }
}

fn has_float(code: &str) -> bool {
    let b = code.as_bytes();
    let word = |i: usize, w: &str| {
        code[i..].starts_with(w)
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'))
            && b.get(i + w.len())
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || *c == b'_'))
    };
    (0..b.len()).any(|i| {
        word(i, "f32")
            || word(i, "f64")
            || (b[i] == b'.'
                && i > 0
                && b[i - 1].is_ascii_digit()
                && b.get(i + 1).is_some_and(u8::is_ascii_digit))
    })
}

#[test]
fn detector_works() {
    assert!(has_float("let x: f64 = 1;"));
    assert!(has_float("let x = 1.5;"));
    assert!(has_float("x as f32"));
    assert!(!has_float("for i in 0..=7 {}"));
    assert!(!has_float("let buf32 = f64_like;"));
}

#[test]
fn crate_has_no_floats() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut offenders = Vec::new();
    scan(&root.join("src"), &mut offenders);
    scan(&root.join("tests"), &mut offenders);
    assert!(
        offenders.is_empty(),
        "floats found:\n{}",
        offenders.join("\n")
    );
}

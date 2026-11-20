//! Whole-buffer compress/decompress over the vendored, unmodified libzpaq 7.15
//! (public domain, <https://github.com/zpaq/zpaq> at 9ab539f), for trit-bench only.
use std::ffi::{CStr, CString, c_char, c_int};
use std::io;

#[repr(C)]
struct RawResult {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn trit_zpaq_compress(input: *const u8, len: usize, method: *const c_char) -> *mut RawResult;
    fn trit_zpaq_decompress(input: *const u8, len: usize) -> *mut RawResult;
    fn trit_zpaq_ok(r: *const RawResult) -> c_int;
    fn trit_zpaq_data(r: *const RawResult) -> *const u8;
    fn trit_zpaq_len(r: *const RawResult) -> usize;
    fn trit_zpaq_error(r: *const RawResult) -> *const c_char;
    fn trit_zpaq_free(r: *mut RawResult);
}

fn take(r: *mut RawResult) -> io::Result<Vec<u8>> {
    if r.is_null() {
        return Err(io::Error::from(io::ErrorKind::OutOfMemory));
    }
    // SAFETY: `r` is a live result from the shim, read before it is freed exactly once.
    unsafe {
        let out = if trit_zpaq_ok(r) != 0 {
            let len = trit_zpaq_len(r);
            Ok(if len == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(trit_zpaq_data(r), len).to_vec()
            })
        } else {
            let msg = CStr::from_ptr(trit_zpaq_error(r)).to_string_lossy();
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("libzpaq: {msg}"),
            ))
        };
        trit_zpaq_free(r);
        out
    }
}

/// Compresses `input` as a ZPAQ stream with a libzpaq method string such as `"5"`.
pub fn compress(input: &[u8], method: &str) -> io::Result<Vec<u8>> {
    let method = CString::new(method).map_err(io::Error::other)?;
    // SAFETY: the shim only reads `input.len()` bytes and the NUL-terminated method.
    take(unsafe { trit_zpaq_compress(input.as_ptr(), input.len(), method.as_ptr()) })
}

/// Decompresses every block of a ZPAQ stream; non-empty input with no block is an error.
pub fn decompress(input: &[u8]) -> io::Result<Vec<u8>> {
    // SAFETY: the shim only reads `input.len()` bytes.
    take(unsafe { trit_zpaq_decompress(input.as_ptr(), input.len()) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_rejects_garbage() {
        let text = b"zpaq round trip ".repeat(1000);
        for input in [&b""[..], b"x", &text] {
            for method in ["1", "5"] {
                let packed = compress(input, method).unwrap();
                assert_eq!(decompress(&packed).unwrap(), input);
            }
        }
        assert!(compress(&text, "5").unwrap().len() < text.len() / 20);
        assert!(decompress(b"invalid").is_err());
        let packed = compress(&text, "5").unwrap();
        assert!(decompress(&packed[..packed.len() / 2]).is_err());
    }
}

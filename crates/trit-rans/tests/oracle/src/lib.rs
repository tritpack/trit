//! Test-only C oracle. Unsafe FFI is confined here, not in the production crate.

#![cfg(feature = "compile-oracle")]

unsafe extern "C" {
    fn oracle_encode(
        probs: *const u16,
        bits: *const u8,
        len: usize,
        output: *mut u8,
        capacity: usize,
    ) -> usize;
}

pub fn encode(probs: &[u16], bits: &[bool]) -> Vec<u8> {
    assert_eq!(probs.len(), bits.len());
    assert!(probs.iter().all(|p| (1..=4095).contains(p)));
    let bits: Vec<u8> = bits.iter().map(|&bit| u8::from(bit)).collect();
    let mut output = vec![0; bits.len().checked_mul(2).unwrap().checked_add(4).unwrap()];
    // SAFETY: inputs have equal lengths and valid probabilities. Each symbol
    // emits at most two bytes (12-bit precision), plus the four-byte flush.
    // All pointers remain valid for the call and the output is exclusively held.
    let len = unsafe {
        oracle_encode(
            probs.as_ptr(),
            bits.as_ptr(),
            bits.len(),
            output.as_mut_ptr(),
            output.len(),
        )
    };
    output.split_off(output.len() - len)
}

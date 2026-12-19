//! Ternary weight matrices: 2-bit packing and the requantizing matvec
//! (v0.2 spec, section 3).
//!
//! Weights are `{-1, 0, +1}`. A packed row holds four weights per byte, the
//! first in the low two bits, coded `00 = 0`, `01 = +1`, `10 = -1`; `11` is
//! invalid. Each row is padded to a whole byte with zero codes.

use crate::qmath::{rshr, sat16};

/// Largest requant shift accepted; it keeps [`rshr`]'s rounding bias in range.
pub const MAX_SHIFT: u8 = 62;

/// Largest column count: `|acc| <= cols * 32768` must fit an `i32`.
pub const MAX_COLS: usize = u16::MAX as usize;

/// Bytes per packed row of `cols` weights.
#[inline]
pub const fn packed_row_len(cols: usize) -> usize {
    cols.div_ceil(4)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TernaryError {
    /// The data length does not match `rows x cols`.
    Length,
    /// A weight outside `-1..=1`.
    WeightRange,
    /// A `11` code.
    InvalidCode,
    /// A nonzero code in a row's padding.
    NonZeroPadding,
    /// A shift above [`MAX_SHIFT`].
    Shift,
    /// More than [`MAX_COLS`] columns.
    TooWide,
}

impl std::fmt::Display for TernaryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Length => "ternary data length does not match its shape",
            Self::WeightRange => "ternary weight outside -1..=1",
            Self::InvalidCode => "invalid ternary code 0b11",
            Self::NonZeroPadding => "nonzero ternary row padding",
            Self::Shift => "requant shift above 62",
            Self::TooWide => "ternary matrix wider than 65535 columns",
        })
    }
}

impl std::error::Error for TernaryError {}

/// Requantizes an accumulator: `sat16(rshr(acc * m, s))`, product in `i64`.
#[inline]
pub const fn requant(acc: i32, m: u16, s: u8) -> i16 {
    sat16(rshr(acc as i64 * m as i64, s as u32))
}

/// A `rows x cols` ternary matrix with its requant pair `(m, s)`.
///
/// `y = W u` maps `cols` inputs to `rows` outputs:
/// `y_j = sat16(rshr(sum_i W[j][i] * u_i * m, s))`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TernaryMatrix {
    rows: usize,
    cols: usize,
    m: u16,
    s: u8,
    packed: Vec<u8>,
    /// The same weights unpacked row-major, for [`matvec`](Self::matvec).
    weights: Vec<i8>,
    /// Sign-extended weights for packed i16 dot products.
    wide: Vec<i16>,
}

impl TernaryMatrix {
    /// Builds a matrix from row-major weights in `-1..=1`.
    pub fn from_weights(
        rows: usize,
        cols: usize,
        weights: &[i8],
        m: u16,
        s: u8,
    ) -> Result<Self, TernaryError> {
        Self::check_shape(rows, cols, s)?;
        if Some(weights.len()) != rows.checked_mul(cols) {
            return Err(TernaryError::Length);
        }
        if weights.iter().any(|w| !(-1..=1).contains(w)) {
            return Err(TernaryError::WeightRange);
        }
        let row_len = packed_row_len(cols);
        let mut packed = vec![0u8; rows * row_len];
        if cols > 0 {
            for (row, out) in weights.chunks(cols).zip(packed.chunks_mut(row_len)) {
                for (i, &w) in row.iter().enumerate() {
                    let code = match w {
                        1 => 0b01,
                        -1 => 0b10,
                        _ => 0b00,
                    };
                    out[i / 4] |= code << (2 * (i % 4));
                }
            }
        }
        Ok(Self {
            rows,
            cols,
            m,
            s,
            packed,
            weights: weights.to_vec(),
            wide: weights.iter().map(|&w| i16::from(w)).collect(),
        })
    }

    /// Builds a matrix from packed rows, rejecting `11` codes and nonzero
    /// padding so that every matrix has exactly one encoding.
    pub fn from_packed(
        rows: usize,
        cols: usize,
        packed: &[u8],
        m: u16,
        s: u8,
    ) -> Result<Self, TernaryError> {
        Self::check_shape(rows, cols, s)?;
        let row_len = packed_row_len(cols);
        if Some(packed.len()) != rows.checked_mul(row_len) {
            return Err(TernaryError::Length);
        }
        let mut weights = Vec::with_capacity(rows * cols);
        if row_len > 0 {
            for row in packed.chunks(row_len) {
                for i in 0..row_len * 4 {
                    let code = (row[i / 4] >> (2 * (i % 4))) & 0b11;
                    if code == 0b11 {
                        return Err(TernaryError::InvalidCode);
                    }
                    if i >= cols {
                        if code != 0 {
                            return Err(TernaryError::NonZeroPadding);
                        }
                        continue;
                    }
                    weights.push(match code {
                        0b01 => 1,
                        0b10 => -1,
                        _ => 0,
                    });
                }
            }
        }
        let wide = weights.iter().map(|&w| i16::from(w)).collect();
        Ok(Self {
            rows,
            cols,
            m,
            s,
            packed: packed.to_vec(),
            weights,
            wide,
        })
    }

    fn check_shape(rows: usize, cols: usize, s: u8) -> Result<(), TernaryError> {
        if cols > MAX_COLS {
            return Err(TernaryError::TooWide);
        }
        if s > MAX_SHIFT {
            return Err(TernaryError::Shift);
        }
        rows.checked_mul(cols).ok_or(TernaryError::Length)?;
        Ok(())
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn m(&self) -> u16 {
        self.m
    }

    pub fn s(&self) -> u8 {
        self.s
    }

    /// Packed rows, `rows * packed_row_len(cols)` bytes.
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    /// Unpacked row-major weights in `-1..=1`.
    pub fn weights(&self) -> &[i8] {
        &self.weights
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn wide_weights(&self) -> &[i16] {
        &self.wide
    }

    /// Reference kernel: walks the packed codes and adds, subtracts or skips.
    ///
    /// Panics unless `u.len() == cols` and `y.len() == rows`.
    pub fn matvec_scalar(&self, u: &[i16], y: &mut [i16]) {
        assert_eq!(u.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        let row_len = packed_row_len(self.cols);
        for (j, out) in y.iter_mut().enumerate() {
            let row = &self.packed[j * row_len..(j + 1) * row_len];
            let mut acc: i32 = 0;
            for (i, &x) in u.iter().enumerate() {
                match (row[i / 4] >> (2 * (i % 4))) & 0b11 {
                    0b01 => acc += i32::from(x),
                    0b10 => acc -= i32::from(x),
                    _ => {}
                }
            }
            *out = requant(acc, self.m, self.s);
        }
    }

    /// Fast kernel, bit-identical to [`matvec_scalar`](Self::matvec_scalar):
    /// AVX2 packed i16 dot products when available, otherwise portable
    /// multiply-accumulates (fixed-width at the SSM dimensions). Integer sums
    /// fit i32, so the order of additions cannot change the result.
    ///
    /// Panics unless `u.len() == cols` and `y.len() == rows`.
    pub fn matvec(&self, u: &[i16], y: &mut [i16]) {
        assert_eq!(u.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        if crate::kernels::matvec(&self.wide, u, y, self.m, self.s) {
            return;
        }
        match self.cols {
            32 => return self.matvec_fixed::<32>(u.try_into().unwrap(), y),
            64 => return self.matvec_fixed::<64>(u.try_into().unwrap(), y),
            128 => return self.matvec_fixed::<128>(u.try_into().unwrap(), y),
            _ => {}
        }
        if self.cols == 0 {
            y.fill(requant(0, self.m, self.s));
            return;
        }
        for (out, row) in y.iter_mut().zip(self.weights.chunks_exact(self.cols)) {
            let acc: i32 = row
                .iter()
                .zip(u)
                .map(|(&w, &x)| i32::from(w) * i32::from(x))
                .sum();
            *out = requant(acc, self.m, self.s);
        }
    }

    fn matvec_fixed<const N: usize>(&self, u: &[i16; N], y: &mut [i16]) {
        for (out, row) in y.iter_mut().zip(self.wide.as_chunks::<N>().0) {
            let mut acc = 0i32;
            for i in 0..N {
                acc += i32::from(row[i]) * i32::from(u[i]);
            }
            *out = requant(acc, self.m, self.s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn packing_layout() {
        let w = [1, -1, 0, 1, -1];
        let t = TernaryMatrix::from_weights(1, 5, &w, 1, 0).unwrap();
        assert_eq!(t.packed(), &[0b01_00_10_01, 0b10]);
        let back = TernaryMatrix::from_packed(1, 5, t.packed(), 1, 0).unwrap();
        assert_eq!(back, t);
        assert_eq!(back.weights(), &w);
    }

    #[test]
    fn rejects_bad_packing() {
        assert_eq!(
            TernaryMatrix::from_packed(1, 4, &[0b11 << 4], 1, 0),
            Err(TernaryError::InvalidCode)
        );
        assert_eq!(
            TernaryMatrix::from_packed(1, 5, &[0, 0b01 << 2], 1, 0),
            Err(TernaryError::NonZeroPadding)
        );
        assert_eq!(
            TernaryMatrix::from_packed(1, 5, &[0, 0b11 << 6], 1, 0),
            Err(TernaryError::InvalidCode)
        );
        assert_eq!(
            TernaryMatrix::from_packed(2, 5, &[0, 0, 0], 1, 0),
            Err(TernaryError::Length)
        );
        assert_eq!(
            TernaryMatrix::from_packed(1, 4, &[0], 1, 63),
            Err(TernaryError::Shift)
        );
        assert_eq!(
            TernaryMatrix::from_weights(1, 2, &[2, 0], 1, 0),
            Err(TernaryError::WeightRange)
        );
        assert_eq!(
            TernaryMatrix::from_weights(1, 65536, &[], 1, 0),
            Err(TernaryError::TooWide)
        );
    }

    #[test]
    fn matvec_extremes_do_not_overflow() {
        let cols = MAX_COLS;
        let t = TernaryMatrix::from_weights(
            2,
            cols,
            &[[-1i8; MAX_COLS], [1; MAX_COLS]].concat(),
            1,
            16,
        )
        .unwrap();
        let u = vec![i16::MIN; cols];
        let (mut a, mut b) = ([0; 2], [0; 2]);
        t.matvec_scalar(&u, &mut a);
        t.matvec(&u, &mut b);
        // 65535 * 32768 / 2^16 = 32767.5, rounded half up and saturated.
        assert_eq!(a, [i16::MAX, -32767]);
        assert_eq!(a, b);
    }

    #[test]
    fn matvec_simd_extremes() {
        for cols in [16, 65520] {
            let w: Vec<_> = (0..5 * cols)
                .map(|i| if (i / cols) % 2 == 0 { -1 } else { 1 })
                .collect();
            for shift in [0, 16, 62] {
                let t = TernaryMatrix::from_weights(5, cols, &w, u16::MAX, shift).unwrap();
                let u = vec![i16::MIN; cols];
                let (mut expected, mut got) = ([0; 5], [0; 5]);
                t.matvec_scalar(&u, &mut expected);
                t.matvec(&u, &mut got);
                assert_eq!(got, expected);
            }
        }
    }

    #[test]
    fn requant_matches_spec() {
        assert_eq!(requant(300, 1, 0), 300);
        assert_eq!(requant(3, 1, 1), 2);
        assert_eq!(requant(-3, 1, 1), -1);
        assert_eq!(requant(1 << 22, u16::MAX, 8), i16::MAX);
        assert_eq!(requant(-(1 << 22), u16::MAX, 8), i16::MIN);
        assert_eq!(requant(-(1 << 22), u16::MAX, 62), 0);
    }

    fn matrix_and_input() -> impl Strategy<Value = (usize, usize, Vec<i8>, Vec<i16>, u16, u8)> {
        (
            0usize..12,
            prop_oneof![0usize..300, Just(32), Just(64), Just(128)],
        )
            .prop_flat_map(|(rows, cols)| {
                (
                    Just(rows),
                    Just(cols),
                    proptest::collection::vec(-1i8..=1, rows * cols),
                    proptest::collection::vec(any::<i16>(), cols),
                    any::<u16>(),
                    0u8..=MAX_SHIFT,
                )
            })
    }

    proptest! {
        #[test]
        fn kernels_agree((rows, cols, w, u, m, s) in matrix_and_input()) {
            let t = TernaryMatrix::from_weights(rows, cols, &w, m, s).unwrap();
            prop_assert_eq!(&TernaryMatrix::from_packed(rows, cols, t.packed(), m, s).unwrap(), &t);
            let mut a = vec![0; rows];
            let mut b = vec![0; rows];
            t.matvec_scalar(&u, &mut a);
            t.matvec(&u, &mut b);
            prop_assert_eq!(&a, &b);
            match cols {
                32 => t.matvec_fixed::<32>(u.as_slice().try_into().unwrap(), &mut b),
                64 => t.matvec_fixed::<64>(u.as_slice().try_into().unwrap(), &mut b),
                128 => t.matvec_fixed::<128>(u.as_slice().try_into().unwrap(), &mut b),
                _ => {}
            }
            prop_assert_eq!(&a, &b);
            for (j, &y) in a.iter().enumerate() {
                let acc: i64 = (0..cols).map(|i| i64::from(w[j * cols + i]) * i64::from(u[i])).sum();
                let want = (rshr(acc * i64::from(m), u32::from(s))).clamp(-32768, 32767);
                prop_assert_eq!(i64::from(y), want);
            }
        }
    }
}

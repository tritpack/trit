//! Runtime-dispatched integer kernels. Unsafe code is confined to AVX2
//! intrinsics over checked slices; the portable paths remain the references.

#[derive(Clone, Copy)]
pub(crate) struct Head {
    pub a: i64,
    pub dt: i64,
    pub skip: i16,
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use std::arch::x86_64::*;

    use super::Head;
    use crate::qmath::{rshr, sat16};
    use crate::ternary::requant;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn matvec(w: &[i16], u: &[i16], y: &mut [i16], m: u16, s: u8) {
        // The caller checks dimensions and that cols is a multiple of 16.
        // Every lane and the final reduction fit i32: |sum| <= 65535*32768.
        unsafe {
            for (row, out) in w.chunks_exact(u.len()).zip(y) {
                let mut acc = _mm256_setzero_si256();
                for i in (0..u.len()).step_by(16) {
                    let a = _mm256_loadu_si256(row.as_ptr().add(i).cast());
                    let b = _mm256_loadu_si256(u.as_ptr().add(i).cast());
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
                }
                let sum = _mm_add_epi32(
                    _mm256_castsi256_si128(acc),
                    _mm256_extracti128_si256::<1>(acc),
                );
                let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0x4e>(sum));
                let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0xb1>(sum));
                *out = requant(_mm_cvtsi128_si32(sum), m, s);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn recurrent(
        s: &mut [i32; 16],
        b: &[i16; 16],
        c: &[i16; 16],
        a: i64,
        dx: i64,
    ) -> i64 {
        // Four lanes at a time. Each load/store covers exactly four elements
        // of these fixed-size arrays. All products and sums fit signed i64.
        unsafe {
            let zero = _mm256_setzero_si256();
            let a = _mm256_set1_epi64x(a);
            let dx = _mm256_set1_epi64x(dx);
            let bias = _mm256_set1_epi64x(16384);
            let limit = _mm256_set1_epi64x(1 << 30);
            let lower = _mm256_set1_epi64x(-(1 << 30));
            let mut acc = zero;
            for i in (0..16).step_by(4) {
                let state = _mm256_cvtepi32_epi64(_mm_loadu_si128(s.as_ptr().add(i).cast()));
                let b = _mm256_cvtepi16_epi64(_mm_loadl_epi64(b.as_ptr().add(i).cast()));
                let c = _mm256_cvtepi16_epi64(_mm_loadl_epi64(c.as_ptr().add(i).cast()));
                let product = _mm256_add_epi64(_mm256_mul_epi32(a, state), bias);
                let sign = _mm256_cmpgt_epi64(zero, product);
                let decayed = _mm256_or_si256(
                    _mm256_srli_epi64::<15>(product),
                    _mm256_slli_epi64::<49>(sign),
                );
                let state = _mm256_add_epi64(decayed, _mm256_mul_epi32(dx, b));
                let state = _mm256_blendv_epi8(state, limit, _mm256_cmpgt_epi64(state, limit));
                let state = _mm256_blendv_epi8(state, lower, _mm256_cmpgt_epi64(lower, state));
                acc = _mm256_add_epi64(acc, _mm256_mul_epi32(state, c));
                let packed = _mm256_shuffle_epi32::<0x88>(state);
                let packed = _mm256_permute4x64_epi64::<0xd8>(packed);
                _mm_storeu_si128(s.as_mut_ptr().add(i).cast(), _mm256_castsi256_si128(packed));
            }
            let sum = _mm_add_epi64(
                _mm256_castsi256_si128(acc),
                _mm256_extracti128_si256::<1>(acc),
            );
            let sum = _mm_add_epi64(sum, _mm_unpackhi_epi64(sum, sum));
            _mm_cvtsi128_si64(sum)
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn head(
        s: &mut [i32],
        xs: &[i16],
        b: &[i16; 16],
        c: &[i16; 16],
        params: Head,
        y: &mut [i16],
    ) {
        let Head { a, dt, skip } = params;
        for ((s, &x), y) in s.as_chunks_mut::<16>().0.iter_mut().zip(xs).zip(y) {
            // SAFETY: the chunk is exactly 16 elements, with the same
            // numerical bounds and AVX2 feature as the caller.
            let acc = unsafe { recurrent(s, b, c, a, rshr(dt * i64::from(x), 12)) };
            *y = sat16(rshr(acc, 16) + rshr(i64::from(skip) * i64::from(x), 12));
        }
    }
}

pub(crate) fn matvec(w: &[i16], u: &[i16], y: &mut [i16], m: u16, s: u8) -> bool {
    #[cfg(target_arch = "x86_64")]
    if !u.is_empty() && u.len().is_multiple_of(16) && std::is_x86_feature_detected!("avx2") {
        assert_eq!(w.len(), u.len() * y.len());
        // SAFETY: checked dimensions, 16-element blocks and AVX2 support.
        #[allow(unsafe_code)]
        unsafe {
            x86::matvec(w, u, y, m, s);
        }
        return true;
    }
    let _ = (w, u, y, m, s);
    false
}

pub(crate) fn head(
    s: &mut [i32],
    xs: &[i16],
    b: &[i16; 16],
    c: &[i16; 16],
    params: Head,
    y: &mut [i16],
) -> bool {
    assert_eq!(s.len(), xs.len() * 16);
    assert_eq!(xs.len(), y.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: checked dimensions and AVX2 support; the loader bounds
        // decay to u15, dt to u16 and the state is always sat30-clamped.
        #[allow(unsafe_code)]
        unsafe {
            x86::head(s, xs, b, c, params, y);
        }
        return true;
    }
    let _ = (s, xs, b, c, params.a, params.dt, params.skip, y);
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qmath::{rshr, sat16, sat30};
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn head_matches_reference(
            state in prop::collection::vec(-(1i32 << 30)..=1<<30, 128),
            xs in prop::array::uniform8(any::<i16>()),
            b in prop::array::uniform16(any::<i16>()),
            c in prop::array::uniform16(any::<i16>()),
            a in prop_oneof![1i64..=32767, Just(1), Just(32767)],
            dt in prop_oneof![0i64..=65535, Just(0), Just(65535)],
            skip in any::<i16>(),
        ) {
            let mut expected = state.clone();
            let mut want = [0; 8];
            for ((s, &x), y) in expected.as_chunks_mut::<16>().0.iter_mut().zip(&xs).zip(&mut want) {
                let dx = rshr(dt * i64::from(x), 12);
                let mut sum = 0;
                for i in 0..16 {
                    s[i] = sat30(rshr(a * i64::from(s[i]), 15) + dx * i64::from(b[i]));
                    sum += i64::from(s[i]) * i64::from(c[i]);
                }
                *y = sat16(rshr(sum, 16) + rshr(i64::from(skip) * i64::from(x), 12));
            }
            let mut actual = state.clone();
            let mut got = [0; 8];
            if head(&mut actual, &xs, &b, &c, Head { a, dt, skip }, &mut got) {
                prop_assert_eq!(actual, expected);
                prop_assert_eq!(got, want);
            } else {
                prop_assert_eq!(actual, state);
            }
        }
    }

    #[test]
    fn saturated_head_edges() {
        for old in [-(1 << 30), 0, 1 << 30] {
            for x in [i16::MIN, i16::MAX] {
                let mut s = [old; 16];
                let mut y = [0];
                if head(
                    &mut s,
                    &[x],
                    &[i16::MIN; 16],
                    &[i16::MIN; 16],
                    Head {
                        a: 32767,
                        dt: 65535,
                        skip: 0,
                    },
                    &mut y,
                ) {
                    let expected = sat30(
                        rshr(32767 * i64::from(old), 15)
                            + rshr(65535 * i64::from(x), 12) * i64::from(i16::MIN),
                    );
                    assert_eq!(s, [expected; 16]);
                    assert_eq!(
                        y[0],
                        sat16(rshr(i64::from(expected) * i64::from(i16::MIN) * 16, 16))
                    );
                }
            }
        }
    }
}

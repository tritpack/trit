use super::Four;
use crate::qmath::SAT30_MAX;
use crate::ternary::{TernaryMatrix, requant};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn matvec(m: &TernaryMatrix, u: &[Four<i16>], y: &mut [Four<i16>]) {
        let mut paired = [[0i16; 8]; 64];
        let inputs = &mut paired[..u.len() / 2];
        // SAFETY: SSM widths are multiples of two and at most 128.
        unsafe {
            for (pair, dest) in u.as_chunks::<2>().0.iter().zip(inputs.iter_mut()) {
                let lo = _mm_loadl_epi64(pair[0].as_ptr().cast());
                let hi = _mm_loadl_epi64(pair[1].as_ptr().cast());
                let v = _mm_unpacklo_epi16(lo, hi);
                _mm_storeu_si128(dest.as_mut_ptr().cast(), v);
            }
            for (row, out) in m.weights().chunks_exact(u.len()).zip(y) {
                let mut a = _mm256_setzero_si256();
                for (j, weights) in row.as_chunks::<4>().0.iter().enumerate() {
                    let lo = i32::from(weights[0]) & 0xffff | (i32::from(weights[1]) << 16);
                    let hi = i32::from(weights[2]) & 0xffff | (i32::from(weights[3]) << 16);
                    let w = _mm256_setr_epi32(lo, lo, lo, lo, hi, hi, hi, hi);
                    let v = _mm256_loadu_si256(inputs.as_ptr().add(j * 2).cast());
                    a = _mm256_add_epi32(a, _mm256_madd_epi16(v, w));
                }
                let mut acc = [0i32; 4];
                _mm_storeu_si128(
                    acc.as_mut_ptr().cast(),
                    _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a)),
                );
                *out = acc.map(|v| requant(v, m.m(), m.s()));
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn recurrent(
        s: &mut [Four<i32>],
        b: &[Four<i16>; 16],
        c: &[Four<i16>; 16],
        a: Four<i32>,
        dx: Four<i32>,
    ) -> Four<i64> {
        let mut out = [0; 4];
        // SAFETY: each SIMD load/store fits in the four-element array.
        unsafe {
            let a = _mm256_cvtepi32_epi64(_mm_loadu_si128(a.as_ptr().cast()));
            let dx = _mm256_cvtepi32_epi64(_mm_loadu_si128(dx.as_ptr().cast()));
            let zero = _mm256_setzero_si256();
            let max = _mm256_set1_epi64x(i64::from(SAT30_MAX));
            let min = _mm256_set1_epi64x(-i64::from(SAT30_MAX));
            let mut acc = zero;
            for ((s, b), c) in s.iter_mut().zip(b).zip(c) {
                let prev = _mm256_cvtepi32_epi64(_mm_loadu_si128(s.as_ptr().cast()));
                let b = _mm256_cvtepi16_epi64(_mm_loadl_epi64(b.as_ptr().cast()));
                let c = _mm256_cvtepi16_epi64(_mm_loadl_epi64(c.as_ptr().cast()));
                let p = _mm256_add_epi64(_mm256_mul_epi32(a, prev), _mm256_set1_epi64x(1 << 14));
                let p = _mm256_or_si256(
                    _mm256_srli_epi64::<15>(p),
                    _mm256_slli_epi64::<49>(_mm256_cmpgt_epi64(zero, p)),
                );
                let v = _mm256_add_epi64(p, _mm256_mul_epi32(dx, b));
                let v = _mm256_blendv_epi8(v, max, _mm256_cmpgt_epi64(v, max));
                let v = _mm256_blendv_epi8(v, min, _mm256_cmpgt_epi64(min, v));
                let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_shuffle_epi32::<0x88>(v));
                _mm_storeu_si128(s.as_mut_ptr().cast(), _mm256_castsi256_si128(packed));
                acc = _mm256_add_epi64(acc, _mm256_mul_epi32(v, c));
            }
            _mm256_storeu_si256(out.as_mut_ptr().cast(), acc);
        }
        out
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn matvec(m: &TernaryMatrix, u: &[Four<i16>], y: &mut [Four<i16>]) {
        // SAFETY: every input vector has four elements.
        unsafe {
            for (row, out) in m.weights().chunks_exact(u.len()).zip(y) {
                let mut acc = vdupq_n_s32(0);
                for (&w, v) in row.iter().zip(u) {
                    acc = vmlal_n_s16(acc, vld1_s16(v.as_ptr()), i16::from(w));
                }
                let mut lanes = [0; 4];
                vst1q_s32(lanes.as_mut_ptr(), acc);
                *out = lanes.map(|a| requant(a, m.m(), m.s()));
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn recurrent(
        s: &mut [Four<i32>],
        b: &[Four<i16>; 16],
        c: &[Four<i16>; 16],
        a: Four<i32>,
        dx: Four<i32>,
    ) -> Four<i64> {
        let mut out = [0; 4];
        // SAFETY: each SIMD load/store fits in its four-element array.
        unsafe {
            let a = vld1q_s32(a.as_ptr());
            let dx = vld1q_s32(dx.as_ptr());
            let max = vdupq_n_s64(i64::from(SAT30_MAX));
            let min = vdupq_n_s64(-i64::from(SAT30_MAX));
            let mut lo = vdupq_n_s64(0);
            let mut hi = lo;
            let clamp = |v| {
                let v = vbslq_s64(vcgtq_s64(v, max), max, v);
                vbslq_s64(vcltq_s64(v, min), min, v)
            };
            for ((s, b), c) in s.iter_mut().zip(b).zip(c) {
                let prev = vld1q_s32(s.as_ptr());
                let b = vmovl_s16(vld1_s16(b.as_ptr()));
                let c = vmovl_s16(vld1_s16(c.as_ptr()));
                let next_lo = clamp(vmlal_s32(
                    vrshrq_n_s64::<15>(vmull_s32(vget_low_s32(a), vget_low_s32(prev))),
                    vget_low_s32(dx),
                    vget_low_s32(b),
                ));
                let next_hi = clamp(vmlal_high_s32(
                    vrshrq_n_s64::<15>(vmull_high_s32(a, prev)),
                    dx,
                    b,
                ));
                let next = vmovn_high_s64(vmovn_s64(next_lo), next_hi);
                vst1q_s32(s.as_mut_ptr(), next);
                lo = vmlal_s32(lo, vget_low_s32(next), vget_low_s32(c));
                hi = vmlal_high_s32(hi, next, c);
            }
            vst1q_s64(out.as_mut_ptr(), lo);
            vst1q_s64(out.as_mut_ptr().add(2), hi);
        }
        out
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) use arm::{matvec, recurrent};
#[cfg(target_arch = "x86_64")]
pub(super) use x86::{matvec, recurrent};

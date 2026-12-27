use super::Four;
use crate::qmath::SAT30_MAX;
use crate::ternary::TernaryMatrix;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn matvec(m: &TernaryMatrix, u: &[Four<i16>], y: &mut [Four<i16>]) {
        let mut inputs = [[0i16; 128]; 4];
        for (i, v) in u.iter().enumerate() {
            for lane in 0..4 {
                inputs[lane][i] = v[lane];
            }
        }
        // SAFETY: SSM widths are multiples of 16 and at most 128. Each
        // row is read in 16-element blocks that are reused by all streams.
        unsafe {
            for (row, out) in m.wide_weights().chunks_exact(u.len()).zip(y) {
                let mut acc = [_mm256_setzero_si256(); 4];
                for (i, weights) in row.as_chunks::<16>().0.iter().enumerate() {
                    let w = _mm256_loadu_si256(weights.as_ptr().cast());
                    for lane in 0..4 {
                        let v = _mm256_loadu_si256(inputs[lane].as_ptr().add(i * 16).cast());
                        acc[lane] = _mm256_add_epi32(acc[lane], _mm256_madd_epi16(v, w));
                    }
                }
                let ab = _mm256_hadd_epi32(acc[0], acc[1]);
                let cd = _mm256_hadd_epi32(acc[2], acc[3]);
                let sums = _mm256_hadd_epi32(ab, cd);
                let sums = _mm_add_epi32(
                    _mm256_castsi256_si128(sums),
                    _mm256_extracti128_si256::<1>(sums),
                );
                crate::kernels::requant4(sums, out, m.m(), m.s());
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
        if dx.iter().all(|&x| x.unsigned_abs() <= 32768) {
            // SAFETY: the i32 update fits for bounded dx; each pair has 8 lanes.
            return unsafe { recurrent32(s, b, c, a, dx) };
        }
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

    #[target_feature(enable = "avx2")]
    unsafe fn recurrent32(
        s: &mut [Four<i32>],
        b: &[Four<i16>; 16],
        c: &[Four<i16>; 16],
        a: Four<i32>,
        dx: Four<i32>,
    ) -> Four<i64> {
        // For active lanes, a <= 32767, so the rounded decay has absolute
        // value below 2^30, and |dx * b| <= 2^30. Inactive lanes have dx=0.
        unsafe {
            let a = _mm256_broadcastsi128_si256(_mm_loadu_si128(a.as_ptr().cast()));
            let dx = _mm256_broadcastsi128_si256(_mm_loadu_si128(dx.as_ptr().cast()));
            let mask = _mm256_set1_epi32(32767);
            let bias = _mm256_set1_epi32(16384);
            let max = _mm256_set1_epi32(SAT30_MAX);
            let min = _mm256_set1_epi32(-SAT30_MAX);
            let mut even = _mm256_setzero_si256();
            let mut odd = even;
            for ((s, b), c) in s
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(b.as_chunks::<2>().0)
                .zip(c.as_chunks::<2>().0)
            {
                let old = _mm256_loadu_si256(s.as_ptr().cast());
                let b = _mm256_cvtepi16_epi32(_mm_loadu_si128(b.as_ptr().cast()));
                let c = _mm256_cvtepi16_epi32(_mm_loadu_si128(c.as_ptr().cast()));
                let hi = _mm256_mullo_epi32(_mm256_srai_epi32::<15>(old), a);
                let lo = _mm256_mullo_epi32(_mm256_and_si256(old, mask), a);
                let decay =
                    _mm256_add_epi32(hi, _mm256_srai_epi32::<15>(_mm256_add_epi32(lo, bias)));
                let next = _mm256_add_epi32(decay, _mm256_mullo_epi32(dx, b));
                let next = _mm256_max_epi32(min, _mm256_min_epi32(max, next));
                _mm256_storeu_si256(s.as_mut_ptr().cast(), next);
                even = _mm256_add_epi64(even, _mm256_mul_epi32(next, c));
                odd = _mm256_add_epi64(
                    odd,
                    _mm256_mul_epi32(_mm256_srli_epi64::<32>(next), _mm256_srli_epi64::<32>(c)),
                );
            }
            let combine =
                |v| _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let even = combine(even);
            let odd = combine(odd);
            let mut out = [0; 4];
            _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_unpacklo_epi64(even, odd));
            _mm_storeu_si128(
                out.as_mut_ptr().add(2).cast(),
                _mm_unpackhi_epi64(even, odd),
            );
            out
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use crate::ternary::requant;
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
            if vmaxvq_u32(vreinterpretq_u32_s32(vabsq_s32(dx))) <= 32768 {
                let neg_decay = vshlq_n_s32::<16>(vnegq_s32(a));
                let mut lo = vdupq_n_s64(0);
                let mut hi = lo;
                for ((state, b), c) in s.iter_mut().zip(b).zip(c) {
                    let prev = vld1q_s32(state.as_ptr());
                    let b = vmovl_s16(vld1_s16(b.as_ptr()));
                    let c = vmovl_s16(vld1_s16(c.as_ptr()));
                    let next = crate::kernels::neon_update(prev, neg_decay, dx, b);
                    vst1q_s32(state.as_mut_ptr(), next);
                    lo = vmlal_s32(lo, vget_low_s32(next), vget_low_s32(c));
                    hi = vmlal_high_s32(hi, next, c);
                }
                vst1q_s64(out.as_mut_ptr(), lo);
                vst1q_s64(out.as_mut_ptr().add(2), hi);
                return out;
            }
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

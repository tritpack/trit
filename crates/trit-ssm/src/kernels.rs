//! Runtime-dispatched integer kernels. Unsafe code is confined to AVX2 and NEON
//! intrinsics over checked slices; the portable paths remain the references.

#[derive(Clone, Copy)]
pub(crate) struct Head {
    pub a: i64,
    pub dt: i64,
    pub skip: i16,
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod arm {
    use super::Head;
    use crate::qmath::{SAT30_MAX, rshr, sat16};
    use std::arch::aarch64::*;

    // vqrdmulh rounds a Q31 product exactly as rshr does. Use two
    // negative factors so even the inactive batch decay (1 << 15)
    // is representable after converting to Q31. States stay in ±2^30.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn update(
        old: int32x4_t,
        neg_decay: int32x4_t,
        dx: int32x4_t,
        b: int32x4_t,
    ) -> int32x4_t {
        let decay = vqrdmulhq_s32(vnegq_s32(old), neg_decay);
        // |dx| <= 32768 and |b| <= 32768. Active decay is strictly
        // smaller than 2^30. Inactive lanes have dx=0.
        let next = vmlaq_s32(decay, dx, b);
        vmaxq_s32(
            vdupq_n_s32(-SAT30_MAX),
            vminq_s32(vdupq_n_s32(SAT30_MAX), next),
        )
    }

    #[target_feature(enable = "neon")]
    pub(super) fn head(
        s: &mut [i32],
        xs: &[i16],
        b: &[i16; 16],
        c: &[i16; 16],
        params: Head,
        y: &mut [i16],
    ) {
        let neg_decay = vdupq_n_s32(-(params.a as i32) << 16);
        // SAFETY: every load and store touches exactly one fixed-size
        // four-element array. The dispatcher checks NEON and the dx bound.
        unsafe {
            let b = b.as_chunks::<4>().0;
            let c = c.as_chunks::<4>().0;
            let bs = std::array::from_fn::<_, 4, _>(|i| vmovl_s16(vld1_s16(b[i].as_ptr())));
            let cs = std::array::from_fn::<_, 4, _>(|i| vmovl_s16(vld1_s16(c[i].as_ptr())));
            for ((row, &x), out) in s.as_chunks_mut::<16>().0.iter_mut().zip(xs).zip(y) {
                let dx = vdupq_n_s32(rshr(params.dt * i64::from(x), 12) as i32);
                let mut lo = vdupq_n_s64(0);
                let mut hi = lo;
                for (i, group) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let next = update(vld1q_s32(group.as_ptr()), neg_decay, dx, bs[i]);
                    vst1q_s32(group.as_mut_ptr(), next);
                    lo = vmlal_s32(lo, vget_low_s32(next), vget_low_s32(cs[i]));
                    hi = vmlal_high_s32(hi, next, cs[i]);
                }
                let acc = vaddvq_s64(vaddq_s64(lo, hi));
                *out = sat16(rshr(acc, 16) + rshr(i64::from(params.skip) * i64::from(x), 12));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use arm::update as neon_update;

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use std::arch::x86_64::*;

    use super::Head;
    use crate::qmath::{rshr, sat16};
    use crate::ternary::requant;

    #[target_feature(enable = "avx2")]
    pub(super) fn order1(counts: &[u16; 256], dist: &mut [u16; 256], m: u64, best: usize) {
        let lo = _mm256_set1_epi64x(m as u32 as i64);
        let hi = _mm256_set1_epi64x((m >> 32) as i64);
        let one = _mm256_set1_epi32(1);
        let mut sum = _mm256_setzero_si256();
        // SAFETY: loads and stores cover exactly one eight-element block.
        unsafe {
            for (counts, dist) in counts
                .as_chunks::<8>()
                .0
                .iter()
                .zip(dist.as_chunks_mut::<8>().0)
            {
                let c = _mm256_cvtepu16_epi32(_mm_loadu_si128(counts.as_ptr().cast()));
                let scale = |x| {
                    // Shift the exact product in two stages so its two
                    // factors fit the widening AVX2 multiply.
                    let low = _mm256_srli_epi64::<32>(_mm256_mul_epu32(x, lo));
                    _mm256_srli_epi64::<2>(_mm256_add_epi64(low, _mm256_mul_epu32(x, hi)))
                };
                let even = scale(c);
                let odd = scale(_mm256_srli_epi64::<32>(c));
                let freq =
                    _mm256_add_epi32(one, _mm256_or_si256(even, _mm256_slli_epi64::<32>(odd)));
                sum = _mm256_add_epi32(sum, freq);
                let packed = _mm_packus_epi32(
                    _mm256_castsi256_si128(freq),
                    _mm256_extracti128_si256::<1>(freq),
                );
                _mm_storeu_si128(dist.as_mut_ptr().cast(), packed);
            }
            let mut totals = [0i32; 8];
            _mm256_storeu_si256(totals.as_mut_ptr().cast(), sum);
            dist[best] += (65536 - totals.into_iter().sum::<i32>()) as u16;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn requant4(acc: __m128i, y: &mut [i16], m: u16, s: u8) {
        let product =
            _mm256_mul_epi32(_mm256_cvtepi32_epi64(acc), _mm256_set1_epi64x(i64::from(m)));
        let bias = if s == 0 { 0 } else { 1i64 << (s - 1) };
        let product = _mm256_add_epi64(product, _mm256_set1_epi64x(bias));
        let sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), product);
        let shifted = _mm256_or_si256(
            _mm256_srl_epi64(product, _mm_cvtsi64_si128(i64::from(s))),
            _mm256_sll_epi64(sign, _mm_cvtsi64_si128(64 - i64::from(s))),
        );
        let max = _mm256_set1_epi64x(32767);
        let min = _mm256_set1_epi64x(-32768);
        let clamped = _mm256_blendv_epi8(shifted, max, _mm256_cmpgt_epi64(shifted, max));
        let clamped = _mm256_blendv_epi8(clamped, min, _mm256_cmpgt_epi64(min, clamped));
        let packed = _mm256_permute4x64_epi64::<0xd8>(_mm256_shuffle_epi32::<0x88>(clamped));
        let packed = _mm_packs_epi32(_mm256_castsi256_si128(packed), _mm_setzero_si128());
        // SAFETY: the caller supplies four output elements (eight bytes).
        unsafe {
            _mm_storel_epi64(y.as_mut_ptr().cast(), packed);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn conv(
        xs: &mut [i16],
        history: &mut [Vec<i16>; 3],
        taps: &[Vec<i16>; 4],
        bias: &[i16],
        silu: &[i32],
        cursor: usize,
    ) {
        let history = history.each_mut().map(|h| h.as_mut_ptr());
        // SAFETY: the wrapper checks eight-element blocks, matching tensor
        // lengths, and the ring cursor. History stores pre-convolution xs;
        // each block reads all three lags before overwriting its oldest lag.
        unsafe {
            for i in (0..xs.len()).step_by(8) {
                let raw = _mm_loadu_si128(xs.as_ptr().add(i).cast());
                let mut acc = _mm256_cvtepi16_epi32(_mm_loadu_si128(bias.as_ptr().add(i).cast()));
                for k in 0..4 {
                    let input = if k == 0 {
                        raw
                    } else {
                        _mm_loadu_si128(history[(cursor + 3 - k) % 3].add(i).cast())
                    };
                    let w = _mm_loadu_si128(taps[k].as_ptr().add(i).cast());
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_mullo_epi32(_mm256_cvtepi16_epi32(input), _mm256_cvtepi16_epi32(w)),
                    );
                }
                _mm_storeu_si128(history[cursor].add(i).cast(), raw);
                let x = _mm256_srai_epi32::<6>(_mm256_add_epi32(acc, _mm256_set1_epi32(32)));
                let x = _mm256_max_epi32(
                    _mm256_set1_epi32(-32768),
                    _mm256_min_epi32(x, _mm256_set1_epi32(32767)),
                );
                let index = _mm256_add_epi32(_mm256_srai_epi32::<4>(x), _mm256_set1_epi32(2048));
                // Clamping to i16 before shifting bounds indices to 0..4095.
                let y = _mm256_i32gather_epi32::<4>(silu.as_ptr(), index);
                let packed =
                    _mm_packs_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y));
                _mm_storeu_si128(xs.as_mut_ptr().add(i).cast(), packed);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn matvec(w: &[i16], u: &[i16], y: &mut [i16], m: u16, s: u8) {
        // The caller checks dimensions and that cols is a multiple of 16.
        // Every lane and the final reduction fit i32: |sum| <= 65535*32768.
        unsafe {
            let cols = u.len();
            let rows4 = y.len() / 4 * 4;
            for row in (0..rows4).step_by(4) {
                let mut a = _mm256_setzero_si256();
                let mut b = a;
                let mut c = a;
                let mut d = a;
                for i in (0..cols).step_by(16) {
                    let input = _mm256_loadu_si256(u.as_ptr().add(i).cast());
                    let base = w.as_ptr().add(row * cols + i);
                    a = _mm256_add_epi32(
                        a,
                        _mm256_madd_epi16(_mm256_loadu_si256(base.cast()), input),
                    );
                    b = _mm256_add_epi32(
                        b,
                        _mm256_madd_epi16(_mm256_loadu_si256(base.add(cols).cast()), input),
                    );
                    c = _mm256_add_epi32(
                        c,
                        _mm256_madd_epi16(_mm256_loadu_si256(base.add(cols * 2).cast()), input),
                    );
                    d = _mm256_add_epi32(
                        d,
                        _mm256_madd_epi16(_mm256_loadu_si256(base.add(cols * 3).cast()), input),
                    );
                }
                let ab = _mm256_hadd_epi32(a, b);
                let cd = _mm256_hadd_epi32(c, d);
                let all = _mm256_hadd_epi32(ab, cd);
                let sums = _mm_add_epi32(
                    _mm256_castsi256_si128(all),
                    _mm256_extracti128_si256::<1>(all),
                );
                requant4(sums, &mut y[row..row + 4], m, s);
            }
            for (row, out) in w[rows4 * cols..].chunks_exact(cols).zip(&mut y[rows4..]) {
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
    unsafe fn head32(
        s: &mut [i32],
        xs: &[i16],
        b: &[i16; 16],
        c: &[i16; 16],
        params: Head,
        y: &mut [i16],
    ) {
        let Head { a, dt, skip } = params;
        // |dx| <= 16383 on this path. Exact Q15 decay stays within +/-2^30,
        // and |dx*B| < 2^29, so all intermediate i32 sums fit without wrapping.
        unsafe {
            let a = _mm256_set1_epi32(a as i32);
            let mask = _mm256_set1_epi32(32767);
            let bias = _mm256_set1_epi32(16384);
            let upper = _mm256_set1_epi32(1 << 30);
            let lower = _mm256_set1_epi32(-(1 << 30));
            for ((state, &x), y) in s.as_chunks_mut::<16>().0.iter_mut().zip(xs).zip(y) {
                let dx = _mm256_set1_epi32(rshr(dt * i64::from(x), 12) as i32);
                let mut acc = _mm256_setzero_si256();
                for i in [0, 8] {
                    let old = _mm256_loadu_si256(state.as_ptr().add(i).cast());
                    let b = _mm256_cvtepi16_epi32(_mm_loadu_si128(b.as_ptr().add(i).cast()));
                    let c = _mm256_cvtepi16_epi32(_mm_loadu_si128(c.as_ptr().add(i).cast()));
                    let hi = _mm256_mullo_epi32(_mm256_srai_epi32::<15>(old), a);
                    let lo = _mm256_mullo_epi32(_mm256_and_si256(old, mask), a);
                    let decay =
                        _mm256_add_epi32(hi, _mm256_srai_epi32::<15>(_mm256_add_epi32(lo, bias)));
                    let next = _mm256_add_epi32(decay, _mm256_mullo_epi32(dx, b));
                    let next = _mm256_max_epi32(lower, _mm256_min_epi32(upper, next));
                    _mm256_storeu_si256(state.as_mut_ptr().add(i).cast(), next);
                    let even = _mm256_mul_epi32(next, c);
                    let odd =
                        _mm256_mul_epi32(_mm256_srli_epi64::<32>(next), _mm256_srli_epi64::<32>(c));
                    acc = _mm256_add_epi64(acc, _mm256_add_epi64(even, odd));
                }
                let sum = _mm_add_epi64(
                    _mm256_castsi256_si128(acc),
                    _mm256_extracti128_si256::<1>(acc),
                );
                let sum = _mm_add_epi64(sum, _mm_unpackhi_epi64(sum, sum));
                *y = sat16(
                    rshr(_mm_cvtsi128_si64(sum), 16) + rshr(i64::from(skip) * i64::from(x), 12),
                );
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gate(y: &mut [i16], z: &[i16], silu: &[i32]) {
        // Each block covers eight checked elements. The Q8 product plus its
        // rounding bias fits i32, and every gather index lies in 0..4095.
        unsafe {
            for i in (0..y.len()).step_by(8) {
                let z = _mm256_cvtepi16_epi32(_mm_loadu_si128(z.as_ptr().add(i).cast()));
                let index = _mm256_add_epi32(_mm256_srai_epi32::<4>(z), _mm256_set1_epi32(2048));
                let gate = _mm256_i32gather_epi32::<4>(silu.as_ptr(), index);
                let input = _mm256_cvtepi16_epi32(_mm_loadu_si128(y.as_ptr().add(i).cast()));
                let product = _mm256_mullo_epi32(input, gate);
                let out = _mm256_srai_epi32::<8>(_mm256_add_epi32(product, _mm256_set1_epi32(128)));
                let packed = _mm_packs_epi32(
                    _mm256_castsi256_si128(out),
                    _mm256_extracti128_si256::<1>(out),
                );
                _mm_storeu_si128(y.as_mut_ptr().add(i).cast(), packed);
            }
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
        if dt <= 2047
            || xs
                .iter()
                .all(|&x| rshr(dt * i64::from(x).abs(), 12) <= 16383)
        {
            // SAFETY: the checked dx bound makes head32's i32 sums exact;
            // all tensor lengths and AVX2 support match the current caller.
            unsafe {
                head32(s, xs, b, c, params, y);
            }
            return;
        }
        for ((s, &x), y) in s.as_chunks_mut::<16>().0.iter_mut().zip(xs).zip(y) {
            // SAFETY: the chunk is exactly 16 elements, with the same
            // numerical bounds and AVX2 feature as the caller.
            let acc = unsafe { recurrent(s, b, c, a, rshr(dt * i64::from(x), 12)) };
            *y = sat16(rshr(acc, 16) + rshr(i64::from(skip) * i64::from(x), 12));
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) use x86::requant4;

pub(crate) fn order1(counts: &[u16; 256], dist: &mut [u16; 256], m: u64, best: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 detection above.
        #[allow(unsafe_code)]
        unsafe {
            x86::order1(counts, dist, m, best);
        }
        return true;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Use ceil(65280 * 2^32 / total). The rounding error is strictly
        // below count / 2^32 < 1 / total, so the floor is exact. Break
        // the product into 16-bit digits for widening vector multiplies.
        let scale = m.div_ceil(4);
        let lo = scale as u16;
        let mid = (scale >> 16) as u16;
        let hi = (scale >> 32) as u16;
        for (freq, &c) in dist.iter_mut().zip(counts) {
            let carry = (u32::from(c) * u32::from(lo)) >> 16;
            let high = (u32::from(c) * u32::from(mid) + carry) >> 16;
            *freq = 1 + c * hi + high as u16;
        }
        let sum: u32 = dist.iter().map(|&v| u32::from(v)).sum();
        dist[best] += (65536 - sum) as u16;
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (counts, dist, m, best);
        false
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

pub(crate) fn conv(
    xs: &mut [i16],
    history: &mut [Vec<i16>; 3],
    taps: &[Vec<i16>; 4],
    bias: &[i16],
    silu: &[i32],
    cursor: usize,
) -> bool {
    assert!(cursor < 3);
    assert_eq!(silu.len(), 4096);
    assert_eq!(bias.len(), xs.len());
    assert!(history.iter().chain(taps).all(|h| h.len() == xs.len()));
    #[cfg(target_arch = "x86_64")]
    if xs.len().is_multiple_of(8) && std::is_x86_feature_detected!("avx2") {
        // SAFETY: all dimensions and AVX2 support checked above. Taps are
        // sign-extended i8 and each four-tap sum fits i32, including bias.
        #[allow(unsafe_code)]
        unsafe {
            x86::conv(xs, history, taps, bias, silu, cursor);
        }
        return true;
    }
    false
}

pub(crate) fn gate(y: &mut [i16], z: &[i16], silu: &[i32]) -> bool {
    assert_eq!(y.len(), z.len());
    assert_eq!(silu.len(), 4096);
    #[cfg(target_arch = "x86_64")]
    if y.len().is_multiple_of(8) && std::is_x86_feature_detected!("avx2") {
        // SAFETY: checked vector lengths and AVX2 support; the cached SILU
        // values are sign-extended i16, so Q8 products plus bias fit i32.
        #[allow(unsafe_code)]
        unsafe {
            x86::gate(y, z, silu);
        }
        return true;
    }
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
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon")
        && (params.dt <= 4096
            || xs
                .iter()
                .all(|&x| crate::qmath::rshr(params.dt * i64::from(x), 12).unsigned_abs() <= 32768))
    {
        // SAFETY: the CPU supports NEON and all inputs produce bounded dx.
        #[allow(unsafe_code)]
        unsafe {
            arm::head(s, xs, b, c, params, y);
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
            dt in prop_oneof![0i64..=65535, 0i64..=2047, Just(0), Just(2047), Just(2048), Just(65535)],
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

        #[test]
        fn conv_and_gate_match_reference(
            xs in prop::array::uniform16(any::<i16>()),
            past in prop::array::uniform3(prop::array::uniform16(any::<i16>())),
            weights in prop::array::uniform4(prop::array::uniform16(any::<i8>())),
            bias in prop::array::uniform16(any::<i16>()),
            z in prop::array::uniform16(any::<i16>()),
            table in prop::collection::vec(any::<i16>(), 4096),
        ) {
            let taps = weights.map(|w| w.map(i16::from).to_vec());
            let silu: Vec<_> = table.iter().map(|&x| i32::from(x)).collect();
            let mut history = past.map(|h| h.to_vec());
            let mut expected_history = history.clone();
            let mut got = xs;
            let mut want = xs;
            for cursor in 0..3 {
                for i in 0..16 {
                    let past: [i16; 3] = std::array::from_fn(|k| expected_history[(cursor + 2 - k) % 3][i]);
                    let w = weights.map(|w| w[i]);
                    let raw = want[i];
                    let inputs = [raw, past[0], past[1], past[2]];
                    let acc = i64::from(bias[i]) + inputs.iter().zip(w).map(|(&x, w)| i64::from(x) * i64::from(w)).sum::<i64>();
                    let out = sat16(rshr(acc, 6));
                    want[i] = table[((i32::from(out) >> 4) + 2048) as usize];
                    expected_history[cursor][i] = raw;
                }
                if conv(&mut got, &mut history, &taps, &bias, &silu, cursor) {
                    prop_assert_eq!(&got, &want);
                    prop_assert_eq!(&history, &expected_history);
                } else {
                    prop_assert_eq!(got, xs);
                    return Ok(());
                }
            }
            for (y, &z) in want.iter_mut().zip(&z) {
                let gate = table[((i32::from(z) >> 4) + 2048) as usize];
                *y = sat16(rshr(i64::from(*y) * i64::from(gate), 8));
            }
            if gate(&mut got, &z, &silu) { prop_assert_eq!(got, want); }
        }
    }

    #[test]
    fn saturated_head_edges() {
        for old in [-(1 << 30), 0, 1 << 30] {
            for x in [i16::MIN, -32766, 0, 32766, i16::MAX] {
                for (a, dt) in [
                    (32767, 65535),
                    (32767, 2047),
                    (1, 2047),
                    (32767, 2048),
                    (32767, 0),
                ] {
                    let mut s = [old; 16];
                    let mut y = [0];
                    if head(
                        &mut s,
                        &[x],
                        &[i16::MIN; 16],
                        &[i16::MIN; 16],
                        Head { a, dt, skip: 0 },
                        &mut y,
                    ) {
                        let expected = sat30(
                            rshr(a * i64::from(old), 15)
                                + rshr(dt * i64::from(x), 12) * i64::from(i16::MIN),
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

    #[test]
    fn empty_conv_and_gate() {
        let mut history = std::array::from_fn(|_| Vec::new());
        conv(
            &mut [],
            &mut history,
            &std::array::from_fn(|_| Vec::new()),
            &[],
            &[0; 4096],
            0,
        );
        gate(&mut [], &[], &[0; 4096]);
        assert!(history.iter().all(Vec::is_empty));
    }

    #[test]
    #[should_panic]
    fn conv_rejects_short_history() {
        conv(
            &mut [0; 8],
            &mut std::array::from_fn(|_| vec![0; 7]),
            &std::array::from_fn(|_| vec![0; 8]),
            &[0; 8],
            &[0; 4096],
            0,
        );
    }

    #[test]
    #[should_panic]
    fn gate_rejects_short_lut() {
        gate(&mut [0; 8], &[0; 8], &[0; 4095]);
    }
}

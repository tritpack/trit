use crate::Dist256;
use crate::micro_ssm::{Projection, conv4, first_projections, rmsnorm};
use crate::qmath::{rshr, sat16, sat30};
use crate::softmax::softmax;
use crate::ternary::{TernaryMatrix, requant};
use crate::tssm::Tssm;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[allow(unsafe_code)]
mod simd;

type Four<T> = [T; 4];

#[derive(Clone, Copy)]
enum Kernel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

impl Kernel {
    fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            return Self::Avx2;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Self::Neon;
        }
        Self::Scalar
    }

    #[allow(unsafe_code)]
    fn matvec(self, m: &TernaryMatrix, u: &[Four<i16>], y: &mut [Four<i16>]) {
        match self {
            Self::Scalar => {
                for (row, out) in m.weights().chunks_exact(u.len()).zip(y) {
                    let mut acc = [0; 4];
                    for (&w, v) in row.iter().zip(u) {
                        for lane in 0..4 {
                            acc[lane] += i32::from(w) * i32::from(v[lane]);
                        }
                    }
                    *out = acc.map(|a| requant(a, m.m(), m.s()));
                }
            }
            // Only constructed after runtime feature detection.
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe { simd::matvec(m, u, y) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { simd::matvec(m, u, y) },
        }
    }

    #[allow(unsafe_code)]
    fn recurrent(
        self,
        s: &mut [Four<i32>],
        b: &[Four<i16>; 16],
        c: &[Four<i16>; 16],
        a: Four<i32>,
        dx: Four<i32>,
    ) -> Four<i64> {
        match self {
            Self::Scalar => {
                let mut out = [0; 4];
                for ((s, b), c) in s.iter_mut().zip(b).zip(c) {
                    for lane in 0..4 {
                        s[lane] = sat30(
                            rshr(i64::from(a[lane]) * i64::from(s[lane]), 15)
                                + i64::from(dx[lane]) * i64::from(b[lane]),
                        );
                        out[lane] += i64::from(s[lane]) * i64::from(c[lane]);
                    }
                }
                out
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => unsafe { simd::recurrent(s, b, c, a, dx) },
            #[cfg(target_arch = "aarch64")]
            Self::Neon => unsafe { simd::recurrent(s, b, c, a, dx) },
        }
    }
}

struct LayerState {
    s: Vec<Four<i32>>,
    history: [Vec<Four<i16>>; 3],
}

/// Four independent SSM states sharing a checkpoint and an integer SIMD backend.
pub struct BatchedTernarySsm<'a> {
    weights: &'a BatchedSsmWeights,
    states: Vec<LayerState>,
    dist: Four<Dist256>,
    cursor: Four<usize>,
    kernel: Kernel,
}

/// Read-only checkpoint and precomputed projections shared by batched predictors.
pub struct BatchedSsmWeights {
    model: Tssm,
    first: Vec<Projection>,
}

impl BatchedSsmWeights {
    pub fn new(model: Tssm) -> Self {
        let first = first_projections(&model);
        Self { model, first }
    }
}

impl<'a> BatchedTernarySsm<'a> {
    pub fn new(weights: &'a BatchedSsmWeights) -> Self {
        Self::with_kernel(weights, Kernel::detect())
    }

    fn with_kernel(weights: &'a BatchedSsmWeights, kernel: Kernel) -> Self {
        let config = weights.model.weights().config;
        let states = (0..config.layers)
            .map(|_| LayerState {
                s: vec![[0; 4]; config.d_inner() * 16],
                history: std::array::from_fn(|_| vec![[0; 4]; config.d_inner()]),
            })
            .collect();
        let mut this = Self {
            weights,
            states,
            dist: [[256; 256]; 4],
            cursor: [0; 4],
            kernel,
        };
        this.reset();
        this
    }

    pub fn reset(&mut self) {
        for state in &mut self.states {
            state.s.fill([0; 4]);
            for history in &mut state.history {
                history.fill([0; 4]);
            }
        }
        self.cursor = [0; 4];
        self.update([Some(0); 4]);
    }

    /// Cached next-byte distributions, one per stream.
    pub fn distributions(&self) -> &Four<Dist256> {
        &self.dist
    }

    /// Advances only the streams with a supplied byte.
    pub fn update(&mut self, bytes: Four<Option<u8>>) {
        if bytes.iter().all(Option::is_none) {
            return;
        }
        let w = self.weights.model.weights();
        let config = w.config;
        let d = usize::from(config.d_model);
        let e = config.d_inner();
        let heads = config.heads();
        let head_dim = usize::from(config.head_dim);
        let index = bytes.map(|b| usize::from(b.unwrap_or(0)));
        let active = bytes.map(|b| b.is_some());
        let lags = self.cursor.map(|cursor| match cursor {
            0 => [2, 1, 0],
            1 => [0, 2, 1],
            _ => [1, 0, 2],
        });
        let silu = |x: i16| w.silu[((i32::from(x) >> 4).clamp(-2048, 2047) + 2048) as usize];
        let mut x = [[0; 4]; 64];
        for (i, v) in x[..d].iter_mut().enumerate() {
            *v = index.map(|b| i16::from(w.embedding[b * d + i]) * 4);
        }
        let mut u = [[0; 4]; 64];
        let mut z = [[0; 4]; 128];
        let mut xs = [[0; 4]; 128];
        let mut y = [[0; 4]; 128];
        let mut out = [[0; 4]; 64];
        let mut b = [[0; 4]; 16];
        let mut c = [[0; 4]; 16];
        let mut dtr = [[0; 4]; 4];
        for (layer, (l, state)) in w.layers.iter().zip(&mut self.states).enumerate() {
            if layer == 0 {
                let p = index.map(|i| &self.weights.first[i]);
                for i in 0..e {
                    z[i] = p.map(|p| p.z[i]);
                    xs[i] = p.map(|p| p.xs[i]);
                }
                for i in 0..16 {
                    b[i] = p.map(|p| p.b[i]);
                    c[i] = p.map(|p| p.c[i]);
                }
                for (i, v) in dtr[..heads].iter_mut().enumerate() {
                    *v = p.map(|p| p.dtr[i]);
                }
            } else {
                normalize(&x[..d], &l.norm, &mut u[..d]);
                self.kernel.matvec(&l.in_z, &u[..d], &mut z[..e]);
                self.kernel.matvec(&l.in_xs, &u[..d], &mut xs[..e]);
                self.kernel.matvec(&l.in_b, &u[..d], &mut b);
                self.kernel.matvec(&l.in_c, &u[..d], &mut c);
                self.kernel.matvec(&l.in_dtr, &u[..d], &mut dtr[..heads]);
            }
            for (i, values) in xs[..e].iter_mut().enumerate() {
                for (lane, raw) in values.iter_mut().enumerate() {
                    let cursor = self.cursor[lane];
                    let past = lags[lane].map(|k| state.history[k][i][lane]);
                    let v = silu(conv4(*raw, &past, &l.conv_w[i * 4..i * 4 + 4], l.conv_b[i]));
                    if active[lane] {
                        state.history[cursor][i][lane] = *raw;
                    }
                    *raw = v;
                }
            }
            for (h, &raw) in dtr[..heads].iter().enumerate() {
                let k = raw
                    .map(|raw| h * 1024 + (rshr(i64::from(raw), 4) + 512).clamp(0, 1023) as usize);
                let dt = k.map(|k| i64::from(l.dt[k]));
                let a = std::array::from_fn(|lane| {
                    if active[lane] {
                        i32::from(l.decay[k[lane]])
                    } else {
                        1 << 15
                    }
                });
                for i in h * head_dim..(h + 1) * head_dim {
                    let dx = std::array::from_fn(|lane| {
                        if active[lane] {
                            rshr(dt[lane] * i64::from(xs[i][lane]), 12) as i32
                        } else {
                            0
                        }
                    });
                    let acc =
                        self.kernel
                            .recurrent(&mut state.s[i * 16..i * 16 + 16], &b, &c, a, dx);
                    y[i] = std::array::from_fn(|lane| {
                        let skip = rshr(i64::from(l.d_skip[h]) * i64::from(xs[i][lane]), 12);
                        let value = sat16(rshr(acc[lane], 16) + skip);
                        sat16(rshr(i64::from(value) * i64::from(silu(z[i][lane])), 8))
                    });
                }
            }
            self.kernel.matvec(&l.out, &y[..e], &mut out[..d]);
            for (values, offsets) in x[..d].iter_mut().zip(out) {
                for (v, o) in values.iter_mut().zip(offsets) {
                    *v = sat16(i64::from(*v) + i64::from(o));
                }
            }
        }
        normalize(&x[..d], &w.final_norm, &mut u[..d]);
        let mut logits = [[0; 4]; 256];
        self.kernel.matvec(&w.head, &u[..d], &mut logits);
        for (lane, b) in bytes.into_iter().enumerate() {
            if b.is_some() {
                self.cursor[lane] = (self.cursor[lane] + 1) % 3;
                self.dist[lane] = softmax(&logits.map(|v| v[lane]));
            }
        }
    }
}

fn normalize(input: &[Four<i16>], gain: &[i16], out: &mut [Four<i16>]) {
    for lane in 0..4 {
        let mut x = [0; 64];
        let mut y = [0; 64];
        for (x, v) in x.iter_mut().zip(input) {
            *x = v[lane];
        }
        rmsnorm(&x[..input.len()], gain, &mut y[..input.len()]);
        for (out, y) in out.iter_mut().zip(y) {
            out[lane] = y;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BytePredictor, TernarySsm};

    #[test]
    fn recurrent_matches_scalar_at_narrow_and_wide_limits() {
        let b = [[i16::MIN, i16::MAX, i16::MIN, i16::MAX]; 16];
        let c = [[i16::MAX, i16::MIN, i16::MAX, i16::MIN]; 16];
        let a = [32767, 32767, 1 << 15, 1];
        let limit = crate::qmath::SAT30_MAX;
        let native = Kernel::detect();
        for dx in [[32768, -32768, 0, 1], [524288, -524288, 0, 1]] {
            let mut want = [[-limit, -limit, limit, -limit]; 16];
            let mut got = want;
            let expected = Kernel::Scalar.recurrent(&mut want, &b, &c, a, dx);
            assert_eq!(native.recurrent(&mut got, &b, &c, a, dx), expected);
            assert_eq!(got, want);
        }
    }

    #[test]
    fn batch_matches_independent_streams_with_inactive_lanes() {
        let model = Tssm::parse(include_bytes!("../tests/data/tiny.tssm")).unwrap();
        let mut independent = std::array::from_fn::<_, 4, _>(|_| TernarySsm::new(model.clone()));
        let weights = BatchedSsmWeights::new(model);
        let mut scalar = BatchedTernarySsm::with_kernel(&weights, Kernel::Scalar);
        let mut native = BatchedTernarySsm::new(&weights);
        let mut rng = 42u32;
        for i in 0..288 {
            if i == 192 {
                scalar.reset();
                native.reset();
                independent.iter_mut().for_each(BytePredictor::reset);
            }
            let bytes = std::array::from_fn(|lane| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                ((i + lane) % 5 != 0).then_some((rng >> 24) as u8)
            });
            assert_eq!(scalar.distributions(), native.distributions());
            for (lane, b) in bytes.into_iter().enumerate() {
                assert_eq!(&scalar.distributions()[lane], independent[lane].predict());
                if let Some(b) = b {
                    independent[lane].update(b);
                }
            }
            scalar.update(bytes);
            native.update(bytes);
            for (a, b) in scalar.states.iter().zip(&native.states) {
                assert_eq!(a.s, b.s);
            }
        }
    }
}

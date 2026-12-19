//! Integer-only ternary micro-SSM forward pass.
use crate::{
    BytePredictor, Dist256, ModelId,
    qmath::{isqrt, rshr, sat16, sat30},
    softmax::softmax,
    tssm::Tssm,
};

struct StageClock<'a, const ENABLED: bool> {
    start: Option<std::time::Instant>,
    ns: &'a mut [u128; 9],
}

impl<'a, const ENABLED: bool> StageClock<'a, ENABLED> {
    fn new(ns: &'a mut [u128; 9]) -> Self {
        Self {
            start: if ENABLED {
                Some(std::time::Instant::now())
            } else {
                None
            },
            ns,
        }
    }

    #[inline]
    fn lap(&mut self, stage: usize) {
        if ENABLED {
            let now = std::time::Instant::now();
            self.ns[stage] += now.duration_since(self.start.unwrap()).as_nanos();
            self.start = Some(now);
        }
    }
}

pub(crate) fn rmsnorm(u: &[i16], gain: &[i16], out: &mut [i16]) {
    let ss: i64 = u.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
    let r = isqrt((ss as u64 >> u.len().ilog2()) + 1);
    let inv = (1 << 24) / r;
    for ((&x, &g), y) in u.iter().zip(gain).zip(out) {
        *y = sat16(rshr(i64::from(x) * inv as i64 * i64::from(g), 28));
    }
}

fn recurrent(s: &mut [i32; 16], b: &[i16; 16], c: &[i16; 16], a: i64, dx: i64) -> i64 {
    for i in 0..16 {
        s[i] = sat30(rshr(a * i64::from(s[i]), 15) + dx * i64::from(b[i]));
    }
    s.iter()
        .zip(c)
        .map(|(&s, &c)| i64::from(s) * i64::from(c))
        .sum()
}

#[inline]
fn matvec<const REFERENCE: bool>(m: &crate::ternary::TernaryMatrix, u: &[i16], y: &mut [i16]) {
    if REFERENCE {
        m.matvec_scalar(u, y);
    } else {
        m.matvec(u, y);
    }
}

pub(crate) fn conv4(x: i16, past: &[i16; 3], taps: &[i8], bias: i16) -> i16 {
    let acc = [x, past[0], past[1], past[2]]
        .iter()
        .zip(taps)
        .fold(i64::from(bias), |a, (&v, &w)| {
            a + i64::from(v) * i64::from(w)
        });
    sat16(rshr(acc, 6))
}

#[derive(Clone)]
struct State {
    s: Vec<i32>,
    history: [Vec<i16>; 3],
    conv_w: [Vec<i16>; 4],
    cursor: usize,
}

/// Stateful arch-v1 predictor with a cached next-byte distribution.
#[derive(Clone)]
pub struct TernarySsm {
    model: Tssm,
    states: Vec<State>,
    dist: Dist256,
    first: Vec<Projection>,
    silu_wide: Vec<i32>,
}

#[derive(Clone)]
pub(crate) struct Projection {
    pub(crate) z: [i16; 128],
    pub(crate) xs: [i16; 128],
    pub(crate) b: [i16; 16],
    pub(crate) c: [i16; 16],
    pub(crate) dtr: [i16; 4],
}

pub(crate) fn first_projections(model: &Tssm) -> Vec<Projection> {
    let w = model.weights();
    let c = w.config;
    let d = usize::from(c.d_model);
    let e = c.d_inner();
    let l = &w.layers[0];
    w.embedding
        .chunks_exact(d)
        .map(|embedding| {
            let mut x = [0; 64];
            for (x, &v) in x.iter_mut().zip(embedding) {
                *x = i16::from(v) * 4;
            }
            let mut u = [0; 64];
            rmsnorm(&x[..d], &l.norm, &mut u[..d]);
            let mut p = Projection {
                z: [0; 128],
                xs: [0; 128],
                b: [0; 16],
                c: [0; 16],
                dtr: [0; 4],
            };
            l.in_z.matvec(&u[..d], &mut p.z[..e]);
            l.in_xs.matvec(&u[..d], &mut p.xs[..e]);
            l.in_b.matvec(&u[..d], &mut p.b);
            l.in_c.matvec(&u[..d], &mut p.c);
            l.in_dtr.matvec(&u[..d], &mut p.dtr[..c.heads()]);
            p
        })
        .collect()
}

impl TernarySsm {
    /// Creates a predictor and processes the virtual initial zero byte.
    pub fn new(model: Tssm) -> Self {
        let w = model.weights();
        let c = w.config;
        let first = first_projections(&model);
        let silu_wide = w.silu.iter().map(|&x| i32::from(x)).collect();
        let states = w
            .layers
            .iter()
            .map(|l| State {
                s: vec![0; c.d_inner() * usize::from(c.d_state)],
                history: std::array::from_fn(|_| vec![0; c.d_inner()]),
                conv_w: std::array::from_fn(|k| {
                    l.conv_w
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| i16::from(w[k]))
                        .collect()
                }),
                cursor: 0,
            })
            .collect();
        let mut result = Self {
            model,
            states,
            dist: [256; 256],
            first,
            silu_wide,
        };
        result.reset();
        result
    }

    fn forward(&mut self, byte: u8) {
        self.forward_impl::<false>(byte);
    }

    fn forward_impl<const REFERENCE: bool>(&mut self, byte: u8) {
        self.forward_staged::<REFERENCE, false>(byte, &mut [0; 9]);
    }

    fn forward_staged<const REFERENCE: bool, const PROFILE: bool>(
        &mut self,
        byte: u8,
        ns: &mut [u128; 9],
    ) {
        let mut clock = StageClock::<PROFILE>::new(ns);
        let w = self.model.weights();
        let c = w.config;
        let d = usize::from(c.d_model);
        let e = c.d_inner();
        let silu = |x: i16| w.silu[((i32::from(x) >> 4).clamp(-2048, 2047) + 2048) as usize];
        let mut x_buf = [0; 64];
        let x = &mut x_buf[..d];
        for (x, &v) in x
            .iter_mut()
            .zip(&w.embedding[usize::from(byte) * d..(usize::from(byte) + 1) * d])
        {
            *x = i16::from(v) * 4;
        }
        let mut u_buf = [0; 64];
        let u = &mut u_buf[..d];
        let mut z_buf = [0; 128];
        let mut xs_buf = [0; 128];
        let mut y_buf = [0; 128];
        let mut out_buf = [0; 64];
        let z = &mut z_buf[..e];
        let xs = &mut xs_buf[..e];
        let y = &mut y_buf[..e];
        let out = &mut out_buf[..d];
        let mut b = [0; 16];
        let mut cc = [0; 16];
        let mut dtr_buf = [0; 4];
        let dtr = &mut dtr_buf[..c.heads()];
        for (layer, (l, state)) in w.layers.iter().zip(&mut self.states).enumerate() {
            if layer == 0 && !REFERENCE {
                let p = &self.first[usize::from(byte)];
                z.copy_from_slice(&p.z[..e]);
                xs.copy_from_slice(&p.xs[..e]);
                b = p.b;
                cc = p.c;
                dtr.copy_from_slice(&p.dtr[..c.heads()]);
            } else {
                rmsnorm(x, &l.norm, u);
                clock.lap(8);
                matvec::<REFERENCE>(&l.in_z, u, z);
                matvec::<REFERENCE>(&l.in_xs, u, xs);
                matvec::<REFERENCE>(&l.in_b, u, &mut b);
                matvec::<REFERENCE>(&l.in_c, u, &mut cc);
                matvec::<REFERENCE>(&l.in_dtr, u, dtr);
                clock.lap(1);
            }
            clock.lap(8);
            let conv_fast = !REFERENCE
                && crate::kernels::conv(
                    xs,
                    &mut state.history,
                    &state.conv_w,
                    &l.conv_b,
                    &self.silu_wide,
                    state.cursor,
                );
            if !conv_fast {
                let past_indices = std::array::from_fn::<_, 3, _>(|k| (state.cursor + 2 - k) % 3);
                for (i, v) in xs.iter_mut().enumerate() {
                    let raw = *v;
                    let past = past_indices.map(|j| state.history[j][i]);
                    *v = silu(conv4(raw, &past, &l.conv_w[i * 4..i * 4 + 4], l.conv_b[i]));
                    state.history[state.cursor][i] = raw;
                }
            }
            state.cursor = (state.cursor + 1) % 3;
            clock.lap(2);
            for (h, &raw) in dtr.iter().enumerate() {
                let k = (rshr(i64::from(raw), 4) + 512).clamp(0, 1023) as usize;
                let dt = i64::from(l.dt[h * 1024 + k]);
                let a = i64::from(l.decay[h * 1024 + k]);
                let range = h * 32..(h + 1) * 32;
                let fast = !REFERENCE
                    && crate::kernels::head(
                        &mut state.s[h * 512..(h + 1) * 512],
                        &xs[range.clone()],
                        &b,
                        &cc,
                        crate::kernels::Head {
                            a,
                            dt,
                            skip: l.d_skip[h],
                        },
                        &mut y[range],
                    );
                if !fast {
                    for p in 0..usize::from(c.head_dim) {
                        let i = h * usize::from(c.head_dim) + p;
                        let dx = rshr(dt * i64::from(xs[i]), 12);
                        let s = (&mut state.s[i * 16..i * 16 + 16]).try_into().unwrap();
                        let acc = recurrent(s, &b, &cc, a, dx);
                        y[i] = sat16(
                            rshr(acc, 16) + rshr(i64::from(l.d_skip[h]) * i64::from(xs[i]), 12),
                        );
                    }
                }
            }
            if REFERENCE || !crate::kernels::gate(y, z, &self.silu_wide) {
                for (y, &z) in y.iter_mut().zip(z.iter()) {
                    *y = sat16(rshr(i64::from(*y) * i64::from(silu(z)), 8));
                }
            }
            clock.lap(3);
            matvec::<REFERENCE>(&l.out, y, out);
            clock.lap(4);
            for (v, &o) in x.iter_mut().zip(out.iter()) {
                *v = sat16(i64::from(*v) + i64::from(o));
            }
            clock.lap(8);
        }
        rmsnorm(x, &w.final_norm, u);
        clock.lap(5);
        let mut logits = [0; 256];
        matvec::<REFERENCE>(&w.head, u, &mut logits);
        clock.lap(6);
        self.dist = softmax(&logits);
        clock.lap(7);
    }
}

impl BytePredictor for TernarySsm {
    fn reset(&mut self) {
        for s in &mut self.states {
            s.s.fill(0);
            for h in &mut s.history {
                h.fill(0);
            }
            s.cursor = 0;
        }
        self.forward(0);
    }
    fn update(&mut self, byte: u8) {
        self.forward(byte);
    }
    fn predict(&mut self) -> &Dist256 {
        &self.dist
    }
    fn model_id(&self) -> ModelId {
        ModelId {
            id: 1,
            weights_hash: self.model.weights_hash(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ternary::TernaryMatrix;
    use crate::tssm::{Config, Layer};

    #[test]
    #[ignore = "manual default-config per-stage timing"]
    fn stage_profile() {
        let path = std::env::var("TSSM_BENCH_WEIGHTS").unwrap();
        let model = Tssm::parse(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(model.weights().config, Config::DEFAULT);
        let mut model = TernarySsm::new(model);
        let bytes: u128 = 100_000;
        let mut ns = [0; 9];
        for i in 0..bytes {
            model.forward_staged::<false, true>((i % 256) as u8, &mut ns);
            std::hint::black_box(model.predict());
        }
        for (name, elapsed) in [
            "unused",
            "layer-2 in_proj",
            "conv+SiLU (both layers)",
            "state+readout+gate (both layers)",
            "out_proj (both layers)",
            "final norm",
            "head matvec",
            "softmax",
            "other (embedding/cache/norm/residual)",
        ]
        .iter()
        .zip(ns)
        .skip(1)
        {
            println!("{name}: {} ns/byte", elapsed / bytes);
        }
        println!(
            "instrumented total: {} ns/byte",
            ns.iter().sum::<u128>() / bytes
        );
    }

    fn random(seed: &mut u64) -> u16 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 32) as u16
    }

    fn matrix(rows: usize, cols: usize, seed: &mut u64) -> TernaryMatrix {
        let data: Vec<i8> = (0..rows * cols)
            .map(|_| (random(seed) % 3) as i8 - 1)
            .collect();
        let m = 1 + random(seed) % 4;
        let s = 1 + (random(seed) % 6) as u8;
        TernaryMatrix::from_weights(rows, cols, &data, m, s).unwrap()
    }

    #[test]
    fn all_configs_match_uncached_scalar_forward() {
        let tiny = Tssm::parse(include_bytes!("../tests/data/tiny.tssm")).unwrap();
        let mut seed = 42;
        for d_model in [32, 64] {
            for expand in [1, 2] {
                for layers in [1, 2] {
                    let config = Config {
                        d_model,
                        expand,
                        layers,
                        ..Config::DEFAULT
                    };
                    let d = usize::from(d_model);
                    let e = config.d_inner();
                    let h = config.heads();
                    let mut w = tiny.weights().clone();
                    w.config = config;
                    w.embedding = (0..256 * d).map(|_| random(&mut seed) as i8).collect();
                    w.final_norm = (0..d).map(|_| random(&mut seed) as i16).collect();
                    w.head = matrix(256, d, &mut seed);
                    w.layers = (0..layers)
                        .map(|_| Layer {
                            norm: (0..d).map(|_| random(&mut seed) as i16).collect(),
                            in_z: matrix(e, d, &mut seed),
                            in_xs: matrix(e, d, &mut seed),
                            in_b: matrix(16, d, &mut seed),
                            in_c: matrix(16, d, &mut seed),
                            in_dtr: matrix(h, d, &mut seed),
                            conv_w: (0..e * 4).map(|_| random(&mut seed) as i8).collect(),
                            conv_b: (0..e).map(|_| random(&mut seed) as i16).collect(),
                            dt: (0..h * 1024).map(|_| random(&mut seed)).collect(),
                            decay: (0..h * 1024)
                                .map(|_| 1 + random(&mut seed) % 32767)
                                .collect(),
                            d_skip: (0..h).map(|_| random(&mut seed) as i16).collect(),
                            out: matrix(d, e, &mut seed),
                        })
                        .collect();
                    let mut fast = TernarySsm::new(Tssm::new(w).unwrap());
                    let mut reference = fast.clone();
                    for s in &mut reference.states {
                        s.s.fill(0);
                        for h in &mut s.history {
                            h.fill(0);
                        }
                        s.cursor = 0;
                    }
                    reference.forward_impl::<true>(0);
                    assert_eq!(fast.dist, reference.dist);
                    for i in 0..512 {
                        let byte = if i < 256 {
                            i as u8
                        } else {
                            random(&mut seed) as u8
                        };
                        fast.update(byte);
                        reference.forward_impl::<true>(byte);
                        assert_eq!(fast.dist, reference.dist, "{config:?}, step {i}");
                        for (a, b) in fast.states.iter().zip(&reference.states) {
                            assert_eq!(a.s, b.s);
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn norm_edges() {
        let mut out = [0; 32];
        rmsnorm(&[0; 32], &[4096; 32], &mut out);
        assert_eq!(out, [0; 32]);
        rmsnorm(&[256; 32], &[4096; 32], &mut out);
        assert_eq!(out, [256; 32]);
        rmsnorm(&[i16::MIN; 32], &[i16::MIN; 32], &mut out);
        assert!(out.iter().all(|&v| v > 0));
    }
    #[test]
    fn conv_edges() {
        assert_eq!(conv4(100, &[200, 300, 400], &[64, 32, -32, 16], 0), 150);
        assert_eq!(conv4(0, &[0; 3], &[0; 4], -32), 0);
        assert_eq!(conv4(i16::MAX, &[i16::MAX; 3], &[127; 4], 0), i16::MAX);
    }
}

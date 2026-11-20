//! Integer-only ternary micro-SSM forward pass.
use crate::{
    BytePredictor, Dist256, ModelId,
    qmath::{isqrt, rshr, sat16, sat30},
    softmax::softmax,
    tssm::Tssm,
};

fn rmsnorm(u: &[i16], gain: &[i16]) -> Vec<i16> {
    let ss: i64 = u.iter().map(|&x| i64::from(x) * i64::from(x)).sum();
    let r = isqrt((ss as u64 >> u.len().ilog2()) + 1);
    let inv = (1 << 24) / r;
    u.iter()
        .zip(gain)
        .map(|(&x, &g)| sat16(rshr(i64::from(x) * inv as i64 * i64::from(g), 28)))
        .collect()
}

fn conv4(x: i16, past: &[i16; 3], taps: &[i8], bias: i16) -> i16 {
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
    history: Vec<[i16; 3]>,
    cursor: usize,
}

/// Stateful arch-v1 predictor with a cached next-byte distribution.
#[derive(Clone)]
pub struct TernarySsm {
    model: Tssm,
    states: Vec<State>,
    dist: Dist256,
}

impl TernarySsm {
    /// Creates a predictor and processes the virtual initial zero byte.
    pub fn new(model: Tssm) -> Self {
        let c = model.weights().config;
        let states = (0..c.layers)
            .map(|_| State {
                s: vec![0; c.d_inner() * usize::from(c.d_state)],
                history: vec![[0; 3]; c.d_inner()],
                cursor: 0,
            })
            .collect();
        let mut result = Self {
            model,
            states,
            dist: [256; 256],
        };
        result.reset();
        result
    }

    fn forward(&mut self, byte: u8) {
        let w = self.model.weights();
        let c = w.config;
        let d = usize::from(c.d_model);
        let n = usize::from(c.d_state);
        let e = c.d_inner();
        let silu = |x: i16| w.silu[((i32::from(x) >> 4).clamp(-2048, 2047) + 2048) as usize];
        let mut x: Vec<i16> = w.embedding[usize::from(byte) * d..(usize::from(byte) + 1) * d]
            .iter()
            .map(|&v| i16::from(v) * 4)
            .collect();
        for (l, state) in w.layers.iter().zip(&mut self.states) {
            let u = rmsnorm(&x, &l.norm);
            let mut z = vec![0; e];
            let mut xs = vec![0; e];
            let mut b = vec![0; n];
            let mut cc = vec![0; n];
            let mut dtr = vec![0; c.heads()];
            l.in_z.matvec(&u, &mut z);
            l.in_xs.matvec(&u, &mut xs);
            l.in_b.matvec(&u, &mut b);
            l.in_c.matvec(&u, &mut cc);
            l.in_dtr.matvec(&u, &mut dtr);
            for (i, v) in xs.iter_mut().enumerate() {
                let raw = *v;
                let past = std::array::from_fn(|k| state.history[i][(state.cursor + 2 - k) % 3]);
                *v = silu(conv4(raw, &past, &l.conv_w[i * 4..i * 4 + 4], l.conv_b[i]));
                state.history[i][state.cursor] = raw;
            }
            state.cursor = (state.cursor + 1) % 3;
            let mut y = vec![0; e];
            for (h, &raw) in dtr.iter().enumerate() {
                let k = (rshr(i64::from(raw), 4) + 512).clamp(0, 1023) as usize;
                let dt = i64::from(l.dt[h * 1024 + k]);
                let a = i64::from(l.decay[h * 1024 + k]);
                for p in 0..usize::from(c.head_dim) {
                    let i = h * usize::from(c.head_dim) + p;
                    let dx = rshr(dt * i64::from(xs[i]), 12);
                    let mut acc = 0i64;
                    for j in 0..n {
                        let s = &mut state.s[i * n + j];
                        *s = sat30(rshr(a * i64::from(*s), 15) + dx * i64::from(b[j]));
                        acc += i64::from(*s) * i64::from(cc[j]);
                    }
                    let read =
                        sat16(rshr(acc, 16) + rshr(i64::from(l.d_skip[h]) * i64::from(xs[i]), 12));
                    y[i] = sat16(rshr(i64::from(read) * i64::from(silu(z[i])), 8));
                }
            }
            let mut out = vec![0; d];
            l.out.matvec(&y, &mut out);
            for (v, o) in x.iter_mut().zip(out) {
                *v = sat16(i64::from(*v) + i64::from(o));
            }
        }
        let u = rmsnorm(&x, &w.final_norm);
        let mut logits = [0; 256];
        w.head.matvec(&u, &mut logits);
        self.dist = softmax(&logits);
    }
}

impl BytePredictor for TernarySsm {
    fn reset(&mut self) {
        for s in &mut self.states {
            s.s.fill(0);
            s.history.fill([0; 3]);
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
    #[test]
    fn norm_edges() {
        assert_eq!(rmsnorm(&[0; 32], &[4096; 32]), vec![0; 32]);
        assert_eq!(rmsnorm(&[256; 32], &[4096; 32]), vec![256; 32]);
        assert!(
            rmsnorm(&[i16::MIN; 32], &[i16::MIN; 32])
                .iter()
                .all(|&v| v > 0)
        );
    }
    #[test]
    fn conv_edges() {
        assert_eq!(conv4(100, &[200, 300, 400], &[64, 32, -32, 16], 0), 150);
        assert_eq!(conv4(0, &[0; 3], &[0; 4], -32), 0);
        assert_eq!(conv4(i16::MAX, &[i16::MAX; 3], &[127; 4], 0), i16::MAX);
    }
}

//! Loader and writer for `.tssm` ternary SSM weight files.
//!
//! `FORMAT-TSSM.md` at the repository root is the normative description.
//! Parsing is strict: every field, shape, table range and the SHA-256
//! trailer is checked, and each model has exactly one valid encoding, so
//! [`Tssm::to_bytes`] reproduces the parsed file byte for byte.

use crate::ternary::{TernaryError, TernaryMatrix, packed_row_len};
use sha2::{Digest, Sha256};

pub const MAGIC: [u8; 4] = *b"TSSM";
pub const VERSION: u8 = 1;
/// Architecture v1 of the v0.2 spec: Mamba-2 style, one B/C group.
pub const ARCH: u8 = 1;
pub const SILU_LEN: usize = 4096;
/// Entries per head in the `DT` and `DECAY` tables.
pub const DT_LEN: usize = 1024;
pub const DECAY_MIN: u16 = 1;
pub const DECAY_MAX: u16 = 32767;
/// Bytes in the SHA-256 trailer.
pub const TRAILER_LEN: usize = 32;
const HEADER_LEN: usize = 16;

/// Tensor ids. Global tensors use fixed ids; layer `l` tensor `k` is
/// [`layer(l, k)`](layer). Files list tensors in increasing id order.
pub mod id {
    pub const EMBEDDING: u16 = 0x0001;
    pub const SILU: u16 = 0x0002;
    pub const FINAL_NORM: u16 = 0xF001;
    pub const HEAD: u16 = 0xF002;

    pub const NORM: u16 = 0;
    pub const IN_Z: u16 = 1;
    pub const IN_XS: u16 = 2;
    pub const IN_B: u16 = 3;
    pub const IN_C: u16 = 4;
    pub const IN_DTR: u16 = 5;
    pub const CONV_W: u16 = 6;
    pub const CONV_B: u16 = 7;
    pub const DT: u16 = 8;
    pub const DECAY: u16 = 9;
    pub const D_SKIP: u16 = 10;
    pub const OUT: u16 = 11;
    /// Tensors per layer.
    pub const PER_LAYER: u16 = 12;

    /// Id of tensor `k` of layer `l` (0-based).
    pub const fn layer(l: u8, k: u16) -> u16 {
        0x0100 * (l as u16 + 1) + k
    }
}

/// Element type of a tensor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Dtype {
    Tern2 = 0,
    I8 = 1,
    I16 = 2,
    U16 = 3,
    U32 = 4,
}

/// Architecture header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Config {
    /// `D`: 32 or 64.
    pub d_model: u16,
    /// `N`: 16.
    pub d_state: u16,
    /// 1 or 2; `d_inner = expand * d_model`.
    pub expand: u8,
    /// `P`: 32; `heads = d_inner / head_dim`.
    pub head_dim: u8,
    /// 1 or 2.
    pub layers: u8,
    /// Depthwise convolution width: 4.
    pub conv: u8,
}

impl Config {
    /// The spec's default: about 0.1M parameters.
    pub const DEFAULT: Self = Self {
        d_model: 64,
        d_state: 16,
        expand: 2,
        head_dim: 32,
        layers: 2,
        conv: 4,
    };

    pub fn validate(&self) -> Result<(), TssmError> {
        let ok = matches!(self.d_model, 32 | 64)
            && self.d_state == 16
            && matches!(self.expand, 1 | 2)
            && self.head_dim == 32
            && matches!(self.layers, 1 | 2)
            && self.conv == 4;
        if ok {
            Ok(())
        } else {
            Err(TssmError::UnsupportedConfig(*self))
        }
    }

    /// `E = expand * d_model`.
    pub fn d_inner(&self) -> usize {
        usize::from(self.expand) * usize::from(self.d_model)
    }

    /// `H = E / head_dim`.
    pub fn heads(&self) -> usize {
        self.d_inner() / usize::from(self.head_dim)
    }

    /// Number of tensors in a file with this config.
    pub fn tensor_count(&self) -> usize {
        4 + usize::from(self.layers) * usize::from(id::PER_LAYER)
    }

    /// Id, dtype and dims of every tensor, in file order. Ternary dims are
    /// `[rows, cols]` = `[outputs, inputs]`.
    pub fn layout(&self) -> Vec<(u16, Dtype, Vec<usize>)> {
        let (d, n, e, h) = (
            usize::from(self.d_model),
            usize::from(self.d_state),
            self.d_inner(),
            self.heads(),
        );
        let mut out = vec![
            (id::EMBEDDING, Dtype::I8, vec![256, d]),
            (id::SILU, Dtype::I16, vec![SILU_LEN]),
        ];
        for l in 0..self.layers {
            let t = |k| id::layer(l, k);
            out.extend([
                (t(id::NORM), Dtype::I16, vec![d]),
                (t(id::IN_Z), Dtype::Tern2, vec![e, d]),
                (t(id::IN_XS), Dtype::Tern2, vec![e, d]),
                (t(id::IN_B), Dtype::Tern2, vec![n, d]),
                (t(id::IN_C), Dtype::Tern2, vec![n, d]),
                (t(id::IN_DTR), Dtype::Tern2, vec![h, d]),
                (t(id::CONV_W), Dtype::I8, vec![e, usize::from(self.conv)]),
                (t(id::CONV_B), Dtype::I16, vec![e]),
                (t(id::DT), Dtype::U16, vec![h, DT_LEN]),
                (t(id::DECAY), Dtype::U16, vec![h, DT_LEN]),
                (t(id::D_SKIP), Dtype::I16, vec![h]),
                (t(id::OUT), Dtype::Tern2, vec![d, e]),
            ]);
        }
        out.push((id::FINAL_NORM, Dtype::I16, vec![d]));
        out.push((id::HEAD, Dtype::Tern2, vec![256, d]));
        out
    }
}

/// One SSM layer. Vectors are row-major in the dims of [`Config::layout`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Layer {
    /// RMSNorm gain, i16 Q12, `[D]`.
    pub norm: Vec<i16>,
    /// The five `in_proj` sub-blocks, each with its own `(m, s)`.
    pub in_z: TernaryMatrix,
    pub in_xs: TernaryMatrix,
    pub in_b: TernaryMatrix,
    pub in_c: TernaryMatrix,
    pub in_dtr: TernaryMatrix,
    /// Depthwise conv taps, i8 Q6, `[E, 4]`, tap `k` applies to `xs_{t-k}`.
    pub conv_w: Vec<i8>,
    /// Conv bias, i16 Q14, `[E]`.
    pub conv_b: Vec<i16>,
    /// `softplus(dt + bias)` per head, u16 Q12, `[H, 1024]`.
    pub dt: Vec<u16>,
    /// Per-step decay per head, u16 Q15 in `1..=32767`, `[H, 1024]`.
    pub decay: Vec<u16>,
    /// Skip gain per head, i16 Q12, `[H]`.
    pub d_skip: Vec<i16>,
    pub out: TernaryMatrix,
}

/// Every tensor of a model.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Weights {
    pub config: Config,
    /// i8 Q6, `[256, D]`.
    pub embedding: Vec<i8>,
    /// i16 Q8 SiLU of `(i - 2048) / 16` at index `i`, `[4096]`.
    pub silu: Vec<i16>,
    pub layers: Vec<Layer>,
    /// i16 Q12, `[D]`.
    pub final_norm: Vec<i16>,
    /// `[256, D]`.
    pub head: TernaryMatrix,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TssmError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u8),
    UnsupportedArch(u8),
    UnsupportedConfig(Config),
    TensorCount {
        expected: usize,
        found: usize,
    },
    /// A tensor id other than the next one in file order.
    UnexpectedTensor {
        expected: u16,
        found: u16,
    },
    BadDtype {
        id: u16,
        dtype: u8,
    },
    BadShape {
        id: u16,
    },
    BadLength {
        id: u16,
    },
    /// Nonzero `(m, s)` on a non-ternary tensor.
    BadScale {
        id: u16,
    },
    Ternary {
        id: u16,
        error: TernaryError,
    },
    /// A table value outside its range (`DECAY` must be `1..=32767`).
    TableRange {
        id: u16,
    },
    BadChecksum,
    TrailingBytes,
}

impl std::fmt::Display for TssmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => f.write_str("truncated .tssm file"),
            Self::BadMagic => f.write_str("not a .tssm file"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .tssm version {v}"),
            Self::UnsupportedArch(a) => write!(f, "unsupported .tssm architecture {a}"),
            Self::UnsupportedConfig(c) => write!(f, "unsupported .tssm config {c:?}"),
            Self::TensorCount { expected, found } => {
                write!(f, "expected {expected} tensors, found {found}")
            }
            Self::UnexpectedTensor { expected, found } => {
                write!(f, "expected tensor {expected:#06x}, found {found:#06x}")
            }
            Self::BadDtype { id, dtype } => write!(f, "tensor {id:#06x}: wrong dtype {dtype}"),
            Self::BadShape { id } => write!(f, "tensor {id:#06x}: wrong shape"),
            Self::BadLength { id } => write!(f, "tensor {id:#06x}: wrong byte length"),
            Self::BadScale { id } => write!(f, "tensor {id:#06x}: nonzero scale on a table"),
            Self::Ternary { id, error } => write!(f, "tensor {id:#06x}: {error}"),
            Self::TableRange { id } => write!(f, "tensor {id:#06x}: value out of range"),
            Self::BadChecksum => f.write_str(".tssm checksum mismatch"),
            Self::TrailingBytes => f.write_str("trailing bytes after .tssm trailer"),
        }
    }
}

impl std::error::Error for TssmError {}

/// A validated model and the SHA-256 of its file, which `.trit` headers
/// store as the weights hash.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Tssm {
    weights: Weights,
    hash: [u8; 32],
}

impl Tssm {
    /// Validates `weights` by encoding and parsing them.
    pub fn new(weights: Weights) -> Result<Self, TssmError> {
        weights.config.validate()?;
        check_shapes(&weights)?;
        Self::parse(&encode(&weights))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, TssmError> {
        let weights = parse(bytes)?;
        Ok(Self {
            weights,
            hash: Sha256::digest(bytes).into(),
        })
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    pub fn config(&self) -> &Config {
        &self.weights.config
    }

    /// SHA-256 of the whole file, trailer included.
    pub fn weights_hash(&self) -> [u8; 32] {
        self.hash
    }

    /// The file this model was parsed from.
    pub fn to_bytes(&self) -> Vec<u8> {
        encode(&self.weights)
    }
}

enum Tensor<'a> {
    Tern(&'a TernaryMatrix),
    I8(&'a [i8]),
    I16(&'a [i16]),
    U16(&'a [u16]),
}

fn tensors(w: &Weights) -> Vec<Tensor<'_>> {
    let mut out = vec![Tensor::I8(&w.embedding), Tensor::I16(&w.silu)];
    for l in &w.layers {
        out.extend([
            Tensor::I16(&l.norm),
            Tensor::Tern(&l.in_z),
            Tensor::Tern(&l.in_xs),
            Tensor::Tern(&l.in_b),
            Tensor::Tern(&l.in_c),
            Tensor::Tern(&l.in_dtr),
            Tensor::I8(&l.conv_w),
            Tensor::I16(&l.conv_b),
            Tensor::U16(&l.dt),
            Tensor::U16(&l.decay),
            Tensor::I16(&l.d_skip),
            Tensor::Tern(&l.out),
        ]);
    }
    out.push(Tensor::I16(&w.final_norm));
    out.push(Tensor::Tern(&w.head));
    out
}

/// Checks that every tensor has its layout's shape and count, since
/// [`encode`] writes the layout's dims rather than the tensors' own.
fn check_shapes(w: &Weights) -> Result<(), TssmError> {
    let layout = w.config.layout();
    let data = tensors(w);
    if data.len() != layout.len() {
        return Err(TssmError::TensorCount {
            expected: layout.len(),
            found: data.len(),
        });
    }
    for ((tid, _, dims), tensor) in layout.iter().zip(&data) {
        let ok = match tensor {
            Tensor::Tern(t) => [t.rows(), t.cols()] == dims[..],
            Tensor::I8(v) => v.len() == dims.iter().product(),
            Tensor::I16(v) => v.len() == dims.iter().product(),
            Tensor::U16(v) => v.len() == dims.iter().product(),
        };
        if !ok {
            return Err(TssmError::BadShape { id: *tid });
        }
    }
    Ok(())
}

/// Encodes with the layout's ids and dims; [`parse`] rejects any data that
/// does not fit them.
fn encode(w: &Weights) -> Vec<u8> {
    let c = &w.config;
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&[VERSION, ARCH]);
    out.extend_from_slice(&c.d_model.to_be_bytes());
    out.extend_from_slice(&c.d_state.to_be_bytes());
    out.extend_from_slice(&[c.expand, c.head_dim, c.layers, c.conv]);
    let layout = c.layout();
    let data = tensors(w);
    out.extend_from_slice(&(data.len() as u16).to_be_bytes());
    for ((tid, dtype, dims), tensor) in layout.iter().zip(&data) {
        out.extend_from_slice(&tid.to_be_bytes());
        out.push(*dtype as u8);
        out.push(dims.len() as u8);
        for &dim in dims {
            out.extend_from_slice(&(dim as u16).to_be_bytes());
        }
        let (m, s, payload): (u16, u8, Vec<u8>) = match tensor {
            Tensor::Tern(t) => (t.m(), t.s(), t.packed().to_vec()),
            Tensor::I8(v) => (0, 0, v.iter().map(|&x| x as u8).collect()),
            Tensor::I16(v) => (0, 0, v.iter().flat_map(|x| x.to_be_bytes()).collect()),
            Tensor::U16(v) => (0, 0, v.iter().flat_map(|x| x.to_be_bytes()).collect()),
        };
        out.extend_from_slice(&m.to_be_bytes());
        out.push(s);
        out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        out.extend_from_slice(&payload);
    }
    let trailer = Sha256::digest(&out);
    out.extend_from_slice(&trailer);
    out
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], TssmError> {
        let end = self.pos.checked_add(n).ok_or(TssmError::Truncated)?;
        let s = self.bytes.get(self.pos..end).ok_or(TssmError::Truncated)?;
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, TssmError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, TssmError> {
        Ok(u16::from_be_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, TssmError> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
}

enum Decoded {
    Tern(TernaryMatrix),
    I8(Vec<i8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
}

fn parse(bytes: &[u8]) -> Result<Weights, TssmError> {
    let mut r = Reader { bytes, pos: 0 };
    if r.take(4).map_err(|_| TssmError::BadMagic)? != MAGIC {
        return Err(TssmError::BadMagic);
    }
    let version = r.u8()?;
    if version != VERSION {
        return Err(TssmError::UnsupportedVersion(version));
    }
    let arch = r.u8()?;
    if arch != ARCH {
        return Err(TssmError::UnsupportedArch(arch));
    }
    let config = Config {
        d_model: r.u16()?,
        d_state: r.u16()?,
        expand: r.u8()?,
        head_dim: r.u8()?,
        layers: r.u8()?,
        conv: r.u8()?,
    };
    config.validate()?;
    let count = usize::from(r.u16()?);
    debug_assert_eq!(r.pos, HEADER_LEN);
    let layout = config.layout();
    if count != layout.len() {
        return Err(TssmError::TensorCount {
            expected: layout.len(),
            found: count,
        });
    }
    let mut decoded = Vec::with_capacity(count);
    for (expected, dtype, dims) in &layout {
        decoded.push(read_tensor(&mut r, *expected, *dtype, dims)?);
    }
    let rest = bytes.len() - r.pos;
    if rest < TRAILER_LEN {
        return Err(TssmError::Truncated);
    }
    if rest > TRAILER_LEN {
        return Err(TssmError::TrailingBytes);
    }
    if Sha256::digest(&bytes[..r.pos])[..] != bytes[r.pos..] {
        return Err(TssmError::BadChecksum);
    }
    Ok(assemble(config, decoded))
}

fn read_tensor(
    r: &mut Reader<'_>,
    expected: u16,
    dtype: Dtype,
    dims: &[usize],
) -> Result<Decoded, TssmError> {
    let tid = r.u16()?;
    if tid != expected {
        return Err(TssmError::UnexpectedTensor {
            expected,
            found: tid,
        });
    }
    let found_dtype = r.u8()?;
    if found_dtype != dtype as u8 {
        return Err(TssmError::BadDtype {
            id: tid,
            dtype: found_dtype,
        });
    }
    let rank = usize::from(r.u8()?);
    let mut found_dims = Vec::with_capacity(rank);
    for _ in 0..rank {
        found_dims.push(usize::from(r.u16()?));
    }
    if found_dims != dims {
        return Err(TssmError::BadShape { id: tid });
    }
    let m = r.u16()?;
    let s = r.u8()?;
    if dtype != Dtype::Tern2 && (m, s) != (0, 0) {
        return Err(TssmError::BadScale { id: tid });
    }
    let elems: usize = dims.iter().product();
    let expected_len = match dtype {
        Dtype::Tern2 => dims[0] * packed_row_len(dims[1]),
        Dtype::I8 => elems,
        Dtype::I16 | Dtype::U16 => 2 * elems,
        Dtype::U32 => 4 * elems,
    };
    if r.u32()? as usize != expected_len {
        return Err(TssmError::BadLength { id: tid });
    }
    let data = r.take(expected_len)?;
    let pairs = || data.as_chunks::<2>().0.iter().copied();
    Ok(match dtype {
        Dtype::Tern2 => Decoded::Tern(
            TernaryMatrix::from_packed(dims[0], dims[1], data, m, s)
                .map_err(|error| TssmError::Ternary { id: tid, error })?,
        ),
        Dtype::I8 => Decoded::I8(data.iter().map(|&b| b as i8).collect()),
        Dtype::I16 => Decoded::I16(pairs().map(i16::from_be_bytes).collect()),
        Dtype::U16 => {
            let v: Vec<u16> = pairs().map(u16::from_be_bytes).collect();
            if tid & 0xFF == id::DECAY && v.iter().any(|x| !(DECAY_MIN..=DECAY_MAX).contains(x)) {
                return Err(TssmError::TableRange { id: tid });
            }
            Decoded::U16(v)
        }
        Dtype::U32 => unreachable!("no arch v1 tensor is u32"),
    })
}

fn assemble(config: Config, decoded: Vec<Decoded>) -> Weights {
    let mut it = decoded.into_iter();
    let mut next = || it.next().expect("decoded follows the layout");
    macro_rules! take {
        ($variant:ident) => {
            match next() {
                Decoded::$variant(v) => v,
                _ => unreachable!("decoded follows the layout"),
            }
        };
    }
    let embedding = take!(I8);
    let silu = take!(I16);
    let layers = (0..config.layers)
        .map(|_| Layer {
            norm: take!(I16),
            in_z: take!(Tern),
            in_xs: take!(Tern),
            in_b: take!(Tern),
            in_c: take!(Tern),
            in_dtr: take!(Tern),
            conv_w: take!(I8),
            conv_b: take!(I16),
            dt: take!(U16),
            decay: take!(U16),
            d_skip: take!(I16),
            out: take!(Tern),
        })
        .collect();
    Weights {
        config,
        embedding,
        silu,
        layers,
        final_norm: take!(I16),
        head: take!(Tern),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn tern(&mut self, rows: usize, cols: usize) -> TernaryMatrix {
            let w: Vec<i8> = (0..rows * cols)
                .map(|_| (self.next() % 3) as i8 - 1)
                .collect();
            let m = self.next() as u16;
            let s = (self.next() % 63) as u8;
            TernaryMatrix::from_weights(rows, cols, &w, m, s).unwrap()
        }
        fn i8s(&mut self, n: usize) -> Vec<i8> {
            (0..n).map(|_| self.next() as i8).collect()
        }
        fn i16s(&mut self, n: usize) -> Vec<i16> {
            (0..n).map(|_| self.next() as i16).collect()
        }
        fn u16s(&mut self, n: usize, lo: u16, hi: u16) -> Vec<u16> {
            (0..n)
                .map(|_| (u32::from(lo) + self.next() % (u32::from(hi - lo) + 1)) as u16)
                .collect()
        }
    }

    fn random_weights(config: Config, seed: u64) -> Weights {
        let mut r = Lcg(seed);
        let (d, n, e, h) = (
            usize::from(config.d_model),
            usize::from(config.d_state),
            config.d_inner(),
            config.heads(),
        );
        Weights {
            config,
            embedding: r.i8s(256 * d),
            silu: r.i16s(SILU_LEN),
            layers: (0..config.layers)
                .map(|_| Layer {
                    norm: r.i16s(d),
                    in_z: r.tern(e, d),
                    in_xs: r.tern(e, d),
                    in_b: r.tern(n, d),
                    in_c: r.tern(n, d),
                    in_dtr: r.tern(h, d),
                    conv_w: r.i8s(e * 4),
                    conv_b: r.i16s(e),
                    dt: r.u16s(h * DT_LEN, 0, u16::MAX),
                    decay: r.u16s(h * DT_LEN, DECAY_MIN, DECAY_MAX),
                    d_skip: r.i16s(h),
                    out: r.tern(d, e),
                })
                .collect(),
            final_norm: r.i16s(d),
            head: r.tern(256, d),
        }
    }

    fn all_configs() -> Vec<Config> {
        let mut out = Vec::new();
        for d_model in [32, 64] {
            for expand in [1, 2] {
                for layers in [1, 2] {
                    out.push(Config {
                        d_model,
                        expand,
                        layers,
                        ..Config::DEFAULT
                    });
                }
            }
        }
        out
    }

    fn sample() -> Vec<u8> {
        encode(&random_weights(
            Config {
                d_model: 32,
                layers: 1,
                ..Config::DEFAULT
            },
            7,
        ))
    }

    /// Replaces the trailer so that only the edited field is wrong.
    fn reseal(mut bytes: Vec<u8>) -> Vec<u8> {
        let body = bytes.len() - TRAILER_LEN;
        let digest = Sha256::digest(&bytes[..body]);
        bytes[body..].copy_from_slice(&digest);
        bytes
    }

    /// Offset of each tensor record in a valid file.
    fn tensor_offsets(bytes: &[u8]) -> Vec<usize> {
        let mut out = Vec::new();
        let mut pos = HEADER_LEN;
        while pos < bytes.len() - TRAILER_LEN {
            out.push(pos);
            let rank = usize::from(bytes[pos + 3]);
            let len_at = pos + 4 + 2 * rank + 3;
            let len = u32::from_be_bytes(bytes[len_at..len_at + 4].try_into().unwrap()) as usize;
            pos = len_at + 4 + len;
        }
        out
    }

    fn corrupt(at: usize, value: u8) -> Result<Tssm, TssmError> {
        let mut bytes = sample();
        bytes[at] = value;
        Tssm::parse(&reseal(bytes))
    }

    #[test]
    fn round_trips_every_config() {
        for (seed, config) in all_configs().into_iter().enumerate() {
            let weights = random_weights(config, seed as u64);
            let bytes = encode(&weights);
            let tssm = Tssm::parse(&bytes).unwrap();
            assert_eq!(tssm.weights(), &weights);
            assert_eq!(tssm.to_bytes(), bytes);
            assert_eq!(
                tssm.weights_hash(),
                <[u8; 32]>::from(Sha256::digest(&bytes))
            );
            assert_eq!(tensor_offsets(&bytes).len(), config.tensor_count());
            assert_eq!(Tssm::new(weights).unwrap(), tssm);
        }
    }

    #[test]
    fn new_rejects_wrong_shapes() {
        let config = Config::DEFAULT;
        let mut w = random_weights(config, 3);
        // Same packed length as the expected 128 x 64, different rows.
        w.layers[0].in_z = TernaryMatrix::from_weights(64, 128, &[0; 64 * 128], 1, 0).unwrap();
        assert_eq!(
            Tssm::new(w).unwrap_err(),
            TssmError::BadShape {
                id: id::layer(0, id::IN_Z)
            }
        );
        let mut w = random_weights(config, 3);
        w.layers[1].d_skip.push(0);
        assert_eq!(
            Tssm::new(w).unwrap_err(),
            TssmError::BadShape {
                id: id::layer(1, id::D_SKIP)
            }
        );
        let mut w = random_weights(config, 3);
        w.layers.pop();
        assert_eq!(
            Tssm::new(w).unwrap_err(),
            TssmError::TensorCount {
                expected: 28,
                found: 16
            }
        );
    }

    #[test]
    fn default_model_size() {
        let config = Config::DEFAULT;
        let ternary: usize = config
            .layout()
            .iter()
            .filter(|(_, dtype, _)| *dtype == Dtype::Tern2)
            .map(|(_, _, dims)| dims[0] * dims[1])
            .sum();
        assert_eq!(
            ternary,
            2 * (64 * (2 * 128 + 2 * 16 + 4) + 128 * 64) + 64 * 256
        );
        assert!(ternary / 4 < 30 * 1024);
        // Packed weights plus the 16 KB embedding and 16 KB of DT/DECAY tables
        // per layer.
        let bytes = encode(&random_weights(config, 1));
        assert_eq!(bytes.len(), 77268);
    }

    #[test]
    fn rejects_bad_header() {
        assert_eq!(corrupt(0, b'X').unwrap_err(), TssmError::BadMagic);
        assert_eq!(corrupt(4, 2).unwrap_err(), TssmError::UnsupportedVersion(2));
        assert_eq!(corrupt(5, 0).unwrap_err(), TssmError::UnsupportedArch(0));
        for (at, value) in [(7, 48), (9, 8), (10, 3), (11, 16), (12, 3), (13, 2)] {
            assert!(matches!(
                corrupt(at, value).unwrap_err(),
                TssmError::UnsupportedConfig(_)
            ));
        }
        assert_eq!(
            corrupt(15, 15).unwrap_err(),
            TssmError::TensorCount {
                expected: 16,
                found: 15
            }
        );
        assert_eq!(Tssm::parse(b"").unwrap_err(), TssmError::BadMagic);
        assert_eq!(Tssm::parse(b"TSSM").unwrap_err(), TssmError::Truncated);
    }

    #[test]
    fn rejects_bad_tensors() {
        let bytes = sample();
        let offsets = tensor_offsets(&bytes);
        let emb = offsets[0];
        let in_z = offsets[3];
        let decay = offsets[11];
        assert_eq!(
            corrupt(emb + 1, 2).unwrap_err(),
            TssmError::UnexpectedTensor {
                expected: id::EMBEDDING,
                found: 2
            }
        );
        assert_eq!(
            corrupt(emb + 2, 2).unwrap_err(),
            TssmError::BadDtype {
                id: id::EMBEDDING,
                dtype: 2
            }
        );
        assert_eq!(
            corrupt(emb + 3, 1).unwrap_err(),
            TssmError::BadShape { id: id::EMBEDDING }
        );
        assert_eq!(
            corrupt(emb + 7, 33).unwrap_err(),
            TssmError::BadShape { id: id::EMBEDDING }
        );
        assert_eq!(
            corrupt(emb + 9, 1).unwrap_err(),
            TssmError::BadScale { id: id::EMBEDDING }
        );
        assert_eq!(
            corrupt(emb + 10, 1).unwrap_err(),
            TssmError::BadScale { id: id::EMBEDDING }
        );
        assert_eq!(
            corrupt(emb + 12, 0xFF).unwrap_err(),
            TssmError::BadLength { id: id::EMBEDDING }
        );
        let z = id::layer(0, id::IN_Z);
        assert_eq!(
            corrupt(in_z + 10, 63).unwrap_err(),
            TssmError::Ternary {
                id: z,
                error: TernaryError::Shift
            }
        );
        assert_eq!(
            corrupt(in_z + 15, 0b11).unwrap_err(),
            TssmError::Ternary {
                id: z,
                error: TernaryError::InvalidCode
            }
        );
        let decay_id = id::layer(0, id::DECAY);
        for value in [[0, 0], [0x80, 0], [0xFF, 0xFF]] {
            let mut b = bytes.clone();
            b[decay + 15..decay + 17].copy_from_slice(&value);
            assert_eq!(
                Tssm::parse(&reseal(b)).unwrap_err(),
                TssmError::TableRange { id: decay_id }
            );
        }
        // DT uses the full u16 range, so no value is out of range.
        let mut b = bytes.clone();
        b[offsets[10] + 15..offsets[10] + 17].copy_from_slice(&[0, 0]);
        Tssm::parse(&reseal(b)).unwrap();
    }

    #[test]
    fn rejects_bad_framing() {
        let bytes = sample();
        for len in 0..bytes.len() {
            assert!(Tssm::parse(&bytes[..len]).is_err(), "prefix {len}");
        }
        let mut b = bytes.clone();
        *b.last_mut().unwrap() ^= 1;
        assert_eq!(Tssm::parse(&b).unwrap_err(), TssmError::BadChecksum);
        let mut b = bytes.clone();
        b[HEADER_LEN + 20] ^= 1;
        assert_eq!(Tssm::parse(&b).unwrap_err(), TssmError::BadChecksum);
        let mut b = bytes.clone();
        b.push(0);
        assert_eq!(Tssm::parse(&b).unwrap_err(), TssmError::TrailingBytes);
    }
}

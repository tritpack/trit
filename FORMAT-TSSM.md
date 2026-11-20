# `.tssm` weight file, version 1

A `.tssm` file holds the weights and lookup tables of the ternary micro-SSM
byte predictor (architecture 1). Every multi-byte integer is big-endian. A
reader must reject any file that deviates from this document; each model has
exactly one valid encoding.

## Layout

```
offset  size  field
0       4     magic "TSSM"
4       1     version = 1
5       1     arch = 1
6       2     d_model      D: 32 or 64
8       2     d_state      N: 16
10      1     expand       1 or 2; E = expand * D
11      1     head_dim     P: 32; H = E / P
12      1     layers       L: 1 or 2
13      1     conv         4
14      2     tensor_count 4 + 12 * L
16            tensor records, in the order below
end-32  32    SHA-256 of every preceding byte
```

No bytes may follow the trailer. The `.trit` weights hash of a model is the
SHA-256 of the whole file, trailer included.

Each tensor record:

```
id u16 | dtype u8 | rank u8 | dims u16 x rank | m u16 | s u8 | byte_len u32 | data
```

* `dtype`: 0 `tern2`, 1 `i8`, 2 `i16`, 3 `u16`, 4 `u32` (reserved; unused in
  arch 1). `i16` and `u16` elements are big-endian.
* `(m, s)` is the requant pair of a `tern2` tensor; `s` must be at most 62.
  Every other dtype must store `m = 0, s = 0`.
* `byte_len` must equal the data size implied by dtype and dims.

## Ternary packing

A `tern2` tensor has dims `[rows, cols]` = `[outputs, inputs]`, stored row
by row. Each row is `ceil(cols / 4)` bytes, four weights per byte with the
first weight in the low two bits: `00 = 0`, `01 = +1`, `10 = -1`. Code `11`
is invalid, and the padding codes after the last weight of a row must be
`00`.

The matvec output is `y_j = sat16(rshr(acc_j * m, s))`, `acc_j = sum_i
W[j][i] * u_i` in i32, the product in i64, with `rshr(x, 0) = x` and
`rshr(x, s) = (x + 2^(s-1)) >> s` (arithmetic, round half up) for `s >= 1`.

## Tensors

`Qk` means value = integer / 2^k. Layer `l` (0-based) tensor `k` has id
`0x100 * (l + 1) + k`.

| id | name | dtype | dims | meaning |
| --- | --- | --- | --- | --- |
| `0x0001` | embedding | i8 | `[256, D]` | Q6, row = byte |
| `0x0002` | silu | i16 | `[4096]` | Q8 SiLU of `i / 16 - 128`, index `i` |
| layer + 0 | norm | i16 | `[D]` | RMSNorm gain, Q12 |
| layer + 1 | in_z | tern2 | `[E, D]` | gate branch |
| layer + 2 | in_xs | tern2 | `[E, D]` | SSM input |
| layer + 3 | in_B | tern2 | `[N, D]` | input projection of the state |
| layer + 4 | in_C | tern2 | `[N, D]` | output projection of the state |
| layer + 5 | in_dtr | tern2 | `[H, D]` | raw step size per head |
| layer + 6 | conv_w | i8 | `[E, 4]` | Q6 depthwise taps, tap `k` on `xs_{t-k}` |
| layer + 7 | conv_b | i16 | `[E]` | Q14 conv bias |
| layer + 8 | dt | u16 | `[H, 1024]` | Q12 `softplus(dt + bias)` per head |
| layer + 9 | decay | u16 | `[H, 1024]` | Q15 step decay per head, each in `1..=32767` |
| layer + 10 | d_skip | i16 | `[H]` | Q12 skip gain |
| layer + 11 | out | tern2 | `[D, E]` | output projection |
| `0xF001` | final_norm | i16 | `[D]` | RMSNorm gain, Q12 |
| `0xF002` | head | tern2 | `[256, D]` | logits, Q8 nats |

The five `in_proj` sub-blocks are separate tensors, each with its own
`(m, s)`, so the dynamic range of `dt` and `B/C` is independent of `z/xs`.
`dt` and `decay` are indexed by `clamp(rshr(dtr_h, 4) + 512, 0, 1023)`;
`silu` by `clamp(x >> 4, -2048, 2047) + 2048` for a Q8 input `x`. The
softmax table `EXP` is fixed by the spec and not stored.

## Integer forward pass

Reset clears the recurrent state and pre-convolution history, then processes
virtual byte zero. Each subsequent byte embeds to Q8, then each layer applies
RMSNorm, five independently requantized ternary projections, depthwise conv4
and SiLU. Per-head DT and DECAY update the Q16 state with i64 intermediates
and saturation to +/-2^30. The C readout plus skip is SiLU-gated, projected
and added to the residual with i16 saturation. Final RMSNorm and the ternary
head produce Q8 logits. Integer softmax assigns each symbol one count plus
`floor(EXP[min(max_logit-logit,4096)] * 65280 / sum_EXP)`; remaining counts go
to the lowest-index maximum. The cached distribution totals 65536.

`tools/tssm-train/int_ref.py` is the NumPy-only executable reference.
`gen_fixture.py` reproduces the untrained tiny fixture and golden sequences.
Golden SHA-256 streams include the initial prediction and each post-update
prediction, serialized as 256 big-endian u16 frequencies per step.

At the default config (D = 64, E = 128, L = 2) the file is 77,268 bytes:
about 29 KB of packed ternary weights, the 16 KB embedding, 8 KB of SiLU
and 16 KB of `dt`/`decay` tables per layer.

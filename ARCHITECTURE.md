# trit architecture

## codec modes

trit splits input into independent chunks so work parallelizes across cores
with identical archives at every thread count. two codec tiers cover everyday
speed and archival density.

### fast everyday mode (v1.6, default)

default compression uses 1 mib chunks (`chunk_log2 = 20`) and format 1.6
(chunk mode 6). the lz77 parser uses a two-entry 4-byte hash bucket and a
separate 8-byte match probe, three repeat offsets, 3-byte minimum matches, and
bounded lazy lookahead. it sends
literals and the three sequence code streams through independent 10-bit
four-way byte rans coders. extra bits are packed separately. the writer
chooses a stored chunk when the compressed payload is not smaller.

### legacy fast mode (v1.3)

the legacy fast api uses 1 mib chunks (`chunk_log2 = 20`) and format 1.3
(chunk mode 3). each chunk is parsed with byte-level lz77 using a 6-byte hash
probe, minimum match length 4, and lazy matching into five streams: literals,
literal-length codes, match-length codes, offset codes, and an extra-bits
bitstream. the four symbol streams are encoded independently with four-way
interleaved static byte rans (`trit-rans::byte_rans`). each stream begins with
a compact tag for a single repeated symbol, uncompressed raw bytes, or a static
frequency table summing to 4096 followed by four interleaved rans states. if
the mode 3 payload is not strictly smaller than the raw chunk, the writer emits
a stored chunk (mode 0).

### bit-level baseline (v1.1, `--baseline`)

baseline compression uses 4 mib chunks (`chunk_log2 = 22`) and format 1.1
(chunk mode 1). for each modeled chunk it resets the predictors and walks the
original bits from most to least significant. an adaptive four-input mixer
combines order 0 and order 2 bit counters, a byte predictor, and an lz77 style
hash match predictor. the match predictor supplies a probability, not a copy
instruction. the default byte predictor uses order 1 counts; the byte adapter
conditions the 256-way distribution on the prefix already seen to predict each
of the eight bits.

the mixer selects its weights by bit position and match length and adapts after
each observed bit. the encoder saves those probabilities in forward order and
codes them in reverse with single-state binary rans. the decoder reads the rans
stream in forward order, recreating and updating the same models after every
decoded bit.

## the bit exact ternary model (v1.2, v1.4, and v1.5)

in v1.2 full ssm mode (`--weights`, chunk mode 2), a ternary state space model
replaces only the order 1 byte predictor. each byte processed by the ssm is
embedded and passed through normalized projections, depthwise convolution, a
gated recurrent state update, and a residual connection. a final projection and
integer softmax produce the next byte distribution. the adapter reuses that
distribution for all eight bit predictions until another byte is available.

v1.4 fast ssm mode (chunk mode 4) keeps the mode 1 models and mixer running on
every bit and adds an adaptive probability map (apm) after the mixer. a smaller
bundled `d=32, l=1, expand=1` model (24,160 bytes) runs only on every fourth
eligible byte when active match length is below 5 at byte start, and skips the
ssm on all other bytes. on every bit the apm blends an always-trained anchor
counter with an ssm-indexed counter when the ssm ran, then averages the result
with the mixer prediction. the original 77,268-byte model remains embedded for
decoding legacy v1.2 archives.

v1.5 four-stream batched ssm mode (`--best`, format 1.5, chunk mode 5) divides
each 4 mib chunk into four contiguous quarter-chunk streams. each stream starts
at byte index zero with independent order 0, order 2, order 1, apm, match, and
binary rans state, following the mode 4 rules and using the same 24,160-byte
bundled checkpoint. match tables are sized to `2^20` end offsets per
quarter-chunk lane instead of `2^22`, and immutable model weights and lookup
tables are shared across lanes. because the four streams have no cross-stream
dependencies, the encoder and decoder schedule them together for simd inference
without changing bit-exact predictions.

the projection weights have three possible values: zero, one, and negative one.
1.58 bits is the information capacity of a ternary symbol, rounded from
`log2(3)`; this is not a measured weight entropy or the storage size. the
weight file actually packs four weights per byte, or two bits each before
padding and other tensors.

inference uses fixed point integers, explicit shifts, rounding, and saturation.
ternary dot products accumulate in signed 32 bit integers, then rescale with a
64 bit product and a specified rounded shift. the recurrent state uses 16
fractional bits, and lookup tables supply the activation and decay values.
integer softmax assigns a positive frequency to every byte, with any remainder
going to the lowest index maximum so the total is exactly 65,536. these rules
let different machines reproduce the same probabilities, which rans needs to
decode correctly. the [weight format](FORMAT-TSSM.md) specifies the arithmetic
and links it to the integer reference.

## fallback, fast fail, and integrity

each mode picks the smallest valid representation per chunk, with ties favoring
the lower mode number:

- default (`trit`): mode 3 or stored (mode 0).
- `--baseline`: mode 1 or stored (mode 0).
- `--weights`: stored (mode 0), mode 1, or mode 2.
- `--best`: stored (mode 0), mode 1, or mode 5.

before trying any ssm candidate (`--best` or `--weights`), an 8 kib prefix
probe checks the chunk's order-0 collision probability and four-byte window
repeats. if the prefix looks incompressible, the encoder skips ssm
initialization and encoding for that chunk and still chooses between baseline
and stored. stored chunks can still be larger than the original after archive
framing. the decoder only runs the model selected by each chunk.

readers accept format major 1, minor 0 through 5 (including legacy 1.2 and 1.4
archives). the fast writer always emits format 1.3. the baseline writer emits
format 1.1. `--weights` emits 1.2 and `--best` emits 1.5 only when at least one
chunk selects an ssm mode; otherwise both emit the same 1.1 archive as
`--baseline`. ssm headers record the model id and sha256 digest of the exact
weights file, not the weights themselves. headers and chunks carry crc32c
checksums, and the trailer records the original length and sha256 digest.
workers own separate model state, and chunks are written in input order
regardless of thread count. see the [archive format](FORMAT.md) for framing
details.

## what profiling changed

the [predictor profile](crates/trit-ssm/BENCHMARK.md) isolates scalar and
vector ssm inference with generated weights on one xeon core, where the best of
five trials improved from 44.382 to 169.134 kb/s across two optimization
rounds. the optimized path caches first-layer projections by byte because they
depend only on the embedding and fixed weights, and uses avx2 vector kernels on
x86-64 with portable integer kernels elsewhere. tests compare every optimized
path against the scalar reference equations.

v1.3 through v1.6 moved the end-to-end bottlenecks at both tiers:

- everyday speed: replacing the bit-level default with byte-level lz77 and
  four-way interleaved static byte rans shifted the trade-off toward throughput.
- archival speed and memory: batching four independent mode 5 streams for simd,
  sizing match tables to `2^20` entries per lane, reusing encoder buffers and
  fallback predictors, and fast-failing incompressible chunks reduced
  encoding cost while retaining the stronger archival model.

the overall canterbury results below are from the
[v1.6 rss suite](README.md#measured-v16-benchmarks), run on 2026-12-20 at
`bc1d778` on a 4-vcpu intel xeon ubuntu 22.04.5 vm. each codec ran five
single-threaded round trips per file.

| codec | compressed bytes | ratio | encode mb/s | decode mb/s | encode peak rss mib | decode peak rss mib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| trit | 678068 | 0.2412 | 56.72 | 74.94 | 4.75 | 4.12 |
| trit --baseline | 524046 | 0.1864 | 2.60 | 2.53 | 55.75 | 37.00 |
| trit --best | 495596 | 0.1763 | 1.25 | 2.27 | 38.10 | 36.00 |
| zstd -3 | 635691 | 0.2262 | 77.03 | 104.34 | 4.12 | 3.12 |
| zstd -19 | 524402 | 0.1866 | 3.27 | 97.66 | 20.25 | 3.12 |
| xz -6 | 492276 | 0.1751 | 3.34 | 52.62 | 27.25 | 2.75 |
| xz -9e | 493080 | 0.1754 | 1.82 | 54.07 | 44.25 | 2.75 |

on the separate [32 mib scaling fixture](README.md#32-mib-thread-scaling),
four threads raised default decode throughput from 221.21 to 253.75 mb/s
but reduced measured encode throughput from 163.24 to 145.18 mb/s. the
four-thread result is one run, compared with five single-threaded runs;
encode peak rss rose from 5.38 to 12.38 mib.

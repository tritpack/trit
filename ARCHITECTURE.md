# trit architecture

## archival candidate selection

```mermaid
flowchart LR
    A[raw chunk] --> B[stored bytes]
    A --> C[baseline model]
    A --> D{all samples noisy?}
    D -->|no| E[four ternary streams]
    E --> F[adaptive probabilities]
    F --> G[binary rans]
    C --> G
    B --> H[smallest valid payload]
    G --> H
    H --> I[frame with crc32c]
```

## codec modes

trit splits files into independent chunks. changing the thread count gives the
same archive.

### fast everyday mode (v1.7, default)

the default encoder uses 1 mib chunks (`chunk_log2 = 20`) and format 1.7
(chunk mode 7).

the standard lz77 search checks the two most recent match distances, a
two-entry 4-byte hash bucket and a separate 8-byte probe.

repeat matches can be as short as three bytes. the parser looks one byte ahead
for a longer match.

for chunks of at least 64 kib, the v1.7 writer samples 2 kib at each end. if
the two samples disagree it checks the middle.

two votes select a specialized search. otherwise the chunk keeps the standard
search.

samples containing a zero byte vote for the standard search to preserve short
matches in padded binary fields.

other samples compare 8-byte windows every two bytes. a 512-entry table counts
exact, nonzero repeats.

- at 512 or more hits, the parser probes all three recent distances.
  reusing a distance saves explicit offset bits on repeating records.
- with 128 to 511 hits and at most 32 distinct bytes, literals can cost less
  than offsets. skip the 4-byte table but keep repeat offsets.

the encoder selects a loop once per chunk. no strategy identifier is needed in
the archive.

the literal stream and the three sequence streams use independent 10-bit
four-way byte rans coders.

the writer packs extra length and offset bits in a 64-bit buffer.

it writes four bytes at a time in little-endian order and only the bytes it
needs at the end.

the decoder reads each extra field from a four-byte window. even a 22-bit
field starting at bit 7 fits. only the last byte can have padding.

the rans decoder expands each frequency once when it builds the table.
each state takes zero, one or two bytes from the shared stream.

if compression saves no space, trit stores the original chunk.

level 6 tries a larger table and samples every position between matches. it
scores lazy matches at six bits per saved literal minus offset bits.

the shorter payload wins. ties keep the first parse. both use the same
decoder.

format 1.7 uses a streaming blake3 digest of the raw bytes in chunk order.

the v1.6 compatibility writer always uses the standard search and writes mode
6 with a sha-256 trailer.

both formats support all three recent distances and use the same lz77 payload
layout.

### legacy fast mode (v1.3)

the legacy api writes format 1.3, mode 3, with 1 mib chunks
(`chunk_log2 = 20`).

byte lz77 uses a 6-byte hash probe, lazy matching and a minimum match of four
bytes.

five streams carry literals, literal lengths, match lengths, offsets and extra
bits.

the four symbol streams use four-way interleaved static byte rans
(`trit-rans::byte_rans`).

a tag selects a single symbol, raw bytes or a frequency table totaling 4096
followed by four interleaved rans states.

if the payload saves no space, trit stores the chunk in mode 0.

### bit-level baseline (v1.1, `--baseline`)

baseline uses format 1.1, mode 1, with 4 mib chunks (`chunk_log2 = 22`).

predictors reset per chunk and process bits from most to least significant.

the adaptive mixer combines order 0 and order 2 bit counters, a byte predictor
and an lz77 hash match predictor. a match supplies a probability.

the byte predictor uses order 1 counts. for each bit, the adapter narrows the
256 possible bytes using the prefix it has seen.

the mixer selects its weights by bit position and match length and adapts
after each observed bit.

the encoder saves those probabilities in forward order and codes them in
reverse with single-state binary rans.

the decoder reads the rans stream in forward order, recreating and updating
the same models after every decoded bit.

## the bit exact ternary model (v1.2, v1.4, and v1.5)

in format 1.2 (`--weights`, mode 2), a ternary state space model replaces the
order 1 byte predictor.

each byte goes through an embedding, normalized projections, depthwise
convolution, a gated recurrent update and a residual connection.

a final projection and integer softmax give the next byte distribution. the
adapter uses it for all eight bits.

format 1.4, mode 4, runs the mode 1 models and mixer on every bit and adds an
adaptive probability map (apm).

the bundled `d=32, l=1, expand=1` model takes 24,160 bytes. it runs on every
fourth eligible byte when the match length at byte start is below 5.

the apm trains an anchor counter on every bit. when the ssm runs, the apm
blends in an ssm-indexed counter.

it averages the result with the mixer prediction. the 77,268-byte model stays
bundled for legacy 1.2 archives.

format 1.5 (`--best`, mode 5) splits a 4 mib chunk into four contiguous
quarters.

each stream starts at index zero with its own order 0, order 2, order 1, apm,
match and binary rans state.

the streams follow mode 4 and share the 24,160-byte checkpoint and lookup
tables. each match table holds `2^20` end offsets instead of `2^22`.

the four streams are independent, so both encoding and decoding can batch them
for simd without changing predictions.

the projection weights have three possible values: zero, one, and negative
one.

1.58 bits is the information capacity of a ternary symbol, rounded from
`log2(3)`; this is not a measured weight entropy or the storage size.

the weight file actually packs four weights per byte, or two bits each before
padding and other tensors.

inference uses fixed point integers, explicit shifts, rounding, and
saturation.

ternary dot products accumulate in signed 32 bit integers, then rescale with a
64 bit product and a specified rounded shift.

the recurrent state uses 16 fractional bits, and lookup tables supply the
activation and decay values.

integer softmax assigns a positive frequency to every byte, with any remainder
going to the lowest index maximum so the total is exactly 65,536.

these rules let different machines reproduce the same probabilities, which
rans needs to decode correctly.

the [weight format](FORMAT-TSSM.md) specifies the arithmetic and links it to
the integer reference.

## fallback, fast fail, and integrity

each mode picks the smallest valid representation per chunk, with ties favoring
the lower mode number:

- default (`trit`) and `-6` use mode 7 or store the chunk (mode 0).
- `--compat` uses mode 6 or stores the chunk (mode 0).
- `--baseline`: mode 1 or stored (mode 0).
- `--weights`: stored (mode 0), mode 1, or mode 2.
- `--best`: stored (mode 0), mode 1, or mode 5.

before trying the ssm (`--best` or `--weights`), trit samples 8 kib at the
start, middle and end of the chunk.

it checks the order-0 collision probability and counts repeated four-byte
windows.

if all samples look incompressible, the encoder skips ssm initialization and
encoding for that chunk and still chooses between baseline and stored.

stored chunks can still be larger than the original after archive framing. the
decoder only runs the model selected by each chunk.

trit reads formats 1.0 through 1.7. `--baseline` writes 1.1. if any chunk uses
the ssm, `--weights` writes 1.2 and `--best` writes 1.5.

otherwise both produce the same archive as `--baseline`. ssm headers store the
model id and the sha256 digest of the weights.

the weights stay outside the archive. headers and chunks carry crc32c
checksums. the trailer records the original length and stream digest.

each worker owns its model state. trit writes chunks in input order. see the
[archive format](FORMAT.md) for framing details.

## scheduling and verification

fast compression keeps at most one reusable chunk per worker in flight.

the caller submits each chunk as it is read, takes results in input order,
updates the archive digest, writes the frame and refills its buffer.

a short first chunk or one worker runs inline.

modeled compression and decompression use ordered batches, creating threads
only when there is parallel work.

on a failed write the receivers are dropped and outstanding tasks finish
before the error returns.

when there are at least two workers per chunk, a mode 5 frame of at least 64
kib can split its four streams across spare workers.

encoding can score the baseline at the same time. the baseline still wins
equal-sized ties.

mode 6 and 7 payloads of at least 128 kib can decode the literal and three
sequence streams concurrently before replaying the lz77 matches.

crc32c is checked after reconstruction. thread counts never change the archive
layout.

the v1.6 compatibility writer and older formats use ring's sha-256 backend.

the v1.7 reader and writer compute blake3 over the same uncompressed bytes.

if a pool of at least three workers already exists, chunks of at least 512 kib
use blake3’s parallel update in that pool.

smaller chunks and single-threaded runs use the serial update. chunks enter
the digest in file order in both cases.

the neon model kernel converts decay from q15 to q31 and uses a rounded
doubling multiply-high.

the narrow path requires an absolute input update of at most 32,768. larger
values use wide arithmetic.

neon can share initial predictions between the first stream and baseline. one
thread can decode four streams in a batch.

## what profiling changed

the [predictor profile](crates/trit-ssm/BENCHMARK.md) compares scalar and
vector inference on one xeon core using generated weights.

after two rounds of changes the best of five runs went from 44.382 to 169.134
kb/s.

the first projection depends only on the byte embedding and fixed weights, so
trit caches it by byte.

tests check avx2 on x86-64, neon on arm64 and the portable integer fallback
against the scalar equations.

v1.3 through v1.6 moved the end-to-end bottlenecks at both tiers:

- fast mode switched from bit-level coding to byte lz77 and four-way
  interleaved static byte rans.
- archival mode batches four streams, uses smaller match tables, reuses
  buffers and predictors, and skips the ssm on noisy chunks.

the [format 1.6 rss suite](README.md#measured-v16-benchmarks) ran at `bc1d778`
on 2026-12-20.

each codec ran five single-threaded round trips per file on a 4-vcpu intel
xeon ubuntu 22.04.5 vm.

| codec | compressed bytes | ratio | encode mb/s | decode mb/s | encode peak rss mib | decode peak rss mib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| trit | 678068 | 0.2412 | 56.72 | 74.94 | 4.75 | 4.12 |
| trit --baseline | 524046 | 0.1864 | 2.60 | 2.53 | 55.75 | 37.00 |
| trit --best | 495596 | 0.1763 | 1.25 | 2.27 | 38.10 | 36.00 |
| zstd -3 | 635691 | 0.2262 | 77.03 | 104.34 | 4.12 | 3.12 |
| zstd -19 | 524402 | 0.1866 | 3.27 | 97.66 | 20.25 | 3.12 |
| xz -6 | 492276 | 0.1751 | 3.34 | 52.62 | 27.25 | 2.75 |
| xz -9e | 493080 | 0.1754 | 1.82 | 54.07 | 44.25 | 2.75 |

the [32 mib scaling test](README.md#32-mib-thread-scaling) used five runs per
pass.

four threads raised encoding from 163.24 to 221.05 mb/s and decoding from
221.21 to 251.20 mb/s. peak encode rss rose from 5.38 to 12.50 mib.

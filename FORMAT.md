# .trit format, version 1.7

all framing integers are unsigned and big-endian, with no alignment or padding.
readers accept major 1, minor 0 through 7. versions 1.0 and 1.1 apply the same
mode rules, including baseline modeled mode under a 1.0 header. historical 1.0
writers emitted only stored chunks. the default byte lz77 writer emits 1.7, even
for empty or all-stored archives. the legacy fast apis still emit 1.3 and 1.6.
the baseline and weights-enabled writers emit
1.1 unless the archive contains at least one SSM-modeled chunk, in which case
they emit 1.2. the `--best` writer emits 1.5 if a chunk selects batched ssm,
otherwise it emits the same 1.1 archive as the baseline writer.

## Header (46 bytes)

| Field | Bytes | Value |
| --- | ---: | --- |
| Magic | 4 | ASCII `TRIT` |
| major, minor | 2 | one byte each: 1, then 0 through 7 |
| flags | 2 | zero in 1.0 and 1.1; `SSM_FLAG = 1` in 1.2; `FAST_FLAG = 2` in 1.3; `FAST_SSM_FLAG = 4` in 1.4; `BATCH_SSM_FLAG = 8` in 1.5; `FAST_V2_FLAG = 16` in 1.6; `FAST_V2_BLAKE3_FLAG = 32` in 1.7 |
| Chunk log2 | 1 | Maximum chunk size is `2^chunk_log2` bytes (0–22); `DEFAULT_FAST_CHUNK_LOG2 = 20` (1 MiB) for byte LZ77, 22 (4 MiB) otherwise |
| Model ID | 1 | 1 (ternary micro-SSM arch v1) in 1.2, 1.4 and 1.5; zero otherwise |
| Weights hash | 32 | SHA-256 of the whole external or bundled `.tssm` file in 1.2, 1.4 and 1.5; all zero otherwise |
| Header CRC32C | 4 | CRC32C (Castagnoli) of the preceding 42 bytes |

## Chunk (repeated)

| Field | Bytes | Value |
| --- | ---: | --- |
| Raw length | 4 | 1 to the maximum chunk size, inclusive |
| mode | 1 | 0 for stored; 1 for baseline modeled; 2 for ssm-modeled; 3 for byte lz77 + rans; 4 for fast ssm; 5 for batched ssm; 6 and 7 for byte lz77 + 10-bit rans |
| Payload length | 4 | Equal to raw length for stored; nonzero and less than raw length otherwise |
| Raw CRC32C | 4 | CRC32C of the uncompressed chunk |
| payload | payload length | unmodified bytes for mode 0; binary rans for modes 1, 2 and 4; sequence payload below for modes 3, 6 and 7; four binary rans streams for mode 5 |

The encoder fills each chunk to its maximum size except for the last.
Readers also accept shorter intermediate chunks.
Decoders reject unsupported header fields and chunk modes, zero or oversized
lengths, unequal stored lengths, and checksum mismatches.

Modeled chunks reset all models and mixer weights. Bits are MSB first. Baseline mixer
inputs, in order, are Order0, Order2 with its default table bits, ByteToBit<Order1>,
and HashMatchModel with its default configuration. The byte predictor runs once
per byte through the adapter. The four-input mixer uses the default learning
rate and selects weights with `mixer_context(bits_seen, match_len())` before
each prediction. There is no bias input. All arithmetic is integer-only.
Each predicted probability is recorded before updating all models with the bit;
rANS encodes these decisions in reverse order. The payload is the single-state
trit-rans stream (little-endian initial state followed by renormalization bytes).
Decoding runs forward for exactly raw length times eight bits and requires valid
rANS termination with no unused bytes. Stored is chosen whenever modeled bytes
would not be smaller.

Mode 2 replaces only the third mixer input with `ByteToBit<TernarySsm>`;
see [FORMAT-TSSM.md](FORMAT-TSSM.md) for the weights and integer predictor.
The adapter, remaining models, mixer and rANS stream are identical to mode 1.
The external weights are not embedded. To decode a mode-2 chunk the reader
requires a 1.2 header with the SSM flag and model ID 1, and weights matching the
full header hash. Missing or mismatched weights are invalid data; the reader
reports the expected hash. Modes 0 and 1 use the same rules as in 1.1.

The baseline writer tries mode 1 and falls back to mode 0. With
weights, it tries modes 1 and 2 and chooses the smallest of the two modeled
payloads and the raw bytes for each chunk. Ties prefer the lower mode number.
A v1.2 archive may therefore mix all three modes. If no chunk selects mode 2
(including empty input), the writer emits the same v1.1 archive as a run
without weights.

### Mode 3: byte LZ77 and four-way static byte rANS

Mode 3 requires a 1.3 header. The fast writer chooses mode 0 whenever the mode-3
payload is not strictly smaller than the raw bytes. A 1.3 reader also accepts
mode 1 with its unchanged baseline rules.

The payload starts with seven big-endian `u32` fields:
`num_sequences`, `literals_len`, `lit_stream_len`, `ll_stream_len`,
`ml_stream_len`, `of_stream_len`, and `extra_bits_len`. The last five
fields are byte lengths of the five streams that follow, in the same order.
The first four streams are byte rANS, decoding to `literals_len` literal bytes
and `num_sequences` bytes each of literal-length, match-length and offset
codes. The last stream holds extra bits.

For each sequence, read the codes and their extra bits in literal-length,
match-length, offset order:

| Field | Direct code (no extra bits) | Extended code and bits |
| --- | --- | --- |
| Literal length `v` | `v` for 0–15 | `12 + b` |
| Match length minus 4, `v` | `v` for 0–31 | `27 + b` |
| Backward offset `v` (at least 1) | — | `b` |

For extended codes, `b = floor(log2(v))` and the next `b` low-order bits
give `v - 2^b`. The bitstream fills bytes from least to most significant bit,
with zero padding only in the unused high bits of the last byte. Emit the
specified literals, then copy the match from the given distance behind the
current output position, allowing newly copied bytes to become match source
bytes. After all sequences, emit remaining literals. The result must match the
raw chunk length exactly; references before the start of the chunk, out-of-range
lengths, unused bytes, and nonzero padding are invalid.

An empty byte rANS stream has no bytes. Otherwise its first byte is a tag:

- `0`: one more byte gives the repeated symbol.
- `1`: exactly the requested number of uncompressed bytes follow.
- `2`: one byte gives the number of table entries minus one. Entries are in
  strictly increasing symbol order. Each contains the symbol byte and the
  frequency minus one: values below 128 occupy one byte; larger values use
  two bytes, with the high byte first and its high bit set. Positive frequencies
  must sum to 4096. Each symbol starts at the sum of preceding frequencies.

After the tag-2 table, four little-endian `u32` initial states precede a shared
renormalization stream. Each state is in `[2^23, 2^31)`. Decode symbol index
`i` from state `i mod 4`: find the symbol whose frequency range contains
`slot = state mod 4096`, then set
`state = freq * floor(state / 4096) + slot - start`. While the state is below
`2^23`, shift it left by eight and OR in the next renormalization byte.
All states must finish at `2^23` with no remaining bytes.

### mode 6: byte lz77 with repeat offsets and 10-bit byte rans

mode 6 requires a 1.6 header with flag 16, model id zero, and a zero weights
hash. modes 0 and 1 are unchanged; modes 2 through 5 are invalid in 1.6.
the writer stores the chunk if the compressed payload is not smaller.

mode 6 uses the mode 3 payload layout, literal-length codes, and extra-bit
packing. match-length codes represent the match length minus 3, rather than
minus 4. the three repeat offsets start at `[1, 4, 8]` in each chunk.
offset codes 0, 1 and 2 select that repeat entry without consuming bits, then
move it to the front, preserving the order of the other entries. for code
`3 + b`, read `b` bits and add `2^b` to get the offset, then prepend it to
the repeat list, dropping the last entry.

the byte rans stream tags, tables, state bounds, and interleaving are the same
as in mode 3, but the total frequency and state divisor are 1024 instead of 4096.

### mode 7: byte lz77 with a blake3 archive trailer

mode 7 requires a 1.7 header with flag 32, model id zero, and a zero weights
hash. its payload is identical to mode 6. modes 0 and 1 are unchanged; modes
2 through 6 are invalid in 1.7. the header selects the blake3 trailer even
when every chunk is stored or the archive is empty.

### Mode 4: fast ternary SSM with adaptive probability map

Mode 4 uses the mode-1 models and mixer, followed by an adaptive probability
map (APM). At active match lengths below 5 before the first bit, count eligible
bytes starting at zero in each chunk; the decision stays fixed through the byte
even if the match breaks mid-byte. Use the SSM and advance its byte adapter
only on eligible bytes whose count is divisible by 4. On all other bytes use
a neutral SSM probability of 2048 without advancing the SSM or its adapter.

For each tuple of the high four bits of the 12-bit mixed and order-1
probabilities and the mode-1 mixer set (using the current per-bit match
length), the APM has 16 binary counters. Counter 8 is the anchor. Let
`a` be its 12-bit prediction and `s` the high four bits of the 12-bit SSM
probability. If `s == 8`, the APM prediction is `a`; otherwise it is
`(7*a + p[s] + 4) / 8` (integer division), where `p[s]` is counter `s`'s
12-bit prediction. Code with the average of the mixed and APM
probabilities, rounded up. Update the anchor on every bit and also
counter `s` when `s != 8`. Counters start at probability 32768 on a 16-bit
scale, with count zero; they use the order-2 counter update rule (limit 30).
The mode-1 models and mixer predict and update on every bit.
The 1.4 writer used a bundled D=32, L=1, expand=1 model and chose the smallest
of modes 0, 1 and 4 for each chunk, preferring the lower mode number on ties.
Mode 4 requires a 1.4 header and matching weights. Modes 2 and 3 are not
valid in a 1.4 archive. Modes 0 and 1 retain their baseline rules.

## Mode 5: four-stream batched SSM

Divide the raw chunk into four contiguous streams. Stream `i` (0–3) has
`floor(raw_len/4) + (i < raw_len mod 4)` bytes. Each starts at byte index
zero with independent model, APM, match, and rANS state, using the mode-4
prediction and update rules and the same bundled checkpoint. Implementations
can schedule the streams together for SIMD without changing their predictions.
Each stream uses a match table of 2^20 end offsets: rotate the suffix hash
left by 20 and mask the low 20 bits. All other match rules are unchanged.

The payload starts with three big-endian u32 lengths (streams 0–2); the
remaining payload after those three streams belongs to stream 3. The four
mode-4 binary-rANS streams are concatenated in order, each including its own
four-byte rANS state. Each must terminate exactly at its own boundary.

Mode 5 requires a 1.5 header with flag 8, model ID 1, and matching weights.
Modes 2–4 are invalid in 1.5; modes 0 and 1 are unchanged and still model a
whole chunk. The writer selects the smallest of modes 0, 1 and 5, preferring
lower modes on ties.

## Trailer (41 bytes)

| Field | Bytes | Value |
| --- | ---: | --- |
| End tag | 1 | `0xFF` |
| Total length | 8 | Sum of the raw chunk lengths |
| digest | 32 | sha-256 in 1.0 through 1.6; unkeyed blake3 in 1.7 |

At a frame boundary, `0xFF` cannot be the first byte of a valid big-endian raw
length, so it unambiguously starts the trailer. Decoders require the trailer,
verify both its length and digest, and reject any bytes after it. An empty
stream contains only the header and trailer (87 bytes). These checks detect
corruption, not adversarial modification.

## Exact baseline prediction (model 0)

These are fixed decoder parameters, not tuning suggestions. There are **no LZ
tokens**, literal/length/distance alphabet, copy instructions, or pretrained
weights. Every raw byte is eight binary decisions. The LZ77 match model only
supplies probabilities reconstructed from already decoded bytes.

`clamp12(x)` clamps to 1..4095. Nonnegative division rounds down unless `ceil`
is specified. Signed right shifts are arithmetic. Use wide signed mixer
intermediates. Explicit wrapping operations are modulo the stated word size.
For bit position k (0..7), prefix contains the known k bits in its low bits;
the byte-tree node is `n=(1<<k)|prefix`. History is initially empty and absent
previous bytes are zero. Each modeled chunk resets all state described here.

### Binary counters and first two inputs

Each binary counter starts `(p,count)=(32768,0)` and predicts `clamp12(p>>4)`.
To update with b, compute `r=floor(131072/(2*count+3))`. For b=1 set
`p += ((65535-p)*r)>>16`; otherwise `p -= (p*r)>>16`.
Then increment count if below the model's limit. Update the counter used for
prediction before advancing history.

* Order0 has 256 counters indexed by n and count limit 60.
* Order2 has 2^22 counters and count limit 30. Let h be the previous two bytes
  interpreted big-endian, initially zero. The index is
  `((((h*0x9E3779B1) mod 2^32)>>18)<<8)|n`.
  Recompute the base after every completed byte. Hash collisions share state.

### Order1 byte predictor and adapter (third input)

There are 256 rows selected by previous byte (initially zero). Each row has
256 counts initially 1 and total initially 256. Before the first bit compute
`f[s]=1+floor(count[s]*65280/total)` for each symbol. Add `65536-sum(f)` to
the largest-count symbol, ties broken by lowest symbol. Cache this distribution
for all eight bits: the byte predictor runs **once per byte**, not per bit.

Set `width=256>>k`, `lo=prefix*width`, `mid=lo+width/2`, `hi=lo+width`.
Let N=sum(f[lo..hi]) and O=sum(f[mid..hi]), using half-open intervals. Predict
`clamp12(floor((O*4096+floor(N/2))/N))`.
After the eighth bit, add 24 to that symbol's count and row total. If total
exceeds 65536, replace every count in that row by ceil(count/2) and recompute
total. Then select the completed byte's row for the next prediction.

### Hash match (fourth input)

Retain all decoded bytes in the chunk and a zero-filled table of 2^22 end
offsets (zero means empty). Track a 40-bit suffix, initially zero, shifted
left eight and masked after appending each completed byte. After at least
five bytes, multiply the suffix by 0x9E3779B97F4A7C15 wrapping at 64 bits,
rotate left 22 bits, and mask the low 22 bits to select a slot. Read its old
offset prev and store the current end offset. If a match is active, increment
its next offset and length. Otherwise, if prev is nonzero and the five bytes
ending at prev equal the five bytes ending at the current end, start a match
with next=prev and length=5. Overlapping matches are allowed.

An active match predicts bit k of history[next]. Its confidence bucket is
floor(log2(length)); all 32 confidences start at 3840. Predict confidence for
a one bit, or 4096-confidence for a zero bit. Without a match predict 2048.
After each observed bit, if active and correct, increase that bucket by
ceil((4096-confidence)/32), capped at 4095. If incorrect, reduce it by
ceil(confidence/32), floored at 2048, and drop the match immediately, even
mid-byte. Then accumulate the observed bit; at the byte boundary append it
to history and perform the table operation above.

### Fixed-point mixer

Transform the four inputs with stretch. There are 32 independent sets of four
16.16 weights, each initially 16384. Before each prediction select set
`4*k+bucket`: bucket is 0 for match length 0, 1 for 1..15, 2 for 16..31,
or 3 for >=32. There is no bias. For transformed inputs x[i], selected weights
w[i], compute
`q=squash(clamp((sum(x[i]*w[i])+32768)>>16,-2047,2047))`.
After coding b, compute `err=b*4096-q`, then independently update
`w[i]=clamp(w[i]+((x[i]*err*6+8192)>>14),-1048576,1048576)`.
Update the mixer first, then Order0, Order2, Order1 adapter, and match model.

Squash is integer interpolation, **not** a floating-point logistic function.
Its 33 knots spaced 128 units apart from -2048 through 2048 are:

```text
1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101,
1546, 2048, 2550, 2995, 3349, 3608, 3786, 3902, 3976, 4023, 4051,
4069, 4080, 4086, 4090, 4093, 4094, 4095
```

Clamp d to -2047..2047, set `i=(d>>7)+16`, `w=d&127`, then
`squash(d)=clamp12((knots[i]*(128-w)+knots[i+1]*w+64)>>7)`.
Stretch(p) is the smallest d in -2047..2047 whose squash reaches p;
p=0 maps to -2047 and values above 4095 are treated as 4095.

## Exact rANS stream

Use one unsigned 32-bit state, total M=4096 and lower bound L=2^23.
There is no internal symbol count: the frame supplies exactly 8*raw_length
decisions. Clamp q to 1..4095. For b=0 set (start,freq)=(0,4096-q);
for b=1 set (start,freq)=(4096-q,q).

Encoding obtains all probabilities by running models forward, then codes bits
in reverse order, state initially L. Before each bit, while
`state>=((L>>12)<<8)*freq`, append the low byte to a temporary list and shift
state right eight. Then set
`state=(floor(state/freq)<<12)+state%freq+start`.
The payload is final state as four **little-endian** bytes followed by the
temporary list in reverse order. There is no padding or extra flush marker.

Decoding requires at least four bytes and an initial state in [2^23,2^31).
For each bit, predict q from decoded history, set `slot=state&4095`, and
choose b=1 iff slot>=4096-q. Set `state=freq*(state>>12)+slot-start`.
While state<L consume the next payload byte and set `state=(state<<8)|byte`;
exhaustion is an error. Update the models with the decoded bit. After exactly
8*raw_length bits, require state=L and no remaining payload bytes.

## Checksums, errors, and implementation correspondence

CRC32C uses reflected Castagnoli polynomial 0x82F63B78, initial register
0xFFFFFFFF and final XOR 0xFFFFFFFF (ASCII `123456789` gives 0xE3069283).
crc fields are big-endian, unlike the rans state. both trailer digests use the
standard 32-byte output in digest order, without reversal. header crc covers
offsets 0..41 inclusive. chunk crc covers raw chunk bytes only. the trailer
digest covers concatenated raw bytes only, with no framing or compressed bytes.

reject bad magic, versions outside major 1/minor 0..7, invalid flags/model/hash,
chunk_log2>22, unknown mode, raw length zero or above the header maximum,
stored length inequality, modeled length zero or >=raw length, invalid rANS
initialization/renormalization/termination, CRC mismatch, total raw length
overflow beyond u64, trailer length/hash mismatch, and trailing bytes.
Modeled payloads of 1..3 bytes pass the length rule but fail initialization.
Short headers, frame fields, payloads, trailers, or missing trailers fail as
truncated input. There is no archive concatenation, index, or other metadata.

The Rust API returns `InvalidData` for structural/checksum/entropy errors,
`UnexpectedEof` for short reads, and propagates underlying I/O errors. Earlier
verified chunks may already have been written before a later failure; use a
temporary output for atomic publication (as the CLI does). The format imposes
no global output-size or decoding-work limit.

Implementation reference: framing and validation in `crates/trit-core/src/lib.rs`;
prediction scheduling/reset in `crates/trit-core/src/modeled.rs`; counters,
predictor, adapter, mixer, and transforms in
`crates/trit-ssm/src/{counter,models,adapter,mixer,fixed}.rs`; match history in
`crates/trit-lz/src/lib.rs`; entropy coding in `crates/trit-rans/src/lib.rs`.

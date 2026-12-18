# trit architecture

## from bytes to an archive

trit splits the input into independent chunks of up to 4 mib. for each
modeled chunk it resets the predictors and walks the original bits from most
to least significant. an adaptive mixer combines four inputs: order 0 and
order 2 bit counters, a byte predictor, and an lz77 style match predictor.
the match predictor supplies a probability, not a copy instruction. the
default byte predictor uses order 1 counts. the byte adapter conditions the
predicted distribution on the prefix already seen to predict the next bit.

the mixer selects its weights by bit position and match length and adapts
after each observed bit. the encoder saves those probabilities in forward
order and codes them in reverse with range asymmetric numeral systems
(rans). the decoder reads the rans stream in forward order, recreating and
updating the same models after every decoded bit.

## the bit exact ternary model

in ssm mode, a ternary state space model replaces only the order 1 byte
predictor. each byte processed by the ssm is embedded and passed through normalized projections,
depthwise convolution, a gated recurrent state update and a residual
connection. a final projection and integer softmax produce the next byte
distribution. the adapter reuses that distribution for all eight bit
predictions until another byte is available. fast ssm mode uses a smaller
network on one in four bytes eligible at byte start. an adaptive probability
map refines the baseline mixer's prediction on every bit. when the network
predicts, its output can select a second counter blended with the map's
always-trained anchor. the baseline models and mixer still run for every bit.

the projection weights have three possible values: zero, one and negative
one. 1.58 bits is the information capacity of a ternary symbol, rounded from
`log2(3)`; this is not a measured weight entropy or the storage size. the
weight file actually packs four weights per byte, or two bits each before
padding and other tensors. the fast bundled model is 24,160 bytes; the
original 77,268-byte model remains available for decoding old archives.

inference uses fixed point integers, explicit shifts, rounding and
saturation. ternary dot products accumulate in signed 32 bit integers, then
rescale with a 64 bit product and a specified rounded shift. the recurrent
state uses 16 fractional bits, and lookup tables supply the activation and
decay values. integer softmax assigns a positive frequency to every byte,
with any remainder going to the lowest index maximum so the total is
exactly 65,536. these rules let different machines reproduce the same
probabilities, which rans needs to decode correctly. the
[weight format](FORMAT-TSSM.md) specifies the arithmetic and links it to
the integer reference.

## fallback and integrity

the default compares the baseline payload with the raw chunk. with weights
available the encoder also tries the ssm payload, even if that trial
ultimately loses. the smallest payload wins, with ties favoring stored bytes
first, baseline second and ssm last. stored chunks can still be larger than
the original after archive framing. the decoder only runs the model selected
by each chunk.

the writer emits format 1.1 unless at least one chunk selects ssm. archives
with full ssm chunks are format 1.2; those with fast ssm chunks are 1.3.
both record the sha256 digest of the exact weights, not the weights
themselves. if none select ssm, the archive is
identical to default compression. chunks have crc32c checksums and the
trailer records the original length and sha256 digest. workers own separate
model state, and chunks are written in input order regardless of thread
count. see the [archive format](FORMAT.md) for framing details.

## what profiling changed

the [predictor profile](crates/trit-ssm/BENCHMARK.md) isolates inference with
generated weights on one xeon core. the best of five trials improved from
44.382 to 169.134 kb/s across two optimization rounds. these are predictor
rates, not end to end compression rates. the instrumented profile still
found the recurrent update, readout and gate to be the largest stage.

the optimized path caches the first layer projections by byte because
those projections depend only on the embedding and fixed weights, not
history. the cache costs 149,504 bytes per default predictor, and expanded
weights and lookup tables trade additional memory for less work. x86
machines with avx2 can use vector kernels; other machines use portable
integer kernels. tests compare the optimized paths with scalar equations.
reusing input loads across eight rows instead of four was tried and dropped:
the recorded gain was about 1.6 percent and did not justify the larger
kernel.

there is no parallelism across bytes within a chunk because predictions
depend on earlier bytes. more threads can help across chunks, at the cost
of separate model state per worker. the
[v1.0 archive measurements](crates/trit-bench/V1-BEST.md) show why the
baseline remains the default: even the parallel fixture paid much more
encoding time for a small reduction in archive size.

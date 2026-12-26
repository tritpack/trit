# Open experiments

These are proposals, with no release dates assigned.

1. Repeat the comparison on Canterbury, Silesia, enwik8, enwik9 and larger
   files. Record SSM chunk counts, compressed bytes and encode/decode RSS.
2. Profile four-stream decoding on ARM64 and x86-64 before changing NEON
   and AVX2 kernels. Check bit equality against the scalar implementation.
3. Test a bounded queue for overlapping I/O and coding. Measure latency,
   memory, throughput and error ordering on slow pipes and large files.
4. Train text, code and structured-data candidates with the training toolkit.
   Hold out entire files for evaluation. Count bundled weights in the size
   tradeoff and retain the ability to decode existing archives.
5. Specify seek indexes and external dictionary identification before
   introducing a new archive version. Define range verification and keep
   a streaming path for pipes.

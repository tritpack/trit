# Open experiments

These are proposals, with no release dates assigned.

1. Repeat the comparison on Canterbury, Silesia, enwik8, enwik9 and larger
   files. Record SSM chunk counts, compressed bytes and encode/decode RSS.
2. Run the new comparison on Linux x86-64 hardware. Profile baseline
   decoding and AVX2 against the scalar implementation.
3. Measure whether overlapping input reads with coding improves on the
   current ordered output pipeline, particularly on slow pipes.
4. Train text, code and structured-data candidates with the training toolkit.
   Hold out entire files for evaluation. Count bundled weights in the size
   tradeoff and retain the ability to decode existing archives.
5. Specify seek indexes and external dictionary identification before
   introducing a new archive version. Define range verification and keep
   a streaming path for pipes.

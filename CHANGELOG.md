# Changelog

## Unreleased

- Accelerated ARM64 checksums and integer prediction, skipped a redundant
  coding pass for uniform byte tables and reduced LZ77 replay overhead.
- Delayed worker startup, overlapped output with coding and allowed
  independent streams to use spare workers without changing the format.
- Added [file-level speed comparisons against Zstd](benchmarks/SPEED.md).

- Added full-stream verification and inspection, per-codec chunk counts,
  JSON output, progress, worker budgeting and a local benchmark command.
- Added nine compression presets, sample-based automatic selection and a
  second LZ77 parse for level 6. The default fast format remains 1.6.
- Reduced baseline memory use with packed probabilities and compact tables.
  Moved archival CRC calculation into the worker pool.
- Sampled three regions before skipping a ternary candidate. Some inputs
  can now select different valid payloads with the same format.
- Added a [benchmark comparison](benchmarks/README.md) and thread scaling script.

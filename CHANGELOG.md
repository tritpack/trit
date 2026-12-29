# Changelog

## Unreleased

- Fast compression now samples large chunks to select a match search.
  This can reduce the size of repetitive records and numeric logs. Sizes
  can also grow on some inputs. The v1.6 compatibility writer is unchanged.
- Accelerated decoding of short, distant matches in v1.6 and v1.7 archives.

- Default archives now use format 1.7 with a BLAKE3 trailer. Use
  `--compat` to write v1.6 for older readers. Formats 1.0–1.6 still decode.
- Overlapped fast encoding with input and output and reused chunk buffers.
  Avoided two redundant copies when a match-free chunk needs raw storage.

- Accelerated ARM64 checksums and integer prediction, skipped a redundant
  coding pass for uniform byte tables and reduced LZ77 replay overhead.
- Delayed worker startup, overlapped output with coding and allowed
  independent streams to use spare workers without changing the format.
- Added [file-level speed comparisons against Zstd](benchmarks/SPEED.md).

- Added full-stream verification and inspection, per-codec chunk counts,
  JSON output, progress, worker budgeting and a local benchmark command.
- Added nine compression presets, sample-based automatic selection and a
  second LZ77 parse for level 6.
- Reduced baseline memory use with packed probabilities and compact tables.
  Moved archival CRC calculation into the worker pool.
- Sampled three regions before skipping a ternary candidate. Some inputs
  can now select different valid payloads with the same format.
- Added a [benchmark comparison](benchmarks/README.md) and thread scaling script.

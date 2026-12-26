# Changelog

## Unreleased

- Added full-stream verification and inspection, per-codec chunk counts,
  JSON output, progress, worker budgeting and a local benchmark command.
- Added nine compression presets, sample-based automatic selection and a
  second LZ77 parse for level 6. The default fast format remains 1.6.
- Reduced baseline memory use with packed probabilities and compact tables.
  Moved archival CRC calculation into the worker pool.
- Sampled three regions before skipping a ternary candidate. Some inputs
  can now select different valid payloads with the same format.
- Added a [benchmark comparison](benchmarks/README.md) and thread scaling script.

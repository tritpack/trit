# v1.0 embedded-model measurements

Linux x86-64 VM, Intel Xeon (family 6, model 94), 8 available cores,
Rust 1.99.1, release profile (LTO). Both modes use 8 threads and the unchanged
4,194,304-byte chunk size. The CLI default remains **one thread**; these are
explicit all-core measurements, not single-thread CLI-default timings.

```sh
scripts/fetch-corpus.sh
cargo run --locked --release -p trit-bench --example v1-best -- \
  ~/.cache/trit-bench/canterbury
```

| File | Mode | Original bytes | Compressed bytes | Ratio | Encode MB/s | Decode MB/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Canterbury total | default | 2810784 | 524046 | 0.1864 | 1.232 | 1.132 |
| generated/multi-chunk-32m | default | 33554432 | 7871220 | 0.2346 | 9.275 | 9.683 |
| Canterbury total | --best | 2810784 | 515916 | 0.1835 | 0.134 | 0.295 |
| generated/multi-chunk-32m | --best | 33554432 | 7870771 | 0.2346 | 0.777 | 1.127 |

One untimed warm-up compress/decompress pair and one timed pair per file and
mode. Every pair is verified byte-exact outside the timers. This is a single
timed observation, not a multi-run median; times are machine-dependent.
Totals sum file sizes and encode/decode durations, not per-file throughput
averages. MB means 1,000,000 original bytes. Ratios include archive framing.
Input generation/loading and embedded-model parsing are outside timers;
per-codec allocations, model setup, threads and archive integrity checks are
inside. The runner uses the embedded model when decoding (like the CLI's
automatic fallback), with the archive's SHA-256 checked by `trit_core`.

The 11 Canterbury files are pinned by `scripts/fetch-corpus.sh` and processed
individually, not concatenated. All fit within one chunk. The generated
32 MiB fixture is the stock trit-bench seeded mix of word text, records and
random bytes, eight full 4 MiB chunks. No corpus data is committed.

`--best` is archival-speed: roughly **0.15 MB/s class per core**, measured here
at 0.134 MB/s encoding Canterbury. Parallelism is per 4 MiB chunk, so it only
scales with threads on files **larger than 4 MiB**. Even the multi-chunk case
is much slower than baseline. It saves 8,130 bytes (1.55% of the baseline
archive total) on Canterbury, but only 449 bytes on this multi-chunk fixture;
the latter difference disappears at four ratio decimals. The encoder tries
stored, baseline and SSM and keeps the smallest chunk payload, with lower
mode numbers winning ties. Decoding only pays SSM costs for winning SSM chunks.

Embedded file: `crates/trit-core/data/continued-best.tssm`, 77,268 bytes,
SHA-256 `2f60ea45ce5d1bfdd33671db045447b526c81f176b4680c0c407c521a5580589`.
The benchmark uses these exact embedded bytes, not `cpu-smoke.tssm`.

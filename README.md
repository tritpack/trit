# trit v1.0

`trit` is a deterministic, lossless file-compression workspace. This
codec combines adaptive predictors, an LZ77 match model, a fixed-point mixer,
and rANS coding. Independent chunks fall back to stored bytes when modeling
does not reduce their size. By default the writer emits v1.1, unchanged from
the baseline codec. The reader accepts v1.0 through v1.2.

```sh
cargo build --locked --release -p trit-cli
target/release/trit -c input.bin input.trit
target/release/trit -d input.trit restored.bin
cmp input.bin restored.bin
# Opt in to archival compression; decoding needs no extra flags.
target/release/trit --best -c input.bin best.trit
target/release/trit -d best.trit restored-best.bin
```

Both commands take file paths and refuse to overwrite existing destinations.
`--threads N` models up to N independent 4 MiB chunks in parallel (0 uses every
core; default 1). Archives are byte-identical for every thread count, and each
thread holds its own model state.
Decoding verifies every chunk and the complete output before publishing the
file. Exit codes are 0 for success, 1 for I/O or format errors, and 2 for
invalid arguments.

`--best` opts into the embedded ternary SSM model; the default remains the
fast baseline, byte-identical to earlier releases. `--best` is archival-speed
(~0.15 MB/s class per core), not an interactive compressor. Parallelism is per
4 MiB chunk: it only scales with threads on files larger than 4 MiB. The CLI
still defaults to one thread; use `--threads 0` for every available core.

Use `--weights byte.tssm` to select a custom model (this implies SSM mode).
`--best` and `--weights` conflict and exit with argument error 2. A v1.2 archive
stores the weights' SHA-256, not the weights themselves. Decoding automatically
offers the embedded model when no `--weights` is supplied, checks the header
hash, and rejects mismatched weights. Custom-model archives still require the
same custom file unless no chunk selected SSM. `--best` is optional on decode.
Each chunk uses the smallest payload among stored, baseline and SSM, preferring the
lower mode number on ties. If no chunk selects SSM, the archive is identical
to a run without weights and needs no weights to decode. See
[the training toolkit](tools/tssm-train).

The committed model is [`continued-best.tssm`](crates/trit-core/data/continued-best.tssm),
77,268 bytes, SHA-256
`2f60ea45ce5d1bfdd33671db045447b526c81f176b4680c0c407c521a5580589`.
Its bytes are embedded in the executable; no runtime download is needed.

See [v1.0 benchmark measurements](crates/trit-bench/V1-BEST.md) for ratios,
encode/decode speeds and the reproducible benchmark command.

Measured on an 8-core Intel Xeon Linux x86-64 VM, 8 threads, default 4 MiB
chunks; MB/s uses original decimal MB. One warm-up and one timed round trip:

| Input | Mode | Compressed/original | Encode MB/s | Decode MB/s |
| --- | --- | ---: | ---: | ---: |
| Canterbury total | default | 0.1864 | 1.232 | 1.132 |
| Canterbury total | `--best` | 0.1835 | 0.134 | 0.295 |
| multi-chunk-32m | default | 0.2346 | 9.275 | 9.683 |
| multi-chunk-32m | `--best` | 0.2346 | 0.777 | 1.127 |

The multi-chunk SSM saving is only 449 bytes (hidden by ratio rounding).
Canterbury saves 8,130 bytes; `--best` does not promise a large gain on every
input. Every Canterbury file fits in one chunk, so eight threads cannot
accelerate an individual file there.

See [the v1 format](FORMAT.md). Run `cargo test --locked --workspace`
for round trips, golden archive hashes, and corruption tests. CI runs the
same suite on Linux x86-64 and macOS ARM64 under the `round-trip` gate.

Licensed under either [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).

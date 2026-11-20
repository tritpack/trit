# trit

`trit` is a deterministic, lossless file-compression workspace. This
codec combines adaptive predictors, an LZ77 match model, a fixed-point mixer,
and rANS coding. Independent chunks fall back to stored bytes when modeling
does not reduce their size. The writer emits v1.1; the reader also accepts v1.0.

```sh
cargo build --locked --release -p trit-cli
target/release/trit -c input.bin input.trit
target/release/trit -d input.trit restored.bin
cmp input.bin restored.bin
```

Both commands take file paths and refuse to overwrite existing destinations.
`--threads N` models up to N independent 4 MiB chunks in parallel (0 uses every
core; default 1). Archives are byte-identical for every thread count, and each
thread holds its own model state.
Decoding verifies every chunk and the complete output before publishing the
file. Exit codes are 0 for success, 1 for I/O or format errors, and 2 for
invalid arguments.

See [the v1 format](FORMAT.md). Run `cargo test --locked --workspace`
for round trips, golden archive hashes, and corruption tests. CI runs the
same suite on Linux x86-64 and macOS ARM64 under the `round-trip` gate.

Licensed under either [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).

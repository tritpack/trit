# trit

`trit` is a deterministic, lossless file-compression workspace. This
milestone implements the stored codec: it frames and checksums files without
reducing their size. The LZ77 matcher, byte predictor, mixer, rANS coder and
benchmark runner are not implemented yet.

```sh
cargo build --locked --release -p trit-cli
target/release/trit -c input.bin input.trit
target/release/trit -d input.trit restored.bin
cmp input.bin restored.bin
```

Both commands take file paths and refuse to overwrite existing destinations.
Decoding verifies every chunk and the complete output before publishing the
file. Exit codes are 0 for success, 1 for I/O or format errors, and 2 for
invalid arguments.

See [the stored v1 format](FORMAT.md). Run `cargo test --locked --workspace`
for round trips, golden archive hashes, and corruption tests. CI runs the
same suite on Linux x86-64 and macOS ARM64 under the `round-trip` gate.

Licensed under either [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).

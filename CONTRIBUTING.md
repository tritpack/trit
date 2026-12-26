# Contributing to Trit

Use the pinned Rust toolchain from `rust-toolchain.toml`. Before opening a PR run

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

The benchmark tests use the system time utility. On Linux install GNU time.
Include a small regression test with behavior changes. For codec work, verify
byte-exact round trips and identical archives across worker counts. Keep legacy
fixtures and explain any changes to golden bytes. Update FORMAT.md for changes
to the wire representation and ARCHITECTURE.md for implementation changes.

For performance changes include the CPU, OS, compiler, flags, files and thread
counts. Include compressed bytes, throughput in both directions and peak RSS.
[The benchmark guide](benchmarks/README.md) provides a reproducible comparison.

# Fuzzing

This is a separate workspace so normal stable workspace builds do not compile
libFuzzer. Install `cargo-fuzz` and a nightly toolchain without changing the
default toolchain:

```sh
cargo install cargo-fuzz --locked
rustup toolchain install nightly --profile minimal
cargo +nightly fuzz run roundtrip -- -max_total_time=180 -max_len=4096
cargo +nightly fuzz run decompress -- -max_total_time=180 -max_len=4096
cargo +nightly fuzz run tssm_load -- -max_total_time=180 -max_len=131072
```

`roundtrip` checks exact recovery, including empty input. `decompress` checks
arbitrary archives without catching panics; valid archives may return `Ok`.
It also wraps arbitrary bytes in a valid header and bounded modeled chunk to
reach the entropy decoder despite the header CRC barrier. Malformed input must
return an error, never panic. Output goes to a sink to avoid unbounded output
allocation. Per-chunk decoder work is bounded by the format's 4 MiB limit, but
the format has no overall output limit: services should impose their own limits.

`tssm_load` parses arbitrary `.tssm` files, then the same bytes with a
recomputed SHA-256 trailer so mutations reach the field checks. Any file it
accepts must re-encode to identical bytes.

Generated corpora, crash artifacts and build products are ignored. If a crash
is found, minimize it with `cargo +nightly fuzz tmin TARGET ARTIFACT` and add a
deterministic regression under `crates/trit-core/tests` before fixing it.

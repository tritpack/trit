# contributing to trit

use the toolchain in `rust-toolchain.toml`. before opening a pr, run

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
```

keep commit subjects and pr titles short and lowercase. say what changed.
keep the exact case of paths, flags and identifiers.

if you fix a bug, add a small test that catches it.

for codec changes, check that extraction gives you the original bytes and that
thread counts don't change the archive. keep the old fixtures.

if a golden file changes, explain why.

update [the format](FORMAT.md) if the bytes on disk change and
[the architecture notes](ARCHITECTURE.md) if the implementation changes.

## measuring speed

include the cpu, os, compiler, flags, files and thread counts. report
compressed bytes, encode and decode speed, and peak memory.

[the benchmark guide](benchmarks/README.md) has the commands. on linux you'll
need gnu time at `/usr/bin/time`.

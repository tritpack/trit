# trit-bench

```sh
scripts/fetch-corpus.sh # default: ~/.cache/trit-bench/canterbury
cargo run --release -p trit-bench -- \
  --corpus-dir ~/.cache/trit-bench/canterbury --runs 5 --md bench.md --csv bench.csv
```

`--threads N` (default: every available core) adds a `trit --threads N` row
set next to sequential `trit`; `--threads 1` omits it.

Without `--corpus-dir`, only generated fixtures run. The directory should contain
only corpus files (loaded in sorted order, non-recursively). Generated fixtures
mirror `tests/fixtures/mod.rs`: empty, one byte, seeded random and zero 1 MiB,
256 KiB periodic bytes, and UTF-8 text. `generated/multi-chunk-32m` adds 32 MiB
of seeded word text, fixed-width records and random bytes, eight full 4 MiB
chunks, so multi-threaded scaling is measurable; every Canterbury file fits in
one chunk. No external codec executables are used.
zstd and xz use their default single-threaded encoders, at levels 3/19 and 6/9.
`zpaq -m5` is the paq-family context-mixing bar: unmodified libzpaq 7.15 (public
domain, vendored in `crates/trit-bench-zpaq`) at its strongest built-in method,
single-threaded, one 16 MiB block per file, with its default per-segment SHA-1.
It skips `generated/multi-chunk-32m`, which only measures trit thread scaling.

Each file/codec gets one warm-up compress/decompress pair and then N timed pairs.
Every pair is verified byte-exact outside the timers. Allocations and codec setup
are included; input loading and report writing are excluded. Even-N medians
average the two middle durations. Totals sum file sizes and per-file median
durations, not throughput averages. MB means 1,000,000 original bytes; ratio is
compressed/original, with N/A for empty inputs. Sizes are deterministic, times
are machine-dependent. Failures exit nonzero. Markdown is always printed.

The fetch script pins the Canterbury archive and each extracted file by SHA-256,
revalidates cached files, and supports Linux `sha256sum` and macOS `shasum`.
Pass a directory as its first argument to override the external cache location.

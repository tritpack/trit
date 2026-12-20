# trit-bench

For the v1.0 embedded archival model, see [measured default/--best results](V1-BEST.md).
The `v1-best` example uses the same Canterbury loader and generated 32 MiB
scaling fixture through `trit_core`, with embedded weights rather than the
stock benchmark's historical CPU-smoke model:

```sh
scripts/fetch-corpus.sh
cargo run --locked --release -p trit-bench --example v1-best -- \
  ~/.cache/trit-bench/canterbury
```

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
`trit SSM (CPU smoke)` runs single-threaded with the committed
[`cpu-smoke.tssm`](data/cpu-smoke.tssm) and also skips that scaling sample.
Compare the per-file rows with baseline trit; their totals cover different
sample sets. This tests the training-to-codec pipeline, not production SSM
compression quality.

The smoke model was trained with the [standalone toolkit](../../tools/tssm-train)
and PyTorch 2.5.1 CPU, on `FORMAT.md` from commit `069c7cc` (not Canterbury):

```sh
git show 069c7cc:FORMAT.md > smoke-corpus.txt
python tools/tssm-train/train.py smoke-corpus.txt --device cpu --d-model 32 \
  --expand 1 --layers 1 --seq-len 128 --batch-size 1 --steps 200 --threads 1 \
  --seed 42 --deterministic --checkpoint smoke.pt
python tools/tssm-train/export.py smoke.pt cpu-smoke.tssm
```

Whole-file SHA-256: `a8ead8327808eb94e5ae9797379b1094c8f65f0710a8a3b91be6b3e46b498ed8`.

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

## single-machine rss suite

```sh
scripts/fetch-corpus.sh
cargo build --locked --release -p trit-cli -p trit-bench
target/release/trit-bench --rss-suite --corpus-dir ~/.cache/trit-bench/canterbury \
  --runs 5 --md rss.md --csv rss.csv
```

on linux, install gnu time, zstd and xz (for example, `apt install time zstd
xz-utils` on debian or ubuntu). macos uses the system time utility. missing zstd
or xz executables are noted and skipped. trit is located beside trit-bench or
on the executable search path; use `--trit-bin path` to override it.

this mode compares trit (default fast mode), trit --baseline, trit --best,
zstd -3, zstd -19, xz -6 and xz -9e. it groups files as text/code, mixed or
binary by name and extension. a supplied corpus directory replaces the small,
seeded generated set. for a single-thread comparison, leave `--threads` at its
rss-suite default of 1; an explicit value applies only to trit (0 uses every core).

every encode and decode runs in a fresh process, and every round trip is verified.
the table sums per-file median wall times, including process startup and file i/o,
but excluding fixture staging and verification. speeds use decimal mb of original
data per second; ratio is compressed bytes divided by original bytes. each rss
column shows the highest child peak observed across files and runs, in mib.
compare the encode and decode rss columns with xz -9e to see trit's memory trade-off.
record hardware, operating system, binary versions and corpus alongside published
results; small files are sensitive to process overhead and system load.

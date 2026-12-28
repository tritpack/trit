# Adaptive match search in Trit v1.7

On 16 MiB of synthetic request logs, the adaptive encoder reduced archive
size by 12.7% and increased compression throughput by 26.4% compared with
`24e9ec3`. On synthetic JSONL job records, it saved 25.7% at a 2.8% cost
in compression throughput. [Match selection](../ARCHITECTURE.md#fast-everyday-mode-v17-default)
depends on the data. The decoder accepts both encodings.

## Archive size in bytes

| Input | Previous Trit | Adaptive Trit | Zstd -3 |
| --- | ---: | ---: | ---: |
| Rust source, 350,568 B | 88,667 | 88,667 | 88,042 |
| Job records, 16 MiB | 486,842 | 361,754 | 389,801 |
| Request logs, 16 MiB | 4,992,775 | 4,360,666 | 4,680,500 |
| Random bytes, 8 MiB | 8,388,799 | 8,388,799 | 8,388,814 |

## Compression / extraction in MB/s

| Input | Previous Trit | Adaptive Trit | Zstd -3 |
| --- | ---: | ---: | ---: |
| Rust source | 62 / 75 | 60 / 73 | 62 / 71 |
| Job records | 1,746 / 1,283 | 1,697 / 1,313 | 1,541 / 1,182 |
| Request logs | 966 / 1,259 | 1,222 / 1,349 | 705 / 1,004 |
| Random bytes | 1,039 / 1,050 | 1,053 / 1,221 | 988 / 1,354 |

The tables use automatic threading for both compressors. Extraction uses
Trit's automatic workers and Zstd's usual decoder. Rates are decimal MB/s
of original input and include process startup and file I/O. See the
[raw measurements](repeat-offsets.csv) for peak memory and single-thread
performance. Zstd compressed both structured samples faster on one thread.

The gain on job records depends on their repeating fields. Other inputs can
grow slightly. A separate size check across all 11 pinned Canterbury files
gave the same total for both Trit versions (678,068 bytes). Treat small
timing differences cautiously, especially for short inputs.

## Reproduce

Run from the candidate checkout with Python 3.9+, Zstd and Rust installed.
The measurements used arm64 macOS, Rust 1.99.1 and Zstd 1.5.7. The input
tree is pinned to the same commit used in earlier benchmarks.

```sh
D=$(mktemp -d)
mkdir "$D/before" "$D/input"
git archive 24e9ec3 | tar -xf - -C "$D/before"
git archive e2b1edb | tar -xf - -C "$D/input"
cargo build --locked --release -p trit-cli --manifest-path "$D/before/Cargo.toml" --target-dir "$D/base"
cargo build --locked --release -p trit-cli --target-dir "$D/candidate"
python3 benchmarks/speed.py --tree "$D/input" --runs 15 --fast-only --compare-sizes \
  --before "$D/base/release/trit" --after "$D/candidate/release/trit"
```

The script takes the median of fifteen trials after warmup and rotates program
order. It verifies every extraction and checks archive repeatability for
each build at each thread count. Omit `--compare-sizes` to require identical
archives across both builds.

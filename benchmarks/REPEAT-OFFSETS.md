# picking a match search for format 1.7

on 16 mib of synthetic request logs, the adaptive encoder reduced archive
size by 12.7% and increased compression throughput by 26.4% compared with
`24e9ec3`. on synthetic jsonl job records, it saved 25.7% at a 2.8% cost
in compression throughput. [match selection](../ARCHITECTURE.md#fast-everyday-mode-v17-default)
depends on the data. the decoder accepts both encodings.

## archive size in bytes

| input | previous trit | adaptive trit | zstd -3 |
| --- | ---: | ---: | ---: |
| rust source, 350,568 b | 88,667 | 88,667 | 88,042 |
| job records, 16 mib | 486,842 | 361,754 | 389,801 |
| request logs, 16 mib | 4,992,775 | 4,360,666 | 4,680,500 |
| random bytes, 8 mib | 8,388,799 | 8,388,799 | 8,388,814 |

## compression / extraction in mb/s

| input | previous trit | adaptive trit | zstd -3 |
| --- | ---: | ---: | ---: |
| rust source | 62 / 75 | 60 / 73 | 62 / 71 |
| job records | 1,746 / 1,283 | 1,697 / 1,313 | 1,541 / 1,182 |
| request logs | 966 / 1,259 | 1,222 / 1,349 | 705 / 1,004 |
| random bytes | 1,039 / 1,050 | 1,053 / 1,221 | 988 / 1,354 |

the tables use automatic threading for both compressors. extraction uses
trit's automatic workers and zstd's usual decoder. rates are decimal mb/s
of original input and include process startup and file i/o. see the
[raw measurements](repeat-offsets.csv) for peak memory and single-thread
performance. zstd compressed both structured samples faster on one thread.

the job records repeat the same fields over and over. real logs vary more.
some files get bigger. both versions compressed the 11 pinned canterbury
files to 678,068 bytes in total. small timing differences on short files
can come from startup alone.

## run it yourself

run from `86d1933` for the original comparison. later builds changed the
search for binary data. you need python 3.9+, zstd and rust.
the measurements used arm64 macos, rust 1.99.1 and zstd 1.5.7. the input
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

the script takes the median of fifteen trials after warmup and rotates program
order. it verifies every extraction and checks archive repeatability for
each build at each thread count. omit `--compare-sizes` to require identical
archives across both builds.

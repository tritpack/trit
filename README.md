# trit

trit is a lossless file compressor with two distinct modes: a fast everyday
default for speed and low memory, and `--best` for tiny-footprint archival
compression backed by a bundled ternary state space model. the model ships
inside the binary and needs no download.

- default (`trit`): byte-level lz77 with repeat offsets and four-way 10-bit byte rans,
  1 mib chunks, all cores by default, 5 MiB peak RSS in the historical single-thread benchmark.
- archival (`trit --best`): four-stream batched ternary ssm with an adaptive
  probability map, 4 mib chunks, one thread by default, 24 kib bundled model,
  under 40 MiB peak RSS in that benchmark.
- legacy bit-level (`trit --baseline`): the v1.1 bit-level mixer and binary
  rans codec without the ssm.

## Quick start from source

```sh
cargo build --locked --release -p trit-cli
./target/release/trit -c input.bin input.trit
./target/release/trit -t input.trit
./target/release/trit -l input.trit
./target/release/trit -d input.trit restored.bin
```

The new commands below are available in this source build. The published
packages may have fewer options.

## install

with homebrew:

```sh
brew install tritpack/tap/trit
```

from source with cargo and rust 1.99.1 or newer:

```sh
cargo install --locked --git https://github.com/tritpack/trit --tag v1.5.0 trit-cli
```

or download the archive for your system from
[github releases](https://github.com/tritpack/trit/releases), compare its
sha256 digest with the companion checksum file, then extract `trit` into a
directory on your path.

## use

```sh
# fast everyday mode (default)
trit -c input.bin input.trit
trit -d input.trit restored.bin
cmp input.bin restored.bin

# tiny-footprint archival mode
trit --best -c input.bin best.trit
trit --best --threads 0 -c large.tar large.tar.trit
trit -d best.trit restored-best.bin

# pipe through stdin and stdout with '-'
tar cf - dir | trit -c - - > dir.tar.trit
trit -d - - < dir.tar.trit | tar xf -

# print size, ratio, and speed to stderr
trit --stats -c input.bin input.trit
trit -v -d input.trit restored.bin
```

file output refuses to overwrite an existing destination and verifies the
decoded bytes before publishing the file. stdout (`-`) refuses to write to a
terminal and can emit partial output if an error occurs mid-stream.

default compression and `-d` use all available cores (`--threads 0`).
`--best`, `--baseline`, and `--weights` default to one thread to keep memory
bounded; pass `--threads n` (or `--threads 0` for all cores) to override.
Trit also uses spare workers for independent streams inside eligible chunks.
Every thread count produces byte-identical archives.

For faster archival compression, try `trit --best --threads 4 -c input.bin input.trit`.
The extra workers use more memory on large files. Use `trit -l input.trit`
to see whether the ternary model won. A baseline chunk still decodes
sequentially within that chunk.

`--weights model.tssm` tries a custom model instead of the one bundled with
`--best`. if any chunk uses the custom model, decoding requires the same
weights file. archives that use the bundled model decode without extra flags.
both `--best` and `--weights` skip the ssm candidate when all 8 KiB samples from the
beginning, middle and end look incompressible, still choosing between baseline and stored. this
does not change decoding or the archive format.

## Choosing a preset

| Option | Codec | Chunk size |
| --- | --- | --- |
| `-1` through `-5` | fast | 64, 128, 256, 512 KiB, 1 MiB (default) |
| `-6` | fast, tries two parses and keeps the smaller payload | 4 MiB |
| `-7`, `-8` | baseline | 1 MiB, 4 MiB |
| `-9` | same as `--best` | 4 MiB |

Sizes can vary in either direction between presets. Choose one preset or
mode. `--auto` tries fast compression on the first 64 KiB, then chooses best
for samples of at least 8 KiB with a ratio strictly between 20% and 95%
when the budget permits. It replays the sample, including on stdin.
This heuristic favors fast mode for very repetitive or noisy data.

```sh
trit --auto --progress --memory-limit 256M -c input.bin auto.trit
trit --json -l auto.trit
trit --benchmark input.bin --json
```

- `-t` and `-l` decode to a sink and validate the full archive before reporting
  success. Listing includes original and archive bytes and the number of
  stored, baseline, fast and ternary chunks. Supply matching custom weights
  when required.
- `--json` writes statistics to stderr during transfers, keeping piped data
  clean. Inspection and benchmarking write JSON to stdout. Benchmarking
  uses a temporary archive, one verified run per codec and one thread by
  default. It emits one JSON object per line.
- `--progress` reports bytes read on stderr and estimates remaining input
  time for regular files. It cannot predict final processing time.
- `--memory-limit 256M` is a soft worker budget in MiB. The estimate per
  worker is 128 MiB for decoding, 192 MiB for archival encoding or benchmarking,
  and 8 MiB plus eight times the chunk size for fast encoding. Values too low
  for one worker fail. Use operating system limits for a hard cap.

## Archive compatibility

This build reads formats 1.0 through 1.7. Default fast compression and
level 6 write format 1.7 with a BLAKE3 trailer. For readers supporting
only up to 1.6, use `trit --compat -c input.bin input.trit`. This writes
the original v1.6 match choices, framing and SHA-256 trailer. It supports
levels 1 through 5. Older readers cannot read v1.7 archives.

Software release numbers and
archive format versions are independent. See [FORMAT.md](FORMAT.md).

## Measurements

[Adaptive match search](benchmarks/REPEAT-OFFSETS.md) compares the current
fast encoder with the original v1.7 build and Zstd -3 on source code,
structured records, request logs and random bytes.

[Fast mode in v1.7](benchmarks/V17.md) compares the integrated build with
v1.6 main, the previous improvements branch and the pipelined v1.7 writer.
It includes round-trip checks, measured throughput and reproduction commands.

[Apple Silicon speed comparison](benchmarks/SPEED.md) compares two v1.6
builds (`e2b1edb` and `7643ede`) with Zstd, with file I/O and startup included.

See [earlier measurements](benchmarks/README.md) for the first round of changes. The tables below cover the earlier v1.6 default.

## measured v1.6 benchmarks

measured on 2026-12-20 from main at `bc1d778` (the v1.6 default-mode merge)
with `trit-bench --rss-suite` on the 11 pinned canterbury files. the machine
was a 4-vcpu intel xeon kvm vm running ubuntu 22.04.5 (linux 6.8.0-1060-aws,
x86_64), with rust 1.99.1 (release lto), zstd 1.4.8, and xz 5.2.5. every codec
ran single-threaded for the canterbury comparison.

| category | codec | original bytes | compressed bytes | ratio | encode mb/s | decode mb/s | encode peak rss mib | decode peak rss mib |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| text/code | trit | 1229584 | 477765 | 0.3886 | 37.32 | 51.64 | 4.75 | 3.50 |
| text/code | trit --baseline | 1229584 | 367997 | 0.2993 | 2.18 | 2.13 | 47.00 | 35.88 |
| text/code | trit --best | 1229584 | 367997 | 0.2993 | 1.09 | 2.09 | 31.75 | 36.00 |
| text/code | zstd -3 | 1229584 | 456450 | 0.3712 | 48.24 | 66.50 | 3.75 | 2.75 |
| text/code | zstd -19 | 1229584 | 397878 | 0.3236 | 3.84 | 65.00 | 11.75 | 2.62 |
| text/code | xz -6 | 1229584 | 391716 | 0.3186 | 2.96 | 33.38 | 21.75 | 2.12 |
| text/code | xz -9e | 1229584 | 391852 | 0.3187 | 2.58 | 35.03 | 41.38 | 2.12 |
| mixed | trit | 1029744 | 128427 | 0.1247 | 120.92 | 143.01 | 4.75 | 4.12 |
| mixed | trit --baseline | 1029744 | 98436 | 0.0956 | 3.25 | 3.08 | 55.75 | 37.00 |
| mixed | trit --best | 1029744 | 69986 | 0.0680 | 1.44 | 2.30 | 38.10 | 25.12 |
| mixed | zstd -3 | 1029744 | 111357 | 0.1081 | 201.96 | 284.64 | 4.12 | 3.12 |
| mixed | zstd -19 | 1029744 | 71763 | 0.0697 | 3.28 | 231.40 | 20.25 | 3.12 |
| mixed | xz -6 | 1029744 | 49116 | 0.0477 | 3.39 | 125.67 | 27.25 | 2.75 |
| mixed | xz -9e | 1029744 | 51868 | 0.0504 | 1.34 | 114.87 | 33.62 | 2.75 |
| binary | trit | 551456 | 71876 | 0.1303 | 68.12 | 84.86 | 4.00 | 3.25 |
| binary | trit --baseline | 551456 | 57613 | 0.1045 | 2.77 | 2.76 | 47.38 | 35.88 |
| binary | trit --best | 551456 | 57613 | 0.1045 | 1.33 | 2.72 | 32.27 | 36.00 |
| binary | zstd -3 | 551456 | 67884 | 0.1231 | 93.42 | 114.15 | 3.62 | 2.62 |
| binary | zstd -19 | 551456 | 54761 | 0.0993 | 2.45 | 101.88 | 11.50 | 2.62 |
| binary | xz -6 | 551456 | 51444 | 0.0933 | 4.52 | 65.70 | 22.50 | 2.25 |
| binary | xz -9e | 551456 | 49360 | 0.0895 | 1.85 | 69.68 | 44.25 | 2.25 |
| overall | trit | 2810784 | 678068 | 0.2412 | 56.72 | 74.94 | 4.75 | 4.12 |
| overall | trit --baseline | 2810784 | 524046 | 0.1864 | 2.60 | 2.53 | 55.75 | 37.00 |
| overall | trit --best | 2810784 | 495596 | 0.1763 | 1.25 | 2.27 | 38.10 | 36.00 |
| overall | zstd -3 | 2810784 | 635691 | 0.2262 | 77.03 | 104.34 | 4.12 | 3.12 |
| overall | zstd -19 | 2810784 | 524402 | 0.1866 | 3.27 | 97.66 | 20.25 | 3.12 |
| overall | xz -6 | 2810784 | 492276 | 0.1751 | 3.34 | 52.62 | 27.25 | 2.75 |
| overall | xz -9e | 2810784 | 493080 | 0.1754 | 1.82 | 54.07 | 44.25 | 2.75 |

each file and codec ran 5 isolated child-process round trips verified byte-exact.
timings sum the per-file medians across each category, ratios are compressed
bytes divided by original bytes (including archive framing), throughput uses
decimal mb of original input, and peak rss is the maximum observed via
`/usr/bin/time`. default `trit` encodes at 56.72 mb/s and decodes at 74.94 mb/s
with 4.75 mib peak encode rss. on the mixed category (`kennedy.xls`), it
encodes at 120.92 vs 201.96 mb/s and decodes at 143.01 vs 284.64 mb/s, with
128,427 vs 111,357 compressed bytes compared with `zstd -3`.
`trit --best` reaches 0.1763 overall (smaller than
`zstd -19` at 0.1866 and beating `xz -9e` on `text/code` at 0.2993 vs 0.3187)
with 38.10 mib peak encode rss.

### 32 mib thread scaling

the same machine ran a separate rss suite on the 33,554,432-byte
`multi-chunk-32m` fixture, a seeded mix of text, records, and random bytes.
these results are not included in the canterbury totals. both passes used
five runs per codec, with one thread in the first pass and four threads for
each trit mode in the second. zstd and xz stayed single-threaded in both passes.

| pass (trit threads) | codec | original bytes | compressed bytes | ratio | encode mb/s | decode mb/s | encode peak rss mib | decode peak rss mib |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (5 runs) | trit | 33554432 | 10941008 | 0.3261 | 163.24 | 221.21 | 5.38 | 4.75 |
| 1 (5 runs) | trit --baseline | 33554432 | 7871220 | 0.2346 | 3.32 | 2.76 | 108.88 | 44.00 |
| 1 (5 runs) | trit --best | 33554432 | 7666548 | 0.2285 | 1.43 | 2.24 | 107.28 | 29.69 |
| 1 (5 runs) | zstd -3 | 33554432 | 9577298 | 0.2854 | 320.10 | 710.37 | 5.50 | 4.38 |
| 1 (5 runs) | zstd -19 | 33554432 | 7541212 | 0.2247 | 2.05 | 640.64 | 91.50 | 10.38 |
| 1 (5 runs) | xz -6 | 33554432 | 7272964 | 0.2168 | 2.03 | 77.86 | 95.00 | 9.75 |
| 1 (5 runs) | xz -9e | 33554432 | 7248360 | 0.2160 | 1.60 | 76.22 | 354.50 | 33.75 |
| 4 (5 runs) | trit | 33554432 | 10941008 | 0.3261 | 221.05 | 251.20 | 12.50 | 11.00 |
| 4 (5 runs) | trit --baseline | 33554432 | 7871220 | 0.2346 | 9.43 | 9.77 | 426.26 | 167.50 |
| 4 (5 runs) | trit --best | 33554432 | 7666548 | 0.2285 | 4.96 | 6.65 | 416.17 | 110.50 |
| 4 (5 runs) | zstd -3 | 33554432 | 9577298 | 0.2854 | 333.89 | 705.86 | 5.50 | 4.38 |
| 4 (5 runs) | zstd -19 | 33554432 | 7541212 | 0.2247 | 1.92 | 607.53 | 91.50 | 10.38 |
| 4 (5 runs) | xz -6 | 33554432 | 7272964 | 0.2168 | 1.97 | 80.86 | 95.00 | 9.75 |
| 4 (5 runs) | xz -9e | 33554432 | 7248360 | 0.2160 | 1.42 | 75.79 | 354.50 | 33.75 |

to reproduce:

```sh
scripts/fetch-corpus.sh
cargo build --locked --release -p trit-cli -p trit-bench
./target/release/trit-bench --rss-suite \
  --trit-bin ./target/release/trit \
  --corpus-dir ~/.cache/trit-bench/canterbury --runs 5 --threads 1
```

for the scaling runs, write
`trit_bench::multi_chunk(trit_bench::MULTI_CHUNK_LEN)` from the
[fixture generator](crates/trit-bench/src/lib.rs) as `multi-chunk-32m` in a
directory by itself and pass that directory as `--corpus-dir`. use
`--runs 5 --threads 1` and then `--runs 5 --threads 4`. the rss suite
labels the staged fixture as binary because the filename has no extension.

## read more

- [architecture and profiling](ARCHITECTURE.md)
- [archive format](FORMAT.md)
- [model weight format](FORMAT-TSSM.md)
- [training toolkit](tools/tssm-train)

run `cargo test --locked --workspace` to check round trips, golden archives,
and corruption handling.

licensed under either [mit](LICENSE-MIT) or [apache 2.0](LICENSE-APACHE).

- [Contributing](CONTRIBUTING.md)
- [Reporting security issues](SECURITY.md)
- [Changes](CHANGELOG.md)
- [Roadmap](ROADMAP.md)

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

## Quick start for this branch

```sh
cargo build --locked --release -p trit-cli
./target/release/trit -c input.bin input.trit
./target/release/trit -t input.trit
./target/release/trit -l input.trit
./target/release/trit -d input.trit restored.bin
```

The new commands below are available in the branch build. The published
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

This build reads formats 1.0 through 1.6. The default writer emits 1.6.
Older readers may reject newer formats. Software release numbers and
archive format versions are independent. See [FORMAT.md](FORMAT.md).

## Measurements

[Apple Silicon speed comparison](benchmarks/SPEED.md) covers the current
build, the previous branch build and Zstd, with file I/O and startup included.

See [earlier measurements](benchmarks/README.md) for the first round of changes. The historical table below describes the tagged release.

## measured v1.5.0 benchmarks

measured with `trit-bench --rss-suite` on the 11 pinned canterbury files
(2,810,784 bytes total) on a 4 core intel xeon linux vm with rust 1.99.1
(release lto), zstd 1.4.8, and xz 5.2.5. every codec ran single-threaded for
a like-for-like single-machine comparison.

| category | codec | original bytes | compressed bytes | ratio | encode mb/s | decode mb/s | encode peak rss mib | decode peak rss mib |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| text/code | trit | 1229584 | 480021 | 0.3904 | 37.05 | 49.36 | 4.75 | 3.62 |
| text/code | trit --baseline | 1229584 | 367997 | 0.2993 | 2.17 | 2.10 | 47.00 | 36.00 |
| text/code | trit --best | 1229584 | 367997 | 0.2993 | 1.12 | 1.97 | 31.75 | 35.88 |
| text/code | zstd -3 | 1229584 | 456450 | 0.3712 | 45.17 | 62.18 | 3.75 | 2.75 |
| text/code | zstd -19 | 1229584 | 397878 | 0.3236 | 3.73 | 60.95 | 11.75 | 2.62 |
| text/code | xz -6 | 1229584 | 391716 | 0.3186 | 2.61 | 29.66 | 21.75 | 2.12 |
| text/code | xz -9e | 1229584 | 391852 | 0.3187 | 2.59 | 33.96 | 41.38 | 2.12 |
| mixed | trit | 1029744 | 236628 | 0.2298 | 119.13 | 135.58 | 5.00 | 4.25 |
| mixed | trit --baseline | 1029744 | 98436 | 0.0956 | 3.01 | 2.88 | 55.75 | 36.88 |
| mixed | trit --best | 1029744 | 69986 | 0.0680 | 1.39 | 2.28 | 38.09 | 25.12 |
| mixed | zstd -3 | 1029744 | 111357 | 0.1081 | 178.66 | 254.54 | 4.12 | 3.12 |
| mixed | zstd -19 | 1029744 | 71763 | 0.0697 | 2.90 | 212.14 | 20.25 | 3.12 |
| mixed | xz -6 | 1029744 | 49116 | 0.0477 | 2.87 | 104.45 | 27.25 | 2.75 |
| mixed | xz -9e | 1029744 | 51868 | 0.0504 | 1.25 | 105.12 | 33.62 | 2.75 |
| binary | trit | 551456 | 76768 | 0.1392 | 68.62 | 83.02 | 4.25 | 3.38 |
| binary | trit --baseline | 551456 | 57613 | 0.1045 | 2.81 | 2.75 | 47.38 | 35.88 |
| binary | trit --best | 551456 | 57613 | 0.1045 | 1.43 | 2.61 | 32.27 | 36.00 |
| binary | zstd -3 | 551456 | 67884 | 0.1231 | 88.27 | 109.89 | 3.62 | 2.62 |
| binary | zstd -19 | 551456 | 54761 | 0.0993 | 2.25 | 87.68 | 11.50 | 2.62 |
| binary | xz -6 | 551456 | 51444 | 0.0933 | 4.01 | 69.31 | 22.50 | 2.25 |
| binary | xz -9e | 551456 | 49360 | 0.0895 | 1.74 | 59.96 | 44.25 | 2.25 |
| overall | trit | 2810784 | 793417 | 0.2823 | 56.36 | 71.79 | 5.00 | 4.25 |
| overall | trit --baseline | 2810784 | 524046 | 0.1864 | 2.54 | 2.46 | 55.75 | 36.88 |
| overall | trit --best | 2810784 | 495596 | 0.1763 | 1.26 | 2.18 | 38.09 | 36.00 |
| overall | zstd -3 | 2810784 | 635691 | 0.2262 | 71.65 | 97.47 | 4.12 | 3.12 |
| overall | zstd -19 | 2810784 | 524402 | 0.1866 | 3.02 | 89.75 | 20.25 | 3.12 |
| overall | xz -6 | 2810784 | 492276 | 0.1751 | 2.91 | 47.42 | 27.25 | 2.75 |
| overall | xz -9e | 2810784 | 493080 | 0.1754 | 1.74 | 50.92 | 44.25 | 2.75 |

each file and codec ran 5 isolated child-process round trips verified byte-exact.
timings sum the per-file medians across each category, ratios are compressed
bytes divided by original bytes (including archive framing), throughput uses
decimal mb of original input, and peak rss is the maximum observed via
`/usr/bin/time`. default `trit` encodes at 56.36 mb/s and decodes at 71.79 mb/s
in 5.00 mib peak rss. `trit --best` reaches 0.1763 overall (smaller than
`zstd -19` at 0.1866 and beating `xz -9e` on `text/code` at 0.2993 vs 0.3187)
with 38.09 mib peak encode rss.

to reproduce:

```sh
scripts/fetch-corpus.sh
cargo build --locked --release -p trit-cli -p trit-bench
./target/release/trit-bench --rss-suite \
  --trit-bin ./target/release/trit \
  --corpus-dir ~/.cache/trit-bench/canterbury
```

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

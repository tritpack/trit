# trit

trit is a lossless file compressor. run `trit -c` to compress a file and
`trit -d` to get it back. the default uses lz77 and rans. `--best` also
tries a small ternary model that ships with the binary.

```sh
trit -c input.bin input.trit
trit -d input.trit restored.bin
cmp input.bin restored.bin
```

**sending a file to someone on v1.5.0?** use
`trit --baseline -c input.bin shared.trit`. the new default writes format
1.7 and `--compat` writes 1.6. v1.5.0 can't read either one.
[more on compatibility](#archive-compatibility)

## install

with homebrew

```sh
brew install tritpack/tap/trit
```

or grab the [latest release](https://github.com/tritpack/trit/releases/latest)
for your system. check the sha256 digest against the matching checksum file
and put `trit` somewhere on your path.

to build this checkout, use cargo and rust 1.99.1 or newer

```sh
cargo build --locked --release -p trit-cli
./target/release/trit --version
```

to install straight from main

```sh
cargo install --locked --git https://github.com/tritpack/trit trit-cli
```

the examples below use v1.6.0. if your package is still on v1.5.0, some
of the flags won't be there yet.

## use

```sh
# check the whole archive without writing a file
trit -t input.trit

# check it and show sizes and chunk counts
trit -l input.trit

# try the archival model
trit --best -c input.bin best.trit
trit -d best.trit restored-best.bin

# compress a directory through tar
tar cf - dir | trit -c - - > dir.tar.trit
trit -d - - < dir.tar.trit | tar xf -

# print sizes, ratio and speed to stderr
trit --stats -c input.bin stats.trit
```

trit won't overwrite a file. when you extract to a path, trit checks the
archive before putting the file in place. with `-` for stdout, a pipe can
get some data before a later check fails. trit won't write binary data
straight to a terminal.

## which mode?

start with the default. if the file is worth spending more time on, try
`--best` and compare the sizes. a higher level can give you a bigger file.

| option | what it does | chunk size |
| --- | --- | --- |
| `-1` to `-5` | fast, with `-5` as the default | 64, 128, 256, 512 kib or 1 mib |
| `-6` | tries two lz77 parses and keeps the smaller one | 4 mib |
| `-7` and `-8` | bit-level baseline, same codec as `--baseline` | 1 or 4 mib |
| `-9` | same as `--best` | 4 mib |

`--auto` tries fast mode on the first 64 kib. it picks `--best` if the
sample is at least 8 kib, the compressed size is strictly between 20% and
95% of the original and the memory budget allows it. otherwise it sticks
with fast mode. this works on stdin too.

```sh
trit --auto --progress --memory-limit 256M -c input.bin auto.trit
trit --json -l auto.trit
trit --benchmark input.bin --json
```

`--benchmark` runs fast, baseline and best once each. it uses a temporary
archive, checks each round trip and defaults to one thread. with `--json`
you get one line per mode on stdout. inspection also uses stdout. during
compression and extraction, stats go to stderr so they stay out of the file.

`--progress` reports bytes read. for a regular file it estimates how long
it'll take to read the rest. the encoder may still have work left after that.

## threads and memory

fast mode and extraction use all available cores by default. `--best`,
`--baseline` and `--weights` start with one thread. try `--threads 4` for
four workers or `--threads 0` for all cores. changing the thread count
doesn't change the archive bytes.

`--memory-limit 256M` gives the worker pool a 256 mib budget. trit allows
128 mib per worker for extraction, 192 mib for archival compression or
benchmarking, and 8 mib plus eight times the chunk size for fast compression.
if one worker won't fit, trit stops. use an os limit if you need a hard cap.

## the model

`--best` tries a four-stream ternary state space model. the weights take up
24 kib and come with trit. the model doesn't always win. run `trit -l best.trit`
to see how many chunks used it.

`--weights model.tssm` tries your own weights. keep that file around. if
any chunk uses it, you'll need the same file to extract or check the archive.

both modes sample 8 kib at the start, middle and end of a chunk. if all
three look incompressible, trit skips the model and picks between the
baseline and storing the bytes as they are.

## archive compatibility

trit v1.6.0 reads archive formats 1.0 through 1.7. the version of the
program and the version in the file are separate.

| who needs to open it | how to compress it | archive format |
| --- | --- | --- |
| trit v1.6.0 | `trit -c input.bin input.trit` | 1.7 |
| a reader that supports format 1.6 but not 1.7 | `trit --compat -c input.bin input.trit` | 1.6 |
| trit v1.5.0 | `trit --baseline -c input.bin input.trit` | 1.1 |

`--compat` works with fast levels 1 through 5. it keeps the old match
search and sha-256 trailer. the default and `-6` use blake3.
see the [archive format](FORMAT.md) for the details.

## benchmarks

- [run the comparison](benchmarks/CORPUS.md) on silesia, enwik8, logs, github events and rust source.
- [match search](benchmarks/REPEAT-OFFSETS.md) shows where checking a third distance helps.
- [format 1.7](benchmarks/V17.md) covers the switch to blake3 and the changes to threading.
- [apple silicon](benchmarks/SPEED.md) compares two earlier builds with zstd.
- [earlier measurements](benchmarks/README.md) include memory use and thread scaling.

the tables below are from an older build that wrote format 1.6.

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

to run it yourself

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
- [contributing](CONTRIBUTING.md)
- [reporting security issues](SECURITY.md)
- [changes](CHANGELOG.md)
- [roadmap](ROADMAP.md)

licensed under either [mit](LICENSE-MIT) or [apache 2.0](LICENSE-APACHE).

# trit

trit is a lossless file compressor that pairs a faster default codec with an
optional ternary state space model. use the default for speed, or try
`--best` when saving a few more bytes is worth a longer wait. the model ships
with the binary and needs no download.

## measured v1.0 benchmarks

| input | mode | original bytes | archive bytes | ratio | encode mb/s | decode mb/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| canterbury total | default | 2,810,784 | 524,046 | 0.1864 | 1.232 | 1.132 |
| canterbury total | `--best` | 2,810,784 | 515,916 | 0.1835 | 0.134 | 0.295 |
| generated 32 mib fixture | default | 33,554,432 | 7,871,220 | 0.2346 | 9.275 | 9.683 |
| generated 32 mib fixture | `--best` | 33,554,432 | 7,870,771 | 0.2346 | 0.777 | 1.127 |

measured on an 8 core intel xeon linux vm with 8 threads and 4 mib chunks.
each file and mode had one warmup and one timed round trip. ratios are
archive bytes divided by original bytes, and throughput uses decimal mb of
original input. each canterbury file fits in one chunk, so threads do not
speed up an individual file there. `--best` saved 8,130 bytes on canterbury
and 449 bytes on the generated fixture. see the
[benchmark method and reproduction command](crates/trit-bench/V1-BEST.md).

## install

with homebrew:

```sh
brew install tritpack/tap/trit
```

from source with cargo and rust 1.99.1 or newer:

```sh
cargo install --locked --git https://github.com/tritpack/trit --tag v1.0.0 trit-cli
```

or download the archive for your system from
[github releases](https://github.com/tritpack/trit/releases), compare its
sha256 digest with the companion checksum file, then extract `trit` into a
directory on your path.

## use

```sh
trit -c input.bin input.trit
trit -d input.trit restored.bin
cmp input.bin restored.bin

trit --best --threads 0 -c input.bin best.trit
trit -d best.trit restored-best.bin
```

trit refuses to overwrite the destination and verifies the decoded bytes
before publishing the output. it defaults to one thread. `--threads 0` uses
all available cores, with parallel work split across independent chunks and
identical archives at every thread count.

`--weights model.tssm` tries a custom model instead of the one bundled with
`--best`. if any chunk uses the custom model, decoding requires the same
weights file. archives that use the bundled model decode without extra flags.
both modes skip the ssm candidate if the first 8 kib of a chunk looks
incompressible, and still choose between baseline and stored. this does not
change decoding or the archive format.

## read more

- [architecture and profiling](ARCHITECTURE.md)
- [archive format](FORMAT.md)
- [model weight format](FORMAT-TSSM.md)
- [training toolkit](tools/tssm-train)

run `cargo test --locked --workspace` to check round trips, golden archives,
and corruption handling.

licensed under either [mit](LICENSE-MIT) or [apache 2.0](LICENSE-APACHE).

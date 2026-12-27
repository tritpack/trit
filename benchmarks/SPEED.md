# Apple Silicon speed comparison

The v1.6 default in `7643ede` more than doubled throughput in both directions on
16 MiB of generated logs and JSONL. It also kept every compared Trit archive
byte-identical to the previous branch build. Results are specific to these
files and this machine. Small margins can change with machine load.

## Everyday compression

All rates are decimal MB/s of original input. Each cell gives encode / decode.
Automatic worker selection was enabled for compression. Trit used automatic
workers for extraction and Zstd used its regular decoder.

| Input | Previous Trit | Updated Trit | Zstd -3 | Trit bytes | Zstd bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust source, 350,568 B | 76 / 94 | 89 / 118 | 87 / 104 | 88,667 | 88,042 |
| Job records, 16 MiB | 461 / 410 | 1,246 / 1,032 | 1,795 / 1,335 | 486,842 | 389,801 |
| Request logs, 16 MiB | 350 / 399 | 724 / 938 | 701 / 1,019 | 4,992,775 | 4,680,500 |
| Random bytes, 8 MiB | 341 / 407 | 754 / 837 | 1,000 / 1,194 | 8,388,799 | 8,388,814 |

Trit edged ahead on request-log encoding in this run. Zstd decoded those
logs faster and saved another 312,275 bytes. Zstd also performed better on
the larger JSONL file. Process startup has a substantial effect on the small
source sample. Use the [full measurements](speed.csv) for single-thread rates
and peak memory, including cases where one thread outperforms automatic sizing.

## Archival compression

Four workers were requested from both encoders. Zstd used its usual decoder.

| Input | Previous best | Updated best | Zstd -19 | Trit bytes | Zstd bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust source, 350,568 B | 1.62 / 3.20 | 5.07 / 3.72 | 6.18 / 95.70 | 70,682 | 71,515 |
| Job records, 256 KiB | 2.51 / 3.42 | 5.50 / 10.90 | 1.42 / 73.49 | 7,629 | 9,867 |

The JSONL sample selected the ternary model. Trit used 22.7% fewer bytes than
Zstd -19 and encoded faster, while Zstd extracted about 6.7 times as fast.
The Rust sample selected the baseline codec, which decodes one bit at a time
within a chunk. Parallel candidate selection speeds up encoding in both cases.

The one-thread default for `--best` still limits memory. On Rust source the
update raised single-thread encoding from 1.62 to 2.19 MB/s and reduced peak
encode RSS from 56.28 to 35.95 MiB. On the JSONL sample peak encode RSS fell
from 47.14 to 33.02 MiB. Try `--best --threads 4` when more memory is available.

## Reproduction

The comparison uses macOS 27.2 arm64, Rust 1.99.1, the release LTO profile,
Zstd 1.5.7 and the previous local commit `e2b1edb`. The two builds share the
same package version. Run from the root of this checkout in the local repository, with
Python 3.9 or newer, Git, Zstd and Rust installed. The script also works on
Linux. The table above measures only Apple Silicon.

```sh
D=$(mktemp -d)
git archive e2b1edb | tar -xf - -C "$D"
cargo build --locked --release -p trit-cli --manifest-path "$D/Cargo.toml" --target-dir "$D/build"
mkdir "$D/updated"
git archive 7643ede | tar -xf - -C "$D/updated"
cargo build --locked --release -p trit-cli --manifest-path "$D/updated/Cargo.toml" --target-dir "$D/new"
python3 benchmarks/speed.py --tree "$D" --before "$D/build/release/trit" \
  --after "$D/new/release/trit" --runs 7 > "$D/speed.csv"
```

The previous repository snapshot supplies the Rust sources. The other
inputs are deterministic synthetic workloads from [speed.py](speed.py).
Each build gets one warmup, followed by seven timed file-to-file round trips
with rotating build order. The script measures elapsed process time including
startup, I/O and checksums, divides the source length by median elapsed time,
and reports maximum per-process RSS via wait4. Every decoded file is compared
against its input. The two Trit archives must match byte for byte within
each workload and worker setting. Neither program is asked to force a disk
flush. These are warm-cache CLI measurements.

A worker count of 0 requests Trit `--threads 0` or Zstd `-T0`. One requests
Trit `--threads 1` or Zstd `--single-thread` for encoding. Mode labels in the
CSV identify the comparison group. The Zstd build column specifies its actual
level. The Canterbury endpoint returned HTTP 503, so this run is independent
of the historical Canterbury results.

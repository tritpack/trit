# apple silicon speed comparison

the format 1.6 writer in `7643ede` more than doubled throughput in both directions on
16 mib of generated logs and jsonl. it also kept every compared trit archive
byte-identical to the previous branch build. results are specific to these
files and this machine. small margins can change with machine load.

## everyday compression

all rates are decimal mb/s of original input. each cell gives encode / decode.
automatic worker selection was enabled for compression. trit used automatic
workers for extraction and zstd used its regular decoder.

| input | previous trit | updated trit | zstd -3 | trit bytes | zstd bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| rust source, 350,568 b | 76 / 94 | 89 / 118 | 87 / 104 | 88,667 | 88,042 |
| job records, 16 mib | 461 / 410 | 1,246 / 1,032 | 1,795 / 1,335 | 486,842 | 389,801 |
| request logs, 16 mib | 350 / 399 | 724 / 938 | 701 / 1,019 | 4,992,775 | 4,680,500 |
| random bytes, 8 mib | 341 / 407 | 754 / 837 | 1,000 / 1,194 | 8,388,799 | 8,388,814 |

trit compressed the request logs a little faster here. zstd decoded those
logs faster and saved another 312,275 bytes. zstd also performed better on
the larger jsonl file. process startup has a substantial effect on the small
source sample. use the [full measurements](speed.csv) for single-thread rates
and peak memory, including cases where one thread outperforms automatic sizing.

## archival compression

four workers were requested from both encoders. zstd used its usual decoder.

| input | previous best | updated best | zstd -19 | trit bytes | zstd bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| rust source, 350,568 b | 1.62 / 3.20 | 5.07 / 3.72 | 6.18 / 95.70 | 70,682 | 71,515 |
| job records, 256 kib | 2.51 / 3.42 | 5.50 / 10.90 | 1.42 / 73.49 | 7,629 | 9,867 |

the jsonl sample selected the ternary model. trit used 22.7% fewer bytes than
zstd -19 and encoded faster, while zstd extracted about 6.7 times as fast.
the rust sample selected the baseline codec, which decodes one bit at a time
within a chunk. parallel candidate selection speeds up encoding in both cases.

the one-thread default for `--best` still limits memory. on rust source the
update raised single-thread encoding from 1.62 to 2.19 mb/s and reduced peak
encode rss from 56.28 to 35.95 mib. on the jsonl sample peak encode rss fell
from 47.14 to 33.02 mib. try `--best --threads 4` when more memory is available.

## run it yourself

the comparison uses macos 27.2 arm64, rust 1.99.1, the release lto profile,
zstd 1.5.7 and commit `e2b1edb`. both builds report the
same version. run these commands from the repo root with
python 3.9 or newer, git, zstd and rust installed. the script also works on
linux. the table above measures only apple silicon.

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

the previous repository snapshot supplies the rust sources. the other
inputs are deterministic synthetic workloads from [speed.py](speed.py).
each build gets one warmup, followed by seven timed file-to-file round trips
with rotating build order. the script measures elapsed process time including
startup, i/o and checksums, divides the source length by median elapsed time,
and reports maximum per-process rss via wait4. every decoded file is compared
against its input. the two trit archives must match byte for byte within
each workload and worker setting. neither program is asked to force a disk
flush. these are warm-cache cli measurements.

a worker count of 0 requests trit `--threads 0` or zstd `-T0`. one requests
trit `--threads 1` or zstd `--single-thread` for encoding. mode labels in the
csv identify the comparison group. the zstd build column specifies its actual
level. the canterbury endpoint returned http 503, so this run is independent
of the historical canterbury results.

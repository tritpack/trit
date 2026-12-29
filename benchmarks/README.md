# local comparison

use the [public corpus comparison](CORPUS.md) for paired cli benchmarks on real logs, jsonl, source code, silesia and enwik8.

see [fast mode in v1.7](V17.md) and [the v1.6 speed comparison](SPEED.md).

the numbers below compare `bc1d778` and `e2b1edb` on arm64 macos 27.2. both
used rust 1.99.1 and the locked release profile.

the canterbury numbers in the main readme come from a separate run.

## baseline codec on a 256 kib jsonl prefix

| metric | original | updated |
| --- | ---: | ---: |
| archive bytes | 7,976 | 7,976 |
| encode mb/s | 4.15 | 5.88 |
| decode mb/s | 3.16 | 4.18 |
| peak encode mib | 43.05 | 26.64 |
| peak decode mib | 35.19 | 19.80 |

```mermaid
xychart-beta
    title "baseline peak rss on 256 kib jsonl (lower is better)"
    x-axis ["encode before", "encode after", "decode before", "decode after"]
    y-axis "mib" 0 --> 48
    bar [43.05, 26.64, 35.19, 19.80]
```

[all modes](comparison.csv) include a small markdown document where process
startup matters.

on jsonl, best mode saved 347 bytes over baseline but took over twice as long
to encode.

[thread scaling](scaling.csv) uses the first 16 mib of the same repetitive
records. fast compression plateaued near four workers.

four-thread decoding dropped from 435.82 to 387.78 mb/s in this run.

results varied across runs, so these numbers do not establish a general
fast-mode speedup. test a representative corpus before choosing a preset.

## run it yourself

run from the repository root with python 3 and gnu time on linux or the system
time utility on macos.

set `ORIGINAL` to a release binary built from bc1d778.

the script alternates build order, includes process startup and file i/o,
checks decoded bytes, reports median times and takes maximum peak rss.

files are measured individually.

keep enough free space for an archive and one restored copy of the largest
file, plus any archival temporary data.

```sh
cargo build --locked --release -p trit-cli
D=$(mktemp -d)
python3 - "$D" <<'PY'
from pathlib import Path
import sys
d = Path(sys.argv[1])
data = b''.join(b'{"id":%d,"status":"ok","group":%d,"message":"job complete"}\n'
                % (i, i % 37) for i in range(280000))
(d / 'jobs.jsonl').write_bytes(data[:16 << 20])
(d / 'small.jsonl').write_bytes(data[:256 << 10])
PY
python3 scripts/scale.py FORMAT.md "$D/small.jsonl" \
  --binary original "$ORIGINAL" --binary updated target/release/trit \
  --threads 1 --runs 5 --modes fast baseline best
python3 scripts/scale.py "$D/jobs.jsonl" \
  --binary original "$ORIGINAL" --binary updated target/release/trit
```

for longer runs, pass local silesia files, enwik8, enwik9, database exports,
source tarballs or already compressed media as the positional files.

use `--binary local target/release/trit` alone to measure one build.

## single-stream model profile

the separate release microbenchmarks ran with the bundled 64-dimensional
legacy model.

the state update, readout and gate took 2,435 of 4,723 instrumented ns/byte.
peak throughput over five trials was 207,703 bytes/s.

this measures an isolated predictor, distinct from the smaller four-stream
model used by the current best preset.

```sh
TSSM_BENCH_WEIGHTS="$PWD/crates/trit-core/data/continued-best.tssm" \
  cargo test --release --locked -p trit-ssm -- --ignored --nocapture
```

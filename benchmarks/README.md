# Local comparison

Use the [public corpus comparison](CORPUS.md) for paired CLI benchmarks on real logs, JSONL, source code, Silesia and enwik8.

See [fast mode in v1.7](V17.md) and [the v1.6 speed comparison](SPEED.md).

The two builds are commit `bc1d778` and commit `e2b1edb`, compiled with Rust 1.99.1
using the locked release profile on arm64 macOS 27.2. Results cover specific
workloads. These are separate from the published Canterbury measurements.

## Baseline codec on a 256 KiB JSONL prefix

| Metric | Original | Updated |
| --- | ---: | ---: |
| Archive bytes | 7,976 | 7,976 |
| Encode MB/s | 4.15 | 5.88 |
| Decode MB/s | 3.16 | 4.18 |
| Peak encode MiB | 43.05 | 26.64 |
| Peak decode MiB | 35.19 | 19.80 |

```mermaid
xychart-beta
    title "Baseline peak RSS on 256 KiB JSONL (lower is better)"
    x-axis ["Encode before", "Encode after", "Decode before", "Decode after"]
    y-axis "MiB" 0 --> 48
    bar [43.05, 26.64, 35.19, 19.80]
```

[All modes](comparison.csv) include a small Markdown document where process
startup matters. On JSONL, best mode saved 347 bytes over baseline but took
over twice as long to encode. [Thread scaling](scaling.csv) uses the first
16 MiB of the same repetitive records. Fast compression plateaued near four
workers. Four-thread decoding dropped from 435.82 to 387.78 MB/s in this run.
Results varied across runs, so these numbers do not establish a general
fast-mode speedup. Test a representative corpus before choosing a preset.

## Reproduction

Run from the repository root with Python 3 and GNU time on Linux or the system
time utility on macOS. Set ORIGINAL to a release binary built from bc1d778.
The script alternates build order, includes process startup and file I/O,
checks decoded bytes, reports median times and takes maximum peak RSS.
Files are measured individually. Keep enough free space for an archive and
one restored copy of the largest file, plus any archival temporary data.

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

For longer runs, pass local Silesia files, enwik8, enwik9, database exports,
source tarballs or already compressed media as the positional files.
Use `--binary local target/release/trit` alone to measure one build.

## Single-stream model profile

The separate release microbenchmarks ran with the bundled 64-dimensional
legacy model. The state update, readout and gate took 2,435 of 4,723
instrumented ns/byte. Peak throughput over five trials was 207,703 bytes/s.
This measures an isolated predictor, distinct from the smaller four-stream
model used by the current best preset.

```sh
TSSM_BENCH_WEIGHTS="$PWD/crates/trit-core/data/continued-best.tssm" \
  cargo test --release --locked -p trit-ssm -- --ignored --nocapture
```

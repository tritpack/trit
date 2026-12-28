# Public corpus comparison

Run the candidate and a compatible base build on the same host. Start with
a small comparison from the candidate checkout. This requires Python 3.9+,
Git, Rust, curl and Zstd on Linux or macOS. Linux also requires GNU
time at `/usr/bin/time`.

```sh
D=$(mktemp -d)
mkdir "$D/base"
git archive 24e9ec3 | tar -xf - -C "$D/base"
cargo build --locked --release -p trit-cli --manifest-path "$D/base/Cargo.toml" --target-dir "$D/old"
cargo build --locked --release -p trit-cli --target-dir "$D/new"
python3 -B benchmarks/corpus.py --cache "$D/files" --fetch \
  --before "$D/old/release/trit" --after "$D/new/release/trit" \
  --only events logs source --runs 5 > "$D/results.csv"
```

Omit `--only` for all 16 samples. Add `--levels 1 3 6 12 19` for a Zstd
sweep. The default compares Zstd -3 at one, four and automatic threads.
Use `--threads 1 4 0` to specify those settings explicitly or pass
`--levels` without numbers for a Trit-only retest. Use a fresh cache or
omit `--fetch` to require existing, hash-verified files. Every run prints
the platform and tool version on stderr. Record both Trit revisions too.

## Inputs

[The manifest](corpus.json) pins download URLs and SHA-256 hashes. Only
`--fetch` makes network requests. Cache inputs outside the repository.
The full download is about 110 MB. Data stays in the local cache or
temporary files. Benchmark reports contain sizes, input hashes and timings.

- `events` uses the full first hour of 2015 from [GH Archive](https://www.gharchive.org/).
- `logs` joins BGL, HDFS, Hadoop, OpenStack and Spark 2K samples from
  [Loghub](https://github.com/logpai/loghub/tree/dd61d0952749ee7963bde24220d1be5ede023033)
  in filename order, with a newline between samples.
- `source` joins Rust files under the candidate's crate source directories
  in path order. Use a clean checkout and compare the reported input hashes.
- [Silesia](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia) contributes
  12 individual files, including the `osdb` database and `mozilla` binaries.
- [enwik8](https://mattmahoney.net/dc/textdata.html) contributes 100 MB of XML.
  If the original download fails or differs, the runner tries a DeepAI
  mirror with the same required SHA-256. A bad local cache still fails.

## Interpreting results

The runner rotates program order, excludes a warmup from each timing
and reports median elapsed throughput in decimal MB/s, median archive size
(lower median for even counts) and peak process RSS in MiB. On Linux, GNU
time measures RSS during warmup to avoid counting the Python runner's memory.
On macOS, RSS includes warmup and all timed trials. Timing includes
startup and file I/O. It excludes verification. Each output must match the
input hash. Each Trit build must decode the other build's first archive and
emit identical bytes on every repeat and thread setting. Builds may choose
different encodings. Zero means automatic worker selection. Zstd uses its
normal single-thread decoder. Thread columns describe requested settings,
not measured CPU utilization.

Compare rates only within a host and configuration. For combined rates,
divide total input bytes by summed elapsed times. Recheck regressions above
5% in speed or 1% in size with more runs. Small files are sensitive to
process startup. Keep results from runs with different sample hashes apart.

Include `[corpus]` in a pull request title when opening it or pushing a
revision to opt into the Ubuntu comparison. It benchmarks the PR merge
against the base revision. It also compares five Zstd levels with automatic
thread selection on events, logs, source and osdb. It uploads CSVs and commit IDs as the
`corpus-comparison` artifact. No input files are uploaded.

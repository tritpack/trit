# public corpus comparison

this compares your checkout with `24e9ec3` and zstd on the same machine.
start with logs, github events and the rust source. you need python 3.9+,
git, rust, curl and zstd. on linux you also need gnu time at `/usr/bin/time`.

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

omit `--only` for all 16 samples. add `--levels 1 3 6 12 19` for a zstd
sweep. the default compares zstd -3 at one, four and automatic threads.
use `--threads 1 4 0` to specify those settings explicitly or pass
`--levels` without numbers for a trit-only retest. use a fresh cache or
omit `--fetch` to require existing, hash-verified files. every run prints
the platform and tool version on stderr. record both trit revisions too.

## inputs

[the manifest](corpus.json) pins download urls and sha-256 hashes. only
`--fetch` makes network requests. cache inputs outside the repository.
the full download is about 110 mb. data stays in the local cache or
temporary files. benchmark reports contain sizes, input hashes and timings.

- `events` uses the full first hour of 2015 from [gh archive](https://www.gharchive.org/).
- `logs` joins bgl, hdfs, hadoop, openstack and spark 2k samples from
  [loghub](https://github.com/logpai/loghub/tree/dd61d0952749ee7963bde24220d1be5ede023033)
  in filename order, with a newline between samples.
- `source` joins rust files under the candidate's crate source directories
  in path order. use a clean checkout and compare the reported input hashes.
- [silesia](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia) contributes
  12 individual files, including the `osdb` database and `mozilla` binaries.
- [enwik8](https://mattmahoney.net/dc/textdata.html) contributes 100 mb of xml.
  if the original download fails or differs, the runner tries a deepai
  mirror with the same required sha-256. a bad local cache still fails.

## reading the results

the runner rotates program order, excludes a warmup from each timing
and reports median elapsed throughput in decimal mb/s, median archive size
(lower median for even counts) and peak process rss in mib. on linux, gnu
time measures rss during warmup to avoid counting the python runner's memory.
on macos, rss includes warmup and all timed trials. timing includes
startup and file i/o. it excludes verification. each output must match the
input hash. each trit build must decode the other build's first archive and
emit identical bytes on every repeat and thread setting. builds may choose
different encodings. zero means automatic worker selection. zstd uses its
normal single-thread decoder. thread columns describe requested settings,
not measured cpu utilization.

compare rates only within a host and configuration. for combined rates,
divide total input bytes by summed elapsed times. recheck regressions above
5% in speed or 1% in size with more runs. small files are sensitive to
process startup. keep results from runs with different sample hashes apart.

put `[corpus]` in the pr title before opening it or pushing a commit.
github actions then compares the merge with the base commit on ubuntu.
it also runs five zstd levels on events, logs, source and osdb with automatic
thread selection. the `corpus-comparison` artifact contains the csvs and
commit ids. the input files stay on the runner.

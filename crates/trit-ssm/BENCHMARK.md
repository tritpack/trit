# Single-core micro-SSM benchmark

Generate the deterministic untrained default model (D=64, expand=2, L=2)
using NumPy only. Build with the pinned toolchain and normal release profile,
without `target-cpu=native` or additional RUSTFLAGS:

```sh
python3 tools/tssm-train/gen_fixture.py --default "$HOME/default-bench.tssm"
cargo test --release -p trit-ssm --test micro_ssm --no-run
bin=$(find target/release/deps -maxdepth 1 -type f -name 'micro_ssm-*' -executable | head -1)
TSSM_BENCH_WEIGHTS="$HOME/default-bench.tssm" taskset -c 0 "$bin" throughput --ignored --nocapture --test-threads=1
```

The ignored test resets between five trials and reports the best rate. Each
trial processes 100,000 bytes cycling through 0..255, including the full
forward pass and cached prediction access. Model construction (including the
first-layer projection cache) and reset are outside the timed region.
`TSSM_BENCH_BYTES` overrides the trial length. KB/s uses 1000 bytes, not 1024.
For a baseline comparison, apply just the throughput-test harness change to
the baseline revision and use the same weights, compiler, affinity and command.

Software-clock profiling (no hardware performance counters needed):

```sh
sudo sysctl -w kernel.perf_event_paranoid=-1
TSSM_BENCH_WEIGHTS="$HOME/default-bench.tssm" taskset -c 0 perf record -e cpu-clock:u -F 499 -o "$HOME/ssm.perf.data" -- "$bin" throughput --ignored --nocapture --test-threads=1
perf report -i "$HOME/ssm.perf.data" --stdio --no-children --call-graph none
```

AVX2 is runtime-dispatched on x86-64. Other CPUs use portable integer kernels;
`matvec_scalar` remains the packed reference. Property tests compare the fast
and portable matvecs with it, and compare SIMD state updates/readouts with
the i64 scalar equations. All eight architecture configurations are also tested
against an uncached, scalar-matvec forward pass with random weights and inputs.
The crate denies unsafe code except for the isolated, checked AVX2 kernels.

The first-layer cache costs 149,504 bytes per predictor; it is valid because
that layer's normalized embedding and five projections depend only on the
current byte and immutable weights, not on the convolution/recurrent history.
Pre-expanded i16 ternary weights additionally cost two bytes per weight.

## Recorded comparison

On the session's x86-64 Intel Xeon (AVX2), pinned to CPU 0, baseline
`baea3b5` plus only the benchmark harness change versus this implementation:

| Trial | Baseline bytes/s | Optimized bytes/s |
| --- | ---: | ---: |
| 1 | 41,895 | 107,864 |
| 2 | 44,360 | 108,061 |
| 3 | 44,382 | 115,739 |
| 4 | 44,246 | 114,087 |
| 5 | 43,304 | 112,435 |

Best: **44.382 -> 115.739 KB/s**, **2.61x**, not the aspirational 10x.
Both use the same generated default weights and 100,000 bytes per trial.

Software-clock self-time samples before: matvec 55.56%, forward (including
state updates/readouts and softmax) 40.43%, RMSNorm 1.28%, calloc 0.77%.
After: AVX2 matvec 35.11% plus dispatch 0.58%, AVX2 state/readout 35.46%,
remaining forward 25.83%, RMSNorm 2.04%. These are whole-function shares,
not separate measurements of every inlined operation. The before profile
used 20,000 bytes/trial with DWARF call stacks; the after profile used
100,000 bytes/trial without call stacks. Throughput numbers above are
unprofiled. Sampling/profiling is not used to select the winning trial.

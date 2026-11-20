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

## Focused second round

Relative to `b9bed94`, best throughput is **115.739 -> 169.134 KB/s**,
**1.46x** this round (**3.81x** the original baseline). Same model, normal
release profile, CPU 0, 100,000 bytes and five trials:

| Trial | Before bytes/s | After bytes/s |
| --- | ---: | ---: |
| 1 | 107,864 | 169,134 |
| 2 | 108,061 | 154,911 |
| 3 | 115,739 | 147,532 |
| 4 | 114,087 | 133,054 |
| 5 | 112,435 | 167,245 |

The before column is the first-round measurement above, not a new baseline
run. The after run had considerable scheduling/frequency noise despite CPU
affinity; the earlier four-row candidate reached 168,946 bytes/s. Reported
best-of-five values follow the same selection rule, not an average.

### Per-stage timing

The ignored unit test instruments the same forward pass with `Instant` laps:

```sh
TSSM_BENCH_WEIGHTS="$HOME/default-bench.tssm" taskset -c 0 cargo test --release -p trit-ssm --lib stage_profile -- --ignored --nocapture --test-threads=1
```

This processes 100,000 bytes once, excluding construction/reset. Counts below
are per input byte; all layer stages except in_proj sum both layers. Layer 1
in_proj remains cached. Production forward uses a const-disabled clock with
no timer calls. Instrumented totals include lap overhead and must not be used
as uninstrumented throughput reciprocals.

| Stage | Before ns/byte | After ns/byte |
| --- | ---: | ---: |
| Layer-2 in_proj | 1,215 | 787 |
| Conv + SiLU | 1,327 | 439 |
| State recurrence + readout + gate | 3,368 | 2,837 |
| Out projections | 817 | 576 |
| Final norm | 133 | 132 |
| Head matvec | 1,078 | 683 |
| Softmax | 589 | 637 |
| Other (embedding/cache/norm/residual) | 299 | 290 |
| Instrumented total | 8,829 | 6,385 |

### Work-based lower-bound estimates

These are optimistic compute/traffic floors, not measured hardware ceilings.
For intuition, use an assumed 3 GHz core (3 cycles/ns), hot L1 data, roughly
one vector multiply/cycle and two 32-byte loads/cycle. Real instruction
throughput, frequency, cache misses, dependency chains, widening, requantizing,
clamps, reductions and dispatch raise the cost. Bounds are deliberately rough:

| Stage | Work per byte | Optimistic floor at assumed 3 GHz |
| --- | --- | --- |
| Layer-2 in_proj | `(2E+2N+H)*D = 18,688` weights; 1,168 16-wide madds, 292 output requants | About 390 ns for madds alone |
| Conv + SiLU | 256 channels, 1,024 tap products; 128 eight-wide multiplies and 256 LUT lookups | At least about 45 ns of multiplies, plausibly 100–200 ns including loads/gathers/packing |
| State/readout/gate | `2*E*N = 4,096` updates, 4,096 readout products and 256 gates; narrow path has 512 eight-state blocks, each with three i32 and two i64 vector multiplies | About 850 ns of vector multiplies alone; remaining shifts/clamps/reductions are substantial |
| Out projections | `2*D*E = 16,384` weights; 1,024 madds, 128 requants | About 340 ns for madds alone |
| Final norm | 64 squares, reduction, integer sqrt, one reciprocal divide, 128 scaling products | Tens of ns, roughly 40–80 ns once the sqrt/divide chain is included |
| Head matvec | `256*D = 16,384` weights; 1,024 madds, 256 requants | About 340 ns for madds alone |
| Softmax | 256 max/argmax comparisons, 256 exp LUT reads, two reductions, one reciprocal divide, 256 exact corrected scales | LUT load floor about 45 ns; about 100–200 ns for an ideal vector implementation including scales/reductions |

The large conv gap motivated contiguous lag planes/tap planes and an eight-wide
AVX2 conv+SiLU gather. Matvec now reuses each input load across four rows,
accumulates in i32 (`abs(dot) <= 65535*32768`), and requantizes four rows
together in i64. Conv taps add 2,048 bytes and widened SiLU adds 16,384 bytes
per default predictor; history storage size is unchanged (more, smaller Vecs).

The recurrence remains the largest stage. An eight-state bounded i32 path
computes exact Q15 decay by splitting state into signed high bits and unsigned
low 15 bits. It is used only when every `abs(dx) <= 16383`; decay plus `dx*B`
then fits i32 before sat30. The existing i64 SIMD path handles larger inputs,
and scalar recurrence remains the portable/reference path. Readout stays i64.
Gating is now a separate eight-wide gather/multiply pass, eliminating the
per-channel scalar loop when a SIMD head succeeds. Proptests compare all new
kernels to scalar equations, including random LUTs, ring histories, narrow/
wide recurrence branches and boundary rounding/saturation cases.

### Stop point / unsuccessful experiment

Eight-row matvec reuse reached 171,620 bytes/s versus 168,946 for four rows
(about 1.6%); head timing fell only from 676 to 653 ns while in_proj stayed
774 vs 773 ns. That marginal gain did not justify twice the accumulators and
larger kernel, so it was discarded and the four-row version retained. Gains
were flattening; no further speculative state-layout rewrite or SIMD softmax
was attempted in this focused round. Softmax was unchanged and its small
timing regression is reported rather than hidden. Aarch64 execution was not
available locally; all intrinsics remain x86-64/AVX2-gated with scalar fallback.

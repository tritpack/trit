# TSSM training (standalone Python)

Python 3.10+; this directory is not part of the Rust build. From the repo root:

```sh
python3 -m venv .venv
. .venv/bin/activate
# CPU development only (omit this line for a CUDA-enabled torch installation):
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r tools/tssm-train/requirements.txt
pytest -q tools/tssm-train/tests
```

## GPU training

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tritpack/trit/blob/main/tools/tssm-train/train_colab.ipynb)

For a ready-to-run free-T4 recipe, open **[train_colab.ipynb](train_colab.ipynb)**,
select a GPU runtime and run all cells. It trains the default D=64/L=2 model in
**fp32 only** (no bf16), downloads a SHA-256-pinned ~52 MB prose/code/HTML mix,
checks it against quarantined Canterbury standard/large fingerprints, and holds
out 10% for validation. The source manifest is in the notebook and saved to Drive.
Every interval logs all ternary zero ratios, exports `.tssm`, and reports both
float-QAT and exact-integer bpb on the same held-out probe.

Colab defaults are batch size **8**, sequence length **1024**, **11,507** total
steps, and evaluation every **500** steps. This samples about **2 byte-epochs**
over the 47,130,208-byte training split. Windows are sampled randomly with
replacement, not traversed sequentially; `epochs_covered` reports bytes seen /
train bytes, including resumed steps. Batch 16 can be tried under a new run name
if T4 VRAM allows.

Checkpoints and exports live in `MyDrive/trit-tssm/<RUN_NAME>`. Rerun with the same
run name to resume the latest complete step-numbered checkpoint; increase
`TOTAL_STEPS` to continue. Data/config changes require a new run name. The final
`final.tssm` and `final.tssm.sha256` are saved to Drive. No GPU/Drive credentials
or training outputs are stored in the notebook.
The new default run name is `t4-fp32-b8`; to resume an older `t4-fp32-v1` run,
restore that name and its original batch size 1 and other saved settings.

```sh
python tools/tssm-train/train.py 'corpus/**/*.txt' --device cuda \
  --seq-len 1024 --batch-size 8 --steps 10000 --bf16 --checkpoint byte.pt
python tools/tssm-train/train.py 'corpus/**/*.txt' --device cuda \
  --resume byte.pt --checkpoint byte.pt --steps 20000 --bf16
```

Globs are expanded recursively, sorted and deduplicated. Bytes are concatenated
without a text decoder. The last 10% is held out (`--heldout`); each split must
have at least one sequence. Each sampled training sequence starts with virtual
byte zero and zero state. Loss predicts the first byte from that virtual zero.
`--steps` is the total step count, including resumed steps. Checkpoints include
AdamW and torch CPU/CUDA RNG state. Resume with identical corpus/arguments for
reproducibility; `--seed 42 --deterministic` enables deterministic kernels
(for CUDA also set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launching).
bf16 autocast is training-only; evaluation and export are float32/float64.
The default config is D=64, N=16, expand=2, layers=2, head dim=32, conv=4.
For CPU smoke runs use `--d-model 32 --expand 1 --layers 1 --batch-size 1`.
Each eval logs loss and a zero ratio for **every** ternary tensor; absmean scales
are detached, not trainable parameters.

## Export and evaluate

```sh
python tools/tssm-train/export.py byte.pt byte.tssm
python tools/tssm-train/eval.py byte.pt 'heldout/*.txt' --device cuda
python tools/tssm-train/eval.py byte.tssm 'heldout/*.txt'
cargo run -p trit-ssm --example tssm_check -- byte.tssm
```

Export prints SHA-256 of the **whole** file (the `.trit` weights hash); its
internal trailer hashes only the preceding bytes. Default config is exactly
77,268 bytes. Export uses float64 LUT generation and maximal-precision u16
requant scales. Every integer conversion uses round-half-up except the specified
BitNet ternary rounding (torch round, ties-to-even). SiLU indices use floor;
dt indices use round-half-up. Tables fold the unrounded softplus into decay,
then quantize DT and DECAY independently, matching the format specification.

Checkpoint evaluation is labelled **float-QAT**, not exact integer bpb. It
streams 1024-byte blocks carrying conv/recurrent state and resets at each file.
`.tssm` evaluation requires PR B's NumPy-only `int_ref.py` alongside these scripts;
without it a clear error is raised. It consumes `predict()` before `update(byte)`
and calls `reset()` at each file, including the virtual zero forward.

### QAT versus exact arithmetic

The float model matches the architecture, parameter grids, LUT input sampling,
activation Q8 saturation points, and Q16 state saturation. RMSNorm uses the
integer denominator/inverse in its forward pass with a smooth RMS derivative.
The affine recurrence uses a parallel logarithmic-depth scan for 1024-token
training, with a sequential saturating fallback for overflowing states.
It deliberately does **not** round decay-times-state to Q16 at every step:
those intermediate roundings are non-associative and prevent an affine parallel
scan. Consequently QAT is a training surrogate, not the integer reference;
use exact-integer evaluation before judging compression quality. Requant-pair
approximation can also introduce small differences from the absmean scale.

`trit --weights byte.tssm` accepts exported weights. The benchmark includes a
small CPU-trained smoke model, not a production model. CPU tests verify the
exporter against an independent Python parser and the Rust loader; no GPU is
needed.

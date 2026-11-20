"""Standalone byte LM training; no Rust build integration."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import glob
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
from model import Config, Model, load_checkpoint


def files(patterns):
    paths = sorted({p for pattern in patterns for p in glob.glob(pattern, recursive=True)
                    if Path(p).is_file()})
    if not paths:
        raise ValueError("no input files matched")
    return paths


def batch(data, size, length, device, generator=None):
    if len(data) < length:
        raise ValueError("split is shorter than sequence length")
    starts = torch.randint(len(data) - length + 1, (size,), generator=generator)
    targets = torch.stack([data[i:i+length] for i in starts])
    inputs = torch.cat((torch.zeros(size, 1, dtype=torch.long), targets[:, :-1]), 1)
    return inputs.to(device), targets.to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--heldout", type=float, default=.1)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--expand", type=int, default=2)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--checkpoint", default="checkpoint.pt")
    p.add_argument("--resume")
    args = p.parse_args()
    if not 0 < args.heldout < 1 or min(args.seq_len, args.batch_size, args.eval_every, args.eval_batches) < 1:
        p.error("invalid split or batch/eval settings")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(args.deterministic)
    data = torch.tensor(list(b"".join(Path(f).read_bytes() for f in files(args.files))), dtype=torch.long)
    cut = int(len(data) * (1-args.heldout))
    training, validation = data[:cut], data[cut:]
    if min(len(training), len(validation)) < args.seq_len:
        p.error("each split must contain at least --seq-len bytes")
    if args.resume:
        model, ckpt = load_checkpoint(args.resume, args.device)
    else:
        model = Model(Config(d_model=args.d_model, expand=args.expand, layers=args.layers)).to(args.device)
        ckpt = {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
        torch.set_rng_state(ckpt["rng"].cpu())
        if args.device == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in ckpt["cuda_rng"]])
    for step in range(ckpt.get("step", 0)+1, args.steps+1):
        model.train()
        x, y = batch(training, args.batch_size, args.seq_len, args.device)
        optimizer.zero_grad(set_to_none=True)
        context = torch.autocast(args.device, dtype=torch.bfloat16) if args.bf16 else nullcontext()
        with context:
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            model.eval()
            validation_rng = torch.Generator().manual_seed(args.seed + step)
            with torch.no_grad():
                losses = []
                for _ in range(args.eval_batches):
                    x, y = batch(validation, args.batch_size, args.seq_len, args.device, validation_rng)
                    losses.append(F.cross_entropy(model(x).reshape(-1, 256), y.flatten()).item())
            print(f"step={step} train_loss={loss.item():.4f} eval_loss={np.mean(losses):.4f}", flush=True)
            print("zero_ratio=" + json.dumps(model.zero_ratios(), sort_keys=True), flush=True)
            torch.save(dict(config=asdict(model.config), model=model.state_dict(),
                            optimizer=optimizer.state_dict(), step=step, rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if args.device == "cuda" else None), args.checkpoint)


if __name__ == "__main__":
    main()

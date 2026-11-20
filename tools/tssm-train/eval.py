"""Bits/byte from QAT checkpoints or (when installed) the integer reference."""
import argparse
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from model import load_checkpoint
from train import files


def integer_bpb(weights, paths):
    try:
        import int_ref
    except ImportError as exc:
        raise RuntimeError("exact integer evaluation requires PR B's int_ref.py beside eval.py") from exc
    predictor = int_ref.TernarySsm(int_ref.load_tssm(weights))
    bits, count = 0., 0
    for path in paths:
        predictor.reset()
        for byte in Path(path).read_bytes():
            bits -= math.log2(int(predictor.predict()[byte]) / 65536)
            predictor.update(byte)
            count += 1
    if not count:
        raise ValueError("cannot evaluate empty input")
    return bits / count


@torch.no_grad()
def qat_bpb(checkpoint, paths, device="cpu", seq_len=1024):
    model, _ = load_checkpoint(checkpoint, device)
    model.eval()
    total, count = 0., 0
    for path in paths:
        data = Path(path).read_bytes()
        cache = None
        if data:
            inputs = bytes([0]) + data[:-1]
            for start in range(0, len(data), seq_len):
                tokens = torch.tensor([list(inputs[start:start+seq_len])], device=device)
                targets = torch.tensor(list(data[start:start+seq_len]), device=device)
                logits, cache = model(tokens, cache, True)
                total += F.cross_entropy(logits[0], targets, reduction="sum").item()
            count += len(data)
    if not count:
        raise ValueError("cannot evaluate empty input")
    return total / count / math.log(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("files", nargs="+")
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = p.parse_args()
    torch.set_num_threads(1)
    paths = files(args.files)
    integer = args.model.endswith(".tssm")
    try:
        bpb = integer_bpb(args.model, paths) if integer else qat_bpb(args.model, paths, args.device)
    except (ValueError, RuntimeError) as exc:
        p.error(str(exc))
    print(f"{'exact-integer' if integer else 'float-QAT'} bpb={bpb:.6f}")


if __name__ == "__main__":
    main()

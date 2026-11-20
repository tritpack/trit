"""Deterministically generate random, untrained fixtures and golden vectors."""
import argparse
import hashlib
import math
from pathlib import Path
import struct
import numpy as np
from int_ref import load_tssm, distribution_hash


def generate(d=32, expand=1, layers=1):
    rng = np.random.default_rng(20260217)
    e, h = d * expand, d * expand // 32
    tensors = []

    def add(tid, kind, a, scale=0, shift=0):
        a = np.asarray(a)
        shape = a.shape
        if kind == 0:
            codes = np.where(a == -1, 2, a).astype(np.uint8)
            raw = np.sum(codes.reshape(shape[0], -1, 4) << (2 * np.arange(4, dtype=np.uint8)), axis=2).astype(np.uint8).tobytes()
        else:
            raw = a.astype({1: 'i1', 2: '>i2', 3: '>u2'}[kind]).tobytes()
        tensors.append(struct.pack('>HBB', tid, kind, len(shape)) + struct.pack('>' + 'H' * len(shape), *shape) + struct.pack('>HBI', scale, shift, len(raw)) + raw)

    def tern(tid, rows, cols, shift):
        add(tid, 0, rng.integers(-1, 2, (rows, cols)), 1, shift)

    add(1, 1, rng.integers(-96, 97, (256, d)))
    values = [(i - 2048) / 16 for i in range(4096)]
    add(2, 2, [max(-32768, min(32767, math.floor(256 * x / (1 + math.exp(-x)) + 0.5))) for x in values])
    for l in range(layers):
        base = 256 * (l + 1)
        add(base, 2, np.full(d, 4096))
        for k, rows, shift in [(1, e, 2), (2, e, 2), (3, 16, 3), (4, 16, 3), (5, h, 2)]:
            tern(base + k, rows, d, shift)
        taps = rng.integers(-12, 13, (e, 4))
        taps[:, 0] += 48
        add(base + 6, 1, taps)
        add(base + 7, 2, rng.integers(-512, 513, e))
        dt = np.tile(np.arange(1024) * 2 + 512, (h, 1))
        add(base + 8, 3, dt)
        add(base + 9, 3, 32767 - dt * 2)
        add(base + 10, 2, np.full(h, 4096))
        tern(base + 11, d, e, 3)
    add(0xf001, 2, np.full(d, 4096))
    tern(0xf002, 256, d, 2)
    body = struct.pack('>4sBBHHBBBBH', b'TSSM', 1, 1, d, 16, expand, 32, layers, 4, len(tensors)) + b''.join(tensors)
    return body + hashlib.sha256(body).digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--default', type=Path, help='write default-size weights instead')
    args = parser.parse_args()
    if args.default:
        args.default.write_bytes(generate(64, 2, 2))
        return
    root = Path(__file__).resolve().parents[2] / 'crates/trit-ssm/tests/data'
    weights = generate()
    (root / 'tiny.tssm').write_bytes(weights)
    cases = {'empty.bin': b'', 'text.bin': b'The ternary model predicts bytes.\n', 'repeat.bin': b'abba' * 32, 'random.bin': np.random.default_rng(42).integers(0, 256, 128, dtype=np.uint8).tobytes()}
    manifest = []
    for name, data in cases.items():
        (root / name).write_bytes(data)
        manifest.append(f'{name} {distribution_hash(load_tssm(weights), data)}\n')
    (root / 'goldens.txt').write_text(''.join(manifest))


if __name__ == '__main__':
    main()

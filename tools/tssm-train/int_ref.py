"""NumPy-only arch-v1 integer reference. Hashes include reset's prediction.

Distributions are serialized as 256 big-endian uint16 frequencies per step.
"""
import argparse
import hashlib
import math
from pathlib import Path
import struct
from dataclasses import dataclass

import numpy as np


@dataclass
class Model:
    """Parsed architecture and tensors (all arithmetic arrays are int64)."""
    d: int
    n: int
    expand: int
    p: int
    layers: int
    tensors: dict


def load_tssm(path_or_bytes):
    """Load a path or bytes, checking framing, shapes, scales and checksum."""
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    if len(data) < 48 or hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise ValueError('invalid checksum or truncated model')
    pos = 0

    def read(fmt):
        nonlocal pos
        size = struct.calcsize('>' + fmt)
        if pos + size > len(data) - 32:
            raise ValueError('truncated tensor')
        result = struct.unpack_from('>' + fmt, data, pos)
        pos += size
        return result

    magic, version, arch, d, n, expand, p, layers, conv, count = read('4sBBHHBBBBH')
    if (magic, version, arch) != (b'TSSM', 1, 1) or d not in (32, 64) or n != 16 or expand not in (1, 2) or p != 32 or layers not in (1, 2) or conv != 4:
        raise ValueError('unsupported architecture')
    e, h = d * expand, d * expand // p
    layout = [(1, 1, (256, d)), (2, 2, (4096,))]
    for l in range(layers):
        shapes = [(d,), (e, d), (e, d), (n, d), (n, d), (h, d), (e, 4), (e,), (h, 1024), (h, 1024), (h,), (d, e)]
        types = [2, 0, 0, 0, 0, 0, 1, 2, 3, 3, 2, 0]
        layout += [(256 * (l + 1) + k, t, s) for k, (t, s) in enumerate(zip(types, shapes))]
    layout += [(0xf001, 2, (d,)), (0xf002, 0, (256, d))]
    if count != len(layout):
        raise ValueError('tensor count')
    tensors = {}
    for expected_id, expected_type, shape in layout:
        tid, dtype, rank = read('HBB')
        dims = read('H' * rank)
        m, s, length = read('HBI')
        if (tid, dtype, dims) != (expected_id, expected_type, shape) or s > 62 or (dtype != 0 and (m or s)):
            raise ValueError('invalid tensor header')
        expected_length = shape[0] * ((shape[1] + 3) // 4) if dtype == 0 else math.prod(shape) * (1 if dtype == 1 else 2)
        if length != expected_length or pos + length > len(data) - 32:
            raise ValueError('invalid tensor length')
        raw = data[pos:pos + length]
        pos += length
        if dtype == 0:
            packed = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
            codes = ((packed[:, None] >> (2 * np.arange(4))) & 3).reshape(shape[0], -1)
            if np.any(codes == 3) or np.any(codes[:, shape[1]:]):
                raise ValueError('invalid ternary code')
            a = np.array([0, 1, -1])[codes[:, :shape[1]]]
        else:
            a = np.frombuffer(raw, dtype={1: 'i1', 2: '>i2', 3: '>u2'}[dtype]).astype(np.int64).reshape(shape)
        if tid < 0xf000 and tid >= 256 and tid % 256 == 9 and (np.any(a < 1) or np.any(a > 32767)):
            raise ValueError('invalid decay')
        tensors[tid] = (a, m, s)
    if pos != len(data) - 32:
        raise ValueError('trailing bytes')
    return Model(d, n, expand, p, layers, tensors)


def rshr(x, s):
    return x if s == 0 else (x + (1 << (s - 1))) >> s


def sat16(x):
    return np.clip(x, -32768, 32767)


def norm(x, g):
    r = math.isqrt(int(np.sum(x * x)) // len(x) + 1)
    return sat16(rshr(x * ((1 << 24) // r) * g, 28))


class TernarySsm:
    """One forward per byte, caching the next Dist256, like BytePredictor."""
    def __init__(self, model):
        self.model = model
        one = 1 << 64
        ratio = term = one
        for n in range(1, 13):
            term //= 256 * n
            ratio += term if n % 2 == 0 else -term
        value = one
        exp = []
        for _ in range(4097):
            exp.append(max(1, ((value << 16) + (1 << 63)) >> 64))
            value = value * ratio >> 64
        self.exp = np.array(exp, dtype=np.int64)
        self.reset()

    def reset(self):
        m = self.model
        e = m.d * m.expand
        self.states = [np.zeros((e, m.n), dtype=np.int64) for _ in range(m.layers)]
        self.history = [np.zeros((e, 3), dtype=np.int64) for _ in range(m.layers)]
        self.update(0)

    def predict(self):
        return self.dist

    def update(self, byte: int):
        if not 0 <= byte <= 255:
            raise ValueError('byte outside 0..255')
        m = self.model
        t = m.tensors

        def mv(tid, x):
            a, scale, shift = t[tid]
            return sat16(rshr(a @ x * scale, shift))

        def silu(x):
            return t[2][0][np.clip(x >> 4, -2048, 2047) + 2048]

        x = t[1][0][byte] * 4
        for l in range(m.layers):
            base = 256 * (l + 1)
            a = lambda k: t[base + k][0]
            u = norm(x, a(0))
            z, xs, b, c, dtr = [mv(base + k, u) for k in range(1, 6)]
            history = self.history[l]
            inputs = np.column_stack((xs, history))
            self.history[l] = inputs[:, :3].copy()
            xs = silu(sat16(rshr(a(7) + np.sum(inputs * a(6), axis=1), 6)))
            k = np.clip(rshr(dtr, 4) + 512, 0, 1023)
            heads = np.arange(len(dtr))
            dt = np.repeat(a(8)[heads, k], m.p)
            decay = np.repeat(a(9)[heads, k], m.p)
            dx = rshr(dt * xs, 12)
            state = np.clip(rshr(decay[:, None] * self.states[l], 15) + dx[:, None] * b, -(1 << 30), 1 << 30)
            self.states[l] = state
            y = sat16(rshr(np.sum(state * c, axis=1), 16) + rshr(np.repeat(a(10), m.p) * xs, 12))
            y = sat16(rshr(y * silu(z), 8))
            x = sat16(x + mv(base + 11, y))
        logits = mv(0xf002, norm(x, t[0xf001][0]))
        exp = self.exp[np.minimum(np.max(logits) - logits, 4096)]
        freq = 1 + exp * 65280 // np.sum(exp)
        freq[np.argmax(logits)] += 65536 - np.sum(freq)
        self.dist = freq.astype(np.uint16)


def distribution_hash(model, data):
    predictor = TernarySsm(model)
    digest = hashlib.sha256()
    digest.update(predictor.predict().astype('>u2').tobytes())
    for byte in data:
        predictor.update(byte)
        digest.update(predictor.predict().astype('>u2').tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('input', type=Path, nargs='?')
    parser.add_argument('--goldens', type=Path, help='check manifest: filename sha256')
    parser.add_argument('--dump', type=Path, help='write big-endian per-step distributions')
    args = parser.parse_args()
    model = load_tssm(args.weights)
    if args.goldens:
        for line in args.goldens.read_text().splitlines():
            name, expected = line.split()
            actual = distribution_hash(model, (args.goldens.parent / name).read_bytes())
            print(name, actual)
            if actual != expected:
                raise SystemExit('golden mismatch')
    elif args.input:
        data = args.input.read_bytes()
        print(distribution_hash(model, data))
        if args.dump:
            predictor = TernarySsm(model)
            with args.dump.open('wb') as output:
                output.write(predictor.predict().astype('>u2').tobytes())
                for byte in data:
                    predictor.update(byte)
                    output.write(predictor.predict().astype('>u2').tobytes())
    else:
        parser.error('provide input or --goldens')


if __name__ == '__main__':
    main()

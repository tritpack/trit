"""Export a QAT checkpoint as a canonical FORMAT-TSSM.md weight file."""
import argparse
import hashlib
from pathlib import Path
import struct
import numpy as np
import torch
from model import load_checkpoint, ternary


def requant_pair(gamma):
    if not np.isfinite(gamma) or gamma <= 0 or gamma > 65535:
        raise ValueError("unrepresentable ternary scale")
    for shift in range(62, -1, -1):
        m = int(np.floor(gamma * 2**shift + .5))
        if 1 <= m <= 65535:
            return m, shift
    raise ValueError("ternary scale underflows requant representation")


def pack(codes):
    codes = np.asarray(codes)
    if codes.ndim != 2 or not np.isin(codes, [-1, 0, 1]).all():
        raise ValueError("expected a matrix of ternary codes")
    rows, cols = codes.shape
    result = np.zeros((rows, (cols+3)//4), dtype=np.uint8)
    for col in range(cols):
        result[:, col//4] |= np.where(codes[:, col] == -1, 2, codes[:, col]).astype(np.uint8) << (2*(col%4))
    return result.tobytes()


def fixed(x, frac, lo, hi):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().double().numpy()
    return np.floor(np.asarray(x) * 2**frac + .5).clip(lo, hi)


def tables(layer):
    grid = np.arange(1024, dtype=np.float64)[None, :] / 16 - 32
    bias = layer.dt_bias.detach().cpu().double().numpy()[:, None]
    rate = layer.A_log.detach().cpu().double().numpy()[:, None]
    dt = np.logaddexp(0, grid + bias)
    decay = np.exp(-dt * np.exp(rate))
    return fixed(dt, 12, 0, 65535), fixed(decay, 15, 1, 32767)


@torch.no_grad()
def export_model(model):
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("checkpoint contains nonfinite parameters")
    c = model.config
    records = []

    def add(ident, dtype, values, frac=0):
        if dtype == 0:
            _, gamma, codes = ternary(values.detach().cpu().double())
            m, s = requant_pair(float(gamma))
            data = pack(codes.numpy())
            dims = tuple(values.shape)
        else:
            m, s = 0, 0
            lo, hi, storage = {1: (-128, 127, 'i1'), 2: (-32768, 32767, '>i2'),
                               3: (0, 65535, '>u2')}[dtype]
            values = fixed(values, frac, lo, hi)
            dims = values.shape
            data = values.astype(storage).tobytes()
        record = struct.pack('>HBB', ident, dtype, len(dims))
        record += struct.pack('>' + 'H'*len(dims), *dims)
        record += struct.pack('>HBI', m, s, len(data)) + data
        records.append((ident, record))

    add(1, 1, model.embedding, 6)
    grid = np.arange(4096, dtype=np.float64) / 16 - 128
    add(2, 2, grid / (1 + np.exp(-grid)), 8)
    for index, layer in enumerate(model.layers):
        base = 256 * (index+1)
        add(base, 2, layer.norm, 12)
        for k, name in enumerate(('in_z', 'in_xs', 'in_B', 'in_C', 'in_dtr'), 1):
            add(base+k, 0, getattr(layer, name).weight)
        add(base+6, 1, layer.conv_w, 6)
        add(base+7, 2, layer.conv_b, 14)
        dt, decay = tables(layer)
        add(base+8, 3, dt)
        add(base+9, 3, decay)
        add(base+10, 2, layer.d_skip, 12)
        add(base+11, 0, layer.out.weight)
    add(0xf001, 2, model.final_norm, 12)
    add(0xf002, 0, model.head.weight)
    header = struct.pack('>4sBBHHBBBBH', b'TSSM', 1, 1, c.d_model, c.d_state,
                         c.expand, c.head_dim, c.layers, c.conv, len(records))
    body = header + b''.join(record for _, record in sorted(records))
    return body + hashlib.sha256(body).digest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint')
    p.add_argument('output')
    args = p.parse_args()
    model, _ = load_checkpoint(args.checkpoint)
    data = export_model(model)
    Path(args.output).write_bytes(data)
    print(f"{len(data)} bytes; SHA-256 {hashlib.sha256(data).hexdigest()}")


if __name__ == '__main__':
    main()

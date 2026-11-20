import hashlib
import importlib.util
import math
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Config, Model, quant, scan, ternary, load_checkpoint
from export import export_model, pack, requant_pair
from train import batch, files

torch.set_num_threads(1)


def parse(data):
    assert hashlib.sha256(data[:-32]).digest() == data[-32:]
    header = struct.unpack_from('>4sBBHHBBBBH', data)
    assert header[:3] == (b'TSSM', 1, 1)
    offset, records = 16, {}
    for _ in range(header[-1]):
        ident, dtype, rank = struct.unpack_from('>HBB', data, offset)
        offset += 4
        dims = struct.unpack_from('>'+'H'*rank, data, offset)
        offset += 2*rank
        m, s, size = struct.unpack_from('>HBI', data, offset)
        offset += 7
        raw = data[offset:offset+size]
        offset += size
        assert not records or ident > max(records)
        if dtype == 0:
            assert 0 < m <= 65535 and s <= 62
            rows, cols = dims
            values = []
            for row in range(rows):
                codes = [(raw[row*((cols+3)//4)+i//4] >> (2*(i%4))) & 3 for i in range(((cols+3)//4)*4)]
                assert 3 not in codes and not any(codes[cols:])
                values.append([{0: 0, 1: 1, 2: -1}[v] for v in codes[:cols]])
            values = np.array(values)
        else:
            assert m == s == 0
            values = np.frombuffer(raw, dtype={1: 'i1', 2: '>i2', 3: '>u2'}[dtype]).reshape(dims)
        records[ident] = values
    assert offset == len(data)-32
    return header, records


def test_quant_ste():
    x = torch.tensor([-200., -.001, 0., .001, 200.], requires_grad=True)
    q = quant(x)
    assert q.tolist() == [-128., 0., 0., 0., 32767/256]
    q.sum().backward()
    assert x.grad.tolist() == [0., 1., 1., 1., 0.]
    w = torch.tensor([-2., -.1, 0., .1, 2.], requires_grad=True)
    qw, gamma, codes = ternary(w)
    assert not gamma.requires_grad
    assert codes.tolist() == [-1., 0., 0., 0., 1.]
    qw.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))
    assert torch.count_nonzero(ternary(torch.zeros(4))[0]) == 0


def test_bf16_quantization():
    x = torch.tensor([.50390625, 128.], dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        result = quant(x)
    assert result.dtype == torch.float32
    assert result.tolist() == [.50390625, 32767/256]
    result.sum().backward()
    assert x.grad.tolist() == [1., 0.]


@pytest.mark.parametrize('length', [1, 17, 1024])
def test_scan(length):
    torch.manual_seed(7)
    a = torch.rand(2, length, 2, 1, 1, dtype=torch.float64) * .1 + .89
    b = torch.randn(2, length, 2, 3, 4, dtype=torch.float64, requires_grad=True)
    s = torch.zeros_like(b[:, 0])
    values = []
    for t in range(length):
        s = (a[:, t]*s + b[:, t]).clamp(-2**14, 2**14)
        values.append(s)
    expected = torch.stack(values, 1)
    actual = scan(a, b)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), b, retain_graph=True)[0],
                               torch.autograd.grad(expected.sum(), b)[0])


def test_scan_saturation():
    a = torch.full((1, 5, 1), .99)
    b = torch.tensor([20000., 10000., -20000., 20000., 0.]).reshape(1, 5, 1)
    state, expected = torch.zeros(1, 1), []
    for t in range(5):
        state = (a[:, t]*state+b[:, t]).clamp(-2**14, 2**14)
        expected.append(state)
    torch.testing.assert_close(scan(a, b), torch.stack(expected, 1))


def test_packing_scales():
    assert pack([[1, -1, 0, 1, -1]]) == bytes([0x49, 2])
    for gamma in [1e-5, .1, 1., 65535.]:
        m, s = requant_pair(gamma)
        assert abs(m/2**s-gamma) <= .5/2**s
        assert s == 62 or round(gamma*2**(s+1)) > 65535
    for bad in [0., float('nan'), 65536.]:
        with pytest.raises(ValueError):
            requant_pair(bad)
    with pytest.raises(ValueError):
        pack([[3]])


@pytest.mark.parametrize('d,expand,layers', [(32, 1, 1), (32, 2, 2), (64, 1, 1), (64, 2, 2)])
def test_export(d, expand, layers):
    model = Model(Config(d_model=d, expand=expand, layers=layers))
    data = export_model(model)
    header, records = parse(data)
    assert header[-1] == 4+12*layers
    np.testing.assert_array_equal(records[0xf002], ternary(model.head.weight.double())[2].detach().numpy())
    np.testing.assert_array_equal(records[1], np.floor(model.embedding.detach().numpy()*64+.5).clip(-128, 127))
    assert records[2].min() >= -32768 and records[2].max() <= 32767
    for layer in range(layers):
        dt, decay = records[256*(layer+1)+8], records[256*(layer+1)+9]
        assert dt.min() >= 0 and dt.max() <= 65535
        assert decay.min() >= 1 and decay.max() <= 32767
        assert np.all(np.diff(dt.astype(int), axis=1) >= 0)
        assert np.all(np.diff(decay.astype(int), axis=1) <= 0)
    if (d, expand, layers) == (64, 2, 2):
        assert len(data) == 77268


def test_cpu_train_export_rust(tmp_path):
    torch.manual_seed(42)
    model = Model(Config(d_model=32, expand=1, layers=1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    x = torch.tensor([[0] + list(b'abcabcabcabcabc')])
    target = torch.tensor([list(b'abcabcabcabcabca')])
    losses = []
    for _ in range(5):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x).reshape(-1, 256), target.flatten())
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    assert losses[-1] < losses[0]
    path = tmp_path/'tiny.tssm'
    path.write_bytes(export_model(model))
    result = subprocess.run(['cargo', 'run', '--quiet', '-p', 'trit-ssm', '--example', 'tssm_check', '--', str(path)],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() in result.stdout


def test_invalid_and_empty(tmp_path):
    with pytest.raises(ValueError):
        Config(d_model=48)
    with pytest.raises(ValueError):
        files([str(tmp_path/'missing')])
    with pytest.raises(ValueError):
        batch(torch.tensor([]), 1, 8, 'cpu')
    model = Model()
    with torch.no_grad():
        model.embedding[0, 0] = float('nan')
    with pytest.raises(ValueError):
        export_model(model)


def test_eval_and_resume(tmp_path):
    corpus = tmp_path/'corpus'
    corpus.write_bytes(b'abcde '*100)
    checkpoint = tmp_path/'model.pt'
    script = ROOT/'tools/tssm-train/train.py'
    command = [sys.executable, str(script), str(corpus), '--device', 'cpu', '--seq-len', '16',
               '--batch-size', '1', '--d-model', '32', '--expand', '1', '--layers', '1',
               '--eval-batches', '1', '--steps', '1', '--checkpoint', str(checkpoint)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert 'zero_ratio=' in result.stdout
    command[command.index('--steps')+1] = '2'
    subprocess.run(command + ['--resume', str(checkpoint)], capture_output=True, check=True)
    _, ckpt = load_checkpoint(checkpoint)
    safe_ckpt = torch.load(checkpoint, weights_only=True)
    assert isinstance(safe_ckpt['config'], dict)
    assert safe_ckpt['rng'].dtype == torch.uint8
    assert ckpt['step'] == 2
    command[command.index('--steps')+1] = '3'
    subprocess.run(command + ['--resume', str(checkpoint)], capture_output=True, check=True)
    resumed, resumed_ckpt = load_checkpoint(checkpoint)
    uninterrupted_path = tmp_path/'uninterrupted.pt'
    command[command.index('--checkpoint')+1] = str(uninterrupted_path)
    subprocess.run(command, capture_output=True, check=True)
    uninterrupted, uninterrupted_ckpt = load_checkpoint(uninterrupted_path)
    for name, tensor in resumed.state_dict().items():
        assert torch.equal(tensor, uninterrupted.state_dict()[name]), name
    assert torch.equal(resumed_ckpt['rng'], uninterrupted_ckpt['rng'])
    spec = importlib.util.spec_from_file_location('tssm_eval', ROOT/'tools/tssm-train/eval.py')
    evaluation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)
    assert np.isfinite(evaluation.qat_bpb(checkpoint, [corpus], seq_len=16))
    empty = tmp_path/'empty'
    empty.write_bytes(b'')
    with pytest.raises(ValueError, match='empty'):
        evaluation.qat_bpb(checkpoint, [empty])
    if importlib.util.find_spec('int_ref') is None:
        with pytest.raises(RuntimeError, match='int_ref'):
            evaluation.integer_bpb('missing.tssm', [corpus])


def test_streaming():
    torch.manual_seed(12)
    model = Model(Config(d_model=32, expand=1, layers=1)).eval()
    x = torch.randint(256, (1, 48))
    with torch.no_grad():
        full = model(x)
        first, cache = model(x[:, :24], return_cache=True)
        second, _ = model(x[:, 24:], cache, True)
    torch.testing.assert_close(full, torch.cat((first, second), 1), atol=1/256, rtol=0)


def test_integer_eval_api(tmp_path, monkeypatch):
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location('tssm_eval_api', ROOT/'tools/tssm-train/eval.py')
    evaluation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)
    events = []

    class Predictor:
        def __init__(self, model):
            assert model == 'loaded'

        def reset(self):
            events.append('reset')

        def predict(self):
            events.append('predict')
            return np.full(256, 256, dtype=np.uint16)

        def update(self, byte):
            events.append(byte)

    monkeypatch.setitem(sys.modules, 'int_ref', SimpleNamespace(
        load_tssm=lambda path: 'loaded', TernarySsm=Predictor))
    path = tmp_path/'bytes'
    path.write_bytes(b'ab')
    assert evaluation.integer_bpb('weights.tssm', [path, path]) == 8.
    assert events == ['reset', 'predict', 97, 'predict', 98]*2
    path.write_bytes(b'')
    with pytest.raises(ValueError, match='empty'):
        evaluation.integer_bpb('weights.tssm', [path])


def test_real_integer_eval(tmp_path):
    import int_ref
    spec = importlib.util.spec_from_file_location('tssm_eval_real', ROOT/'tools/tssm-train/eval.py')
    evaluation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)
    weights = tmp_path/'exported.tssm'
    weights.write_bytes(export_model(Model(Config(d_model=32, expand=1, layers=1))))
    first, second = tmp_path/'first', tmp_path/'second'
    first.write_bytes(b'ab\x00c')
    second.write_bytes(b'xy\xff')
    for model_path in [weights, ROOT/'crates/trit-ssm/tests/data/tiny.tssm']:
        predictor = int_ref.TernarySsm(int_ref.load_tssm(model_path))
        bits, count = 0., 0
        for path in [first, second]:
            predictor.reset()
            for byte in path.read_bytes():
                bits -= math.log2(int(predictor.predict()[byte])/65536)
                predictor.update(byte)
                count += 1
        assert evaluation.integer_bpb(model_path, [first, second]) == bits/count

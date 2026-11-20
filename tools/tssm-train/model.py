"""Architecture-1 float QAT surrogate (not a bit-exact integer interpreter)."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    d_model: int = 64
    d_state: int = 16
    expand: int = 2
    layers: int = 2
    head_dim: int = 32
    conv: int = 4

    def __post_init__(self):
        if not (self.d_model in (32, 64) and self.d_state == 16
                and self.expand in (1, 2) and self.layers in (1, 2)
                and self.head_dim == 32 and self.conv == 4):
            raise ValueError("unsupported architecture-1 config")


def quant(x, bits=16, frac=8, unsigned=False):
    x = x.float()
    lo, hi = (0, 2**bits - 1) if unsigned else (-2**(bits-1), 2**(bits-1)-1)
    bounded = x.clamp(lo / 2**frac, hi / 2**frac)
    rounded = torch.floor(bounded * 2**frac + .5) / 2**frac
    return bounded + (rounded - bounded).detach()


def ternary(w):
    gamma = w.abs().mean().detach() + 1e-5
    codes = (w / gamma).round().clamp(-1, 1)
    return w + (codes * gamma - w).detach(), gamma, codes


class Linear(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(outputs, inputs) / inputs**.5)

    def forward(self, x):
        return quant(F.linear(x, ternary(self.weight)[0]))


def norm(x, gain):
    # Integer RMS denominator/inverse in forward; smooth RMS derivative.
    smooth = torch.rsqrt(x.square().mean(-1, keepdim=True) + 1/65536)
    raw = (x.detach() * 256).double()
    r = torch.floor(torch.sqrt(torch.floor(raw.square().mean(-1, keepdim=True)) + 1))
    inv = (torch.floor(2**24 / r) / 65536).to(x.dtype)
    scale = smooth + (inv - smooth).detach()
    return quant(x * scale * quant(gain, frac=12))


def silu(x):
    sampled = torch.floor(x * 16).clamp(-2048, 2047) / 16
    x = x + (sampled - x).detach()
    return quant(F.silu(x))


def scan(a, b, initial=None):
    """Inclusive affine scan over time, O(log T) parallel stages.

    a and b have matching broadcastable [batch,time,...] dimensions.
    Saturating exceptional trajectories use the sequential definition.
    """
    if initial is not None:
        b = torch.cat((b[:, :1] + a[:, :1] * initial[:, None], b[:, 1:]), 1)
    aa, state = a, b
    step = 1
    while step < b.shape[1]:
        state = torch.cat((state[:, :step], state[:, step:] + aa[:, step:] * state[:, :-step]), 1)
        aa = torch.cat((aa[:, :step], aa[:, step:] * aa[:, :-step]), 1)
        step *= 2
    limit = 2**14  # sat30 Q16
    if bool((state.detach().abs() > limit).any()):
        s = torch.zeros_like(b[:, 0])
        values = []
        for t in range(b.shape[1]):
            s = (a[:, t] * s + b[:, t]).clamp(-limit, limit)
            values.append(s)
        state = torch.stack(values, 1)
    return state


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, e, n = cfg.d_model, cfg.d_model * cfg.expand, cfg.d_state
        h = e // 32
        self.norm = nn.Parameter(torch.ones(d))
        for name, size in (("in_z", e), ("in_xs", e), ("in_B", n), ("in_C", n), ("in_dtr", h)):
            setattr(self, name, Linear(d, size))
        self.conv_w = nn.Parameter(torch.zeros(e, 4))
        with torch.no_grad():
            self.conv_w[:, 0] = 1
        self.conv_b = nn.Parameter(torch.zeros(e))
        self.dt_bias = nn.Parameter(torch.full((h,), -3.))
        self.A_log = nn.Parameter(torch.zeros(h))
        self.d_skip = nn.Parameter(torch.ones(h))
        self.out = Linear(e, d)

    def forward(self, x, cache=None, return_cache=False):
        u = norm(x, self.norm)
        z, xs, B, C, dtr = [getattr(self, name)(u) for name in
                            ("in_z", "in_xs", "in_B", "in_C", "in_dtr")]
        taps = quant(self.conv_w, 8, 6)
        history = xs[:, :0] if cache is None else cache[0]
        buffered = torch.cat((history, xs), 1)
        padded = F.pad(buffered.transpose(1, 2), (3-history.shape[1], 0))
        xs = silu(quant(F.conv1d(padded, taps.flip(-1).unsqueeze(1),
                                quant(self.conv_b, frac=14), groups=xs.shape[-1]).transpose(1, 2)))
        dtr = dtr.clamp(-32, 511/16)
        indexed = torch.floor(dtr * 16 + .5) / 16
        dtr = dtr + (indexed - dtr).detach()
        dt = F.softplus(dtr + self.dt_bias)
        a = quant(torch.exp(-dt * self.A_log.exp()), 16, 15, True).clamp(1/32768, 32767/32768)
        dt = quant(dt, 16, 12, True)
        batch, time, e = xs.shape
        xs = xs.reshape(batch, time, e//32, 32)
        dx = quant(dt[..., None] * xs, 32, 8)
        state = scan(a[..., None, None], dx[..., None] * B[:, :, None, None, :],
                     None if cache is None else cache[1])
        y = quant((state * C[:, :, None, None, :]).sum(-1) +
                  quant(quant(self.d_skip, frac=12)[None, None, :, None] * xs))
        y = quant(y.reshape(batch, time, e) * silu(z))
        result = quant(x + self.out(y))
        return (result, (buffered[:, -3:], state[:, -1])) if return_cache else result


class Model(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.config = cfg or Config()
        self.embedding = nn.Parameter(torch.randn(256, self.config.d_model) * .2)
        self.layers = nn.ModuleList(Layer(self.config) for _ in range(self.config.layers))
        self.final_norm = nn.Parameter(torch.ones(self.config.d_model))
        self.head = Linear(self.config.d_model, 256)

    def forward(self, tokens, cache=None, return_cache=False):
        x = F.embedding(tokens, quant(self.embedding, 8, 6))
        states = []
        for index, layer in enumerate(self.layers):
            x, state = layer(x, None if cache is None else cache[index], True)
            states.append(state)
        logits = self.head(norm(x, self.final_norm))
        return (logits, states) if return_cache else logits

    def zero_ratios(self):
        return {name: float((ternary(module.weight)[2] == 0).float().mean())
                for name, module in self.named_modules() if isinstance(module, Linear)}


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = Model(Config(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt

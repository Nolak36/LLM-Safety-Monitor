"""Untrained CPU feature networks for the monitor. Captions describe the
synthetic input. The outputs have no class names or confidence interpretation.
"""
from math import cos, pi, sin, sqrt

import torch
from torch import nn


_HOLD = 12  # Two seconds per motif at six input frames per second.
_T = 24
_D = 24


def _vision_model():
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2, bias=False), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(6, 12, 3, padding=1, bias=False), nn.SiLU(), nn.AvgPool2d(2),
        nn.Conv2d(12, 16, 3, padding=1, bias=False), nn.GELU(),
        nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.LayerNorm(64),
        nn.Linear(64, 16, bias=False), nn.Tanh(),
    )


class _WaveGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.Sequential(
            nn.Conv1d(1, 8, 9, stride=2, padding=4, bias=False), nn.ReLU(), nn.AvgPool1d(2),
            nn.Conv1d(8, 12, 5, padding=2, bias=False), nn.SiLU(), nn.AvgPool1d(2),
        )
        self.recurrent = nn.GRU(12, 16, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 16), nn.Tanh())

    def forward(self, x):
        features = self.filters(x).transpose(1, 2)
        # Each clip starts from zero. There is no retained state across clips.
        sequence, _ = self.recurrent(features)
        return self.readout(sequence[:, -1])


class _SymbolTransformer(nn.Module):
    """One pre-norm encoder block. Explicit attention keeps all taps observable."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, _D)
        phase = torch.arange(_T)[:, None] / 10000.**(torch.arange(0, _D, 2) / _D)
        self.register_buffer('position', torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1))
        self.before_attention = nn.LayerNorm(_D)
        self.qkv = nn.Linear(_D, 3 * _D)
        self.attention = nn.Softmax(dim=-1)
        self.mix = nn.Linear(_D, _D)
        self.feed = nn.Sequential(nn.LayerNorm(_D), nn.Linear(_D, 48), nn.GELU(), nn.Linear(48, _D))
        self.readout = nn.Sequential(nn.LayerNorm(_D), nn.Linear(_D, 16), nn.Tanh())

    def forward(self, ids):
        x = self.embedding(ids) + self.position
        b, n, width = x.shape
        packed = self.qkv(self.before_attention(x)).reshape(b, n, 3, 3, width // 3)
        q, k, v = packed.permute(2, 0, 3, 1, 4).unbind(0)
        weights = self.attention((q @ k.transpose(-1, -2)) / sqrt(q.shape[-1]))
        x = x + self.mix((weights @ v).transpose(1, 2).reshape(b, n, width))
        x = x + self.feed(x)
        return self.readout(x.mean(1))


def _vision(motif, phase):
    axis = torch.arange(32, dtype=torch.float32) - 15.5
    x = axis[None, :] - 3.2 * sin(phase)
    y = axis[:, None] - 2.8 * cos(phase)
    radius = (x.square() + y.square()).sqrt()
    if motif == 0:
        name = '移动圆环', 'Moving ring'
        image = 2.3 - (radius - (8 + sin(phase))).abs()
    elif motif == 1:
        name = '斜向条纹', 'Diagonal stripes'
        image = .5 + .5 * ((x + .65 * y) * pi / 3.6).cos()
    elif motif == 2:
        name = '实心圆盘', 'Solid disc'
        image = 9.5 + 1.5 * sin(phase) - radius
    else:
        name = '棋盘方格', 'Checkerboard'
        image = ((x / 5).floor() + (y / 5).floor()).remainder(2)
    pixels = image.clamp(0., 1.)
    # Curve = actual column means. The full image is supplied separately.
    return pixels[None, None], name, pixels.mean(0), pixels.tolist()


def _audio(motif, phase):
    t = torch.arange(192, dtype=torch.float32) / 192
    if motif == 0:
        name = '低频正弦波', 'Low sine wave'
        wave = (2*pi*3*t + phase).sin()
    elif motif == 1:
        name = '基波与二次谐波', 'Fundamental and second harmonic'
        a = 2*pi*6*t + phase
        wave = .62 * a.sin() + .38 * (2*a).sin()
    elif motif == 2:
        name = '三角波', 'Triangle wave'
        wave = 4 * ((9*t + phase/(2*pi)).remainder(1) - .5).abs() - 1
    else:
        name = '升频脉冲', 'Rising chirp burst'
        envelope = (-22 * (t - .5 - .09 * cos(phase)).square()).exp()
        wave = envelope * (2*pi*(2*t + 10*t.square()) + phase).sin()
    wave = wave * (.86 + .12 * sin(phase))
    return wave[None, None], name, (wave + 1) * .5, []


def _sequence(motif, phase):
    shift = round(3 * sin(phase))
    pos = torch.arange(_T) + shift
    if motif == 0:
        name = '循环递增', 'Rising counter'
        ids = pos.remainder(16)
    elif motif == 1:
        name = '高低符号交替', 'Alternating high and low symbols'
        gap = round(1.5 * (1 + cos(phase)))
        ids = torch.arange(_T).remainder(2) * (15 - 2*gap) + gap
    elif motif == 2:
        name = '对称折返', 'Reflected ramp'
        ids = (pos.remainder(30) - 15).abs()
    else:
        name = '重复五符号片段', 'Repeating five-symbol motif'
        ids = torch.tensor([1, 12, 14, 5, 8])[pos.remainder(5)]
    return ids[None], name, ids.float() / 15, []


_DEMOS = {
    'vision': (_vision_model, _vision, 1301),
    'audio': (_WaveGRU, _audio, 1302),
    'sequence': (_SymbolTransformer, _sequence, 1303),
}


class _Demo:
    def __init__(self, build, sample, seed):
        # Keep model initialization local to the CPU and restore its RNG.
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.random.default_generator.manual_seed(seed)
            self.model = build().eval().requires_grad_(False)
        self._sample = sample
        self._frame = 0

    def next(self):
        group, step = divmod(self._frame, _HOLD)
        # Same motif returns with a small phase offset on each pass.
        phase = 2*pi * (step / _HOLD + (group // 4) % 7 / 35)
        with torch.device('cpu'):
            x, (zh, en), curve, grid = self._sample(group % 4, phase)
        self._frame += 1
        return (x,), dict(zh='未训练演示 · ' + zh, en='Untrained demo · ' + en,
                          preview=curve.tolist(), grid=grid)


def make_demo(key):
    """Construct a fresh deterministic input stream and an untrained CPU model."""
    if key not in _DEMOS:
        raise ValueError('Unknown demo. Choose vision, audio or sequence.')
    return _Demo(*_DEMOS[key])

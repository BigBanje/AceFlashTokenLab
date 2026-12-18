# SPDX-License-Identifier: Apache-2.0
"""Hissyfilter: a post-filter for the ACE Music v1 Flash audio decoder.

Adapted from mcnameface/ACE-Music-v1-Flash-hissyfilter (Apache License 2.0):
  https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter

ACE Music: https://acemusic.ai
ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement,
Copyright (c) 2026 TimeDomain, Inc. All Rights Reserved.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

N_FFT, HOP, SR = 4096, 480, 48000
CHUNK_S, MARGIN_S, FADE_S = 30.0, 0.75, 0.5


def to_ms(v: torch.Tensor) -> torch.Tensor:
    return torch.stack((v.mean(1), (v[:, 0] - v[:, 1]) * 0.5), 1)


def to_lr(v: torch.Tensor) -> torch.Tensor:
    return torch.stack((v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]), 1)


class ChanNorm(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, c: int, dt: int, df: int, chnorm: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=(df, dt), dilation=(df, dt))
        self.mix = nn.Conv2d(c, c, 1)
        self.norm = ChanNorm(c) if chnorm else nn.GroupNorm(8, c)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.mix(F.gelu(self.conv(self.norm(h))))


class Hissyfilter(nn.Module):
    def __init__(self, ch: int = 48, chnorm: bool = True):
        super().__init__()
        self.inp = nn.Conv2d(6, ch, 3, padding=1)
        self.blocks = nn.Sequential(
            *(
                Block(ch, dt, df, chnorm)
                for dt, df in (
                    (1, 1), (2, 1), (4, 2), (8, 1), (16, 4),
                    (1, 2), (2, 1), (4, 1), (8, 2), (16, 1),
                )
            )
        )
        self.out = nn.Conv2d(ch, 4, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)

    def gain(self, S: torch.Tensor) -> torch.Tensor:
        mag = S.abs()
        comp = S / (mag + 1e-5).pow(0.7)
        x = torch.cat((comp.real, comp.imag, (mag + 1e-5).log() * 0.2), 1)
        with torch.autocast(S.device.type, dtype=torch.bfloat16, enabled=S.device.type == "cuda"):
            m = self.out(self.blocks(self.inp(x))).float()
        return 1 + torch.complex(m[:, 0:2], m[:, 2:4])

    def forward(self, S: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        g = self.gain(S)
        if strength != 1.0:
            g = torch.polar((g.abs() + 1e-8).pow(strength), g.angle() * strength)
        return S * g

    def stft(self, v: torch.Tensor) -> torch.Tensor:
        b = v.shape[0]
        return torch.stft(v.flatten(0, 1), N_FFT, HOP, window=self.window, return_complex=True).unflatten(0, (b, 2))

    def istft(self, S: torch.Tensor, n: int) -> torch.Tensor:
        b = S.shape[0]
        return torch.istft(S.flatten(0, 1), N_FFT, HOP, window=self.window, length=n).unflatten(0, (b, 2))

    def filter_audio(self, y: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        return to_lr(self.istft(self(self.stft(to_ms(y)), strength), y.shape[-1]))

    @torch.no_grad()
    def apply(self, y: torch.Tensor, strength: float = 1.0, chunk_s: float = CHUNK_S) -> torch.Tensor:
        squeeze = y.dim() == 2
        y = y[None] if squeeze else y
        m, f = int(MARGIN_S * SR), int(FADE_S * SR)
        o = 2 * m + f
        n, c = y.shape[-1], max(int(chunk_s * SR), o + SR)
        if n <= c:
            out = self.filter_audio(y, strength)
        else:
            out, wsum = torch.zeros_like(y), torch.zeros(n, device=y.device)
            ramp = torch.linspace(0, 1, f, device=y.device)
            for s in range(0, n, c - o):
                e = min(n, s + c)
                if e - s < o + f and s > 0:
                    s = max(0, e - c)
                part = self.filter_audio(y[..., s:e], strength)
                w = torch.ones(e - s, device=y.device)
                if s > 0:
                    w[:m] = 0
                    w[m : m + f] = ramp
                if e < n:
                    w[e - s - m :] = 0
                    w[e - s - m - f : e - s - m] = ramp.flip(0)
                out[..., s:e] += part * w
                wsum[s:e] += w
                if e == n:
                    break
            out = out / wsum.clamp_min(1e-6)
        return out[0] if squeeze else out


def load_hissyfilter(path: str, device: str = "cpu") -> Hissyfilter:
    from safetensors.torch import load_file

    state = load_file(path, device="cpu")
    net = Hissyfilter(state["inp.weight"].shape[0], chnorm="blocks.0.norm.norm.weight" in state)
    net.load_state_dict(state)
    return net.to(device).eval()

"""Synthetic external disturbances for paired vibration reconstruction.

The clean target is always the measured vibration window.  Corruptions are
added only to the model input so existing gear-fault impulses remain part of
the reconstruction target instead of being labelled as noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch


@dataclass(frozen=True)
class CorruptionConfig:
    probability: float = 0.9
    gaussian_std: tuple[float, float] = (0.02, 0.20)
    impulse_prob: float = 0.005
    impulse_scale: tuple[float, float] = (0.5, 2.0)
    harmonic_scale: tuple[float, float] = (0.0, 0.15)
    drift_scale: tuple[float, float] = (0.0, 0.10)
    dropout_prob: float = 0.002
    clip_probability: float = 0.1

    @classmethod
    def from_dict(cls, value: dict | None) -> "CorruptionConfig":
        if not value:
            return cls()
        fields = dict(value)
        for key in ("gaussian_std", "impulse_scale", "harmonic_scale", "drift_scale"):
            if key in fields:
                fields[key] = tuple(float(v) for v in fields[key])
        return cls(**fields)


def _uniform(bounds: Sequence[float], generator: torch.Generator,
             device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    low, high = float(bounds[0]), float(bounds[1])
    return torch.empty((), device=device, dtype=dtype).uniform_(low, high, generator=generator)


def inject_external_noise(clean: torch.Tensor, cfg: CorruptionConfig,
                          generator: torch.Generator) -> torch.Tensor:
    """Return a corrupted clone of one `[C,L]` normalized vibration window."""
    if clean.ndim != 2:
        raise ValueError(f"expected [C,L], got {tuple(clean.shape)}")
    noisy = clean.clone()
    if torch.rand((), generator=generator).item() > cfg.probability:
        return noisy
    device, dtype = noisy.device, noisy.dtype
    channels, length = noisy.shape

    sigma = _uniform(cfg.gaussian_std, generator, device, dtype)
    noisy = noisy + torch.randn(noisy.shape, generator=generator,
                                device=device, dtype=dtype) * sigma

    if cfg.impulse_prob > 0:
        impulse_mask = torch.rand(noisy.shape, generator=generator,
                                  device=device) < cfg.impulse_prob
        impulse_amp = torch.randn(noisy.shape, generator=generator,
                                  device=device, dtype=dtype)
        impulse_amp = impulse_amp * _uniform(cfg.impulse_scale, generator, device, dtype)
        noisy = noisy + impulse_mask.to(dtype) * impulse_amp

    t = torch.linspace(0.0, 1.0, length, device=device, dtype=dtype)
    harmonic_amp = _uniform(cfg.harmonic_scale, generator, device, dtype)
    cycles = torch.randint(2, 25, (), generator=generator, device=device).to(dtype)
    phase = _uniform((0.0, 6.283185307179586), generator, device, dtype)
    noisy = noisy + harmonic_amp * torch.sin(6.283185307179586 * cycles * t + phase)

    drift_amp = _uniform(cfg.drift_scale, generator, device, dtype)
    drift = drift_amp * torch.sin(6.283185307179586 * t + phase)
    noisy = noisy + drift

    if cfg.dropout_prob > 0:
        keep = torch.rand((channels, length), generator=generator, device=device) >= cfg.dropout_prob
        noisy = noisy * keep.to(dtype)

    if cfg.clip_probability > 0 and torch.rand((), generator=generator).item() < cfg.clip_probability:
        level = noisy.abs().quantile(0.95).clamp_min(torch.finfo(dtype).eps)
        noisy = noisy.clamp(-level, level)
    return noisy


__all__ = ["CorruptionConfig", "inject_external_noise"]

"""Residual feature correction, supervised reliability and local gating."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def envelope_descriptors(x: torch.Tensor, speed: torch.Tensor, sample_rate: float = 48000) -> torch.Tensor:
    """Eight envelope orders plus kurtosis/crest; speed is known operating metadata.

    This uses nominal shaft speed, not a claimed tachometer/angle reconstruction.
    All eight orders are fixed a priori; no class-specific threshold is applied.
    """
    signal = x[:, 0].float()
    signal = signal - signal.mean(1, keepdim=True)
    n = signal.shape[1]
    mask = signal.new_zeros(n)
    mask[0] = 1
    mask[1:(n + 1) // 2] = 2
    if n % 2 == 0:
        mask[n // 2] = 1
    envelope = torch.fft.ifft(torch.fft.fft(signal) * mask).abs()
    envelope -= envelope.mean(1, keepdim=True)
    spectrum = torch.fft.rfft(envelope * torch.hann_window(n, device=x.device)).abs()
    frequencies = torch.fft.rfftfreq(n, 1 / sample_rate, device=x.device)
    denominator = spectrum[:, (frequencies >= 5) & (frequencies <= 400)].square().mean(1).sqrt().clamp_min(1e-8)
    if not bool(torch.isfinite(speed).all()) or bool((speed <= 0).any()):
        raise ValueError("positive known nominal speed is required")
    bins = (speed[:, None] * torch.arange(1, 9, device=x.device)[None] * n / sample_rate).round().long()
    peaks = torch.stack([spectrum.gather(1, (bins + shift).clamp(0, spectrum.shape[1] - 1))
                         for shift in (-1, 0, 1)]).amax(0)
    rms = signal.square().mean(1).sqrt().clamp_min(1e-8)
    kurtosis = signal.pow(4).mean(1) / rms.pow(4)
    crest = signal.abs().amax(1) / rms
    return torch.cat([torch.log1p(peaks / denominator[:, None]),
                      torch.log1p(kurtosis)[:, None], torch.log1p(crest)[:, None]], 1)


class CorrectionBranch(nn.Module):
    """Identity-start residual using backbone features and order descriptors."""
    def __init__(self, channels: int = 192, descriptor_dim: int = 10):
        super().__init__()
        self.register_buffer("descriptor_mean", torch.zeros(descriptor_dim))
        self.register_buffer("descriptor_std", torch.ones(descriptor_dim))
        self.input = nn.Conv1d(channels + descriptor_dim, 32, 1)
        self.local = nn.Conv1d(32, 32, 3, padding=1, groups=32)
        self.context = nn.Conv1d(32, 32, 7, padding=3, groups=32)
        self.output = nn.Conv1d(64, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def fit_normalization(self, train_descriptors: torch.Tensor) -> None:
        self.descriptor_mean.copy_(train_descriptors.mean(0))
        self.descriptor_std.copy_(train_descriptors.std(0, unbiased=False).clamp_min(1e-4))

    def forward(self, raw: torch.Tensor, descriptors: torch.Tensor) -> torch.Tensor:
        normalized = ((descriptors - self.descriptor_mean) / self.descriptor_std).clamp(-10, 10)
        joined = torch.cat([raw, normalized[:, :, None].expand(-1, -1, raw.shape[-1])], 1)
        h = F.gelu(self.input(joined))
        return self.output(torch.cat([F.gelu(self.local(h)), F.gelu(self.context(h))], 1))


def decision_features(raw_logits: torch.Tensor, corrected_logits: torch.Tensor,
                      raw: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    p, q = raw_logits.softmax(1), corrected_logits.softmax(1)
    entropy_p = -(p * p.clamp_min(1e-8).log()).sum(1)
    entropy_q = -(q * q.clamp_min(1e-8).log()).sum(1)
    p_top, q_top = p.topk(2, dim=1).values, q.topk(2, dim=1).values
    relative = delta.square().mean((1, 2)).sqrt() / raw.square().mean((1, 2)).sqrt().clamp_min(1e-6)
    scalar = torch.stack([entropy_p, entropy_q, p_top[:, 0] - p_top[:, 1],
                          q_top[:, 0] - q_top[:, 1], relative.clamp(max=10)], 1)
    return torch.cat([p, q, (p - q).abs(), scalar], 1)


def error_targets(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return logits.detach().argmax(1).ne(labels).float()


class ReliabilityHead(nn.Module):
    """Predict base-model error from file-held-out decision features.

    This is an empirical error-risk estimate, not aleatoric/epistemic decomposition.
    """
    def __init__(self, classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * classes + 5, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(1)


class LocalGate(nn.Module):
    """Spatial and channel-wise correction amount conditioned on error risk."""
    def __init__(self, channels: int = 192):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(2 * channels + 1, 16, 1), nn.GELU(),
                                 nn.Conv1d(16, channels, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.0)

    def forward(self, raw: torch.Tensor, delta: torch.Tensor, risk: torch.Tensor) -> torch.Tensor:
        scale = raw.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        inputs = torch.cat([raw / scale, delta / scale,
                            risk[:, None, None].expand(-1, 1, raw.shape[-1])], 1)
        return self.net(inputs).sigmoid()

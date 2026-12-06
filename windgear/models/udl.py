"""Uncertainty-aware denoising layer with explicit paper-style gating."""
from __future__ import annotations

import torch
import torch.nn as nn

from windgear.models.fem import MultiScaleFEM
from windgear.models.uem import UEM1d


class UncertaintyDenoisingLayer1d(nn.Module):
    def __init__(self, feature_channels: int, signal_channels: int = 1,
                 mask_prob: float = 0.15, fem_heads: int = 4,
                 attn_dropout: float = 0.0,
                 likelihood: str = "gaussian") -> None:
        super().__init__()
        self.uem = UEM1d(
            feature_channels, signal_channels, mask_prob=mask_prob,
            likelihood=likelihood,
        )
        self.fem = MultiScaleFEM(
            feature_channels, num_heads=fem_heads,
            attn_dropout=attn_dropout, residual=False,
        )

    def forward(self, hidden: torch.Tensor, mc_samples: int = 4):
        details = self.uem(hidden, mc_samples=mc_samples)
        enhanced = self.fem(hidden)
        gate = details["gate"]
        updated = (1.0 - gate) * hidden + gate * enhanced
        details = dict(details)
        details["enhanced_feature"] = enhanced
        details["updated_feature"] = updated
        return updated, details


__all__ = ["UncertaintyDenoisingLayer1d"]

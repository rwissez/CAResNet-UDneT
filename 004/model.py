"""Feature correction after CAResNet; no waveform reconstruction."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from windgear.models.caresnet import CAResNet


class FeatureCorrectionCAResNet(nn.Module):
    def __init__(self, length: int = 2048, num_classes: int = 5,
                 dropout: float = 0.15, mc_samples: int = 4) -> None:
        super().__init__()
        if mc_samples < 1:
            raise ValueError("mc_samples must be positive")
        self.classifier = CAResNet(length=length, num_classes=num_classes, head="flatten")
        channels = self.classifier.feature_channels
        self.mc_samples = mc_samples
        self.dropout_probability = dropout
        self.correction = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 1),
        )
        self.gate = nn.Conv1d(channels * 2, channels, 1)
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward_with_details(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.classifier.forward_feature_map(x)
        # MC perturbations estimate the correction branch's feature disagreement.
        samples = torch.stack([
            self.correction(F.dropout1d(raw, p=self.dropout_probability, training=True))
            for _ in range(self.mc_samples)
        ])
        delta = samples.mean(0)
        variance = samples.var(0, unbiased=False) if self.mc_samples > 1 else torch.zeros_like(delta)
        gate = torch.sigmoid(self.gate(torch.cat((raw, torch.log1p(variance)), dim=1)))
        fused = raw + gate * delta
        logits = self.classifier.fc(fused.flatten(1))
        return {"logits": logits, "raw_feature": raw, "corrected_feature": fused,
                "feature_gate": gate, "feature_disagreement": variance,
                "correction": delta}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(x)["logits"]

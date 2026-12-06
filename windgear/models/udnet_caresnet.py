"""Final uncertainty-aware reconstruction and diagnosis model."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from windgear.models.caresnet import CAResNet
from windgear.models.udl import UncertaintyDenoisingLayer1d


class DiagnosisProtectionGate(nn.Module):
    """Monotonic raw-feature fallback as reconstruction uncertainty rises."""

    def __init__(self, initial_scale: float = 2.0, initial_bias: float = 2.0) -> None:
        super().__init__()
        self.raw_scale = nn.Parameter(torch.tensor(float(initial_scale)))
        self.bias = nn.Parameter(torch.tensor(float(initial_bias)))

    def forward(self, total_var: torch.Tensor) -> torch.Tensor:
        summary = torch.log1p(total_var.clamp_min(0.0)).mean(dim=(1, 2), keepdim=True)
        positive_scale = F.softplus(self.raw_scale)
        return torch.sigmoid(positive_scale * summary + self.bias)


class UDNetCAResNet(nn.Module):
    """Four-UDL reconstruction front-end plus diagnosis-preserving CAResNet."""

    def __init__(self, in_channels: int = 1, num_classes: int = 5,
                 length: int = 2048, feature_channels: int = 64,
                 num_udl_layers: int = 4, mask_prob: float = 0.15,
                 fem_heads: int = 4, train_mc_samples: int = 4,
                 eval_mc_samples: int = 12, attn_dropout: float = 0.0,
                 likelihood: str = "gaussian") -> None:
        super().__init__()
        if feature_channels % fem_heads:
            raise ValueError("feature_channels must be divisible by fem_heads")
        self.train_mc_samples = int(train_mc_samples)
        self.eval_mc_samples = int(eval_mc_samples)
        self.input_projection = nn.Conv1d(in_channels, feature_channels, 3, padding=1)
        self.udl_layers = nn.ModuleList([
            UncertaintyDenoisingLayer1d(
                feature_channels, signal_channels=in_channels,
                mask_prob=mask_prob, fem_heads=fem_heads,
                attn_dropout=attn_dropout, likelihood=likelihood,
            )
            for _ in range(int(num_udl_layers))
        ])
        self.output_projection = nn.Conv1d(feature_channels, in_channels, 3, padding=1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.classifier = CAResNet(
            in_channels=in_channels, num_classes=num_classes,
            head="flatten", length=length, dropout=0.0,
        )
        self.diagnosis_gate = DiagnosisProtectionGate()

    def forward_with_details(self, x: torch.Tensor,
                             mc_samples: int | None = None) -> dict[str, torch.Tensor | list]:
        count = (self.train_mc_samples if self.training else self.eval_mc_samples)
        if mc_samples is not None:
            count = int(mc_samples)
        hidden = self.input_projection(x)
        layer_details = []
        for layer in self.udl_layers:
            hidden, details = layer(hidden, mc_samples=count)
            layer_details.append(details)
        # Identity-safe initialization: the final denoiser starts by preserving
        # every measured fault component and learns only a residual correction.
        reconstruction = x + self.output_projection(hidden)
        last = layer_details[-1]
        total_var = last["total_var"]
        aleatoric_var = last["aleatoric_var"]
        epistemic_var = last["epistemic_var"]

        raw_feature = self.classifier.forward_feature_map(x)
        reconstructed_feature = self.classifier.forward_feature_map(reconstruction)
        raw_weight = self.diagnosis_gate(total_var)
        fused_feature = ((1.0 - raw_weight) * reconstructed_feature
                         + raw_weight * raw_feature)
        logits = self.classifier.fc(fused_feature.flatten(1))
        return {
            "logits": logits,
            "logits_final": logits,
            "reconstruction": reconstruction,
            "log_aleatoric_var": last["log_aleatoric_var"],
            "log_aleatoric_scale": last["log_aleatoric_scale"],
            "aleatoric_var": aleatoric_var,
            "epistemic_var": epistemic_var,
            "total_var": total_var,
            "point_gate": last["gate"],
            "diagnosis_raw_weight": raw_weight,
            "raw_feature": raw_feature,
            "reconstructed_feature": reconstructed_feature,
            "fused_feature": fused_feature,
            "layer_details": layer_details,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(x)["logits"]  # type: ignore[return-value]


__all__ = ["DiagnosisProtectionGate", "UDNetCAResNet"]

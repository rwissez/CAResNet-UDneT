"""Five-class CAResNet-UD: uncertainty heads, FEM and feature gating.

Variants M1--M5 follow the revised ablation plan.  The paper-faithful M0 is
the existing :class:`windgear.models.caresnet.CAResNet`; ``m0_gap`` here is an
extra head-control baseline that uses the same GAP classifier as M1--M5.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from windgear.models.caresnet import CAResNet
from windgear.models.fem import MultiScaleFEM


def categorical_entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1)


class RandomChannelMask(nn.Module):
    """Explicit channel-wise Bernoulli mask, active in both train and eval."""

    def __init__(self, drop_prob: float = 0.15) -> None:
        super().__init__()
        if not 0.0 <= drop_prob < 1.0:
            raise ValueError("drop_prob must be in [0, 1)")
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        mask = torch.empty(
            x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype
        ).bernoulli_(keep)
        return x * mask / keep


class ScaleHead(nn.Module):
    """Predict class-wise log variance from a CAResNet feature map."""

    def __init__(self, channels: int, num_classes: int,
                 min_logvar: float = -8.0, max_logvar: float = 4.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.fc = nn.Linear(channels, num_classes)
        # Start with a modest standard deviation instead of sigma=1.  The
        # head remains learnable but does not swamp logits at initialization.
        nn.init.zeros_(self.fc.weight)
        nn.init.constant_(self.fc.bias, -3.0)
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        pooled = feature_map.mean(dim=-1)
        return self.fc(self.norm(pooled)).clamp(self.min_logvar, self.max_logvar)


class CAResNetUD(nn.Module):
    """CAResNet with nested aleatoric/epistemic sampling and UDNet-style FEM.

    ``forward`` returns only final logits for compatibility with the phase-one
    calibration and platform code.  ``forward_with_uncertainty`` returns the
    complete B->C contract used for training, analysis and export.
    """

    VALID_VARIANTS = {"m0_gap", "m1", "m2", "m3", "m4", "m5"}

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        variant: str = "m5",
        mask_prob: float = 0.15,
        fem_heads: int = 4,
        train_mc_samples: int = 2,
        train_aleatoric_samples: int = 4,
        eval_mc_samples: int = 20,
        eval_aleatoric_samples: int = 8,
        attn_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        variant = variant.lower()
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"unknown CAResNet-UD variant: {variant}")
        self.variant = variant
        self.num_classes = int(num_classes)
        self.train_mc_samples = int(train_mc_samples)
        self.train_aleatoric_samples = int(train_aleatoric_samples)
        self.eval_mc_samples = int(eval_mc_samples)
        self.eval_aleatoric_samples = int(eval_aleatoric_samples)

        # Only the feature extractor is used; its original fc remains outside
        # the forward graph so M1--M5 share one post-gate classifier.
        self.backbone = CAResNet(
            in_channels=in_channels, num_classes=num_classes, head="gap",
            dropout=0.0, length=2048,
        )
        channels = self.backbone.feature_channels
        self.backbone.fc = nn.Identity()
        self.final_head = nn.Linear(channels, num_classes)
        self.scale_head = ScaleHead(channels, num_classes) if self.uses_aleatoric else None
        self.channel_mask = RandomChannelMask(mask_prob)
        self.fem = (
            MultiScaleFEM(channels, num_heads=fem_heads, attn_dropout=attn_dropout)
            if self.uses_fem else None
        )

    @property
    def uses_aleatoric(self) -> bool:
        return self.variant in {"m1", "m3", "m4", "m5"}

    @property
    def uses_epistemic(self) -> bool:
        return self.variant in {"m2", "m3", "m4", "m5"}

    @property
    def uses_fem(self) -> bool:
        return self.variant in {"m4", "m5"}

    def _classify_map(self, feature_map: torch.Tensor) -> torch.Tensor:
        return self.final_head(feature_map.mean(dim=-1))

    def forward_with_uncertainty(
        self,
        x: torch.Tensor,
        mc_samples: int | None = None,
        aleatoric_samples: int | None = None,
    ) -> Dict[str, torch.Tensor]:
        feature = self.backbone.forward_feature_map(x)       # [B,C,T]
        enhanced = self.fem(feature) if self.fem is not None else feature

        default_m = self.train_mc_samples if self.training else self.eval_mc_samples
        default_s = (self.train_aleatoric_samples if self.training
                     else self.eval_aleatoric_samples)
        m_count = max(1, int(mc_samples if mc_samples is not None else default_m))
        s_count = max(1, int(
            aleatoric_samples if aleatoric_samples is not None else default_s
        ))
        if not self.uses_epistemic:
            m_count = 1
        if not self.uses_aleatoric:
            s_count = 1

        means, logvars, sampled_logits, sampled_probs, model_probs = [], [], [], [], []
        for _ in range(m_count):
            fm = self.channel_mask(feature) if self.uses_epistemic else feature
            mean = self._classify_map(fm)
            logvar = self.scale_head(fm) if self.scale_head is not None else torch.zeros_like(mean)
            if self.uses_aleatoric:
                eps = torch.randn(
                    mean.shape[0], s_count, mean.shape[1],
                    device=mean.device, dtype=mean.dtype,
                )
                z = mean[:, None, :] + torch.exp(0.5 * logvar)[:, None, :] * eps
            else:
                z = mean[:, None, :]
            p = z.softmax(dim=-1)
            means.append(mean)
            logvars.append(logvar)
            sampled_logits.append(z)
            sampled_probs.append(p)
            model_probs.append(p.mean(dim=1))

        logits_mc = torch.stack(means, dim=1)                # [B,M,K]
        logvar_mc = torch.stack(logvars, dim=1)              # [B,M,K]
        logits_samples = torch.stack(sampled_logits, dim=1)  # [B,M,S,K]
        probs_samples = torch.stack(sampled_probs, dim=1)    # [B,M,S,K]
        probs_mc = torch.stack(model_probs, dim=1)           # [B,M,K]
        probs_mean = probs_mc.mean(dim=1)

        # Bayesian predictive-entropy decomposition.  The per-model
        # distribution already integrates the aleatoric logit samples.
        aleatoric = categorical_entropy(probs_mc).mean(dim=1)
        total = categorical_entropy(probs_mean)
        epistemic = (total - aleatoric).clamp_min(0.0)
        if not self.uses_aleatoric:
            # M2 has no aleatoric head: all predictive entropy is attributed
            # to model uncertainty.  This keeps U_A + U_E == U_total.
            aleatoric = torch.zeros_like(total)
            epistemic = total
        elif not self.uses_epistemic:
            epistemic = torch.zeros_like(total)

        # H(p)/ln(K) has a fixed, leakage-free [0,1] scale.  For M5 this is
        # equivalent to normalizing U_A + U_E without batch min/max statistics.
        if self.variant == "m5":
            gate = (total / math.log(self.num_classes)).clamp(0.0, 1.0)
        elif self.variant == "m4":
            gate = torch.full_like(total, 0.5)
        else:
            gate = torch.zeros_like(total)
        fused = (1.0 - gate[:, None, None]) * feature + gate[:, None, None] * enhanced
        logits_final = self._classify_map(fused)

        return {
            "logits_final": logits_final,
            "logits_mean": logits_mc.mean(dim=1),
            "logvar": logvar_mc.mean(dim=1),
            "logits_mc": logits_mc,
            "probabilities_mc": probs_mc,
            "logits_samples": logits_samples,
            "probabilities_samples": probs_samples,
            "probabilities_mean": probs_mean,
            "aleatoric_uncertainty": aleatoric,
            "epistemic_uncertainty": epistemic,
            "total_uncertainty": total,
            "gate_weight": gate,
            "feature": feature,
            "enhanced_feature": enhanced,
            "fused_feature": fused,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fast path used by calibration/evaluation when the detailed sampling
        # contract is not requested.  Only M5 needs uncertainty to form logits.
        if self.variant in {"m0_gap", "m1", "m2", "m3"}:
            return self._classify_map(self.backbone.forward_feature_map(x))
        if self.variant == "m4":
            feature = self.backbone.forward_feature_map(x)
            enhanced = self.fem(feature)  # type: ignore[operator]
            return self._classify_map(0.5 * feature + 0.5 * enhanced)
        return self.forward_with_uncertainty(x)["logits_final"]


__all__ = [
    "categorical_entropy", "RandomChannelMask", "ScaleHead", "CAResNetUD",
]

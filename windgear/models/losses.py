"""Joint losses for the CAResNet-UD ablation family."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def caresnet_ud_loss(
    outputs: Dict[str, torch.Tensor],
    target: torch.Tensor,
    *,
    use_aleatoric: bool,
    use_fem: bool,
    lambda_aleatoric: float = 0.25,
    lambda_feature: float = 0.0,
    label_smoothing: float = 0.0,
    class_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """CE after the gate + sampled-logit NLL + optional feature restraint."""
    ce = F.cross_entropy(
        outputs["logits_final"], target, label_smoothing=label_smoothing,
        weight=class_weight,
    )
    aleatoric = ce.new_zeros(())
    if use_aleatoric:
        probs = outputs["probabilities_samples"].mean(dim=(1, 2))
        py = probs.gather(1, target[:, None]).squeeze(1).clamp_min(1e-8)
        aleatoric = -py.log().mean()

    feature_reg = ce.new_zeros(())
    if use_fem and lambda_feature > 0:
        feature_reg = F.mse_loss(
            outputs["enhanced_feature"], outputs["feature"].detach()
        )
    total = ce + float(lambda_aleatoric) * aleatoric + float(lambda_feature) * feature_reg
    return total, {
        "loss": total.detach(),
        "ce": ce.detach(),
        "aleatoric_nll": aleatoric.detach(),
        "feature_reg": feature_reg.detach(),
    }


__all__ = ["caresnet_ud_loss"]

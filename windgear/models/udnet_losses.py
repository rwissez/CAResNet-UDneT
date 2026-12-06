"""Joint reconstruction and diagnosis objectives for UDNet-CAResNet."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gaussian_heteroscedastic_nll(mean: torch.Tensor, logvar: torch.Tensor,
                                  target: torch.Tensor) -> torch.Tensor:
    return (0.5 * torch.exp(-logvar) * (target - mean).square() + 0.5 * logvar).mean()


def laplace_heteroscedastic_nll(mean: torch.Tensor, log_scale: torch.Tensor,
                                 target: torch.Tensor) -> torch.Tensor:
    return (torch.exp(-log_scale) * (target - mean).abs() + log_scale).mean()


def log_spectral_l1(mean: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mean_mag = torch.fft.rfft(mean, dim=-1).abs()
    target_mag = torch.fft.rfft(target, dim=-1).abs()
    return F.l1_loss(torch.log1p(mean_mag), torch.log1p(target_mag))


def udnet_caresnet_loss(outputs: dict, clean: torch.Tensor, target: torch.Tensor,
                         *, likelihood: str = "gaussian",
                         weights: dict | None = None,
                         class_weight: torch.Tensor | None = None,
                         label_smoothing: float = 0.0):
    w = {
        "classification": 1.0,
        "nll": 0.25,
        "time": 0.10,
        "spectral": 0.05,
        **(weights or {}),
    }
    classification = F.cross_entropy(
        outputs["logits"], target, weight=class_weight,
        label_smoothing=label_smoothing,
    )
    supervised = outputs.get("layer_details") or [outputs]
    if likelihood == "gaussian":
        nll = torch.stack([
            gaussian_heteroscedastic_nll(
                layer["reconstruction"], layer["log_aleatoric_var"], clean,
            ) for layer in supervised
        ]).mean()
    elif likelihood == "laplace":
        nll = torch.stack([
            laplace_heteroscedastic_nll(
                layer["reconstruction"], layer["log_aleatoric_scale"], clean,
            ) for layer in supervised
        ]).mean()
    else:
        raise ValueError(f"unsupported reconstruction likelihood: {likelihood}")
    time_loss = F.l1_loss(outputs["reconstruction"], clean)
    spectral = log_spectral_l1(outputs["reconstruction"], clean)
    total = (float(w["classification"]) * classification
             + float(w["nll"]) * nll
             + float(w["time"]) * time_loss
             + float(w["spectral"]) * spectral)
    return total, {
        "loss": total.detach(),
        "classification": classification.detach(),
        "reconstruction_nll": nll.detach(),
        "time": time_loss.detach(),
        "spectral": spectral.detach(),
    }


__all__ = [
    "gaussian_heteroscedastic_nll", "laplace_heteroscedastic_nll",
    "log_spectral_l1", "udnet_caresnet_loss",
]

"""Sampling-point uncertainty estimation for 1-D vibration reconstruction."""
from __future__ import annotations

import torch
import torch.nn as nn


class UEM1d(nn.Module):
    """Predict intermediate reconstruction and point-wise uncertainty.

    Aleatoric variance is heteroscedastic and learned as log variance.
    Epistemic variance is the variance of shared-convolution predictions under
    independent Bernoulli channel masks, matching the UDNet construction.
    """

    def __init__(self, feature_channels: int, signal_channels: int = 1,
                 mask_prob: float = 0.15, min_logvar: float = -8.0,
                 max_logvar: float = 4.0,
                 likelihood: str = "gaussian") -> None:
        super().__init__()
        if not 0.0 <= mask_prob < 1.0:
            raise ValueError("mask_prob must be in [0,1)")
        self.mask_prob = float(mask_prob)
        self.likelihood = str(likelihood).lower()
        if self.likelihood not in {"gaussian", "laplace"}:
            raise ValueError("likelihood must be gaussian or laplace")
        self.min_logvar = float(min_logvar)
        self.max_logvar = float(max_logvar)
        self.reconstruction_head = nn.Conv1d(feature_channels, signal_channels, 3, padding=1)
        self.logvar_head = nn.Conv1d(feature_channels, signal_channels, 3, padding=1)
        self.gate_head = nn.Conv1d(signal_channels, 1, 1)
        nn.init.zeros_(self.logvar_head.weight)
        initial_noise = (-3.0 if self.likelihood == "gaussian"
                         else 0.5 * (-3.0 - torch.log(torch.tensor(2.0)).item()))
        nn.init.constant_(self.logvar_head.bias, initial_noise)
        nn.init.ones_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    def _masked(self, feature: torch.Tensor) -> torch.Tensor:
        if self.mask_prob == 0.0:
            return feature
        keep = 1.0 - self.mask_prob
        mask = torch.empty(
            feature.shape[0], feature.shape[1], 1,
            device=feature.device, dtype=feature.dtype,
        ).bernoulli_(keep)
        return feature * mask / keep

    def forward(self, feature: torch.Tensor, mc_samples: int = 4) -> dict[str, torch.Tensor]:
        if feature.ndim != 3:
            raise ValueError(f"expected [B,C,L], got {tuple(feature.shape)}")
        count = max(1, int(mc_samples))
        samples = torch.stack([
            self.reconstruction_head(self._masked(feature)) for _ in range(count)
        ], dim=1)
        reconstruction = samples.mean(dim=1)
        epistemic_var = (samples.var(dim=1, unbiased=False) if count > 1
                          else torch.zeros_like(reconstruction))
        noise_parameter = self.logvar_head(feature).clamp(self.min_logvar, self.max_logvar)
        if self.likelihood == "gaussian":
            logvar = noise_parameter
            log_scale = 0.5 * logvar
            aleatoric_var = logvar.exp()
        else:
            log_scale = noise_parameter
            logvar = torch.log(torch.tensor(2.0, device=feature.device, dtype=feature.dtype)) + 2.0 * log_scale
            aleatoric_var = logvar.exp()
        total_var = aleatoric_var + epistemic_var
        gate = torch.sigmoid(self.gate_head(torch.log(total_var.clamp_min(1e-8))))
        return {
            "reconstruction": reconstruction,
            "reconstruction_samples": samples,
            "likelihood": self.likelihood,
            "log_aleatoric_var": logvar,
            "log_aleatoric_scale": log_scale,
            "aleatoric_var": aleatoric_var,
            "epistemic_var": epistemic_var,
            "total_var": total_var,
            "gate": gate,
        }


__all__ = ["UEM1d"]

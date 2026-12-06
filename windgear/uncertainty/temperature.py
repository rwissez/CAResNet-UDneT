"""温度缩放（Temperature Scaling）。

思想：把 logits 除以一个标量 T 后再 softmax，T 在独立校准集上通过最小化
负对数似然得到。T > 1 表示原模型过度自信（最常见），T < 1 表示欠自信。

温度缩放不改变 argmax，因此 **不会改变准确率**；它改变的是概率质量分布，
从而改变 ECE / NLL / Brier，也让基于概率的熵更有意义。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """标量温度，``forward`` 返回校准后的 logits。"""

    def __init__(self, init_t: float = 1.0, min_t: float = 0.05,
                 max_t: float = 20.0) -> None:
        super().__init__()
        self.min_t = float(min_t)
        self.max_t = float(max_t)
        self.log_t = nn.Parameter(torch.tensor(float(np.log(init_t))))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_t).clamp(self.min_t, self.max_t)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def extra_repr(self) -> str:
        return f"T={self.temperature.item():.4f}"


def fit_temperature(logits: np.ndarray, labels: np.ndarray,
                    max_iter: int = 200, lr: float = 0.01,
                    min_t: float = 0.05, max_t: float = 20.0,
                    device: str | torch.device = "cpu") -> float:
    """在独立校准集上拟合单个温度，返回 T（float）。"""
    logits_t = torch.as_tensor(logits, dtype=torch.float32, device=device)
    labels_t = torch.as_tensor(labels, dtype=torch.long, device=device)
    scaler = TemperatureScaler(min_t=min_t, max_t=max_t).to(device)
    optimizer = torch.optim.LBFGS([scaler.log_t], lr=lr, max_iter=max_iter,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(scaler(logits_t), labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(scaler.temperature.detach().cpu())


@dataclass
class CalibrationResult:
    temperature: float
    nll_before: float
    nll_after: float
    n_calib: int

    def to_dict(self) -> dict:
        return {
            "temperature": self.temperature,
            "nll_before": self.nll_before,
            "nll_after": self.nll_after,
            "n_calib": self.n_calib,
        }


def calibrate(logits: np.ndarray, labels: np.ndarray, **kwargs) -> CalibrationResult:
    t = fit_temperature(logits, labels, **kwargs)
    nll_before = float(F.cross_entropy(
        torch.as_tensor(logits, dtype=torch.float32),
        torch.as_tensor(labels, dtype=torch.long)).item())
    nll_after = float(F.cross_entropy(
        torch.as_tensor(logits, dtype=torch.float32) / t,
        torch.as_tensor(labels, dtype=torch.long)).item())
    return CalibrationResult(t, nll_before, nll_after, int(len(labels)))

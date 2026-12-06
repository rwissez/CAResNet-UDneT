"""基础 1D-CNN 对照模型。"""
from __future__ import annotations

import torch
import torch.nn as nn


def _cbr(c_in: int, c_out: int, k: int, s: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=k, stride=s,
                  padding=k // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    )


class CNN1D(nn.Module):
    """三层卷积 + 全局平均池化。

    结构刻意保持简单：作为"深度学习到底比传统特征强多少"的基线。
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 5,
                 dropout: float = 0.0, width_mult: float = 1.0,
                 length: int = 2048) -> None:
        super().__init__()
        w = max(1, int(round(width_mult)))
        c1, c2, c3 = 32 * w, 64 * w, 128 * w
        self.features = nn.Sequential(
            _cbr(in_channels, c1, 15, 2),
            nn.MaxPool1d(2),
            _cbr(c1, c2, 7, 2),
            nn.MaxPool1d(2),
            _cbr(c2, c3, 3, 2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(c3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)
        return self.fc(self.dropout(h))

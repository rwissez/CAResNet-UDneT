"""1D-ResNet 对照模型（标准残差结构，无注意力）。"""
from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock1d(nn.Module):
    expansion = 1

    def __init__(self, c_in: int, c_out: int, stride: int = 1,
                 kernel: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride,
                               padding=kernel // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, stride=1,
                               padding=kernel // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or c_in != c_out:
            self.downsample = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm1d(c_out),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet1D(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 5,
                 dropout: float = 0.0, width_mult: float = 1.0,
                 length: int = 2048, blocks: tuple = (2, 2, 2)) -> None:
        super().__init__()
        w = max(1, int(round(width_mult)))
        widths = [64 * w, 128 * w, 256 * w]
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64 * w, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(64 * w),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        layers = []
        c_in = 64 * w
        for i, (c_out, n) in enumerate(zip(widths, blocks)):
            for b in range(n):
                stride = 2 if (b == 0) else 1
                layers.append(BasicBlock1d(c_in, c_out, stride))
                c_in = c_out
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(self.stem(x))
        h = self.pool(h).flatten(1)
        return self.fc(self.dropout(h))

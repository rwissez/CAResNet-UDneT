"""CAResNet（Channel-Attention ResNet）PyTorch 复现。

对应官方 TensorFlow 实现 ``src/main - res-eca.py``，逐层对照如下：

    TF (main - res-eca.py)                        本文件
    ------------------------------------------------------------------
    Reshape((L, 1))                              输入 [B, 1, L]
    gen_block_down_1(32, 5, 2)                   Conv1d(1, 32, 5, stride=2)
    gen_block_down_1(16, 5, 2)                   Conv1d(32, 16, 5, stride=2)
    modified_Resnet_eca(16) x2                   ResECA(16) x2
    gen_block_down(8, 5, 2) / (16, 5, 2)         Conv1d(16, 8, 5, 2) / Conv1d(8, 16, 5, 2)
    modified_Resnet_eca(16) x2                   ResECA(16) x2
    gen_block_down(32, 5, 2) / (64, 5, 2)        Conv1d(16, 32, 5, 2) / Conv1d(32, 64, 5, 2)
    modified_Resnet_eca(64) x2                   ResECA(64) x2
    Flatten + Dense(4)                           Flatten + Linear(classes)

三处必须说明的"官方实现事实"，也是复现时最容易出错的地方：

1. ``modified_Resnet_eca`` 的残差是 **通道拼接**（Concatenate），不是相加。
   因此每过一个 block 通道数增加 n_filters，而不是保持不变。
2. ECA 的激活函数是 **ReLU**，不是 ECA-Net 论文里的 Sigmoid；官方代码如此。
3. 官方 ``InstanceNormalization(axis=-1)`` 实际是在**通道维**上做归一化
   （对每个时间步跨通道求均值方差），等价于对 [B,T,C] 做 LayerNorm。
   本实现用 ``nn.LayerNorm(channels)`` 精确对应，而不是 ``nn.InstanceNorm1d``。

另外修复了官方代码的一个 bug：``Dense(4, activation='softmax')`` 配
``CategoricalCrossentropy(from_logits=True)`` 会对已经 softmax 的概率再算一次
log_softmax。这会让概率分布被"压平"，温度缩放失去意义。本实现输出 **logits**，
softmax 只在不确定性模块中显式执行。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def eca_kernel_size(channels: int, b: int = 1, gamma: int = 2) -> int:
    """与官方 eca_block_1 完全一致的核长计算。"""
    k = int(abs((math.log2(channels) + b) / gamma))
    return k if k % 2 else k + 1


class ChannelNorm(nn.Module):
    """官方 InstanceNormalization(axis=-1) 的等价实现：跨通道归一化。"""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, T]
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ECA(nn.Module):
    """Efficient Channel Attention（官方版：GAP → Conv1d(C→C) → ReLU）。"""

    def __init__(self, channels: int, b: int = 1, gamma: int = 2) -> None:
        super().__init__()
        self.k = eca_kernel_size(channels, b, gamma)
        self.conv = nn.Conv1d(1, 1, kernel_size=self.k,
                              padding=self.k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, C, T]
        y = x.mean(dim=2)                       # [B, C]  GAP
        y = y.unsqueeze(1)                      # [B, 1, C]  通道序列
        y = self.conv(y)                        # [B, 1, C]  跨通道 1D 卷积
        y = F.relu(y)                           # 官方为 ReLU
        return x * y.transpose(1, 2)            # [B, C, 1] 广播到时间维


class ResECABlock(nn.Module):
    """modified_Resnet_eca：两层 Conv + ECA，再与输入做通道拼接。"""

    def __init__(self, c_in: int, n_filters: int, kernel: int = 5,
                 use_eca: bool = True, norm: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, n_filters, kernel, padding=kernel // 2)
        self.n1 = ChannelNorm(n_filters) if norm else nn.Identity()
        self.conv2 = nn.Conv1d(n_filters, n_filters, kernel, padding=kernel // 2)
        self.n2 = ChannelNorm(n_filters) if norm else nn.Identity()
        self.eca = ECA(n_filters) if use_eca else nn.Identity()
        self.n3 = ChannelNorm(n_filters) if norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = F.relu(self.n1(self.conv1(x)))
        g = self.n2(self.conv2(g))
        g = self.n3(self.eca(g))
        return torch.cat([g, x], dim=1)          # 通道维拼接（官方行为）


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int = 5,
                 stride: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel, stride=stride,
                              padding=kernel // 2)
        self.norm = ChannelNorm(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.conv(x)))


class CAResNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 5,
                 dropout: float = 0.0, width_mult: float = 1.0,
                 head: str = "flatten", use_eca: bool = True,
                 length: int = 2048) -> None:
        super().__init__()
        w = max(1, int(round(width_mult)))
        c = lambda v: int(round(v * w))  # noqa: E731

        self.stem = nn.Sequential(
            ConvBlock(in_channels, c(32), 5, 2),
            ConvBlock(c(32), c(16), 5, 2),
        )
        self.stage1 = nn.Sequential(
            ResECABlock(c(16), c(16), 5, use_eca),
            ResECABlock(c(32), c(16), 5, use_eca),
        )
        self.stage2 = nn.Sequential(
            ConvBlock(c(48), c(8), 5, 2),
            ConvBlock(c(8), c(16), 5, 2),
            ResECABlock(c(16), c(16), 5, use_eca),
            ResECABlock(c(32), c(16), 5, use_eca),
        )
        self.stage3 = nn.Sequential(
            ConvBlock(c(48), c(32), 5, 2),
            ConvBlock(c(32), c(64), 5, 2),
            ResECABlock(c(64), c(64), 5, use_eca),
            ResECABlock(c(128), c(64), 5, use_eca),
        )

        self.feature_channels = c(192)

        self.head = head
        # 三个 stage 的通道拼接结果为 48 / 48 / 192（官方行为，见模块 docstring）
        if head == "flatten":
            feat_dim = self.feature_channels * self._flatten_len(length)
        elif head == "gap":
            feat_dim = self.feature_channels
        else:
            raise ValueError(f"未知 head: {head}")

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(feat_dim, num_classes)

    @staticmethod
    def _flatten_len(length: int) -> int:
        n = length
        # stem 2 次 + stage2 前 2 次 + stage3 前 2 次，共 6 次 stride=2
        for _ in range(6):
            n = n // 2
        return max(1, n)

    def forward_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        """返回分类头之前的时序特征 ``[B, 192, T]``。

        这是 CAResNet-UD 接入不确定性头、FEM 和特征门控的位置。保留单独
        接口可避免钩子依赖，也不会改变原 CAResNet 的前向行为。
        """
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return h

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.forward_feature_map(x)
        if self.head == "gap":
            h = h.mean(dim=2)
        else:
            h = h.flatten(1)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.forward_features(x))
        return self.fc(h)

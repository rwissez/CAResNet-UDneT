"""UDNet-inspired feature enhancement for 1-D CAResNet features.

The source paper keeps the query at full temporal resolution, applies 1-D
convolutions to query/key (trend-aware projection), and pools key/value at
four scales.  Consequently every branch already returns length ``T``; no
interpolation of the attention output is required.

The paper specifies pooling kernel/stride scales 1..4 but does not publish
all implementation hyperparameters.  ``num_heads`` and the final 1x1
bottleneck are therefore explicit project adaptation parameters.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from windgear.models.caresnet import ChannelNorm


class TrendPoolingAttention1d(nn.Module):
    """One trend-aware pooling-attention branch.

    Input/output shape: ``[B, C, T]``.  Q and K use local Conv1d projections;
    K and V are average-pooled with the branch scale before attention.
    """

    def __init__(self, channels: int, num_heads: int = 4, pool_scale: int = 1,
                 trend_kernel: int = 3, attn_dropout: float = 0.0) -> None:
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        if pool_scale < 1:
            raise ValueError("pool_scale must be >= 1")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.pool_scale = pool_scale
        pad = trend_kernel // 2
        self.q_proj = nn.Conv1d(channels, channels, trend_kernel, padding=pad)
        self.k_proj = nn.Conv1d(channels, channels, trend_kernel, padding=pad)
        self.v_proj = nn.Conv1d(channels, channels, 1)
        self.out_proj = nn.Conv1d(channels, channels, 1)
        self.attn_dropout = float(attn_dropout)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool_scale == 1:
            return x
        # ceil_mode keeps the tail instead of silently discarding it.
        return F.avg_pool1d(
            x, kernel_size=self.pool_scale, stride=self.pool_scale,
            ceil_mode=True, count_include_pad=False,
        )

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, _, t = x.shape
        return x.view(b, self.num_heads, self.head_dim, t).transpose(2, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self._heads(self.q_proj(x))                  # [B,H,T,D]
        k = self._heads(self._pool(self.k_proj(x)))      # [B,H,Tk,D]
        v = self._heads(self._pool(self.v_proj(x)))      # [B,H,Tk,D]
        # PyTorch selects Flash/Memory-Efficient attention on supported CUDA
        # devices, avoiding materialization of the full T-by-T score matrix.
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )                                                # [B,H,T,D]
        b, _, t, _ = out.shape
        out = out.transpose(2, 3).contiguous().view(b, self.channels, t)
        return self.out_proj(out)


class MultiScaleFEM(nn.Module):
    """Four-scale pooling-attention FEM followed by a 4C -> C bottleneck.

    The project uses a near-zero-initialized residual correction ``E = F + delta``.
    This is a documented stabilization adaptation: M4/M5 start from the
    CAResNet representation instead of replacing it with random FEM features.
    """

    def __init__(self, channels: int, num_heads: int = 4,
                 scales: tuple[int, ...] = (1, 2, 3, 4),
                 trend_kernel: int = 3, attn_dropout: float = 0.0,
                 residual: bool = True) -> None:
        super().__init__()
        if tuple(scales) != (1, 2, 3, 4):
            raise ValueError("the paper-aligned FEM uses exactly scales (1,2,3,4)")
        self.scales = tuple(scales)
        self.residual = bool(residual)
        self.branches = nn.ModuleList([
            TrendPoolingAttention1d(
                channels, num_heads=num_heads, pool_scale=scale,
                trend_kernel=trend_kernel, attn_dropout=attn_dropout,
            )
            for scale in self.scales
        ])
        self.bottleneck = nn.Sequential(
            nn.Conv1d(channels * len(self.scales), channels, kernel_size=1),
            ChannelNorm(channels),
            nn.GELU(),
        )
        if self.residual:
            nn.init.normal_(self.bottleneck[0].weight, mean=0.0, std=1e-3)
        else:
            nn.init.xavier_uniform_(self.bottleneck[0].weight)
        nn.init.zeros_(self.bottleneck[0].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enhanced = [branch(x) for branch in self.branches]
        correction = self.bottleneck(torch.cat(enhanced, dim=1))
        out = x + correction if self.residual else correction
        if out.shape != x.shape:
            raise RuntimeError(f"FEM shape mismatch: {tuple(x.shape)} -> {tuple(out.shape)}")
        return out


__all__ = ["TrendPoolingAttention1d", "MultiScaleFEM"]

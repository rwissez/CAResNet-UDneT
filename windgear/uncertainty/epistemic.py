"""认知不确定性（epistemic）估计：MC Dropout 与 深度集成。

对应 UDNet（TNSRE 2023）的做法：总不确定性 = 认知 + 偶然，且二者要分开用。
UDNet 用 T 次随机前向的方差近似认知不确定性；这里在分类任务上换成更标准的
**互信息（mutual information）分解**：

    H_total   = H( mean_t p_t )              # 总不确定性（预测熵）
    H_alea    = mean_t H( p_t )              # 偶然不确定性（数据噪声）
    H_epi     = H_total - H_alea  >= 0       # 认知不确定性（模型/参数）

为什么这件事值得做
------------------
* 偶然不确定性高 → 样本本身模糊，标注/传感器噪声大，**复核也未必能救**；
* 认知不确定性高 → 模型没见过这类样本（如新转速、新工况），
  **应当触发告警 / 补充训练数据**，而不是简单丢给人工。
两者的处置策略不同，所以需要拆开。

两种估计器
----------
1. ``mc_dropout_probs``：推理时保持 dropout 开启，做 T 次前向。
   本项目模型只有 head 处一层 dropout（p=0.1），认知信号偏弱，
   适合作为"零成本基线"。
2. ``ensemble_probs``：直接复用同一模型不同随机种子的 3 个 checkpoint，
   等价于 Deep Ensemble。无需额外训练，认知估计更可靠。
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from windgear.uncertainty.scores import entropy_from_probs, softmax_np


def enable_mc_dropout(model: nn.Module) -> int:
    """只打开 Dropout，保持 BatchNorm 为 eval（否则 running stats 会被污染）。"""
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.AlphaDropout)):
            m.train()
            n += 1
    return n


def disable_mc_dropout(model: nn.Module) -> None:
    model.eval()


@torch.no_grad()
def mc_dropout_probs(model: nn.Module, x: torch.Tensor, temperature: float = 1.0,
                     n_samples: int = 20) -> np.ndarray:
    """返回 [T, N, C] 的概率样本（每个 dropout mask 一组）。"""
    was_training = model.training
    enable_mc_dropout(model)
    outs = []
    for _ in range(n_samples):
        logits = model(x).float()
        outs.append(softmax_np(logits.cpu().numpy(), temperature))
    if not was_training:
        model.eval()
    return np.stack(outs, axis=0)


def decompose(p_samples: np.ndarray) -> Dict[str, np.ndarray]:
    """[T, N, C] 概率样本 → 均值概率 + 不确定性分解。"""
    p_mean = p_samples.mean(axis=0)
    p_mean = p_mean / np.clip(p_mean.sum(axis=1, keepdims=True), 1e-12, None)
    h_total = entropy_from_probs(p_mean)
    h_alea = np.mean([entropy_from_probs(p) for p in p_samples], axis=0)
    h_epi = np.clip(h_total - h_alea, 0.0, None)
    return {
        "probs": p_mean,
        "total": h_total,
        "aleatoric": h_alea,
        "epistemic": h_epi,
        "pred": p_mean.argmax(axis=1),
    }


def ensemble_probs(prob_list: Sequence[np.ndarray]) -> np.ndarray:
    """多模型概率 → [M, N, C]。prob_list 里每个元素是 [N, C]。"""
    return np.stack(list(prob_list), axis=0)


def summarize(dec: Dict[str, np.ndarray], y: np.ndarray,
              ood_mask: np.ndarray | None = None) -> Dict[str, float]:
    """给一组分解结果算"错误排序能力"和（可选）"OOD 检测能力"。"""
    from windgear.uncertainty.metrics import auroc_error

    correct = (dec["pred"] == y).astype(int)
    out = {
        "accuracy": float(correct.mean()),
        "auroc_total": auroc_error(dec["total"], correct),
        "auroc_aleatoric": auroc_error(dec["aleatoric"], correct),
        "auroc_epistemic": auroc_error(dec["epistemic"], correct),
        "mean_total": float(dec["total"].mean()),
        "mean_aleatoric": float(dec["aleatoric"].mean()),
        "mean_epistemic": float(dec["epistemic"].mean()),
    }
    if ood_mask is not None:
        from sklearn.metrics import roc_auc_score

        m = ood_mask.astype(int)
        out.update({
            "ood_auroc_total": float(roc_auc_score(m, dec["total"])),
            "ood_auroc_aleatoric": float(roc_auc_score(m, dec["aleatoric"])),
            "ood_auroc_epistemic": float(roc_auc_score(m, dec["epistemic"])),
        })
    return out

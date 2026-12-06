"""从 logits 计算概率与不确定性分数。

统一约定：所有对外的不确定性分数 **越大越不确定**，方便统一用
"score <= 阈值 → 自动接受" 的决策规则。
"""
from __future__ import annotations

import numpy as np

UNCERTAINTY_METHODS = ("entropy", "msp", "margin", "energy")


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(max(temperature, 1e-6))
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def log_softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(max(temperature, 1e-6))
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def entropy_from_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """预测熵（自然对数，单位 nats）。"""
    p = np.clip(probs, eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1)


def normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """除以 ln(K)，映射到 [0,1]，便于跨类别数比较。"""
    k = probs.shape[-1]
    return entropy_from_probs(probs) / np.log(k) if k > 1 else np.zeros(len(probs))


def msp_from_probs(probs: np.ndarray) -> np.ndarray:
    """最大 softmax 概率（置信度，越大越确定）。"""
    return probs.max(axis=-1)


def margin_from_probs(probs: np.ndarray) -> np.ndarray:
    """top1 与 top2 的差值（置信度）。"""
    if probs.shape[-1] < 2:
        return probs.max(axis=-1)
    part = np.partition(probs, -2, axis=-1)
    return part[..., -1] - part[..., -2]


def energy_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Energy score = -T * logsumexp(logits / T)（越大越不确定）。"""
    z = np.asarray(logits, dtype=np.float64) / float(max(temperature, 1e-6))
    m = z.max(axis=-1, keepdims=True)
    lse = m[..., 0] + np.log(np.exp(z - m).sum(axis=-1))
    return -lse


def uncertainty_score(probs: np.ndarray, method: str = "entropy",
                      logits: np.ndarray | None = None,
                      temperature: float = 1.0) -> np.ndarray:
    """统一到"越大越不确定"。"""
    method = method.lower()
    if method == "entropy":
        return entropy_from_probs(probs)
    if method == "msp":
        return 1.0 - msp_from_probs(probs)
    if method == "margin":
        return 1.0 - margin_from_probs(probs)
    if method == "energy":
        if logits is None:
            # 由概率近似能量：-log p_max 与能量单调相关
            return -np.log(np.clip(probs.max(axis=-1), 1e-12, 1.0))
        return energy_from_logits(logits, temperature)
    raise ValueError(f"未知不确定性方法: {method}，可选 {UNCERTAINTY_METHODS}")

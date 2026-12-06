"""阈值选择与拒绝诊断决策。

工程含义：不确定性分数 <= 阈值 → 自动接受；否则 → 转人工复核。
阈值只能在 **校准集** 上选，然后在测试集上验证，否则就是自欺欺人。
"""
from __future__ import annotations

from typing import Dict

import numpy as np

DECISION_ACCEPT = "可信诊断"
DECISION_REVIEW = "建议人工复核"


def select_threshold(scores: np.ndarray, correct: np.ndarray,
                     mode: str = "coverage",
                     target_coverage: float = 0.80,
                     target_risk: float = 0.05,
                     min_coverage: float = 0.50,
                     confidence_z: float = 1.64,
                     fixed: float = 0.5) -> Dict[str, object]:
    """在校准集上选阈值。

    mode="coverage" : 接受比例固定在 target_coverage（阈值取分位数）
    mode="risk"     : 在"接受集风险上界 <= target_risk"的前提下最大化覆盖率，
                      用二项分布正态近似上界，偏保守
    mode="hybrid"   : 优先接近 target_coverage，同时检查风险上界；若无可行解，
                      保留最低覆盖率并显式标记 risk_violation，避免悄悄全拒
    mode="fixed"    : 直接用给定阈值
    """
    scores = np.asarray(scores, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    n = len(scores)
    info: Dict[str, object] = {"mode": mode, "n_calib": n, "fallback": False}

    if mode == "fixed":
        tau = float(fixed)
    elif mode == "coverage":
        tau = float(np.quantile(scores, np.clip(target_coverage, 0.0, 1.0)))
    elif mode in {"risk", "hybrid"}:
        order = np.argsort(scores, kind="mergesort")
        s_sorted = scores[order]
        c_sorted = correct[order]
        k = np.arange(1, n + 1)
        risk = 1.0 - np.cumsum(c_sorted) / k
        ub = risk + confidence_z * np.sqrt(np.maximum(risk * (1 - risk), 0) / k)
        if mode == "risk":
            ok = np.where(ub <= target_risk)[0]
            if len(ok) == 0:
                tau = float(scores.min()) - 1e-6  # 一个都不接受
                info["fallback"] = True
            else:
                best = int(ok[-1])
                tau = float(s_sorted[best])
        else:
            min_k = max(1, int(np.ceil(np.clip(min_coverage, 0.0, 1.0) * n)))
            target_k = max(min_k, int(round(np.clip(target_coverage, 0.0, 1.0) * n)))
            feasible = np.where((k >= min_k) & (k <= target_k) & (ub <= target_risk))[0]
            if len(feasible):
                best = int(feasible[-1])
                info["risk_violation"] = False
            else:
                # Risk target cannot be met at a usable coverage.  Do not
                # disguise this as success by rejecting almost everything.
                best = min(target_k, n) - 1
                info["fallback"] = True
                info["risk_violation"] = True
            tau = float(s_sorted[best])
        info["target_risk"] = target_risk
        info["min_coverage"] = min_coverage
        info["confidence_z"] = confidence_z
    else:
        raise ValueError(f"未知阈值模式: {mode}")

    accept = scores <= tau
    info.update({
        "threshold": tau,
        "calib_coverage": float(accept.mean()) if n else 0.0,
        "calib_risk": float(1.0 - correct[accept].mean()) if accept.any() else float("nan"),
        "target_coverage": target_coverage,
    })
    return info


def apply_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    """返回布尔数组：True = 自动接受，False = 建议人工复核。"""
    return np.asarray(scores) <= float(threshold)


def decision_labels(accept: np.ndarray) -> np.ndarray:
    return np.where(accept, DECISION_ACCEPT, DECISION_REVIEW)

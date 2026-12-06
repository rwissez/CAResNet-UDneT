"""评价指标：分类、概率校准、不确定性排序能力、风险—覆盖率。"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# 分类
# --------------------------------------------------------------------------- #
def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     num_classes: int | None = None) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    k = num_classes or int(max(y_true.max(), y_pred.max())) + 1
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           num_classes: int | None = None) -> Dict[str, object]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, num_classes)
    k = cm.shape[0]
    acc = float(np.trace(cm) / max(cm.sum(), 1))

    f1s, precs, recs, supports = [], [], [], []
    for c in range(k):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        f1s.append(f1)
        precs.append(prec)
        recs.append(rec)
        supports.append(int(cm[c, :].sum()))
    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1s)),
        "weighted_f1": float(np.average(f1s, weights=supports)) if sum(supports) else 0.0,
        "per_class_f1": f1s,
        "per_class_precision": precs,
        "per_class_recall": recs,
        "support": supports,
        "confusion_matrix": cm,
        "n": int(len(y_true)),
    }


# --------------------------------------------------------------------------- #
# 概率质量
# --------------------------------------------------------------------------- #
def nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], _EPS, 1.0)
    return float(-np.mean(np.log(p)))


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def reliability_bins(probs: np.ndarray, y: np.ndarray, bins: int = 15,
                     adaptive: bool = False) -> Dict[str, np.ndarray]:
    """返回每个 bin 的 (平均置信度, 准确率, 样本数, 权重)。"""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)

    if adaptive:
        order = np.argsort(conf)
        chunks = np.array_split(order, bins)
        idx_groups = [c for c in chunks if len(c) > 0]
    else:
        edges = np.linspace(0.0, 1.0, bins + 1)
        idx_groups = []
        for i in range(bins):
            lo, hi = edges[i], edges[i + 1]
            if i == bins - 1:
                sel = np.where((conf >= lo) & (conf <= hi))[0]
            else:
                sel = np.where((conf >= lo) & (conf < hi))[0]
            idx_groups.append(sel)

    out = {"conf": [], "acc": [], "count": [], "weight": []}
    n = len(y)
    for idx in idx_groups:
        if len(idx) == 0:
            continue
        out["conf"].append(float(conf[idx].mean()))
        out["acc"].append(float(correct[idx].mean()))
        out["count"].append(int(len(idx)))
        out["weight"].append(float(len(idx) / n))
    return {k: np.asarray(v) for k, v in out.items()}


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15,
        adaptive: bool = False) -> float:
    b = reliability_bins(probs, y, bins, adaptive)
    if len(b["conf"]) == 0:
        return float("nan")
    return float(np.sum(b["weight"] * np.abs(b["conf"] - b["acc"])))


def mce(probs: np.ndarray, y: np.ndarray, bins: int = 15,
        adaptive: bool = False) -> float:
    b = reliability_bins(probs, y, bins, adaptive)
    if len(b["conf"]) == 0:
        return float("nan")
    return float(np.max(np.abs(b["conf"] - b["acc"])))


def calibration_metrics(probs: np.ndarray, y: np.ndarray,
                        bins: int = 15, adaptive_bins: int = 10) -> Dict[str, float]:
    return {
        "nll": nll(probs, y),
        "brier": brier(probs, y),
        "ece": ece(probs, y, bins, adaptive=False),
        "mce": mce(probs, y, bins, adaptive=False),
        "ece_adaptive": ece(probs, y, adaptive_bins, adaptive=True),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "mean_entropy": float(-(np.clip(probs, _EPS, 1) *
                                np.log(np.clip(probs, _EPS, 1))).sum(axis=1).mean()),
    }


# --------------------------------------------------------------------------- #
# 不确定性排序能力
# --------------------------------------------------------------------------- #
def auroc_error(uncertainty: np.ndarray, correct: np.ndarray) -> float:
    """不确定性区分"预测错误样本"的 AUROC（越高越好，0.5 = 随机）。"""
    from sklearn.metrics import roc_auc_score

    err = 1 - np.asarray(correct, dtype=int)
    if err.min() == err.max():
        return float("nan")
    return float(roc_auc_score(err, uncertainty))


def auprc_error(uncertainty: np.ndarray, correct: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    err = 1 - np.asarray(correct, dtype=int)
    if err.sum() == 0:
        return float("nan")
    return float(average_precision_score(err, uncertainty))


def risk_coverage_curve(uncertainty: np.ndarray, correct: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """按不确定性升序接受样本，返回 (coverage, risk)。risk = 1 - 接受集准确率。"""
    u = np.asarray(uncertainty, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    order = np.argsort(u, kind="mergesort")
    c = c[order]
    n = len(c)
    k = np.arange(1, n + 1)
    coverage = k / n
    risk = 1.0 - np.cumsum(c) / k
    return coverage, risk


def aurc(uncertainty: np.ndarray, correct: np.ndarray) -> float:
    """风险—覆盖率曲线下面积（越低越好）。"""
    _, risk = risk_coverage_curve(uncertainty, correct)
    return float(np.mean(risk))


def risk_at_coverages(uncertainty: np.ndarray, correct: np.ndarray,
                      coverages: Iterable[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
                      ) -> Dict[str, float]:
    coverage, risk = risk_coverage_curve(uncertainty, correct)
    out = {}
    for cov in coverages:
        i = int(np.clip(round(cov * len(coverage)) - 1, 0, len(coverage) - 1))
        out[f"risk@{int(round(cov * 100))}%"] = float(risk[i])
        out[f"acc@{int(round(cov * 100))}%"] = float(1.0 - risk[i])
    return out


def selective_metrics(uncertainty: np.ndarray, correct: np.ndarray,
                      threshold: float) -> Dict[str, float]:
    accept = np.asarray(uncertainty) <= threshold
    n = len(correct)
    n_acc = int(accept.sum())
    if n_acc == 0:
        return {"coverage": 0.0, "selective_risk": float("nan"),
                "selective_accuracy": float("nan"), "n_accepted": 0}
    acc = np.asarray(correct, dtype=float)[accept]
    return {
        "coverage": float(n_acc / n),
        "selective_risk": float(1.0 - acc.mean()),
        "selective_accuracy": float(acc.mean()),
        "n_accepted": n_acc,
    }

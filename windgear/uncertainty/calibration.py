"""校准方法集合：NLL 温度缩放之外，增加"直接最小化 ECE"的校准。

动机来自两篇参考文献：

* Nature Biotechnology (2025) DPA-TISR：作者指出贝叶斯网络天然过度自信，
  用 ``L = L_NLL + α·(ECE + k·mean_conf)`` 做迭代微调，ECE 可降 5–10 倍；
  其中 ``k`` 通过线性搜索 + 抛物线拟合确定。本文把这个思想搬到**后处理校准**上：
  不去微调网络，而是直接在标量 / 逐类偏置上搜索使 ECE 最小的参数。
* UDNet (TNSRE 2023)：把不确定性显式建模并用于下游决策，
  对应本项目"校准后的概率必须能支撑阈值决策"的诉求。

为什么仅用 NLL 拟合温度可能不够
--------------------------------
NLL 是 Proper Scoring Rule，优化它通常也改善校准，但它对"分箱后的系统性偏差"
不敏感；当校准集与测试集难度略有差异时，NLL 最优的 T 可能让 ECE 变差
（本项目 9 次运行里有 2 次出现）。直接以 ECE 为目标可以得到 ECE 更稳的校准，
代价是 ECE 是分箱统计量、在有限样本上更容易过拟合，因此需要：

1. 在**校准集**上拟合，在**测试集**上评估（本项目始终如此）；
2. 同时报告 NLL，避免"ECE 降了但概率变差"的假象；
3. 使用比评估时更细的分箱做拟合，降低分箱噪声。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from windgear.uncertainty.scores import softmax_np


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, None)
    return float(-np.log(p).mean())


def _ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    ece = 0.0
    n = len(y)
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


@dataclass
class Calibrator:
    """logits -> probs 的可复用校准器：``softmax(logits / T + b)``。"""

    temperature: float = 1.0
    bias: Optional[np.ndarray] = None
    method: str = "identity"

    def probs(self, logits: np.ndarray) -> np.ndarray:
        z = logits / self.temperature
        if self.bias is not None:
            z = z + self.bias[None, :]
        return softmax_np(z, 1.0)

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "temperature": float(self.temperature),
            "bias": None if self.bias is None else self.bias.tolist(),
        }


# --------------------------------------------------------------------------- #
# 1) 现用方法：NLL 温度缩放（保留，作为基线）
# --------------------------------------------------------------------------- #
def fit_temperature_nll(logits: np.ndarray, y: np.ndarray) -> Calibrator:
    from windgear.uncertainty.temperature import fit_temperature

    return Calibrator(temperature=float(fit_temperature(logits, y)),
                      method="temperature_NLL")


# --------------------------------------------------------------------------- #
# 2) 直接最小化 ECE 的温度
# --------------------------------------------------------------------------- #
def fit_temperature_ece(logits: np.ndarray, y: np.ndarray,
                        bins: int = 20, t_min: float = 0.05,
                        t_max: float = 10.0, n_grid: int = 200,
                        refinement: int = 2) -> Calibrator:
    """网格 + 局部细化，选使（校准集）ECE 最小的温度。

    分箱数默认 20（评估用 15），让目标函数更平滑、减少“正好卡在箱边界”的偶然性。
    """
    grid = np.geomspace(t_min, t_max, n_grid)
    eces = np.array([_ece(softmax_np(logits, t), y, bins) for t in grid])
    best = float(grid[int(eces.argmin())])
    # 在最优格点附近做两轮细化
    lo, hi = np.log(t_min), np.log(t_max)
    span = (hi - lo) / (n_grid - 1)
    for _ in range(refinement):
        cand = np.geomspace(max(t_min, best * np.exp(-span)),
                            min(t_max, best * np.exp(span)), 21)
        vals = np.array([_ece(softmax_np(logits, t), y, bins) for t in cand])
        best = float(cand[int(vals.argmin())])
        span *= 0.2
    return Calibrator(temperature=best, method="temperature_ECE")


# --------------------------------------------------------------------------- #
# 3) 逐类偏置 + 温度（bias-corrected temperature scaling, BCTS）
# --------------------------------------------------------------------------- #
def fit_bcts(logits: np.ndarray, y: np.ndarray, bins: int = 20,
             n_sweeps: int = 3, t_grid: int = 60,
             b_grid: int = 21, b_range: float = 1.0,
             objective: str = "ece") -> Calibrator:
    """坐标下降：交替优化全局温度 T 与逐类偏置 b_c。

    objective="ece" 直接最小化校准集 ECE；"nll" 则退化为 NLL 版 BCTS。
    逐类偏置可以纠正“某些类别系统性偏保守/偏激进”的问题，
    这是单一标量 T 做不到的，也是本项目类别不平衡时最可能出现的情形。
    """
    n_classes = logits.shape[1]
    bias = np.zeros(n_classes, dtype=np.float64)
    T = 1.0

    def score(z: np.ndarray) -> float:
        p = softmax_np(z, 1.0)
        return _ece(p, y, bins) if objective == "ece" else _nll(p, y)

    # 先定温度
    ts = np.geomspace(0.1, 10.0, t_grid)
    vals = [score(logits / t) for t in ts]
    T = float(ts[int(np.argmin(vals))])

    b_offsets = np.linspace(-b_range, b_range, b_grid)
    for _ in range(n_sweeps):
        for c in range(n_classes):
            base = logits / T + bias[None, :]
            cur = score(base)
            best_c, best_val = float(bias[c]), cur
            for off in b_offsets:
                cand = base.copy()
                cand[:, c] += off
                val = score(cand)
                if val < best_val - 1e-9:
                    best_val, best_c = val, float(bias[c] + off)
            bias[c] = best_c
        # 再更新温度
        base_bias = bias[None, :]
        vals = [score(logits / t + base_bias) for t in ts]
        T = float(ts[int(np.argmin(vals))])

    return Calibrator(temperature=T, bias=bias.copy(), method=f"BCTS_{objective}")


# --------------------------------------------------------------------------- #
# 4) 统一评估
# --------------------------------------------------------------------------- #
def evaluate_calibrator(cal: Calibrator, logits: np.ndarray, y: np.ndarray,
                        bins: int = 15) -> Dict[str, float]:
    p = cal.probs(logits)
    return {
        "accuracy": float((p.argmax(axis=1) == y).mean()),
        "ece": _ece(p, y, bins),
        "nll": _nll(p, y),
        "brier": float(np.mean(np.sum(p ** 2, axis=1) - 2 * p[np.arange(len(y)), y] + 1)),
        "mean_confidence": float(p.max(axis=1).mean()),
    }


def compare_calibrators(calib_logits: np.ndarray, calib_y: np.ndarray,
                        test_logits: np.ndarray, test_y: np.ndarray,
                        bins: int = 15,
                        ood_logits: Optional[np.ndarray] = None,
                        ood_y: Optional[np.ndarray] = None):
    """在 calib 上拟合四种校准器，在 calib/test（可选 ood）上分别评估。"""
    cals = {
        "identity": Calibrator(1.0, None, "identity"),
        "temperature_NLL": fit_temperature_nll(calib_logits, calib_y),
        "temperature_ECE": fit_temperature_ece(calib_logits, calib_y),
        "BCTS_NLL": fit_bcts(calib_logits, calib_y, objective="nll"),
        "BCTS_ECE": fit_bcts(calib_logits, calib_y, objective="ece"),
    }
    out = {}
    for name, cal in cals.items():
        out[name] = {
            "calib": evaluate_calibrator(cal, calib_logits, calib_y, bins),
            "test": evaluate_calibrator(cal, test_logits, test_y, bins),
        }
        if ood_logits is not None and ood_y is not None:
            out[name]["ood"] = evaluate_calibrator(cal, ood_logits, ood_y, bins)
    return out, cals

"""统一推理接口（平台组只需依赖这一个类）。

对应项目文档中约定的三段接口：

    模型 -> {"logits", "predictions"}
    不确定性 -> {"probabilities", "entropy", "msp", "decision"}
    平台 -> 波形 + 类别 + 概率 + 不确定性 + 复核建议

平台不需要知道内部是 CNN、ResNet 还是 CAResNet。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from windgear import CLASS_NAMES, CLASS_NAMES_ZH
from windgear.config import resolve_device
from windgear.data.mat_io import load_signal
from windgear.data.windowing import make_windows
from windgear.train import load_model_from_checkpoint
from windgear.models.caresnet_ud import CAResNetUD
from windgear.uncertainty.decision import DECISION_ACCEPT, DECISION_REVIEW
from windgear.uncertainty.scores import (
    softmax_np, entropy_from_probs, msp_from_probs, margin_from_probs,
    uncertainty_score,
)

logger = logging.getLogger(__name__)


class DiagnosisService:
    """加载一个训练好的模型，提供单窗/单文件/批量诊断。"""

    def __init__(self, checkpoint: str | Path, device: str = "auto",
                 temperature: Optional[float] = None,
                 threshold: Optional[float] = None,
                 method: Optional[str] = None,
                 class_names: Optional[Sequence[str]] = None,
                 aggregation: str = "mean",
                 smooth_windows: bool = True) -> None:
        self.device = resolve_device(device)
        self.model, self.ckpt = load_model_from_checkpoint(checkpoint, self.device)
        cfg = self.ckpt["cfg"]
        self.cfg = cfg
        self.method = method or cfg["uncertainty"]["primary"]
        self.temperature = float(temperature if temperature is not None
                                 else 1.0)
        self.threshold = float(threshold if threshold is not None else 0.5)
        self.threshold_source = "explicit" if threshold is not None else "default"
        self.class_names = list(class_names or self.ckpt.get("class_names") or CLASS_NAMES)
        # 记录级聚合方式：mean（等权，默认）| gate（按不确定性加权，论文启发）
        self.aggregation = str(aggregation)
        # 是否在聚合前做一次"门控邻域平滑"（不确定窗口向邻居借信息）
        self.smooth_windows = bool(smooth_windows)
        self.window_length = int(cfg["data"]["window_length"])
        self.window_stride = int(cfg["data"]["window_stride"])
        self.normalize = str(cfg["data"]["normalize"])
        self.in_channels = int(self.ckpt["in_channels"])

    # ------------------------------------------------------------------ #
    def set_calibration(self, temperature: float, threshold: Optional[float] = None,
                        method: Optional[str] = None) -> None:
        self.temperature = float(temperature)
        if threshold is not None:
            self.threshold = float(threshold)
            self.threshold_source = "explicit"
        if method is not None:
            self.method = str(method)

    def describe(self) -> Dict[str, object]:
        return {
            "model": self.ckpt["model_name"],
            "n_params": sum(p.numel() for p in self.model.parameters()),
            "temperature": self.temperature,
            "threshold": self.threshold,
            "threshold_source": self.threshold_source,
            "method": self.method,
            "aggregation": self.aggregation,
            "smooth_windows": self.smooth_windows,
            "window_length": self.window_length,
            "class_names": self.class_names,
            "device": str(self.device),
        }

    @staticmethod
    def _normalize_uncertainty(u: np.ndarray) -> np.ndarray:
        """把不确定性压到 [0,1]，作为门控权重（5%/95% 分位截断，抗极值）。"""
        if u.size == 0:
            return u
        lo, hi = np.percentile(u, 5), np.percentile(u, 95)
        return np.clip((u - lo) / max(float(hi - lo), 1e-9), 0.0, 1.0)

    def _gated_aggregate(self, probs: np.ndarray, unc: np.ndarray) -> np.ndarray:
        """记录级门控聚合：p = Σ w_i p_i / Σ w_i，w_i = 1 - û_i。"""
        if self.aggregation != "gate" or len(probs) < 2:
            mean = probs.mean(axis=0)
        else:
            w = 1.0 - self._normalize_uncertainty(unc)
            if float(w.sum()) <= 1e-9:
                w = np.ones_like(w)
            mean = (probs * w[:, None]).sum(axis=0) / w.sum()
        return mean / max(float(mean.sum()), 1e-12)

    def _smooth(self, probs: np.ndarray, unc: np.ndarray) -> np.ndarray:
        """门控邻域平滑：p_i' = (1-α_i)p_i + α_i·mean(p_{i-1}, p_{i+1})。"""
        if not self.smooth_windows or len(probs) < 3:
            return probs
        alpha = self._normalize_uncertainty(unc)
        nb = 0.5 * (np.vstack([probs[0], probs[:-1]]) + np.vstack([probs[1:], probs[-1]]))
        out = (1.0 - alpha)[:, None] * probs + alpha[:, None] * nb
        return out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)

    # ------------------------------------------------------------------ #
    def _forward(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            details = None
            if isinstance(self.model, CAResNetUD):
                details = self.model.forward_with_uncertainty(t)
                logits = details["logits_final"].float().cpu().numpy()
            else:
                logits = self.model(t).float().cpu().numpy()
        probs = softmax_np(logits, self.temperature)
        unc = uncertainty_score(probs, method=self.method, logits=logits,
                                temperature=self.temperature)
        pred = probs.argmax(axis=1)
        accept = unc <= self.threshold
        result = {
            "logits": logits,
            "probabilities": probs,
            "predictions": pred,
            "msp": msp_from_probs(probs),
            "margin": margin_from_probs(probs),
            "entropy": entropy_from_probs(probs),
            "uncertainty": unc,
            "accept": accept,
            "confidence": probs.max(axis=1),
        }
        if details is not None:
            result.update({
                "aleatoric_uncertainty": details["aleatoric_uncertainty"].float().cpu().numpy(),
                "epistemic_uncertainty": details["epistemic_uncertainty"].float().cpu().numpy(),
                "predictive_entropy": details["total_uncertainty"].float().cpu().numpy(),
                "gate_weight": details["gate_weight"].float().cpu().numpy(),
                "logvar": details["logvar"].float().cpu().numpy(),
            })
        return result

    def predict_windows(self, x: np.ndarray) -> Dict[str, object]:
        """x: [N, C, L] 原始（未归一化）窗口，返回逐样本结果。"""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 2:
            x = x[None, ...]
        if x.shape[1] != self.in_channels and x.shape[2] == self.in_channels:
            x = x.transpose(0, 2, 1)
        if x.shape[1] != self.in_channels:
            raise ValueError(f"通道数不匹配：模型需要 {self.in_channels}，输入 {x.shape[1]}")
        x = self._normalize(x)
        out = self._forward(x)
        names = [self.class_names[i] for i in out["predictions"]]
        out.update({
            "pred_names": names,
            "pred_names_zh": [CLASS_NAMES_ZH.get(n, n) for n in names],
            "decision": np.where(out["accept"], DECISION_ACCEPT, DECISION_REVIEW),
        })
        return out

    def predict_signal(self, signal: np.ndarray) -> Dict[str, object]:
        """整段信号 → 切窗 + 窗口级诊断 + 文件级汇总。"""
        x = np.asarray(signal, dtype=np.float32)
        win = make_windows(x, self.window_length, self.window_stride,
                           max_windows=200, normalize="none")
        out = self.predict_windows(win)
        probs = self._smooth(out["probabilities"], out["uncertainty"])
        mean_prob = self._gated_aggregate(probs, out["uncertainty"])
        agg_entropy = float(entropy_from_probs(mean_prob[None, :])[0])
        agg_pred = int(mean_prob.argmax())
        high_unc = float(np.mean(out["uncertainty"] > self.threshold))
        need_review = bool(agg_entropy > self.threshold or high_unc > 0.2)

        out.update({
            "n_windows": int(len(probs)),
            "mean_probabilities": mean_prob,
            "aggregate_prediction": agg_pred,
            "aggregate_prediction_name": self.class_names[agg_pred],
            "aggregate_entropy": agg_entropy,
            "high_uncertainty_ratio": high_unc,
            "aggregate_decision": DECISION_REVIEW if need_review else DECISION_ACCEPT,
        })
        return out

    def predict_file(self, path: str | Path) -> Dict[str, object]:
        sig = load_signal(path)
        if sig.shape[0] > self.in_channels:
            logger.debug("输入有 %d 个通道，模型只用前 %d 个", sig.shape[0], self.in_channels)
            sig = sig[: self.in_channels]
        return self.predict_signal(sig)

    # ------------------------------------------------------------------ #
    def _normalize(self, x: np.ndarray) -> np.ndarray:
        if self.normalize == "per_window_std":
            return (x - x.mean(axis=2, keepdims=True)) / (x.std(axis=2, keepdims=True) + 1e-8)
        if self.normalize == "global_std":
            logger.warning("global_std 归一化需要训练集统计量，推理时退化为逐窗标准化")
            return (x - x.mean(axis=2, keepdims=True)) / (x.std(axis=2, keepdims=True) + 1e-8)
        return x


def batch_diagnose(service: DiagnosisService, files: Sequence[str | Path]) -> List[Dict[str, object]]:
    """批量诊断，返回可写 CSV 的记录列表（平台批量检测页用）。"""
    rows: List[Dict[str, object]] = []
    for p in files:
        try:
            res = service.predict_file(p)
            rows.append({
                "file": Path(p).name,
                "path": str(p),
                "n_windows": res["n_windows"],
                "prediction": res["aggregate_prediction_name"],
                "probability": float(res["mean_probabilities"][res["aggregate_prediction"]]),
                "entropy": float(res["aggregate_entropy"]),
                "high_uncertainty_ratio": float(res["high_uncertainty_ratio"]),
                "decision": res["aggregate_decision"],
                "status": "ok",
            })
        except Exception as exc:
            rows.append({"file": Path(p).name, "path": str(p), "status": f"error: {exc}"})
    return rows

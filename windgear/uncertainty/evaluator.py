"""不确定性评估主流程。

拆成两步，便于"在测试集和跨工况集上复用同一套校准参数"：

    ctx = fit_calibration(calib_logits, calib_y, cfg)   # 只在校准集上做
    ev  = evaluate_split(test_logits, test_y, cfg, ctx) # 测试集/跨工况集分别评估
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from windgear.uncertainty.decision import select_threshold, apply_threshold
from windgear.uncertainty.metrics import (
    classification_metrics, calibration_metrics, auroc_error, auprc_error,
    aurc, risk_at_coverages, selective_metrics,
)
from windgear.uncertainty.scores import (
    softmax_np, entropy_from_probs, msp_from_probs, margin_from_probs,
    uncertainty_score,
)


@torch.no_grad()
def forward_logits(model: torch.nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all, y_all = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits_all.append(model(x).float().cpu().numpy())
        y_all.append(y.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all)


@torch.no_grad()
def forward_logits_with_details(model: torch.nn.Module, loader, device):
    """Return logits plus one reconstruction-uncertainty value per window."""
    if not hasattr(model, "forward_with_details"):
        logits, labels = forward_logits(model, loader, device)
        return logits, labels, {}
    model.eval()
    logits_all, y_all = [], []
    details_all = {
        "reconstruction_aleatoric": [],
        "reconstruction_epistemic": [],
        "reconstruction_total": [],
        "diagnosis_raw_weight": [],
    }
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        out = model.forward_with_details(x)
        logits_all.append(out["logits"].float().cpu().numpy())
        y_all.append(y.numpy())
        details_all["reconstruction_aleatoric"].append(
            out["aleatoric_var"].mean(dim=(1, 2)).float().cpu().numpy())
        details_all["reconstruction_epistemic"].append(
            out["epistemic_var"].mean(dim=(1, 2)).float().cpu().numpy())
        details_all["reconstruction_total"].append(
            out["total_var"].mean(dim=(1, 2)).float().cpu().numpy())
        details_all["diagnosis_raw_weight"].append(
            out["diagnosis_raw_weight"].flatten().float().cpu().numpy())
    return (
        np.concatenate(logits_all), np.concatenate(y_all),
        {key: np.concatenate(value) for key, value in details_all.items()},
    )


@torch.no_grad()
def forward_logits_mc(model: torch.nn.Module, loader, device,
                      n_samples: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """MC Dropout 多次前向，返回平均 logits（扩展实验用）。"""
    model.train()
    logits_all, y_all = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        acc = None
        for _ in range(n_samples):
            z = model(x).float()
            acc = z if acc is None else acc + z
        logits_all.append((acc / n_samples).cpu().numpy())
        y_all.append(y.numpy())
    model.eval()
    return np.concatenate(logits_all), np.concatenate(y_all)


def _score_block(logits: np.ndarray, y: np.ndarray, temperature: float,
                 cfg: dict, method: str,
                 bias: Optional[np.ndarray] = None) -> Dict[str, object]:
    z = logits / temperature
    if bias is not None:
        z = z + bias[None, :]
    probs = softmax_np(z, 1.0)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(int)
    cls = classification_metrics(y, pred, probs.shape[1])
    cal = calibration_metrics(probs, y,
                              bins=int(cfg["uncertainty"]["ece_bins"]),
                              adaptive_bins=int(cfg["uncertainty"]["adaptive_bins"]))
    unc = uncertainty_score(probs, method=method, logits=z, temperature=1.0)
    block = {
        "accuracy": cls["accuracy"],
        "macro_f1": cls["macro_f1"],
        **cal,
        "auroc_err": auroc_error(unc, correct),
        "auprc_err": auprc_error(unc, correct),
        "aurc": aurc(unc, correct),
        **risk_at_coverages(unc, correct),
        "mean_uncertainty": float(np.mean(unc)),
        "temperature": float(temperature),
    }
    return {"metrics": block, "probs": probs, "pred": pred, "correct": correct,
            "uncertainty": unc, "confusion": cls["confusion_matrix"],
            "per_class_f1": cls["per_class_f1"], "support": cls["support"]}


def fit_calibration(calib_logits: np.ndarray, calib_y: np.ndarray,
                    cfg: dict) -> Dict[str, object]:
    """校准集上：拟合校准参数（温度 / BCTS）+ 选阈值。

    校准方法由 ``cfg["calibration"]["method"]`` 决定：

    * ``temperature``（默认）：NLL 温度缩放；
    * ``temperature_ece``：直接最小化 ECE 的温度（论文启发）；
    * ``bcts`` / ``bcts_ece``：温度 + 逐类偏置（bias-corrected TS）。
    """
    from windgear.uncertainty.calibration import (
        fit_bcts, fit_temperature_ece, fit_temperature_nll,
    )

    method = cfg["uncertainty"]["primary"]
    tcfg = cfg["calibration"]
    cal_method = str(tcfg.get("method", "temperature")).lower()
    if cal_method in ("bcts", "bcts_nll"):
        cal = fit_bcts(calib_logits, calib_y, objective="nll")
    elif cal_method == "bcts_ece":
        cal = fit_bcts(calib_logits, calib_y, objective="ece")
    elif cal_method in ("temperature_ece", "ece", "temp_ece"):
        cal = fit_temperature_ece(calib_logits, calib_y)
    else:
        cal = fit_temperature_nll(calib_logits, calib_y)

    T = float(cal.temperature)
    bias = cal.bias
    cal_probs = cal.probs(calib_logits)
    z = calib_logits / T if bias is None else calib_logits / T + bias[None, :]
    cal_unc = uncertainty_score(cal_probs, method=method, logits=z, temperature=1.0)
    cal_correct = (cal_probs.argmax(axis=1) == calib_y).astype(int)

    tcfg_u = cfg["uncertainty"]["threshold"]
    thr = select_threshold(
        cal_unc, cal_correct,
        mode=tcfg_u["mode"],
        target_coverage=float(tcfg_u["target_coverage"]),
        target_risk=float(tcfg_u["target_risk"]),
        min_coverage=float(tcfg_u.get("min_coverage", 0.50)),
        confidence_z=float(tcfg_u["confidence_z"]),
        fixed=float(tcfg_u["fixed"]),
    )

    before = calibration_metrics(softmax_np(calib_logits, 1.0), calib_y,
                                 bins=int(cfg["uncertainty"]["ece_bins"]),
                                 adaptive_bins=int(cfg["uncertainty"]["adaptive_bins"]))
    after = calibration_metrics(cal_probs, calib_y,
                                bins=int(cfg["uncertainty"]["ece_bins"]),
                                adaptive_bins=int(cfg["uncertainty"]["adaptive_bins"]))
    cal_acc = float((cal_probs.argmax(axis=1) == calib_y).mean())

    def _nll(p: np.ndarray) -> float:
        return float(-np.log(np.clip(p[np.arange(len(calib_y)), calib_y], 1e-12, None)).mean())

    return {
        "temperature": T,
        "bias": None if bias is None else np.asarray(bias),
        "calibration_method": cal_method,
        "calibration": {
            "method": cal_method,
            "temperature": T,
            "bias": None if bias is None else [float(b) for b in bias],
            "nll_calib_before": _nll(softmax_np(calib_logits, 1.0)),
            "nll_calib_after": _nll(cal_probs),
            "ece_calib_before": before["ece"],
            "ece_calib_after": after["ece"],
            "acc_calib": cal_acc,
            "n_calib": int(len(calib_y)),
        },
        "threshold": thr,
        "calib_metrics_before": before,
        "calib_metrics_after": after,
    }


def evaluate_split(logits: np.ndarray, y: np.ndarray, cfg: dict,
                   ctx: Dict[str, object],
                   threshold_override: Optional[float] = None,
                   temperature_override: Optional[float] = None) -> Dict[str, object]:
    """在任意数据集上评估：V0（原始 softmax）与 V2（校准 + 熵 + 决策）。"""
    method = cfg["uncertainty"]["primary"]
    T = float(temperature_override if temperature_override is not None else ctx["temperature"])
    thr = dict(ctx["threshold"])  # type: ignore[arg-type]
    if threshold_override is not None:
        thr = {"mode": "override", "threshold": float(threshold_override),
               "n_calib": thr.get("n_calib", 0), "fallback": False}

    v0 = _score_block(logits, y, 1.0, cfg, method)
    v2 = _score_block(logits, y, T, cfg, method, bias=ctx.get("bias"))
    unc = v2["uncertainty"]
    accept = apply_threshold(unc, thr["threshold"])
    sel = selective_metrics(unc, v2["correct"], thr["threshold"])

    y = np.asarray(y)
    per_class = []
    for c in np.unique(y):
        mask = y == c
        per_class.append({
            "class_index": int(c),
            "n": int(mask.sum()),
            "accuracy": float(v2["correct"][mask].mean()),
            "mean_entropy": float(unc[mask].mean()),
        })

    return {
        "V0": v0["metrics"],
        "V2": v2["metrics"],
        "threshold": thr,
        "selective": sel,
        "per_class": per_class,
        "arrays": {
            "y": y,
            "pred": v2["pred"],
            "correct": v2["correct"],
            "entropy": unc,
            "uncertainty": unc,
            "uncertainty_v0": v0["uncertainty"],
            "probs": v2["probs"],
            "accept": accept,
        },
        "confusion": v2["confusion"],
        "per_class_f1": v2["per_class_f1"],
    }


def evaluate_uncertainty(calib_logits: np.ndarray, calib_y: np.ndarray,
                         test_logits: np.ndarray, test_y: np.ndarray,
                         cfg: dict,
                         threshold_override: Optional[float] = None) -> Dict[str, object]:
    """兼容旧接口：一次完成校准 + 测试集评估。"""
    ctx = fit_calibration(calib_logits, calib_y, cfg)
    ev = evaluate_split(test_logits, test_y, cfg, ctx,
                        threshold_override=threshold_override)
    ev["temperature"] = ctx["temperature"]
    ev["calibration"] = ctx["calibration"]
    ev["calib_V0"] = ctx["calib_metrics_before"]
    return ev

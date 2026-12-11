"""Dual-reporting evaluation suite separating Classification and Trustworthiness/Decision metrics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "024") not in sys.path:
    sys.path.insert(0, str(ROOT / "024"))

from decision_024 import COST, C_REVIEW, aggregate_record, operational_cost, window_entropy_norm  # noqa: E402
from routing_factorized import NAMES, expected_calibration_error  # noqa: E402


def brier_score_multiclass(y_true: np.ndarray, prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=np.float64)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def classification_metrics(y_true: np.ndarray, prob: np.ndarray, files: np.ndarray) -> dict:
    """Compute pure classification metrics (window & file level)."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    files_arr = np.asarray(files)

    win_acc = float((pred == y).mean())
    macro_f1 = float(f1_score(y, pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))

    per_class = {}
    for c, name in enumerate(NAMES):
        yc = y == c
        pc = pred == c
        rec = float((pred[yc] == c).mean()) if yc.any() else None
        prec = float((y[pc] == c).mean()) if pc.any() else None
        f1 = (
            float(2 * prec * rec / (prec + rec))
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else 0.0
        )
        per_class[name] = {
            "precision": None if prec is None else round(prec, 4),
            "recall": None if rec is None else round(rec, 4),
            "f1": round(f1, 4),
        }

    file_vote_ok, file_prob_ok, total_files = 0, 0, 0
    for f in pd.unique(files_arr):
        m = files_arr == f
        total_files += 1
        yt = int(y[m][0])
        vals, cnts = np.unique(pred[m], return_counts=True)
        if int(vals[cnts.argmax()]) == yt:
            file_vote_ok += 1
        if int(p[m].mean(axis=0).argmax()) == yt:
            file_prob_ok += 1

    broken_harm = int(((y == 1) & np.isin(pred, (0, 3))).sum())
    return {
        "n_windows": int(len(y)),
        "n_files": int(total_files),
        "window_acc": round(win_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "file_vote_acc": round(file_vote_ok / max(total_files, 1), 4),
        "file_prob_acc": round(file_prob_ok / max(total_files, 1), 4),
        "file_vote_correct": f"{file_vote_ok}/{total_files}",
        "file_prob_correct": f"{file_prob_ok}/{total_files}",
        "broken_harm": broken_harm,
        "per_class": per_class,
        "healthy_recall": per_class["healthy"]["recall"],
        "broken_recall": per_class["broken"]["recall"],
        "missing_tooth_recall": per_class["missing_tooth"]["recall"],
        "root_crack_recall": per_class["root_crack"]["recall"],
        "wear_recall": per_class["wear"]["recall"],
        "wear_precision": per_class["wear"]["precision"],
    }


def _aurc(err: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    risks = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
    cov = np.arange(1, len(order) + 1) / len(order)
    return float(np.trapezoid(risks, cov))


def _selective_risk_table(err: np.ndarray, score: np.ndarray, coverages=(0.6, 0.7, 0.8, 0.9, 1.0)) -> dict[str, float]:
    order = np.argsort(score, kind="mergesort")
    n = len(order)
    out = {}
    for cov in coverages:
        k = max(1, int(np.ceil(cov * n)))
        out[f"risk@{int(round(cov * 100))}"] = round(float(err[order[:k]].mean()), 4)
    return out


def trustworthiness_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    u_epi: np.ndarray | None = None,
) -> dict:
    """Compute calibration, error-detection, and window-level risk-coverage metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    err = (pred != y).astype(float)

    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    ece = float(expected_calibration_error(p, y, bins=10))
    brier = brier_score_multiclass(y, p)

    score_msp = 1.0 - p.max(axis=1)
    score_ent = -(p * np.log(p)).sum(axis=1) / np.log(p.shape[1])

    def _err_det(sc: np.ndarray) -> tuple[float | None, float | None, float, dict[str, float]]:
        auroc = float(roc_auc_score(err, sc)) if np.unique(err).size == 2 else None
        aupr = float(average_precision_score(err, sc)) if err.sum() > 0 else None
        aurc = _aurc(err, sc)
        sr = _selective_risk_table(err, sc)
        return (
            None if auroc is None else round(auroc, 4),
            None if aupr is None else round(aupr, 4),
            round(aurc, 4),
            sr,
        )

    auroc_msp, aupr_msp, aurc_msp, sr_msp = _err_det(score_msp)
    auroc_ent, aupr_ent, aurc_ent, sr_ent = _err_det(score_ent)

    out = {
        "ece": round(ece, 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "err_auroc_msp": auroc_msp,
        "err_auprc_msp": aupr_msp,
        "aurc_msp": aurc_msp,
        "err_auroc_ent": auroc_ent,
        "err_auprc_ent": aupr_ent,
        "aurc_ent": aurc_ent,
        **{f"msp_{k}": v for k, v in sr_msp.items()},
        **{f"ent_{k}": v for k, v in sr_ent.items()},
    }

    if u_epi is not None:
        sc_epi = np.asarray(u_epi, dtype=np.float64)
        auroc_e, aupr_e, aurc_e, sr_e = _err_det(sc_epi)
        out.update({
            "err_auroc_epi": auroc_e,
            "err_auprc_epi": aupr_e,
            "aurc_epi": aurc_e,
            **{f"epi_{k}": v for k, v in sr_e.items()},
        })
    return out


def record_decision_metrics(
    split_frames: dict[str, pd.DataFrame],
    split_probs: dict[str, np.ndarray],
) -> dict[str, dict]:
    """Evaluate record-level Scheme-B cost+confidence decision policy (tau fitted strictly on calib)."""
    rec = {}
    for sp, df in split_frames.items():
        p = np.clip(np.asarray(split_probs[sp], dtype=np.float64), 1e-12, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        u_win = window_entropy_norm(p)
        files_arr = df["file"].to_numpy()
        y_arr = df["y_true"].to_numpy(dtype=int)
        rows = []
        for f in pd.unique(files_arr):
            m = files_arr == f
            pr = aggregate_record(p[m], u_win[m], scheme="B")
            pred = int(np.argmax(pr))
            e_acc = float((pr * COST[:, pred]).sum())
            rows.append({
                "file": str(f),
                "y_true": int(y_arr[m][0]),
                "pred": pred,
                "c_r": float(pr[pred]),
                "e_accept": e_acc,
            })
        rec[sp] = pd.DataFrame(rows)

    cal = rec["calib"]
    tau_conf = float(np.quantile(cal["c_r"].to_numpy(), 0.20))

    def _acc_mask(rdf: pd.DataFrame, tc: float) -> np.ndarray:
        return ((rdf["e_accept"] <= C_REVIEW) & (rdf["c_r"] >= tc)).to_numpy()

    acc_cal = _acc_mask(cal, tau_conf)
    if acc_cal.any() and float((cal["pred"][acc_cal] != cal["y_true"][acc_cal]).mean()) > 0.10:
        order = np.argsort(-cal["c_r"].to_numpy())
        found = False
        for k in range(len(order), 0, -1):
            tc = float(cal["c_r"].to_numpy()[order[k - 1]])
            ac = _acc_mask(cal, tc)
            if ac.any() and float((cal["pred"][ac] != cal["y_true"][ac]).mean()) <= 0.10:
                tau_conf = tc
                found = True
                break
        if not found:
            tau_conf = 1.01

    summary = {"tau_conf": round(tau_conf, 4)}
    for sp, rdf in rec.items():
        y = rdf["y_true"].to_numpy(dtype=int)
        pred = rdf["pred"].to_numpy(dtype=int)
        mask = _acc_mask(rdf, tau_conf)
        cov = float(mask.mean())
        sr = float((pred[mask] != y[mask]).mean()) if mask.any() else None
        op = operational_cost(y, pred, mask)
        summary[sp] = {
            "n_records": int(len(rdf)),
            "record_acc_schemeB": round(float((pred == y).mean()), 4),
            "coverage": round(cov, 4),
            "human_review_rate": round(1.0 - cov, 4),
            "n_accepted": int(mask.sum()),
            "n_errors": int((pred[mask] != y[mask]).sum()) if mask.any() else 0,
            "selective_risk": None if sr is None else round(sr, 4),
            "policy_cost": round(float(op["policy_cost"]), 4),
            "always_accept_cost": round(float(op["always_accept_cost"]), 4),
        }
    return summary

"""Branch 025 same-draw record aggregation & 3-way uncertainty-guided Agent."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

_ROOT = Path(__file__).resolve().parents[1]
_DIR_024 = _ROOT / "024"
for _p in (str(_ROOT), str(_DIR_024)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from decision_024 import COST, C_REVIEW, window_entropy_norm  # noqa: E402
from routing_factorized import NAMES  # noqa: E402
from windgear.uncertainty.scores import entropy_from_probs  # noqa: E402


def aggregate_record_same_draw(
    p_cal_samples: np.ndarray,  # [M, N_r, 5]
    u_epi_w: np.ndarray,        # [N_r]
    u_alea_w: np.ndarray,       # [N_r]
    u_epi_p: np.ndarray,        # [N_r]
    u_alea_p: np.ndarray,       # [N_r]
    d_js: np.ndarray,           # [N_r]
    eps: float = 1e-12,
) -> dict[str, np.ndarray | float | int]:
    """Aggregate each MC draw m across windows first to preserve intra-record correlation."""
    p_m = np.asarray(p_cal_samples, dtype=np.float64)
    if p_m.ndim != 3 or p_m.shape[2] != 5:
        raise ValueError(f"Expected [M, N_r, 5], got {p_m.shape}")
    p_bar_win = np.clip(p_m.mean(axis=0), eps, 1.0)
    p_bar_win /= p_bar_win.sum(axis=1, keepdims=True)
    u_norm = window_entropy_norm(p_bar_win, eps=eps)
    w = np.maximum(1.0 - u_norm, 1e-6)
    w /= w.sum()

    # [M, 5] record posteriors, one per MC draw m
    p_r_m = np.einsum("n,mnc->mc", w, p_m)
    p_r_m = np.clip(p_r_m, eps, 1.0)
    p_r_m /= p_r_m.sum(axis=1, keepdims=True)

    p_r_mean = p_r_m.mean(axis=0)
    p_r_mean /= p_r_mean.sum()

    h_tot_r = float(entropy_from_probs(p_r_mean[None, :])[0])
    h_cond_r = float(np.mean(entropy_from_probs(p_r_m)))
    u_epi_r = float(max(0.0, h_tot_r - h_cond_r))
    u_alea_r = float(np.average(u_alea_w + u_alea_p, weights=w))
    u_epi_w_r = float(np.average(u_epi_w, weights=w))
    u_epi_p_r = float(np.average(u_epi_p, weights=w))
    d_js_r = float(np.average(d_js, weights=w))

    pred = int(np.argmax(p_r_mean))
    c_r = float(p_r_mean[pred])
    e_accept = float((p_r_mean * COST[:, pred]).sum())
    top2 = tuple(sorted(int(x) for x in np.argsort(p_r_mean)[-2:]))

    return {
        "P_r_m": p_r_m,
        "P_r_mean": p_r_mean,
        "pred": pred,
        "c_r": c_r,
        "e_accept": e_accept,
        "h_tot_r": h_tot_r,
        "u_epi_r": u_epi_r,
        "u_alea_r": u_alea_r,
        "u_epi_w_r": u_epi_w_r,
        "u_epi_p_r": u_epi_p_r,
        "d_js_r": d_js_r,
        "top2": top2,
    }


def fit_agent_thresholds(rec_cal: list[dict], rec_src: list[dict]) -> dict[str, float]:
    """Fit 3-way Agent thresholds strictly from source_oof + calib (zero test/OOD peeking)."""
    confs_cal = np.array([r["c_r"] for r in rec_cal], dtype=float)
    uepi_src = np.array([r["u_epi_r"] for r in rec_src], dtype=float)
    uepi_cal = np.array([r["u_epi_r"] for r in rec_cal], dtype=float)
    ualea_cal = np.array([r["u_alea_r"] for r in rec_cal], dtype=float)
    up_src = np.array([r["u_epi_p_r"] for r in rec_src], dtype=float)
    uw_src = np.array([r["u_epi_w_r"] for r in rec_src], dtype=float)

    return {
        "tau_conf": float(np.quantile(confs_cal, 0.20)),
        "tau_epi_r": float(max(np.quantile(uepi_src, 0.95), np.max(uepi_cal) * 1.25, 1e-4)),
        "tau_alea_r": float(np.max(ualea_cal) * 1.50 + 1e-6),
        "tau_epi_p": float(np.quantile(up_src, 0.95) * 1.50 + 1e-6),
        "tau_epi_w": float(np.quantile(uw_src, 0.85)),
    }


def decide_record_3way_025(rec: dict, thresholds: dict[str, float], wear_guard: bool = True, c_review: float = C_REVIEW) -> dict:
    """Route a record into accept / physics_reassess / human_review using hierarchical uncertainty."""
    pred = int(rec["pred"])
    c_r = float(rec["c_r"])
    e_acc = float(rec["e_accept"])
    u_epi_r = float(rec["u_epi_r"])
    u_alea_r = float(rec["u_alea_r"])
    u_epi_p_r = float(rec["u_epi_p_r"])
    u_epi_w_r = float(rec["u_epi_w_r"])
    top2 = tuple(rec["top2"])

    # 1) Severe total/physics epistemic or aleatoric failure -> immediate human review
    if u_epi_r > thresholds["tau_epi_r"] or u_alea_r > thresholds["tau_alea_r"] or u_epi_p_r > thresholds["tau_epi_p"] or e_acc > c_review:
        return {"action": "human_review", "accepted": False, "pred": pred, "e_accept": e_acc, "c_r": c_r}

    # 2) Recoverable waveform ambiguity or broken/wear boundary with stable P -> physics_reassess
    if (wear_guard and pred == 4) or (top2 == (1, 4) and c_r < 0.90) or (u_epi_w_r > thresholds["tau_epi_w"] and u_epi_p_r <= thresholds["tau_epi_p"]):
        return {"action": "physics_reassess", "accepted": False, "pred": pred, "e_accept": e_acc, "c_r": c_r}

    # 3) Confident low-cost low-uncertainty -> accept
    if c_r >= thresholds["tau_conf"]:
        return {"action": "accept", "accepted": True, "pred": pred, "e_accept": e_acc, "c_r": c_r}

    return {"action": "human_review", "accepted": False, "pred": pred, "e_accept": e_acc, "c_r": c_r}


def evaluate_uncertainty_scores(
    y_true: np.ndarray,
    p_mean: np.ndarray,
    scores_dict: dict[str, np.ndarray],
) -> dict[str, float | None]:
    """Compute Error-Detection AUROC/AUPRC & Window AURC for every uncertainty estimator."""
    err = (p_mean.argmax(axis=1) != np.asarray(y_true, dtype=int)).astype(int)
    has_both = len(np.unique(err)) == 2
    out: dict[str, float | None] = {}
    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    for name, score in scores_dict.items():
        sc = np.asarray(score, dtype=np.float64)
        out[f"err_auroc_{name}"] = round(float(roc_auc_score(err, sc)), 4) if has_both else None
        out[f"err_auprc_{name}"] = round(float(average_precision_score(err, sc)), 4) if has_both else None
        order = np.argsort(sc, kind="mergesort")
        risks = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
        cov = np.arange(1, len(err) + 1) / len(err)
        out[f"win_aurc_{name}"] = round(float(_trap(risks, cov)), 5)
    return out


def summarize_agent_split(decisions: list[dict], y_rec_true: np.ndarray, c_review: float = C_REVIEW) -> dict:
    y = np.asarray(y_rec_true, dtype=int)
    n = len(y)
    preds = np.array([d["pred"] for d in decisions], dtype=int)
    actions = [d["action"] for d in decisions]
    accepted = np.array([a == "accept" for a in actions], dtype=bool)
    reassess = np.array([a == "physics_reassess" for a in actions], dtype=bool)
    review = np.array([a == "human_review" for a in actions], dtype=bool)

    costs = np.array(
        [float(COST[y[i], preds[i]]) if accepted[i] else float(c_review) for i in range(n)],
        dtype=np.float64,
    )
    n_acc = int(accepted.sum())
    n_err = int((accepted & (preds != y)).sum())
    wear_m = y == 4
    wear_capture = float((~accepted[wear_m]).mean()) if wear_m.any() else None

    return {
        "n_records": int(n),
        "record_acc": round(float((preds == y).mean()), 4),
        "n_accepted": n_acc,
        "coverage": round(float(n_acc / max(n, 1)), 4),
        "n_errors": n_err,
        "selective_risk": round(float(n_err / n_acc), 4) if n_acc > 0 else None,
        "reassess_rate": round(float(reassess.mean()), 4),
        "human_review_rate": round(float(review.mean()), 4),
        "wear_non_accept_capture": round(wear_capture, 4) if wear_capture is not None else None,
        "policy_cost": round(float(costs.mean()), 4),
        "always_accept_cost": round(float(np.mean([COST[y[i], preds[i]] for i in range(n)])), 4),
        "always_review_cost": round(float(c_review), 4),
        "actions": actions,
        "pred_classes": [NAMES[p] for p in preds],
    }

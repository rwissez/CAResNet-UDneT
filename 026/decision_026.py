"""Branch 026 record aggregation, proxy error evaluation, and priority decision policy."""
from __future__ import annotations

import sys
from typing import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_DIR_024 = _ROOT / "024"
if str(_DIR_024) not in sys.path:
    sys.path.insert(0, str(_DIR_024))

from decision_024 import COST, C_REVIEW, window_entropy_norm  # noqa: E402
from routing_factorized import NAMES, branch_disagreement  # noqa: E402


def aggregate_record_026(prob: np.ndarray, scheme: str = "A", eps: float = 1e-12) -> np.ndarray:
    """Aggregate window probabilities [N_r, 5] into record posterior [5].

    Scheme A: unweighted mean across windows.
    Scheme B: (1 - H/ln5) entropy-weighted mean (024 reference scheme).
    """
    p = np.asarray(prob, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 5:
        raise ValueError(f"Expected [N_r, 5], got {p.shape}")
    if scheme == "A":
        agg = p.mean(axis=0)
    elif scheme == "B":
        u_norm = window_entropy_norm(p, eps=eps)
        w = np.maximum(1.0 - u_norm, 1e-6)
        agg = (p * w[:, None]).sum(axis=0) / w.sum()
    else:
        raise ValueError(f"Unknown record aggregation scheme: {scheme}")
    agg = np.clip(agg, 0.0, None)
    s = float(agg.sum())
    return agg / s if s > 0.0 else np.full(5, 0.2, dtype=np.float64)


def expected_accept_cost(p_r: np.ndarray) -> np.ndarray:
    """Return expected cost E_accept(c) for each candidate action c in {0..4}."""
    p = np.asarray(p_r, dtype=np.float64)
    return (p[:, None] * COST).sum(axis=0)


def uniform_expected_costs() -> np.ndarray:
    """Exact expected costs under uniform posterior (0.2,...,0.2)."""
    return expected_accept_cost(np.full(5, 0.2, dtype=np.float64))


def decide_record_priority(
    p_r: np.ndarray,
    d_r: float,
    tau_shift: float,
    tau_conf: float,
    reassess_fn: Callable[[], np.ndarray] | None = None,
    reassess_margin: float = 0.15,
    wear_guard: bool = True,
    c_review: float = C_REVIEW,
) -> dict:
    """Strict 4-step priority operational policy:

    1. Severe shift guard: d_r > tau_shift -> human_review (preempts all else)
    2. Cost & confidence accept: E_accept <= c_review AND c_r >= tau_conf AND
       (not wear_guard or pred != 4) -> accept
    3. 16-rev physics reassessment: if top-2 classes == {1: broken, 4: wear} and
       reassess_fn is provided -> accept_after_reassess iff |P^(16)(1)-P^(16)(4)| >= margin
       AND E_accept^(16) <= c_review; else human_review
    4. Fallback -> human_review
    """
    p = np.asarray(p_r, dtype=np.float64)
    p = p / np.sum(p)
    pred = int(np.argmax(p))
    c_r = float(p[pred])
    costs = expected_accept_cost(p)
    e_accept = float(costs[pred])
    top2 = tuple(sorted(int(x) for x in np.argsort(p)[-2:]))

    # Priority 1: Severe OOD guard
    if float(d_r) > float(tau_shift):
        return {
            "action": "human_review",
            "accepted": False,
            "reassessed": False,
            "final_pred": pred,
            "final_prob": p,
            "e_accept": e_accept,
            "c_r": c_r,
            "reason": "priority1_severe_shift",
        }

    # Priority 2: Cost & confidence automatic acceptance
    wear_ok = (not wear_guard) or (pred != 4)
    if e_accept <= float(c_review) and c_r >= float(tau_conf) and wear_ok:
        return {
            "action": "accept",
            "accepted": True,
            "reassessed": False,
            "final_pred": pred,
            "final_prob": p,
            "e_accept": e_accept,
            "c_r": c_r,
            "reason": "priority2_cost_conf_accept",
        }

    # Priority 3: Top-2 {broken, wear} -> operational 16-rev physics reassessment
    if top2 == (1, 4) and reassess_fn is not None:
        p16 = np.asarray(reassess_fn(), dtype=np.float64)
        p16 = p16 / np.sum(p16)
        pred16 = int(np.argmax(p16))
        e16 = float(expected_accept_cost(p16)[pred16])
        margin16 = abs(float(p16[1]) - float(p16[4]))
        if margin16 >= float(reassess_margin) and e16 <= float(c_review):
            return {
                "action": "accept_after_reassess",
                "accepted": True,
                "reassessed": True,
                "final_pred": pred16,
                "final_prob": p16,
                "e_accept": e16,
                "c_r": float(p16[pred16]),
                "reason": "priority3_16rev_reassess_accept",
            }
        return {
            "action": "human_review",
            "accepted": False,
            "reassessed": True,
            "final_pred": pred16,
            "final_prob": p16,
            "e_accept": e16,
            "c_r": float(p16[pred16]),
            "reason": "priority3_16rev_escalate",
        }

    # Priority 4: Default fallback
    return {
        "action": "human_review",
        "accepted": False,
        "reassessed": False,
        "final_pred": pred,
        "final_prob": p,
        "e_accept": e_accept,
        "c_r": c_r,
        "reason": "priority4_fallback_review",
    }


def proxy_error_metrics(
    y_true: np.ndarray,
    p_cal: np.ndarray,
    w_prob: np.ndarray,
    p_prob: np.ndarray,
    d_align: np.ndarray,
    eps: float = 1e-12,
) -> dict[str, float | None]:
    """Compute window-level error-detection AUROC/AUPRC & AURC for statistical proxies."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_cal, dtype=np.float64)
    err = (p.argmax(axis=1) != y).astype(int)
    u_conf = 1.0 - p.max(axis=1)
    u_ent = window_entropy_norm(p, eps=eps)
    u_js = branch_disagreement(w_prob, p_prob, eps=eps)["js"]
    u_shift = np.asarray(d_align, dtype=np.float64)

    out: dict[str, float | None] = {}
    proxies = {
        "1_minus_maxp": u_conf,
        "entropy": u_ent,
        "js_disagreement": u_js,
        "d_align": u_shift,
    }
    for name, score in proxies.items():
        if len(np.unique(err)) == 2:
            out[f"err_auroc_{name}"] = round(float(roc_auc_score(err, score)), 4)
            out[f"err_auprc_{name}"] = round(float(average_precision_score(err, score)), 4)
        else:
            out[f"err_auroc_{name}"] = None
            out[f"err_auprc_{name}"] = None
        # Window-level AURC
        order = np.argsort(score, kind="mergesort")
        risks = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
        cov = np.arange(1, len(err) + 1) / len(err)
        _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        out[f"win_aurc_{name}"] = round(float(_trap(risks, cov)), 5)
        for c_lvl in (0.6, 0.7, 0.8, 0.9, 1.0):
            k = max(1, int(np.floor(c_lvl * len(err))))
            out[f"win_risk@{int(c_lvl*100)}_{name}"] = round(float(err[order[:k]].mean()), 4)
    return out


def record_operational_summary(decisions: list[dict], y_rec_true: np.ndarray, c_review: float = C_REVIEW) -> dict:
    """Compute record-level accuracy, coverage, selective risk, and operational cost."""
    y = np.asarray(y_rec_true, dtype=int)
    n = len(y)
    preds = np.array([d["final_pred"] for d in decisions], dtype=int)
    accepted = np.array([d["accepted"] for d in decisions], dtype=bool)
    reassessed = np.array([d["reassessed"] for d in decisions], dtype=bool)
    costs = np.array(
        [float(COST[y[i], preds[i]]) if accepted[i] else float(c_review) for i in range(n)],
        dtype=np.float64,
    )
    n_acc = int(accepted.sum())
    n_err = int((accepted & (preds != y)).sum())
    return {
        "n_records": int(n),
        "record_acc": round(float((preds == y).mean()), 4),
        "n_accepted": n_acc,
        "coverage": round(float(n_acc / max(n, 1)), 4),
        "n_accepted_errors": n_err,
        "selective_risk": round(float(n_err / n_acc), 4) if n_acc > 0 else None,
        "reassess_rate": round(float(reassessed.mean()), 4),
        "human_review_rate": round(float((~accepted).mean()), 4),
        "policy_cost": round(float(costs.mean()), 4),
        "always_accept_cost": round(float(np.mean([COST[y[i], preds[i]] for i in range(n)])), 4),
        "always_review_cost": round(float(c_review), 4),
        "actions": [d["action"] for d in decisions],
        "pred_classes": [NAMES[p] for p in preds],
    }

"""024 record-level aggregation, uncertainty, cost-sensitive decision, and risk-coverage evaluation.

Fixes defects identified in 022/decision.py:
  1. Computes d_phys against the final predicted class prototype (not p_prob.argmax()).
  2. Emits 'high_window_entropy' iff r_hi > 0.20, and 'high_record_entropy' iff H_r > tau_entropy.
  3. Evaluates clean cost+confidence policy without n=5 q95 shift/phys AND-gate collapse,
     while also reporting legacy 022 policy and fallback D0 (max-p + fixed rules).
  4. Keeps healthy Mahalanobis distance (d_healthy) strictly diagnostic and compares
     D0_maxp vs D1_entropy, D1_cost, D1_disagreement, and D1_healthy_dist.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from routing_factorized import NAMES, branch_disagreement

COST = np.array(
    [
        [0, 2, 2, 2, 2],
        [10, 0, 3, 3, 5],
        [8, 3, 0, 3, 4],
        [8, 3, 3, 0, 4],
        [12, 5, 6, 5, 0],
    ],
    dtype=float,
)
C_REVIEW = 1.5


@dataclass
class Diagnosis024:
    record_id: str
    predicted_class: str
    probabilities: dict[str, float]
    total: float
    aleatoric: float | None
    epistemic: float | None
    shift: float
    physical: float
    decision: str
    reasons: list[str] = field(default_factory=list)
    n_windows: int = 0
    high_uncertainty_ratio: float = 0.0
    route: str = "factorized"
    selected_branch: str = "W+P"
    branch_confidence: float = 0.0
    speed_est_hz: float | None = None
    healthy_distance: float = 0.0
    branch_disagreement_js: float = 0.0
    expected_cost: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["uncertainty"] = {k: d.pop(k) for k in ("total", "aleatoric", "epistemic", "shift", "physical")}
        d["probabilities"] = {k: round(float(v), 4) for k, v in d["probabilities"].items()}
        return d


def window_entropy_norm(prob: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=np.float64), eps, 1.0)
    return -(p * np.log(p)).sum(axis=-1) / np.log(p.shape[-1])


def aggregate_record(prob: np.ndarray, u_norm: np.ndarray, scheme: str = "B") -> np.ndarray:
    """Aggregate window posteriors to record posterior (Scheme A mean, B gated, C smoothed)."""
    prob = np.asarray(prob, dtype=np.float64)
    u = np.asarray(u_norm, dtype=np.float64)
    if scheme == "A":
        P = prob.mean(axis=0)
    elif scheme == "B":
        w = np.maximum(1.0 - u, 1e-6)
        P = (prob * w[:, None]).sum(axis=0) / w.sum()
    elif scheme == "C":
        w = np.maximum(1.0 - u, 1e-6)
        sm = prob.copy()
        if len(prob) >= 3:
            sm[1:-1] = 0.5 * prob[1:-1] + 0.25 * (prob[:-2] + prob[2:])
        P = (sm * w[:, None]).sum(axis=0) / w.sum()
    else:
        raise ValueError(f"unknown aggregation scheme: {scheme}")
    P = np.clip(P, 0.0, None)
    s = float(P.sum())
    return P / s if s > 0.0 else np.full(prob.shape[1], 1.0 / prob.shape[1])


def _post_hoc_aurc(y_true: np.ndarray, pred: np.ndarray, uncertainty_score: np.ndarray) -> float:
    err = (np.asarray(pred, dtype=int) != np.asarray(y_true, dtype=int)).astype(float)
    order = np.argsort(np.asarray(uncertainty_score, dtype=float), kind="mergesort")
    risks = [float(err[order[:k]].mean()) for k in range(1, len(order) + 1)]
    cov = np.arange(1, len(order) + 1) / len(order)
    return float(np.trapezoid(risks, cov))


def post_hoc_risk_coverage_table(
    y_true: np.ndarray,
    pred: np.ndarray,
    scores: dict[str, np.ndarray],
    coverages: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 1.0),
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute post-hoc ranking risk at target coverages (0-accepted -> None)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred, dtype=int)
    n = len(y)
    rows = []
    aurcs = {}
    for name, sc in scores.items():
        sc_arr = np.asarray(sc, dtype=float)
        aurcs[name] = round(_post_hoc_aurc(y, p, sc_arr), 4)
        order = np.argsort(sc_arr, kind="mergesort")
        for cov in coverages:
            k = int(np.floor(cov * n + 1e-9))
            if k <= 0:
                rows.append(
                    {
                        "score": name,
                        "target_coverage": cov,
                        "actual_coverage": 0.0,
                        "n_accepted": 0,
                        "n_errors": 0,
                        "selective_risk": None,
                    }
                )
            else:
                idx = order[:k]
                errs = int((p[idx] != y[idx]).sum())
                rows.append(
                    {
                        "score": name,
                        "target_coverage": cov,
                        "actual_coverage": round(float(k / n), 4),
                        "n_accepted": int(k),
                        "n_errors": errs,
                        "selective_risk": round(float(errs / k), 4),
                    }
                )
    return pd.DataFrame(rows), aurcs


def operational_cost(y_true: np.ndarray, pred: np.ndarray, accept: np.ndarray) -> dict[str, float]:
    """Compute realized expected cost per record under COST matrix and C_REVIEW."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(pred, dtype=int)
    acc = np.asarray(accept, dtype=bool)
    always_accept = float(np.mean([COST[yi, pi] for yi, pi in zip(y, p)]))
    policy = float(
        np.mean([COST[yi, pi] if a else C_REVIEW for yi, pi, a in zip(y, p, acc)])
    )
    return {
        "always_accept_cost": round(always_accept, 4),
        "always_review_cost": round(float(C_REVIEW), 4),
        "policy_cost": round(policy, 4),
        "cost_saving_vs_accept": round(always_accept - policy, 4),
        "cost_saving_vs_review": round(float(C_REVIEW) - policy, 4),
    }


def _build_reason_codes(
    row: pd.Series,
    accept: bool,
    tau_conf: float,
    tau_entropy: float,
    q95_shift_rel: float,
    phys_cap: float,
    q_conf: float,
) -> list[str]:
    if accept:
        return []
    reasons = []
    if row["E_accept"] > C_REVIEW:
        reasons.append("cost_exceeds_review")
    if row["c_r"] < tau_conf:
        reasons.append("low_confidence")
    if row["H_r"] > tau_entropy:
        reasons.append("high_record_entropy")
    if row["r_hi"] > 0.20:
        reasons.append("high_window_entropy")
    if row["d_shift"] > q95_shift_rel:
        reasons.append("domain_shift")
    if row["d_phys"] > phys_cap:
        reasons.append("physical_inconsistent")
    if row["margin"] < 0.10:
        reasons.append("low_margin")
    if row["pred"] == 4:
        reasons.append("wear_safety_check")
    P = np.asarray(row["P"], dtype=float)
    conf_set = {int(c) for c in range(5) if 1.0 - P[c] <= q_conf}
    if len(conf_set) != 1:
        reasons.append("conformal_set_ambiguous")
    if not reasons:
        reasons.append("policy_guardrail")
    return reasons


def evaluate_record_decisions(
    split_frames: dict[str, pd.DataFrame],
    split_probs: dict[str, np.ndarray],
    split_w_probs: dict[str, np.ndarray],
    split_p_probs: dict[str, np.ndarray],
    phys_features: dict[str, pd.DataFrame],
    phys_cols: list[str],
    route_name: str = "factorized",
    aggregation: str = "B",
) -> dict:
    """Run record-level aggregation, threshold fitting on calib, and policy evaluation."""
    splits = ("source_oof", "calib", "test", "test_ood")
    src_prob = split_probs["source_oof"]
    u90_train = float(np.quantile(window_entropy_norm(src_prob), 0.90))

    rec: dict[str, pd.DataFrame] = {}
    for s in splits:
        df = split_frames[s]
        prob = split_probs[s]
        w_pr = split_w_probs[s]
        p_pr = split_p_probs[s]
        u = window_entropy_norm(prob)
        dis = branch_disagreement(w_pr, p_pr)
        files = df["file"].to_numpy()
        y_arr = df["y_true"].to_numpy(dtype=int)
        spd_arr = df["speed"].to_numpy(dtype=float)

        rows = []
        for fname in pd.unique(files):
            mask = files == fname
            P = aggregate_record(prob[mask], u[mask], scheme=aggregation)
            P_A = aggregate_record(prob[mask], u[mask], scheme="A")
            P_sorted = np.sort(P)
            rows.append(
                {
                    "record_id": str(fname),
                    "file": fname,
                    "y_true": int(y_arr[mask][0]),
                    "speed": float(spd_arr[mask][0]),
                    "P": P,
                    "pred": int(P.argmax()),
                    "pred_schemeA": int(P_A.argmax()),
                    "c_r": float(P.max()),
                    "margin": float(P_sorted[-1] - P_sorted[-2]),
                    "H_r": float(-(np.clip(P, 1e-12, 1.0) * np.log(np.clip(P, 1e-12, 1.0))).sum() / np.log(5.0)),
                    "u_mean": float(u[mask].mean()),
                    "r_hi": float((u[mask] > u90_train).mean()),
                    "js_disagreement": float(dis["js"][mask].mean()),
                    "tv_disagreement": float(dis["tv"][mask].mean()),
                    "disagree_rate": float(dis["pred_disagree"][mask].mean()),
                    "n_windows": int(mask.sum()),
                }
            )
        rec[s] = pd.DataFrame(rows)

    # Log1p physics matrices for shift, predicted-class consistency, and healthy distance
    phys_log = {}
    for s in splits:
        pf = phys_features[s].copy()
        pf[phys_cols] = np.log1p(np.maximum(pf[phys_cols].to_numpy(dtype=float), 0.0))
        phys_log[s] = pf

    # 1) Record-level domain shift Mahalanobis on 60-dim physics means
    def _rec_means(pf: pd.DataFrame, rec_ids: np.ndarray) -> np.ndarray:
        return np.stack([pf.loc[pf["file"] == f, phys_cols].to_numpy(dtype=float).mean(axis=0) for f in rec_ids])

    Xtr_rec = _rec_means(phys_log["source_oof"], rec["source_oof"]["record_id"].to_numpy())
    lw_shift = LedoitWolf().fit(Xtr_rec)

    def _mahal(X: np.ndarray, loc: np.ndarray, prec: np.ndarray) -> np.ndarray:
        d = X - loc
        return np.einsum("ij,jk,ik->i", d, prec, d)

    q95_shift_src = float(np.quantile(_mahal(Xtr_rec, lw_shift.location_, lw_shift.precision_), 0.95))
    for s in splits:
        Xs = _rec_means(phys_log[s], rec[s]["record_id"].to_numpy())
        rec[s]["d_shift"] = _mahal(Xs, lw_shift.location_, lw_shift.precision_) / max(q95_shift_src, 1e-9)

    # 2) Physical consistency against FINAL predicted class prototype (Bug 1 fix)
    protos, scales = {}, {}
    y_src = split_frames["source_oof"]["y_true"].to_numpy(dtype=int)
    X_src_win = phys_log["source_oof"][phys_cols].to_numpy(dtype=float)
    for c in range(5):
        rows_c = X_src_win[y_src == c]
        protos[c] = rows_c.mean(axis=0)
        scales[c] = float(np.median(np.abs(rows_c - protos[c]).sum(axis=1))) + 1e-6

    for s in splits:
        X_win = phys_log[s][phys_cols].to_numpy(dtype=float)
        pred_win = split_probs[s].argmax(axis=1)
        files_s = split_frames[s]["file"].to_numpy()
        d_win = np.array([np.abs(X_win[i] - protos[pred_win[i]]).sum() / scales[pred_win[i]] for i in range(len(X_win))])
        rec[s]["d_phys"] = [float(d_win[files_s == f].mean()) for f in rec[s]["record_id"]]

    # 3) Diagnostic healthy one-class Mahalanobis distance (024 DESIGN §4: diagnostic only)
    healthy_win = X_src_win[y_src == 0]
    lw_h = LedoitWolf().fit(healthy_win)
    q95_healthy_src = float(np.quantile(_mahal(healthy_win, lw_h.location_, lw_h.precision_), 0.95))
    for s in splits:
        X_win = phys_log[s][phys_cols].to_numpy(dtype=float)
        files_s = split_frames[s]["file"].to_numpy()
        dh_win = _mahal(X_win, lw_h.location_, lw_h.precision_) / max(q95_healthy_src, 1e-9)
        rec[s]["d_healthy"] = [float(np.median(dh_win[files_s == f])) for f in rec[s]["record_id"]]

    # 4) Expected accept cost E_accept
    for s in splits:
        P_mat = np.stack(rec[s]["P"].tolist())
        pred = rec[s]["pred"].to_numpy(dtype=int)
        rec[s]["E_accept"] = (P_mat * COST[:, pred].T).sum(axis=1)

    # 5) Fit thresholds ONLY on calib (5 records)
    cal = rec["calib"]
    risk_cap = 0.10

    # Primary cost + confidence policy
    tau_conf = float(np.quantile(cal["c_r"].to_numpy(), 0.20))

    def _accept_cost_conf(frame: pd.DataFrame, tc: float) -> pd.Series:
        return (frame["E_accept"] <= C_REVIEW) & (frame["c_r"] >= tc)

    acc_cal = _accept_cost_conf(cal, tau_conf)
    cal_risk = float((cal["pred"][acc_cal] != cal["y_true"][acc_cal]).mean()) if acc_cal.any() else 0.0
    if acc_cal.any() and cal_risk > risk_cap:
        order = np.argsort(-cal["c_r"].to_numpy())
        found = False
        for k in range(len(order), 0, -1):
            tc_cand = float(cal["c_r"].to_numpy()[order[k - 1]])
            ac = _accept_cost_conf(cal, tc_cand)
            if ac.any() and float((cal["pred"][ac] != cal["y_true"][ac]).mean()) <= risk_cap:
                tau_conf = tc_cand
                found = True
                break
        if not found:
            tau_conf = 1.01

    # Fallback D0 (max-p + fixed safety rules)
    def _accept_maxp_rule(frame: pd.DataFrame, tc: float) -> pd.Series:
        return (frame["c_r"] >= tc) & (frame["margin"] >= 0.10) & (frame["pred"] != 4)

    # Legacy 022 policy for direct comparison
    tau_entropy = float(np.quantile(cal["H_r"].to_numpy(), 0.80))
    q95_shift_rel = float(np.quantile(cal["d_shift"].to_numpy(), 0.95))
    phys_cap = float(np.quantile(cal["d_phys"].to_numpy(), 0.95))

    def _accept_legacy_022(frame: pd.DataFrame, te: float) -> pd.Series:
        return (
            (frame["E_accept"] <= C_REVIEW)
            & (frame["H_r"] <= te)
            & (frame["d_shift"] <= q95_shift_rel)
            & (frame["d_phys"] <= phys_cap)
        )

    acc_leg = _accept_legacy_022(cal, tau_entropy)
    if acc_leg.any() and float((cal["pred"][acc_leg] != cal["y_true"][acc_leg]).mean()) > risk_cap:
        order_h = np.argsort(cal["H_r"].to_numpy())
        for k in range(len(order_h), 0, -1):
            te_cand = float(cal["H_r"].to_numpy()[order_h[k - 1]])
            ac = _accept_legacy_022(cal, te_cand)
            if ac.any() and float((cal["pred"][ac] != cal["y_true"][ac]).mean()) <= risk_cap:
                tau_entropy = te_cand
                break

    s_cal = 1.0 - np.stack(cal["P"].tolist())[np.arange(len(cal)), cal["y_true"].to_numpy(dtype=int)]
    q_conf = float(np.max(s_cal))

    # Apply policies and build reasons + summaries
    summary: dict[str, dict] = {}
    for s in splits:
        f = rec[s]
        acc_primary = _accept_cost_conf(f, tau_conf).to_numpy()
        acc_maxp = _accept_maxp_rule(f, tau_conf).to_numpy()
        acc_legacy = _accept_legacy_022(f, tau_entropy).to_numpy()

        f["accept_cost_conf"] = acc_primary
        f["accept_maxp_rule"] = acc_maxp
        f["accept_legacy_022"] = acc_legacy
        f["decision"] = np.where(acc_primary, "accept", "review")
        f["reasons"] = [
            _build_reason_codes(f.iloc[i], bool(acc_primary[i]), tau_conf, tau_entropy, q95_shift_rel, phys_cap, q_conf)
            for i in range(len(f))
        ]

        y = f["y_true"].to_numpy(dtype=int)
        p = f["pred"].to_numpy(dtype=int)
        p_a = f["pred_schemeA"].to_numpy(dtype=int)
        wear_m = y == 4
        healthy_m = y == 0

        def _pol_stats(acc_mask: np.ndarray) -> dict:
            cov = float(acc_mask.mean())
            sr = float((p[acc_mask] != y[acc_mask]).mean()) if acc_mask.any() else None
            return {
                "coverage": round(cov, 4),
                "n_accepted": int(acc_mask.sum()),
                "n_errors": int((p[acc_mask] != y[acc_mask]).sum()) if acc_mask.any() else 0,
                "selective_risk": round(sr, 4) if sr is not None else None,
                "wear_review_rate": round(float((~acc_mask[wear_m]).mean()), 4) if wear_m.any() else None,
                "healthy_review_rate": round(float((~acc_mask[healthy_m]).mean()), 4) if healthy_m.any() else None,
                **operational_cost(y, p, acc_mask),
            }

        rev_mask = ~acc_primary
        reasons_cov = float(np.mean([len(r) > 0 for r in f.loc[rev_mask, "reasons"]])) if rev_mask.any() else 1.0
        summary[s] = {
            "n_records": int(len(f)),
            "record_acc_schemeB": round(float((p == y).mean()), 4),
            "record_correct_schemeB": f"{int((p == y).sum())}/{len(f)}",
            "record_acc_schemeA": round(float((p_a == y).mean()), 4),
            "reasons_coverage": round(reasons_cov, 4),
            "policy_cost_conf": _pol_stats(acc_primary),
            "policy_maxp_rule": _pol_stats(acc_maxp),
            "policy_legacy_022": _pol_stats(acc_legacy),
        }

    # Post-hoc ranking tables on test and test_ood
    rc_frames = []
    aurc_summary: dict[str, dict[str, float]] = {}
    for s in ("test", "test_ood"):
        f = rec[s]
        scores = {
            "D0_maxp": -f["c_r"].to_numpy(dtype=float),
            "D1_entropy": f["H_r"].to_numpy(dtype=float),
            "D1_cost": f["E_accept"].to_numpy(dtype=float),
            "D1_disagreement": f["js_disagreement"].to_numpy(dtype=float),
            "D1_healthy_dist": f["d_healthy"].to_numpy(dtype=float),
        }
        df_rc, aurcs = post_hoc_risk_coverage_table(f["y_true"].to_numpy(dtype=int), f["pred"].to_numpy(dtype=int), scores)
        df_rc.insert(0, "split", s)
        df_rc.insert(1, "route", route_name)
        rc_frames.append(df_rc)
        aurc_summary[s] = aurcs

    # Diagnosis JSON examples
    examples = []
    for s in ("test", "test_ood"):
        for _, row in rec[s].iterrows():
            examples.append(
                Diagnosis024(
                    record_id=str(row["record_id"]),
                    predicted_class=NAMES[int(row["pred"])],
                    probabilities={n: float(row["P"][i]) for i, n in enumerate(NAMES)},
                    total=float(row["H_r"]),
                    aleatoric=None,
                    epistemic=None,
                    shift=float(row["d_shift"]),
                    physical=float(row["d_phys"]),
                    decision=str(row["decision"]),
                    reasons=list(row["reasons"]),
                    n_windows=int(row["n_windows"]),
                    high_uncertainty_ratio=float(row["r_hi"]),
                    route=route_name,
                    selected_branch="W+P" if route_name.startswith("factorized") else "P_fault3",
                    branch_confidence=float(row["c_r"]),
                    speed_est_hz=float(row["speed"]),
                    healthy_distance=float(row["d_healthy"]),
                    branch_disagreement_js=float(row["js_disagreement"]),
                    expected_cost=float(row["E_accept"]),
                ).to_dict()
            )

    keep = [
        "split", "record_id", "y_true", "pred", "pred_schemeA", "c_r", "margin", "H_r",
        "d_shift", "d_phys", "d_healthy", "E_accept", "u_mean", "r_hi",
        "js_disagreement", "tv_disagreement", "disagree_rate", "n_windows",
        "accept_cost_conf", "accept_maxp_rule", "accept_legacy_022", "decision",
        "speed", "reasons",
    ]
    tidy = pd.concat([rec[s].assign(split=s)[keep] for s in splits], ignore_index=True)
    tidy["route"] = route_name
    tidy["true_class"] = tidy["y_true"].map(lambda i: NAMES[int(i)])
    tidy["pred_class"] = tidy["pred"].map(lambda i: NAMES[int(i)])
    tidy["pred_schemeA_class"] = tidy["pred_schemeA"].map(lambda i: NAMES[int(i)])

    # Acceptance gates check for primary policy on test_ood
    ood_p = summary["test_ood"]["policy_cost_conf"]
    gates = {
        "gate1_selective_risk_le_10pct": {
            "value": ood_p["selective_risk"],
            "coverage": ood_p["coverage"],
            "pass": bool(ood_p["selective_risk"] is not None and ood_p["selective_risk"] <= 0.10),
        },
        "gate1b_coverage_ge_80pct": {
            "value": ood_p["coverage"],
            "pass": bool(ood_p["coverage"] >= 0.80),
        },
        "gate2_wear_review_ge_80pct": {
            "value": ood_p["wear_review_rate"],
            "pass": bool((ood_p["wear_review_rate"] or 0.0) >= 0.80),
        },
        "gate3_aurc_better_than_maxp": {
            "ood_aurc": aurc_summary["test_ood"],
            "pass": bool(
                min(
                    aurc_summary["test_ood"]["D1_entropy"],
                    aurc_summary["test_ood"]["D1_cost"],
                    aurc_summary["test_ood"]["D1_disagreement"],
                )
                < aurc_summary["test_ood"]["D0_maxp"]
            ),
        },
        "gate5_reasons_cover_90pct_reviews": {
            "value": summary["test_ood"]["reasons_coverage"],
            "pass": bool(summary["test_ood"]["reasons_coverage"] >= 0.90),
        },
    }

    return {
        "route": route_name,
        "summary": summary,
        "gates": gates,
        "aurc": aurc_summary,
        "calibration": {
            "aggregation": aggregation,
            "tau_conf": round(tau_conf, 4),
            "tau_entropy": round(tau_entropy, 4),
            "c_review": C_REVIEW,
            "q95_shift_relative": round(q95_shift_rel, 4),
            "phys_distance_cap": round(phys_cap, 4),
            "conformal_q_1_minus_p": round(q_conf, 4),
            "n_calib_records": int(len(cal)),
            "note": "all thresholds fitted on calib only",
        },
        "records_df": tidy,
        "risk_coverage_df": pd.concat(rc_frames, ignore_index=True),
        "examples": examples,
    }

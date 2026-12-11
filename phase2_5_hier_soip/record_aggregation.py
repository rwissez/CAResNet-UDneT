"""Phase 2.5 recording-level aggregation (7 schemes), ICC log-odds pooling, and paired cluster bootstrap."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "024") not in sys.path:
    sys.path.insert(0, str(ROOT / "024"))

from decision_024 import COST, C_REVIEW  # noqa: E402

from hier_soip import fuse_from_node_logits  # noqa: E402

C_REASSESS = 0.25


def _entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    pc = np.clip(p, eps, 1.0)
    return -(pc * np.log(pc)).sum(axis=-1)


def _trimmed_mean(arr: np.ndarray, frac: float = 0.10, axis: int = 1) -> np.ndarray:
    s = np.sort(arr, axis=axis)
    n = s.shape[axis]
    k = int(np.floor(frac * n))
    if 2 * k >= n or k == 0:
        return s.mean(axis=axis)
    slc = [slice(None)] * s.ndim
    slc[axis] = slice(k, n - k)
    return s[tuple(slc)].mean(axis=axis)


def aggregate_recording_7methods(
    p_draws: np.ndarray,        # [M, N_r, 5]
    zc_draws: np.ndarray,       # [M, N_r]
    zm_draws: np.ndarray,       # [M, N_r]
    zw_draws: np.ndarray,       # [M, N_r]
    zg2_draws: np.ndarray,      # [M, N_r]
    cal: dict[str, float] | None = None,
    eps: float = 1e-12,
) -> dict[str, dict]:
    """Aggregate one recording's window predictions using 7 distinct aggregation mechanisms."""
    p_m = np.clip(np.asarray(p_draws, dtype=np.float64), eps, 1.0)
    p_m /= p_m.sum(axis=-1, keepdims=True)
    m_cnt, n_win, _ = p_m.shape

    p_win_mean = p_m.mean(axis=0)
    p_win_mean /= p_win_mean.sum(axis=-1, keepdims=True)
    h_win = _entropy(p_win_mean, eps=eps)
    pred_win = p_win_mean.argmax(axis=1)

    results: dict[str, dict] = {}

    def _finalize(name: str, pr_m: np.ndarray, pr_point: np.ndarray | None = None) -> dict:
        pr_m = np.clip(pr_m, eps, 1.0)
        pr_m /= pr_m.sum(axis=-1, keepdims=True)
        p_bar = pr_m.mean(axis=0) if pr_point is None else np.clip(pr_point, eps, 1.0)
        p_bar /= p_bar.sum()
        h_tot = float(_entropy(p_bar[None, :], eps=eps)[0])
        h_cond = float(_entropy(pr_m, eps=eps).mean())
        u_epi_r = float(max(0.0, h_tot - h_cond))
        pred_cls = int(np.argmax(p_bar))
        e_acc = float((p_bar * COST[:, pred_cls]).sum())
        draw_risks = (pr_m * COST[None, :, pred_cls]).sum(axis=1)
        q90_risk = float(np.quantile(draw_risks, 0.90))
        return {
            "P_r": p_bar,
            "P_r_draws": pr_m,
            "pred": pred_cls,
            "conf": float(p_bar[pred_cls]),
            "H_r": h_tot,
            "U_epi_r": u_epi_r,
            "R_acc": e_acc,
            "R_acc_q90": q90_risk,
        }

    # 1) Majority vote (hard class counts mapped to empirical distribution over classes)
    counts = np.bincount(pred_win, minlength=5).astype(np.float64)
    p_vote = counts / max(counts.sum(), 1.0)
    pr_m_vote = np.stack([np.bincount(p_m[m].argmax(axis=1), minlength=5) / float(n_win) for m in range(m_cnt)], axis=0)
    results["majority_vote"] = _finalize("majority_vote", pr_m_vote, pr_point=p_vote)

    # 2) Same-draw arithmetic mean
    pr_m_mean = p_m.mean(axis=1)
    results["mean_prob"] = _finalize("mean_prob", pr_m_mean)

    # 3) Same-draw entropy-weighted mean (024/025 Scheme B)
    w_ent = np.maximum(1.0 - h_win / np.log(5.0), 1e-6)
    w_ent /= w_ent.sum()
    pr_m_ew = np.einsum("n,mnc->mc", w_ent, p_m)
    results["entropy_weighted"] = _finalize("entropy_weighted", pr_m_ew)

    # 4) Same-draw component-wise median
    pr_m_med = np.median(p_m, axis=1)
    results["median_prob"] = _finalize("median_prob", pr_m_med)

    # 5) Same-draw 10% trimmed mean
    pr_m_trim = _trimmed_mean(p_m, frac=0.10, axis=1)
    results["trimmed_mean_10"] = _finalize("trimmed_mean_10", pr_m_trim)

    # 6) ICC-consistent log-odds pooling per node per draw (averaging window evidence cleanly while preserving epistemic theta draws)
    if cal is not None:
        zc = zc_draws.mean(axis=1) / cal["T_coarse"]
        zm = zm_draws.mean(axis=1) / cal["T_miss"]
        zw = (zw_draws.mean(axis=1) + cal["b_wb"]) / cal["T_wb"]
        zg2 = zg2_draws.mean(axis=1) / cal["T_g2"]
    else:
        zc = zc_draws.mean(axis=1)
        zm = zm_draws.mean(axis=1)
        zw = zw_draws.mean(axis=1)
        zg2 = zg2_draws.mean(axis=1)
    pr_m_lo = fuse_from_node_logits(zc, zm, zw, zg2, eps=eps)
    results["icc_logodds_pool"] = _finalize("icc_logodds_pool", pr_m_lo)

    # 7) Tail-risk-aware aggregation: combines mean posterior with tail-risk quantile & high-risk window alert
    # Upweights severe fault tail evidence (highest expected-cost tail fraction) smoothly at alpha_tail = 0.20
    win_risks = (p_win_mean @ COST).min(axis=1)
    tail_thr = np.quantile(win_risks, 0.80)
    tail_mask = win_risks >= tail_thr
    p_tail_m = 0.80 * pr_m_mean + 0.20 * p_m[:, tail_mask, :].mean(axis=1)
    out_tail = _finalize("tail_risk_aware", p_tail_m)
    out_tail["win_risk_q90"] = float(np.quantile(win_risks, 0.90))
    out_tail["high_risk_frac"] = float((win_risks > C_REVIEW).mean())
    results["tail_risk_aware"] = out_tail

    return results


def _mf1_from_cm(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0.0, (2.0 * tp) / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(f1s.mean())


def paired_cluster_bootstrap(
    files: np.ndarray,
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Recording-level paired cluster bootstrap (resampling files with replacement, never windows)."""
    files_arr = np.asarray(files)
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(pred_a, dtype=int)
    pb = None if pred_b is None else np.asarray(pred_b, dtype=int)

    uniq_files = pd.unique(files_arr)
    f_cnt = len(uniq_files)
    cm_a_files = np.zeros((f_cnt, 5, 5), dtype=np.int64)
    cm_b_files = np.zeros((f_cnt, 5, 5), dtype=np.int64) if pb is not None else None
    for j, fn in enumerate(uniq_files):
        m = files_arr == fn
        np.add.at(cm_a_files[j], (y[m], pa[m]), 1)
        if pb is not None:
            np.add.at(cm_b_files[j], (y[m], pb[m]), 1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, f_cnt, size=(n_boot, f_cnt))
    cm_a_boot = cm_a_files[idx].sum(axis=1)  # [B, 5, 5]
    tot_boot = cm_a_boot.sum(axis=(1, 2)).astype(np.float64)
    acc_a_arr = np.trace(cm_a_boot, axis1=1, axis2=2).astype(np.float64) / tot_boot
    mf1_a_arr = np.asarray([_mf1_from_cm(cm_a_boot[b]) for b in range(n_boot)], dtype=np.float64)

    out = {
        "n_files": int(f_cnt),
        "acc_ci95": [round(float(x), 4) for x in np.percentile(acc_a_arr, [2.5, 97.5])],
        "macro_f1_ci95": [round(float(x), 4) for x in np.percentile(mf1_a_arr, [2.5, 97.5])],
    }
    if pb is not None:
        cm_b_boot = cm_b_files[idx].sum(axis=1)
        acc_b_arr = np.trace(cm_b_boot, axis1=1, axis2=2).astype(np.float64) / tot_boot
        mf1_b_arr = np.asarray([_mf1_from_cm(cm_b_boot[b]) for b in range(n_boot)], dtype=np.float64)
        out["delta_acc_ci95"] = [round(float(x), 4) for x in np.percentile(acc_a_arr - acc_b_arr, [2.5, 97.5])]
        out["delta_macro_f1_ci95"] = [round(float(x), 4) for x in np.percentile(mf1_a_arr - mf1_b_arr, [2.5, 97.5])]
    return out

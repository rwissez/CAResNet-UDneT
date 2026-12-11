"""Factorized hierarchical posterior routing and post-fusion calibration for 024.

Combines waveform CAResNet (W) and 8-revolution envelope-order physics (P)
via exact partition factorization:
  - Tooth faults G_tooth = {1: broken, 2: missing_tooth, 4: wear}: handled by P.
  - Non-tooth states G_nontooth = {0: healthy, 3: root_crack}: total mass from P,
    split conditionally by W within {0, 3}.
  - Optional binary wear-vs-broken refinement q_wear inside {1, 4}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
TOOTH_FAULTS = (1, 2, 4)
NON_TOOTH = (0, 3)


def _validate_probs(arr: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 5:
        raise ValueError(f"{name} must have shape [N, 5], got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def factorized_posterior(
    w_prob: np.ndarray,
    p_prob: np.ndarray,
    q_wear: np.ndarray | None = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute partition-consistent hierarchical posterior over 5 classes."""
    w = _validate_probs(w_prob, "w_prob")
    p = _validate_probs(p_prob, "p_prob")
    if w.shape != p.shape:
        raise ValueError(f"shape mismatch: w_prob {w.shape} vs p_prob {p.shape}")

    out = np.zeros_like(p, dtype=np.float64)
    out[:, [1, 2, 4]] = np.clip(p[:, [1, 2, 4]], 0.0, None)

    p_nt = np.clip(p[:, 0] + p[:, 3], 0.0, None)
    w0 = np.clip(w[:, 0], 0.0, None)
    w3 = np.clip(w[:, 3], 0.0, None)
    w_nt = w0 + w3

    safe = w_nt > eps
    frac0 = np.where(safe, w0 / np.where(safe, w_nt, 1.0), 0.5)
    frac3 = np.where(safe, w3 / np.where(safe, w_nt, 1.0), 0.5)
    out[:, 0] = p_nt * frac0
    out[:, 3] = p_nt * frac3

    if q_wear is not None:
        q = np.asarray(q_wear, dtype=np.float64).reshape(-1)
        if len(q) != len(out) or not np.isfinite(q).all():
            raise ValueError("q_wear must be finite with length N")
        q = np.clip(q, eps, 1.0 - eps)
        bw = out[:, 1] + out[:, 4]
        out[:, 4] = bw * q
        out[:, 1] = bw * (1.0 - q)

    out = np.clip(out, 0.0, None)
    row_sums = out.sum(axis=1, keepdims=True)
    out = np.where(row_sums > 0.0, out / np.where(row_sums > 0.0, row_sums, 1.0), 1.0 / 5.0)
    return out


def apply_temperature(prob: np.ndarray, temp: float, eps: float = 1e-12) -> np.ndarray:
    """Apply scalar temperature scaling to a probability matrix via log-probs."""
    if not np.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be positive, got {temp}")
    p = _validate_probs(prob, "prob")
    logits = np.log(np.clip(p, eps, 1.0)) / float(temp)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def fit_post_temperature(
    prob_calib: np.ndarray,
    y_calib: np.ndarray,
    bounds: tuple[float, float] = (0.25, 10.0),
    eps: float = 1e-12,
) -> float:
    """Fit post-fusion scalar temperature minimizing NLL on calibration set."""
    p = _validate_probs(prob_calib, "prob_calib")
    y = np.asarray(y_calib, dtype=int).reshape(-1)
    if len(p) != len(y):
        raise ValueError("prob_calib and y_calib length mismatch")
    logits = np.log(np.clip(p, eps, 1.0))
    idx = np.arange(len(y))

    def nll(log_t: float) -> float:
        scaled = logits / np.exp(log_t)
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        exp_l = np.exp(scaled)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        return float(-np.log(np.clip(probs[idx, y], eps, 1.0)).mean())

    res = minimize_scalar(
        nll,
        bounds=(float(np.log(bounds[0])), float(np.log(bounds[1]))),
        method="bounded",
    )
    return float(np.exp(res.x))


def branch_disagreement(w_prob: np.ndarray, p_prob: np.ndarray, eps: float = 1e-12) -> dict[str, np.ndarray]:
    """Compute per-window branch disagreement diagnostics between W and P."""
    w = _validate_probs(w_prob, "w_prob")
    p = _validate_probs(p_prob, "p_prob")
    if w.shape != p.shape:
        raise ValueError("w_prob and p_prob shape mismatch")

    w_c = np.clip(w, eps, 1.0)
    w_c /= w_c.sum(axis=1, keepdims=True)
    p_c = np.clip(p, eps, 1.0)
    p_c /= p_c.sum(axis=1, keepdims=True)
    m = 0.5 * (w_c + p_c)

    kl_wm = np.sum(w_c * (np.log(w_c) - np.log(m)), axis=1)
    kl_pm = np.sum(p_c * (np.log(p_c) - np.log(m)), axis=1)
    js = np.clip(0.5 * (kl_wm + kl_pm) / np.log(2.0), 0.0, 1.0)
    tv = 0.5 * np.abs(w_c - p_c).sum(axis=1)
    pred_disagree = (w.argmax(axis=1) != p.argmax(axis=1)).astype(float)
    return {"tv": tv, "js": js, "pred_disagree": pred_disagree}


def expected_calibration_error(prob: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    """Compute top-label ECE with uniform confidence bins."""
    p = _validate_probs(prob, "prob")
    y = np.asarray(y_true, dtype=int).reshape(-1)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        if i < bins - 1:
            mask = (conf >= edges[i]) & (conf < edges[i + 1])
        else:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def window_aurc(prob: np.ndarray, y_true: np.ndarray, pred: np.ndarray | None = None) -> float:
    """Compute area under risk-coverage curve sorted by 1 - max(prob)."""
    p = _validate_probs(prob, "prob")
    y = np.asarray(y_true, dtype=int).reshape(-1)
    yhat = p.argmax(axis=1) if pred is None else np.asarray(pred, dtype=int).reshape(-1)
    err = (yhat != y).astype(float)
    order = np.argsort(-p.max(axis=1), kind="mergesort")
    sorted_err = err[order]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, len(err) + 1)
    cov = np.arange(1, len(err) + 1) / len(err)
    return float(np.trapezoid(cum_risk, cov))


def file_bootstrap_ci(
    files: np.ndarray,
    y_true: np.ndarray,
    pred: np.ndarray,
    prob: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, list[float]]:
    """Bootstrap 95% CIs over independent recording files (never windows)."""
    rng = np.random.default_rng(seed)
    files = np.asarray(files)
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(pred, dtype=int)
    names = pd.unique(files)
    file_win_acc = []
    file_vote_ok = []
    file_prob_ok = []
    for f in names:
        m = files == f
        yt = int(y[m][0])
        file_win_acc.append(float((pred[m] == y[m]).mean()))
        vals, cnts = np.unique(pred[m], return_counts=True)
        file_vote_ok.append(float(int(vals[cnts.argmax()]) == yt))
        if prob is not None:
            file_prob_ok.append(float(int(prob[m].mean(axis=0).argmax()) == yt))

    f_win = np.asarray(file_win_acc)
    f_vote = np.asarray(file_vote_ok)
    f_prob = np.asarray(file_prob_ok) if prob is not None else None
    idx = rng.integers(0, len(names), size=(n_boot, len(names)))
    win_boot = f_win[idx].mean(axis=1)
    vote_boot = f_vote[idx].mean(axis=1)
    out = {
        "window_acc_ci95": [round(float(x), 4) for x in np.percentile(win_boot, [2.5, 97.5])],
        "file_vote_ci95": [round(float(x), 4) for x in np.percentile(vote_boot, [2.5, 97.5])],
    }
    if f_prob is not None:
        prob_boot = f_prob[idx].mean(axis=1)
        out["file_prob_ci95"] = [round(float(x), 4) for x in np.percentile(prob_boot, [2.5, 97.5])]
    return out


def compute_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    files: np.ndarray,
    base_pred: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    eps: float = 1e-12,
) -> dict:
    """Compute window-level, file-level, per-class, and calibration metrics."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    p = _validate_probs(prob, "prob")
    yhat = np.asarray(pred, dtype=int).reshape(-1)
    base = np.asarray(base_pred, dtype=int).reshape(-1)
    files_arr = np.asarray(files)

    names = pd.unique(files_arr)
    vote_correct = 0
    prob_correct = 0
    for f in names:
        m = files_arr == f
        yt = int(y[m][0])
        vals, cnts = np.unique(yhat[m], return_counts=True)
        if int(vals[cnts.argmax()]) == yt:
            vote_correct += 1
        if int(p[m].mean(axis=0).argmax()) == yt:
            prob_correct += 1

    one_hot = np.eye(5, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0)).mean())
    cis = file_bootstrap_ci(files_arr, y, yhat, p, n_boot=n_boot, seed=seed)

    recalls = {}
    for idx, cname in enumerate(NAMES):
        mask = y == idx
        recalls[f"{cname}_recall"] = round(float((yhat[mask] == idx).mean()), 4) if mask.any() else None

    wear_pred = yhat == 4
    broken_mask = y == 1
    out = {
        "n_windows": int(len(y)),
        "n_files": int(len(names)),
        "window_acc": round(float((yhat == y).mean()), 4),
        "macro_f1": round(float(f1_score(y, yhat, labels=list(range(5)), average="macro", zero_division=0)), 4),
        "file_vote_acc": round(float(vote_correct / len(names)), 4),
        "file_vote_correct": f"{vote_correct}/{len(names)}",
        "file_prob_acc": round(float(prob_correct / len(names)), 4),
        "file_prob_correct": f"{prob_correct}/{len(names)}",
        **recalls,
        "wear_precision": round(float((y[wear_pred] == 4).mean()), 4) if wear_pred.any() else None,
        "broken_harm": int(((broken_mask) & (yhat != 1)).sum()),
        "fix_vs_W": int(((base != y) & (yhat == y)).sum()),
        "harm_vs_W": int(((base == y) & (yhat != y)).sum()),
        "ece": round(expected_calibration_error(p, y), 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "window_aurc": round(window_aurc(p, y, yhat), 4),
        "window_acc_ci95": cis["window_acc_ci95"],
        "file_vote_ci95": cis["file_vote_ci95"],
        "file_prob_ci95": cis["file_prob_ci95"],
    }
    return out

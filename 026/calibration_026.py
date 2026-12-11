"""Branch 026 calibration modules.

Implements:
  - HierarchicalWBCalibrator (026-B1, primary): partition-preserving binary
    calibration of q_wear on calib I_{14} + post-fusion scalar T_post on calib.
  - QuadraticRegBCTS (026-B2, control): globally strongly convex 5-class BCTS
    with quadratic penalty around tau_ref = 1 / 2.1530, tau in [0.1, 4.0], sum(b) == 0.
  - apply_shift_mod_temperature (026-C1 ablation): dynamic temperature scaling
    applied strictly on bounded log-probabilities log(p + eps).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

_ROOT = Path(__file__).resolve().parents[1]
_DIR_024 = _ROOT / "024"
if str(_DIR_024) not in sys.path:
    sys.path.insert(0, str(_DIR_024))

from routing_factorized import (  # noqa: E402
    apply_temperature,
    factorized_posterior,
    fit_post_temperature,
)

TAU_REF_E2B = 1.0 / 2.153017


def _logit(q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    qc = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0 - eps)
    return np.log(qc / (1.0 - qc))


class HierarchicalWBCalibrator:
    """026-B1: Regularized binary calibration on calib {1, 4} + scalar T_post."""

    def __init__(self, tau_bounds: tuple[float, float] = (0.1, 4.0)) -> None:
        self.tau_bounds = tau_bounds
        self.tau_wb: float = 1.0
        self.b_wb: float = 0.0
        self.t_post: float = 1.0 / TAU_REF_E2B
        self._fitted = False

    def fit(
        self,
        w_prob_cal: np.ndarray,
        p_prob_cal: np.ndarray,
        q_wear_cal: np.ndarray,
        y_cal: np.ndarray,
        lam_tau_wb: float = 0.1,
        lam_b_wb: float = 0.1,
        t_post_bounds: tuple[float, float] = (0.25, 10.0),
        eps: float = 1e-12,
    ) -> "HierarchicalWBCalibrator":
        y = np.asarray(y_cal, dtype=int)
        q = np.asarray(q_wear_cal, dtype=np.float64)
        mask14 = np.isin(y, (1, 4))
        if not mask14.any() or len(np.unique(y[mask14])) < 2:
            raise ValueError("Calibration set must contain both broken (1) and wear (4) windows")

        ell_14 = _logit(q[mask14], eps=eps)
        z_14 = (y[mask14] == 4).astype(np.float64)

        def obj(params: np.ndarray) -> float:
            tau, bias = float(params[0]), float(params[1])
            logits = tau * ell_14 + bias
            # Numerically stable binary cross-entropy
            loss = np.mean(np.logaddexp(0.0, logits) - z_14 * logits)
            reg = 0.5 * lam_tau_wb * (tau - 1.0) ** 2 + 0.5 * lam_b_wb * (bias ** 2)
            return float(loss + reg)

        res = minimize(
            obj,
            x0=np.array([1.0, 0.0], dtype=np.float64),
            bounds=[self.tau_bounds, (-8.0, 8.0)],
            method="L-BFGS-B",
        )
        self.tau_wb = float(res.x[0])
        self.b_wb = float(res.x[1])

        q_tilde = self.calibrate_q_wear(q, eps=eps)
        p_hier = factorized_posterior(w_prob_cal, p_prob_cal, q_wear=q_tilde, eps=eps)
        self.t_post = float(fit_post_temperature(p_hier, y, bounds=t_post_bounds, eps=eps))
        self._fitted = True
        return self

    def calibrate_q_wear(self, q_wear: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        ell = _logit(q_wear, eps=eps)
        q_cal = expit(self.tau_wb * ell + self.b_wb)
        return np.clip(q_cal, eps, 1.0 - eps)

    def predict_unscaled_hier(
        self,
        w_prob: np.ndarray,
        p_prob: np.ndarray,
        q_wear: np.ndarray,
        eps: float = 1e-12,
    ) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("HierarchicalWBCalibrator must be fitted before predict")
        q_tilde = self.calibrate_q_wear(q_wear, eps=eps)
        return factorized_posterior(w_prob, p_prob, q_wear=q_tilde, eps=eps)

    def predict_proba(
        self,
        w_prob: np.ndarray,
        p_prob: np.ndarray,
        q_wear: np.ndarray,
        eps: float = 1e-12,
    ) -> np.ndarray:
        p_hier = self.predict_unscaled_hier(w_prob, p_prob, q_wear, eps=eps)
        return apply_temperature(p_hier, self.t_post, eps=eps)


class QuadraticRegBCTS:
    """026-B2 (Control): Globally strictly convex 5-class Reg-BCTS with sum(b) == 0."""

    def __init__(self, tau_bounds: tuple[float, float] = (0.1, 4.0)) -> None:
        self.tau_bounds = tau_bounds
        self.tau: float = TAU_REF_E2B
        self.b: np.ndarray = np.zeros(5, dtype=np.float64)
        self._fitted = False

    def fit(
        self,
        p_base_cal: np.ndarray,
        y_cal: np.ndarray,
        lam_tau: float = 0.05,
        lam_b: float = 0.05,
        tau_ref: float = TAU_REF_E2B,
        init_params: np.ndarray | None = None,
        eps: float = 1e-12,
    ) -> "QuadraticRegBCTS":
        p = np.asarray(p_base_cal, dtype=np.float64)
        y = np.asarray(y_cal, dtype=int)
        if p.ndim != 2 or p.shape[1] != 5:
            raise ValueError(f"Expected p_base_cal [N, 5], got {p.shape}")
        ell = np.log(np.clip(p, eps, 1.0))
        idx = np.arange(len(y))

        def obj(params: np.ndarray) -> float:
            tau = float(params[0])
            bias = params[1:6]
            logits = tau * ell + bias[None, :]
            lse = logsumexp(logits, axis=1)
            nll = -np.mean(logits[idx, y] - lse)
            reg = 0.5 * lam_tau * (tau - tau_ref) ** 2 + 0.5 * lam_b * float(np.sum(bias ** 2))
            return float(nll + reg)

        x0 = (
            np.asarray(init_params, dtype=np.float64).copy()
            if init_params is not None
            else np.array([tau_ref, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        # Ensure initial bias sum is 0
        x0[1:6] -= np.mean(x0[1:6])

        bounds = [self.tau_bounds] + [(-6.0, 6.0)] * 5
        constraints = [{"type": "eq", "fun": lambda prm: float(np.sum(prm[1:6]))}]
        res = minimize(
            obj,
            x0=x0,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={"ftol": 1e-10, "maxiter": 500},
        )
        self.tau = float(np.clip(res.x[0], self.tau_bounds[0], self.tau_bounds[1]))
        self.b = res.x[1:6] - np.mean(res.x[1:6])
        self._fitted = True
        return self

    def predict_proba(self, p_base: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("QuadraticRegBCTS must be fitted before predict_proba")
        ell = np.log(np.clip(np.asarray(p_base, dtype=np.float64), eps, 1.0))
        logits = self.tau * ell + self.b[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / np.sum(e, axis=1, keepdims=True)


def apply_shift_mod_temperature(
    p_hier: np.ndarray,
    d_align: np.ndarray,
    t_post: float,
    beta: float,
    d_0: float,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale bounded log(p_hier + eps) by T_eff(x) = T_post * (1 + beta * max(0, d_align - d_0)).

    Returns:
      p_cal [B, 5]: strictly normalized calibrated probabilities.
      t_eff [B]:    effective temperature per window.
    """
    p = np.asarray(p_hier, dtype=np.float64)
    d = np.asarray(d_align, dtype=np.float64)
    excess = np.maximum(0.0, d - float(d_0))
    t_eff = float(t_post) * (1.0 + float(beta) * excess)
    ell = np.log(np.clip(p, eps, 1.0))
    scaled = ell / t_eff[:, None]
    scaled -= scaled.max(axis=1, keepdims=True)
    e = np.exp(scaled)
    p_cal = e / np.sum(e, axis=1, keepdims=True)
    return p_cal, t_eff

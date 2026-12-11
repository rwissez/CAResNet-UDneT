"""Branch 026 feature transformations and condition-level physics alignment.

Implements:
  - extract_spectral_energy_ratios: 30-dim dimensionless squared-RMS spectral
    energy ratios, broadband log-energy ratios, cross-channel energy balance,
    normalized fault-harmonic energy fractions, and crest/kurtosis stats.
  - MeanAligner: primary translation isometry u_p - alpha * (mu_2_hat - mu_1)
    with Mahalanobis distance under source Ledoit-Wolf covariance Sigma_1.
  - CoralAligner: secondary damped covariance alignment ablation (eta in [0, 1]).
  - LoadInvariantWB: regularized binary logistic classifier on Train {1, 4}.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PCOLS: tuple[str, ...] = tuple(
    f"ch{ch}_{name}"
    for ch in (0, 1)
    for name in (
        "rms",
        "crest",
        "kurtosis",
        *[
            metric
            for band in (1, 2, 3)
            for metric in (
                f"band{band}_envelope_rms",
                *[
                    f"band{band}_{kind}_h{h}"
                    for kind in ("fault", "side")
                    for h in (1, 2, 3, 4)
                ],
            )
        ],
    )
)

_COL_IDX = {name: i for i, name in enumerate(PCOLS)}


def physics_log1p_from_frame(frame: pd.DataFrame, cols: Sequence[str] = PCOLS) -> np.ndarray:
    """Extract [N, 60] log1p physics features in canonical column order."""
    arr = frame[list(cols)].to_numpy(dtype=np.float64)
    return np.log1p(np.maximum(arr, 0.0))


def raw_physics_from_frame(frame: pd.DataFrame, cols: Sequence[str] = PCOLS) -> np.ndarray:
    """Extract [N, 60] non-negative raw physics features in canonical column order."""
    return np.maximum(frame[list(cols)].to_numpy(dtype=np.float64), 0.0)


def extract_spectral_energy_ratios(u_raw: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute 30-dim load-invariant spectral energy ratios from raw 60-dim physics.

    Coordinate layout ([B, 30]):
      0..5:   r^eng_{c,b} = RMS_{c,b}^2 / (sum_k RMS_{c,k}^2 + eps)
      6..11:  log((RMS_{c,b}^2 + eps) / (rms_c^2 + eps))
      12..14: cross-channel band energy log-balance log((RMS_{0,b}^2+eps)/(RMS_{1,b}^2+eps))
      15..20: cumulative normalized fault-harmonic energy fractions sum_{h=1..4} Fault^2/(RMS^2+eps)
      21..24: channel/band-averaged energy-normalized fault harmonic profile (h=1..4)
      25:     log total sideband-to-harmonic energy ratio across bands and channels
      26..29: scale-free shape stats [ch0_crest, ch1_crest, ch0_kurtosis, ch1_kurtosis]
    """
    u = np.maximum(np.asarray(u_raw, dtype=np.float64), 0.0)
    if u.ndim != 2 or u.shape[1] != 60:
        raise ValueError(f"Expected u_raw shape [B, 60], got {u.shape}")

    n = u.shape[0]
    out = np.zeros((n, 30), dtype=np.float64)

    band_e = np.zeros((n, 2, 3), dtype=np.float64)
    rms_e = np.zeros((n, 2), dtype=np.float64)
    fault_e = np.zeros((n, 2, 3, 4), dtype=np.float64)
    side_e = np.zeros((n, 2, 3, 4), dtype=np.float64)

    for c in (0, 1):
        rms_e[:, c] = u[:, _COL_IDX[f"ch{c}_rms"]] ** 2
        for b_idx, b in enumerate((1, 2, 3)):
            be = u[:, _COL_IDX[f"ch{c}_band{b}_envelope_rms"]] ** 2
            band_e[:, c, b_idx] = be
            for h_idx, h in enumerate((1, 2, 3, 4)):
                fault_e[:, c, b_idx, h_idx] = u[:, _COL_IDX[f"ch{c}_band{b}_fault_h{h}"]] ** 2
                side_e[:, c, b_idx, h_idx] = u[:, _COL_IDX[f"ch{c}_band{b}_side_h{h}"]] ** 2

    # 0..5: band energy ratios r^eng_{c,b}
    tot_band_e = np.sum(band_e, axis=2, keepdims=True) + eps
    r_eng = band_e / tot_band_e
    out[:, 0:3] = r_eng[:, 0, :]
    out[:, 3:6] = r_eng[:, 1, :]

    # 6..11: broadband log-energy ratios
    log_bb = np.log((band_e + eps) / (rms_e[:, :, None] + eps))
    out[:, 6:9] = log_bb[:, 0, :]
    out[:, 9:12] = log_bb[:, 1, :]

    # 12..14: cross-channel band energy log-balance
    out[:, 12:15] = np.log((band_e[:, 0, :] + eps) / (band_e[:, 1, :] + eps))

    # 15..20: cumulative fault-harmonic energy fractions per channel & band
    harm_frac = fault_e / (band_e[:, :, :, None] + eps)
    cum_harm = np.sum(harm_frac, axis=3)  # [B, 2, 3]
    out[:, 15:18] = cum_harm[:, 0, :]
    out[:, 18:21] = cum_harm[:, 1, :]

    # 21..24: channel/band-averaged harmonic profile h=1..4
    out[:, 21:25] = np.mean(harm_frac, axis=(1, 2))

    # 25: total sideband-to-harmonic energy log-ratio
    tot_side = np.sum(side_e, axis=(1, 2, 3))
    tot_fault = np.sum(fault_e, axis=(1, 2, 3))
    out[:, 25] = np.log((tot_side + eps) / (tot_fault + eps))

    # 26..29: crest & kurtosis (log1p-stabilized kurtosis to avoid heavy outlier tails)
    out[:, 26] = u[:, _COL_IDX["ch0_crest"]]
    out[:, 27] = u[:, _COL_IDX["ch1_crest"]]
    out[:, 28] = np.log1p(u[:, _COL_IDX["ch0_kurtosis"]])
    out[:, 29] = np.log1p(u[:, _COL_IDX["ch1_kurtosis"]])
    return out


def _mat_pow_sym(mat: np.ndarray, power: float, floor: float = 1e-6) -> np.ndarray:
    """Symmetric matrix power via clamped eigendecomposition."""
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, floor)
    return (vecs * (vals ** power)) @ vecs.T


class MeanAligner:
    """Primary translation-isometry aligner (eta = 0): u_p - alpha * (mu_2_hat - mu_1)."""

    def __init__(self, alpha: float = 1.0, cov_floor: float = 1e-6) -> None:
        self.alpha = float(alpha)
        self.cov_floor = float(cov_floor)
        self.mu_1: np.ndarray | None = None
        self.sigma_1: np.ndarray | None = None
        self.sigma_1_inv: np.ndarray | None = None
        self.mu_2_hat: np.ndarray | None = None

    def fit(
        self,
        u_src: np.ndarray,
        u_tgt_unlabeled: np.ndarray,
        alpha: float | None = None,
    ) -> "MeanAligner":
        if alpha is not None:
            self.alpha = float(alpha)
        u1 = np.asarray(u_src, dtype=np.float64)
        u2 = np.asarray(u_tgt_unlabeled, dtype=np.float64)
        self.mu_1 = u1.mean(axis=0)
        lw1 = LedoitWolf(assume_centered=False).fit(u1)
        self.sigma_1 = 0.5 * (lw1.covariance_ + lw1.covariance_.T)
        self.sigma_1_inv = _mat_pow_sym(self.sigma_1, -1.0, floor=self.cov_floor)
        self.mu_2_hat = u2.mean(axis=0)
        return self

    def transform(self, u_p: np.ndarray) -> np.ndarray:
        if self.mu_1 is None or self.mu_2_hat is None:
            raise RuntimeError("Aligner must be fitted before transform()")
        u = np.asarray(u_p, dtype=np.float64)
        return u - self.alpha * (self.mu_2_hat - self.mu_1)[None, :]

    def shift_distance(self, u_p_tilde: np.ndarray) -> np.ndarray:
        if self.mu_1 is None or self.sigma_1_inv is None:
            raise RuntimeError("Aligner must be fitted before shift_distance()")
        diff = np.asarray(u_p_tilde, dtype=np.float64) - self.mu_1[None, :]
        sq = np.einsum("ni,ij,nj->n", diff, self.sigma_1_inv, diff)
        return np.sqrt(np.maximum(sq, 0.0))


class CoralAligner(MeanAligner):
    """Secondary damped Ledoit-Wolf CORAL ablation (eta in [0, 1])."""

    def __init__(self, alpha: float = 1.0, eta: float = 0.0, cov_floor: float = 1e-6) -> None:
        super().__init__(alpha=alpha, cov_floor=cov_floor)
        self.eta = float(eta)
        self.sigma_2_hat: np.ndarray | None = None
        self.a_coral: np.ndarray | None = None

    def fit(
        self,
        u_src: np.ndarray,
        u_tgt_unlabeled: np.ndarray,
        alpha: float | None = None,
        eta: float | None = None,
    ) -> "CoralAligner":
        super().fit(u_src, u_tgt_unlabeled, alpha=alpha)
        if eta is not None:
            self.eta = float(eta)
        u2 = np.asarray(u_tgt_unlabeled, dtype=np.float64)
        d = u2.shape[1]
        if self.eta == 0.0:
            self.sigma_2_hat = np.eye(d, dtype=np.float64)
            self.a_coral = np.eye(d, dtype=np.float64)
        else:
            lw2 = LedoitWolf(assume_centered=False).fit(u2)
            self.sigma_2_hat = 0.5 * (lw2.covariance_ + lw2.covariance_.T)
            s1_half = _mat_pow_sym(self.sigma_1, 0.5, floor=self.cov_floor)
            s2_inv_half = _mat_pow_sym(self.sigma_2_hat, -0.5, floor=self.cov_floor)
            coral = s1_half @ s2_inv_half
            self.a_coral = (1.0 - self.eta) * np.eye(d, dtype=np.float64) + self.eta * coral
        return self

    def transform(self, u_p: np.ndarray) -> np.ndarray:
        if self.eta == 0.0 or self.a_coral is None:
            return super().transform(u_p)
        u = np.asarray(u_p, dtype=np.float64)
        mu_tgt_eff = (1.0 - self.alpha) * self.mu_1 + self.alpha * self.mu_2_hat
        centered = u - mu_tgt_eff[None, :]
        return self.mu_1[None, :] + centered @ self.a_coral.T


class LoadInvariantWB:
    """Convex L2 binary classifier for {1: broken, 4: wear} trained strictly on source {1, 4}."""

    def __init__(self, c: float = 0.1) -> None:
        self.c = float(c)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=self.c,
            max_iter=2000,
            class_weight="balanced",
            random_state=0,
        )
        self._fitted = False

    def fit(self, x_wb_train14: np.ndarray, y_bin14: np.ndarray, c: float | None = None) -> "LoadInvariantWB":
        if c is not None:
            self.c = float(c)
            self.clf.set_params(C=self.c)
        x = np.asarray(x_wb_train14, dtype=np.float64)
        y = np.asarray(y_bin14, dtype=int)
        if set(np.unique(y).tolist()) != {0, 1}:
            raise ValueError(f"Expected binary {{0, 1}} targets for LoadInvariantWB, got {np.unique(y)}")
        xs = self.scaler.fit_transform(x)
        self.clf.fit(xs, y)
        self._fitted = True
        return self

    def predict_q_wear(self, x_wb: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LoadInvariantWB must be fitted before predict_q_wear()")
        xs = self.scaler.transform(np.asarray(x_wb, dtype=np.float64))
        return self.clf.predict_proba(xs)[:, 1]

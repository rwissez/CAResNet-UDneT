"""Branch 025 Bayesian Laplace posteriors for P (multinomial) and WB (binary) + IQR jitter."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_021():
    spec = importlib.util.spec_from_file_location("t021", _ROOT / "021" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PhysicsLaplaceModel:
    """Source-fitted L2 LogisticRegression with closed-form Gaussian Laplace posteriors.

    Models epistemic parameter uncertainty via exact Hessian H = X^T W X + alpha * I
    for both 5-class P (block-diagonal Laplace over classes) and binary WB ({1, 4}),
    plus aleatoric feature-noise proxy via within-file IQR perturbations.
    """

    def __init__(self, c_reg: float = 0.1) -> None:
        self.c_reg = float(c_reg)
        self.alpha_reg = 1.0 / float(c_reg)
        self.pcols: list[str] = list(_load_021().PCOLS)

        # P (5-class)
        self.scaler_p = StandardScaler()
        self.clf_p = LogisticRegression(C=self.c_reg, max_iter=2000, class_weight="balanced", random_state=0)
        self.theta_p_map: np.ndarray | None = None    # [5, 61] (with bias col at index 0)
        self.cov_p_blocks: np.ndarray | None = None   # [5, 61, 61]
        self.min_eig_p: float = 0.0

        # WB (binary {1, 4})
        self.scaler_wb = StandardScaler()
        self.clf_wb = LogisticRegression(C=self.c_reg, max_iter=2000, class_weight="balanced", random_state=0)
        self.theta_wb_map: np.ndarray | None = None   # [61]
        self.cov_wb: np.ndarray | None = None         # [61, 61]
        self.min_eig_wb: float = 0.0

        # Source within-file IQR scale (in standardized units) for aleatoric proxy
        self.iqr_std_scale: np.ndarray | None = None

    @staticmethod
    def _augment_bias(xs: np.ndarray) -> np.ndarray:
        return np.concatenate([np.ones((xs.shape[0], 1), dtype=np.float64), xs], axis=1)

    @staticmethod
    def _invert_spd_hessian(h_mat: np.ndarray) -> tuple[np.ndarray, float]:
        sym = 0.5 * (h_mat + h_mat.T)
        eigs = np.linalg.eigvalsh(sym)
        min_eig = float(eigs[0])
        if min_eig <= 0.0:
            sym = sym + (abs(min_eig) + 1e-6) * np.eye(sym.shape[0], dtype=np.float64)
            min_eig = float(np.linalg.eigvalsh(sym)[0])
        cf = cho_factor(sym, lower=True)
        cov = cho_solve(cf, np.eye(sym.shape[0], dtype=np.float64))
        cov = 0.5 * (cov + cov.T)
        return cov, min_eig

    def fit(self, src_frame: pd.DataFrame, zero_cov_debug: bool = False) -> "PhysicsLaplaceModel":
        u_p = np.log1p(np.maximum(src_frame[self.pcols].to_numpy(dtype=np.float64), 0.0))
        y = src_frame["y_true"].to_numpy(dtype=int)

        # 1) Fit 5-class P and compute per-class Fisher-Laplace covariance blocks
        xs_p = self.scaler_p.fit_transform(u_p)
        self.clf_p.fit(xs_p, y)
        # Replicate class_weight="balanced" sample weights for exact Hessian scaling
        cls_counts = np.bincount(y, minlength=5).astype(np.float64)
        sw_p = len(y) / (5.0 * np.maximum(cls_counts[y], 1.0))

        xb_p = self._augment_bias(xs_p)  # [N, 61]
        self.theta_p_map = np.concatenate([self.clf_p.intercept_[:, None], self.clf_p.coef_], axis=1)  # [5, 61]
        logits_p = xb_p @ self.theta_p_map.T
        probs_p = softmax(logits_p, axis=1)

        d_aug = xb_p.shape[1]
        reg_diag = np.diag([1e-4] + [self.alpha_reg] * (d_aug - 1))  # weak prior on intercept
        cov_blocks = np.zeros((5, d_aug, d_aug), dtype=np.float64)
        min_eigs = []
        for c in range(5):
            if zero_cov_debug:
                cov_blocks[c] = np.zeros((d_aug, d_aug), dtype=np.float64)
                min_eigs.append(1.0)
            else:
                w_c = sw_p * probs_p[:, c] * (1.0 - probs_p[:, c])
                xw = xb_p * np.sqrt(np.maximum(w_c, 0.0))[:, None]
                h_c = xw.T @ xw + reg_diag
                cov_c, me = self._invert_spd_hessian(h_c)
                cov_blocks[c] = cov_c
                min_eigs.append(me)
        self.cov_p_blocks = cov_blocks
        self.min_eig_p = float(min(min_eigs))

        # 2) Fit binary WB ({1: 0, 4: 1}) and exact closed-form 61x61 Hessian
        m14 = np.isin(y, (1, 4))
        u_14 = u_p[m14]
        yb = (y[m14] == 4).astype(int)
        xs_wb = self.scaler_wb.fit_transform(u_14)
        self.clf_wb.fit(xs_wb, yb)
        xb_wb = self._augment_bias(xs_wb)
        self.theta_wb_map = np.concatenate([self.clf_wb.intercept_, self.clf_wb.coef_[0]])  # [61]
        if zero_cov_debug:
            self.cov_wb = np.zeros((d_aug, d_aug), dtype=np.float64)
            self.min_eig_wb = 1.0
        else:
            q_hat = expit(xb_wb @ self.theta_wb_map)
            w_wb = len(yb) / (2.0 * np.maximum(np.bincount(yb, minlength=2)[yb], 1.0))
            ww = w_wb * q_hat * (1.0 - q_hat)
            xw_wb = xb_wb * np.sqrt(np.maximum(ww, 0.0))[:, None]
            h_wb = xw_wb.T @ xw_wb + reg_diag
            self.cov_wb, self.min_eig_wb = self._invert_spd_hessian(h_wb)

        # 3) Within-file standardized IQR scale (half-IQR = Gaussian-comparable scale)
        files = src_frame["file"].to_numpy()
        iqrs = []
        for f in pd.unique(files):
            xs_f = xs_p[files == f]
            q75, q25 = np.percentile(xs_f, [75, 25], axis=0)
            iqrs.append((q75 - q25) / 1.349)
        self.iqr_std_scale = np.maximum(np.median(np.stack(iqrs, axis=0), axis=0), 1e-4) * 0.25
        return self

    def sample_posteriors(
        self,
        frame: pd.DataFrame,
        m_samples: int = 30,
        s_jitter: int = 16,
        seed: int = 0,
        jitter_scale: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Draw M joint parameter samples (+ S IQR feature jitters for aleatoric proxy)."""
        rng = np.random.default_rng(seed)
        u_p = np.log1p(np.maximum(frame[self.pcols].to_numpy(dtype=np.float64), 0.0))
        n = len(u_p)

        xs_p = self.scaler_p.transform(u_p)
        xb_p = self._augment_bias(xs_p)
        xs_wb = self.scaler_wb.transform(u_p)
        xb_wb = self._augment_bias(xs_wb)

        p_samples = np.zeros((m_samples, n, 5), dtype=np.float64)
        q_wb_samples = np.zeros((m_samples, n), dtype=np.float64)

        for m in range(m_samples):
            theta_p_m = np.zeros_like(self.theta_p_map)
            for c in range(5):
                cov_c = self.cov_p_blocks[c]
                if np.allclose(cov_c, 0.0):
                    theta_p_m[c] = self.theta_p_map[c]
                else:
                    theta_p_m[c] = rng.multivariate_normal(self.theta_p_map[c], cov_c)
            p_samples[m] = softmax(xb_p @ theta_p_m.T, axis=1)

            if np.allclose(self.cov_wb, 0.0):
                theta_wb_m = self.theta_wb_map
            else:
                theta_wb_m = rng.multivariate_normal(self.theta_wb_map, self.cov_wb)
            q_wb_samples[m] = expit(xb_wb @ theta_wb_m)

        # Deterministic MAP predictions
        p_map = softmax(xb_p @ self.theta_p_map.T, axis=1)
        q_wb_map = expit(xb_wb @ self.theta_wb_map)

        # Physics epistemic uncertainties (MI / std)
        p_mean = np.clip(p_samples.mean(axis=0), 1e-12, 1.0)
        p_mean /= p_mean.sum(axis=1, keepdims=True)
        h_tot_p = -(p_mean * np.log(p_mean)).sum(axis=1)
        h_cond_p = np.mean([-(np.clip(p_samples[m], 1e-12, 1.0) * np.log(np.clip(p_samples[m], 1e-12, 1.0))).sum(axis=1) for m in range(m_samples)], axis=0)
        u_epi_p = np.clip(h_tot_p - h_cond_p, 0.0, None)
        sigma_wb = np.std(q_wb_samples, axis=0)

        # Aleatoric IQR input perturbation under MAP weights
        if jitter_scale > 0.0 and s_jitter > 0:
            pj = np.zeros((s_jitter, n, 5), dtype=np.float64)
            scale_wb_ratio = self.scaler_p.scale_ / np.maximum(self.scaler_wb.scale_, 1e-8)
            for s_idx in range(s_jitter):
                noise = rng.normal(0.0, 1.0, size=xs_p.shape) * (jitter_scale * self.iqr_std_scale[None, :])
                xb_pj = self._augment_bias(xs_p + noise)
                pj[s_idx] = softmax(xb_pj @ self.theta_p_map.T, axis=1)
            u_alea_p = np.var(pj, axis=0).sum(axis=1)
        else:
            u_alea_p = np.zeros(n, dtype=np.float64)

        return {
            "p_samples": p_samples,         # [M, N, 5]
            "q_wb_samples": q_wb_samples,   # [M, N]
            "p_mean": p_mean,               # [N, 5]
            "p_map": p_map,                 # [N, 5]
            "q_wb_map": q_wb_map,           # [N]
            "u_epi_p": u_epi_p,             # [N]
            "u_alea_p": u_alea_p,           # [N]
            "sigma_wb": sigma_wb,           # [N]
        }

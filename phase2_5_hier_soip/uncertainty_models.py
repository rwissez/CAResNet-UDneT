"""Phase 2.5 covariance estimators (CR1, CR1-cen, FP-Neff, Hybrid), joint sampling, SNR_z & shift detectors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from sklearn.covariance import LedoitWolf

try:
    from phase1_study.physics_models import compute_icc_neff
except ImportError:
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "p1_phys_25u", Path(__file__).resolve().parents[1] / "phase1_study/physics_models.py"
    )
    _m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_m)
    compute_icc_neff = _m.compute_icc_neff


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    w_map = {int(c): len(y) / (len(classes) * float(cnt)) for c, cnt in zip(classes, counts)}
    return np.asarray([w_map[int(v)] for v in y], dtype=np.float64)


def _invert_spd(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigs = np.linalg.eigvalsh(sym)
    if float(eigs[0]) <= 1e-9:
        sym = sym + (abs(float(eigs[0])) + 1e-6) * np.eye(sym.shape[0], dtype=np.float64)
    cf = cho_factor(sym, lower=True)
    inv = cho_solve(cf, np.eye(sym.shape[0], dtype=np.float64))
    return 0.5 * (inv + inv.T)


class NodeCovarianceBundle:
    """Computes and stores PSD covariances and exact sampling factors for one BinaryPhysicsNode."""

    def __init__(self, node, alpha_0: float = 10.0) -> None:
        self.node = node
        self.alpha_0 = float(alpha_0)

        xb = node.xb_train
        y = node.y_train
        files = node.files_train
        theta = node.theta_map
        d_aug = xb.shape[1]
        n_tr = node.n_train
        f_cnt = node.n_clusters

        sw = _balanced_weights(y) if node.balanced else np.ones(n_tr, dtype=np.float64)
        p_hat = expit(xb @ theta)
        w_diag = sw * p_hat * (1.0 - p_hat)
        xw = xb * np.sqrt(np.maximum(w_diag, 0.0))[:, None]
        fisher_full = xw.T @ xw

        alpha_full = 1.0 / node.c_used
        h_naive = fisher_full + np.diag([1e-4] + [alpha_full] * (d_aug - 1))
        cov_naive = _invert_spd(h_naive)

        # ICC effective sample size
        self.n_eff_icc, self.med_icc = compute_icc_neff(xb[:, 1:], y, files)

        # Cluster CR1 (uncentered & centered)
        scores = xb * (sw * (y - p_hat))[:, None]
        g_list = [scores[files == fn].sum(axis=0) for fn in pd.unique(files)]
        g_mat = np.stack(g_list, axis=0)  # [F, d_aug]
        g_cen = g_mat - g_mat.mean(axis=0, keepdims=True)
        cr1_mult = float(f_cnt) / float(f_cnt - 1)

        fac_cr1 = np.sqrt(cr1_mult) * (cov_naive @ g_mat.T)
        cov_cr1 = 0.5 * (fac_cr1 @ fac_cr1.T + (fac_cr1 @ fac_cr1.T).T)

        fac_cr1_cen = np.sqrt(cr1_mult) * (cov_naive @ g_cen.T)
        cov_cr1_cen = 0.5 * (fac_cr1_cen @ fac_cr1_cen.T + (fac_cr1_cen @ fac_cr1_cen.T).T)

        # Fixed-Prior Tempered Neff-Laplace (prior alpha_0 fixed independently of N)
        scale_neff = self.n_eff_icc / float(n_tr)
        h_fp = scale_neff * fisher_full + np.diag([1e-4] + [self.alpha_0] * (d_aug - 1))
        cov_fp = _invert_spd(h_fp)
        fac_fp = np.linalg.cholesky(cov_fp + 1e-12 * np.eye(d_aug))

        # Hybrid: Sigma_CR1-cen + P_null Sigma_FP P_null (exact full-rank PSD)
        ev_c, vec_c = np.linalg.eigh(cov_cr1_cen)
        null_mask = ev_c <= 1e-10 * max(float(ev_c.max()), 1e-12)
        p_null = vec_c[:, null_mask] @ vec_c[:, null_mask].T
        fac_null = p_null @ fac_fp
        cov_hyb = 0.5 * ((cov_cr1_cen + fac_null @ fac_null.T) + (cov_cr1_cen + fac_null @ fac_null.T).T)
        fac_hyb = np.concatenate([fac_cr1_cen, fac_null], axis=1)

        self.covs = {
            "naive_laplace": cov_naive,
            "cluster_cr1": cov_cr1,
            "cluster_cr1_cen": cov_cr1_cen,
            "fp_neff_laplace": cov_fp,
            "hybrid_cr1_fp_null": cov_hyb,
        }
        self.factors = {
            "naive_laplace": np.linalg.cholesky(cov_naive + 1e-12 * np.eye(d_aug)),
            "cluster_cr1": fac_cr1,
            "cluster_cr1_cen": fac_cr1_cen,
            "fp_neff_laplace": fac_fp,
            "hybrid_cr1_fp_null": fac_hyb,
        }

    def diagnostics(self, name: str) -> dict:
        cov = self.covs[name]
        ev = np.linalg.eigvalsh(cov)
        max_ev = float(ev.max())
        min_ev = float(ev.min())
        pos = ev[ev > 1e-10 * max(max_ev, 1e-12)]
        rk = int(len(pos))
        cond = float(max_ev / pos.min()) if rk > 0 else float("inf")
        return {
            "estimator": name,
            "d_aug": int(cov.shape[0]),
            "rank": rk,
            "trace": round(float(ev.sum()), 4),
            "max_eig": round(max_ev, 4),
            "min_eig": min_ev,
            "cond_pos": cond,
        }

    def sample_logits(
        self,
        xb: np.ndarray,
        cov_type: str,
        m_samples: int = 30,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mu_z [N], sigma_z [N], z_draws [M, N])."""
        mu_z = xb @ self.node.theta_map
        if cov_type == "MAP_det":
            z_draws = np.repeat(mu_z[None, :], m_samples, axis=0)
            return mu_z, np.zeros_like(mu_z), z_draws
        cov = self.covs[cov_type]
        var_z = np.clip(np.einsum("ni,ij,nj->n", xb, cov, xb), 0.0, None)
        sigma_z = np.sqrt(var_z)
        fac = self.factors[cov_type]
        rng = np.random.default_rng(seed)
        xi = rng.standard_normal(size=(m_samples, fac.shape[1]))
        thetas = self.node.theta_map[None, :] + xi @ fac.T
        z_draws = thetas @ xb.T
        return mu_z, sigma_z, z_draws


def compute_hierarchical_snr(
    prob_mean: np.ndarray,
    mu_c: np.ndarray,
    sig_c: np.ndarray,
    mu_m: np.ndarray,
    sig_m: np.ndarray,
    mu_w: np.ndarray,
    sig_w: np.ndarray,
    mu_g2: np.ndarray,
    sig_g2: np.ndarray,
    eps: float = 1e-8,
) -> np.ndarray:
    """Margin-normalized logit SNR: distance (in parameter stds) to the active edge boundary."""
    pred = prob_mean.argmax(axis=1)
    snr_c = np.abs(mu_c) / np.sqrt(sig_c**2 + eps)
    snr_m = np.abs(mu_m) / np.sqrt(sig_m**2 + eps)
    snr_w = np.abs(mu_w) / np.sqrt(sig_w**2 + eps)
    snr_g2 = np.abs(mu_g2) / np.sqrt(sig_g2**2 + eps)

    out = np.empty(len(pred), dtype=np.float64)
    # For G2 predictions (0, 3): min SNR across coarse gate and g2 gate
    m_g2 = np.isin(pred, (0, 3))
    out[m_g2] = np.minimum(snr_c[m_g2], snr_g2[m_g2])
    # For Missing (2): min SNR across coarse gate and missing gate
    m_2 = pred == 2
    out[m_2] = np.minimum(snr_c[m_2], snr_m[m_2])
    # For Broken/Wear (1, 4): min SNR across coarse, missing, and wb gates
    m_14 = np.isin(pred, (1, 4))
    out[m_14] = np.minimum(snr_c[m_14], np.minimum(snr_m[m_14], snr_w[m_14]))
    return out


class SourceManifoldShiftDetector:
    """Class-conditional Ledoit-Wolf Mahalanobis shift + source-OOF empirical CDF scorer."""

    def __init__(self) -> None:
        self.mu_by_cls: dict[int, np.ndarray] = {}
        self.prec_: np.ndarray | None = None
        self.mean_scale_: np.ndarray | None = None
        self.std_scale_: np.ndarray | None = None
        self.src_sorted_dists: np.ndarray | None = None

    def fit(self, x_tr: np.ndarray, y_tr: np.ndarray, x_oof: np.ndarray | None = None) -> "SourceManifoldShiftDetector":
        x = np.asarray(x_tr, dtype=np.float64)
        y = np.asarray(y_tr, dtype=int)
        self.mean_scale_ = x.mean(axis=0, keepdims=True)
        self.std_scale_ = np.maximum(x.std(axis=0, keepdims=True), 1e-8)
        xs = (x - self.mean_scale_) / self.std_scale_

        # Fit shared within-class shrinkage precision so distances are comparable across faults
        resids = np.empty_like(xs)
        for c in np.unique(y):
            mc = y == c
            mu_c = xs[mc].mean(axis=0)
            self.mu_by_cls[int(c)] = mu_c
            resids[mc] = xs[mc] - mu_c

        lw = LedoitWolf(assume_centered=True).fit(resids)
        self.prec_ = lw.precision_

        ref = xs if x_oof is None else (np.asarray(x_oof, dtype=np.float64) - self.mean_scale_) / self.std_scale_
        self.src_sorted_dists = np.sort(self._dist_from_scaled(ref))
        return self

    def _dist_from_scaled(self, xs: np.ndarray) -> np.ndarray:
        dists = []
        for mu_c in self.mu_by_cls.values():
            diff = xs - mu_c[None, :]
            d2 = np.einsum("ni,ij,nj->n", diff, self.prec_, diff)
            dists.append(np.sqrt(np.clip(d2, 0.0, None)))
        return np.min(np.stack(dists, axis=1), axis=1)

    def score(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (raw nearest Mahalanobis distance d, source-OOF empirical CDF quantile q in [0,1])."""
        xs = (np.asarray(x, dtype=np.float64) - self.mean_scale_) / self.std_scale_
        d = self._dist_from_scaled(xs)
        q = np.searchsorted(self.src_sorted_dists, d, side="right") / float(len(self.src_sorted_dists))
        return d, np.clip(q, 0.0, 1.0)


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (natural log, bounded in [0, ln 2])."""
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0)
    q_c = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0)
    p_c /= p_c.sum(axis=-1, keepdims=True)
    q_c /= q_c.sum(axis=-1, keepdims=True)
    m = 0.5 * (p_c + q_c)
    kl_p = (p_c * (np.log(p_c) - np.log(m))).sum(axis=-1)
    kl_q = (q_c * (np.log(q_c) - np.log(m))).sum(axis=-1)
    return np.clip(0.5 * (kl_p + kl_q), 0.0, None)

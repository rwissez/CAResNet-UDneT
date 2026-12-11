"""Phase 1 physics hierarchy (ID-HierPhys) and scale-consistent covariance estimators."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]


def _load_t021_pcols() -> list[str]:
    spec = importlib.util.spec_from_file_location("t021_p1", ROOT / "021/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.PCOLS)


PCOLS: tuple[str, ...] = tuple(_load_t021_pcols())
ORDER48_COLS: tuple[str, ...] = tuple(c for c in PCOLS if ("_fault_" in c or "_side_" in c))
assert len(PCOLS) == 60 and len(ORDER48_COLS) == 48


def extract_log1p_x(frame: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    x = frame[list(cols)].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Invalid negative or non-finite physics features")
    return np.log1p(x)


def compute_icc_neff(x_std: np.ndarray, y: np.ndarray, files: np.ndarray) -> tuple[float, float]:
    """Compute recording-level effective sample size via median within-class ANOVA ICC."""
    y_arr = np.asarray(y, dtype=int)
    f_arr = np.asarray(files)
    iccs: list[float] = []
    file_sizes: list[int] = []
    for f in pd.unique(f_arr):
        file_sizes.append(int((f_arr == f).sum()))

    for c in np.unique(y_arr):
        mc = y_arr == c
        fc = f_arr[mc]
        uf = pd.unique(fc)
        if len(uf) < 2:
            continue
        Xc = x_std[mc]
        ns = np.array([(fc == f).sum() for f in uf], dtype=np.float64)
        N_c = float(ns.sum())
        if N_c <= len(uf):
            continue
        n0 = (N_c - float(np.sum(ns**2)) / N_c) / (len(uf) - 1.0)
        gmean = Xc.mean(axis=0)
        fmeans = np.stack([Xc[fc == f].mean(axis=0) for f in uf], axis=0)
        ssb = np.sum(ns[:, None] * (fmeans - gmean) ** 2, axis=0)
        ssw = sum(np.sum((Xc[fc == f] - fmeans[j]) ** 2, axis=0) for j, f in enumerate(uf))
        msb = ssb / max(len(uf) - 1.0, 1.0)
        msw = ssw / max(N_c - len(uf), 1.0)
        icc_dim = np.clip((msb - msw) / np.maximum(msb + (n0 - 1.0) * msw, 1e-12), 0.0, 1.0)
        iccs.append(float(np.median(icc_dim)))

    med_icc = float(np.median(iccs)) if iccs else 0.0
    n_eff = float(sum(nf / (1.0 + (nf - 1.0) * med_icc) for nf in file_sizes))
    return n_eff, med_icc


def _augment_bias(xs: np.ndarray) -> np.ndarray:
    return np.concatenate([np.ones((xs.shape[0], 1), dtype=np.float64), xs], axis=1)


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    y_arr = np.asarray(y, dtype=int)
    classes, counts = np.unique(y_arr, return_counts=True)
    w_map = {int(c): len(y_arr) / (len(classes) * float(cnt)) for c, cnt in zip(classes, counts)}
    return np.asarray([w_map[int(v)] for v in y_arr], dtype=np.float64)


def _invert_spd(mat: np.ndarray) -> tuple[np.ndarray, float]:
    sym = 0.5 * (mat + mat.T)
    eigs = np.linalg.eigvalsh(sym)
    min_eig = float(eigs[0])
    if min_eig <= 1e-9:
        sym = sym + (abs(min_eig) + 1e-6) * np.eye(sym.shape[0], dtype=np.float64)
        min_eig = float(np.linalg.eigvalsh(sym)[0])
    cf = cho_factor(sym, lower=True)
    inv = cho_solve(cf, np.eye(sym.shape[0], dtype=np.float64))
    return 0.5 * (inv + inv.T), min_eig


class BinaryTaskBayesianModel:
    """Binary logistic classifier supporting scale-invariant C and 4 covariance estimators:
    - 'naive_laplace': unscaled window Hessian H = X^T W X + alpha I (baseline reproduction)
    - 'neff_laplace': ICC-derived effective sample size scaling of both likelihood and prior
    - 'cluster_cr1': finite-cluster F/(F-1) Huber-White sandwich (rank <= F)
    - 'loso_jackknife': cross-speed leave-one-speed-out dispersion (rank <= K)
    - 'neff_plus_loso': additive sum of Neff-Laplace + LOSO-Jackknife dispersion
    """

    def __init__(
        self,
        cols: Sequence[str],
        c_ref: float = 0.1,
        n_ref: float | None = None,
        balanced: bool = False,
    ) -> None:
        self.cols = tuple(cols)
        self.c_ref = float(c_ref)
        self.n_ref = float(n_ref) if n_ref is not None else None
        self.balanced = bool(balanced)

        self.scaler = StandardScaler()
        self.c_used: float = float(c_ref)
        self.lambda_mean: float = 0.0
        self.theta_map: np.ndarray | None = None  # [D+1]
        self.n_train: int = 0
        self.n_clusters: int = 0
        self.n_eff_icc: float = 0.0
        self.med_icc: float = 0.0

        # Covariance matrices and exact low-rank sampling factors [D+1, r]
        self.covs: dict[str, np.ndarray] = {}
        self.factors: dict[str, np.ndarray] = {}
        self.min_eigs: dict[str, float] = {}

    def fit(self, df: pd.DataFrame, y_bin: np.ndarray) -> "BinaryTaskBayesianModel":
        u = extract_log1p_x(df, self.cols)
        y = np.asarray(y_bin, dtype=int).reshape(-1)
        files = df["file"].to_numpy()
        speeds = df["speed"].to_numpy(dtype=float)

        self.n_train = len(y)
        self.n_clusters = int(len(pd.unique(files)))
        if self.n_clusters < 2:
            raise ValueError("Need at least 2 independent recordings for cluster/ICC estimation")

        xs = self.scaler.fit_transform(u)
        xb = _augment_bias(xs)
        d_aug = xb.shape[1]

        # Exact sklearn C(N) scaling preserving mean penalized log-likelihood
        if self.n_ref is not None:
            self.c_used = self.c_ref * (self.n_ref / float(self.n_train))
        else:
            self.c_used = self.c_ref
        self.lambda_mean = 1.0 / (self.c_used * float(self.n_train))
        alpha_full = 1.0 / self.c_used

        clf = LogisticRegression(
            C=self.c_used,
            class_weight="balanced" if self.balanced else None,
            max_iter=3000,
            tol=1e-8,
            random_state=0,
        ).fit(xs, y)
        self.theta_map = np.concatenate([clf.intercept_, clf.coef_[0]]).astype(np.float64)

        p_hat = expit(xb @ self.theta_map)
        sw = _balanced_weights(y) if self.balanced else np.ones(self.n_train, dtype=np.float64)
        w_diag = sw * p_hat * (1.0 - p_hat)
        xw = xb * np.sqrt(np.maximum(w_diag, 0.0))[:, None]
        fisher_full = xw.T @ xw

        # 1) Naive Laplace (window-count Hessian, baseline comparator)
        reg_full = np.diag([1e-4] + [alpha_full] * (d_aug - 1))
        h_naive = fisher_full + reg_full
        cov_naive, me_naive = _invert_spd(h_naive)
        self.covs["naive_laplace"] = cov_naive
        self.min_eigs["naive_laplace"] = me_naive
        self.factors["naive_laplace"] = np.linalg.cholesky(cov_naive + 1e-12 * np.eye(d_aug))

        # 2) Recording-level ICC Neff-Laplace (both likelihood & prior scaled consistently to N_eff)
        self.n_eff_icc, self.med_icc = compute_icc_neff(xs, y, files)
        scale_neff = self.n_eff_icc / float(self.n_train)
        alpha_eff = self.n_eff_icc * self.lambda_mean
        reg_eff = np.diag([1e-4] + [alpha_eff] * (d_aug - 1))
        h_neff = scale_neff * fisher_full + reg_eff
        cov_neff, me_neff = _invert_spd(h_neff)
        self.covs["neff_laplace"] = cov_neff
        self.min_eigs["neff_laplace"] = me_neff
        self.factors["neff_laplace"] = np.linalg.cholesky(cov_neff + 1e-12 * np.eye(d_aug))

        # 3) Finite-Cluster Corrected Sandwich CR1: (F / (F - 1)) * H^{-1} (sum_f g_f g_f^T) H^{-1}
        res_w = sw * (y - p_hat)
        scores_i = xb * res_w[:, None]  # [N, D+1]
        g_list = []
        for f in pd.unique(files):
            g_list.append(scores_i[files == f].sum(axis=0))
        g_mat = np.stack(g_list, axis=0)  # [F, D+1]
        cr1_mult = float(self.n_clusters) / float(self.n_clusters - 1)
        factor_cr1 = np.sqrt(cr1_mult) * (cov_naive @ g_mat.T)  # [D+1, F]
        cov_cr1 = factor_cr1 @ factor_cr1.T
        cov_cr1 = 0.5 * (cov_cr1 + cov_cr1.T)
        self.covs["cluster_cr1"] = cov_cr1
        self.factors["cluster_cr1"] = factor_cr1
        self.min_eigs["cluster_cr1"] = float(np.linalg.eigvalsh(cov_cr1)[0])

        # 4) LOSO-Speed Jackknife domain sensitivity dispersion in common full-source standardized basis
        uniq_spds = sorted(np.unique(speeds).tolist())
        if len(uniq_spds) >= 2:
            thetas_k = []
            for spd in uniq_spds:
                keep = speeds != spd
                n_k = int(keep.sum())
                c_k = 1.0 / (self.lambda_mean * float(n_k))
                clf_k = LogisticRegression(
                    C=c_k,
                    class_weight="balanced" if self.balanced else None,
                    max_iter=3000,
                    tol=1e-8,
                    random_state=0,
                ).fit(xs[keep], y[keep])
                thetas_k.append(np.concatenate([clf_k.intercept_, clf_k.coef_[0]]).astype(np.float64))
            th_k = np.stack(thetas_k, axis=0)  # [K, D+1]
            th_bar = th_k.mean(axis=0, keepdims=True)
            k_cnt = len(uniq_spds)
            factor_loso = np.sqrt((k_cnt - 1.0) / k_cnt) * (th_k - th_bar).T  # [D+1, K]
            cov_loso = factor_loso @ factor_loso.T
            cov_loso = 0.5 * (cov_loso + cov_loso.T)
        else:
            factor_loso = np.zeros((d_aug, 1), dtype=np.float64)
            cov_loso = np.zeros((d_aug, d_aug), dtype=np.float64)
        self.covs["loso_jackknife"] = cov_loso
        self.factors["loso_jackknife"] = factor_loso
        self.min_eigs["loso_jackknife"] = float(np.linalg.eigvalsh(cov_loso)[0])

        # 5) Additive combination: Neff-Laplace + LOSO-Jackknife
        cov_comb = 0.5 * ((cov_neff + cov_loso) + (cov_neff + cov_loso).T)
        self.covs["neff_plus_loso"] = cov_comb
        self.factors["neff_plus_loso"] = np.concatenate([self.factors["neff_laplace"], factor_loso], axis=1)
        self.min_eigs["neff_plus_loso"] = float(np.linalg.eigvalsh(cov_comb)[0])
        return self

    def design_matrix(self, df: pd.DataFrame) -> np.ndarray:
        u = extract_log1p_x(df, self.cols)
        xs = self.scaler.transform(u)
        return _augment_bias(xs)

    def predict_with_uncertainty(
        self,
        df: pd.DataFrame,
        cov_type: str = "neff_laplace",
        m_samples: int = 30,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        xb = self.design_matrix(df)
        mu_z = xb @ self.theta_map
        p_map = expit(mu_z)
        cov = self.covs[cov_type]
        var_z = np.clip(np.einsum("ni,ij,nj->n", xb, cov, xb), 0.0, None)
        sigma_z = np.sqrt(var_z)

        # Analytical probit-marginalized expectation as sanity check
        p_probit = expit(mu_z / np.sqrt(1.0 + (np.pi / 8.0) * var_z))

        factor = self.factors[cov_type]  # [D+1, R]
        rng = np.random.default_rng(seed)
        xi = rng.standard_normal(size=(m_samples, factor.shape[1]))  # [M, R]
        thetas = self.theta_map[None, :] + xi @ factor.T  # [M, D+1]
        z_m = thetas @ xb.T  # [M, N]
        p_m = np.clip(expit(z_m), 1e-12, 1.0 - 1e-12)
        p_mean = p_m.mean(axis=0)

        h_tot = -(p_mean * np.log(p_mean) + (1.0 - p_mean) * np.log(1.0 - p_mean))
        h_cond = -(p_m * np.log(p_m) + (1.0 - p_m) * np.log(1.0 - p_m)).mean(axis=0)
        u_epi_mi = np.clip(h_tot - h_cond, 0.0, None)

        return {
            "mu_z": mu_z,
            "sigma_z": sigma_z,
            "p_map": p_map,
            "p_probit": p_probit,
            "p_samples": p_m,      # [M, N]
            "p_mean": p_mean,      # [N]
            "u_epi_mi": u_epi_mi,  # [N]
            "p_std": np.std(p_m, axis=0),
        }


class IDHierPhysModel:
    """Invariance-Decoupled Hierarchical Physics Classifier (Track A1 + Track B1):
      - Coarse G1={1,2,4} vs G2={0,3}: All60 (uses energy + order), natural priors
      - Missing vs {Broken, Wear} inside G1: Order48, natural priors
      - Wear vs Broken inside {1, 4}: Order48 (strictly dimensionless), balanced priors
    """

    def __init__(self, c_ref: float = 0.1, scale_invariant: bool = True) -> None:
        self.c_ref = float(c_ref)
        self.scale_invariant = bool(scale_invariant)
        # Anchor N_ref to canonical 300-window training counts (Coarse=6000, Missing=3600, WB=2400)
        self.coarse = BinaryTaskBayesianModel(PCOLS, c_ref=c_ref, n_ref=6000 if scale_invariant else None, balanced=False)
        self.missing = BinaryTaskBayesianModel(ORDER48_COLS, c_ref=c_ref, n_ref=3600 if scale_invariant else None, balanced=False)
        self.wb = BinaryTaskBayesianModel(ORDER48_COLS, c_ref=c_ref, n_ref=2400 if scale_invariant else None, balanced=True)

    def fit(self, df_src: pd.DataFrame) -> "IDHierPhysModel":
        y = df_src["y_true"].to_numpy(dtype=int)
        self.coarse.fit(df_src, np.isin(y, (1, 2, 4)).astype(int))

        m_g1 = np.isin(y, (1, 2, 4))
        self.missing.fit(df_src.loc[m_g1].reset_index(drop=True), (y[m_g1] == 2).astype(int))

        m_14 = np.isin(y, (1, 4))
        self.wb.fit(df_src.loc[m_14].reset_index(drop=True), (y[m_14] == 4).astype(int))
        return self

    def predict(
        self,
        df: pd.DataFrame,
        cov_type: str = "neff_laplace",
        m_samples: int = 30,
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        rc = self.coarse.predict_with_uncertainty(df, cov_type=cov_type, m_samples=m_samples, seed=seed)
        rm = self.missing.predict_with_uncertainty(df, cov_type=cov_type, m_samples=m_samples, seed=seed + 101)
        rw = self.wb.predict_with_uncertainty(df, cov_type=cov_type, m_samples=m_samples, seed=seed + 202)

        # Deterministic MAP conditionals: [N, 3] = (broken, missing, wear)
        g_map = rc["p_map"]
        pm_map = rm["p_map"]
        pw_map = rw["p_map"]
        q_tooth_map = np.column_stack([(1.0 - pm_map) * (1.0 - pw_map), pm_map, (1.0 - pm_map) * pw_map])

        # Draw-level conditionals: [M, N]
        g_m = rc["p_samples"]
        pm_m = rm["p_samples"]
        pw_m = rw["p_samples"]
        q_tooth_m = np.stack([(1.0 - pm_m) * (1.0 - pw_m), pm_m, (1.0 - pm_m) * pw_m], axis=-1)  # [M, N, 3]

        return {
            "g1_map": g_map,
            "q_tooth_map": q_tooth_map,
            "g1_samples": g_m,
            "q_tooth_samples": q_tooth_m,
            "q_wb_map": pw_map,
            "q_wb_samples": pw_m,
            "sigma_z_coarse": rc["sigma_z"],
            "sigma_z_miss": rm["sigma_z"],
            "sigma_z_wb": rw["sigma_z"],
            "u_epi_coarse": rc["u_epi_mi"],
            "u_epi_miss": rm["u_epi_mi"],
            "u_epi_wb": rw["u_epi_mi"],
            "p_wb_probit": rw["p_probit"],
        }


def fuse_hierarchical_5class(
    g1: np.ndarray,      # [..., N]
    q_tooth: np.ndarray, # [..., N, 3] -> classes (1, 2, 4)
    q_w2: np.ndarray,    # [..., N, 2] -> classes (0, 3)
    eps: float = 1e-12,
) -> np.ndarray:
    """Partition-consistent 5-class fusion supporting both deterministic [N, *] and MC [M, N, *]."""
    g = np.clip(np.asarray(g1, dtype=np.float64), eps, 1.0 - eps)
    qt = np.clip(np.asarray(q_tooth, dtype=np.float64), 0.0, None)
    qw = np.clip(np.asarray(q_w2, dtype=np.float64), 0.0, None)
    qt /= np.clip(qt.sum(axis=-1, keepdims=True), eps, None)
    qw /= np.clip(qw.sum(axis=-1, keepdims=True), eps, None)

    out_shape = (*g.shape, 5)
    p = np.zeros(out_shape, dtype=np.float64)
    p[..., [1, 2, 4]] = g[..., None] * qt
    p[..., [0, 3]] = (1.0 - g)[..., None] * qw
    p = np.clip(p, eps, 1.0)
    p /= p.sum(axis=-1, keepdims=True)
    return p

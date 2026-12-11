"""Phase 2.5 Hier-SOIP classification architecture and partition-conserving node calibration."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

try:
    from phase1_study.physics_models import ORDER48_COLS, PCOLS, extract_log1p_x
except ImportError:
    spec = importlib.util.spec_from_file_location("p1_phys_25", ROOT / "phase1_study/physics_models.py")
    _m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_m)
    ORDER48_COLS = _m.ORDER48_COLS
    PCOLS = _m.PCOLS
    extract_log1p_x = _m.extract_log1p_x


BANDNORM_MODES = (
    "none",
    "band_center",
    "band_med_center",
    "band_zscore",
    "band_rel_log",
    "raw_plus_band_center",
)

SPEEDPROJ_MODES = (
    "none",
    "orth_proj",
    "speed_resid",
    "speed_resid_ridge",
)


def transform_bandnorm(df: pd.DataFrame, cols: Sequence[str] = ORDER48_COLS, mode: str = "none") -> np.ndarray:
    """Apply within-(channel, band) normalization on the 48 order features (6 blocks x 8 orders)."""
    if mode not in BANDNORM_MODES:
        raise ValueError(f"Unknown BandNorm mode: {mode}")
    r = df[list(cols)].to_numpy(dtype=np.float64)
    if not np.isfinite(r).all() or (r < 0).any():
        raise ValueError("Invalid negative or non-finite Order48 values")
    u = np.log1p(r)
    if mode == "none":
        return u

    if len(cols) != 48:
        raise ValueError(f"BandNorm assumes 6x8=48 blocks, got {len(cols)}")

    b_u = u.reshape(-1, 6, 8)
    if mode == "band_center":
        return (b_u - b_u.mean(axis=2, keepdims=True)).reshape(-1, 48)
    if mode == "band_med_center":
        return (b_u - np.median(b_u, axis=2, keepdims=True)).reshape(-1, 48)
    if mode == "band_zscore":
        mu = b_u.mean(axis=2, keepdims=True)
        sd = b_u.std(axis=2, keepdims=True) + 1e-6
        return ((b_u - mu) / sd).reshape(-1, 48)
    if mode == "band_rel_log":
        b_r = r.reshape(-1, 6, 8)
        b_mean = b_r.mean(axis=2, keepdims=True) + 1e-6
        return np.log((b_r + 1e-6) / b_mean).reshape(-1, 48)
    if mode == "raw_plus_band_center":
        centered = (b_u - b_u.mean(axis=2, keepdims=True)).reshape(-1, 48)
        return np.hstack([u, centered])
    raise AssertionError(mode)


class SpeedProjector:
    """Source-only linear speed deconfounding fitted strictly on training split."""

    def __init__(self, mode: str = "none", ridge_gamma: float = 0.0) -> None:
        if mode not in SPEEDPROJ_MODES:
            raise ValueError(f"Unknown SpeedProj mode: {mode}")
        self.mode = mode
        self.ridge_gamma = float(ridge_gamma)
        self.v_unit: np.ndarray | None = None
        self.beta_spd: np.ndarray | None = None
        self.speed_mean: float = 0.0

    def fit(self, xs: np.ndarray, y: np.ndarray, speeds: np.ndarray) -> "SpeedProjector":
        d = xs.shape[1]
        y_arr = np.asarray(y, dtype=int)
        s_arr = np.asarray(speeds, dtype=np.float64)
        self.speed_mean = float(s_arr.mean())

        if self.mode == "none":
            return self

        if self.mode == "orth_proj":
            cov_sum = np.zeros(d, dtype=np.float64)
            for c in np.unique(y_arr):
                mc = y_arr == c
                if int(mc.sum()) < 2:
                    continue
                xc = xs[mc] - xs[mc].mean(axis=0, keepdims=True)
                sc = s_arr[mc] - s_arr[mc].mean()
                cov_sum += (xc * sc[:, None]).mean(axis=0)
            norm = float(np.linalg.norm(cov_sum))
            self.v_unit = cov_sum / norm if norm > 1e-12 else np.zeros(d, dtype=np.float64)
            return self

        # Pooled within-class linear slope dx / dspeed (strictly from training speeds)
        num = np.zeros(d, dtype=np.float64)
        den = 0.0
        for c in np.unique(y_arr):
            mc = y_arr == c
            if int(mc.sum()) < 2:
                continue
            xc = xs[mc] - xs[mc].mean(axis=0, keepdims=True)
            sc = s_arr[mc] - s_arr[mc].mean()
            num += (xc * sc[:, None]).sum(axis=0)
            den += float(np.sum(sc**2))

        gamma = self.ridge_gamma if self.mode == "speed_resid_ridge" else 0.0
        denom = den + gamma * float(len(y_arr))
        self.beta_spd = num / max(denom, 1e-12)
        return self

    def transform(self, xs: np.ndarray, speeds: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return xs
        if self.mode == "orth_proj":
            proj = xs @ self.v_unit
            return xs - np.outer(proj, self.v_unit)
        s_arr = np.asarray(speeds, dtype=np.float64)
        return xs - np.outer(s_arr - self.speed_mean, self.beta_spd)


class BinaryPhysicsNode:
    """Single binary logistic physics node with optional BandNorm, SpeedProj, and C(N)."""

    def __init__(
        self,
        cols: Sequence[str],
        c_ref: float = 0.1,
        n_ref: float | None = None,
        balanced: bool = False,
        bandnorm_mode: str = "none",
        speedproj_mode: str = "none",
        ridge_gamma: float = 0.0,
    ) -> None:
        self.cols = tuple(cols)
        self.c_ref = float(c_ref)
        self.n_ref = None if n_ref is None else float(n_ref)
        self.balanced = bool(balanced)
        self.bandnorm_mode = bandnorm_mode
        self.speedproj_mode = speedproj_mode
        self.ridge_gamma = float(ridge_gamma)

        self.scaler = StandardScaler()
        self.speed_proj = SpeedProjector(mode=speedproj_mode, ridge_gamma=ridge_gamma)
        self.c_used: float = float(c_ref)
        self.lambda_mean: float = 0.0
        self.theta_map: np.ndarray | None = None
        self.n_train: int = 0
        self.n_clusters: int = 0
        self.files_train: np.ndarray | None = None
        self.xb_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def _raw_matrix(self, df: pd.DataFrame) -> np.ndarray:
        if self.bandnorm_mode == "none":
            return extract_log1p_x(df, self.cols)
        return transform_bandnorm(df, self.cols, mode=self.bandnorm_mode)

    def design_matrix(self, df: pd.DataFrame) -> np.ndarray:
        u = self._raw_matrix(df)
        xs = self.scaler.transform(u)
        if self.speedproj_mode != "none":
            speeds = df["speed"].to_numpy(dtype=np.float64)
            xs = self.speed_proj.transform(xs, speeds)
        return np.concatenate([np.ones((xs.shape[0], 1), dtype=np.float64), xs], axis=1)

    def fit(self, df: pd.DataFrame, y_bin: np.ndarray) -> "BinaryPhysicsNode":
        u = self._raw_matrix(df)
        y = np.asarray(y_bin, dtype=int).reshape(-1)
        speeds = df["speed"].to_numpy(dtype=np.float64)
        files = df["file"].to_numpy()

        xs = self.scaler.fit_transform(u)
        self.speed_proj.fit(xs, y, speeds)
        xs_p = self.speed_proj.transform(xs, speeds)

        self.n_train = len(y)
        self.n_clusters = int(len(pd.unique(files)))
        self.files_train = files
        self.y_train = y
        self.xb_train = np.concatenate([np.ones((self.n_train, 1), dtype=np.float64), xs_p], axis=1)

        if self.n_ref is not None:
            self.c_used = self.c_ref * (self.n_ref / float(self.n_train))
        else:
            self.c_used = self.c_ref
        self.lambda_mean = 1.0 / (self.c_used * float(self.n_train))

        clf = LogisticRegression(
            C=self.c_used,
            class_weight="balanced" if self.balanced else None,
            max_iter=3000,
            tol=1e-8,
            random_state=0,
        ).fit(xs_p, y)
        self.theta_map = np.concatenate([clf.intercept_, clf.coef_[0]]).astype(np.float64)
        return self

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        return self.design_matrix(df) @ self.theta_map


class HierSOIPPhysics:
    """Invariance-decoupled hierarchical physics classifier supporting E1 ablations."""

    def __init__(
        self,
        c_ref_coarse: float = 0.1,
        c_ref_miss: float = 0.1,
        c_ref_wb: float = 0.1,
        scale_inv_coarse: bool = False,
        scale_inv_miss: bool = False,
        scale_inv_wb: bool = True,
        wb_bandnorm: str = "none",
        wb_speedproj: str = "none",
        wb_ridge_gamma: float = 0.0,
        coarse_cols: Sequence[str] = PCOLS,
        miss_cols: Sequence[str] = ORDER48_COLS,
        wb_cols: Sequence[str] = ORDER48_COLS,
    ) -> None:
        self.coarse = BinaryPhysicsNode(
            cols=coarse_cols,
            c_ref=c_ref_coarse,
            n_ref=6000.0 if scale_inv_coarse else None,
            balanced=False,
        )
        self.missing = BinaryPhysicsNode(
            cols=miss_cols,
            c_ref=c_ref_miss,
            n_ref=3600.0 if scale_inv_miss else None,
            balanced=False,
        )
        self.wb = BinaryPhysicsNode(
            cols=wb_cols,
            c_ref=c_ref_wb,
            n_ref=2400.0 if scale_inv_wb else None,
            balanced=True,
            bandnorm_mode=wb_bandnorm,
            speedproj_mode=wb_speedproj,
            ridge_gamma=wb_ridge_gamma,
        )

    def fit(self, df_src: pd.DataFrame) -> "HierSOIPPhysics":
        y = df_src["y_true"].to_numpy(dtype=int)
        self.coarse.fit(df_src, np.isin(y, (1, 2, 4)).astype(int))
        m_g1 = np.isin(y, (1, 2, 4))
        self.missing.fit(df_src.loc[m_g1].reset_index(drop=True), (y[m_g1] == 2).astype(int))
        m_14 = np.isin(y, (1, 4))
        self.wb.fit(df_src.loc[m_14].reset_index(drop=True), (y[m_14] == 4).astype(int))
        return self

    def predict_logits(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            "z_coarse": self.coarse.predict_logits(df),
            "z_miss": self.missing.predict_logits(df),
            "z_wb": self.wb.predict_logits(df),
        }


def fuse_from_node_logits(
    z_coarse: np.ndarray,
    z_miss: np.ndarray,
    z_wb: np.ndarray,
    z_g2: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Exact partition-consistent 5-class composition from binary node logits (2D or 3D MC)."""
    g1 = np.clip(expit(z_coarse), eps, 1.0 - eps)
    qm = np.clip(expit(z_miss), eps, 1.0 - eps)
    qw = np.clip(expit(z_wb), eps, 1.0 - eps)
    q2 = np.clip(expit(z_g2), eps, 1.0 - eps)

    out = np.zeros((*g1.shape, 5), dtype=np.float64)
    out[..., 0] = (1.0 - g1) * (1.0 - q2)
    out[..., 3] = (1.0 - g1) * q2
    out[..., 1] = g1 * (1.0 - qm) * (1.0 - qw)
    out[..., 2] = g1 * qm
    out[..., 4] = g1 * (1.0 - qm) * qw
    out = np.clip(out, eps, 1.0)
    out /= out.sum(axis=-1, keepdims=True)
    return out


def _binary_nll_from_logit(z: np.ndarray, y: np.ndarray) -> float:
    # Numerically stable softplus loss: log(1 + exp(z)) - y * z
    loss = np.logaddexp(0.0, z) - y * z
    return float(np.mean(loss))


def fit_node_wise_calibration(
    z_coarse: np.ndarray,
    z_miss: np.ndarray,
    z_wb: np.ndarray,
    z_g2: np.ndarray,
    y_true: np.ndarray,
    fit_wb_bias: bool = False,
    lambda_bias: float = 10.0,
) -> dict[str, float]:
    """Fit binary temperature per conditional edge strictly on `calib` (conserves coarse mass)."""
    y = np.asarray(y_true, dtype=int)
    bounds = (np.log(0.25), np.log(10.0))

    def _fit_temp(z: np.ndarray, y_bin: np.ndarray) -> float:
        res = minimize_scalar(lambda lt: _binary_nll_from_logit(z / np.exp(lt), y_bin), bounds=bounds, method="bounded")
        return float(np.exp(res.x))

    t_coarse = _fit_temp(z_coarse, np.isin(y, (1, 2, 4)).astype(np.float64))
    m_g1 = np.isin(y, (1, 2, 4))
    t_miss = _fit_temp(z_miss[m_g1], (y[m_g1] == 2).astype(np.float64))

    m_14 = np.isin(y, (1, 4))
    z_wb14 = z_wb[m_14]
    y_wb14 = (y[m_14] == 4).astype(np.float64)
    if not fit_wb_bias:
        t_wb = _fit_temp(z_wb14, y_wb14)
        b_wb = 0.0
    else:
        def _obj(params: np.ndarray) -> float:
            t_val = np.exp(params[0])
            b_val = params[1]
            return _binary_nll_from_logit((z_wb14 + b_val) / t_val, y_wb14) + 0.5 * (lambda_bias / len(y_wb14)) * (b_val**2)

        opt = minimize(_obj, x0=np.array([0.0, 0.0]), bounds=[bounds, (-4.0, 4.0)], method="L-BFGS-B")
        t_wb = float(np.exp(opt.x[0]))
        b_wb = float(opt.x[1])

    m_g2 = np.isin(y, (0, 3))
    t_g2 = _fit_temp(z_g2[m_g2], (y[m_g2] == 3).astype(np.float64))

    return {
        "T_coarse": t_coarse,
        "T_miss": t_miss,
        "T_wb": t_wb,
        "b_wb": b_wb,
        "T_g2": t_g2,
    }


def apply_node_wise_calibration_and_fuse(
    z_coarse: np.ndarray,
    z_miss: np.ndarray,
    z_wb: np.ndarray,
    z_g2: np.ndarray,
    cal: dict[str, float],
) -> np.ndarray:
    return fuse_from_node_logits(
        z_coarse=z_coarse / cal["T_coarse"],
        z_miss=z_miss / cal["T_miss"],
        z_wb=(z_wb + cal["b_wb"]) / cal["T_wb"],
        z_g2=z_g2 / cal["T_g2"],
    )


def logit_from_q2(q2_samples: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Recover stable binary log-odds z_1 - z_0 = logit(q(root_crack)) from [..., 2] softmax."""
    p = np.clip(np.asarray(q2_samples, dtype=np.float64), eps, 1.0 - eps)
    return logit(p[..., 1])

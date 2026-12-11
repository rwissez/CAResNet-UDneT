"""Phase 4 Modular Repair Library: Task A (Node C) & Task B (Bounded SpeedProj).

Maintains full compatibility with HierSOIPPhysics covariance/calibration/sampling interfaces
while introducing strictly scale-invariant Node C transforms, soft waveform-assisted fusion,
and bounded SpeedProj variants with zero target-label usage.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

P4_DIR = Path(__file__).resolve().parent
ROOT = P4_DIR.parent
for p in (str(ROOT), str(ROOT / "phase3_unified_diagnosis"), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import ORDER48_COLS, PCOLS, fit_node_wise_calibration, fuse_from_node_logits  # noqa: E402
from uncertainty_models import NodeCovarianceBundle  # noqa: E402

DIMLESS_54_NAMES = tuple(ORDER48_COLS) + (
    "ch0_b1_env_ratio", "ch0_b2_env_ratio", "ch0_b3_env_ratio",
    "ch1_b1_env_ratio", "ch1_b2_env_ratio", "ch1_b3_env_ratio",
)
DIMLESS_58_NAMES = DIMLESS_54_NAMES + ("ch0_crest_log", "ch0_kurt_log", "ch1_crest_log", "ch1_kurt_log")

SPEEDPROJ_V2_MODES = ("none", "linear", "clipped", "tanh")


def extract_coarse_features_from_60(phys_arr_or_df: pd.DataFrame | np.ndarray, feature_mode: str) -> np.ndarray:
    """Compute dimensionless / scale-invariant feature matrices strictly from canonical 60-dim PCOLS."""
    if isinstance(phys_arr_or_df, pd.DataFrame):
        r60 = phys_arr_or_df[list(PCOLS)].to_numpy(dtype=np.float64)
    else:
        r60 = np.asarray(phys_arr_or_df, dtype=np.float64)

    if feature_mode == "all60":
        return np.log1p(r60)

    idx_o48 = [PCOLS.index(c) for c in ORDER48_COLS]
    o48 = np.log1p(r60[:, idx_o48])
    if feature_mode == "order48":
        return o48

    # Inter-band dimensionless envelope ratios per channel (strictly gain-invariant: alpha*e_b / sum(alpha*e_j) == e_b / sum(e_j))
    env_ratios = []
    for ch in ("ch0", "ch1"):
        idxs = [PCOLS.index(f"{ch}_band{b}_envelope_rms") for b in (1, 2, 3)]
        eb = r60[:, idxs]
        tot = np.clip(eb.sum(axis=1, keepdims=True), 1e-12, None)
        env_ratios.append(eb / tot)
    f54 = np.hstack([o48] + env_ratios)
    if feature_mode == "dimless54":
        return f54

    if feature_mode == "dimless58":
        idx_shape = [PCOLS.index(c) for c in ("ch0_crest", "ch0_kurtosis", "ch1_crest", "ch1_kurtosis")]
        return np.hstack([f54, np.log1p(r60[:, idx_shape])])

    raise ValueError(f"Unknown coarse feature_mode: {feature_mode}")


class SpeedProjectorV2:
    """Source-only linear or bounded speed residualization (never uses target labels)."""

    def __init__(
        self,
        mode: str = "none",
        ridge_gamma: float = 0.05,
        delta_max: float = 7.5,
        beta_shrink: float = 1.0,
    ) -> None:
        if mode not in SPEEDPROJ_V2_MODES:
            raise ValueError(f"Unknown SpeedProjectorV2 mode: {mode}")
        self.mode = mode
        self.ridge_gamma = float(ridge_gamma)
        self.delta_max = float(delta_max)
        self.beta_shrink = float(beta_shrink)
        self.speed_mean: float = 0.0
        self.beta_spd: np.ndarray | None = None

    def fit(self, xs: np.ndarray, y: np.ndarray, speeds: np.ndarray) -> "SpeedProjectorV2":
        d = xs.shape[1]
        y_arr = np.asarray(y, dtype=int)
        s_arr = np.asarray(speeds, dtype=np.float64)
        self.speed_mean = float(s_arr.mean())
        if self.mode == "none":
            self.beta_spd = np.zeros(d, dtype=np.float64)
            return self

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

        denom = den + self.ridge_gamma * float(len(y_arr))
        self.beta_spd = self.beta_shrink * (num / max(denom, 1e-12))
        return self

    def speed_offset(self, speeds: np.ndarray) -> np.ndarray:
        s_arr = np.asarray(speeds, dtype=np.float64)
        raw_d = s_arr - self.speed_mean
        if self.mode == "none":
            return np.zeros_like(raw_d)
        if self.mode == "linear":
            return raw_d
        if self.mode == "clipped":
            return np.clip(raw_d, -self.delta_max, self.delta_max)
        if self.mode == "tanh":
            return self.delta_max * np.tanh(raw_d / max(self.delta_max, 1e-8))
        raise AssertionError(self.mode)

    def transform(self, xs: np.ndarray, speeds: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return xs
        delta = self.speed_offset(speeds)
        return xs - np.outer(delta, self.beta_spd)


class RepairedPhysicsNode:
    """Unified binary physics node supporting feature_mode in {all60, order48, dimless54, dimless58} & SpeedProjectorV2."""

    def __init__(
        self,
        feature_mode: str = "order48",
        cols: Sequence[str] | None = None,
        c_ref: float = 0.1,
        n_ref: float | None = None,
        balanced: bool = False,
        speedproj_mode: str = "none",
        ridge_gamma: float = 0.05,
        delta_max: float = 7.5,
        beta_shrink: float = 1.0,
    ) -> None:
        self.feature_mode = feature_mode
        self.cols = tuple(PCOLS if cols is None else cols)
        self.c_ref = float(c_ref)
        self.n_ref = None if n_ref is None else float(n_ref)
        self.balanced = bool(balanced)
        self.speedproj_mode = speedproj_mode
        self.ridge_gamma = float(ridge_gamma)
        self.delta_max = float(delta_max)
        self.beta_shrink = float(beta_shrink)

        self.scaler = StandardScaler()
        self.speed_proj = SpeedProjectorV2(
            mode=speedproj_mode, ridge_gamma=ridge_gamma, delta_max=delta_max, beta_shrink=beta_shrink
        )
        self.c_used = float(c_ref)
        self.theta_map: np.ndarray | None = None
        self.n_train = 0
        self.n_clusters = 0
        self.files_train: np.ndarray | None = None
        self.xb_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def _raw_x(self, df: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.feature_mode in ("all60", "order48", "dimless54", "dimless58"):
            return extract_coarse_features_from_60(df, self.feature_mode)
        raise ValueError(self.feature_mode)

    def design_matrix(self, df: pd.DataFrame, speeds: np.ndarray | None = None) -> np.ndarray:
        u = self._raw_x(df)
        xs = self.scaler.transform(u)
        if self.speedproj_mode != "none":
            s_arr = df["speed"].to_numpy(dtype=np.float64) if speeds is None else np.asarray(speeds, dtype=np.float64)
            xs = self.speed_proj.transform(xs, s_arr)
        return np.concatenate([np.ones((xs.shape[0], 1), dtype=np.float64), xs], axis=1)

    def fit(self, df: pd.DataFrame, y_bin: np.ndarray) -> "RepairedPhysicsNode":
        u = self._raw_x(df)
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


class SoftWaveCoarseCombiner:
    """Mathematically justified binary log-odds combiner between Physical Node C and W5 Coarse logit:

    logit P(G1 | x) = w_phys * (z_c_phys / T_phys) + w_wave * (z_c_wave / T_wave) + b
    Preserves valid conditional probabilities and partition mass P(G1) + P(G2) = 1.
    """

    def __init__(self, w_phys: float = 0.5, temp_phys: float = 1.0, temp_wave: float = 1.0, bias: float = 0.0) -> None:
        self.w_phys = float(w_phys)
        self.temp_phys = float(temp_phys)
        self.temp_wave = float(temp_wave)
        self.bias = float(bias)

    @staticmethod
    def w5_coarse_logit(w5_probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        g1_w = np.clip(np.asarray(w5_probs, dtype=np.float64)[:, [1, 2, 4]].sum(axis=1), eps, 1.0 - eps)
        return logit(g1_w)

    def fit(self, z_c_phys: np.ndarray, w5_probs: np.ndarray, y_g1: np.ndarray, reg_lambda: float = 10.0) -> "SoftWaveCoarseCombiner":
        z_p = np.asarray(z_c_phys, dtype=np.float64)
        z_w = self.w5_coarse_logit(w5_probs)
        y = np.asarray(y_g1, dtype=np.float64)

        def _obj(params: np.ndarray) -> float:
            wp = float(expit(params[0]))  # convex weight in (0, 1)
            tp = float(np.exp(params[1]))
            tw = float(np.exp(params[2]))
            z_comb = wp * (z_p / tp) + (1.0 - wp) * (z_w / tw)
            nll = float(np.mean(np.logaddexp(0.0, z_comb) - y * z_comb))
            reg = 0.5 * (reg_lambda / len(y)) * (params[1] ** 2 + params[2] ** 2)
            return nll + reg

        opt = minimize(
            _obj,
            x0=np.array([0.0, 0.0, 0.0]),
            bounds=[(-4.0, 4.0), (np.log(0.25), np.log(10.0)), (np.log(0.25), np.log(10.0))],
            method="L-BFGS-B",
        )
        self.w_phys = float(expit(opt.x[0]))
        self.temp_phys = float(np.exp(opt.x[1]))
        self.temp_wave = float(np.exp(opt.x[2]))
        self.bias = 0.0
        return self

    def combine_logits(self, z_c_phys: np.ndarray, w5_probs: np.ndarray) -> np.ndarray:
        z_w = self.w5_coarse_logit(w5_probs)
        return self.w_phys * (np.asarray(z_c_phys, dtype=np.float64) / self.temp_phys) + (1.0 - self.w_phys) * (z_w / self.temp_wave) + self.bias


class RepairedHierSOIPPhysics:
    """Configurable Phase 4 physical classifier across Task A (Node C) & Task B (WB SpeedProj)."""

    def __init__(
        self,
        coarse_feature_mode: str = "order48",
        coarse_speedproj_mode: str = "none",
        coarse_delta_max: float = 7.5,
        coarse_beta_shrink: float = 1.0,
        wb_speedproj_mode: str = "tanh",
        wb_ridge_gamma: float = 0.05,
        wb_delta_max: float = 7.5,
        wb_beta_shrink: float = 1.0,
        scale_inv_wb: bool = True,
        c_ref: float = 0.1,
    ) -> None:
        self.coarse = RepairedPhysicsNode(
            feature_mode=coarse_feature_mode,
            c_ref=c_ref,
            n_ref=None,
            balanced=False,
            speedproj_mode=coarse_speedproj_mode,
            ridge_gamma=0.05,
            delta_max=coarse_delta_max,
            beta_shrink=coarse_beta_shrink,
        )
        self.missing = RepairedPhysicsNode(
            feature_mode="order48",
            c_ref=c_ref,
            n_ref=None,
            balanced=False,
            speedproj_mode="none",
        )
        self.wb = RepairedPhysicsNode(
            feature_mode="order48",
            c_ref=c_ref,
            n_ref=2400.0 if scale_inv_wb else None,
            balanced=True,
            speedproj_mode=wb_speedproj_mode,
            ridge_gamma=wb_ridge_gamma,
            delta_max=wb_delta_max,
            beta_shrink=wb_beta_shrink,
        )

    def fit(self, df_src: pd.DataFrame) -> "RepairedHierSOIPPhysics":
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

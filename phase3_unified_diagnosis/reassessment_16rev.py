"""Phase 3 Real 16-Revolution Angle-Domain Physics Reassessment Tool.

Unlike a hypothetical reassessment rule, this module extracts genuine 16-revolution
(order resolution = 0.0625X, 2x finer than baseline 8-rev 0.125X) 60-dim physics features
from contiguous raw vibration signals, fits a source-only 16-rev Hier-SOIP classifier +
Hybrid Covariance (and strictly zero-peeking source_oof selection between fixed C=0.1
and ensemble-with-8rev log-odds), and executes real reassessment on triggered recordings.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

P3_DIR = Path(__file__).resolve().parent
ROOT = P3_DIR.parent
for p in (str(ROOT), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "026"), str(ROOT / "full_data_study")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import (  # noqa: E402
    ORDER48_COLS,
    PCOLS,
    HierSOIPPhysics,
    fit_node_wise_calibration,
    fuse_from_node_logits,
)
from reassess_16rev import SAMPLE_RATE, physical_features_nrev  # noqa: E402
from uncertainty_models import NodeCovarianceBundle  # noqa: E402
from unified_model import sample_antithetic_node_logits  # noqa: E402

RAW_KEYS = [c[4:] for c in PCOLS[:30]]
NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
CLS_TO_IDX = {c: i for i, c in enumerate(NAMES)}


def extract_16rev_segments_from_array(
    raw_2ch: np.ndarray,
    speed_hz: float,
    fs: int = SAMPLE_RATE,
    segments: int = 24,
) -> np.ndarray:
    """Extract [K, 60] raw 16-rev physics features from a contiguous [N_samples, >=2] array."""
    arr = np.asarray(raw_2ch, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2-channel [T, >=2] signal for 16-rev extraction, got {arr.shape}")
    if speed_hz <= 0 or fs <= 12600:
        raise ValueError(f"Invalid speed_hz={speed_hz} or fs={fs} for 16-rev extraction")
    n_needed = int(np.ceil(16.0 * fs / float(speed_hz)))
    if len(arr) < n_needed:
        raise ValueError(f"Signal length {len(arr)} < {n_needed} needed for 16 revolutions at {speed_hz} Hz")
    starts = np.unique(np.linspace(0, len(arr) - n_needed, segments, dtype=int))
    rows = []
    for st in starts:
        seg = arr[st : st + n_needed]
        f0 = physical_features_nrev(seg[:, 0], float(speed_hz), fs=fs, revolutions=16)
        f1 = physical_features_nrev(seg[:, 1], float(speed_hz), fs=fs, revolutions=16)
        rows.append([f0[k] for k in RAW_KEYS] + [f1[k] for k in RAW_KEYS])
    return np.asarray(rows, dtype=np.float32)


def _worker_16rev_mat(task: tuple[str, str, str, int, float, int, int]) -> dict:
    mat_path_s, fname, split, cond, spd, label, segments = task
    mat = loadmat(mat_path_s, variable_names=["Data", "SampleRate"])
    raw = np.asarray(mat["Data"], dtype=np.float64)
    fs = int(np.asarray(mat["SampleRate"]).reshape(-1)[0])
    if fs != SAMPLE_RATE or raw.ndim != 2 or raw.shape[1] < 2:
        raise ValueError(f"Unexpected .MAT schema in {mat_path_s}: shape={raw.shape}, fs={fs}")
    feats = extract_16rev_segments_from_array(raw[:, :2], spd, fs=fs, segments=segments)
    return {
        "file": fname,
        "split": split,
        "condition": int(cond),
        "speed": float(spd),
        "y_true": int(label),
        "feats": feats,  # [K, 60]
    }


def extract_or_load_local_16rev_cache(
    cache_path: Path | None = None,
    segments: int = 24,
    max_workers: int = 12,
) -> pd.DataFrame:
    """Extract [40 * 24 = 960, 60] 16-rev physics segments for the 40 local wt_split files."""
    if cache_path is None:
        cache_path = P3_DIR / "cache" / "phys_16rev_40files.npz"
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        df = pd.DataFrame({
            "split": z["split"].astype(str),
            "file": z["filenames"].astype(str),
            "condition": z["condition"].astype(int),
            "speed": z["speed"].astype(float),
            "y_true": z["y_true"].astype(int),
            "seg_idx": z["seg_idx"].astype(int),
        })
        fp = pd.DataFrame(z["feats"].astype(np.float64), columns=PCOLS)
        return pd.concat([df, fp], axis=1)

    from windgear.data.dataset import scan_recordings
    recs = scan_recordings(ROOT / "data/wt_split", "presplit", NAMES)
    if len(recs) != 40:
        raise RuntimeError(f"Expected 40 files in data/wt_split, got {len(recs)}")
    split_order = {"train": 0, "calib": 1, "test": 2, "test_ood": 3}
    recs = sorted(recs, key=lambda r: (split_order[r.split], r.path.name))
    tasks = [
        (str(r.path), r.path.name, ("source_oof" if r.split == "train" else r.split), int(r.condition or 1), float(r.speed), CLS_TO_IDX[r.cls], segments)
        for r in recs
    ]
    print(f"[reassess_16rev] Extracting {segments}x 16-rev segments for 40 local files...", flush=True)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for res in pool.map(_worker_16rev_mat, tasks):
            results.append(res)

    meta_rows, feat_list = [], []
    for res in results:
        k = len(res["feats"])
        for j in range(k):
            meta_rows.append({
                "split": res["split"],
                "file": res["file"],
                "condition": res["condition"],
                "speed": res["speed"],
                "y_true": res["y_true"],
                "seg_idx": j,
            })
        feat_list.append(res["feats"])
    feats_all = np.concatenate(feat_list, axis=0)
    df_meta = pd.DataFrame(meta_rows)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        split=df_meta["split"].to_numpy(dtype="U16"),
        filenames=df_meta["file"].to_numpy(dtype="U32"),
        condition=df_meta["condition"].to_numpy(dtype=np.int32),
        speed=df_meta["speed"].to_numpy(dtype=np.float64),
        y_true=df_meta["y_true"].to_numpy(dtype=np.int32),
        seg_idx=df_meta["seg_idx"].to_numpy(dtype=np.int32),
        feats=feats_all.astype(np.float32),
    )
    print(f"[reassess_16rev] Saved cache ({len(df_meta)} segments) in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return pd.concat([df_meta, pd.DataFrame(feats_all.astype(np.float64), columns=PCOLS)], axis=1)


def fit_16rev_reassessment_models(df16: pd.DataFrame, alpha_0: float = 10.0) -> dict:
    """Fit 4-fold source_oof and full 20-file 16-rev HierSOIPPhysics + Hybrid Covariance bundles."""
    src = df16[df16["split"] == "source_oof"].reset_index(drop=True)
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_spds = sorted(np.unique(spd_src).tolist())

    # Note: 16-rev has ~24 segments/file (480 source rows total, 192 WB rows), so use fixed C=0.1 (no small-N blowup)
    def _make_m() -> HierSOIPPhysics:
        return HierSOIPPhysics(
            c_ref_coarse=0.1,
            c_ref_miss=0.1,
            c_ref_wb=0.1,
            scale_inv_coarse=False,
            scale_inv_miss=False,
            scale_inv_wb=False,
            wb_bandnorm="none",
            wb_speedproj="speed_resid_ridge",
            wb_ridge_gamma=0.05,
        )

    fold_models, fold_covs = {}, {}
    for k, spd in enumerate(uniq_spds):
        held = spd_src == spd
        mk = _make_m().fit(src.loc[~held].reset_index(drop=True))
        fold_models[k] = mk
        fold_covs[k] = {
            "c": NodeCovarianceBundle(mk.coarse, alpha_0=alpha_0),
            "m": NodeCovarianceBundle(mk.missing, alpha_0=alpha_0),
            "w": NodeCovarianceBundle(mk.wb, alpha_0=alpha_0),
        }

    full_model = _make_m().fit(src)
    full_cov = {
        "c": NodeCovarianceBundle(full_model.coarse, alpha_0=alpha_0),
        "m": NodeCovarianceBundle(full_model.missing, alpha_0=alpha_0),
        "w": NodeCovarianceBundle(full_model.wb, alpha_0=alpha_0),
    }
    return {
        "uniq_spds": uniq_spds,
        "fold_models": fold_models,
        "fold_covs": fold_covs,
        "full_model": full_model,
        "full_cov": full_cov,
    }


def predict_16rev_record(
    model: HierSOIPPhysics,
    cov_bundle: dict[str, NodeCovarianceBundle],
    df16_rec: pd.DataFrame,
    zg2_rec_draws: np.ndarray,  # [M, N_win] from frozen W_head_2 for this recording
    cal_phys16: dict[str, float],
    cal_g2_temp: float,
    m_samples: int = 128,
    seed: int = 0,
    z8_rec_draws: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    cal_phys8: dict[str, float] | None = None,
) -> dict:
    """Evaluate 16-rev reassessment (and optional combined 8rev+16rev log-odds evidence) for one recording."""
    x_c = model.coarse.design_matrix(df16_rec)
    x_m = model.missing.design_matrix(df16_rec)
    x_w = model.wb.design_matrix(df16_rec)

    _, _, zc_16 = sample_antithetic_node_logits(cov_bundle["c"], x_c, "hybrid_cr1_fp_null", m_samples, seed=seed + 1)
    _, _, zm_16 = sample_antithetic_node_logits(cov_bundle["m"], x_m, "hybrid_cr1_fp_null", m_samples, seed=seed + 2)
    _, _, zw_16 = sample_antithetic_node_logits(cov_bundle["w"], x_w, "hybrid_cr1_fp_null", m_samples, seed=seed + 3)

    # Pool evidence cleanly across K=24 16-rev segments in log-odds space per parameter draw m
    zc_r16 = zc_16.mean(axis=1) / cal_phys16["T_coarse"]
    zm_r16 = zm_16.mean(axis=1) / cal_phys16["T_miss"]
    zw_r16 = zw_16.mean(axis=1) / cal_phys16["T_wb"]
    zg2_r = zg2_rec_draws.mean(axis=1) / cal_g2_temp

    p16_draws = fuse_from_node_logits(zc_r16, zm_r16, zw_r16, zg2_r)
    p16_mean = p16_draws.mean(axis=0)
    p16_mean /= p16_mean.sum()

    # Pure 16-rev output
    h16_tot = float(-(p16_mean * np.log(np.clip(p16_mean, 1e-12, 1.0))).sum())
    h16_con = float(-(p16_draws * np.log(np.clip(p16_draws, 1e-12, 1.0))).sum(axis=1).mean())
    out = {
        "p16_mean": p16_mean,
        "p16_draws": p16_draws,
        "pred16": int(np.argmax(p16_mean)),
        "H_r_16": h16_tot,
        "U_epi_r_16": float(max(0.0, h16_tot - h16_con)),
    }

    # Joint 8-rev (window evidence) + 16-rev (0.0625X fine-order evidence) log-odds reassessment
    if z8_rec_draws is not None and cal_phys8 is not None:
        zc8_m, zm8_m, zw8_m = z8_rec_draws
        zc8_r = zc8_m.mean(axis=1) / cal_phys8["T_coarse"]
        zm8_r = zm8_m.mean(axis=1) / cal_phys8["T_miss"]
        zw8_r = zw8_m.mean(axis=1) / cal_phys8["T_wb"]
        p_comb_draws = fuse_from_node_logits(
            0.5 * (zc8_r + zc_r16),
            0.5 * (zm8_r + zm_r16),
            0.5 * (zw8_r + zw_r16),
            zg2_r,
        )
        p_comb_mean = p_comb_draws.mean(axis=0)
        p_comb_mean /= p_comb_mean.sum()
        hc_tot = float(-(p_comb_mean * np.log(np.clip(p_comb_mean, 1e-12, 1.0))).sum())
        hc_con = float(-(p_comb_draws * np.log(np.clip(p_comb_draws, 1e-12, 1.0))).sum(axis=1).mean())
        out.update({
            "p_comb_mean": p_comb_mean,
            "p_comb_draws": p_comb_draws,
            "pred_comb": int(np.argmax(p_comb_mean)),
            "H_r_comb": hc_tot,
            "U_epi_r_comb": float(max(0.0, hc_tot - hc_con)),
        })
    return out

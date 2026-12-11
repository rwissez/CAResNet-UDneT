"""Phase 1 Runner: Track A1 (ID-HierPhys), Track B1 (Neff-Laplace vs CR1 vs LOSO-Jackknife),
and Track B2a (Head-only MC Dropout in GAP+GMP) across frozen_300 and scales {300, 1000, 2000, 4000, all_valid}.

Zero neural-network retraining; reuses saved checkpoints and aligned physics caches cleanly.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, log_loss, roc_auc_score

PHASE1_DIR = Path(__file__).resolve().parent
ROOT = PHASE1_DIR.parent
for p in (str(ROOT), str(PHASE1_DIR), str(ROOT / "full_data_study"), str(ROOT / "024"), str(ROOT / "027")):
    if p not in sys.path:
        sys.path.insert(0, p)

from mc_gapgmp import extract_pooled_gapgmp_from_ckpt, load_gapgmp_head, predict_gapgmp_det_and_mc  # noqa: E402
from metrics_suite import brier_score_multiclass, classification_metrics, trustworthiness_metrics  # noqa: E402
from physics_models import (  # noqa: E402
    ORDER48_COLS,
    PCOLS,
    BinaryTaskBayesianModel,
    IDHierPhysModel,
    fuse_hierarchical_5class,
)
from routing_factorized import NAMES, apply_temperature, expected_calibration_error, fit_post_temperature  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T021 = _load_mod("t021_p1r", ROOT / "021/train.py")
PHYS027 = _load_mod("phys027_p1r", ROOT / "027/physics_specialized.py")


def _assemble_scale_frames(meta_df: pd.DataFrame, phys_all: np.ndarray, scale_idx: dict[str, list[int]]) -> dict[str, pd.DataFrame]:
    split_map = {"train": "source_oof", "calib": "calib", "test": "test", "test_ood": "test_ood"}
    out = {}
    for raw_sp, sp in split_map.items():
        idxs = np.asarray(scale_idx[raw_sp], dtype=np.int64)
        df_sp = meta_df.iloc[idxs].reset_index(drop=True).copy()
        df_phys = pd.DataFrame(phys_all[idxs], columns=PCOLS)
        out[sp] = pd.concat([df_sp, df_phys], axis=1)
    return out


def _fit_d2_all60_baseline(df_tr: pd.DataFrame, c_val: float = 0.1):
    x = df_tr[list(PCOLS)].to_numpy(dtype=np.float64)
    y = df_tr["y_true"].to_numpy(dtype=int)
    coarse = PHYS027.fit_coarse(x, y, balanced=False)
    ts = PHYS027.fit_two_stage(x, y)
    return coarse, ts


def _predict_d2_all60_baseline(models, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    coarse, ts = models
    x = df[list(PCOLS)].to_numpy(dtype=np.float64)
    g = coarse.predict_proba(PHYS027.transform(x))[:, 1]
    q = PHYS027.predict_two_stage(ts, x)
    return g, q


def _uncertainty_metrics_bundle(
    y_true: np.ndarray,
    prob: np.ndarray,
    u_epi: np.ndarray,
    sigma_z: np.ndarray,
) -> dict:
    """Compute calibration, predictive entropy, MI, logit-space std, error detection, and risk-coverage."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    err = (pred != y).astype(int)

    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    ece = float(expected_calibration_error(p, y, bins=10))
    brier = float(brier_score_multiclass(y, p))
    h_pred = -(p * np.log(p)).sum(axis=1)
    msp_u = 1.0 - p.max(axis=1)

    res = {
        "ece": round(ece, 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
        "mean_h_pred": round(float(h_pred.mean()), 5),
        "mean_u_epi": round(float(np.mean(u_epi)), 5),
        "mean_sigma_z": round(float(np.mean(sigma_z)), 5),
    }

    for sname, sc in (("msp", msp_u), ("ent", h_pred), ("epi", u_epi), ("sigz", sigma_z)):
        sc_arr = np.asarray(sc, dtype=np.float64)
        auroc = float(roc_auc_score(err, sc_arr)) if np.unique(err).size == 2 else None
        aupr = float(average_precision_score(err, sc_arr)) if err.any() else None
        order = np.argsort(sc_arr, kind="mergesort")
        risks = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        cov = np.arange(1, len(order) + 1) / len(order)
        aurc = float(np.trapezoid(risks, cov))
        res[f"auroc_{sname}"] = None if auroc is None else round(auroc, 4)
        res[f"auprc_{sname}"] = None if aupr is None else round(aupr, 4)
        res[f"aurc_{sname}"] = round(aurc, 4)
        for c_pct in (60, 70, 80, 90, 100):
            k = max(1, int(np.ceil((c_pct / 100.0) * len(order))))
            res[f"risk@{c_pct}_{sname}"] = round(float(err[order[:k]].mean()), 4)
    return res


def _binary_ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = p.max(axis=1)
    corr = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1] if i < bins - 1 else conf <= edges[i + 1])
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(corr[m])) - float(np.mean(conf[m])))
    return float(ece)


def _binary_g2_metrics(y_g2: np.ndarray, q_prob: np.ndarray, u_epi: np.ndarray, sig_z: np.ndarray) -> dict:
    """Binary Healthy (0) vs Root Crack (1) metrics on ground-truth Group-2 subset."""
    y = np.asarray(y_g2, dtype=int)
    p = np.clip(np.asarray(q_prob, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    err = (pred != y).astype(int)
    acc = float((pred == y).mean())
    mf1 = float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0))
    nll = float(log_loss(y, p, labels=[0, 1]))
    ece = _binary_ece(p, y, bins=10)
    h_g2 = -(p * np.log(p)).sum(axis=1)

    out = {
        "n_g2": int(len(y)),
        "n_err_g2": int(err.sum()),
        "g2_acc": round(acc, 4),
        "g2_macro_f1": round(mf1, 4),
        "g2_nll": round(nll, 4),
        "g2_ece": round(ece, 4),
        "mean_h_g2": round(float(h_g2.mean()), 5),
        "mean_u_epi_g2": round(float(np.mean(u_epi)), 5),
        "mean_sigma_z_g2": round(float(np.mean(sig_z)), 5),
    }
    for sname, sc in (("ent", h_g2), ("epi", u_epi), ("sigz", sig_z)):
        sc_arr = np.asarray(sc, dtype=np.float64)
        auroc = float(roc_auc_score(err, sc_arr)) if np.unique(err).size == 2 else None
        aupr = float(average_precision_score(err, sc_arr)) if err.any() else None
        order = np.argsort(sc_arr, kind="mergesort")
        risks = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        cov = np.arange(1, len(order) + 1) / len(order)
        aurc = float(np.trapezoid(risks, cov))
        out[f"g2_auroc_{sname}"] = None if auroc is None else round(auroc, 4)
        out[f"g2_auprc_{sname}"] = None if aupr is None else round(aupr, 4)
        out[f"g2_aurc_{sname}"] = round(aurc, 4)
    return out


def _get_w2_features_for_scale(
    scale_name: str,
    frames: dict[str, pd.DataFrame],
    fixed_frames: dict[str, pd.DataFrame],
    sig_bank: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[dict[str, dict], dict[str, dict], list[dict]]:
    """Extract deterministic & head-only MC Dropout (M=30) GAP+GMP outputs cleanly from frozen checkpoints."""
    src = frames["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(spd_src).tolist())
    n_src = len(src)

    if scale_name == "frozen_300":
        # Reuse exact 027 formal_20261210 caches & heads
        ckpt_full_h = ROOT / "027/outputs/formal_20261210/A/head2_full.pt"
        fold_heads = [ROOT / f"027/outputs/formal_20261210/A/gap_gmp_fold{k}.pt" for k in range(4)]

        pool_src_oof = torch.empty((n_src, 384), dtype=torch.float32)
        for k, spd in enumerate(uniq_speeds):
            held = spd_src == spd
            item = torch.load(ROOT / f"027/outputs/formal_20261210/A/fold_cache/fold_{k}.pt", map_location="cpu", weights_only=False)
            meta_k = item["meta"]
            feats_k = item["features"]
            # Align by sample_id
            idx_map = {sid: i for i, sid in enumerate(meta_k["sample_id"].astype(str))}
            order = np.asarray([idx_map[sid] for sid in src.loc[held, "sample_id"].astype(str)])
            fk = feats_k[order]
            pool_src_oof[held] = torch.cat([fk.mean(-1), fk.amax(-1)], dim=1)

        pool_targets = {}
        for sp in ("calib", "test", "test_ood"):
            item = torch.load(ROOT / f"015/b/outputs_40/pipeline/feature_cache/{sp}.pt", map_location="cpu", weights_only=False)
            meta_s = item["meta"]
            feats_s = item["features"]
            idx_map = {sid: i for i, sid in enumerate(meta_s["sample_id"].astype(str))}
            order = np.asarray([idx_map[sid] for sid in frames[sp]["sample_id"].astype(str)])
            fs = feats_s[order]
            pool_targets[sp] = torch.cat([fs.mean(-1), fs.amax(-1)], dim=1)
        pool_fixed = pool_targets
    else:
        ckpt_dir = ROOT / f"full_data_study/outputs/scale_ladder/scale_{scale_name}/checkpoints"
        ckpt_full_w = ckpt_dir / "W_full.pt"
        ckpt_full_h = ckpt_dir / "gapgmp_full.pt"
        fold_heads = [ckpt_dir / f"gapgmp_fold{k}.pt" for k in range(4)]

        pool_src_oof = torch.empty((n_src, 384), dtype=torch.float32)
        for k, spd in enumerate(uniq_speeds):
            held = spd_src == spd
            pool_src_oof[held] = extract_pooled_gapgmp_from_ckpt(ckpt_dir / f"W_fold{k}.pt", sig_bank, src.loc[held].reset_index(drop=True), device)

        pool_targets = {
            sp: extract_pooled_gapgmp_from_ckpt(ckpt_full_w, sig_bank, frames[sp], device)
            for sp in ("calib", "test", "test_ood")
        }
        pool_fixed = (
            pool_targets
            if scale_name == "300"
            else {sp: extract_pooled_gapgmp_from_ckpt(ckpt_full_w, sig_bank, fixed_frames[sp], device) for sp in ("calib", "test", "test_ood")}
        )

    # Predict det & MC30 on native splits
    nat_w2 = {
        "source_oof": {
            "q_det": np.zeros((n_src, 2), dtype=np.float64),
            "q_samples": np.zeros((30, n_src, 2), dtype=np.float64),
            "q_mean": np.zeros((n_src, 2), dtype=np.float64),
            "h_tot_g2": np.zeros(n_src, dtype=np.float64),
            "u_epi_g2": np.zeros(n_src, dtype=np.float64),
            "sigma_z_g2": np.zeros(n_src, dtype=np.float64),
        }
    }
    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        hk = load_gapgmp_head(fold_heads[k], device)
        rk = predict_gapgmp_det_and_mc(hk, pool_src_oof[held], device, m_samples=30, seed=k)
        for key in nat_w2["source_oof"]:
            if key == "q_samples":
                nat_w2["source_oof"][key][:, held] = rk[key]
            else:
                nat_w2["source_oof"][key][held] = rk[key]

    h_full = load_gapgmp_head(ckpt_full_h, device)
    for sp in ("calib", "test", "test_ood"):
        nat_w2[sp] = predict_gapgmp_det_and_mc(h_full, pool_targets[sp], device, m_samples=30, seed=100)

    if scale_name in ("frozen_300", "300"):
        fix_w2 = {sp: nat_w2[sp] for sp in ("calib", "test", "test_ood")}
    else:
        fix_w2 = {sp: predict_gapgmp_det_and_mc(h_full, pool_fixed[sp], device, m_samples=30, seed=100) for sp in ("calib", "test", "test_ood")}

    # M convergence check on test & test_ood (and calib) for scales 300 & all_valid
    m_conv_rows = []
    if scale_name in ("frozen_300", "300", "all_valid"):
        ref_res = {sp: predict_gapgmp_det_and_mc(h_full, pool_targets[sp], device, m_samples=50, seed=777) for sp in ("calib", "test", "test_ood")}
        for m_cnt in (10, 20, 30, 50):
            for sp in ("calib", "test", "test_ood"):
                r_m = predict_gapgmp_det_and_mc(h_full, pool_targets[sp], device, m_samples=m_cnt, seed=777)
                y_sp = frames[sp]["y_true"].to_numpy(dtype=int)
                g2m = np.isin(y_sp, (0, 3))
                yg2 = (y_sp[g2m] == 3).astype(int)
                err_det = (r_m["q_det"][g2m].argmax(1) != yg2).astype(int)
                err_mc = (r_m["q_mean"][g2m].argmax(1) != yg2).astype(int)
                max_diff = float(np.max(np.abs(r_m["q_mean"] - ref_res[sp]["q_mean"])))
                au_epi = float(roc_auc_score(err_mc, r_m["u_epi_g2"][g2m])) if np.unique(err_mc).size == 2 else None
                m_conv_rows.append({
                    "scale": scale_name,
                    "split": sp,
                    "M": m_cnt,
                    "max_prob_diff_vs_M50": round(max_diff, 5),
                    "mean_u_epi_g2": round(float(r_m["u_epi_g2"][g2m].mean()), 5),
                    "mean_sigma_z_g2": round(float(r_m["sigma_z_g2"][g2m].mean()), 5),
                    "g2_acc_det": round(float(1.0 - err_det.mean()), 4),
                    "g2_acc_mc": round(float(1.0 - err_mc.mean()), 4),
                    "g2_auroc_epi": None if au_epi is None else round(au_epi, 4),
                })

    return nat_w2, fix_w2, m_conv_rows


def _eval_and_calibrate_5class(
    raw_by_split: dict[str, np.ndarray],
    y_map: dict[str, np.ndarray],
    cal_split: str = "calib",
) -> tuple[float, dict[str, np.ndarray]]:
    """Calibrate post-fusion temperature strictly on calib (handling 2D MAP or 3D MC draws)."""
    cal_arr = raw_by_split[cal_split]
    p_cal_mean = cal_arr if cal_arr.ndim == 2 else np.clip(cal_arr.mean(axis=0), 1e-12, 1.0)
    p_cal_mean /= p_cal_mean.sum(axis=1, keepdims=True)
    temp = fit_post_temperature(p_cal_mean, y_map[cal_split])
    out = {}
    for sp, arr in raw_by_split.items():
        if arr.ndim == 2:
            out[sp] = apply_temperature(arr, temp)
        else:
            draws = np.stack([apply_temperature(arr[m], temp) for m in range(arr.shape[0])], axis=0)
            pm = np.clip(draws.mean(axis=0), 1e-12, 1.0)
            pm /= pm.sum(axis=1, keepdims=True)
            out[sp] = pm
    return float(temp), out


def _fit_and_predict_id_hier(
    frames: dict[str, pd.DataFrame],
    fixed_frames: dict[str, pd.DataFrame],
    scale_invariant: bool,
    c_ref: float,
    cov_types: tuple[str, ...],
    m_samples: int = 30,
) -> tuple[dict[str, dict], dict[str, dict], dict]:
    """Fit 4-speed OOF + full-source IDHierPhysModel and extract MAP + covariance predictions."""
    src = frames["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(spd_src).tolist())
    n_src = len(src)

    # Fit 4 folds & full
    fold_models = {}
    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        fold_models[k] = IDHierPhysModel(c_ref=c_ref, scale_invariant=scale_invariant).fit(src.loc[~held].reset_index(drop=True))
    full_model = IDHierPhysModel(c_ref=c_ref, scale_invariant=scale_invariant).fit(src)

    wb_diag = {
        "n_train_wb": full_model.wb.n_train,
        "c_used_wb": round(full_model.wb.c_used, 6),
        "norm_w_wb": round(float(np.linalg.norm(full_model.wb.theta_map[1:])), 4),
        "neff_coarse": round(full_model.coarse.n_eff_icc, 2),
        "icc_coarse": round(full_model.coarse.med_icc, 4),
        "neff_wb": round(full_model.wb.n_eff_icc, 2),
        "icc_wb": round(full_model.wb.med_icc, 4),
    }

    nat_phys = {ct: {} for ct in cov_types}
    fix_phys = {ct: {} for ct in cov_types}
    for ct in cov_types:
        oof_d = {
            "g1_map": np.zeros(n_src),
            "q_tooth_map": np.zeros((n_src, 3)),
            "g1_samples": np.zeros((m_samples, n_src)),
            "q_tooth_samples": np.zeros((m_samples, n_src, 3)),
            "q_wb_map": np.zeros(n_src),
            "sigma_z_coarse": np.zeros(n_src),
            "sigma_z_miss": np.zeros(n_src),
            "sigma_z_wb": np.zeros(n_src),
        }
        for k, spd in enumerate(uniq_speeds):
            held = spd_src == spd
            rk = fold_models[k].predict(src.loc[held].reset_index(drop=True), cov_type=ct, m_samples=m_samples, seed=k)
            for key in oof_d:
                if rk[key].ndim == 1:
                    oof_d[key][held] = rk[key]
                elif key.endswith("_samples"):
                    oof_d[key][:, held] = rk[key]
                else:
                    oof_d[key][held] = rk[key]
        nat_phys[ct]["source_oof"] = oof_d
        for sp in ("calib", "test", "test_ood"):
            nat_phys[ct][sp] = full_model.predict(frames[sp], cov_type=ct, m_samples=m_samples, seed=50)
            fix_phys[ct][sp] = full_model.predict(fixed_frames[sp], cov_type=ct, m_samples=m_samples, seed=50)

    return nat_phys, fix_phys, wb_diag


def _subtask_wb_and_coarse(phys_dict: dict[str, dict], frames: dict[str, pd.DataFrame], tag: str, scale: str, proto: str) -> list[dict]:
    rows = []
    for sp, fr in frames.items():
        y = fr["y_true"].to_numpy(dtype=int)
        z_true = np.isin(y, (1, 2, 4)).astype(int)
        g = phys_dict[sp]["g1_map"]
        coarse_acc = float(((g >= 0.5).astype(int) == z_true).mean())

        m14 = np.isin(y, (1, 4))
        yb = (y[m14] == 4).astype(int)
        qw = phys_dict[sp]["q_wb_map"][m14]
        w_rec = float((qw[yb == 1] >= 0.5).mean())
        b_rec = float((qw[yb == 0] < 0.5).mean())
        wb_auc = float(roc_auc_score(yb, qw))
        rows.append({
            "protocol": proto,
            "scale": scale,
            "model": tag,
            "split": sp,
            "coarse_acc": round(coarse_acc, 4),
            "wb_auc": round(wb_auc, 4),
            "wb_wear_rec": round(w_rec, 4),
            "wb_broken_rec": round(b_rec, 4),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "full_data_study/cache")
    ap.add_argument("--out-dir", type=Path, default=PHASE1_DIR / "outputs")
    ap.add_argument("--scales", nargs="+", default=["frozen_300", "300", "1000", "2000", "4000", "all_valid"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    meta_df = pd.read_csv(a.cache_dir / "all_valid_meta.csv")
    phys_all = np.load(a.cache_dir / "all_valid_physics.npy")
    scale_indices = json.loads((a.cache_dir / "scale_indices.json").read_text(encoding="utf-8"))
    sig_bank = {rel: np.load(ROOT / rel, mmap_mode="r") for rel in meta_df["sig0_path"].unique()}

    # Fixed 300-window canonical evaluation set (always target splits)
    fixed_all = _assemble_scale_frames(meta_df, phys_all, scale_indices["300"])
    fixed_targets = {sp: fixed_all[sp] for sp in ("calib", "test", "test_ood")}

    # Reference frozen_300 frames matching 024/outputs/features_300
    f300_meta = {sp: pd.read_csv(ROOT / f"024/outputs/features_300/{'train' if sp=='source_oof' else sp}.csv") for sp in ("source_oof", "calib", "test", "test_ood")}

    cov_types = ("naive_laplace", "neff_laplace", "cluster_cr1", "loso_jackknife", "neff_plus_loso")

    track_a1_rows = []
    subtask_rows = []
    confusions = {}
    track_b1_rows = []
    track_b2a_rows = []
    m_conv_all = []
    loso_sweep_rows = []
    wb_norm_logs = []

    for sc in a.scales:
        print(f"\n[phase1] === Processing scale={sc} on {device} ===", flush=True)
        if sc == "frozen_300":
            frames = f300_meta
            fix_frames = {sp: f300_meta[sp] for sp in ("calib", "test", "test_ood")}
        else:
            frames = _assemble_scale_frames(meta_df, phys_all, scale_indices[sc])
            fix_frames = fixed_targets

        y_nat = {sp: frames[sp]["y_true"].to_numpy(dtype=int) for sp in frames}
        files_nat = {sp: frames[sp]["file"].to_numpy() for sp in frames}
        y_fix = {sp: fix_frames[sp]["y_true"].to_numpy(dtype=int) for sp in fix_frames}
        files_fix = {sp: fix_frames[sp]["file"].to_numpy() for sp in fix_frames}

        # 1) Track B2a: Get GAP+GMP deterministic & head-only MC30
        nat_w2, fix_w2, m_conv = _get_w2_features_for_scale(sc, frames, fix_frames, sig_bank, device)
        m_conv_all.extend(m_conv)

        # Log B2a binary G2 evaluation
        for proto_name, fr_map, w2_map in (("native_scale", frames, nat_w2), ("fixed_eval300", fix_frames, fix_w2)):
            if sc in ("frozen_300", "300") and proto_name == "fixed_eval300" and sc == "300":
                continue
            for sp, fr in fr_map.items():
                y = fr["y_true"].to_numpy(dtype=int)
                g2m = np.isin(y, (0, 3))
                yg2 = (y[g2m] == 3).astype(int)
                m_det = _binary_g2_metrics(yg2, w2_map[sp]["q_det"][g2m], np.zeros(g2m.sum()), np.zeros(g2m.sum()))
                m_mc = _binary_g2_metrics(yg2, w2_map[sp]["q_mean"][g2m], w2_map[sp]["u_epi_g2"][g2m], w2_map[sp]["sigma_z_g2"][g2m])
                track_b2a_rows.append({"protocol": proto_name, "scale": sc, "split": sp, "mode": "det", **m_det})
                track_b2a_rows.append({"protocol": proto_name, "scale": sc, "split": sp, "mode": "mc30_head", **m_mc})

        # 2) Track A1: Compare 027_All60 (unscaled C=0.1) vs ID-HierPhys (C=0.1 fixed) vs ID-HierPhys (scale-invariant C)
        src = frames["source_oof"]
        spd_src = src["speed"].to_numpy(dtype=float)
        uniq_speeds = sorted(np.unique(spd_src).tolist())

        # Baseline 027_All60 (D2 on All60, C=0.1 unscaled)
        n_src = len(src)
        oof_g_60 = np.zeros(n_src)
        oof_q_60 = np.zeros((n_src, 3))
        for k, spd in enumerate(uniq_speeds):
            held = spd_src == spd
            m60_k = _fit_d2_all60_baseline(src.loc[~held].reset_index(drop=True))
            gk, qk = _predict_d2_all60_baseline(m60_k, src.loc[held].reset_index(drop=True))
            oof_g_60[held], oof_q_60[held] = gk, qk
        full_60 = _fit_d2_all60_baseline(src)

        raw_027_nat = {"source_oof": fuse_hierarchical_5class(oof_g_60, oof_q_60, nat_w2["source_oof"]["q_det"])}
        raw_027_fix = {}
        for sp in ("calib", "test", "test_ood"):
            gs, qs = _predict_d2_all60_baseline(full_60, frames[sp])
            raw_027_nat[sp] = fuse_hierarchical_5class(gs, qs, nat_w2[sp]["q_det"])
            gf, qf = _predict_d2_all60_baseline(full_60, fix_frames[sp])
            raw_027_fix[sp] = fuse_hierarchical_5class(gf, qf, fix_w2[sp]["q_det"])

        # Source-only LOSO check across scale-invariant C multipliers (on scale=300 & all_valid)
        if sc in ("300", "all_valid"):
            for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
                p_oof_sw, _, _ = _fit_and_predict_id_hier(frames, fix_frames, scale_invariant=True, c_ref=0.1 * mult, cov_types=("neff_laplace",), m_samples=5)
                p5_sw = fuse_hierarchical_5class(p_oof_sw["neff_laplace"]["source_oof"]["g1_map"], p_oof_sw["neff_laplace"]["source_oof"]["q_tooth_map"], nat_w2["source_oof"]["q_det"])
                cls_sw = classification_metrics(y_nat["source_oof"], p5_sw, files_nat["source_oof"])
                m14 = np.isin(y_nat["source_oof"], (1, 4))
                yb_s = (y_nat["source_oof"][m14] == 4).astype(int)
                qw_s = p_oof_sw["neff_laplace"]["source_oof"]["q_wb_map"][m14]
                loso_sweep_rows.append({
                    "scale": sc, "c_ref": round(0.1 * mult, 4),
                    "src_oof_acc": cls_sw["window_acc"], "src_oof_macro_f1": cls_sw["macro_f1"],
                    "src_oof_wb_nll": round(float(log_loss(yb_s, np.column_stack([1 - qw_s, qw_s]), labels=[0, 1])), 4),
                    "src_oof_wb_wear_rec": round(float((qw_s[yb_s == 1] >= 0.5).mean()), 4),
                })

        # Fit ID-HierPhys Cfixed (Order48 WB, C=0.1) and Cscaled (Order48 WB, scale-invariant C(N))
        nat_cfix, fix_cfix, log_cfix = _fit_and_predict_id_hier(frames, fix_frames, scale_invariant=False, c_ref=0.1, cov_types=("naive_laplace",), m_samples=5)
        nat_csca, fix_csca, log_csca = _fit_and_predict_id_hier(frames, fix_frames, scale_invariant=True, c_ref=0.1, cov_types=cov_types, m_samples=30)
        wb_norm_logs.append({"scale": sc, "Cfixed": log_cfix, "Cscaled": log_csca})

        subtask_rows.extend(_subtask_wb_and_coarse(nat_cfix["naive_laplace"], frames, "A1_IDHier_Cfixed", sc, "native_scale"))
        subtask_rows.extend(_subtask_wb_and_coarse(nat_csca["neff_laplace"], frames, "A1_IDHier_Cscaled", sc, "native_scale"))

        # Assemble Track A1 MAP candidates
        a1_nat = {
            "027_All60": raw_027_nat,
            "A1_IDHier_Cfixed": {sp: fuse_hierarchical_5class(nat_cfix["naive_laplace"][sp]["g1_map"], nat_cfix["naive_laplace"][sp]["q_tooth_map"], nat_w2[sp]["q_det"]) for sp in frames},
            "A1_IDHier_Cscaled": {sp: fuse_hierarchical_5class(nat_csca["neff_laplace"][sp]["g1_map"], nat_csca["neff_laplace"][sp]["q_tooth_map"], nat_w2[sp]["q_det"]) for sp in frames},
        }
        a1_fix = {
            "027_All60": raw_027_fix,
            "A1_IDHier_Cfixed": {sp: fuse_hierarchical_5class(fix_cfix["naive_laplace"][sp]["g1_map"], fix_cfix["naive_laplace"][sp]["q_tooth_map"], fix_w2[sp]["q_det"]) for sp in fix_frames},
            "A1_IDHier_Cscaled": {sp: fuse_hierarchical_5class(fix_csca["neff_laplace"][sp]["g1_map"], fix_csca["neff_laplace"][sp]["q_tooth_map"], fix_w2[sp]["q_det"]) for sp in fix_frames},
        }

        for proto_name, cand_map, ym, fm in (("native_scale", a1_nat, y_nat, files_nat), ("fixed_eval300", a1_fix, y_fix, files_fix)):
            if sc == "300" and proto_name == "fixed_eval300":
                continue
            for mname, raw_d in cand_map.items():
                temp, cal_d = _eval_and_calibrate_5class(raw_d, ym)
                for sp in cal_d:
                    cm_d = classification_metrics(ym[sp], cal_d[sp], fm[sp])
                    tm_d = trustworthiness_metrics(ym[sp], cal_d[sp])
                    pc = cm_d["per_class"]
                    track_a1_rows.append({
                        "protocol": proto_name, "scale": sc, "model": mname, "split": sp,
                        "temp": round(temp, 4), "n_windows": cm_d["n_windows"], "n_files": cm_d["n_files"],
                        "window_acc": cm_d["window_acc"], "macro_f1": cm_d["macro_f1"],
                        "file_vote_correct": cm_d["file_vote_correct"], "file_prob_correct": cm_d["file_prob_correct"],
                        "broken_harm": cm_d["broken_harm"],
                        "healthy_p": pc["healthy"]["precision"], "healthy_r": pc["healthy"]["recall"], "healthy_f1": pc["healthy"]["f1"],
                        "broken_p": pc["broken"]["precision"], "broken_r": pc["broken"]["recall"], "broken_f1": pc["broken"]["f1"],
                        "missing_p": pc["missing_tooth"]["precision"], "missing_r": pc["missing_tooth"]["recall"], "missing_f1": pc["missing_tooth"]["f1"],
                        "crack_p": pc["root_crack"]["precision"], "crack_r": pc["root_crack"]["recall"], "crack_f1": pc["root_crack"]["f1"],
                        "wear_p": pc["wear"]["precision"], "wear_r": pc["wear"]["recall"], "wear_f1": pc["wear"]["f1"],
                        "ece": tm_d["ece"], "nll": tm_d["nll"], "brier": tm_d["brier"],
                    })
                    if sc in ("frozen_300", "300", "all_valid") and sp in ("calib", "test", "test_ood"):
                        confusions[f"{proto_name}|{sc}|{mname}|{sp}"] = confusion_matrix(ym[sp], cal_d[sp].argmax(1), labels=range(5)).tolist()

        # 3) Track B1 + B2a Combined Uncertainty Propagation on IDHierPhys (Cscaled)
        for proto_name, phys_map, w2_map, ym in (
            ("native_scale", nat_csca, nat_w2, y_nat),
            ("fixed_eval300", fix_csca, fix_w2, y_fix),
        ):
            if sc == "300" and proto_name == "fixed_eval300":
                continue
            # MAP deterministic baseline row
            raw_map = {sp: fuse_hierarchical_5class(phys_map["neff_laplace"][sp]["g1_map"], phys_map["neff_laplace"][sp]["q_tooth_map"], w2_map[sp]["q_det"]) for sp in ym}
            t_m, cal_m = _eval_and_calibrate_5class(raw_map, ym)
            for sp in ym:
                z = np.zeros(len(ym[sp]))
                um = _uncertainty_metrics_bundle(ym[sp], cal_m[sp], z, z)
                track_b1_rows.append({"protocol": proto_name, "scale": sc, "cov_estimator": "MAP_det", "w2_mode": "det", "split": sp, "temp": round(t_m, 4), "window_acc": round(float((cal_m[sp].argmax(1) == ym[sp]).mean()), 4), **um})

            # Evaluate each covariance estimator (with W2 det AND W2 mc30 for neff_laplace)
            configs_b1 = [(ct, "mc30") for ct in cov_types] + [("neff_laplace", "det")]
            for ct, w2m in configs_b1:
                draws_raw = {}
                u_epi_map = {}
                sigz_map = {}
                for sp in ym:
                    pm_phys = phys_map[ct][sp]
                    qw2_arr = w2_map[sp]["q_samples"] if w2m == "mc30" else np.broadcast_to(w2_map[sp]["q_det"][None, :, :], (30, len(ym[sp]), 2))
                    sig_g2 = w2_map[sp]["sigma_z_g2"] if w2m == "mc30" else np.zeros(len(ym[sp]))

                    p_m = fuse_hierarchical_5class(pm_phys["g1_samples"], pm_phys["q_tooth_samples"], qw2_arr)
                    draws_raw[sp] = p_m

                    # Combined logit-space uncertainty across hierarchical gates
                    gm = pm_phys["g1_map"]
                    qmm = pm_phys["q_tooth_map"][:, 1]
                    sigz_map[sp] = np.sqrt(
                        gm * (pm_phys["sigma_z_coarse"] ** 2)
                        + gm * (1.0 - qmm) * (pm_phys["sigma_z_wb"] ** 2)
                        + (1.0 - gm) * (sig_g2 ** 2)
                    )

                t_c, cal_mean = _eval_and_calibrate_5class(draws_raw, ym)
                for sp in ym:
                    # Calibrated epistemic MI across temperature-scaled draws
                    cdraws = np.stack([apply_temperature(draws_raw[sp][m], t_c) for m in range(draws_raw[sp].shape[0])], axis=0)
                    pm = np.clip(cdraws.mean(axis=0), 1e-12, 1.0)
                    pm /= pm.sum(axis=1, keepdims=True)
                    h_tot = -(pm * np.log(pm)).sum(axis=1)
                    h_cond = -np.mean((cdraws * np.log(np.clip(cdraws, 1e-12, 1.0))).sum(axis=2), axis=0)
                    u_epi = np.clip(h_tot - h_cond, 0.0, None)
                    um = _uncertainty_metrics_bundle(ym[sp], pm, u_epi, sigz_map[sp])
                    track_b1_rows.append({
                        "protocol": proto_name, "scale": sc, "cov_estimator": ct, "w2_mode": w2m,
                        "split": sp, "temp": round(t_c, 4),
                        "window_acc": round(float((pm.argmax(1) == ym[sp]).mean()), 4),
                        **um,
                    })

    # Save all CSVs & JSON artifacts
    df_a1 = pd.DataFrame(track_a1_rows)
    df_sub = pd.DataFrame(subtask_rows)
    df_b1 = pd.DataFrame(track_b1_rows)
    df_b2 = pd.DataFrame(track_b2a_rows)
    df_mc = pd.DataFrame(m_conv_all)
    df_sw = pd.DataFrame(loso_sweep_rows)

    df_a1.to_csv(a.out_dir / "track_a1_comparison.csv", index=False)
    df_sub.to_csv(a.out_dir / "track_a1_subtasks.csv", index=False)
    df_b1.to_csv(a.out_dir / "track_b1_uncertainty.csv", index=False)
    df_b2.to_csv(a.out_dir / "track_b2a_mc_gapgmp.csv", index=False)
    df_mc.to_csv(a.out_dir / "track_b2a_m_convergence.csv", index=False)
    df_sw.to_csv(a.out_dir / "track_a1_loso_c_sweep.csv", index=False)
    (a.out_dir / "track_a1_confusions.json").write_text(json.dumps(confusions, indent=2), encoding="utf-8")
    (a.out_dir / "wb_reg_diagnostics.json").write_text(json.dumps(wb_norm_logs, indent=2), encoding="utf-8")

    # Compute 300 -> all_valid Uncertainty Scale-Stability Summary
    stab_rows = []
    sub_b1 = df_b1[(df_b1["protocol"] == "native_scale") & (df_b1["w2_mode"].isin(["mc30", "det"])) & (df_b1["scale"].isin(["300", "all_valid"]))]
    for (ct, w2m, sp), g in sub_b1.groupby(["cov_estimator", "w2_mode", "split"], sort=False):
        if len(g) != 2:
            continue
        r300 = g[g["scale"] == "300"].iloc[0]
        rall = g[g["scale"] == "all_valid"].iloc[0]
        stab_rows.append({
            "cov_estimator": ct, "w2_mode": w2m, "split": sp,
            "acc_300": r300["window_acc"], "acc_all": rall["window_acc"],
            "ece_300": r300["ece"], "ece_all": rall["ece"],
            "nll_300": r300["nll"], "nll_all": rall["nll"],
            "uepi_300": r300["mean_u_epi"], "uepi_all": rall["mean_u_epi"],
            "uepi_ratio_all_300": round(float(rall["mean_u_epi"] / max(r300["mean_u_epi"], 1e-12)), 3) if r300["mean_u_epi"] > 0 else None,
            "sigz_300": r300["mean_sigma_z"], "sigz_all": rall["mean_sigma_z"],
            "sigz_ratio_all_300": round(float(rall["mean_sigma_z"] / max(r300["mean_sigma_z"], 1e-12)), 3) if r300["mean_sigma_z"] > 0 else None,
            "auroc_ent_300": r300["auroc_ent"], "auroc_ent_all": rall["auroc_ent"],
            "auroc_epi_300": r300["auroc_epi"], "auroc_epi_all": rall["auroc_epi"],
            "auroc_sigz_300": r300["auroc_sigz"], "auroc_sigz_all": rall["auroc_sigz"],
            "aurc_ent_all": rall["aurc_ent"], "aurc_epi_all": rall["aurc_epi"], "aurc_sigz_all": rall["aurc_sigz"],
        })
    pd.DataFrame(stab_rows).to_csv(a.out_dir / "track_b1_scale_stability.csv", index=False)

    prov = {
        "command": " ".join(sys.argv),
        "device": str(device),
        "scales": a.scales,
        "cov_types": list(cov_types),
        "elapsed_sec": round(time.time() - t0, 2),
        "seeds": {"physics_mc": "fold k, target 50", "w2_mc": "fold k, target 100", "m_conv": 777},
    }
    (a.out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"\n[phase1] DONE in {time.time()-t0:.1f}s -> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()

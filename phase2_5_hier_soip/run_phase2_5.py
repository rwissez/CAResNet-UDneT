"""Phase 2.5 Runner: Controlled CPU E1 (Hier-SOIP), E2 (Uncertainty 5-seed), and E3 (Joint Calibration, Shift, & Record Aggregation).

Zero neural-network GPU training; reuses frozen scale_ladder checkpoints and cached physics.
All feature/hyperparameter/prior selections strictly use source_oof; calib is calibration-only;
test and test_ood (exploratory) remain read-only evaluation splits.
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
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

P25_DIR = Path(__file__).resolve().parent
ROOT = P25_DIR.parent
for p in (str(ROOT), str(P25_DIR), str(ROOT / "phase1_study"), str(ROOT / "full_data_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from decision_024 import COST, C_REVIEW  # noqa: E402
from hier_soip import (  # noqa: E402
    ORDER48_COLS,
    PCOLS,
    HierSOIPPhysics,
    apply_node_wise_calibration_and_fuse,
    fit_node_wise_calibration,
    fuse_from_node_logits,
    logit_from_q2,
)
from mc_gapgmp import extract_pooled_gapgmp_from_ckpt, load_gapgmp_head, predict_gapgmp_det_and_mc  # noqa: E402
from metrics_suite import brier_score_multiclass, classification_metrics, trustworthiness_metrics  # noqa: E402
from record_aggregation import C_REASSESS, aggregate_recording_7methods, paired_cluster_bootstrap  # noqa: E402
from routing_factorized import NAMES, apply_temperature, expected_calibration_error, fit_post_temperature  # noqa: E402
from uncertainty_models import (  # noqa: E402
    NodeCovarianceBundle,
    SourceManifoldShiftDetector,
    compute_hierarchical_snr,
    js_divergence,
)


def _assemble_scale_frames(meta_df: pd.DataFrame, phys_all: np.ndarray, scale_idx: dict[str, list[int]]) -> dict[str, pd.DataFrame]:
    split_map = {"train": "source_oof", "calib": "calib", "test": "test", "test_ood": "test_ood"}
    out = {}
    for raw_sp, sp in split_map.items():
        idxs = np.asarray(scale_idx[raw_sp], dtype=np.int64)
        df_sp = meta_df.iloc[idxs].reset_index(drop=True).copy()
        df_phys = pd.DataFrame(phys_all[idxs], columns=PCOLS)
        out[sp] = pd.concat([df_sp, df_phys], axis=1)
    return out


def _get_or_extract_pooled_and_w5(
    scale_name: str,
    frames: dict[str, pd.DataFrame],
    sig_bank: dict[str, np.ndarray],
    cache_dir: Path,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict]]:
    """Extract & cache [N, 384] pooled GAP+GMP features strictly in eval()/no_grad(), plus load saved W5 npz."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"pooled_gapgmp_{scale_name}.npz"
    ckpt_dir = ROOT / f"full_data_study/outputs/scale_ladder/scale_{scale_name}/checkpoints"
    sl_dir = ROOT / f"full_data_study/outputs/scale_ladder/scale_{scale_name}"

    src = frames["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_spds = sorted(np.unique(spd_src).tolist())

    if cache_file.exists():
        z = np.load(cache_file)
        pooled = {sp: z[f"pool_{sp}"] for sp in ("source_oof", "calib", "test", "test_ood")}
    else:
        print(f"[phase2.5] Extracting frozen GAP+GMP pooled [N, 384] on {device} for scale={scale_name}...", flush=True)
        pool_src = torch.empty((len(src), 384), dtype=torch.float32)
        for k, spd in enumerate(uniq_spds):
            held = spd_src == spd
            pool_src[held] = extract_pooled_gapgmp_from_ckpt(
                ckpt_dir / f"W_fold{k}.pt", sig_bank, src.loc[held].reset_index(drop=True), device
            )
        pooled = {"source_oof": pool_src.numpy()}
        ckpt_full_w = ckpt_dir / "W_full.pt"
        for sp in ("calib", "test", "test_ood"):
            pooled[sp] = extract_pooled_gapgmp_from_ckpt(ckpt_full_w, sig_bank, frames[sp], device).numpy()
        np.savez_compressed(cache_file, **{f"pool_{k}": v for k, v in pooled.items()})

    # Load frozen saved W_CAResNet 5-class probabilities
    w5_probs = {}
    for sp in ("source_oof", "calib", "test", "test_ood"):
        w5_probs[sp] = np.load(sl_dir / f"W_CAResNet_{sp}.npz")["prob"]

    # Deterministic & MC30 W_head_2 outputs across 5 seeds
    w2_by_seed = {}
    fold_heads = [load_gapgmp_head(ckpt_dir / f"gapgmp_fold{k}.pt", device) for k in range(4)]
    full_head = load_gapgmp_head(ckpt_dir / "gapgmp_full.pt", device)
    for seed in range(5):
        w2_sp = {}
        # source_oof
        n_src = len(src)
        oof_q_det = np.zeros((n_src, 2), dtype=np.float64)
        oof_q_mean = np.zeros((n_src, 2), dtype=np.float64)
        oof_q_samples = np.zeros((30, n_src, 2), dtype=np.float64)
        oof_u = np.zeros(n_src, dtype=np.float64)
        oof_sig = np.zeros(n_src, dtype=np.float64)
        oof_dz_det = np.zeros(n_src, dtype=np.float64)
        for k, spd in enumerate(uniq_spds):
            held = spd_src == spd
            rk = predict_gapgmp_det_and_mc(fold_heads[k], torch.from_numpy(pooled["source_oof"][held]), device, m_samples=30, seed=seed * 10 + k)
            oof_q_det[held] = rk["q_det"]
            oof_q_mean[held] = rk["q_mean"]
            oof_q_samples[:, held] = rk["q_samples"]
            oof_u[held] = rk["u_epi_g2"]
            oof_sig[held] = rk["sigma_z_g2"]
            oof_dz_det[held] = rk["dz_det"]
        w2_sp["source_oof"] = {
            "q_det": oof_q_det,
            "q_mean": oof_q_mean,
            "q_samples": oof_q_samples,
            "u_epi_g2": oof_u,
            "sigma_z_g2": oof_sig,
            "dz_det": oof_dz_det,
        }
        for sp in ("calib", "test", "test_ood"):
            w2_sp[sp] = predict_gapgmp_det_and_mc(full_head, torch.from_numpy(pooled[sp]), device, m_samples=30, seed=100 + seed)
        w2_by_seed[seed] = w2_sp

    return pooled, w5_probs, w2_by_seed


def _slice_fixed300_pos(all_meta: pd.DataFrame, fixed_meta: pd.DataFrame) -> np.ndarray:
    """Locate exact positions of scale_300 windows inside all_valid split dataframe."""
    idx_map = {int(g): i for i, g in enumerate(all_meta["global_idx"].to_numpy())}
    return np.asarray([idx_map[int(g)] for g in fixed_meta["global_idx"].to_numpy()], dtype=np.int64)


def _uncertainty_bundle(y_true: np.ndarray, prob: np.ndarray, u_epi: np.ndarray, sig_z: np.ndarray, snr_z: np.ndarray) -> dict:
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
    neg_snr = -snr_z  # lower SNR => higher uncertainty

    out = {
        "ece": ece,
        "nll": nll,
        "brier": brier,
        "mean_h_pred": float(h_pred.mean()),
        "mean_u_epi": float(np.mean(u_epi)),
        "mean_sigma_z": float(np.mean(sig_z)),
        "mean_snr_z": float(np.mean(snr_z)),
    }
    for sname, sc in (("msp", msp_u), ("ent", h_pred), ("epi", u_epi), ("sigz", sig_z), ("snr_z", neg_snr)):
        sc_arr = np.asarray(sc, dtype=np.float64)
        auroc = float(roc_auc_score(err, sc_arr)) if np.unique(err).size == 2 else np.nan
        aupr = float(average_precision_score(err, sc_arr)) if err.any() else np.nan
        order = np.argsort(sc_arr, kind="mergesort")
        risks = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        cov = np.arange(1, len(order) + 1) / len(order)
        aurc = float(np.trapezoid(risks, cov))
        out[f"auroc_{sname}"] = auroc
        out[f"auprc_{sname}"] = aupr
        out[f"aurc_{sname}"] = aurc
        for cp in (60, 70, 80, 90, 100):
            k = max(1, int(np.ceil((cp / 100.0) * len(order))))
            out[f"risk@{cp}_{sname}"] = float(err[order[:k]].mean())
    return out


def _fit_5cls_all60(df_tr: pd.DataFrame, c_val: float = 0.1) -> tuple[StandardScaler, LogisticRegression]:
    x = np.log1p(df_tr[list(PCOLS)].to_numpy(dtype=np.float64))
    y = df_tr["y_true"].to_numpy(dtype=int)
    sc = StandardScaler().fit(x)
    clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=3000, random_state=0).fit(sc.transform(x), y)
    return sc, clf


def _pred_5cls_all60(model_pair: tuple[StandardScaler, LogisticRegression], df: pd.DataFrame) -> np.ndarray:
    sc, clf = model_pair
    x = np.log1p(df[list(PCOLS)].to_numpy(dtype=np.float64))
    return clf.predict_proba(sc.transform(x))


def _fit_and_eval_hier_variant(
    frames: dict[str, pd.DataFrame],
    w2_det: dict[str, dict],
    fix_pos: dict[str, np.ndarray] | None,
    variant_cfg: dict,
) -> dict:
    """Fit 4-speed OOF + full HierSOIPPhysics and evaluate MAP 5-class classification."""
    src = frames["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_spds = sorted(np.unique(spd_src).tolist())
    n_src = len(src)

    kw = dict(
        c_ref_coarse=0.1,
        c_ref_miss=0.1,
        c_ref_wb=0.1,
        scale_inv_coarse=variant_cfg["sc_coarse"],
        scale_inv_miss=variant_cfg["sc_miss"],
        scale_inv_wb=variant_cfg["sc_wb"],
        wb_bandnorm=variant_cfg["bandnorm"],
        wb_speedproj=variant_cfg["speedproj"],
        wb_ridge_gamma=variant_cfg.get("ridge_gamma", 0.0),
        coarse_cols=PCOLS,
        miss_cols=ORDER48_COLS,
        wb_cols=ORDER48_COLS,
    )

    oof_zc, oof_zm, oof_zw = np.zeros(n_src), np.zeros(n_src), np.zeros(n_src)
    for spd in uniq_spds:
        held = spd_src == spd
        mk = HierSOIPPhysics(**kw).fit(src.loc[~held].reset_index(drop=True))
        lk = mk.predict_logits(src.loc[held].reset_index(drop=True))
        oof_zc[held], oof_zm[held], oof_zw[held] = lk["z_coarse"], lk["z_miss"], lk["z_wb"]

    full_model = HierSOIPPhysics(**kw).fit(src)
    logits = {"source_oof": {"z_coarse": oof_zc, "z_miss": oof_zm, "z_wb": oof_zw}}
    for sp in ("calib", "test", "test_ood"):
        logits[sp] = full_model.predict_logits(frames[sp])

    raw_probs = {}
    for sp in ("source_oof", "calib", "test", "test_ood"):
        raw_probs[sp] = fuse_from_node_logits(
            logits[sp]["z_coarse"], logits[sp]["z_miss"], logits[sp]["z_wb"], w2_det[sp]["dz_det"]
        )

    # Calibrate temperature cleanly on calib
    cal_mode = variant_cfg.get("cal_mode", "global_T")
    if cal_mode == "global_T":
        temp = fit_post_temperature(raw_probs["calib"], frames["calib"]["y_true"].to_numpy(dtype=int))
        cal_probs = {sp: apply_temperature(raw_probs[sp], temp) for sp in raw_probs}
        cal_info = {"temp": float(temp)}
    else:
        fit_bias = cal_mode == "node_wise_bias"
        cal = fit_node_wise_calibration(
            logits["calib"]["z_coarse"],
            logits["calib"]["z_miss"],
            logits["calib"]["z_wb"],
            w2_det["calib"]["dz_det"],
            frames["calib"]["y_true"].to_numpy(dtype=int),
            fit_wb_bias=fit_bias,
            lambda_bias=10.0,
        )
        cal_probs = {
            sp: apply_node_wise_calibration_and_fuse(
                logits[sp]["z_coarse"], logits[sp]["z_miss"], logits[sp]["z_wb"], w2_det[sp]["dz_det"], cal
            )
            for sp in logits
        }
        cal_info = cal

    # WB subtask diagnostics
    wb_diag = {}
    for sp in ("source_oof", "calib", "test", "test_ood"):
        y = frames[sp]["y_true"].to_numpy(dtype=int)
        m14 = np.isin(y, (1, 4))
        yb = (y[m14] == 4).astype(int)
        zw = logits[sp]["z_wb"][m14]
        w_rec = float((zw[yb == 1] >= 0.0).mean())
        b_rec = float((zw[yb == 0] < 0.0).mean())
        auc = float(roc_auc_score(yb, expit(zw)))
        nll = float(log_loss(yb, np.clip(expit(zw), 1e-12, 1.0 - 1e-12)))
        spds = frames[sp]["speed"].to_numpy(dtype=float)[m14]
        if len(np.unique(spds)) >= 2:
            s_min, s_max = min(spds), max(spds)
            w_drift = float(zw[(yb == 1) & (spds == s_max)].mean() - zw[(yb == 1) & (spds == s_min)].mean())
        else:
            w_drift = np.nan
        wb_diag[sp] = {"wb_auc": auc, "wb_nll": nll, "wb_wear_rec": w_rec, "wb_broken_rec": b_rec, "w_drift": w_drift}

    return {
        "full_model": full_model,
        "logits": logits,
        "raw_probs": raw_probs,
        "cal_probs": cal_probs,
        "cal_info": cal_info,
        "wb_diag": wb_diag,
    }


def _row_5cls(protocol: str, scale: str, model_name: str, split: str, y: np.ndarray, files: np.ndarray, p: np.ndarray, ref_pred: np.ndarray | None = None) -> tuple[dict, list]:
    cm = classification_metrics(y, p, files)
    pred = p.argmax(axis=1)
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    ece = float(expected_calibration_error(p, y, bins=10))
    brier = float(brier_score_multiclass(y, p))
    pc = cm["per_class"]
    boot = paired_cluster_bootstrap(files, y, pred, ref_pred, n_boot=2000, seed=0)
    row = {
        "protocol": protocol,
        "scale": scale,
        "model": model_name,
        "split": split,
        "n_windows": cm["n_windows"],
        "n_files": cm["n_files"],
        "window_acc": cm["window_acc"],
        "acc_ci95": f"[{boot['acc_ci95'][0]:.4f}, {boot['acc_ci95'][1]:.4f}]",
        "macro_f1": cm["macro_f1"],
        "f1_ci95": f"[{boot['macro_f1_ci95'][0]:.4f}, {boot['macro_f1_ci95'][1]:.4f}]",
        "delta_acc_vs_A1_ci95": "" if ref_pred is None else f"[{boot['delta_acc_ci95'][0]:+.4f}, {boot['delta_acc_ci95'][1]:+.4f}]",
        "file_vote_correct": cm["file_vote_correct"],
        "file_prob_correct": cm["file_prob_correct"],
        "broken_harm": cm["broken_harm"],
        "healthy_r": pc["healthy"]["recall"],
        "broken_p": pc["broken"]["precision"],
        "broken_r": pc["broken"]["recall"],
        "broken_f1": pc["broken"]["f1"],
        "missing_p": pc["missing_tooth"]["precision"],
        "missing_r": pc["missing_tooth"]["recall"],
        "missing_f1": pc["missing_tooth"]["f1"],
        "crack_r": pc["root_crack"]["recall"],
        "wear_p": pc["wear"]["precision"],
        "wear_r": pc["wear"]["recall"],
        "wear_f1": pc["wear"]["f1"],
        "ece": round(ece, 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
    }
    cmat = confusion_matrix(y, pred, labels=[0, 1, 2, 3, 4]).tolist()
    return row, cmat


def run_scale_study(
    meta_df: pd.DataFrame,
    phys_all: np.ndarray,
    scale_indices: dict,
    sig_bank: dict[str, np.ndarray],
    cache_dir: Path,
    out_dir: Path,
    device: torch.device,
) -> None:
    t_start = time.time()
    frames_300 = _assemble_scale_frames(meta_df, phys_all, scale_indices["300"])
    frames_all = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])

    pooled_300, w5_300, w2_300 = _get_or_extract_pooled_and_w5("300", frames_300, sig_bank, cache_dir, device)
    pooled_all, w5_all, w2_all = _get_or_extract_pooled_and_w5("all_valid", frames_all, sig_bank, cache_dir, device)

    fix_pos = {sp: _slice_fixed300_pos(frames_all[sp], frames_300[sp]) for sp in ("calib", "test", "test_ood")}

    # =========================================================================
    # PART 1: Reference Baselines & E1 Classification Ablation
    # =========================================================================
    baseline_rows, e1_rows, e1_wb_rows = [], [], []
    baseline_confs, e1_confs = {}, {}

    # Fit B1_Phys_All60_5cls on both 300 & all_valid (OOF + full)
    b1_probs = {}
    for sc_name, fr_map in (("300", frames_300), ("all_valid", frames_all)):
        src = fr_map["source_oof"]
        spd_src = src["speed"].to_numpy(dtype=float)
        oof_p = np.zeros((len(src), 5))
        for spd in sorted(np.unique(spd_src).tolist()):
            held = spd_src == spd
            m_k = _fit_5cls_all60(src.loc[~held].reset_index(drop=True))
            oof_p[held] = _pred_5cls_all60(m_k, src.loc[held].reset_index(drop=True))
        m_full = _fit_5cls_all60(src)
        raw_b1 = {"source_oof": oof_p, **{sp: _pred_5cls_all60(m_full, fr_map[sp]) for sp in ("calib", "test", "test_ood")}}
        t_b1 = fit_post_temperature(raw_b1["calib"], fr_map["calib"]["y_true"].to_numpy(dtype=int))
        b1_probs[sc_name] = {sp: apply_temperature(arr, t_b1) for sp, arr in raw_b1.items()}

    # Evaluate Reference Baselines on all_valid (native & fixed_eval300) and 300
    a1_ref = _fit_and_eval_hier_variant(
        frames_all, w2_all[0], fix_pos,
        {"sc_coarse": False, "sc_miss": False, "sc_wb": True, "bandnorm": "none", "speedproj": "none", "cal_mode": "global_T"}
    )
    a1_ref_300 = _fit_and_eval_hier_variant(
        frames_300, w2_300[0], None,
        {"sc_coarse": False, "sc_miss": False, "sc_wb": True, "bandnorm": "none", "speedproj": "none", "cal_mode": "global_T"}
    )

    for sc_name, fr_map, w5_map, sl_dir_name, a1_obj in (
        ("300", frames_300, w5_300, "scale_300", a1_ref_300),
        ("all_valid", frames_all, w5_all, "scale_all_valid", a1_ref),
    ):
        sl_dir = ROOT / f"full_data_study/outputs/scale_ladder/{sl_dir_name}"
        b0 = {sp: np.load(sl_dir / f"W_CAResNet_{sp}.npz")["prob"] for sp in ("source_oof", "calib", "test", "test_ood")}
        e2b = {sp: np.load(sl_dir / f"024_E2b_{sp}.npz")["prob"] for sp in ("source_oof", "calib", "test", "test_ood")}
        m027 = {sp: np.load(sl_dir / f"027_GAPGMP_D2_{sp}.npz")["prob"] for sp in ("source_oof", "calib", "test", "test_ood")}
        b1 = b1_probs[sc_name]
        b2_eq = {sp: 0.5 * b0[sp] + 0.5 * b1[sp] for sp in b0}
        b3_conf = {}
        for sp in b0:
            cw = b0[sp].max(axis=1, keepdims=True)
            cp = b1[sp].max(axis=1, keepdims=True)
            lam = cp / np.clip(cp + cw, 1e-12, None)
            b3_conf[sp] = lam * b1[sp] + (1.0 - lam) * b0[sp]

        base_models = {
            "B0_W_CAResNet": b0,
            "B1_Phys_All60_5cls": b1,
            "B2_EqualAvg": b2_eq,
            "B3_RefConfAdaptive": b3_conf,
            "024_E2b": e2b,
            "027_GAPGMP_D2": m027,
            "A1_IDHier_SelCwb": a1_obj["cal_probs"],
        }
        for mname, pmap in base_models.items():
            for sp in ("source_oof", "calib", "test", "test_ood"):
                y = fr_map[sp]["y_true"].to_numpy(dtype=int)
                files = fr_map[sp]["file"].to_numpy()
                ref_p = a1_obj["cal_probs"][sp].argmax(axis=1)
                row, cm = _row_5cls("native_scale", sc_name, mname, sp, y, files, pmap[sp], ref_pred=ref_p)
                baseline_rows.append(row)
                baseline_confs[f"native|{sc_name}|{mname}|{sp}"] = cm
            if sc_name == "all_valid":
                for sp in ("calib", "test", "test_ood"):
                    pos = fix_pos[sp]
                    y = frames_300[sp]["y_true"].to_numpy(dtype=int)
                    files = frames_300[sp]["file"].to_numpy()
                    ref_p = a1_obj["cal_probs"][sp][pos].argmax(axis=1)
                    row, cm = _row_5cls("fixed_eval300", sc_name, mname, sp, y, files, pmap[sp][pos], ref_pred=ref_p)
                    baseline_rows.append(row)
                    baseline_confs[f"fixed_eval300|{sc_name}|{mname}|{sp}"] = cm

    pd.DataFrame(baseline_rows).to_csv(out_dir / "baselines_repro.csv", index=False)
    (out_dir / "baselines_confusions.json").write_text(json.dumps(baseline_confs, indent=2), encoding="utf-8")

    # E1 Variants (systematic BandNorm x SpeedProj x Selective C_wb(N))
    e1_configs = {
        "A1_Cfixed": dict(sc_coarse=False, sc_miss=False, sc_wb=False, bandnorm="none", speedproj="none", cal_mode="global_T"),
        "A1_Cscaled_uniform": dict(sc_coarse=True, sc_miss=True, sc_wb=True, bandnorm="none", speedproj="none", cal_mode="global_T"),
        "A1_Cscaled_wb_only": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="none", speedproj="none", cal_mode="global_T"),
        # BandNorm ablations
        "E1_BN_band_center": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="band_center", speedproj="none", cal_mode="global_T"),
        "E1_BN_med_center": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="band_med_center", speedproj="none", cal_mode="global_T"),
        "E1_BN_zscore": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="band_zscore", speedproj="none", cal_mode="global_T"),
        "E1_BN_rel_log": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="band_rel_log", speedproj="none", cal_mode="global_T"),
        "E1_BN_raw_plus_center": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="raw_plus_band_center", speedproj="none", cal_mode="global_T"),
        # SpeedProj ablations
        "E1_SP_orth_proj": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="none", speedproj="orth_proj", cal_mode="global_T"),
        "E1_SP_speed_resid": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="none", speedproj="speed_resid", cal_mode="global_T"),
        "E1_SP_ridge_g001": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="none", speedproj="speed_resid_ridge", ridge_gamma=0.01, cal_mode="global_T"),
        "E1_SP_ridge_g005": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="none", speedproj="speed_resid_ridge", ridge_gamma=0.05, cal_mode="global_T"),
        # Combined BandNorm + SpeedProj ablations
        "E1_Comb_center_resid": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="band_center", speedproj="speed_resid", cal_mode="global_T"),
        "E1_Comb_rawcenter_orth": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="raw_plus_band_center", speedproj="orth_proj", cal_mode="global_T"),
        "E1_Comb_rawcenter_resid": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="raw_plus_band_center", speedproj="speed_resid", cal_mode="global_T"),
        "E1_Comb_rawcenter_ridge001": dict(sc_coarse=False, sc_miss=False, sc_wb=True, bandnorm="raw_plus_band_center", speedproj="speed_resid_ridge", ridge_gamma=0.01, cal_mode="global_T"),
        "E1_Comb_rawcenter_resid_Cfixed": dict(sc_coarse=False, sc_miss=False, sc_wb=False, bandnorm="raw_plus_band_center", speedproj="speed_resid", cal_mode="global_T"),
    }

    e1_fitted_all = {}
    e1_fitted_300 = {}
    for vname, cfg in e1_configs.items():
        res_all = _fit_and_eval_hier_variant(frames_all, w2_all[0], fix_pos, cfg)
        res_300 = _fit_and_eval_hier_variant(frames_300, w2_300[0], None, cfg)
        e1_fitted_all[vname] = res_all
        e1_fitted_300[vname] = res_300

        for sc_name, fr_map, res_obj in (("300", frames_300, res_300), ("all_valid", frames_all, res_all)):
            a1_base_map = a1_ref_300["cal_probs"] if sc_name == "300" else a1_ref["cal_probs"]
            for sp in ("source_oof", "calib", "test", "test_ood"):
                y = fr_map[sp]["y_true"].to_numpy(dtype=int)
                files = fr_map[sp]["file"].to_numpy()
                row, cm = _row_5cls("native_scale", sc_name, vname, sp, y, files, res_obj["cal_probs"][sp], ref_pred=a1_base_map[sp].argmax(axis=1))
                e1_rows.append(row)
                e1_confs[f"native|{sc_name}|{vname}|{sp}"] = cm
                wd = res_obj["wb_diag"][sp]
                e1_wb_rows.append({"scale": sc_name, "model": vname, "split": sp, **{k: round(v, 4) if np.isfinite(v) else np.nan for k, v in wd.items()}})

            if sc_name == "all_valid":
                for sp in ("calib", "test", "test_ood"):
                    pos = fix_pos[sp]
                    y = frames_300[sp]["y_true"].to_numpy(dtype=int)
                    files = frames_300[sp]["file"].to_numpy()
                    row, cm = _row_5cls("fixed_eval300", sc_name, vname, sp, y, files, res_obj["cal_probs"][sp][pos], ref_pred=a1_base_map[sp][pos].argmax(axis=1))
                    e1_rows.append(row)
                    e1_confs[f"fixed_eval300|{sc_name}|{vname}|{sp}"] = cm

    df_e1 = pd.DataFrame(e1_rows)
    df_e1.to_csv(out_dir / "e1_classification.csv", index=False)
    pd.DataFrame(e1_wb_rows).to_csv(out_dir / "e1_wb_diagnostics.csv", index=False)
    (out_dir / "e1_confusions.json").write_text(json.dumps(e1_confs, indent=2), encoding="utf-8")

    # Select winning SOIP variant STRICTLY on source_oof (all_valid) WB NLL among BandNorm/SpeedProj variants (keeping Coarse/Missing matched), while logging overall macro_f1 top
    src_e1 = df_e1[(df_e1["scale"] == "all_valid") & (df_e1["split"] == "source_oof")].merge(
        pd.DataFrame([r for r in e1_wb_rows if r["scale"] == "all_valid" and r["split"] == "source_oof"]),
        on=["scale", "model", "split"],
    )
    src_e1_mf1 = src_e1.sort_values(["macro_f1", "wb_nll"], ascending=[False, True]).reset_index(drop=True)
    e1_top_macro = str(src_e1_mf1.iloc[0]["model"])
    src_soip = src_e1[src_e1["model"].str.startswith("E1_")].sort_values(["wb_nll", "macro_f1"], ascending=[True, False]).reset_index(drop=True)
    e1_winner = str(src_soip.iloc[0]["model"])
    print(f"[phase2.5] Selected top overall source_oof macro_f1={e1_top_macro}; SOIP WB-selected winner={e1_winner} (wb_nll={src_soip.iloc[0]['wb_nll']}, wb_auc={src_soip.iloc[0]['wb_auc']}, macro_f1={src_soip.iloc[0]['macro_f1']})", flush=True)

    # =========================================================================
    # PART 2: E2 Uncertainty Ablation (alpha_0 sensitivity on source_oof + 5-seed)
    # =========================================================================
    win_cfg = e1_configs[e1_winner]
    win_all = e1_fitted_all[e1_winner]
    win_300 = e1_fitted_300[e1_winner]

    # Sensitivity over alpha_0 STRICTLY selected on source_oof
    alpha_rows = []
    for alpha0 in (2.5, 5.0, 10.0, 20.0, 40.0):
        # Source OOF folds for alpha0 selection (never touch test/test_ood to pick alpha0!)
        src = frames_all["source_oof"]
        spd_src = src["speed"].to_numpy(dtype=float)
        uniq_spds = sorted(np.unique(spd_src).tolist())
        n_src = len(src)
        for cname in ("fp_neff_laplace", "hybrid_cr1_fp_null"):
            p_oof = np.zeros((n_src, 5))
            u_oof = np.zeros(n_src)
            sig_oof = np.zeros(n_src)
            snr_oof = np.zeros(n_src)
            for k, spd in enumerate(uniq_spds):
                held = spd_src == spd
                df_tr_k = src.loc[~held].reset_index(drop=True)
                df_te_k = src.loc[held].reset_index(drop=True)
                mk = HierSOIPPhysics(
                    c_ref_coarse=0.1, c_ref_miss=0.1, c_ref_wb=0.1,
                    scale_inv_coarse=win_cfg["sc_coarse"], scale_inv_miss=win_cfg["sc_miss"], scale_inv_wb=win_cfg["sc_wb"],
                    wb_bandnorm=win_cfg["bandnorm"], wb_speedproj=win_cfg["speedproj"], wb_ridge_gamma=win_cfg.get("ridge_gamma", 0.0),
                ).fit(df_tr_k)
                bc = NodeCovarianceBundle(mk.coarse, alpha_0=alpha0)
                bm = NodeCovarianceBundle(mk.missing, alpha_0=alpha0)
                bw = NodeCovarianceBundle(mk.wb, alpha_0=alpha0)
                muc, sigc, zc_m = bc.sample_logits(mk.coarse.design_matrix(df_te_k), cname, 30, seed=k)
                mum, sigm, zm_m = bm.sample_logits(mk.missing.design_matrix(df_te_k), cname, 30, seed=k + 101)
                muw, sigw, zw_m = bw.sample_logits(mk.wb.design_matrix(df_te_k), cname, 30, seed=k + 202)
                zg2_det = w2_all[0]["source_oof"]["dz_det"][held]
                p_m = fuse_from_node_logits(zc_m, zm_m, zw_m, np.repeat(zg2_det[None, :], 30, axis=0))
                pm = p_m.mean(axis=0)
                pm /= pm.sum(axis=1, keepdims=True)
                p_oof[held] = pm
                h_tot = -(pm * np.log(np.clip(pm, 1e-12, 1.0))).sum(axis=1)
                h_cond = -(p_m * np.log(np.clip(p_m, 1e-12, 1.0))).sum(axis=2).mean(axis=0)
                u_oof[held] = np.clip(h_tot - h_cond, 0.0, None)
                sig_oof[held] = np.sqrt(
                    pm[:, [1, 2, 4]].sum(axis=1) * sigc**2
                    + (pm[:, 1] + pm[:, 4]) * sigw**2
                )
                snr_oof[held] = compute_hierarchical_snr(pm, muc, sigc, mum, sigm, muw, sigw, zg2_det, np.zeros_like(zg2_det))

            ub = _uncertainty_bundle(src["y_true"].to_numpy(dtype=int), p_oof, u_oof, sig_oof, snr_oof)
            # Also inspect WB covariance diagnostics on full model
            wb_b = NodeCovarianceBundle(win_all["full_model"].wb, alpha_0=alpha0).diagnostics(cname)
            alpha_rows.append({
                "alpha_0": alpha0, "estimator": cname, "wb_rank": wb_b["rank"], "wb_trace": wb_b["trace"],
                "wb_cond": round(wb_b["cond_pos"], 2), "src_oof_acc": round(float((p_oof.argmax(1) == src["y_true"].to_numpy()).mean()), 4),
                "src_oof_nll": round(ub["nll"], 4), "src_oof_ece": round(ub["ece"], 4),
                "src_oof_auroc_epi": round(ub["auroc_epi"], 4), "src_oof_auroc_snrz": round(ub["auroc_snr_z"], 4),
                "src_oof_aurc_epi": round(ub["aurc_epi"], 4),
            })

    df_alpha = pd.DataFrame(alpha_rows)
    df_alpha.to_csv(out_dir / "e2_alpha0_sensitivity.csv", index=False)
    hyb_alpha = df_alpha[df_alpha["estimator"] == "hybrid_cr1_fp_null"].sort_values(["src_oof_nll", "src_oof_aurc_epi"])
    alpha0_star = float(hyb_alpha.iloc[0]["alpha_0"])
    print(f"[phase2.5] Selected alpha_0* STRICTLY via source_oof NLL/AURC: alpha_0*={alpha0_star}", flush=True)

    # 5-seed E2 Uncertainty Comparison (on both A1_Cscaled_wb_only and e1_winner, across 300 & all_valid)
    cov_methods = (
        ("MAP_det", "MAP_det", False),
        ("cluster_cr1", "cluster_cr1", False),
        ("cluster_cr1_cen", "cluster_cr1_cen", False),
        ("fp_neff_laplace", "fp_neff_laplace", False),
        ("hybrid_cr1_fp_null", "hybrid_cr1_fp_null", False),
        ("mc_dropout_only", "MAP_det", True),
        ("hybrid_plus_mc", "hybrid_cr1_fp_null", True),
    )

    e2_rows_seed = []
    e2_per_cls_rows = []
    e3_cal_rows = []
    # Cache last seed (seed=0) of winner all_valid + hybrid_plus_mc for E3 record aggregation
    e3_cache_winner = {}

    def _run_model_uncertainty(arch_label: str, sc_name: str, cfg: dict, fr_map: dict, w2_by_seed: dict, fix_p: dict | None, capture_e3: bool = False):
        src = fr_map["source_oof"]
        spd_src = src["speed"].to_numpy(dtype=float)
        uniq_spds = sorted(np.unique(spd_src).tolist())
        n_src = len(src)

        # Fit OOF models & covariance bundles once per scale+arch
        fold_models, fold_covs = {}, {}
        for k, spd in enumerate(uniq_spds):
            held = spd_src == spd
            mk = HierSOIPPhysics(
                c_ref_coarse=0.1, c_ref_miss=0.1, c_ref_wb=0.1,
                scale_inv_coarse=cfg["sc_coarse"], scale_inv_miss=cfg["sc_miss"], scale_inv_wb=cfg["sc_wb"],
                wb_bandnorm=cfg["bandnorm"], wb_speedproj=cfg["speedproj"], wb_ridge_gamma=cfg.get("ridge_gamma", 0.0),
            ).fit(src.loc[~held].reset_index(drop=True))
            fold_models[k] = mk
            fold_covs[k] = {
                "c": NodeCovarianceBundle(mk.coarse, alpha_0=alpha0_star),
                "m": NodeCovarianceBundle(mk.missing, alpha_0=alpha0_star),
                "w": NodeCovarianceBundle(mk.wb, alpha_0=alpha0_star),
            }
        full_m = HierSOIPPhysics(
            c_ref_coarse=0.1, c_ref_miss=0.1, c_ref_wb=0.1,
            scale_inv_coarse=cfg["sc_coarse"], scale_inv_miss=cfg["sc_miss"], scale_inv_wb=cfg["sc_wb"],
            wb_bandnorm=cfg["bandnorm"], wb_speedproj=cfg["speedproj"], wb_ridge_gamma=cfg.get("ridge_gamma", 0.0),
        ).fit(src)
        full_covs = {
            "c": NodeCovarianceBundle(full_m.coarse, alpha_0=alpha0_star),
            "m": NodeCovarianceBundle(full_m.missing, alpha_0=alpha0_star),
            "w": NodeCovarianceBundle(full_m.wb, alpha_0=alpha0_star),
        }

        # Precompute design matrices
        xb_oof = {
            k: {
                "c": fold_models[k].coarse.design_matrix(src.loc[spd_src == spd].reset_index(drop=True)),
                "m": fold_models[k].missing.design_matrix(src.loc[spd_src == spd].reset_index(drop=True)),
                "w": fold_models[k].wb.design_matrix(src.loc[spd_src == spd].reset_index(drop=True)),
            }
            for k, spd in enumerate(uniq_spds)
        }
        xb_targ = {
            sp: {
                "c": full_m.coarse.design_matrix(fr_map[sp]),
                "m": full_m.missing.design_matrix(fr_map[sp]),
                "w": full_m.wb.design_matrix(fr_map[sp]),
            }
            for sp in ("calib", "test", "test_ood")
        }

        for mname, cov_t, use_mc_w2 in cov_methods:
            # Skip non-winner for A1 at intermediate methods except key baselines if desired, actually fast (~2s) so run all!
            for seed in range(5):
                # 1) Node draws for all 4 splits
                draws = {}
                for sp in ("source_oof", "calib", "test", "test_ood"):
                    n_sp = len(fr_map[sp])
                    if sp == "source_oof":
                        zc_m = np.zeros((30, n_sp)); zm_m = np.zeros((30, n_sp)); zw_m = np.zeros((30, n_sp))
                        mu_c = np.zeros(n_sp); sig_c = np.zeros(n_sp)
                        mu_m = np.zeros(n_sp); sig_m = np.zeros(n_sp)
                        mu_w = np.zeros(n_sp); sig_w = np.zeros(n_sp)
                        for k, spd in enumerate(uniq_spds):
                            held = spd_src == spd
                            mc, sc_, zc_k = fold_covs[k]["c"].sample_logits(xb_oof[k]["c"], cov_t, 30, seed=seed * 100 + k)
                            mm, sm_, zm_k = fold_covs[k]["m"].sample_logits(xb_oof[k]["m"], cov_t, 30, seed=seed * 100 + k + 10)
                            mw, sw_, zw_k = fold_covs[k]["w"].sample_logits(xb_oof[k]["w"], cov_t, 30, seed=seed * 100 + k + 20)
                            mu_c[held], sig_c[held], zc_m[:, held] = mc, sc_, zc_k
                            mu_m[held], sig_m[held], zm_m[:, held] = mm, sm_, zm_k
                            mu_w[held], sig_w[held], zw_m[:, held] = mw, sw_, zw_k
                    else:
                        mu_c, sig_c, zc_m = full_covs["c"].sample_logits(xb_targ[sp]["c"], cov_t, 30, seed=seed * 100 + 50)
                        mu_m, sig_m, zm_m = full_covs["m"].sample_logits(xb_targ[sp]["m"], cov_t, 30, seed=seed * 100 + 60)
                        mu_w, sig_w, zw_m = full_covs["w"].sample_logits(xb_targ[sp]["w"], cov_t, 30, seed=seed * 100 + 70)

                    w2_d = w2_by_seed[seed][sp]
                    if use_mc_w2:
                        zg2_m = logit_from_q2(w2_d["q_samples"])
                        mu_g2 = w2_d["dz_det"]
                        sig_g2 = w2_d["sigma_z_g2"]
                    else:
                        mu_g2 = w2_d["dz_det"]
                        zg2_m = np.repeat(mu_g2[None, :], 30, axis=0)
                        sig_g2 = np.zeros(n_sp, dtype=np.float64)

                    draws[sp] = dict(
                        zc_m=zc_m, zm_m=zm_m, zw_m=zw_m, zg2_m=zg2_m,
                        mu_c=mu_c, sig_c=sig_c, mu_m=mu_m, sig_m=sig_m, mu_w=mu_w, sig_w=sig_w, mu_g2=mu_g2, sig_g2=sig_g2,
                    )

                # Apply Node-Wise calibration (b_wb=0) fitted on calib mean logits
                cal_node = fit_node_wise_calibration(
                    draws["calib"]["zc_m"].mean(axis=0),
                    draws["calib"]["zm_m"].mean(axis=0),
                    draws["calib"]["zw_m"].mean(axis=0),
                    draws["calib"]["zg2_m"].mean(axis=0),
                    fr_map["calib"]["y_true"].to_numpy(dtype=int),
                    fit_wb_bias=False,
                )

                for sp in ("source_oof", "calib", "test", "test_ood"):
                    d = draws[sp]
                    p_m = apply_node_wise_calibration_and_fuse(d["zc_m"], d["zm_m"], d["zw_m"], d["zg2_m"], cal_node)
                    pm = p_m.mean(axis=0)
                    pm /= pm.sum(axis=1, keepdims=True)
                    h_tot = -(pm * np.log(np.clip(pm, 1e-12, 1.0))).sum(axis=1)
                    h_cond = -(p_m * np.log(np.clip(p_m, 1e-12, 1.0))).sum(axis=2).mean(axis=0)
                    u_epi = np.clip(h_tot - h_cond, 0.0, None)
                    sig_z_hier = np.sqrt(
                        pm[:, [1, 2, 4]].sum(axis=1) * (d["sig_c"] / cal_node["T_coarse"]) ** 2
                        + (pm[:, 1] + pm[:, 4]) * (d["sig_w"] / cal_node["T_wb"]) ** 2
                        + pm[:, [0, 3]].sum(axis=1) * (d["sig_g2"] / cal_node["T_g2"]) ** 2
                    )
                    snr_z = compute_hierarchical_snr(
                        pm,
                        d["mu_c"] / cal_node["T_coarse"], d["sig_c"] / cal_node["T_coarse"],
                        d["mu_m"] / cal_node["T_miss"], d["sig_m"] / cal_node["T_miss"],
                        d["mu_w"] / cal_node["T_wb"], d["sig_w"] / cal_node["T_wb"],
                        d["mu_g2"] / cal_node["T_g2"], d["sig_g2"] / cal_node["T_g2"],
                    )
                    y_sp = fr_map[sp]["y_true"].to_numpy(dtype=int)
                    acc = float((pm.argmax(1) == y_sp).mean())
                    ub = _uncertainty_bundle(y_sp, pm, u_epi, sig_z_hier, snr_z)
                    e2_rows_seed.append({"arch": arch_label, "scale": sc_name, "protocol": "native_scale", "method": mname, "seed": seed, "split": sp, "window_acc": acc, **ub})

                    if fix_p is not None and sp in fix_p:
                        pos = fix_p[sp]
                        ub_f = _uncertainty_bundle(y_sp[pos], pm[pos], u_epi[pos], sig_z_hier[pos], snr_z[pos])
                        acc_f = float((pm[pos].argmax(1) == y_sp[pos]).mean())
                        e2_rows_seed.append({"arch": arch_label, "scale": sc_name, "protocol": "fixed_eval300", "method": mname, "seed": seed, "split": sp, "window_acc": acc_f, **ub_f})

                    # Per-class uncertainty (only seed 0, all_valid)
                    if seed == 0 and sc_name == "all_valid" and arch_label == e1_winner:
                        err_sp = (pm.argmax(1) != y_sp).astype(int)
                        for c_idx, cname in enumerate(NAMES):
                            mc = y_sp == c_idx
                            n_err_c = int(err_sp[mc].sum())
                            e2_per_cls_rows.append({
                                "method": mname, "split": sp, "class": cname, "n_win": int(mc.sum()), "n_err": n_err_c,
                                "recall": round(float(1.0 - err_sp[mc].mean()), 4),
                                "mean_h": round(float(h_tot[mc].mean()), 5),
                                "mean_u_epi": round(float(u_epi[mc].mean()), 5),
                                "mean_snr_z": round(float(snr_z[mc].mean()), 4),
                                "auroc_ent": round(float(roc_auc_score(err_sp[mc], h_tot[mc])), 4) if 0 < n_err_c < int(mc.sum()) else np.nan,
                                "auroc_epi": round(float(roc_auc_score(err_sp[mc], u_epi[mc])), 4) if 0 < n_err_c < int(mc.sum()) else np.nan,
                                "auroc_snrz": round(float(roc_auc_score(err_sp[mc], -snr_z[mc])), 4) if 0 < n_err_c < int(mc.sum()) else np.nan,
                            })

                    if capture_e3 and seed == 0 and mname == "hybrid_plus_mc":
                        e3_cache_winner[sp] = {
                            "draws": d,
                            "cal_node": cal_node,
                            "p_m": p_m,
                            "p_mean": pm,
                            "h_tot": h_tot,
                            "u_epi": u_epi,
                            "sig_z": sig_z_hier,
                            "snr_z": snr_z,
                        }

                # Calibration comparison on seed 0 for E1 winner at all_valid
                if capture_e3 and seed == 0 and mname == "hybrid_plus_mc":
                    raw_sp = {sp: fuse_from_node_logits(draws[sp]["zc_m"], draws[sp]["zm_m"], draws[sp]["zw_m"], draws[sp]["zg2_m"]) for sp in draws}
                    raw_mean = {sp: arr.mean(axis=0) / arr.mean(axis=0).sum(axis=1, keepdims=True) for sp, arr in raw_sp.items()}
                    temp_g = fit_post_temperature(raw_mean["calib"], fr_map["calib"]["y_true"].to_numpy(dtype=int))
                    cal_node_bias = fit_node_wise_calibration(
                        draws["calib"]["zc_m"].mean(axis=0), draws["calib"]["zm_m"].mean(axis=0),
                        draws["calib"]["zw_m"].mean(axis=0), draws["calib"]["zg2_m"].mean(axis=0),
                        fr_map["calib"]["y_true"].to_numpy(dtype=int), fit_wb_bias=True, lambda_bias=10.0,
                    )
                    cal_modes = {
                        "uncalibrated": raw_mean,
                        "global_T_post": {sp: np.mean([apply_temperature(arr[m], temp_g) for m in range(30)], axis=0) for sp, arr in raw_sp.items()},
                        "node_wise_no_bias": {sp: apply_node_wise_calibration_and_fuse(draws[sp]["zc_m"], draws[sp]["zm_m"], draws[sp]["zw_m"], draws[sp]["zg2_m"], cal_node).mean(axis=0) for sp in draws},
                        "node_wise_reg_bias": {sp: apply_node_wise_calibration_and_fuse(draws[sp]["zc_m"], draws[sp]["zm_m"], draws[sp]["zw_m"], draws[sp]["zg2_m"], cal_node_bias).mean(axis=0) for sp in draws},
                    }
                    for cmode, pmap in cal_modes.items():
                        for sp in ("source_oof", "calib", "test", "test_ood"):
                            p_s = pmap[sp] / pmap[sp].sum(axis=1, keepdims=True)
                            y_s = fr_map[sp]["y_true"].to_numpy(dtype=int)
                            # Exact coarse probability violation vs node coarse g1
                            g1_node = expit(draws[sp]["zc_m"] / (1.0 if cmode == "uncalibrated" else (cal_node["T_coarse"] if "no_bias" in cmode else (cal_node_bias["T_coarse"] if "reg_bias" in cmode else 1.0)))).mean(axis=0)
                            g1_post = p_s[:, [1, 2, 4]].sum(axis=1)
                            g1_viol = float(np.max(np.abs(g1_post - g1_node))) if cmode != "global_T_post" else float(np.max(np.abs(g1_post - raw_mean[sp][:, [1, 2, 4]].sum(axis=1))))
                            e3_cal_rows.append({
                                "cal_mode": cmode, "split": sp,
                                "window_acc": round(float((p_s.argmax(1) == y_s).mean()), 4),
                                "macro_f1": round(float(f1_score(y_s, p_s.argmax(1), average="macro")), 4),
                                "wear_r": round(float((p_s[y_s == 4].argmax(1) == 4).mean()), 4),
                                "broken_r": round(float((p_s[y_s == 1].argmax(1) == 1).mean()), 4),
                                "ece": round(float(expected_calibration_error(p_s, y_s, bins=10)), 4),
                                "nll": round(float(-np.log(np.clip(p_s[np.arange(len(y_s)), y_s], 1e-12, 1.0)).mean()), 4),
                                "brier": round(float(brier_score_multiclass(y_s, p_s)), 4),
                                "max_g1_mass_violation": round(g1_viol, 6),
                                "T_info": json.dumps({k: round(v, 4) for k, v in (cal_node if "no_bias" in cmode else (cal_node_bias if "reg_bias" in cmode else {"T_post": temp_g if cmode == "global_T_post" else 1.0})).items()}),
                            })

    _run_model_uncertainty("A1_IDHier_SelCwb", "300", e1_configs["A1_Cscaled_wb_only"], frames_300, w2_300, None, capture_e3=False)
    _run_model_uncertainty("A1_IDHier_SelCwb", "all_valid", e1_configs["A1_Cscaled_wb_only"], frames_all, w2_all, fix_pos, capture_e3=False)
    _run_model_uncertainty(e1_winner, "300", win_cfg, frames_300, w2_300, None, capture_e3=False)
    _run_model_uncertainty(e1_winner, "all_valid", win_cfg, frames_all, w2_all, fix_pos, capture_e3=True)

    df_e2_seed = pd.DataFrame(e2_rows_seed)
    df_e2_seed.to_csv(out_dir / "e2_uncertainty_5seed_raw.csv", index=False)

    # Aggregate 5-seed mean +/- std cleanly
    metric_cols = [c for c in df_e2_seed.columns if c not in ("arch", "scale", "protocol", "method", "seed", "split")]
    agg_rows = []
    for keys, g in df_e2_seed.groupby(["arch", "scale", "protocol", "method", "split"], sort=False):
        r = {"arch": keys[0], "scale": keys[1], "protocol": keys[2], "method": keys[3], "split": keys[4], "n_seeds": len(g)}
        for mc in metric_cols:
            vals = g[mc].to_numpy(dtype=np.float64)
            r[f"{mc}_mean"] = np.nan if np.isnan(vals).all() else round(float(np.nanmean(vals)), 5)
            r[f"{mc}_std"] = np.nan if np.isnan(vals).all() else round(float(np.nanstd(vals)), 5)
        agg_rows.append(r)
    df_e2_agg = pd.DataFrame(agg_rows)
    df_e2_agg.to_csv(out_dir / "e2_uncertainty_5seed.csv", index=False)

    # Scale stability table (300 -> all_valid on E1 winner & A1)
    stab_rows = []
    nat_all = df_e2_agg[(df_e2_agg["scale"] == "all_valid") & (df_e2_agg["protocol"] == "native_scale")]
    nat_300 = df_e2_agg[(df_e2_agg["scale"] == "300") & (df_e2_agg["protocol"] == "native_scale")]
    m_st = nat_300.merge(nat_all, on=["arch", "method", "split"], suffixes=("_300", "_all"))
    for _, r in m_st.iterrows():
        u300, uall = r["mean_u_epi_mean_300"], r["mean_u_epi_mean_all"]
        stab_rows.append({
            "arch": r["arch"], "method": r["method"], "split": r["split"],
            "acc_300": round(r["window_acc_mean_300"], 4), "acc_all": round(r["window_acc_mean_all"], 4),
            "ece_300": round(r["ece_mean_300"], 4), "ece_all": round(r["ece_mean_all"], 4),
            "nll_300": round(r["nll_mean_300"], 4), "nll_all": round(r["nll_mean_all"], 4),
            "uepi_300": u300, "uepi_all": uall,
            "uepi_ratio_all_300": round(uall / u300, 3) if u300 > 1e-9 else np.nan,
            "auroc_ent_all": round(r["auroc_ent_mean_all"], 4),
            "auroc_epi_all": np.nan if np.isnan(r["auroc_epi_mean_all"]) else round(r["auroc_epi_mean_all"], 4),
            "auroc_snrz_all": np.nan if np.isnan(r["auroc_snr_z_mean_all"]) else round(r["auroc_snr_z_mean_all"], 4),
            "aurc_epi_all": round(r["aurc_epi_mean_all"], 4),
        })
    pd.DataFrame(stab_rows).to_csv(out_dir / "e2_scale_stability.csv", index=False)
    pd.DataFrame(e2_per_cls_rows).to_csv(out_dir / "e2_per_class_uncertainty.csv", index=False)
    pd.DataFrame(e3_cal_rows).to_csv(out_dir / "e3_calibration_compare.csv", index=False)

    # =========================================================================
    # PART 3: E3 Shift Detection & 7-Method Recording-Level Aggregation & Agent Audit
    # =========================================================================
    # Fit SourceManifoldShiftDetector strictly on source train features (All60 physics & 384-d pooled waveform)
    y_src = frames_all["source_oof"]["y_true"].to_numpy(dtype=int)
    x_phys_tr = np.log1p(frames_all["source_oof"][list(PCOLS)].to_numpy(dtype=np.float64))
    det_phys = SourceManifoldShiftDetector().fit(x_phys_tr, y_src)
    det_wave = SourceManifoldShiftDetector().fit(pooled_all["source_oof"], y_src)

    shift_rows = []
    rec_rows = []
    rec_summary_for_agent = {sp: [] for sp in ("source_oof", "calib", "test", "test_ood")}

    for sp in ("source_oof", "calib", "test", "test_ood"):
        fr = frames_all[sp]
        y = fr["y_true"].to_numpy(dtype=int)
        files = fr["file"].to_numpy()
        ec = e3_cache_winner[sp]
        pm = ec["p_mean"]
        err = (pm.argmax(1) != y).astype(int)

        d_phys, q_phys = det_phys.score(np.log1p(fr[list(PCOLS)].to_numpy(dtype=np.float64)))
        d_wave, q_wave = det_wave.score(pooled_all[sp])
        s_shift = np.maximum(q_phys, q_wave)

        p_w5 = w5_all[sp]
        d_js = js_divergence(pm, p_w5)
        g1_p = pm[:, [1, 2, 4]].sum(axis=1)
        g1_w = p_w5[:, [1, 2, 4]].sum(axis=1)
        delta_g1 = np.abs(g1_p - g1_w)

        # Error-detection & G2-calib error-detection on shift detectors
        g2m = np.isin(y, (0, 3))
        for sname, sc_v in (("d_phys", d_phys), ("d_wave", d_wave), ("s_shift", s_shift), ("D_JS", d_js), ("delta_g1", delta_g1), ("H_pred", ec["h_tot"]), ("U_epi", ec["u_epi"]), ("neg_SNR_z", -ec["snr_z"])):
            au_all = float(roc_auc_score(err, sc_v)) if np.unique(err).size == 2 else np.nan
            err_g2 = err[g2m]
            au_g2 = float(roc_auc_score(err_g2, sc_v[g2m])) if np.unique(err_g2).size == 2 else np.nan
            shift_rows.append({
                "split": sp, "score": sname,
                "mean": round(float(sc_v.mean()), 4), "q90": round(float(np.quantile(sc_v, 0.90)), 4),
                "err_auroc_all": np.nan if np.isnan(au_all) else round(au_all, 4),
                "err_auroc_g2": np.nan if np.isnan(au_g2) else round(au_g2, 4),
            })

        # Recording-level 7-method aggregation
        dr = ec["draws"]
        for fn in pd.unique(files):
            m = files == fn
            yt = int(y[m][0])
            spd = float(fr.loc[m, "speed"].iloc[0])
            res7 = aggregate_recording_7methods(
                ec["p_m"][:, m, :],
                dr["zc_m"][:, m], dr["zm_m"][:, m], dr["zw_m"][:, m], dr["zg2_m"][:, m],
                cal=ec["cal_node"],
            )
            win_acc_f = float((pm[m].argmax(1) == yt).mean())
            s_shift_q90 = float(np.quantile(s_shift[m], 0.90))
            d_phys_q90 = float(np.quantile(d_phys[m], 0.90))
            d_wave_q90 = float(np.quantile(d_wave[m], 0.90))
            d_js_mean = float(d_js[m].mean())
            dg1_mean = float(delta_g1[m].mean())
            snr_min_q10 = float(np.quantile(ec["snr_z"][m], 0.10))

            for mname, r_res in res7.items():
                pred_r = int(r_res["pred"])
                rec_rows.append({
                    "split": sp, "file": fn, "y_true": yt, "true_name": NAMES[yt], "speed": spd,
                    "n_win": int(m.sum()), "win_acc": round(win_acc_f, 4),
                    "agg_method": mname, "pred": pred_r, "pred_name": NAMES[pred_r], "rec_correct": int(pred_r == yt),
                    "conf": round(r_res["conf"], 4), "H_r": round(r_res["H_r"], 5),
                    "U_epi_r": round(r_res["U_epi_r"], 5), "R_acc": round(r_res["R_acc"], 4),
                    "R_acc_q90": round(r_res["R_acc_q90"], 4), "true_err_cost": float(COST[yt, pred_r]),
                    "s_shift_q90": round(s_shift_q90, 4), "d_phys_q90": round(d_phys_q90, 3),
                    "d_wave_q90": round(d_wave_q90, 3), "d_js_mean": round(d_js_mean, 4), "delta_g1_mean": round(dg1_mean, 4),
                })

            # Keep tail_risk_aware + icc_logodds_pool for read-only counterfactual Agent interface audit
            tr_res = res7["tail_risk_aware"]
            lo_res = res7["icc_logodds_pool"]
            rec_summary_for_agent[sp].append({
                "split": sp, "file": fn, "y_true": yt, "speed": spd,
                "pred_base": int(tr_res["pred"]), "R_acc": float(tr_res["R_acc"]), "R_acc_q90": float(tr_res["R_acc_q90"]),
                "U_epi_r": float(tr_res["U_epi_r"]), "s_shift_q90": s_shift_q90, "d_js_mean": d_js_mean, "dg1_mean": dg1_mean,
                "snr_q10": snr_min_q10, "pred_lo": int(lo_res["pred"]), "R_lo_q90": float(lo_res["R_acc_q90"]),
            })

    pd.DataFrame(shift_rows).to_csv(out_dir / "e3_shift_detection.csv", index=False)
    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(out_dir / "e3_record_aggregation.csv", index=False)

    # Read-only Counterfactual Agent Interface Policy Audit (thresholds calibrated STRICTLY on source_oof + calib!)
    src_recs = rec_summary_for_agent["source_oof"]
    cal_recs = rec_summary_for_agent["calib"]
    tau_js = float(np.quantile([r["d_js_mean"] for r in src_recs], 0.95))
    tau_dg1 = float(np.quantile([r["dg1_mean"] for r in src_recs], 0.95))
    tau_shift = float(max(0.99, np.quantile([r["s_shift_q90"] for r in cal_recs], 0.95)))
    tau_cost = float(C_REVIEW)  # cost-equilibrium accept limit = 1.5

    agent_audit_rows = []
    for sp in ("source_oof", "calib", "test", "test_ood"):
        recs = rec_summary_for_agent[sp]
        n_acc, n_acc_err, n_reass, n_rev = 0, 0, 0, 0
        tot_cost = 0.0
        always_acc_cost = sum(float(COST[r["y_true"], r["pred_base"]]) for r in recs) / len(recs)
        for r in recs:
            # 1) Extreme unmodeled shift or extreme unresolvable risk
            if r["s_shift_q90"] > tau_shift:
                action = "HUMAN_REVIEW"
                cost = float(C_REVIEW)
                n_rev += 1
            elif (r["d_js_mean"] > tau_js) or (r["dg1_mean"] > tau_dg1) or (0.25 < r["R_acc_q90"] <= tau_cost and r["snr_q10"] < 1.5):
                # Reassess via ICC log-odds multi-window pooling (+C_reassess = 0.25)
                action = "REASSESS"
                n_reass += 1
                if r["R_lo_q90"] <= tau_cost:
                    cost = float(C_REASSESS) + float(COST[r["y_true"], r["pred_lo"]])
                    n_acc += 1
                    if r["pred_lo"] != r["y_true"]:
                        n_acc_err += 1
                else:
                    cost = float(C_REASSESS) + float(C_REVIEW)
                    n_rev += 1
            elif r["R_acc_q90"] <= tau_cost:
                action = "ACCEPT"
                cost = float(COST[r["y_true"], r["pred_base"]])
                n_acc += 1
                if r["pred_base"] != r["y_true"]:
                    n_acc_err += 1
            else:
                action = "HUMAN_REVIEW"
                cost = float(C_REVIEW)
                n_rev += 1
            tot_cost += cost
        n_f = len(recs)
        agent_audit_rows.append({
            "split": sp, "n_files": n_f,
            "tau_cost": round(tau_cost, 3), "tau_js": round(tau_js, 4), "tau_dg1": round(tau_dg1, 4), "tau_shift": round(tau_shift, 4),
            "accept_final_rate": round(n_acc / n_f, 4),
            "reassess_rate": round(n_reass / n_f, 4),
            "human_review_rate": round(n_rev / n_f, 4),
            "iaar_accept_err": round(n_acc_err / max(n_acc, 1), 4),
            "avg_agent_cost": round(tot_cost / n_f, 4),
            "always_accept_cost": round(always_acc_cost, 4),
            "always_review_cost": float(C_REVIEW),
        })
    pd.DataFrame(agent_audit_rows).to_csv(out_dir / "e3_agent_interface_audit.csv", index=False)

    prov = {
        "command": "phase2_5_hier_soip/run_phase2_5.py --device cpu",
        "device": str(device),
        "elapsed_sec": round(time.time() - t_start, 2),
        "e1_top_overall_macro_f1": e1_top_macro,
        "e1_winner_source_oof": e1_winner,
        "alpha0_star_source_oof": alpha0_star,
        "seeds": [0, 1, 2, 3, 4],
        "scales": ["300", "all_valid"],
        "protocols": ["native_scale", "fixed_eval300"],
        "zero_gpu_training": True,
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"[phase2.5] Completed cleanly in {prov['elapsed_sec']}s -> {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "full_data_study/cache")
    ap.add_argument("--p25-cache", type=Path, default=P25_DIR / "cache")
    ap.add_argument("--out-dir", type=Path, default=P25_DIR / "outputs")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.device != "cpu":
        raise ValueError("Phase 2.5 execution is restricted strictly to CPU cached evaluation (--device cpu).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(args.cache_dir / "all_valid_meta.csv")
    phys_all = np.load(args.cache_dir / "all_valid_physics.npy")
    scale_indices = json.loads((args.cache_dir / "scale_indices.json").read_text(encoding="utf-8"))
    sig_bank = {rel: np.load(ROOT / rel, mmap_mode="r") for rel in meta_df["sig0_path"].unique()}

    run_scale_study(meta_df, phys_all, scale_indices, sig_bank, args.p25_cache, args.out_dir, torch.device("cpu"))


if __name__ == "__main__":
    main()

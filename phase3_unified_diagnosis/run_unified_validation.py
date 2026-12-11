"""Phase 3 Step 2: Matched 4-Variant Validation, Mathematical Audit & Engineering Cost Benchmark.

Evaluates V1_Unified_Det, V2_Physics_Unc_Only, V3_Waveform_MC_Only, and V4_Unified_Joint_Unc
on IDENTICAL checkpoints, SpeedProj, features, MAP-fitted node_wise_no_bias calibration, and splits.
"""
from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

P3_DIR = Path(__file__).resolve().parent
ROOT = P3_DIR.parent
for p in (
    str(ROOT),
    str(P3_DIR),
    str(ROOT / "phase2_5_hier_soip"),
    str(ROOT / "phase1_study"),
    str(ROOT / "full_data_study"),
    str(ROOT / "024"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import apply_node_wise_calibration_and_fuse, fit_node_wise_calibration  # noqa: E402
from mc_gapgmp import extract_pooled_gapgmp_from_ckpt, load_gapgmp_head  # noqa: E402
from metrics_suite import brier_score_multiclass, classification_metrics, trustworthiness_metrics  # noqa: E402
from record_aggregation import paired_cluster_bootstrap  # noqa: E402
from routing_factorized import NAMES, expected_calibration_error  # noqa: E402
from run_phase2_5 import _assemble_scale_frames, _slice_fixed300_pos  # noqa: E402
from uncertainty_models import NodeCovarianceBundle  # noqa: E402
from unified_model import (  # noqa: E402
    build_unified_physics,
    predict_w2_det_and_locked_mc,
    propagate_and_summarize,
    reliability_bins_table,
    sample_antithetic_node_logits,
)


def _full_eval_row(
    variant: str,
    protocol: str,
    seed: int,
    split: str,
    y_true: np.ndarray,
    files: np.ndarray,
    probs: np.ndarray,
    h_pred: np.ndarray,
    u_epi: np.ndarray,
    p_disp_rms: np.ndarray,
    sigma_z: np.ndarray,
    snr_z: np.ndarray,
    ref_pred: np.ndarray | None,
) -> tuple[dict, list[list[int]]]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    err = (pred != y).astype(int)

    cm_m = classification_metrics(y, p, files)
    pc = cm_m["per_class"]
    boot = paired_cluster_bootstrap(files, y, pred, ref_pred, n_boot=2000, seed=0)
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    ece = float(expected_calibration_error(p, y, bins=10))
    brier = float(brier_score_multiclass(y, p))

    # Selective prediction via H_pred, U_epi, p_disp_rms, and -SNR_z
    def _unc_stats(u_vec: np.ndarray, tag: str) -> dict:
        u_arr = np.asarray(u_vec, dtype=np.float64)
        if np.unique(err).size < 2 or np.allclose(u_arr, u_arr[0]):
            return {
                f"auroc_{tag}": np.nan,
                f"auprc_{tag}": np.nan,
                f"aurc_{tag}": round(float(err.mean()), 5),
                **{f"risk@{c}_{tag}": round(float(err.mean()), 5) for c in (60, 70, 80, 90, 100)},
            }
        order = np.argsort(u_arr, kind="mergesort")
        risks = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        cov = np.arange(1, len(order) + 1) / len(order)
        out_u = {
            f"auroc_{tag}": round(float(roc_auc_score(err, u_arr)), 5),
            f"auprc_{tag}": round(float(average_precision_score(err, u_arr)), 5),
            f"aurc_{tag}": round(float(np.trapezoid(risks, cov)), 5),
        }
        for cp in (60, 70, 80, 90, 100):
            k = max(1, int(np.ceil((cp / 100.0) * len(order))))
            out_u[f"risk@{cp}_{tag}"] = round(float(err[order[:k]].mean()), 5)
        return out_u

    row = {
        "variant": variant,
        "protocol": protocol,
        "seed": int(seed),
        "split": split,
        "n_windows": cm_m["n_windows"],
        "n_files": cm_m["n_files"],
        "window_acc": cm_m["window_acc"],
        "acc_ci95": f"[{boot['acc_ci95'][0]:.4f}, {boot['acc_ci95'][1]:.4f}]",
        "macro_f1": cm_m["macro_f1"],
        "f1_ci95": f"[{boot['macro_f1_ci95'][0]:.4f}, {boot['macro_f1_ci95'][1]:.4f}]",
        "delta_acc_vs_V1_ci95": "" if ref_pred is None else f"[{boot['delta_acc_ci95'][0]:+.4f}, {boot['delta_acc_ci95'][1]:+.4f}]",
        "file_vote_correct": cm_m["file_vote_correct"],
        "file_prob_correct": cm_m["file_prob_correct"],
        "broken_harm": cm_m["broken_harm"],
        "healthy_p": pc["healthy"]["precision"],
        "healthy_r": pc["healthy"]["recall"],
        "healthy_f1": pc["healthy"]["f1"],
        "broken_p": pc["broken"]["precision"],
        "broken_r": pc["broken"]["recall"],
        "broken_f1": pc["broken"]["f1"],
        "missing_p": pc["missing_tooth"]["precision"],
        "missing_r": pc["missing_tooth"]["recall"],
        "missing_f1": pc["missing_tooth"]["f1"],
        "crack_p": pc["root_crack"]["precision"],
        "crack_r": pc["root_crack"]["recall"],
        "crack_f1": pc["root_crack"]["f1"],
        "wear_p": pc["wear"]["precision"],
        "wear_r": pc["wear"]["recall"],
        "wear_f1": pc["wear"]["f1"],
        "ece": round(ece, 5),
        "nll": round(nll, 5),
        "brier": round(brier, 5),
        "mean_h_pred": round(float(h_pred.mean()), 5),
        "mean_p_disp_rms": round(float(p_disp_rms.mean()), 5),
        "mean_u_epi": round(float(u_epi.mean()), 5),
        "mean_sigma_z": round(float(sigma_z.mean()), 5),
        "mean_snr_z": round(float(snr_z.mean()), 4),
    }
    row.update(_unc_stats(h_pred, "ent"))
    row.update(_unc_stats(u_epi, "epi"))
    row.update(_unc_stats(p_disp_rms, "disp"))
    row.update(_unc_stats(-snr_z, "snr_z"))
    cmat = confusion_matrix(y, pred, labels=[0, 1, 2, 3, 4]).tolist()
    return row, cmat


def _bench_waveform_device(dev_str: str, ckpt_path: Path, x_np: np.ndarray) -> dict:
    dev = torch.device(dev_str)
    from windgear.models import build_model

    model = build_model("caresnet", in_channels=1, num_classes=5, length=4096).to(dev)
    obj = torch.load(ckpt_path, map_location=dev, weights_only=False)
    sd = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    model.load_state_dict(sd, strict=True)
    model.eval()

    x_t = torch.from_numpy(x_np)
    # Warmup
    with torch.inference_mode():
        _ = model.forward_feature_map(x_t[:256].to(dev))
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    outs = []
    with torch.inference_mode():
        for i in range(0, len(x_t), 512):
            fmap = model.forward_feature_map(x_t[i : i + 512].to(dev))
            outs.append(torch.cat([fmap.mean(-1), fmap.amax(-1)], dim=1).cpu())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024**2)) if dev.type == "cuda" else 0.0
    return {"device": str(dev), "n_windows": int(len(x_t)), "elapsed_sec": round(dt, 4), "peak_vram_mb": round(peak_mb, 2)}


def run() -> None:
    t_start = time.time()
    out_dir = P3_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_torch = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_fd = ROOT / "full_data_study/cache"
    meta_df = pd.read_csv(cache_fd / "all_valid_meta.csv")
    phys_all = np.load(cache_fd / "all_valid_physics.npy")
    scale_indices = json.loads((cache_fd / "scale_indices.json").read_text(encoding="utf-8"))
    sig_bank = {rel: np.load(ROOT / rel, mmap_mode="r") for rel in meta_df["sig0_path"].unique()}
    frames_all = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])
    frames_300 = _assemble_scale_frames(meta_df, phys_all, scale_indices["300"])
    fix_pos = {sp: _slice_fixed300_pos(frames_all[sp], frames_300[sp]) for sp in ("calib", "test", "test_ood")}

    # Reuse frozen Phase 2.5 pooled [N, 384] GAP+GMP cache (identical frozen CAResNet features)
    cache_p25 = ROOT / "phase2_5_hier_soip/cache/pooled_gapgmp_all_valid.npz"
    if cache_p25.exists():
        z = np.load(cache_p25)
        pooled = {sp: z[f"pool_{sp}"] for sp in ("source_oof", "calib", "test", "test_ood")}
    else:
        raise FileNotFoundError(f"Expected frozen Phase 2.5 cache at {cache_p25}")

    ckpt_dir = ROOT / "full_data_study/outputs/scale_ladder/scale_all_valid/checkpoints"
    fold_heads = [load_gapgmp_head(ckpt_dir / f"gapgmp_fold{k}.pt", dev_torch) for k in range(4)]
    full_head = load_gapgmp_head(ckpt_dir / "gapgmp_full.pt", dev_torch)

    # Fit canonical physics nodes (fold models for source_oof + full model for target splits)
    src = frames_all["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_spds = sorted(np.unique(spd_src).tolist())
    alpha_0 = 10.0

    fold_models, fold_covs, xb_oof = {}, {}, {}
    for k, spd in enumerate(uniq_spds):
        held = spd_src == spd
        df_tr = src.loc[~held].reset_index(drop=True)
        df_te = src.loc[held].reset_index(drop=True)
        mk = build_unified_physics(ridge_gamma=0.05).fit(df_tr)
        fold_models[k] = mk
        fold_covs[k] = {
            "c": NodeCovarianceBundle(mk.coarse, alpha_0=alpha_0),
            "m": NodeCovarianceBundle(mk.missing, alpha_0=alpha_0),
            "w": NodeCovarianceBundle(mk.wb, alpha_0=alpha_0),
        }
        xb_oof[k] = {
            "c": mk.coarse.design_matrix(df_te),
            "m": mk.missing.design_matrix(df_te),
            "w": mk.wb.design_matrix(df_te),
        }

    full_phys = build_unified_physics(ridge_gamma=0.05).fit(src)
    full_covs = {
        "c": NodeCovarianceBundle(full_phys.coarse, alpha_0=alpha_0),
        "m": NodeCovarianceBundle(full_phys.missing, alpha_0=alpha_0),
        "w": NodeCovarianceBundle(full_phys.wb, alpha_0=alpha_0),
    }
    xb_targ = {
        sp: {
            "c": full_phys.coarse.design_matrix(frames_all[sp]),
            "m": full_phys.missing.design_matrix(frames_all[sp]),
            "w": full_phys.wb.design_matrix(frames_all[sp]),
        }
        for sp in ("calib", "test", "test_ood")
    }

    # Precompute deterministic W_head_2 outputs across splits
    w2_det_sp = {}
    # source_oof
    n_src = len(src)
    dz_src = np.zeros(n_src, dtype=np.float64)
    for k, spd in enumerate(uniq_spds):
        held = spd_src == spd
        rk = predict_w2_det_and_locked_mc(fold_heads[k], pooled["source_oof"][held], dev_torch, m_samples=4, seed=k)
        dz_src[held] = rk["dz_det"]
    w2_det_sp["source_oof"] = dz_src
    for sp in ("calib", "test", "test_ood"):
        w2_det_sp[sp] = predict_w2_det_and_locked_mc(full_head, pooled[sp], dev_torch, m_samples=4, seed=0)["dz_det"]

    # Deterministic MAP-fitted node_wise_no_bias calibration on `calib` (FROZEN across all 4 variants & seeds!)
    cal_map = fit_node_wise_calibration(
        full_phys.coarse.predict_logits(frames_all["calib"]),
        full_phys.missing.predict_logits(frames_all["calib"]),
        full_phys.wb.predict_logits(frames_all["calib"]),
        w2_det_sp["calib"],
        frames_all["calib"]["y_true"].to_numpy(dtype=int),
        fit_wb_bias=False,
    )
    print(f"[phase3] Frozen MAP node_wise_no_bias calibration: {cal_map}", flush=True)

    # =========================================================================
    # Mathematical Validation Checks: M-convergence, Jensen's Gap, Locked vs IID MC
    # =========================================================================
    m_conv_rows = []
    # Compare M in {30, 64, 128, 256} on `test` against `M=256` reference (recording-coherent)
    test_df = frames_all["test"]
    test_files = test_df["file"].to_numpy()
    p_by_m = {}
    u_by_m = {}
    y_test = test_df["y_true"].to_numpy(dtype=int)

    for m_cnt in (30, 64, 128, 256):
        muc, sigc, zc_m = sample_antithetic_node_logits(full_covs["c"], xb_targ["test"]["c"], "hybrid_cr1_fp_null", m_cnt, seed=11)
        mum, sigm, zm_m = sample_antithetic_node_logits(full_covs["m"], xb_targ["test"]["m"], "hybrid_cr1_fp_null", m_cnt, seed=12)
        muw, sigw, zw_m = sample_antithetic_node_logits(full_covs["w"], xb_targ["test"]["w"], "hybrid_cr1_fp_null", m_cnt, seed=13)
        zg2_m = np.zeros((m_cnt, len(test_df)), dtype=np.float64)
        sig_g2 = np.zeros(len(test_df), dtype=np.float64)
        # Recording-coherent locked MC Dropout per file
        for fn_idx, fn in enumerate(pd.unique(test_files)):
            mf = test_files == fn
            rw = predict_w2_det_and_locked_mc(full_head, pooled["test"][mf], dev_torch, m_samples=m_cnt, seed=100 + fn_idx, lock_mask_across_windows=True)
            zg2_m[:, mf] = rw["dz_samples"]
            sig_g2[mf] = rw["sigma_z_g2"]
        res_m = propagate_and_summarize(
            zc_m, zm_m, zw_m, zg2_m, muc, sigc, mum, sigm, muw, sigw, w2_det_sp["test"], sig_g2, cal_map
        )
        p_by_m[m_cnt] = res_m["p_mean"]
        u_by_m[m_cnt] = res_m["u_epi"]
        err_t = (res_m["p_mean"].argmax(1) != y_test).astype(int)
        m_conv_rows.append({
            "M": m_cnt,
            "acc": round(float(1.0 - err_t.mean()), 5),
            "nll": round(float(-np.log(np.clip(res_m["p_mean"][np.arange(len(y_test)), y_test], 1e-12, 1.0)).mean()), 5),
            "mean_u_epi": round(float(res_m["u_epi"].mean()), 6),
            "auroc_epi": round(float(roc_auc_score(err_t, res_m["u_epi"])), 5),
            "auroc_snr_z": round(float(roc_auc_score(err_t, -res_m["snr_z"])), 5),
        })
    p_ref_256 = p_by_m[256]
    for row in m_conv_rows:
        mc_ = row["M"]
        l1 = np.abs(p_by_m[mc_] - p_ref_256).sum(axis=1)
        row["max_l1_vs_256"] = round(float(l1.max()), 6)
        row["mean_l1_vs_256"] = round(float(l1.mean()), 6)
        row["max_u_diff_vs_256"] = round(float(np.abs(u_by_m[mc_] - u_by_m[256]).max()), 6)

    # Jensen's gap test: E[P(theta^(m))] vs P(E[theta]) on calib/test/test_ood (M=128)
    jensen_stats = {}
    for sp in ("calib", "test", "test_ood"):
        zc_d = (xb_targ[sp]["c"] @ full_phys.coarse.theta_map)[None, :]
        zm_d = (xb_targ[sp]["m"] @ full_phys.missing.theta_map)[None, :]
        zw_d = (xb_targ[sp]["w"] @ full_phys.wb.theta_map)[None, :]
        p_det_sp = apply_node_wise_calibration_and_fuse(zc_d, zm_d, zw_d, w2_det_sp[sp][None, :], cal_map)[0]

        _, _, zc_128 = sample_antithetic_node_logits(full_covs["c"], xb_targ[sp]["c"], "hybrid_cr1_fp_null", 128, seed=1)
        _, _, zm_128 = sample_antithetic_node_logits(full_covs["m"], xb_targ[sp]["m"], "hybrid_cr1_fp_null", 128, seed=2)
        _, _, zw_128 = sample_antithetic_node_logits(full_covs["w"], xb_targ[sp]["w"], "hybrid_cr1_fp_null", 128, seed=3)
        p_mean_phys = apply_node_wise_calibration_and_fuse(zc_128, zm_128, zw_128, np.repeat(w2_det_sp[sp][None, :], 128, axis=0), cal_map).mean(axis=0)
        l1_jg = np.abs(p_mean_phys - p_det_sp).sum(axis=1)
        jensen_stats[sp] = {"mean_l1_jensen_gap": round(float(l1_jg.mean()), 6), "max_l1_jensen_gap": round(float(l1_jg.max()), 6)}

    # Locked vs independent-per-window MC Dropout check on calib R2_20.MAT (7503 windows)
    r2_mask = frames_all["calib"]["file"].to_numpy() == "R2_20.MAT"
    rw_locked = predict_w2_det_and_locked_mc(full_head, pooled["calib"][r2_mask], dev_torch, m_samples=128, seed=42, lock_mask_across_windows=True)
    rw_iid = predict_w2_det_and_locked_mc(full_head, pooled["calib"][r2_mask], dev_torch, m_samples=128, seed=42, lock_mask_across_windows=False)
    # Record-level mean q_m dispersion across the M=128 draws
    ql_rec = rw_locked["q_samples"].mean(axis=1)  # [128, 2]
    qi_rec = rw_iid["q_samples"].mean(axis=1)     # [128, 2]
    hl_tot = -(ql_rec.mean(0) * np.log(ql_rec.mean(0))).sum()
    hl_con = -(ql_rec * np.log(ql_rec)).sum(1).mean()
    hi_tot = -(qi_rec.mean(0) * np.log(qi_rec.mean(0))).sum()
    hi_con = -(qi_rec * np.log(qi_rec)).sum(1).mean()

    cov_diag = {k: full_covs[k].diagnostics("hybrid_cr1_fp_null") for k in ("c", "m", "w")}
    math_checks = {
        "frozen_cal_map": {k: round(v, 5) for k, v in cal_map.items()},
        "covariance_diagnostics": cov_diag,
        "m_convergence_test": m_conv_rows,
        "jensen_gap_mean_draws_vs_det_plug": jensen_stats,
        "locked_vs_iid_mc_R2_20": {
            "n_windows": int(r2_mask.sum()),
            "locked_record_q2_std": round(float(ql_rec[:, 1].std()), 6),
            "iid_window_record_q2_std": round(float(qi_rec[:, 1].std()), 6),
            "locked_record_u_epi_g2": round(float(max(0.0, hl_tot - hl_con)), 7),
            "iid_window_record_u_epi_g2": round(float(max(0.0, hi_tot - hi_con)), 7),
        },
    }

    # =========================================================================
    # Matched 4-Variant 5-Seed Evaluation (M=128, identical everything)
    # =========================================================================
    m_draws = 128
    variants = (
        ("V1_Unified_Det", "MAP_det", False),
        ("V2_Physics_Unc_Only", "hybrid_cr1_fp_null", False),
        ("V3_Waveform_MC_Only", "MAP_det", True),
        ("V4_Unified_Joint_Unc", "hybrid_cr1_fp_null", True),
    )

    all_rows = []
    confusions = {}
    rel_rows = []
    per_cls_rows = []
    v1_preds_native = {}
    v1_preds_fixed = {}

    # Pre-cache locked MC predictions per seed & split (coherent per recording file!)
    mc_cache = {}
    for seed in range(5):
        mc_cache[seed] = {}
        for sp in ("source_oof", "calib", "test", "test_ood"):
            fr = frames_all[sp]
            files_sp = fr["file"].to_numpy()
            n_sp = len(fr)
            dz_m_all = np.zeros((m_draws, n_sp), dtype=np.float64)
            sig_g2_all = np.zeros(n_sp, dtype=np.float64)
            if sp == "source_oof":
                for k, spd in enumerate(uniq_spds):
                    held_spd = src["speed"].to_numpy(dtype=float) == spd
                    files_k = pd.unique(files_sp[held_spd])
                    for f_i, fn in enumerate(files_k):
                        mf = files_sp == fn
                        rw = predict_w2_det_and_locked_mc(
                            fold_heads[k], pooled["source_oof"][mf], dev_torch,
                            m_samples=m_draws, seed=seed * 1000 + k * 50 + f_i, lock_mask_across_windows=True
                        )
                        dz_m_all[:, mf] = rw["dz_samples"]
                        sig_g2_all[mf] = rw["sigma_z_g2"]
            else:
                for f_i, fn in enumerate(pd.unique(files_sp)):
                    mf = files_sp == fn
                    rw = predict_w2_det_and_locked_mc(
                        full_head, pooled[sp][mf], dev_torch,
                        m_samples=m_draws, seed=seed * 1000 + 200 + f_i, lock_mask_across_windows=True
                    )
                    dz_m_all[:, mf] = rw["dz_samples"]
                    sig_g2_all[mf] = rw["sigma_z_g2"]
            mc_cache[seed][sp] = {"dz_m": dz_m_all, "sig_g2": sig_g2_all}

    for vname, cov_t, use_mc in variants:
        n_seeds_v = 1 if (cov_t == "MAP_det" and not use_mc) else 5
        for seed in range(n_seeds_v):
            for sp in ("source_oof", "calib", "test", "test_ood"):
                fr = frames_all[sp]
                y_sp = fr["y_true"].to_numpy(dtype=int)
                files_sp = fr["file"].to_numpy()
                n_sp = len(fr)

                if sp == "source_oof":
                    zc_m = np.zeros((m_draws, n_sp)); zm_m = np.zeros((m_draws, n_sp)); zw_m = np.zeros((m_draws, n_sp))
                    mu_c = np.zeros(n_sp); sig_c = np.zeros(n_sp)
                    mu_m = np.zeros(n_sp); sig_m = np.zeros(n_sp)
                    mu_w = np.zeros(n_sp); sig_w = np.zeros(n_sp)
                    for k, spd in enumerate(uniq_spds):
                        held = spd_src == spd
                        mc_, sc_, zc_k = sample_antithetic_node_logits(fold_covs[k]["c"], xb_oof[k]["c"], cov_t, m_draws, seed=seed * 100 + k)
                        mm_, sm_, zm_k = sample_antithetic_node_logits(fold_covs[k]["m"], xb_oof[k]["m"], cov_t, m_draws, seed=seed * 100 + k + 10)
                        mw_, sw_, zw_k = sample_antithetic_node_logits(fold_covs[k]["w"], xb_oof[k]["w"], cov_t, m_draws, seed=seed * 100 + k + 20)
                        mu_c[held], sig_c[held], zc_m[:, held] = mc_, sc_, zc_k
                        mu_m[held], sig_m[held], zm_m[:, held] = mm_, sm_, zm_k
                        mu_w[held], sig_w[held], zw_m[:, held] = mw_, sw_, zw_k
                else:
                    mu_c, sig_c, zc_m = sample_antithetic_node_logits(full_covs["c"], xb_targ[sp]["c"], cov_t, m_draws, seed=seed * 100 + 50)
                    mu_m, sig_m, zm_m = sample_antithetic_node_logits(full_covs["m"], xb_targ[sp]["m"], cov_t, m_draws, seed=seed * 100 + 60)
                    mu_w, sig_w, zw_m = sample_antithetic_node_logits(full_covs["w"], xb_targ[sp]["w"], cov_t, m_draws, seed=seed * 100 + 70)

                mu_g2 = w2_det_sp[sp]
                if use_mc:
                    zg2_m = mc_cache[seed][sp]["dz_m"]
                    sig_g2 = mc_cache[seed][sp]["sig_g2"]
                else:
                    zg2_m = np.repeat(mu_g2[None, :], m_draws, axis=0)
                    sig_g2 = np.zeros(n_sp, dtype=np.float64)

                res = propagate_and_summarize(
                    zc_m, zm_m, zw_m, zg2_m, mu_c, sig_c, mu_m, sig_m, mu_w, sig_w, mu_g2, sig_g2, cal_map
                )
                # Verify normalization & non-negativity invariant strictly
                assert (res["p_mean"] > 0.0).all()
                assert np.max(np.abs(res["p_mean"].sum(axis=1) - 1.0)) < 1e-11
                g1_post = res["p_mean"][:, [1, 2, 4]].sum(axis=1)
                g1_node = expit(zc_m / cal_map["T_coarse"]).mean(axis=0)
                max_g1_viol = float(np.max(np.abs(g1_post - g1_node)))
                assert max_g1_viol < 1e-10, f"Coarse conservation violated: {max_g1_viol}"

                if vname == "V1_Unified_Det":
                    v1_preds_native[sp] = res["pred"]

                row, cmat = _full_eval_row(
                    vname, "native_scale", seed, sp, y_sp, files_sp, res["p_mean"],
                    res["h_pred"], res["u_epi"], res["p_disp_rms"], res["sigma_z"], res["snr_z"],
                    ref_pred=v1_preds_native[sp],
                )
                all_rows.append(row)
                if seed == 0:
                    confusions[f"native|{vname}|{sp}"] = cmat
                    for rb in reliability_bins_table(res["p_mean"], y_sp, n_bins=10):
                        rel_rows.append({"variant": vname, "split": sp, **rb})
                    err_sp = (res["pred"] != y_sp).astype(int)
                    for c_idx, cname in enumerate(NAMES):
                        mc = y_sp == c_idx
                        n_err_c = int(err_sp[mc].sum())
                        per_cls_rows.append({
                            "variant": vname, "split": sp, "class": cname,
                            "n_win": int(mc.sum()), "n_err": n_err_c,
                            "recall": round(float(1.0 - err_sp[mc].mean()), 4),
                            "mean_h": round(float(res["h_pred"][mc].mean()), 5),
                            "mean_u_epi": round(float(res["u_epi"][mc].mean()), 5),
                            "mean_snr_z": round(float(res["snr_z"][mc].mean()), 4),
                            "auroc_ent": round(float(roc_auc_score(err_sp[mc], res["h_pred"][mc])), 4) if 0 < n_err_c < int(mc.sum()) else np.nan,
                            "auroc_epi": round(float(roc_auc_score(err_sp[mc], res["u_epi"][mc])), 4) if 0 < n_err_c < int(mc.sum()) else np.nan,
                            "auroc_snrz": round(float(roc_auc_score(err_sp[mc], -res["snr_z"][mc])), 4) if 0 < n_err_c < int(mc.sum()) else np.nan,
                        })

                if sp in fix_pos:
                    pos = fix_pos[sp]
                    if vname == "V1_Unified_Det":
                        v1_preds_fixed[sp] = res["pred"][pos]
                    rf, cmat_f = _full_eval_row(
                        vname, "fixed_eval300", seed, sp, y_sp[pos], files_sp[pos], res["p_mean"][pos],
                        res["h_pred"][pos], res["u_epi"][pos], res["p_disp_rms"][pos], res["sigma_z"][pos], res["snr_z"][pos],
                        ref_pred=v1_preds_fixed[sp],
                    )
                    all_rows.append(rf)
                    if seed == 0:
                        confusions[f"fixed_eval300|{vname}|{sp}"] = cmat_f

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(out_dir / "unified_4variant_metrics_raw.csv", index=False)

    # Aggregate multi-seed summary cleanly
    skip_cols = {"variant", "protocol", "seed", "split", "n_windows", "n_files", "acc_ci95", "f1_ci95", "delta_acc_vs_V1_ci95", "file_vote_correct", "file_prob_correct"}
    num_cols = [c for c in df_all.columns if c not in skip_cols]
    sum_rows = []
    for (var, prot, sp), g in df_all.groupby(["variant", "protocol", "split"], sort=False):
        r = {
            "variant": var, "protocol": prot, "split": sp, "n_seeds": len(g),
            "n_windows": int(g["n_windows"].iloc[0]), "n_files": int(g["n_files"].iloc[0]),
            "file_prob_correct": g["file_prob_correct"].iloc[0],
            "acc_ci95_s0": g["acc_ci95"].iloc[0],
            "delta_vs_V1_ci95_s0": g["delta_acc_vs_V1_ci95"].iloc[0],
        }
        for c in num_cols:
            vals = pd.to_numeric(g[c], errors="coerce").to_numpy(dtype=np.float64)
            r[f"{c}_mean"] = np.nan if np.isnan(vals).all() else round(float(np.nanmean(vals)), 5)
            r[f"{c}_std"] = np.nan if np.isnan(vals).all() else round(float(np.nanstd(vals)), 5)
        sum_rows.append(r)
    pd.DataFrame(sum_rows).to_csv(out_dir / "unified_4variant_summary.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(out_dir / "unified_reliability_bins.csv", index=False)
    pd.DataFrame(per_cls_rows).to_csv(out_dir / "per_class_uncertainty_unified.csv", index=False)
    (out_dir / "unified_confusions.json").write_text(json.dumps(confusions, indent=2), encoding="utf-8")
    (out_dir / "math_validation_checks.json").write_text(json.dumps(math_checks, indent=2), encoding="utf-8")

    # =========================================================================
    # Engineering Cost Benchmark on Real W2_25.MAT (~300s, 7,055 windows)
    # =========================================================================
    from windgear.models import build_model
    m_ca = build_model("caresnet", in_channels=1, num_classes=5, length=4096)
    n_backbone_params = int(sum(p.numel() for p in m_ca.parameters()))
    n_backbone_feat_params = int(sum(p.numel() for p in m_ca.parameters()) - sum(p.numel() for p in m_ca.fc.parameters()))
    n_w2_params = int(sum(p.numel() for p in full_head.parameters()))
    n_phys_params = int(len(full_phys.coarse.theta_map) + len(full_phys.missing.theta_map) + len(full_phys.wb.theta_map))

    # Real single recording W2_25.MAT waveform slice (7055 windows)
    w2_pos = frames_all["test"]["file"].to_numpy() == "W2_25.MAT"
    w2_df = frames_all["test"].loc[w2_pos].reset_index(drop=True)
    sp0 = w2_df["sig0_path"].iloc[0]
    sig0 = sig_bank[sp0]
    ws = w2_df["window_start"].to_numpy(dtype=np.int64)
    x_w2 = np.empty((len(ws), 1, 4096), dtype=np.float32)
    for j, st in enumerate(ws):
        seg = sig0[st : st + 4096]
        x_w2[j, 0] = (seg - seg.mean()) / (seg.std() + 1e-8)

    wf_cpu = _bench_waveform_device("cpu", ckpt_dir / "W_full.pt", x_w2)
    wf_gpu = _bench_waveform_device("cuda", ckpt_dir / "W_full.pt", x_w2) if torch.cuda.is_available() else None

    tracemalloc.start()
    t_unc0 = time.perf_counter()
    muc, sigc, zc_m = sample_antithetic_node_logits(full_covs["c"], full_phys.coarse.design_matrix(w2_df), "hybrid_cr1_fp_null", 128, seed=0)
    mum, sigm, zm_m = sample_antithetic_node_logits(full_covs["m"], full_phys.missing.design_matrix(w2_df), "hybrid_cr1_fp_null", 128, seed=1)
    muw, sigw, zw_m = sample_antithetic_node_logits(full_covs["w"], full_phys.wb.design_matrix(w2_df), "hybrid_cr1_fp_null", 128, seed=2)
    rw_w2 = predict_w2_det_and_locked_mc(full_head, pooled["test"][w2_pos], dev_torch, m_samples=128, seed=3, lock_mask_across_windows=True)
    _ = propagate_and_summarize(zc_m, zm_m, zw_m, rw_w2["dz_samples"], muc, sigc, mum, sigm, muw, sigw, rw_w2["dz_det"], rw_w2["sigma_z_g2"], cal_map)
    t_unc = time.perf_counter() - t_unc0
    _, peak_cpu_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    eng_bench = {
        "parameter_counts": {
            "CAResNet_total": n_backbone_params,
            "CAResNet_feature_extractor": n_backbone_feat_params,
            "GAPGMPHead_W2": n_w2_params,
            "Physics_3_nodes_total": n_phys_params,
            "Physics_Coarse_All60": int(len(full_phys.coarse.theta_map)),
            "Physics_Missing_Order48": int(len(full_phys.missing.theta_map)),
            "Physics_WB_Order48": int(len(full_phys.wb.theta_map)),
        },
        "single_recording_benchmark_W2_25": {
            "n_windows": int(len(w2_df)),
            "m_samples": 128,
            "waveform_backbone_cpu": wf_cpu,
            "waveform_backbone_gpu": wf_gpu,
            "uncertainty_mc_fusion_sec": round(t_unc, 4),
            "python_traced_peak_mb": round(peak_cpu_py / (1024**2), 2),
        },
        "total_script_elapsed_sec": round(time.time() - t_start, 2),
    }
    (out_dir / "engineering_cost_benchmark.json").write_text(json.dumps(eng_bench, indent=2), encoding="utf-8")
    print(f"[phase3] Step 2 complete in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    run()

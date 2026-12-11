"""Phase 4 Execution Suite: Tasks A, B, C, D, Controlled R0-R5 Sequence, and Final Ablation.

Governance:
  - Model/feature selection STRICTLY via source_oof (incl. extrapolative Condition-1 LOSO).
  - Calibration STRICTLY via `calib` (20 Hz Cond 2) deterministic MAP logits.
  - Historical `test` (25 Hz) & `test_ood` (30/35 Hz) remain read-only preservation splits.
  - Previously inspected `40-55 Hz` (40 files) is strictly a documented repair-evaluation benchmark.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, log_loss, roc_auc_score

P4_DIR = Path(__file__).resolve().parent
ROOT = P4_DIR.parent
P3_DIR = ROOT / "phase3_unified_diagnosis"
for p in (str(ROOT), str(P4_DIR), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "full_data_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from decision_024 import COST, C_REVIEW  # noqa: E402
from hier_soip import apply_node_wise_calibration_and_fuse, fit_node_wise_calibration, fuse_from_node_logits  # noqa: E402
from mc_gapgmp import load_gapgmp_head  # noqa: E402
from metrics_suite import brier_score_multiclass, classification_metrics  # noqa: E402
from policy import default_policy_config, evaluate_policy_for_record  # noqa: E402
from policy_v2 import C_REASSESS_ASSUMED, default_policy_v2_config, evaluate_policy_v2_for_record  # noqa: E402
from record_aggregation import aggregate_recording_7methods, paired_cluster_bootstrap  # noqa: E402
from repairs import RepairedHierSOIPPhysics, SoftWaveCoarseCombiner  # noqa: E402
from reassessment_16rev import extract_or_load_local_16rev_cache  # noqa: E402
from routing_factorized import NAMES, expected_calibration_error  # noqa: E402
from run_phase2_5 import _assemble_scale_frames  # noqa: E402
from uncertainty_models import NodeCovarianceBundle, SourceManifoldShiftDetector, compute_hierarchical_snr, js_divergence  # noqa: E402
from unified_model import PCOLS, predict_w2_det_and_locked_mc, propagate_and_summarize, reliability_bins_table, sample_antithetic_node_logits  # noqa: E402


def _eval_coarse_and_5cls(
    split: str,
    model_name: str,
    y_true: np.ndarray,
    files: np.ndarray,
    z_c: np.ndarray,
    p_5cls: np.ndarray,
    ref_5cls: np.ndarray | None = None,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    yg1 = np.isin(y, (1, 2, 4)).astype(int)
    pg1 = np.clip(expit(z_c), 1e-12, 1.0 - 1e-12)
    coarse_pred = (pg1 >= 0.5).astype(int)
    coarse_acc = float((coarse_pred == yg1).mean())
    coarse_nll = float(log_loss(yg1, pg1, labels=[0, 1]))
    # Coarse binary ECE (10 bins)
    bins = np.linspace(0.0, 1.0, 11)
    p_max_c = np.maximum(pg1, 1.0 - pg1)
    c_corr = (coarse_pred == yg1).astype(np.float64)
    c_ece = 0.0
    for b in range(10):
        m = (p_max_c >= bins[b]) & (p_max_c <= bins[b + 1] if b == 9 else p_max_c < bins[b + 1])
        if m.any():
            c_ece += (m.sum() / len(y)) * abs(c_corr[m].mean() - p_max_c[m].mean())

    p5 = np.clip(np.asarray(p_5cls, dtype=np.float64), 1e-12, 1.0)
    p5 /= p5.sum(axis=1, keepdims=True)
    pred5 = p5.argmax(axis=1)
    cm = classification_metrics(y, p5, files)
    pc = cm["per_class"]

    row = {
        "model": model_name,
        "split": split,
        "n_windows": cm["n_windows"],
        "n_files": cm["n_files"],
        "coarse_acc": round(coarse_acc, 5),
        "coarse_nll": round(coarse_nll, 5),
        "coarse_ece": round(float(c_ece), 5),
        "window_acc": cm["window_acc"],
        "macro_f1": cm["macro_f1"],
        "file_prob_correct": cm["file_prob_correct"],
        "healthy_r": pc["healthy"]["recall"],
        "crack_r": pc["root_crack"]["recall"],
        "broken_r": pc["broken"]["recall"],
        "missing_r": pc["missing_tooth"]["recall"],
        "wear_r": pc["wear"]["recall"],
        "broken_harm": cm["broken_harm"],
        "ece": round(float(expected_calibration_error(p5, y, bins=10)), 5),
        "nll": round(float(-np.log(np.clip(p5[np.arange(len(y)), y], 1e-12, 1.0)).mean()), 5),
    }
    if ref_5cls is not None:
        r_pred = ref_5cls.argmax(axis=1)
        was_err = r_pred != y
        now_corr = pred5 == y
        row["errors_corrected_vs_ref"] = int((was_err & now_corr).sum())
        row["errors_introduced_vs_ref"] = int((~was_err & ~now_corr).sum())
        row["net_gain_windows"] = row["errors_corrected_vs_ref"] - row["errors_introduced_vs_ref"]
    return row


def _eval_full_suite(
    model_name: str,
    seed: int,
    split: str,
    y_true: np.ndarray,
    files: np.ndarray,
    p5: np.ndarray,
    h_pred: np.ndarray,
    u_epi: np.ndarray,
    snr_z: np.ndarray,
    ref_pred: np.ndarray | None = None,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p5, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    err = (pred != y).astype(int)
    conf = p.max(axis=1)
    cm = classification_metrics(y, p, files)
    pc = cm["per_class"]
    boot = paired_cluster_bootstrap(files, y, pred, ref_pred, n_boot=2000, seed=0)

    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    ece = float(expected_calibration_error(p, y, bins=10))
    brier = float(brier_score_multiclass(y, p))
    hi_conf_err = float(((conf >= 0.90) & (err == 1)).mean())
    hi_conf_err_given_hi = float(err[conf >= 0.90].mean()) if (conf >= 0.90).any() else np.nan

    def _u(vec: np.ndarray, tag: str) -> dict:
        v = np.asarray(vec, dtype=np.float64)
        if np.unique(err).size < 2 or np.allclose(v, v[0]):
            return {
                f"auroc_{tag}": np.nan, f"auprc_{tag}": np.nan,
                f"aurc_{tag}": round(float(err.mean()), 5),
                f"risk@80_{tag}": round(float(err.mean()), 5),
            }
        order = np.argsort(v, kind="mergesort")
        risks = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        cov = np.arange(1, len(order) + 1) / len(order)
        k80 = max(1, int(np.ceil(0.80 * len(order))))
        return {
            f"auroc_{tag}": round(float(roc_auc_score(err, v)), 5),
            f"auprc_{tag}": round(float(average_precision_score(err, v)), 5),
            f"aurc_{tag}": round(float(np.trapezoid(risks, cov)), 5),
            f"risk@80_{tag}": round(float(err[order[:k80]].mean()), 5),
        }

    row = {
        "model": model_name, "seed": seed, "split": split,
        "n_windows": cm["n_windows"], "n_files": cm["n_files"],
        "window_acc": cm["window_acc"], "acc_ci95": f"[{boot['acc_ci95'][0]:.4f}, {boot['acc_ci95'][1]:.4f}]",
        "macro_f1": cm["macro_f1"],
        "delta_vs_ref_ci95": "" if ref_pred is None else f"[{boot['delta_acc_ci95'][0]:+.4f}, {boot['delta_acc_ci95'][1]:+.4f}]",
        "file_prob_correct": cm["file_prob_correct"], "broken_harm": cm["broken_harm"],
        "healthy_r": pc["healthy"]["recall"], "broken_r": pc["broken"]["recall"],
        "missing_r": pc["missing_tooth"]["recall"], "crack_r": pc["root_crack"]["recall"],
        "wear_p": pc["wear"]["precision"], "wear_r": pc["wear"]["recall"], "wear_f1": pc["wear"]["f1"],
        "ece": round(ece, 5), "nll": round(nll, 5), "brier": round(brier, 5),
        "hi_conf_err_90_all": round(hi_conf_err, 5),
        "hi_conf_err_90_cond": np.nan if np.isnan(hi_conf_err_given_hi) else round(hi_conf_err_given_hi, 5),
        "mean_h_pred": round(float(h_pred.mean()), 5),
        "mean_u_epi": round(float(u_epi.mean()), 5),
        "mean_snr_z": round(float(snr_z.mean()), 4),
    }
    row.update(_u(h_pred, "ent"))
    row.update(_u(u_epi, "epi"))
    row.update(_u(-snr_z, "snr_z"))
    return row


def run() -> None:
    t0 = time.time()
    out_dir = P4_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------------------------------------------------------
    # Load frozen 20-35 Hz development data + Phase 4 40-55 Hz cache
    # -------------------------------------------------------------------------
    cache_fd = ROOT / "full_data_study/cache"
    meta_df = pd.read_csv(cache_fd / "all_valid_meta.csv")
    phys_all = np.load(cache_fd / "all_valid_physics.npy")
    scale_indices = json.loads((cache_fd / "scale_indices.json").read_text(encoding="utf-8"))
    frames = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])

    z_pool25 = np.load(ROOT / "phase2_5_hier_soip/cache/pooled_gapgmp_all_valid.npz")
    pooled = {sp: z_pool25[f"pool_{sp}"] for sp in ("source_oof", "calib", "test", "test_ood")}
    sl_dir = ROOT / "full_data_study/outputs/scale_ladder/scale_all_valid"
    w5_probs = {sp: np.load(sl_dir / f"W_CAResNet_{sp}.npz")["prob"] for sp in ("source_oof", "calib", "test", "test_ood")}

    ckpt_dir = sl_dir / "checkpoints"
    fold_heads = [load_gapgmp_head(ckpt_dir / f"gapgmp_fold{k}.pt", dev) for k in range(4)]
    full_head = load_gapgmp_head(ckpt_dir / "gapgmp_full.pt", dev)

    # 40-55 Hz Repair Benchmark Cache
    df_ho = pd.read_csv(P4_DIR / "cache/holdout_40_55_meta.csv")
    z_ho = np.load(P4_DIR / "cache/holdout_40_55_bundle.npz", allow_pickle=False)
    df_ho_phys = pd.concat([df_ho, pd.DataFrame(z_ho["phys8"].astype(np.float64), columns=list(PCOLS))], axis=1)
    pooled["all_40_55"] = z_ho["pooled_gapgmp"]
    w5_probs["all_40_55"] = z_ho["w5_probs"]
    frames["all_40_55"] = df_ho_phys

    src = frames["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_spds = sorted(np.unique(spd_src).tolist())

    # Deterministic W_head_2 logits across all splits
    dz_det = {}
    dz_src = np.zeros(len(src), dtype=np.float64)
    for k, spd in enumerate(uniq_spds):
        held = spd_src == spd
        dz_src[held] = predict_w2_det_and_locked_mc(fold_heads[k], pooled["source_oof"][held], dev, m_samples=4, seed=k)["dz_det"]
    dz_det["source_oof"] = dz_src
    for sp in ("calib", "test", "test_ood"):
        dz_det[sp] = predict_w2_det_and_locked_mc(full_head, pooled[sp], dev, m_samples=4, seed=0)["dz_det"]
    dz_det["all_40_55"] = z_ho["dz_g2_det"].astype(np.float64)

    eval_slices = {
        "source_oof": (frames["source_oof"]["y_true"].to_numpy(int), frames["source_oof"]["file"].to_numpy(), np.ones(len(frames["source_oof"]), bool), "source_oof"),
        "calib": (frames["calib"]["y_true"].to_numpy(int), frames["calib"]["file"].to_numpy(), np.ones(len(frames["calib"]), bool), "calib"),
        "test": (frames["test"]["y_true"].to_numpy(int), frames["test"]["file"].to_numpy(), np.ones(len(frames["test"]), bool), "test"),
        "test_ood": (frames["test_ood"]["y_true"].to_numpy(int), frames["test_ood"]["file"].to_numpy(), np.ones(len(frames["test_ood"]), bool), "test_ood"),
        "cond1_40_55": (df_ho["y_true"].to_numpy(int), df_ho["file"].to_numpy(), (df_ho["condition"] == 1).to_numpy(), "all_40_55"),
        "cond2_40_55": (df_ho["y_true"].to_numpy(int), df_ho["file"].to_numpy(), (df_ho["condition"] == 2).to_numpy(), "all_40_55"),
        "all_40_55": (df_ho["y_true"].to_numpy(int), df_ho["file"].to_numpy(), np.ones(len(df_ho), bool), "all_40_55"),
    }

    def _fit_and_predict_cfg(c_feat: str, c_sp: str, wb_sp: str, wb_shrink: float = 1.0, soft_wave: bool = False) -> dict:
        oof_zc, oof_zm, oof_zw = np.zeros(len(src)), np.zeros(len(src)), np.zeros(len(src))
        fold_ms = {}
        for k, spd in enumerate(uniq_spds):
            held = spd_src == spd
            mk = RepairedHierSOIPPhysics(
                coarse_feature_mode=c_feat, coarse_speedproj_mode=c_sp,
                wb_speedproj_mode=wb_sp, wb_beta_shrink=wb_shrink,
            ).fit(src.loc[~held].reset_index(drop=True))
            fold_ms[k] = mk
            lk = mk.predict_logits(src.loc[held].reset_index(drop=True))
            oof_zc[held], oof_zm[held], oof_zw[held] = lk["z_coarse"], lk["z_miss"], lk["z_wb"]

        full_m = RepairedHierSOIPPhysics(
            coarse_feature_mode=c_feat, coarse_speedproj_mode=c_sp,
            wb_speedproj_mode=wb_sp, wb_beta_shrink=wb_shrink,
        ).fit(src)

        raw_l = {"source_oof": {"z_coarse": oof_zc, "z_miss": oof_zm, "z_wb": oof_zw}}
        for sp in ("calib", "test", "test_ood", "all_40_55"):
            raw_l[sp] = full_m.predict_logits(frames[sp])

        combiner = None
        if soft_wave:
            # Fit soft combiner STRICTLY on source_oof (no calib/test/holdout!)
            combiner = SoftWaveCoarseCombiner().fit(
                raw_l["source_oof"]["z_coarse"], w5_probs["source_oof"],
                np.isin(src["y_true"].to_numpy(int), (1, 2, 4)).astype(float),
            )
            for sp in raw_l:
                raw_l[sp]["z_coarse"] = combiner.combine_logits(raw_l[sp]["z_coarse"], w5_probs[sp])

        cal = fit_node_wise_calibration(
            raw_l["calib"]["z_coarse"], raw_l["calib"]["z_miss"], raw_l["calib"]["z_wb"],
            dz_det["calib"], frames["calib"]["y_true"].to_numpy(int), fit_wb_bias=False,
        )
        probs = {
            sp: apply_node_wise_calibration_and_fuse(raw_l[sp]["z_coarse"], raw_l[sp]["z_miss"], raw_l[sp]["z_wb"], dz_det[sp], cal)
            for sp in raw_l
        }
        return {"fold_ms": fold_ms, "full_m": full_m, "raw_l": raw_l, "cal": cal, "probs": probs, "combiner": combiner}

    # =========================================================================
    # TASK A: Node C Candidates (WB locked at Phase 3 linear g005 to isolate Node C)
    # =========================================================================
    print("[phase4] Running Task A: Node C Repair (A0-A4)...", flush=True)
    task_a_cfgs = {
        "A0_All60": dict(c_feat="all60", c_sp="none", soft_wave=False),
        "A1_Order48": dict(c_feat="order48", c_sp="none", soft_wave=False),
        "A2_Dimless54": dict(c_feat="dimless54", c_sp="none", soft_wave=False),
        "A2b_Dimless58": dict(c_feat="dimless58", c_sp="none", soft_wave=False),
        "A3_Order48_Tanh": dict(c_feat="order48", c_sp="tanh", soft_wave=False),
        "A3_Dimless54_Tanh": dict(c_feat="dimless54", c_sp="tanh", soft_wave=False),
        "A4_WaveSoft_Order48": dict(c_feat="order48", c_sp="none", soft_wave=True),
        "A4_WaveSoft_Dimless54": dict(c_feat="dimless54", c_sp="none", soft_wave=True),
    }
    task_a_rows = []
    task_a_confs = {}
    a0_fit = _fit_and_predict_cfg("all60", "none", "linear", soft_wave=False)
    a_fits = {"A0_All60": a0_fit}

    for aname, acfg in task_a_cfgs.items():
        fit_obj = a0_fit if aname == "A0_All60" else _fit_and_predict_cfg(acfg["c_feat"], acfg["c_sp"], "linear", soft_wave=acfg["soft_wave"])
        a_fits[aname] = fit_obj
        for sl_name, (y_sl, f_sl, mask, sp_key) in eval_slices.items():
            zc_sl = (fit_obj["raw_l"][sp_key]["z_coarse"] / fit_obj["cal"]["T_coarse"])[mask]
            p5_sl = fit_obj["probs"][sp_key][mask]
            ref_sl = a0_fit["probs"][sp_key][mask]
            row = _eval_coarse_and_5cls(sl_name, aname, y_sl[mask], f_sl[mask], zc_sl, p5_sl, ref_5cls=ref_sl)
            if fit_obj["combiner"] is not None:
                row["soft_w_phys"] = round(fit_obj["combiner"].w_phys, 4)
            else:
                row["soft_w_phys"] = 1.0
            task_a_rows.append(row)
            if sl_name in ("test", "test_ood", "all_40_55"):
                task_a_confs[f"{aname}|{sl_name}"] = confusion_matrix(y_sl[mask], p5_sl.argmax(1), labels=[0, 1, 2, 3, 4]).tolist()

    df_a = pd.DataFrame(task_a_rows)
    df_a.to_csv(out_dir / "task_a_node_c.csv", index=False)
    (out_dir / "task_a_node_c_confusions.json").write_text(json.dumps(task_a_confs, indent=2), encoding="utf-8")

    # Select Task A winner STRICTLY on source_oof (pure physics vs soft-assisted noted separately)
    src_a = df_a[df_a["split"] == "source_oof"].sort_values(["coarse_nll", "macro_f1"], ascending=[True, False])
    a_phys_only = src_a[~src_a["model"].str.startswith("A4_")].iloc[0]["model"]
    a_overall_src = src_a.iloc[0]["model"]
    print(f"[phase4] Task A source_oof winner: pure-physics={a_phys_only}, overall={a_overall_src}", flush=True)

    # =========================================================================
    # TASK B: Bounded SpeedProj Candidates (Node C kept at A0 initially to isolate WB, plus Dev Extrap LOSO)
    # =========================================================================
    print("[phase4] Running Task B: Bounded SpeedProj (B0-B4) & Dev Extrap LOSO...", flush=True)
    task_b_cfgs = {
        "B0_NoSpeedProj": dict(wb_sp="none", wb_shrink=1.0),
        "B1_Linear_g005": dict(wb_sp="linear", wb_shrink=1.0),
        "B2_Clipped_d75": dict(wb_sp="clipped", wb_shrink=1.0),
        "B3_Tanh_d75": dict(wb_sp="tanh", wb_shrink=1.0),
        "B4_TanhShrink_k05": dict(wb_sp="tanh", wb_shrink=0.5),
    }

    # Extrapolative LOSO strictly within Condition-1 source: 20/25/30->35 & 25/30/35->20 (WB node focus + full 5cls)
    loso_b_rows = []
    for bname, bcfg in task_b_cfgs.items():
        for held_spd, tag in ((35.0, "Extrap_Up_20_30_to_35Hz"), (20.0, "Extrap_Down_25_35_to_20Hz")):
            held = spd_src == held_spd
            m_b = RepairedHierSOIPPhysics(coarse_feature_mode="all60", wb_speedproj_mode=bcfg["wb_sp"], wb_beta_shrink=bcfg["wb_shrink"]).fit(src.loc[~held].reset_index(drop=True))
            df_h = src.loc[held].reset_index(drop=True)
            l_h = m_b.predict_logits(df_h)
            p5_h = fuse_from_node_logits(l_h["z_coarse"], l_h["z_miss"], l_h["z_wb"], dz_det["source_oof"][held])
            yh = df_h["y_true"].to_numpy(int)
            m14 = np.isin(yh, (1, 4))
            y_wb = (yh[m14] == 4).astype(int)
            z_wb = l_h["z_wb"][m14]
            loso_b_rows.append({
                "model": bname, "extrap_fold": tag, "n_win_wb": int(m14.sum()),
                "wb_auc": round(float(roc_auc_score(y_wb, expit(z_wb))), 5),
                "wb_nll": round(float(log_loss(y_wb, np.clip(expit(z_wb), 1e-12, 1 - 1e-12))), 5),
                "wb_broken_r": round(float((z_wb[y_wb == 0] < 0).mean()), 4),
                "wb_wear_r": round(float((z_wb[y_wb == 1] >= 0).mean()), 4),
                "wb_mean_z_wear": round(float(z_wb[y_wb == 1].mean()), 4),
                "wb_mean_z_broken": round(float(z_wb[y_wb == 0].mean()), 4),
                "full_acc": round(float((p5_h.argmax(1) == yh).mean()), 4),
            })
    pd.DataFrame(loso_b_rows).to_csv(out_dir / "task_b_loso_extrap.csv", index=False)

    # Full Task B comparison across splits + 40-55 Hz speeds
    task_b_rows = []
    b_fits = {}
    b1_ref = a0_fit
    b_slices = {**eval_slices}
    for spd_val in (40, 45, 50, 55):
        b_slices[f"all40_55_{spd_val}Hz"] = (df_ho["y_true"].to_numpy(int), df_ho["file"].to_numpy(), (df_ho["speed"] == spd_val).to_numpy(), "all_40_55")

    for bname, bcfg in task_b_cfgs.items():
        fit_b = b1_ref if bname == "B1_Linear_g005" else _fit_and_predict_cfg("all60", "none", bcfg["wb_sp"], wb_shrink=bcfg["wb_shrink"])
        b_fits[bname] = fit_b
        for sl_name, (y_sl, f_sl, mask, sp_key) in b_slices.items():
            p5_sl = fit_b["probs"][sp_key][mask]
            ym = y_sl[mask]
            m14 = np.isin(ym, (1, 4))
            zw_sl = (fit_b["raw_l"][sp_key]["z_wb"] / fit_b["cal"]["T_wb"])[mask][m14]
            y_wb = (ym[m14] == 4).astype(int)
            row = _eval_coarse_and_5cls(sl_name, bname, ym, f_sl[mask], (fit_b["raw_l"][sp_key]["z_coarse"] / fit_b["cal"]["T_coarse"])[mask], p5_sl, ref_5cls=b1_ref["probs"][sp_key][mask])
            row["wb_auc"] = round(float(roc_auc_score(y_wb, expit(zw_sl))), 5)
            row["wb_nll"] = round(float(log_loss(y_wb, np.clip(expit(zw_sl), 1e-12, 1 - 1e-12))), 5)
            row["wb_z_wear_mean"] = round(float(zw_sl[y_wb == 1].mean()), 4)
            row["wb_z_broken_mean"] = round(float(zw_sl[y_wb == 0].mean()), 4)
            task_b_rows.append(row)
    df_b = pd.DataFrame(task_b_rows)
    df_b.to_csv(out_dir / "task_b_speedproj.csv", index=False)

    # Select Task B winner strictly via dev extrapolative LOSO WB NLL + source_oof WB NLL
    b_loso_df = pd.DataFrame(loso_b_rows)
    b_loso_mean = b_loso_df.groupby("model")[["wb_nll", "wb_auc", "full_acc"]].mean().sort_values("wb_nll")
    b_winner = str(b_loso_mean.index[0])
    print(f"[phase4] Task B dev-extrap-LOSO winner: {b_winner}", flush=True)

    # Free Task A & Task B model caches before R0-R4
    del a0_fit, a_fits, df_a, b_fits, df_b
    gc.collect()

    # =========================================================================
    # CONTROLLED SEQUENCE R0 -> R4 (Refitted Covariances, Scalers, MAP Calib, 5 seeds M=128)
    # =========================================================================
    print("[phase4] Running Controlled Sequence R0-R4 (5 seeds, M=128)...", flush=True)
    ac_win_cfg = task_a_cfgs[a_phys_only]  # Use simplest pure-physics Node C winner cleanly (`A2_Dimless54` / `A1_Order48`), and also evaluate SoftWave if different
    b_win_cfg = task_b_cfgs[b_winner]

    r_configs = {
        "R0_Phase3_V4": dict(c_feat="all60", c_sp="none", wb_sp="linear", wb_shrink=1.0, soft_wave=False, use_phys_unc=True, use_mc=True),
        "R1_NodeC_Repair_Only": dict(c_feat=ac_win_cfg["c_feat"], c_sp=ac_win_cfg["c_sp"], wb_sp="linear", wb_shrink=1.0, soft_wave=False, use_phys_unc=True, use_mc=True),
        "R2_SpeedProj_Repair_Only": dict(c_feat="all60", c_sp="none", wb_sp=b_win_cfg["wb_sp"], wb_shrink=b_win_cfg["wb_shrink"], soft_wave=False, use_phys_unc=True, use_mc=True),
        "R3_Combined_Det": dict(c_feat=ac_win_cfg["c_feat"], c_sp=ac_win_cfg["c_sp"], wb_sp=b_win_cfg["wb_sp"], wb_shrink=b_win_cfg["wb_shrink"], soft_wave=False, use_phys_unc=False, use_mc=False),
        "R4_PhysUnc_Only": dict(c_feat=ac_win_cfg["c_feat"], c_sp=ac_win_cfg["c_sp"], wb_sp=b_win_cfg["wb_sp"], wb_shrink=b_win_cfg["wb_shrink"], soft_wave=False, use_phys_unc=True, use_mc=False),
        "R4_WaveMC_Only": dict(c_feat=ac_win_cfg["c_feat"], c_sp=ac_win_cfg["c_sp"], wb_sp=b_win_cfg["wb_sp"], wb_shrink=b_win_cfg["wb_shrink"], soft_wave=False, use_phys_unc=False, use_mc=True),
        "R4_Combined_Joint_Unc": dict(c_feat=ac_win_cfg["c_feat"], c_sp=ac_win_cfg["c_sp"], wb_sp=b_win_cfg["wb_sp"], wb_shrink=b_win_cfg["wb_shrink"], soft_wave=False, use_phys_unc=True, use_mc=True),
    }
    # If A4_WaveSoft_* beat pure physics cleanly on source_oof, include R4_SoftWave_Joint_Unc as explicit comparison too!
    if a_overall_src != a_phys_only:
        sw_cfg = task_a_cfgs[a_overall_src]
        r_configs["R4_SoftWave_Joint_Unc"] = dict(
            c_feat=sw_cfg["c_feat"], c_sp=sw_cfg["c_sp"], wb_sp=b_win_cfg["wb_sp"], wb_shrink=b_win_cfg["wb_shrink"], soft_wave=True, use_phys_unc=True, use_mc=True
        )

    m_draws = 128
    alpha_0 = 10.0

    # Pre-cache locked MC Dropout draws across 5 seeds for all 5 splits (20-35 + 40-55)
    mc_cache = {}
    for seed in range(5):
        mc_cache[seed] = {}
        for sp_k in ("source_oof", "calib", "test", "test_ood", "all_40_55"):
            fr = frames[sp_k]
            f_arr = fr["file"].to_numpy()
            dz_all = np.zeros((m_draws, len(fr)), dtype=np.float64)
            sig_all = np.zeros(len(fr), dtype=np.float64)
            if sp_k == "source_oof":
                for k, spd in enumerate(uniq_spds):
                    held_spd = spd_src == spd
                    for fi, fn in enumerate(pd.unique(f_arr[held_spd])):
                        mf = f_arr == fn
                        rw = predict_w2_det_and_locked_mc(fold_heads[k], pooled[sp_k][mf], dev, m_samples=m_draws, seed=seed * 1000 + k * 50 + fi, lock_mask_across_windows=True)
                        dz_all[:, mf] = rw["dz_samples"]
                        sig_all[mf] = rw["sigma_z_g2"]
            else:
                for fi, fn in enumerate(pd.unique(f_arr)):
                    mf = f_arr == fn
                    rw = predict_w2_det_and_locked_mc(full_head, pooled[sp_k][mf], dev, m_samples=m_draws, seed=seed * 1000 + 300 + fi, lock_mask_across_windows=True)
                    dz_all[:, mf] = rw["dz_samples"]
                    sig_all[mf] = rw["sigma_z_g2"]
            mc_cache[seed][sp_k] = {"dz_m": dz_all.astype(np.float32), "sig_g2": sig_all}

    def _summarize_chunked(
        zc_m: np.ndarray,
        zm_m: np.ndarray,
        zw_m: np.ndarray,
        zg2_m: np.ndarray,
        mu_c: np.ndarray,
        sig_c: np.ndarray,
        mu_m: np.ndarray,
        sig_m: np.ndarray,
        mu_w: np.ndarray,
        sig_w: np.ndarray,
        mu_g2: np.ndarray,
        sig_g2: np.ndarray,
        cal_r: dict,
        chunk_size: int = 40000,
    ) -> dict[str, np.ndarray]:
        n = zc_m.shape[1]
        if n <= chunk_size:
            res = propagate_and_summarize(zc_m, zm_m, zw_m, zg2_m.astype(np.float64), mu_c, sig_c, mu_m, sig_m, mu_w, sig_w, mu_g2, sig_g2, cal_r)
            return {k: res[k] for k in ("p_mean", "pred", "h_pred", "u_epi", "snr_z")}
        p_mean_l, pred_l, h_l, u_l, snr_l = [], [], [], [], []
        for i0 in range(0, n, chunk_size):
            i1 = min(i0 + chunk_size, n)
            res = propagate_and_summarize(
                zc_m[:, i0:i1], zm_m[:, i0:i1], zw_m[:, i0:i1], zg2_m[:, i0:i1].astype(np.float64),
                mu_c[i0:i1], sig_c[i0:i1], mu_m[i0:i1], sig_m[i0:i1], mu_w[i0:i1], sig_w[i0:i1], mu_g2[i0:i1], sig_g2[i0:i1], cal_r,
            )
            p_mean_l.append(res["p_mean"])
            pred_l.append(res["pred"])
            h_l.append(res["h_pred"])
            u_l.append(res["u_epi"])
            snr_l.append(res["snr_z"])
        return {
            "p_mean": np.concatenate(p_mean_l, axis=0),
            "pred": np.concatenate(pred_l, axis=0),
            "h_pred": np.concatenate(h_l, axis=0),
            "u_epi": np.concatenate(u_l, axis=0),
            "snr_z": np.concatenate(snr_l, axis=0),
        }

    r_raw_rows = []
    r_speed_rows = []
    r_confs = {}
    r0_preds_by_slice = {}
    r_cov_diagnostics = {}
    r_rel_rows = []
    r4_meta_seed0 = {}
    r0_meta_seed0 = {}

    for rname, rcfg in r_configs.items():
        # Fit fold & full models + refit NodeCovarianceBundle cleanly for this exact configuration
        fold_ms, fold_covs, xb_oof = {}, {}, {}
        for k, spd in enumerate(uniq_spds):
            held = spd_src == spd
            df_tr = src.loc[~held].reset_index(drop=True)
            df_te = src.loc[held].reset_index(drop=True)
            mk = RepairedHierSOIPPhysics(
                coarse_feature_mode=rcfg["c_feat"], coarse_speedproj_mode=rcfg["c_sp"],
                wb_speedproj_mode=rcfg["wb_sp"], wb_beta_shrink=rcfg["wb_shrink"],
            ).fit(df_tr)
            fold_ms[k] = mk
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

        full_m = RepairedHierSOIPPhysics(
            coarse_feature_mode=rcfg["c_feat"], coarse_speedproj_mode=rcfg["c_sp"],
            wb_speedproj_mode=rcfg["wb_sp"], wb_beta_shrink=rcfg["wb_shrink"],
        ).fit(src)
        full_cov = {
            "c": NodeCovarianceBundle(full_m.coarse, alpha_0=alpha_0),
            "m": NodeCovarianceBundle(full_m.missing, alpha_0=alpha_0),
            "w": NodeCovarianceBundle(full_m.wb, alpha_0=alpha_0),
        }
        r_cov_diagnostics[rname] = {k: full_cov[k].diagnostics("hybrid_cr1_fp_null") for k in ("c", "m", "w")}
        xb_targ = {
            sp_k: {
                "c": full_m.coarse.design_matrix(frames[sp_k]),
                "m": full_m.missing.design_matrix(frames[sp_k]),
                "w": full_m.wb.design_matrix(frames[sp_k]),
            }
            for sp_k in ("calib", "test", "test_ood", "all_40_55")
        }

        combiner = None
        if rcfg["soft_wave"]:
            zc_oof_map = np.zeros(len(src))
            for k, spd in enumerate(uniq_spds):
                held = spd_src == spd
                zc_oof_map[held] = xb_oof[k]["c"] @ fold_ms[k].coarse.theta_map
            combiner = SoftWaveCoarseCombiner().fit(zc_oof_map, w5_probs["source_oof"], np.isin(src["y_true"].to_numpy(int), (1, 2, 4)).astype(float))

        # Fit MAP node_wise_no_bias strictly on deterministic `calib` MAP logits
        zc_cal_map = xb_targ["calib"]["c"] @ full_m.coarse.theta_map
        if combiner is not None:
            zc_cal_map = combiner.combine_logits(zc_cal_map, w5_probs["calib"])
        cal_r = fit_node_wise_calibration(
            zc_cal_map, xb_targ["calib"]["m"] @ full_m.missing.theta_map,
            xb_targ["calib"]["w"] @ full_m.wb.theta_map, dz_det["calib"],
            frames["calib"]["y_true"].to_numpy(int), fit_wb_bias=False,
        )

        n_seeds = 1 if (not rcfg["use_phys_unc"] and not rcfg["use_mc"]) else 5
        cov_t = "hybrid_cr1_fp_null" if rcfg["use_phys_unc"] else "MAP_det"
        for seed in range(n_seeds):
            sp_results = {}
            for sp_k in ("source_oof", "calib", "test", "test_ood", "all_40_55"):
                n_sp = len(frames[sp_k])
                if sp_k == "source_oof":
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
                    mu_c, sig_c, zc_m = sample_antithetic_node_logits(full_cov["c"], xb_targ[sp_k]["c"], cov_t, m_draws, seed=seed * 100 + 50)
                    mu_m, sig_m, zm_m = sample_antithetic_node_logits(full_cov["m"], xb_targ[sp_k]["m"], cov_t, m_draws, seed=seed * 100 + 60)
                    mu_w, sig_w, zw_m = sample_antithetic_node_logits(full_cov["w"], xb_targ[sp_k]["w"], cov_t, m_draws, seed=seed * 100 + 70)

                if combiner is not None:
                    z_w_sp = SoftWaveCoarseCombiner.w5_coarse_logit(w5_probs[sp_k])
                    zc_m = combiner.w_phys * (zc_m / combiner.temp_phys) + (1.0 - combiner.w_phys) * (z_w_sp[None, :] / combiner.temp_wave)
                    mu_c = combiner.w_phys * (mu_c / combiner.temp_phys) + (1.0 - combiner.w_phys) * (z_w_sp / combiner.temp_wave)
                    sig_c = (combiner.w_phys / combiner.temp_phys) * sig_c

                mu_g2 = dz_det[sp_k]
                if rcfg["use_mc"]:
                    zg2_m = mc_cache[seed][sp_k]["dz_m"]
                    sig_g2 = mc_cache[seed][sp_k]["sig_g2"]
                else:
                    zg2_m = np.repeat(mu_g2[None, :], m_draws, axis=0)
                    sig_g2 = np.zeros(n_sp, dtype=np.float64)

                sum_res = _summarize_chunked(zc_m, zm_m, zw_m, zg2_m, mu_c, sig_c, mu_m, sig_m, mu_w, sig_w, mu_g2, sig_g2, cal_r)
                assert np.max(np.abs(sum_res["p_mean"].sum(axis=1) - 1.0)) < 1e-11
                sp_results[sp_k] = sum_res
                del zc_m, zm_m, zw_m, zg2_m

            if seed == 0 and rname in ("R0_Phase3_V4", "R4_Combined_Joint_Unc"):
                pack0 = {"full_m": full_m, "full_cov": full_cov, "fold_ms": fold_ms, "fold_covs": fold_covs, "cal": cal_r, "rcfg": rcfg}
                if rname == "R0_Phase3_V4":
                    r0_meta_seed0 = pack0
                else:
                    r4_meta_seed0 = pack0

            for sl_name, (y_sl, f_sl, mask, sp_key) in eval_slices.items():
                sr = sp_results[sp_key]
                if rname == "R0_Phase3_V4" and seed == 0:
                    r0_preds_by_slice[sl_name] = sr["pred"][mask]
                r_raw_rows.append(_eval_full_suite(
                    rname, seed, sl_name, y_sl[mask], f_sl[mask], sr["p_mean"][mask],
                    sr["h_pred"][mask], sr["u_epi"][mask], sr["snr_z"][mask], ref_pred=r0_preds_by_slice.get(sl_name),
                ))
                if seed == 0 and sl_name in ("test", "test_ood", "all_40_55"):
                    r_confs[f"{rname}|{sl_name}"] = confusion_matrix(y_sl[mask], sr["pred"][mask], labels=[0, 1, 2, 3, 4]).tolist()
                if seed == 0 and rname in ("R0_Phase3_V4", "R4_Combined_Joint_Unc") and sl_name in ("test", "test_ood", "all_40_55"):
                    for rb in reliability_bins_table(sr["p_mean"][mask], y_sl[mask]):
                        r_rel_rows.append({"model": rname, "split": sl_name, **rb})

            if seed == 0:
                sr_ho = sp_results["all_40_55"]
                for cond_v in (1, 2):
                    for spd_v in (40, 45, 50, 55):
                        mk = ((df_ho["condition"] == cond_v) & (df_ho["speed"] == spd_v)).to_numpy()
                        r_speed_rows.append(_eval_full_suite(
                            rname, 0, f"cond{cond_v}_{spd_v}Hz", df_ho["y_true"].to_numpy(int)[mk],
                            df_ho["file"].to_numpy()[mk], sr_ho["p_mean"][mk], sr_ho["h_pred"][mk],
                            sr_ho["u_epi"][mk], sr_ho["snr_z"][mk],
                        ))
            del sp_results
            gc.collect()

    df_r_raw = pd.DataFrame(r_raw_rows)
    df_r_raw.to_csv(out_dir / "r0_to_r5_results_raw.csv", index=False)
    skip_r = {"model", "seed", "split", "n_windows", "n_files", "acc_ci95", "delta_vs_ref_ci95", "file_prob_correct"}
    num_r = [c for c in df_r_raw.columns if c not in skip_r]
    agg_r = []
    for (mn, sp), g in df_r_raw.groupby(["model", "split"], sort=False):
        row = {
            "model": mn, "split": sp, "n_seeds": len(g),
            "n_windows": int(g["n_windows"].iloc[0]), "n_files": int(g["n_files"].iloc[0]),
            "file_prob_correct": g["file_prob_correct"].iloc[0],
            "acc_ci95_s0": g["acc_ci95"].iloc[0], "delta_vs_R0_ci95_s0": g["delta_vs_ref_ci95"].iloc[0],
        }
        for c in num_r:
            vals = pd.to_numeric(g[c], errors="coerce").to_numpy(dtype=np.float64)
            row[f"{c}_mean"] = np.nan if np.isnan(vals).all() else round(float(np.nanmean(vals)), 5)
            row[f"{c}_std"] = np.nan if np.isnan(vals).all() else round(float(np.nanstd(vals)), 5)
        agg_r.append(row)
    pd.DataFrame(agg_r).to_csv(out_dir / "r0_to_r5_results.csv", index=False)
    pd.DataFrame(r_speed_rows).to_csv(out_dir / "r0_to_r5_per_speed.csv", index=False)
    pd.DataFrame(r_rel_rows).to_csv(out_dir / "r4_reliability_bins.csv", index=False)
    (out_dir / "r0_to_r5_confusions.json").write_text(json.dumps(r_confs, indent=2), encoding="utf-8")
    (out_dir / "r4_covariance_diagnostics.json").write_text(json.dumps(r_cov_diagnostics, indent=2), encoding="utf-8")

    # =========================================================================
    # TASK C & R5: Repaired 16-Rev Reassessment + Guardrail Policy (All 80 Files)
    # =========================================================================
    print("[phase4] Running Task C: Repaired 16-rev Reassessment & Guardrail Policy across 80 files...", flush=True)
    df16_local = extract_or_load_local_16rev_cache(segments=24)
    df16_ho_meta = pd.read_csv(P4_DIR / "cache/holdout_40_55_phys16_meta.csv")
    df16_ho = pd.concat([df16_ho_meta, pd.DataFrame(z_ho["phys16"].astype(np.float64), columns=list(PCOLS))], axis=1)
    df16_all = pd.concat([df16_local, df16_ho], ignore_index=True)

    # Fit Phase 3 (A0+B1) 16-rev AND Phase 4 Repaired (ac_win+b_win) 16-rev strictly on Cond-1 20-35 Hz!
    src16 = df16_local[df16_local["split"] == "source_oof"].reset_index(drop=True)
    spd16 = src16["speed"].to_numpy(dtype=float)

    def _fit_16rev_suite(c_feat: str, c_sp: str, wb_sp: str, wb_sh: float, cal_g2_t: float) -> dict:
        fold16_m, fold16_cov = {}, {}
        for k, spd in enumerate(uniq_spds):
            held = spd16 == spd
            mk = RepairedHierSOIPPhysics(coarse_feature_mode=c_feat, coarse_speedproj_mode=c_sp, wb_speedproj_mode=wb_sp, wb_beta_shrink=wb_sh, scale_inv_wb=False).fit(src16.loc[~held].reset_index(drop=True))
            fold16_m[k] = mk
            fold16_cov[k] = {n: NodeCovarianceBundle(nd, alpha_0=alpha_0) for n, nd in (("c", mk.coarse), ("m", mk.missing), ("w", mk.wb))}
        full16_m = RepairedHierSOIPPhysics(coarse_feature_mode=c_feat, coarse_speedproj_mode=c_sp, wb_speedproj_mode=wb_sp, wb_beta_shrink=wb_sh, scale_inv_wb=False).fit(src16)
        full16_cov = {n: NodeCovarianceBundle(nd, alpha_0=alpha_0) for n, nd in (("c", full16_m.coarse), ("m", full16_m.missing), ("w", full16_m.wb))}
        df16_cal = df16_local[df16_local["split"] == "calib"].reset_index(drop=True)
        cal8_f = frames["calib"]["file"].to_numpy()
        g2_map = {fn: float(dz_det["calib"][cal8_f == fn].mean()) for fn in pd.unique(cal8_f)}
        zg2_c16 = np.array([g2_map[fn] for fn in df16_cal["file"]], dtype=np.float64)
        cal16 = fit_node_wise_calibration(
            full16_m.coarse.predict_logits(df16_cal), full16_m.missing.predict_logits(df16_cal),
            full16_m.wb.predict_logits(df16_cal), zg2_c16, df16_cal["y_true"].to_numpy(int), fit_wb_bias=False,
        )
        return {"fold_m": fold16_m, "fold_cov": fold16_cov, "full_m": full16_m, "full_cov": full16_cov, "cal16": cal16, "cal_g2_t": cal_g2_t}

    suite16_p3 = _fit_16rev_suite("all60", "none", "linear", 1.0, r0_meta_seed0["cal"]["T_g2"])
    suite16_p4 = _fit_16rev_suite(ac_win_cfg["c_feat"], ac_win_cfg["c_sp"], b_win_cfg["wb_sp"], b_win_cfg["wb_shrink"], r4_meta_seed0["cal"]["T_g2"])

    # Shift detectors strictly for informational telemetry
    det_phys = SourceManifoldShiftDetector().fit(np.log1p(src[list(PCOLS)].to_numpy(dtype=np.float64)), src["y_true"].to_numpy(int))
    det_wave = SourceManifoldShiftDetector().fit(pooled["source_oof"], src["y_true"].to_numpy(int))

    def _build_record_blobs(model_meta: dict, s16: dict) -> dict[tuple[str, str], dict]:
        blobs = {}
        full_m_b = model_meta["full_m"]
        full_cov_b = model_meta["full_cov"]
        fold_ms_b = model_meta["fold_ms"]
        fold_covs_b = model_meta["fold_covs"]
        cal8 = model_meta["cal"]
        for sp_k in ("source_oof", "calib", "test", "test_ood", "all_40_55"):
            fr = frames[sp_k]
            n_sp = len(fr)
            f_arr = fr["file"].to_numpy()
            if sp_k == "source_oof":
                zc_m = np.zeros((m_draws, n_sp)); zm_m = np.zeros((m_draws, n_sp)); zw_m = np.zeros((m_draws, n_sp))
                mu_c = np.zeros(n_sp); sig_c = np.zeros(n_sp)
                mu_m = np.zeros(n_sp); sig_m = np.zeros(n_sp)
                mu_w = np.zeros(n_sp); sig_w = np.zeros(n_sp)
                for k, spd in enumerate(uniq_spds):
                    held = spd_src == spd
                    df_k = src.loc[held].reset_index(drop=True)
                    mc_, sc_, zc_k = sample_antithetic_node_logits(fold_covs_b[k]["c"], fold_ms_b[k].coarse.design_matrix(df_k), "hybrid_cr1_fp_null", m_draws, seed=k)
                    mm_, sm_, zm_k = sample_antithetic_node_logits(fold_covs_b[k]["m"], fold_ms_b[k].missing.design_matrix(df_k), "hybrid_cr1_fp_null", m_draws, seed=k + 10)
                    mw_, sw_, zw_k = sample_antithetic_node_logits(fold_covs_b[k]["w"], fold_ms_b[k].wb.design_matrix(df_k), "hybrid_cr1_fp_null", m_draws, seed=k + 20)
                    mu_c[held], sig_c[held], zc_m[:, held] = mc_, sc_, zc_k
                    mu_m[held], sig_m[held], zm_m[:, held] = mm_, sm_, zm_k
                    mu_w[held], sig_w[held], zw_m[:, held] = mw_, sw_, zw_k
            else:
                mu_c, sig_c, zc_m = sample_antithetic_node_logits(full_cov_b["c"], full_m_b.coarse.design_matrix(fr), "hybrid_cr1_fp_null", m_draws, seed=50)
                mu_m, sig_m, zm_m = sample_antithetic_node_logits(full_cov_b["m"], full_m_b.missing.design_matrix(fr), "hybrid_cr1_fp_null", m_draws, seed=60)
                mu_w, sig_w, zw_m = sample_antithetic_node_logits(full_cov_b["w"], full_m_b.wb.design_matrix(fr), "hybrid_cr1_fp_null", m_draws, seed=70)

            zg2_m_all = mc_cache[0][sp_k]["dz_m"].astype(np.float64)
            sig_g2_all = mc_cache[0][sp_k]["sig_g2"]
            mu_g2_all = dz_det[sp_k]
            d_phys, _ = det_phys.score(np.log1p(fr[list(PCOLS)].to_numpy(dtype=np.float64)))
            d_wave, _ = det_wave.score(pooled[sp_k])
            for fi, fn in enumerate(pd.unique(f_arr)):
                mf = f_arr == fn
                yt = int(fr.loc[mf, "y_true"].iloc[0])
                spd = float(fr.loc[mf, "speed"].iloc[0])
                cond = int(fr.loc[mf, "condition"].iloc[0]) if "condition" in fr.columns else (1 if sp_k == "source_oof" else 2)
                zc_f, zm_f, zw_f, zg2_f = zc_m[:, mf], zm_m[:, mf], zw_m[:, mf], zg2_m_all[:, mf]
                res_f = propagate_and_summarize(zc_f, zm_f, zw_f, zg2_f, mu_c[mf], sig_c[mf], mu_m[mf], sig_m[mf], mu_w[mf], sig_w[mf], mu_g2_all[mf], sig_g2_all[mf], cal8)
                res7 = aggregate_recording_7methods(res_f["p_m"], zc_f, zm_f, zw_f, zg2_f, cal=cal8)
                tr = res7["tail_risk_aware"]
                p_w5_f = w5_probs[sp_k][mf]
                d_js_m = float(js_divergence(res_f["p_mean"], p_w5_f).mean())
                dg1_m = float(np.abs(res_f["p_mean"][:, [1, 2, 4]].sum(1) - p_w5_f[:, [1, 2, 4]].sum(1)).mean())

                # 16-rev reassessment execution
                df16_f = df16_all[(df16_all["file"] == fn) & (df16_all["split"].isin([sp_k, "holdout_40_55"]))].reset_index(drop=True)
                if sp_k == "source_oof":
                    kf = uniq_spds.index(spd)
                    m16, cov16 = s16["fold_m"][kf], s16["fold_cov"][kf]
                else:
                    m16, cov16 = s16["full_m"], s16["full_cov"]
                _, _, zc16 = sample_antithetic_node_logits(cov16["c"], m16.coarse.design_matrix(df16_f), "hybrid_cr1_fp_null", m_draws, seed=900 + fi)
                _, _, zm16 = sample_antithetic_node_logits(cov16["m"], m16.missing.design_matrix(df16_f), "hybrid_cr1_fp_null", m_draws, seed=910 + fi)
                _, _, zw16 = sample_antithetic_node_logits(cov16["w"], m16.wb.design_matrix(df16_f), "hybrid_cr1_fp_null", m_draws, seed=920 + fi)

                c16 = s16["cal16"]
                zc_c = 0.5 * (zc_f.mean(1) / cal8["T_coarse"] + zc16.mean(1) / c16["T_coarse"])
                zm_c = 0.5 * (zm_f.mean(1) / cal8["T_miss"] + zm16.mean(1) / c16["T_miss"])
                zw_c = 0.5 * (zw_f.mean(1) / cal8["T_wb"] + zw16.mean(1) / c16["T_wb"])
                zg2_c = zg2_f.mean(1) / cal8["T_g2"]
                pc_draws = fuse_from_node_logits(zc_c, zm_c, zw_c, zg2_c)
                pc_mean = pc_draws.mean(0); pc_mean /= pc_mean.sum()
                hc_t = float(-(pc_mean * np.log(np.clip(pc_mean, 1e-12, 1.0))).sum())
                hc_c = float(-(pc_draws * np.log(np.clip(pc_draws, 1e-12, 1.0))).sum(1).mean())

                split_grp = sp_k if sp_k != "all_40_55" else f"cond{cond}_40_55"
                blobs[(split_grp, fn)] = {
                    "split_grp": split_grp, "file": fn, "y_true": yt, "speed": spd, "condition": cond,
                    "init_stats": {
                        "P_r_mean": tr["P_r"], "P_r_draws": tr["P_r_draws"], "H_r": tr["H_r"], "U_epi_r": tr["U_epi_r"],
                        "snr_q10": float(np.quantile(res_f["snr_z"], 0.10)),
                        "d_js_mean": d_js_m, "delta_g1_mean": dg1_m,
                        "P_w5_r_mean": p_w5_f.mean(axis=0),
                        "d_phys_q90": float(np.quantile(d_phys[mf], 0.90)),
                        "d_wave_q90": float(np.quantile(d_wave[mf], 0.90)),
                    },
                    "reass_stats": {"P_r_mean": pc_mean, "P_r_draws": pc_draws, "H_r": hc_t, "U_epi_r": float(max(0.0, hc_t - hc_c))},
                    "icc8_stats": res7["icc_logodds_pool"],
                }
            del zc_m, zm_m, zw_m, zg2_m_all
            gc.collect()
        return blobs

    blobs_r0 = _build_record_blobs(r0_meta_seed0, suite16_p3)
    blobs_r4 = _build_record_blobs(r4_meta_seed0, suite16_p4)

    # Policy v1 vs Policy v2 (thresholds strictly calibrated on source_oof quantiles)
    pol_v1_cfg = default_policy_config(tau_js=0.20, tau_dg1=0.2632, tau_snr_q10=1.50, tau_hr_accept=0.45)
    pol_v2_cfg = default_policy_v2_config(tau_js_init=0.20, tau_dg1_init=0.25, tau_snr_q10=1.50, tau_hr_accept=0.45, tau_hr_post_accept=0.55, tau_dg1_guard=0.35, tau_js_post_guard=0.35)

    policy_modes = (
        ("P0_Phase3_R0_PolicyV1", blobs_r0, evaluate_policy_for_record, pol_v1_cfg),
        ("P1_Phase3_R0_GuardrailV2", blobs_r0, evaluate_policy_v2_for_record, pol_v2_cfg),
        ("P2_Repaired_R4_PolicyV1", blobs_r4, evaluate_policy_for_record, pol_v1_cfg),
        ("P3_Repaired_R4_GuardrailV2_R5", blobs_r4, evaluate_policy_v2_for_record, pol_v2_cfg),
    )

    pol_rows = []
    r5_decisions = []
    agg_groups = {
        "dev_20_35_all40": {"source_oof", "calib", "test", "test_ood"},
        "test_plus_ood": {"test", "test_ood"},
        "cond1_40_55": {"cond1_40_55"},
        "cond2_40_55": {"cond2_40_55"},
        "all_40_55": {"cond1_40_55", "cond2_40_55"},
    }

    for pm_name, bl_map, pol_fn, p_cfg in policy_modes:
        dec_list = []
        for (sg, fn), b in bl_map.items():
            dec = pol_fn(fn, pm_name, b["init_stats"], p_cfg, reassess_fn=lambda r=b["reass_stats"]: r)
            yt = b["y_true"]
            p0 = NAMES.index(dec["initial_prediction"])
            pf = NAMES.index(dec["final_prediction"])
            dec_full = {
                "split_grp": sg, "condition": b["condition"], "speed": b["speed"], "true_class": NAMES[yt],
                "init_correct": int(p0 == yt), "final_correct": int(pf == yt), **dec,
            }
            dec_list.append(dec_full)
            if pm_name == "P3_Repaired_R4_GuardrailV2_R5":
                r5_decisions.append(dec_full)

        for grp_name, sg_set in agg_groups.items():
            sub = [x for x in dec_list if x["split_grp"] in sg_set]
            nf = len(sub)
            n_acc = sum(1 for x in sub if x["final_action"] == "ACCEPT")
            n_false_acc = sum(1 for x in sub if x["final_action"] == "ACCEPT" and x["final_correct"] == 0)
            n_reass = sum(1 for x in sub if x["reassessment_executed"])
            n_rev = sum(1 for x in sub if x["final_action"] == "HUMAN_REVIEW")
            n_corr_reass = sum(1 for x in sub if x["reassessment_executed"] and x["init_correct"] == 0 and x["final_correct"] == 1)
            n_hurt_reass = sum(1 for x in sub if x["reassessment_executed"] and x["init_correct"] == 1 and x["final_correct"] == 0)

            tot_cost = 0.0
            eff_corr = 0
            for x in sub:
                yt_i = NAMES.index(x["true_class"])
                pf_i = NAMES.index(x["final_prediction"])
                c_ra = C_REASSESS_ASSUMED if x["reassessment_executed"] else 0.0
                if x["final_action"] == "ACCEPT":
                    tot_cost += c_ra + float(COST[yt_i, pf_i])
                    eff_corr += x["final_correct"]
                else:
                    tot_cost += c_ra + float(C_REVIEW)
                    eff_corr += 1

            pol_rows.append({
                "policy_mode": pm_name, "eval_group": grp_name, "n_files": nf,
                "init_file_acc": round(float(np.mean([x["init_correct"] for x in sub])), 4),
                "final_pred_file_acc": round(float(np.mean([x["final_correct"] for x in sub])), 4),
                "effective_acc": round(eff_corr / nf, 4),
                "reassess_rate": round(n_reass / nf, 4),
                "accept_coverage": round(n_acc / nf, 4),
                "human_review_rate": round(n_rev / nf, 4),
                "false_accept_count": int(n_false_acc),
                "accepted_set_err_rate": round(n_false_acc / max(n_acc, 1), 4),
                "errors_corrected_by_reassess": int(n_corr_reass),
                "new_errors_by_reassess": int(n_hurt_reass),
                "mean_cost": round(tot_cost / nf, 4),
            })

    pd.DataFrame(pol_rows).to_csv(out_dir / "task_c_reassessment_policy.csv", index=False)
    (out_dir / "r5_per_record_decisions_80files.json").write_text(
        json.dumps({"policy_v2_config": pol_v2_cfg, "decisions": r5_decisions}, indent=2), encoding="utf-8"
    )

    # =========================================================================
    # FINAL CONTROLLED ABLATION TABLE (Separating All 10 Contributions + Baselines)
    # =========================================================================
    print("[phase4] Generating Final Controlled Ablation Table...", flush=True)
    p3_ho = pd.read_csv(P3_DIR / "outputs/external_holdout_summary.csv")
    p25_b = pd.read_csv(ROOT / "phase2_5_hier_soip/outputs/baselines_repro.csv")
    p25_b = p25_b[(p25_b["scale"] == "all_valid") & (p25_b["protocol"] == "native_scale")]
    df_r_agg = pd.read_csv(out_dir / "r0_to_r5_results.csv")

    abl_rows = []
    # Map historical baselines neatly alongside R0-R4 across common splits
    for m_hist in ("B0_W_CAResNet", "B1_Phys_All60_5cls", "B3_RefConfAdaptive", "024_E2b", "027_GAPGMP_D2"):
        for sp_k in ("source_oof", "calib", "test", "test_ood"):
            r_m = p25_b[(p25_b["model"] == m_hist) & (p25_b["split"] == sp_k)]
            if len(r_m):
                r0 = r_m.iloc[0]
                abl_rows.append({
                    "stage": m_hist, "split": sp_k, "window_acc": r0["window_acc"], "macro_f1": r0["macro_f1"],
                    "healthy_r": r0["healthy_r"], "broken_r": r0["broken_r"], "wear_r": r0["wear_r"],
                    "file_acc": r0["file_prob_correct"], "nll": r0["nll"], "ece": r0["ece"], "auroc_snr_z": np.nan,
                })
        # Also add B0 on 40-55 Hz
        if m_hist == "B0_W_CAResNet":
            for sl_h, mapped in (("cond1_all", "cond1_40_55"), ("cond2_all", "cond2_40_55"), ("all_holdout", "all_40_55")):
                rh = p3_ho[(p3_ho["model"] == "B0_W_CAResNet") & (p3_ho["slice"] == sl_h)].iloc[0]
                abl_rows.append({
                    "stage": m_hist, "split": mapped, "window_acc": rh["window_acc"], "macro_f1": rh["macro_f1"],
                    "healthy_r": rh["healthy_r"], "broken_r": rh["broken_r"], "wear_r": rh["wear_r"],
                    "file_acc": rh["file_prob_correct"], "nll": rh["nll"], "ece": rh["ece"], "auroc_snr_z": np.nan,
                })

    for _, row in df_r_agg.iterrows():
        abl_rows.append({
            "stage": row["model"], "split": row["split"], "window_acc": row["window_acc_mean"], "macro_f1": row["macro_f1_mean"],
            "healthy_r": row["healthy_r_mean"], "broken_r": row["broken_r_mean"], "wear_r": row["wear_r_mean"],
            "file_acc": row["file_prob_correct"], "nll": row["nll_mean"], "ece": row["ece_mean"], "auroc_snr_z": row["auroc_snr_z_mean"],
        })
    pd.DataFrame(abl_rows).to_csv(out_dir / "final_ablation_table.csv", index=False)

    prov = {
        "task_a_pure_phys_winner": a_phys_only,
        "task_a_overall_src_oof": a_overall_src,
        "task_b_loso_winner": b_winner,
        "elapsed_sec": round(time.time() - t0, 2),
        "zero_gpu_training": True,
    }
    (out_dir / "phase4_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"[phase4] All experiments finished in {prov['elapsed_sec']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    run()

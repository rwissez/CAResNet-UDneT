"""Phase 3 Step 5: Confirmatory Evaluation on Sealed 40-55 Hz WT-Planetary Holdout.

Strictly read-only evaluation using the frozen `model_bundle/` exported BEFORE holdout unsealing.
ZERO feature selection, hyperparameter tuning, SpeedProj fitting, calibration fitting, or threshold tuning on holdout.
Evaluates V4_Unified_Joint_Unc (via standalone WindGearDiagnosticEngine), V1_Unified_Det,
and read-only comparison baselines (B0_W_CAResNet, A1_IDHier_NoSpeedProj fitted strictly on Cond-1 20 files).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

P3_DIR = Path(__file__).resolve().parent
ROOT = P3_DIR.parent
for p in (str(ROOT), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "full_data_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import PCOLS, apply_node_wise_calibration_and_fuse, fit_node_wise_calibration  # noqa: E402
from inference_pkg import WindGearDiagnosticEngine  # noqa: E402
from inference_pkg.preprocessing import extract_centered_8rev_physics, extract_waveform_windows, load_raw_signal_and_metadata  # noqa: E402
from metrics_suite import brier_score_multiclass, classification_metrics  # noqa: E402
from record_aggregation import paired_cluster_bootstrap  # noqa: E402
from routing_factorized import NAMES, expected_calibration_error  # noqa: E402
from run_phase2_5 import _assemble_scale_frames  # noqa: E402
from unified_model import predict_w2_det_and_locked_mc  # noqa: E402
from hier_soip import HierSOIPPhysics  # noqa: E402

CLS_TO_IDX = {n: i for i, n in enumerate(NAMES)}


def seal_and_verify_holdout_manifest(dl_manifest_path: Path, sealed_path: Path) -> list[dict]:
    if not dl_manifest_path.exists():
        raise FileNotFoundError(f"Download manifest not found: {dl_manifest_path}")
    dl = json.loads(dl_manifest_path.read_text(encoding="utf-8"))
    files = dl.get("files", [])
    if not files:
        raise RuntimeError("No verified 40-55 Hz holdout files found!")

    # Verify ZERO filename overlap against local 40 files in data/wt_split
    local_names = {p.name for p in (ROOT / "data/wt_split").rglob("*.MAT")}
    holdout_names = {e["file"] for e in files}
    overlap = local_names & holdout_names
    assert not overlap, f"DATA LEAKAGE: holdout overlaps local wt_split files: {overlap}"

    bundle_manifest = json.loads((P3_DIR / "model_bundle/artifact_manifest.json").read_text(encoding="utf-8"))
    sealed = {
        "protocol_status": "SEALED_HOLDOUT_40_55HZ_SAME_RIG_UNSEEN_SPEED",
        "generalization_scope": "unseen_operating_condition_same_BJUT_rig_and_specimens (NOT cross-device)",
        "frozen_bundle_sha256_count": len(bundle_manifest["artifacts"]),
        "frozen_bundle_manifest": bundle_manifest["artifacts"],
        "n_local_files": len(local_names),
        "overlap_with_local_files": [],
        "n_holdout_verified": len(files),
        "files": files,
    }
    sealed_path.write_text(json.dumps(sealed, indent=2), encoding="utf-8")
    return files


def _fit_frozen_a1_no_speedproj(dev: torch.device) -> tuple[HierSOIPPhysics, dict[str, float]]:
    """Reference A1 baseline WITHOUT SpeedProj fitted strictly on Condition-1 + calib (zero holdout contact)."""
    cache_fd = ROOT / "full_data_study/cache"
    meta_df = pd.read_csv(cache_fd / "all_valid_meta.csv")
    phys_all = np.load(cache_fd / "all_valid_physics.npy")
    scale_indices = json.loads((cache_fd / "scale_indices.json").read_text(encoding="utf-8"))
    frames_all = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])
    z_pool = np.load(ROOT / "phase2_5_hier_soip/cache/pooled_gapgmp_all_valid.npz")

    from mc_gapgmp import load_gapgmp_head
    head = load_gapgmp_head(P3_DIR / "model_bundle/checkpoints/gapgmp_full.pt", dev)
    w2_cal = predict_w2_det_and_locked_mc(head, z_pool["pool_calib"], dev, m_samples=4, seed=0)["dz_det"]

    a1 = HierSOIPPhysics(
        c_ref_coarse=0.1, c_ref_miss=0.1, c_ref_wb=0.1,
        scale_inv_coarse=False, scale_inv_miss=False, scale_inv_wb=True,
        wb_bandnorm="none", wb_speedproj="none",
    ).fit(frames_all["source_oof"])
    cal_a1 = fit_node_wise_calibration(
        a1.coarse.predict_logits(frames_all["calib"]),
        a1.missing.predict_logits(frames_all["calib"]),
        a1.wb.predict_logits(frames_all["calib"]),
        w2_cal,
        frames_all["calib"]["y_true"].to_numpy(dtype=int),
        fit_wb_bias=False,
    )
    return a1, cal_a1


def _summarize_slice(model_name: str, slice_name: str, y: np.ndarray, files: np.ndarray, probs: np.ndarray, u_epi: np.ndarray | None = None, snr_z: np.ndarray | None = None, ref_pred: np.ndarray | None = None) -> dict:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    err = (pred != y).astype(int)
    cm = classification_metrics(y, p, files)
    pc = cm["per_class"]
    boot = paired_cluster_bootstrap(files, y, pred, ref_pred, n_boot=2000, seed=0)
    nll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    ece = float(expected_calibration_error(p, y, bins=10))
    brier = float(brier_score_multiclass(y, p))
    h_pred = -(p * np.log(p)).sum(axis=1)

    def _au(vec):
        if vec is None or np.unique(err).size < 2 or np.allclose(vec, vec[0]):
            return np.nan, round(float(err.mean()), 5)
        order = np.argsort(vec, kind="mergesort")
        risks = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
        cov = np.arange(1, len(order) + 1) / len(order)
        return round(float(roc_auc_score(err, vec)), 5), round(float(np.trapezoid(risks, cov)), 5)

    au_h, aurc_h = _au(h_pred)
    au_e, aurc_e = _au(u_epi)
    au_s, aurc_s = _au(None if snr_z is None else -snr_z)

    return {
        "model": model_name, "slice": slice_name,
        "n_windows": cm["n_windows"], "n_files": cm["n_files"],
        "window_acc": cm["window_acc"], "acc_ci95": f"[{boot['acc_ci95'][0]:.4f}, {boot['acc_ci95'][1]:.4f}]",
        "macro_f1": cm["macro_f1"],
        "delta_vs_A1_ci95": "" if ref_pred is None else f"[{boot['delta_acc_ci95'][0]:+.4f}, {boot['delta_acc_ci95'][1]:+.4f}]",
        "file_prob_correct": cm["file_prob_correct"], "broken_harm": cm["broken_harm"],
        "healthy_r": pc["healthy"]["recall"], "broken_r": pc["broken"]["recall"],
        "missing_r": pc["missing_tooth"]["recall"], "crack_r": pc["root_crack"]["recall"],
        "wear_p": pc["wear"]["precision"], "wear_r": pc["wear"]["recall"], "wear_f1": pc["wear"]["f1"],
        "ece": round(ece, 5), "nll": round(nll, 5), "brier": round(brier, 5),
        "auroc_ent": au_h, "auroc_epi": au_e, "auroc_snr_z": au_s, "aurc_snr_z": aurc_s,
    }


def run() -> None:
    t0 = time.time()
    out_dir = P3_DIR / "outputs"
    cache_dir = P3_DIR / "cache/holdout_per_file"
    cache_dir.mkdir(parents=True, exist_ok=True)
    holdout_root = P3_DIR / "data_holdout_40_55"

    dl_files = seal_and_verify_holdout_manifest(out_dir / "holdout_download_manifest.json", out_dir / "holdout_manifest.json")
    print(f"[holdout] Sealed {len(dl_files)} verified 40-55 Hz recordings.", flush=True)

    engine = WindGearDiagnosticEngine(P3_DIR / "model_bundle", device="auto")
    a1_phys, a1_cal = _fit_frozen_a1_no_speedproj(engine.device)
    cal8 = engine.cal_cfg["node_wise_no_bias_8rev"]

    per_file_rows = []
    decisions = []

    # Accumulators across all holdout windows
    acc_meta, acc_y = [], []
    acc_p_v4, acc_p_v1, acc_p_b0, acc_p_a1 = [], [], [], []
    acc_u_epi, acc_snr_z = [], []

    for idx, entry in enumerate(dl_files, 1):
        rel = entry["rel_path"]
        mat_path = holdout_root / rel
        fname = entry["file"]
        cls_name = entry["class"]
        yt = CLS_TO_IDX[cls_name]
        cond = int(entry["condition"])
        spd = float(entry["speed_hz"])

        # Cache per-file 8-rev physics + waveform extraction cleanly so re-runs don't wait 30s/file
        p_cache = cache_dir / f"{fname[:-4]}.npz"
        raw_2ch, meta = load_raw_signal_and_metadata(mat_path, speed_hz=spd)
        windows, win_starts = extract_waveform_windows(raw_2ch[:, 0])
        if p_cache.exists():
            phys8 = np.load(p_cache, allow_pickle=False)["phys8"]
        else:
            phys8 = extract_centered_8rev_physics(raw_2ch, win_starts, spd, int(meta["sample_rate_hz"]), max_workers=6)
            np.savez_compressed(p_cache, phys8=phys8)

        # 1) Standalone Frozen Engine V4 diagnosis (with live 16-rev reassessment callback!)
        rep = engine.diagnose_array(
            raw_2ch, sample_rate=int(meta["sample_rate_hz"]), speed_hz=spd,
            recording_id=fname, m_samples=128, seed=idx, max_workers=8, precomputed_phys8=phys8,
        )
        d = rep.to_dict()
        decisions.append({"condition": cond, "speed_hz": spd, "true_class": cls_name, **d["decision_evidence"], "agent_action": d["agent_action"], "warnings": d["warnings"], "processing_time": d["processing_time"]})

        p_v4 = np.asarray(d["window_predictions"]["probs"], dtype=np.float64)
        u_epi_w = np.zeros(len(p_v4))  # Wait: compute exact window u_epi cleanly below or store; let's also run V1 & A1 & B0 deterministically using engine.backbone + engine.head_g2
        wf = engine._run_waveform_and_locked_mc(windows, m_samples=4, seed=0)
        p_b0 = wf["w5_probs"]
        df_f = pd.DataFrame(phys8.astype(np.float64), columns=list(PCOLS))
        df_f["speed"] = spd

        # V1_Unified_Det (deterministic counterpart of frozen bundle)
        from inference_pkg.engine import _fuse_from_node_logits, _node_design_matrix
        xc = _node_design_matrix(phys8, spd, engine.phys8["c"], engine.idx_all60)
        xm = _node_design_matrix(phys8, spd, engine.phys8["m"], engine.idx_order48)
        xw = _node_design_matrix(phys8, spd, engine.phys8["w"], engine.idx_order48)
        zc_d = xc @ engine.phys8["c"]["theta"]
        zm_d = xm @ engine.phys8["m"]["theta"]
        zw_d = xw @ engine.phys8["w"]["theta"]
        p_v1 = _fuse_from_node_logits(zc_d / cal8["T_coarse"], zm_d / cal8["T_miss"], zw_d / cal8["T_wb"], wf["dz_det"] / cal8["T_g2"])

        # A1_IDHier_NoSpeedProj (same backbone + Order48 + C_wb(N) without SpeedProj)
        l_a1 = a1_phys.predict_logits(df_f)
        p_a1 = apply_node_wise_calibration_and_fuse(l_a1["z_coarse"], l_a1["z_miss"], l_a1["z_wb"], wf["dz_det"], a1_cal)

        # Retrieve window u_epi and snr_z from engine run via explicit window series
        snr_w = np.asarray(d["parameter_uncertainty"]["window_snr_z_series"], dtype=np.float64)
        u_epi_w = np.asarray(d["parameter_uncertainty"]["window_epistemic_mi_series"], dtype=np.float64)
        n_w = len(p_v4)
        acc_meta.append(pd.DataFrame({"file": fname, "condition": cond, "speed": spd, "y_true": yt}, index=range(n_w)))
        acc_y.append(np.full(n_w, yt, dtype=int))
        acc_p_v4.append(p_v4)
        acc_p_v1.append(p_v1)
        acc_p_b0.append(p_b0)
        acc_p_a1.append(p_a1)
        acc_snr_z.append(snr_w)
        acc_u_epi.append(u_epi_w)

        per_file_rows.append({
            "file": fname, "condition": cond, "speed_hz": spd, "true_class": cls_name,
            "n_windows": n_w,
            "b0_win_acc": round(float((p_b0.argmax(1) == yt).mean()), 4),
            "a1_win_acc": round(float((p_a1.argmax(1) == yt).mean()), 4),
            "v1_win_acc": round(float((p_v1.argmax(1) == yt).mean()), 4),
            "v4_win_acc": round(float((p_v4.argmax(1) == yt).mean()), 4),
            "v4_init_pred": d["decision_evidence"]["initial_prediction"],
            "v4_final_pred": d["predicted_class"],
            "v4_correct": int(d["predicted_class"] == cls_name),
            "selected_action": d["decision_evidence"]["selected_action"],
            "reassessment_executed": d["decision_evidence"]["reassessment_executed"],
            "final_action": d["agent_action"],
            "H_r": d["predictive_uncertainty"]["record_entropy_H_r"],
            "U_epi_r": d["parameter_uncertainty"]["record_epistemic_mi_U_epi_r"],
            "snr_q10": d["parameter_uncertainty"]["window_snr_z_q10"],
            "R_acc_q90": d["record_risk"]["epistemic_q90_cost_R_acc_q90"],
            "total_sec": d["processing_time"]["total_sec"],
        })
        print(f"  [{idx}/{len(dl_files)}] {fname} c={cond} {spd:.0f}Hz | B0={per_file_rows[-1]['b0_win_acc']:.4f} A1={per_file_rows[-1]['a1_win_acc']:.4f} V4={per_file_rows[-1]['v4_win_acc']:.4f} -> {d['predicted_class']} ({d['agent_action']})", flush=True)

    pd.DataFrame(per_file_rows).to_csv(out_dir / "external_holdout_per_file.csv", index=False)
    (out_dir / "external_holdout_decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")

    df_m = pd.concat(acc_meta, ignore_index=True)
    y_all = np.concatenate(acc_y)
    files_all = df_m["file"].to_numpy()
    p_v4_all = np.concatenate(acc_p_v4, axis=0)
    p_v1_all = np.concatenate(acc_p_v1, axis=0)
    p_b0_all = np.concatenate(acc_p_b0, axis=0)
    p_a1_all = np.concatenate(acc_p_a1, axis=0)
    snr_all = np.concatenate(acc_snr_z)
    uepi_all = np.concatenate(acc_u_epi)

    # Slices: Overall, Condition 1 (40-55), Condition 2 (40-55), and each (cond, speed)
    slices = [("all_holdout", np.ones(len(y_all), dtype=bool))]
    for c in sorted(df_m["condition"].unique()):
        slices.append((f"cond{c}_all", (df_m["condition"] == c).to_numpy()))
        for s in sorted(df_m.loc[df_m["condition"] == c, "speed"].unique()):
            slices.append((f"cond{c}_{int(s)}Hz", ((df_m["condition"] == c) & (df_m["speed"] == s)).to_numpy()))

    sum_rows = []
    confs = {}
    for sl_name, mask in slices:
        ym = y_all[mask]
        fm = files_all[mask]
        ref_a1 = p_a1_all[mask].argmax(1)
        for mname, pm, u_m, snr_m in (
            ("B0_W_CAResNet", p_b0_all[mask], None, None),
            ("A1_IDHier_NoSpeedProj", p_a1_all[mask], None, None),
            ("V1_Unified_Det", p_v1_all[mask], None, None),
            ("V4_Unified_Joint_Unc", p_v4_all[mask], uepi_all[mask], snr_all[mask]),
        ):
            sum_rows.append(_summarize_slice(mname, sl_name, ym, fm, pm, u_epi=u_m, snr_z=snr_m, ref_pred=ref_a1))
            if sl_name in ("all_holdout", "cond1_all", "cond2_all"):
                confs[f"{mname}|{sl_name}"] = confusion_matrix(ym, pm.argmax(1), labels=[0, 1, 2, 3, 4]).tolist()

    df_sum = pd.DataFrame(sum_rows)
    df_sum[df_sum["slice"].isin(["all_holdout", "cond1_all", "cond2_all"])].to_csv(out_dir / "external_holdout_summary.csv", index=False)
    df_sum[~df_sum["slice"].isin(["all_holdout", "cond1_all", "cond2_all"])].to_csv(out_dir / "external_holdout_by_speed_cond.csv", index=False)
    (out_dir / "external_holdout_confusions.json").write_text(json.dumps(confs, indent=2), encoding="utf-8")
    print(f"[holdout] Complete in {time.time() - t0:.1f}s -> outputs/", flush=True)


if __name__ == "__main__":
    run()

"""Stage Verification & A0-A5 Ablation Consolidation (`FINAL_RESEARCH_STAGE/`).

Computes missing A0 (B0_W_CAResNet) precision/recall, Broken/Wear confusion, AUROC,
AURC, and Risk@80 strictly from saved prediction archives (zero retraining),
consolidates A0-A5 into `ABLATION_COMPARISON.csv`, extracts a real 10s .npy slice
from W2_25.MAT, runs end-to-end verification on .MAT and .NPY inputs, measures
latency and peak memory, verifies reproducibility and error handling, and confirms
checkpoint immutability.
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

STAGE_DIR = Path(__file__).resolve().parent
ROOT = STAGE_DIR.parent
P4_DIR = ROOT / "phase4_targeted_repair"
P3_DIR = ROOT / "phase3_unified_diagnosis"
for p in (str(ROOT), str(STAGE_DIR), str(P4_DIR), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "full_data_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from inference_pkg.preprocessing import load_raw_signal_and_metadata  # noqa: E402
from metrics_suite import brier_score_multiclass, classification_metrics  # noqa: E402
from routing_factorized import NAMES, expected_calibration_error  # noqa: E402
from run_phase2_5 import _assemble_scale_frames  # noqa: E402
from windgear_backend_adapter import WindGearBackendAdapter  # noqa: E402


def _err_det_metrics(err: np.ndarray, score: np.ndarray) -> dict[str, float]:
    order = np.argsort(score, kind="mergesort")
    risks = np.cumsum(err[order]) / np.arange(1, len(order) + 1)
    cov = np.arange(1, len(order) + 1) / len(order)
    k80 = max(1, int(np.ceil(0.80 * len(order))))
    if np.unique(err).size < 2 or np.allclose(score, score[0]):
        return {"auroc": np.nan, "aurc": round(float(err.mean()), 5), "risk80": round(float(err.mean()), 5)}
    return {
        "auroc": round(float(roc_auc_score(err, score)), 5),
        "aurc": round(float(np.trapezoid(risks, cov)), 5),
        "risk80": round(float(err[order[:k80]].mean()), 5),
    }


def _cm_stats(cm: np.ndarray) -> dict[str, float]:
    tp = np.diag(cm).astype(np.float64)
    prec = np.where(cm.sum(axis=0) > 0, tp / np.maximum(cm.sum(axis=0), 1), 0.0)
    rec = np.where(cm.sum(axis=1) > 0, tp / np.maximum(cm.sum(axis=1), 1), 0.0)
    return {
        "healthy_p": round(float(prec[0]), 5), "healthy_r_cm": round(float(rec[0]), 5),
        "broken_p": round(float(prec[1]), 5), "broken_r_cm": round(float(rec[1]), 5),
        "missing_p": round(float(prec[2]), 5), "missing_r_cm": round(float(rec[2]), 5),
        "crack_p": round(float(prec[3]), 5), "crack_r_cm": round(float(rec[3]), 5),
        "wear_p_cm": round(float(prec[4]), 5), "wear_r_cm": round(float(rec[4]), 5),
        "broken_to_wear": int(cm[1, 4]),
        "wear_to_broken": int(cm[4, 1]),
    }


def build_a0_to_a5_table() -> list[dict]:
    cache_fd = ROOT / "full_data_study/cache"
    meta_df = pd.read_csv(cache_fd / "all_valid_meta.csv")
    phys_all = np.load(cache_fd / "all_valid_physics.npy")
    scale_indices = json.loads((cache_fd / "scale_indices.json").read_text(encoding="utf-8"))
    frames = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])

    sl_dir = ROOT / "full_data_study/outputs/scale_ladder/scale_all_valid"
    df_ho = pd.read_csv(P4_DIR / "cache/holdout_40_55_meta.csv")
    z_ho = np.load(P4_DIR / "cache/holdout_40_55_bundle.npz", allow_pickle=False)

    a0_slices = []
    for sp in ("source_oof", "calib", "test", "test_ood"):
        z = np.load(sl_dir / f"W_CAResNet_{sp}.npz", allow_pickle=False)
        a0_slices.append((sp, z["prob"], z["y_true"], frames[sp]["file"].to_numpy()))
    for sl_name, msk in (
        ("cond1_40_55", (df_ho["condition"] == 1).to_numpy()),
        ("cond2_40_55", (df_ho["condition"] == 2).to_numpy()),
        ("all_40_55", np.ones(len(df_ho), bool)),
    ):
        a0_slices.append((sl_name, z_ho["w5_probs"][msk], df_ho["y_true"].to_numpy(int)[msk], df_ho["file"].to_numpy()[msk]))

    rows = []
    for sp, p, y, files in a0_slices:
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
        p /= p.sum(axis=1, keepdims=True)
        pred = p.argmax(axis=1)
        err = (pred != y).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3, 4])
        cmet = classification_metrics(y, p, files)
        h_ent = -(p * np.log(p)).sum(axis=1)
        ed = _err_det_metrics(err, h_ent)
        cms = _cm_stats(cm)
        rows.append({
            "ablation_id": "A0_WaveOnly_CAResNet",
            "source_model": "B0_W_CAResNet",
            "split": sp,
            "n_seeds": 1,
            "n_windows": int(len(y)),
            "n_files": int(cmet["n_files"]),
            "window_acc": cmet["window_acc"],
            "window_acc_std": 0.0,
            "macro_f1": cmet["macro_f1"],
            "file_acc": cmet["file_prob_correct"],
            "healthy_p": cms["healthy_p"], "healthy_r": cms["healthy_r_cm"],
            "broken_p": cms["broken_p"], "broken_r": cms["broken_r_cm"],
            "missing_p": cms["missing_p"], "missing_r": cms["missing_r_cm"],
            "crack_p": cms["crack_p"], "crack_r": cms["crack_r_cm"],
            "wear_p": cms["wear_p_cm"], "wear_r": cms["wear_r_cm"],
            "broken_to_wear": cms["broken_to_wear"],
            "wear_to_broken": cms["wear_to_broken"],
            "broken_harm": int(cmet["broken_harm"]),
            "ece": round(float(expected_calibration_error(p, y, bins=10)), 5),
            "nll": round(float(-np.log(p[np.arange(len(y)), y]).mean()), 5),
            "brier": round(float(brier_score_multiclass(y, p)), 5),
            "auroc_ent": ed["auroc"],
            "auroc_epi": np.nan,
            "auroc_snr_z": np.nan,
            "aurc_ent": ed["aurc"],
            "aurc_snr_z": np.nan,
            "risk80_ent": ed["risk80"],
            "risk80_snr_z": np.nan,
            "accept_coverage": np.nan, "accepted_err_rate": np.nan, "reassess_rate": np.nan,
            "human_review_rate": np.nan, "false_accept_count": np.nan, "mean_cost": np.nan,
        })

    # Map A1-A4 from Phase 4 r0_to_r5_results.csv + r0_to_r5_confusions.json
    df_r = pd.read_csv(P4_DIR / "outputs/r0_to_r5_results.csv")
    confs = json.loads((P4_DIR / "outputs/r0_to_r5_confusions.json").read_text(encoding="utf-8"))
    pol_df = pd.read_csv(P4_DIR / "outputs/task_c_reassessment_policy.csv")

    mapping = (
        ("A1_WavePlusPhys_Det", "R3_Combined_Det"),
        ("A2_WavePlusPhys_WaveMC", "R4_WaveMC_Only"),
        ("A3_WavePlusPhys_PhysLaplace", "R4_PhysUnc_Only"),
        ("A4_WavePlusPhys_JointUnc", "R4_Combined_Joint_Unc"),
    )
    for abl_id, mod_name in mapping:
        sub = df_r[df_r["model"] == mod_name]
        for _, r in sub.iterrows():
            sp = r["split"]
            ckey = f"{mod_name}|{sp}"
            cms = _cm_stats(np.array(confs[ckey])) if ckey in confs else {}
            rows.append({
                "ablation_id": abl_id,
                "source_model": mod_name,
                "split": sp,
                "n_seeds": int(r["n_seeds"]),
                "n_windows": int(r["n_windows"]),
                "n_files": int(r["n_files"]),
                "window_acc": r["window_acc_mean"],
                "window_acc_std": r["window_acc_std"],
                "macro_f1": r["macro_f1_mean"],
                "file_acc": r["file_prob_correct"],
                "healthy_p": cms.get("healthy_p", np.nan), "healthy_r": r["healthy_r_mean"],
                "broken_p": cms.get("broken_p", np.nan), "broken_r": r["broken_r_mean"],
                "missing_p": cms.get("missing_p", np.nan), "missing_r": r["missing_r_mean"],
                "crack_p": cms.get("crack_p", np.nan), "crack_r": r["crack_r_mean"],
                "wear_p": r["wear_p_mean"], "wear_r": r["wear_r_mean"],
                "broken_to_wear": cms.get("broken_to_wear", np.nan),
                "wear_to_broken": cms.get("wear_to_broken", np.nan),
                "broken_harm": r["broken_harm_mean"],
                "ece": r["ece_mean"],
                "nll": r["nll_mean"],
                "brier": r["brier_mean"],
                "auroc_ent": r["auroc_ent_mean"],
                "auroc_epi": r["auroc_epi_mean"],
                "auroc_snr_z": r["auroc_snr_z_mean"],
                "aurc_ent": r["aurc_ent_mean"],
                "aurc_snr_z": r["aurc_snr_z_mean"],
                "risk80_ent": r["risk@80_ent_mean"],
                "risk80_snr_z": r["risk@80_snr_z_mean"],
                "accept_coverage": np.nan, "accepted_err_rate": np.nan, "reassess_rate": np.nan,
                "human_review_rate": np.nan, "false_accept_count": np.nan, "mean_cost": np.nan,
            })

    # Add A5 (Policy v2 operational metrics on R4) + P0 baseline rows for completeness
    for pm, abl in (("P0_Phase3_R0_PolicyV1", "Ref_Phase3_R0_PolicyV1"), ("P3_Repaired_R4_GuardrailV2_R5", "A5_JointUnc_PolicyV2")):
        for _, pr in pol_df[pol_df["policy_mode"] == pm].iterrows():
            rows.append({
                "ablation_id": abl,
                "source_model": pm,
                "split": pr["eval_group"],
                "n_seeds": 1,
                "n_windows": np.nan,
                "n_files": int(pr["n_files"]),
                "window_acc": np.nan, "window_acc_std": np.nan, "macro_f1": np.nan,
                "file_acc": f"{round(pr['final_pred_file_acc'] * pr['n_files']):d}/{int(pr['n_files'])}",
                "healthy_p": np.nan, "healthy_r": np.nan, "broken_p": np.nan, "broken_r": np.nan,
                "missing_p": np.nan, "missing_r": np.nan, "crack_p": np.nan, "crack_r": np.nan,
                "wear_p": np.nan, "wear_r": np.nan, "broken_to_wear": np.nan, "wear_to_broken": np.nan,
                "broken_harm": np.nan, "ece": np.nan, "nll": np.nan, "brier": np.nan,
                "auroc_ent": np.nan, "auroc_epi": np.nan, "auroc_snr_z": np.nan,
                "aurc_ent": np.nan, "aurc_snr_z": np.nan, "risk80_ent": np.nan, "risk80_snr_z": np.nan,
                "accept_coverage": pr["accept_coverage"],
                "accepted_err_rate": pr["accepted_set_err_rate"],
                "reassess_rate": pr["reassess_rate"],
                "human_review_rate": pr["human_review_rate"],
                "false_accept_count": int(pr["false_accept_count"]),
                "mean_cost": pr["mean_cost"],
            })

    pd.DataFrame(rows).to_csv(STAGE_DIR / "ABLATION_COMPARISON.csv", index=False)
    return rows


def run_end_to_end_verification() -> dict:
    # 1. Compile check
    py_targets = [
        STAGE_DIR / "windgear_backend_adapter.py",
        STAGE_DIR / "run_stage_verification.py",
        P4_DIR / "build_p4_cache.py",
        P4_DIR / "repairs.py",
        P4_DIR / "policy_v2.py",
        P4_DIR / "export_bundle_v2.py",
        P4_DIR / "inference_v2.py",
    ]
    for f in py_targets:
        py_compile.compile(str(f), doraise=True)

    # 2. Bundle v2 hash integrity verification against manifest
    bdir = P4_DIR / "model_bundle_v2"
    manifest_v2 = json.loads((bdir / "artifact_manifest.json").read_text(encoding="utf-8"))
    v2_hashes_ok = True
    for rel, info in manifest_v2["artifacts"].items():
        h = hashlib.sha256((bdir / rel).read_bytes()).hexdigest()
        if h != info["sha256"]:
            v2_hashes_ok = False
            raise AssertionError(f"v2 artifact hash mismatch: {rel}")

    # Phase 3 manifest immutability verification
    p3_m = json.loads((P3_DIR / "model_bundle/artifact_manifest.json").read_text(encoding="utf-8"))
    for rel, info in p3_m["artifacts"].items():
        h = hashlib.sha256((P3_DIR / "model_bundle" / rel).read_bytes()).hexdigest()
        assert h == info["sha256"], f"Phase 3 artifact modified: {rel}"

    # 3. Extract real 10s (480,000 x 2) NPY slice from W2_25.MAT (zero synthetic signal)
    ex_dir = STAGE_DIR / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    w2_path = ROOT / "data/wt_planetary/wear/2/W2_25.MAT"
    r2_path = P3_DIR / "data_holdout_40_55/root_crack/2/R2_45.MAT"
    npy_path = ex_dir / "W2_25_10s_real.npy"
    raw_w2, _ = load_raw_signal_and_metadata(w2_path, speed_hz=25.0)
    np.save(npy_path, raw_w2[:480000].astype(np.float32))

    # 4. Run WindGearBackendAdapter on .MAT and .NPY with latency + tracemalloc / RSS measurements
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        get_rss_mb = lambda: round(proc.memory_info().rss / (1024 ** 2), 2)
    except Exception:
        get_rss_mb = lambda: None

    adapter = WindGearBackendAdapter(bdir)
    r5_decs = {d["record_id"]: d for d in json.loads((P4_DIR / "outputs/r5_per_record_decisions_80files.json").read_text(encoding="utf-8"))["decisions"]}

    runs = {}
    for key, fpath, spd, fs_arg, out_name in (
        ("W2_25_mat", w2_path, 25.0, None, "output_W2_25_mat.json"),
        ("R2_45_mat", r2_path, 45.0, None, "output_R2_45_mat.json"),
        ("W2_25_10s_npy", npy_path, 25.0, 48000, "output_W2_25_npy.json"),
    ):
        tracemalloc.start()
        rss_before = get_rss_mb()
        t0 = time.perf_counter()
        rep = adapter.diagnose_file(fpath, speed_hz=spd, sample_rate=fs_arg, m_samples=128, seed=0)
        elapsed = time.perf_counter() - t0
        _, peak_traced = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_after = get_rss_mb()

        probs_sum = float(sum(rep["record_probabilities"].values()))
        assert np.isfinite(probs_sum) and abs(probs_sum - 1.0) < 1e-4
        assert np.isfinite(rep["predictive_uncertainty"]["record_entropy_H_r"]) and rep["predictive_uncertainty"]["record_entropy_H_r"] >= 0.0
        assert np.isfinite(rep["parameter_uncertainty"]["record_epistemic_mi_U_epi_r"]) and rep["parameter_uncertainty"]["record_epistemic_mi_U_epi_r"] >= 0.0
        assert Path(ex_dir / out_name).write_text(json.dumps(rep, indent=2), encoding="utf-8") > 0

        comp = None
        if rep["input_metadata"]["recording_id"] in r5_decs:
            od = r5_decs[rep["input_metadata"]["recording_id"]]
            max_p_diff = max(abs(rep["record_probabilities"][c] - od["final_probabilities"][c]) for c in NAMES)
            comp = {
                "offline_r5_pred": od["final_prediction"],
                "offline_r5_action": od["final_action"],
                "max_prob_diff_vs_r5": round(max_p_diff, 6),
                "class_and_action_match": bool(rep["predicted_class"] == od["final_prediction"] and rep["agent_action"] == od["final_action"]),
            }

        runs[key] = {
            "predicted_class": rep["predicted_class"],
            "agent_action": rep["agent_action"],
            "record_probabilities": rep["record_probabilities"],
            "H_r": rep["predictive_uncertainty"]["record_entropy_H_r"],
            "U_epi_r": rep["parameter_uncertainty"]["record_epistemic_mi_U_epi_r"],
            "snr_q10": rep["parameter_uncertainty"]["window_snr_z_q10"],
            "R_acc_q90": rep["record_risk"]["epistemic_q90_cost_R_acc_q90"],
            "warnings": rep["warnings"],
            "branch_comparison": rep["branch_comparison"],
            "signal_quality": rep["signal_quality"],
            "wall_sec": round(elapsed, 3),
            "peak_py_alloc_mb": round(peak_traced / (1024 ** 2), 2),
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "vs_saved_r5": comp,
        }

    # 5. Reproducibility test on .npy (seed=0 twice -> exact identical output probabilities & uncertainties)
    rep_npy_1 = adapter.diagnose_file(npy_path, speed_hz=25.0, sample_rate=48000, m_samples=128, seed=0)
    rep_npy_2 = adapter.diagnose_file(npy_path, speed_hz=25.0, sample_rate=48000, m_samples=128, seed=0)
    repro_prob_diff = max(abs(rep_npy_1["record_probabilities"][c] - rep_npy_2["record_probabilities"][c]) for c in NAMES)
    repro_hr_diff = abs(rep_npy_1["predictive_uncertainty"]["record_entropy_H_r"] - rep_npy_2["predictive_uncertainty"]["record_entropy_H_r"])
    assert repro_prob_diff == 0.0 and repro_hr_diff == 0.0

    # 6. Error handling tests (invalid speed, invalid sample_rate, 1ch, NaN, zero-variance)
    err_checks = {}
    bad_cases = (
        ("speed_zero", lambda: adapter.diagnose_array(np.random.randn(20000, 2), 48000, 0.0)),
        ("low_sample_rate", lambda: adapter.diagnose_array(np.random.randn(20000, 2), 8000, 25.0)),
        ("single_channel", lambda: adapter.diagnose_array(np.random.randn(20000, 1), 48000, 25.0)),
        ("nan_signal", lambda: adapter.diagnose_array(np.full((20000, 2), np.nan), 48000, 25.0)),
        ("flat_signal", lambda: adapter.diagnose_array(np.zeros((20000, 2)), 48000, 25.0)),
    )
    for cname, fn in bad_cases:
        try:
            fn()
            raise AssertionError(f"Expected ValueError for {cname}")
        except ValueError as exc:
            err_checks[cname] = str(exc)

    summary = {
        "py_compile_passed": len(py_targets),
        "bundle_v2_sha256_verified": v2_hashes_ok,
        "phase3_bundle_untouched": True,
        "npy_reproducibility": {"max_prob_diff": repro_prob_diff, "max_hr_diff": repro_hr_diff},
        "invalid_input_error_handling": err_checks,
        "runs": runs,
    }
    (STAGE_DIR / "verification_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    build_a0_to_a5_table()
    res = run_end_to_end_verification()
    print(json.dumps(res, indent=2))

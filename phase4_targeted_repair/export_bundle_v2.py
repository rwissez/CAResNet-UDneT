"""Export separately versioned Phase 4 standalone `model_bundle_v2/` (v2.0.0) without touching Phase 3."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

P4_DIR = Path(__file__).resolve().parent
ROOT = P4_DIR.parent
P3_DIR = ROOT / "phase3_unified_diagnosis"
for p in (str(ROOT), str(P4_DIR), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "full_data_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import ORDER48_COLS, PCOLS, fit_node_wise_calibration  # noqa: E402
from mc_gapgmp import load_gapgmp_head  # noqa: E402
from policy_v2 import default_policy_v2_config  # noqa: E402
from repairs import DIMLESS_58_NAMES, RepairedHierSOIPPhysics  # noqa: E402
from reassessment_16rev import extract_or_load_local_16rev_cache  # noqa: E402
from run_phase2_5 import _assemble_scale_frames  # noqa: E402
from uncertainty_models import NodeCovarianceBundle, SourceManifoldShiftDetector  # noqa: E402
from unified_model import predict_w2_det_and_locked_mc  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _pack_physics_v2_npz(out_path: Path, model: RepairedHierSOIPPhysics, covs: dict[str, NodeCovarianceBundle]) -> None:
    arrays = {}
    for k, node in (("c", model.coarse), ("m", model.missing), ("w", model.wb)):
        arrays[f"{k}_feature_mode"] = np.array(node.feature_mode)
        arrays[f"{k}_theta"] = node.theta_map.astype(np.float64)
        arrays[f"{k}_cov"] = covs[k].covs["hybrid_cr1_fp_null"].astype(np.float64)
        arrays[f"{k}_fac"] = covs[k].factors["hybrid_cr1_fp_null"].astype(np.float64)
        arrays[f"{k}_scaler_mean"] = node.scaler.mean_.astype(np.float64)
        arrays[f"{k}_scaler_scale"] = node.scaler.scale_.astype(np.float64)
        arrays[f"{k}_sp_mode"] = np.array(node.speedproj_mode)
        arrays[f"{k}_sp_mean"] = np.array(float(node.speed_proj.speed_mean), dtype=np.float64)
        arrays[f"{k}_sp_delta_max"] = np.array(float(node.speed_proj.delta_max), dtype=np.float64)
        arrays[f"{k}_sp_beta_shrink"] = np.array(float(node.speed_proj.beta_shrink), dtype=np.float64)
        beta = np.zeros_like(node.scaler.mean_) if node.speed_proj.beta_spd is None else node.speed_proj.beta_spd
        arrays[f"{k}_sp_beta"] = beta.astype(np.float64)
    np.savez_compressed(out_path, **arrays)


def export_bundle_v2(bundle_dir: Path | None = None) -> Path:
    if bundle_dir is None:
        bundle_dir = P4_DIR / "model_bundle_v2"
    ckpt_out = bundle_dir / "checkpoints"
    ckpt_out.mkdir(parents=True, exist_ok=True)

    # Copy frozen neural checkpoints without touching Phase 3 or full_data_study
    sl_dir = ROOT / "full_data_study/outputs/scale_ladder/scale_all_valid"
    ckpt_src = sl_dir / "checkpoints"
    shutil.copy2(ckpt_src / "W_full.pt", ckpt_out / "W_full.pt")
    shutil.copy2(ckpt_src / "gapgmp_full.pt", ckpt_out / "gapgmp_full.pt")

    cache_fd = ROOT / "full_data_study/cache"
    meta_df = pd.read_csv(cache_fd / "all_valid_meta.csv")
    phys_all = np.load(cache_fd / "all_valid_physics.npy")
    scale_indices = json.loads((cache_fd / "scale_indices.json").read_text(encoding="utf-8"))
    frames_all = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])
    z_pool = np.load(ROOT / "phase2_5_hier_soip/cache/pooled_gapgmp_all_valid.npz")
    pooled = {sp: z_pool[f"pool_{sp}"] for sp in ("source_oof", "calib", "test", "test_ood")}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_head = load_gapgmp_head(ckpt_out / "gapgmp_full.pt", dev)

    # Fit canonical Phase 4 R4 8-rev model on Condition-1 20 files (20-35 Hz)
    # Selected strictly via source_oof (Task A pure-physics winner = A2b_Dimless58, Task B LOSO winner = B4_TanhShrink_k05)
    src = frames_all["source_oof"]
    full8 = RepairedHierSOIPPhysics(
        coarse_feature_mode="dimless58",
        coarse_speedproj_mode="none",
        wb_speedproj_mode="tanh",
        wb_ridge_gamma=0.05,
        wb_delta_max=7.5,
        wb_beta_shrink=0.5,
        scale_inv_wb=True,
        c_ref=0.1,
    ).fit(src)
    cov8 = {k: NodeCovarianceBundle(n, alpha_0=10.0) for k, n in (("c", full8.coarse), ("m", full8.missing), ("w", full8.wb))}
    _pack_physics_v2_npz(bundle_dir / "physics_v2.npz", full8, cov8)

    # Fit repaired 16-rev reassessment model strictly on Condition-1 20 files (20-35 Hz)
    df16 = extract_or_load_local_16rev_cache(segments=24)
    src16 = df16[df16["split"] == "source_oof"].reset_index(drop=True)
    full16 = RepairedHierSOIPPhysics(
        coarse_feature_mode="dimless58",
        coarse_speedproj_mode="none",
        wb_speedproj_mode="tanh",
        wb_ridge_gamma=0.05,
        wb_delta_max=7.5,
        wb_beta_shrink=0.5,
        scale_inv_wb=False,
        c_ref=0.1,
    ).fit(src16)
    cov16 = {k: NodeCovarianceBundle(n, alpha_0=10.0) for k, n in (("c", full16.coarse), ("m", full16.missing), ("w", full16.wb))}
    _pack_physics_v2_npz(bundle_dir / "reassess_16rev_v2.npz", full16, cov16)

    # Informational shift detectors strictly on Condition-1 20 files (20-35 Hz)
    y_src = src["y_true"].to_numpy(dtype=int)
    det_phys = SourceManifoldShiftDetector().fit(np.log1p(src[list(PCOLS)].to_numpy(dtype=np.float64)), y_src)
    det_wave = SourceManifoldShiftDetector().fit(pooled["source_oof"], y_src)
    np.savez_compressed(
        bundle_dir / "shift_detectors.npz",
        phys_scale_mean=det_phys.mean_scale_,
        phys_scale_std=det_phys.std_scale_,
        phys_prec=det_phys.prec_,
        phys_mus=np.stack([det_phys.mu_by_cls[c] for c in range(5)], axis=0),
        wave_scale_mean=det_wave.mean_scale_,
        wave_scale_std=det_wave.std_scale_,
        wave_prec=det_wave.prec_,
        wave_mus=np.stack([det_wave.mu_by_cls[c] for c in range(5)], axis=0),
    )

    # Node-wise MAP calibration strictly fitted on `calib` (Condition 2, 20 Hz)
    w2_cal = predict_w2_det_and_locked_mc(full_head, pooled["calib"], dev, m_samples=4, seed=0)["dz_det"]
    cal8 = fit_node_wise_calibration(
        full8.coarse.predict_logits(frames_all["calib"]),
        full8.missing.predict_logits(frames_all["calib"]),
        full8.wb.predict_logits(frames_all["calib"]),
        w2_cal,
        frames_all["calib"]["y_true"].to_numpy(dtype=int),
        fit_wb_bias=False,
    )
    df16_cal = df16[df16["split"] == "calib"].reset_index(drop=True)
    cal8_files = frames_all["calib"]["file"].to_numpy()
    w2_rec_map = {fn: float(w2_cal[cal8_files == fn].mean()) for fn in pd.unique(cal8_files)}
    zg2_16_cal = np.array([w2_rec_map[fn] for fn in df16_cal["file"]], dtype=np.float64)
    cal16 = fit_node_wise_calibration(
        full16.coarse.predict_logits(df16_cal),
        full16.missing.predict_logits(df16_cal),
        full16.wb.predict_logits(df16_cal),
        zg2_16_cal,
        df16_cal["y_true"].to_numpy(dtype=int),
        fit_wb_bias=False,
    )
    (bundle_dir / "calibration_v2.json").write_text(
        json.dumps({"node_wise_no_bias_8rev": cal8, "node_wise_no_bias_16rev": cal16}, indent=2),
        encoding="utf-8",
    )

    pol_cfg = default_policy_v2_config(
        tau_js_init=0.20,
        tau_dg1_init=0.25,
        tau_snr_q10=1.50,
        tau_hr_accept=0.45,
        tau_hr_post_accept=0.55,
        tau_dg1_guard=0.35,
        tau_js_post_guard=0.35,
    )
    (bundle_dir / "policy_config_v2.json").write_text(json.dumps(pol_cfg, indent=2), encoding="utf-8")

    model_cfg = {
        "model_id": "hier-soip-unified-wt-planetary",
        "model_version": "2.0.0",
        "schema_version": "1.0.0",
        "class_order": ["healthy", "broken", "missing_tooth", "root_crack", "wear"],
        "coarse_group_1": ["broken", "missing_tooth", "wear"],
        "coarse_group_2": ["healthy", "root_crack"],
        "window_length": 4096,
        "window_stride": 2048,
        "sample_rate_hz": 48000,
        "physics_8rev_all60_cols": list(PCOLS),
        "coarse_node_feature_mode": "dimless58",
        "coarse_node_cols": list(DIMLESS_58_NAMES),
        "physics_order48_cols": list(ORDER48_COLS),
        "wb_speedproj": {"mode": "tanh", "ridge_gamma": 0.05, "delta_max": 7.5, "beta_shrink": 0.5},
        "wb_c_scaling": {"c_ref": 0.1, "n_ref": 2400.0, "c_used": float(full8.wb.c_used)},
        "uncertainty": {"physics_cov": "hybrid_cr1_fp_null", "alpha_0": 10.0, "mc_dropout_g2": "locked_recording_coherent_p0.3", "default_m_samples": 128},
        "aggregation": "tail_risk_aware_alpha0.20_with_16rev_repaired_and_policy_v2_guardrails",
    }
    (bundle_dir / "model_config_v2.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    schema_doc = {
        "schema_version": "1.0.0",
        "backward_compatible_with_phase3_frontend": True,
        "required_input": {
            "signal_source": "path (.mat/.npy/.npz/.csv) or ndarray [T, >=2]",
            "speed_hz": "float > 0",
            "sample_rate": "int > 12600 Hz (auto-read from .MAT SampleRate when present)",
            "channel_map": "optional [ch0_idx, ch1_idx], default [0, 1]",
        },
        "output_fields": [
            "schema_version", "run_id", "model_id", "model_version", "input_metadata",
            "window_predictions", "record_probabilities", "predicted_class",
            "predictive_uncertainty", "parameter_uncertainty", "branch_disagreement",
            "record_risk", "warnings", "agent_action", "decision_evidence",
            "processing_time", "limitations",
        ],
    }
    (bundle_dir / "schema_v1.json").write_text(json.dumps(schema_doc, indent=2), encoding="utf-8")

    artifacts = {}
    for p in sorted(bundle_dir.rglob("*")):
        if p.is_file() and p.name != "artifact_manifest.json":
            rel = str(p.relative_to(bundle_dir)).replace("\\", "/")
            artifacts[rel] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
    (bundle_dir / "artifact_manifest.json").write_text(
        json.dumps({"bundle_version": "2.0.0", "schema_version": "1.0.0", "artifacts": artifacts}, indent=2),
        encoding="utf-8",
    )
    print(f"[export_bundle_v2] Exported v2.0.0 bundle ({len(artifacts)} files) -> {bundle_dir}", flush=True)
    return bundle_dir


if __name__ == "__main__":
    export_bundle_v2()

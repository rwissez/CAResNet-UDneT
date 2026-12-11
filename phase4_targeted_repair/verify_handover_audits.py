"""Read-only Phase 4 Final Completion Audit Verification Script.

Verifies:
  A. Memory-optimization numerical equivalence (full-array float64 vs chunked + float32 dz_m)
  B. Repaired `dz_g2_det` cache impact vs pre-fix float32 +inf saturation
  C. Matched-coverage selective risk comparison (Phase 3 P0 vs Phase 4 R5 on 40–55 Hz)
  D. Standalone V2 CLI vs offline R5 reproducibility on W2_25.MAT and R2_45.MAT
  E. Consolidated `FINAL_RESULTS_SUMMARY.csv` generation from verified outputs
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit

P4_DIR = Path(__file__).resolve().parent
ROOT = P4_DIR.parent
P3_DIR = ROOT / "phase3_unified_diagnosis"
for p in (str(ROOT), str(P4_DIR), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "full_data_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from decision_024 import COST, C_REVIEW  # noqa: E402
from inference_pkg.engine import _sample_antithetic  # noqa: E402
from inference_v2 import _node_design_matrix_v2  # noqa: E402
from mc_gapgmp import load_gapgmp_head  # noqa: E402
from policy_v2 import C_REASSESS_ASSUMED, NAMES, compute_record_cost_and_risk, default_policy_v2_config, evaluate_policy_v2_for_record  # noqa: E402
from record_aggregation import aggregate_recording_7methods  # noqa: E402
from routing_factorized import expected_calibration_error  # noqa: E402
from run_phase2_5 import _assemble_scale_frames  # noqa: E402
from uncertainty_models import js_divergence  # noqa: E402
from unified_model import PCOLS, predict_w2_det_and_locked_mc, propagate_and_summarize  # noqa: E402


def _chunked_propagate(zc_m, zm_m, zw_m, zg2_m, mu_c, sig_c, mu_m, sig_m, mu_w, sig_w, mu_g2, sig_g2, cal, chunk_size: int) -> dict[str, np.ndarray]:
    n = zc_m.shape[1]
    parts = {k: [] for k in ("p_m", "p_mean", "pred", "h_pred", "u_epi", "snr_z")}
    for i0 in range(0, n, chunk_size):
        i1 = min(i0 + chunk_size, n)
        res = propagate_and_summarize(
            zc_m[:, i0:i1], zm_m[:, i0:i1], zw_m[:, i0:i1], zg2_m[:, i0:i1].astype(np.float64),
            mu_c[i0:i1], sig_c[i0:i1], mu_m[i0:i1], sig_m[i0:i1], mu_w[i0:i1], sig_w[i0:i1], mu_g2[i0:i1], sig_g2[i0:i1], cal,
        )
        for k in parts:
            parts[k].append(res[k])
    return {k: np.concatenate(parts[k], axis=(1 if k == "p_m" else 0)) for k in parts}


def run_audits() -> dict:
    bdir = P4_DIR / "model_bundle_v2"
    z_phys = np.load(bdir / "physics_v2.npz", allow_pickle=False)
    cal8 = json.loads((bdir / "calibration_v2.json").read_text(encoding="utf-8"))["node_wise_no_bias_8rev"]
    pol_cfg = json.loads((bdir / "policy_config_v2.json").read_text(encoding="utf-8"))

    phys_nodes = {}
    for nd in ("c", "m", "w"):
        phys_nodes[nd] = {
            "feature_mode": str(z_phys[f"{nd}_feature_mode"]),
            "theta": z_phys[f"{nd}_theta"],
            "cov": z_phys[f"{nd}_cov"],
            "fac": z_phys[f"{nd}_fac"],
            "scaler_mean": z_phys[f"{nd}_scaler_mean"],
            "scaler_scale": z_phys[f"{nd}_scaler_scale"],
            "speedproj_mode": str(z_phys[f"{nd}_sp_mode"]),
            "speed_mean": float(z_phys[f"{nd}_sp_mean"]),
            "sp_delta_max": float(z_phys[f"{nd}_sp_delta_max"]),
            "sp_beta_shrink": float(z_phys[f"{nd}_sp_beta_shrink"]),
            "beta_spd": z_phys[f"{nd}_sp_beta"],
        }

    # Load `test` (25 Hz Cond 2) and `40-55 Hz` cache
    cache_fd = ROOT / "full_data_study/cache"
    meta_df = pd.read_csv(cache_fd / "all_valid_meta.csv")
    phys_all = np.load(cache_fd / "all_valid_physics.npy")
    scale_indices = json.loads((cache_fd / "scale_indices.json").read_text(encoding="utf-8"))
    frames = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])
    z_pool25 = np.load(ROOT / "phase2_5_hier_soip/cache/pooled_gapgmp_all_valid.npz")
    df_test = frames["test"]
    pool_test = z_pool25["pool_test"]

    df_ho_meta = pd.read_csv(P4_DIR / "cache/holdout_40_55_meta.csv")
    z_ho = np.load(P4_DIR / "cache/holdout_40_55_bundle.npz", allow_pickle=False)
    phys8_ho = z_ho["phys8"].astype(np.float64)
    pool_ho = z_ho["pooled_gapgmp"]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = load_gapgmp_head(bdir / "checkpoints/gapgmp_full.pt", dev)
    m_draws = 128

    # -------------------------------------------------------------------------
    # A. Numerical Equivalence: Full-Array float64 vs Chunked + float32 dz_m
    # -------------------------------------------------------------------------
    def _compare_record(name: str, phys60: np.ndarray, spd: float, pool_r: np.ndarray, chunk_sz: int = 2000) -> dict:
        xc = _node_design_matrix_v2(phys60, spd, phys_nodes["c"])
        xm = _node_design_matrix_v2(phys60, spd, phys_nodes["m"])
        xw = _node_design_matrix_v2(phys60, spd, phys_nodes["w"])
        muc, sigc, zc_m = _sample_antithetic(xc, phys_nodes["c"]["theta"], phys_nodes["c"]["cov"], phys_nodes["c"]["fac"], m_draws, 0)
        mum, sigm, zm_m = _sample_antithetic(xm, phys_nodes["m"]["theta"], phys_nodes["m"]["cov"], phys_nodes["m"]["fac"], m_draws, 10)
        muw, sigw, zw_m = _sample_antithetic(xw, phys_nodes["w"]["theta"], phys_nodes["w"]["cov"], phys_nodes["w"]["fac"], m_draws, 20)

        rw = predict_w2_det_and_locked_mc(head, pool_r, dev, m_samples=m_draws, seed=0, lock_mask_across_windows=True)
        dz_f64 = rw["dz_samples"]
        dz_f32 = dz_f64.astype(np.float32)
        dz_det = rw["dz_det"]
        sig_g2 = rw["sigma_z_g2"]

        # Verify mask / draw coherence across chunk halves
        half = len(pool_r) // 2
        rw_h1 = predict_w2_det_and_locked_mc(head, pool_r[:half], dev, m_samples=m_draws, seed=0, lock_mask_across_windows=True)
        rw_h2 = predict_w2_det_and_locked_mc(head, pool_r[half:], dev, m_samples=m_draws, seed=0, lock_mask_across_windows=True)
        mc_chunk_coherence_diff = float(max(
            np.max(np.abs(rw_h1["dz_samples"] - dz_f64[:, :half])),
            np.max(np.abs(rw_h2["dz_samples"] - dz_f64[:, half:])),
        ))
        # Physical theta draw coherence: deterministic seed => identical thetas across split halves
        _, _, zc_h1 = _sample_antithetic(xc[:half], phys_nodes["c"]["theta"], phys_nodes["c"]["cov"], phys_nodes["c"]["fac"], m_draws, 0)
        _, _, zc_h2 = _sample_antithetic(xc[half:], phys_nodes["c"]["theta"], phys_nodes["c"]["cov"], phys_nodes["c"]["fac"], m_draws, 0)
        phys_chunk_coherence_diff = float(max(
            np.max(np.abs(zc_h1 - zc_m[:, :half])),
            np.max(np.abs(zc_h2 - zc_m[:, half:])),
        ))

        res_full = propagate_and_summarize(zc_m, zm_m, zw_m, dz_f64, muc, sigc, mum, sigm, muw, sigw, dz_det, sig_g2, cal8)
        res_chk = _chunked_propagate(zc_m, zm_m, zw_m, dz_f32, muc, sigc, mum, sigm, muw, sigw, dz_det, sig_g2, cal8, chunk_size=chunk_sz)

        agg_full = aggregate_recording_7methods(res_full["p_m"], zc_m, zm_m, zw_m, dz_f64, cal=cal8)["tail_risk_aware"]
        agg_chk = aggregate_recording_7methods(res_chk["p_m"], zc_m, zm_m, zw_m, dz_f32.astype(np.float64), cal=cal8)["tail_risk_aware"]
        risk_full = compute_record_cost_and_risk(agg_full["P_r_draws"], agg_full["P_r"])
        risk_chk = compute_record_cost_and_risk(agg_chk["P_r_draws"], agg_chk["P_r"])

        return {
            "record": name,
            "n_windows": int(len(phys60)),
            "chunk_size": int(chunk_sz),
            "mc_mask_coherence_max_diff": mc_chunk_coherence_diff,
            "phys_param_coherence_max_diff": phys_chunk_coherence_diff,
            "max_abs_diff_dz_f32_vs_f64": float(np.max(np.abs(dz_f32.astype(np.float64) - dz_f64))),
            "max_abs_diff_p_mean": float(np.max(np.abs(res_full["p_mean"] - res_chk["p_mean"]))),
            "max_abs_diff_h_pred": float(np.max(np.abs(res_full["h_pred"] - res_chk["h_pred"]))),
            "max_abs_diff_u_epi": float(np.max(np.abs(res_full["u_epi"] - res_chk["u_epi"]))),
            "max_abs_diff_snr_z": float(np.max(np.abs(res_full["snr_z"] - res_chk["snr_z"]))),
            "max_abs_diff_P_r": float(np.max(np.abs(agg_full["P_r"] - agg_chk["P_r"]))),
            "abs_diff_H_r": float(abs(agg_full["H_r"] - agg_chk["H_r"])),
            "abs_diff_U_epi_r": float(abs(agg_full["U_epi_r"] - agg_chk["U_epi_r"])),
            "abs_diff_R_acc": float(abs(risk_full["R_acc"] - risk_chk["R_acc"])),
            "abs_diff_R_acc_q90": float(abs(risk_full["R_acc_q90"] - risk_chk["R_acc_q90"])),
            "pred_match": bool(risk_full["pred"] == risk_chk["pred"]),
        }

    m_w2 = (df_test["file"] == "W2_25.MAT").to_numpy()
    m_r2 = (df_ho_meta["file"] == "R2_45.MAT").to_numpy()
    eq_w2 = _compare_record("W2_25.MAT", df_test.loc[m_w2, list(PCOLS)].to_numpy(np.float64), 25.0, pool_test[m_w2], chunk_sz=2000)
    eq_r2 = _compare_record("R2_45.MAT", phys8_ho[m_r2], 45.0, pool_ho[m_r2], chunk_sz=2000)
    # Full `test` split (35,659 windows) comparing full-array float64 vs 10k-chunked float32 dz_m
    eq_test = _compare_record(
        "test_split_all_25Hz",
        df_test[list(PCOLS)].to_numpy(np.float64),
        25.0,
        pool_test,
        chunk_sz=10000,
    )

    # -------------------------------------------------------------------------
    # B. Repaired `dz_g2_det` Cache Impact Check on 40–55 Hz
    # -------------------------------------------------------------------------
    dz_fixed = z_ho["dz_g2_det"].astype(np.float64)
    # Reconstruct exact float32 saturation threshold where float32(q2) == 1.0 (q2 >= 1 - 2^-24)
    q2_from_fixed = expit(dz_fixed)
    sat_mask = q2_from_fixed.astype(np.float32) >= np.float32(1.0)
    dz_prefx_sim = dz_fixed.copy()
    dz_prefx_sim[sat_mask] = np.inf

    spds_ho = df_ho_meta["speed"].to_numpy(float)
    from repairs import extract_coarse_features_from_60
    def _dmat(p60, spds, ndp):
        u = extract_coarse_features_from_60(p60, ndp["feature_mode"])
        xs = (u - ndp["scaler_mean"][None, :]) / ndp["scaler_scale"][None, :]
        if ndp["speedproj_mode"] == "tanh":
            d = ndp["sp_delta_max"] * np.tanh((spds - ndp["speed_mean"]) / ndp["sp_delta_max"])
            xs = xs - np.outer(d, ndp["beta_spd"])
        return np.concatenate([np.ones((len(xs), 1)), xs], axis=1)

    zc_ho = _dmat(phys8_ho, spds_ho, phys_nodes["c"]) @ phys_nodes["c"]["theta"]
    zm_ho = _dmat(phys8_ho, spds_ho, phys_nodes["m"]) @ phys_nodes["m"]["theta"]
    zw_ho = _dmat(phys8_ho, spds_ho, phys_nodes["w"]) @ phys_nodes["w"]["theta"]

    from hier_soip import apply_node_wise_calibration_and_fuse
    p5_fixed = apply_node_wise_calibration_and_fuse(zc_ho, zm_ho, zw_ho, dz_fixed, cal8)
    p5_prefx = apply_node_wise_calibration_and_fuse(zc_ho, zm_ho, zw_ho, dz_prefx_sim, cal8)
    y_ho = df_ho_meta["y_true"].to_numpy(int)
    snr_inf_count = int(np.sum(np.isposinf(dz_prefx_sim)))
    nll_fixed = float(-np.log(np.clip(p5_fixed[np.arange(len(y_ho)), y_ho], 1e-12, 1.0)).mean())
    nll_prefx = float(-np.log(np.clip(p5_prefx[np.arange(len(y_ho)), y_ho], 1e-12, 1.0)).mean())
    ece_fixed = float(expected_calibration_error(p5_fixed, y_ho, bins=10))
    ece_prefx = float(expected_calibration_error(p5_prefx, y_ho, bins=10))
    dz_impact = {
        "n_windows_40_55": int(len(dz_fixed)),
        "saturated_inf_windows_in_old_cache": int(sat_mask.sum()),
        "verified_nonfinite_dz_in_repaired_cache": int((~np.isfinite(dz_fixed)).sum()),
        "max_abs_p5_diff_det_after_clip": float(np.max(np.abs(p5_fixed - p5_prefx))),
        "pred_diff_windows_det": int((p5_fixed.argmax(1) != p5_prefx.argmax(1)).sum()),
        "nll_abs_diff": float(abs(nll_fixed - nll_prefx)),
        "ece_abs_diff": float(abs(ece_fixed - ece_prefx)),
        "nonfinite_g2_snr_z_prevented_windows": snr_inf_count,
    }

    # -------------------------------------------------------------------------
    # C. Matched-Coverage Policy Comparison (Phase 3 vs Phase 4 R5 on 40-55 Hz)
    # -------------------------------------------------------------------------
    p3_decs = json.loads((P3_DIR / "outputs/external_holdout_decisions.json").read_text(encoding="utf-8"))
    p4_all = json.loads((P4_DIR / "outputs/r5_per_record_decisions_80files.json").read_text(encoding="utf-8"))["decisions"]
    p4_40_55 = [d for d in p4_all if d["split_grp"] in ("cond1_40_55", "cond2_40_55")]
    assert len(p3_decs) == 40 and len(p4_40_55) == 40

    def _pol_summary(items: list[dict], is_p3: bool) -> dict:
        nf = len(items)
        init_c = sum(1 for x in items if x["initial_prediction"] == x["true_class"])
        fin_c = sum(1 for x in items if x["final_prediction"] == x["true_class"])
        re_req = sum(1 for x in items if x["selected_action"] == "REASSESS")
        re_exec = sum(1 for x in items if x["reassessment_executed"])
        corr = sum(1 for x in items if x["reassessment_executed"] and x["initial_prediction"] != x["true_class"] and x["final_prediction"] == x["true_class"])
        hurt = sum(1 for x in items if x["reassessment_executed"] and x["initial_prediction"] == x["true_class"] and x["final_prediction"] != x["true_class"])
        acc_set = [x for x in items if x["final_action"] == "ACCEPT"]
        false_acc = sum(1 for x in acc_set if x["final_prediction"] != x["true_class"])
        hr_cnt = sum(1 for x in items if x["final_action"] == "HUMAN_REVIEW")
        return {
            "n_files": nf,
            "init_correct": init_c,
            "init_acc": round(init_c / nf, 4),
            "final_pred_correct": fin_c,
            "final_pred_acc": round(fin_c / nf, 4),
            "reassess_requested": re_req,
            "reassess_executed": re_exec,
            "corrected_by_reassess": corr,
            "hurt_by_reassess": hurt,
            "accept_count": len(acc_set),
            "accept_coverage": round(len(acc_set) / nf, 4),
            "false_accept_count": false_acc,
            "accepted_set_acc": round((len(acc_set) - false_acc) / max(len(acc_set), 1), 4),
            "human_review_count": hr_cnt,
            "human_review_rate": round(hr_cnt / nf, 4),
        }

    # Rank records by ascending post-reassessment R_acc_q90 (or initial if not reassessed) for matched-coverage curve
    def _rank_key(x: dict) -> tuple[float, float]:
        risk_q90 = x["reassessment_result"]["R_acc_q90"] if x["reassessment_executed"] else x["initial_risk"]["R_acc_q90"]
        hr = x["reassessment_result"]["H_r"] if x["reassessment_executed"] else x["initial_uncertainty"]["H_r"]
        return (float(risk_q90), float(hr))

    p3_sorted = sorted(p3_decs, key=_rank_key)
    p4_sorted = sorted(p4_40_55, key=_rank_key)
    matched_cov = []
    for k in (14, 17, 18, 20, 24, 30):
        sub3 = p3_sorted[:k]
        sub4 = p4_sorted[:k]
        e3 = sum(1 for x in sub3 if x["final_prediction"] != x["true_class"])
        e4 = sum(1 for x in sub4 if x["final_prediction"] != x["true_class"])
        matched_cov.append({
            "k_accepted": k,
            "coverage": round(k / 40.0, 4),
            "phase3_errors": e3,
            "phase3_acc": round((k - e3) / k, 4),
            "phase4_errors": e4,
            "phase4_acc": round((k - e4) / k, 4),
        })

    # -------------------------------------------------------------------------
    # D. Standalone CLI vs Offline R5 comparison
    # -------------------------------------------------------------------------
    cli_w2 = json.loads((P4_DIR / "outputs/cli_demo_W2_25.json").read_text(encoding="utf-8"))
    cli_r2 = json.loads((P4_DIR / "outputs/cli_demo_R2_45.json").read_text(encoding="utf-8"))
    off_map = {d["record_id"]: d for d in p4_all}
    cli_vs_off = {}
    for fn, cli_d in (("W2_25.MAT", cli_w2), ("R2_45.MAT", cli_r2)):
        od = off_map[fn]
        max_p_diff = max(abs(cli_d["record_probabilities"][c] - od["final_probabilities"][c]) for c in NAMES)
        cli_vs_off[fn] = {
            "cli_init_pred": cli_d["decision_evidence"]["initial_prediction"],
            "offline_init_pred": od["initial_prediction"],
            "cli_final_pred": cli_d["predicted_class"],
            "offline_final_pred": od["final_prediction"],
            "cli_action": cli_d["agent_action"],
            "offline_action": od["final_action"],
            "max_final_prob_diff_different_rng_seed_stream": round(max_p_diff, 6),
        }

    # -------------------------------------------------------------------------
    # E. Generate consolidated FINAL_RESULTS_SUMMARY.csv
    # -------------------------------------------------------------------------
    df_r = pd.read_csv(P4_DIR / "outputs/r0_to_r5_results.csv")
    df_ab = pd.read_csv(P4_DIR / "outputs/final_ablation_table.csv")
    p25_b = pd.read_csv(ROOT / "phase2_5_hier_soip/outputs/baselines_repro.csv")
    p25_b = p25_b[(p25_b["scale"] == "all_valid") & (p25_b["protocol"] == "native_scale")]
    p3_ho = pd.read_csv(P3_DIR / "outputs/external_holdout_summary.csv")

    rows_summary = []
    # 1. Historical baselines (single-run / deterministic)
    for m_hist in ("B0_W_CAResNet", "B1_Phys_All60_5cls", "B3_RefConfAdaptive", "024_E2b", "027_GAPGMP_D2"):
        for _, r in p25_b[p25_b["model"] == m_hist].iterrows():
            rows_summary.append({
                "model": m_hist, "split": r["split"], "n_seeds": 1, "n_windows": int(r["n_windows"]), "n_files": int(r["n_files"]),
                "file_acc": r["file_prob_correct"], "window_acc_mean": r["window_acc"], "window_acc_std": 0.0,
                "acc_ci95_s0": r["acc_ci95"], "macro_f1_mean": r["macro_f1"], "healthy_r": r["healthy_r"],
                "broken_r": r["broken_r"], "missing_r": r["missing_r"], "crack_r": r["crack_r"],
                "wear_p": r["wear_p"], "wear_r": r["wear_r"], "broken_harm": r["broken_harm"],
                "nll": r["nll"], "ece": r["ece"], "brier": r["brier"],
                "auroc_ent": np.nan, "auroc_epi": np.nan, "auroc_snr_z": np.nan, "aurc_snr_z": np.nan, "risk@80_snr_z": np.nan,
            })
        if m_hist == "B0_W_CAResNet":
            for sl_h, mapped in (("cond1_all", "cond1_40_55"), ("cond2_all", "cond2_40_55"), ("all_holdout", "all_40_55")):
                rh = p3_ho[(p3_ho["model"] == "B0_W_CAResNet") & (p3_ho["slice"] == sl_h)].iloc[0]
                rows_summary.append({
                    "model": m_hist, "split": mapped, "n_seeds": 1, "n_windows": int(rh["n_windows"]), "n_files": int(rh["n_files"]),
                    "file_acc": rh["file_prob_correct"], "window_acc_mean": rh["window_acc"], "window_acc_std": 0.0,
                    "acc_ci95_s0": rh["acc_ci95"], "macro_f1_mean": rh["macro_f1"], "healthy_r": rh["healthy_r"],
                    "broken_r": rh["broken_r"], "missing_r": rh["missing_r"], "crack_r": rh["crack_r"],
                    "wear_p": rh["wear_p"], "wear_r": rh["wear_r"], "broken_harm": rh["broken_harm"],
                    "nll": rh["nll"], "ece": rh["ece"], "brier": rh["brier"],
                    "auroc_ent": rh["auroc_ent"], "auroc_epi": np.nan, "auroc_snr_z": np.nan, "aurc_snr_z": rh["aurc_snr_z"], "risk@80_snr_z": np.nan,
                })

    # 2. All R0-R4 Phase 4 variants (5-seed means & stds)
    for _, r in df_r.iterrows():
        rows_summary.append({
            "model": r["model"], "split": r["split"], "n_seeds": int(r["n_seeds"]),
            "n_windows": int(r["n_windows"]), "n_files": int(r["n_files"]), "file_acc": r["file_prob_correct"],
            "window_acc_mean": r["window_acc_mean"], "window_acc_std": r["window_acc_std"],
            "acc_ci95_s0": r["acc_ci95_s0"], "macro_f1_mean": r["macro_f1_mean"],
            "healthy_r": r["healthy_r_mean"], "broken_r": r["broken_r_mean"],
            "missing_r": r["missing_r_mean"], "crack_r": r["crack_r_mean"],
            "wear_p": r["wear_p_mean"], "wear_r": r["wear_r_mean"], "broken_harm": r["broken_harm_mean"],
            "nll": r["nll_mean"], "ece": r["ece_mean"], "brier": r["brier_mean"],
            "auroc_ent": r["auroc_ent_mean"], "auroc_epi": r["auroc_epi_mean"],
            "auroc_snr_z": r["auroc_snr_z_mean"], "aurc_snr_z": r["aurc_snr_z_mean"], "risk@80_snr_z": r["risk@80_snr_z_mean"],
        })

    pd.DataFrame(rows_summary).to_csv(P4_DIR / "FINAL_RESULTS_SUMMARY.csv", index=False)

    out = {
        "numerical_equivalence": {
            "W2_25_chunk2000": eq_w2,
            "R2_45_chunk2000": eq_r2,
            "test_35659_chunk10000": eq_test,
        },
        "dz_g2_det_cache_impact": dz_impact,
        "policy_40_55_comparison": {
            "phase3_external_holdout_decisions": _pol_summary(p3_decs, True),
            "phase4_r5_40_55": _pol_summary(p4_40_55, False),
            "matched_coverage_curve": matched_cov,
        },
        "cli_vs_offline_r5": cli_vs_off,
    }
    (P4_DIR / "outputs/handover_audit_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_audits()

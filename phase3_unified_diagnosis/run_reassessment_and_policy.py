"""Phase 3 Step 3: Actual 16-Revolution Reassessment Evaluation & Traceable Policy Execution.

Evaluates all 40 local recordings (20 source_oof, 5 calib, 5 test, 10 test_ood):
  - Extracts 24 evenly spaced 16-rev segments per .MAT file (cached in cache/phys_16rev_40files.npz)
  - Selects reassessment mode (16-rev alone vs 8+16-rev log-odds) strictly on source_oof
  - Calibrates 16-rev node_wise_no_bias strictly on MAP calib logits
  - Distinguishes: Initial, Hypothetical Escalation Only, Actual Reassessment, and Oracle Upper Bound
  - Emits full traceable per-record decision logs (`local_40files_decisions.json`)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

P3_DIR = Path(__file__).resolve().parent
ROOT = P3_DIR.parent
for p in (str(ROOT), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "full_data_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from decision_024 import COST, C_REVIEW  # noqa: E402
from hier_soip import fit_node_wise_calibration, fuse_from_node_logits  # noqa: E402
from mc_gapgmp import load_gapgmp_head  # noqa: E402
from policy import C_REASSESS_ASSUMED, NAMES, compute_record_cost_and_risk, default_policy_config, evaluate_policy_for_record  # noqa: E402
from reassessment_16rev import extract_or_load_local_16rev_cache, fit_16rev_reassessment_models, predict_16rev_record  # noqa: E402
from record_aggregation import aggregate_recording_7methods  # noqa: E402
from run_phase2_5 import _assemble_scale_frames  # noqa: E402
from uncertainty_models import NodeCovarianceBundle, SourceManifoldShiftDetector, compute_hierarchical_snr, js_divergence  # noqa: E402
from unified_model import (  # noqa: E402
    PCOLS,
    build_unified_physics,
    predict_w2_det_and_locked_mc,
    propagate_and_summarize,
    sample_antithetic_node_logits,
)


def run() -> None:
    import torch

    t0 = time.time()
    out_dir = P3_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Extract/load 16-rev 40-file cache & fit source-only 16-rev HierSOIPPhysics
    df16 = extract_or_load_local_16rev_cache(segments=24)
    m16_bundle = fit_16rev_reassessment_models(df16, alpha_0=10.0)

    # 2) Load frozen 8-rev corpus + pooled GAP+GMP cache + W5 saved probs
    cache_fd = ROOT / "full_data_study/cache"
    meta_df = pd.read_csv(cache_fd / "all_valid_meta.csv")
    phys_all = np.load(cache_fd / "all_valid_physics.npy")
    scale_indices = json.loads((cache_fd / "scale_indices.json").read_text(encoding="utf-8"))
    frames_all = _assemble_scale_frames(meta_df, phys_all, scale_indices["all_valid"])

    z_pool = np.load(ROOT / "phase2_5_hier_soip/cache/pooled_gapgmp_all_valid.npz")
    pooled = {sp: z_pool[f"pool_{sp}"] for sp in ("source_oof", "calib", "test", "test_ood")}
    sl_dir = ROOT / "full_data_study/outputs/scale_ladder/scale_all_valid"
    w5_probs = {sp: np.load(sl_dir / f"W_CAResNet_{sp}.npz")["prob"] for sp in ("source_oof", "calib", "test", "test_ood")}

    ckpt_dir = sl_dir / "checkpoints"
    fold_heads = [load_gapgmp_head(ckpt_dir / f"gapgmp_fold{k}.pt", dev) for k in range(4)]
    full_head = load_gapgmp_head(ckpt_dir / "gapgmp_full.pt", dev)

    src8 = frames_all["source_oof"]
    spd_src = src8["speed"].to_numpy(dtype=float)
    uniq_spds = sorted(np.unique(spd_src).tolist())
    alpha_0 = 10.0
    m_draws = 128

    # Fit canonical 8-rev fold & full models
    fold8_m, fold8_cov = {}, {}
    for k, spd in enumerate(uniq_spds):
        held = spd_src == spd
        mk = build_unified_physics(ridge_gamma=0.05).fit(src8.loc[~held].reset_index(drop=True))
        fold8_m[k] = mk
        fold8_cov[k] = {
            "c": NodeCovarianceBundle(mk.coarse, alpha_0=alpha_0),
            "m": NodeCovarianceBundle(mk.missing, alpha_0=alpha_0),
            "w": NodeCovarianceBundle(mk.wb, alpha_0=alpha_0),
        }
    full8_m = build_unified_physics(ridge_gamma=0.05).fit(src8)
    full8_cov = {
        "c": NodeCovarianceBundle(full8_m.coarse, alpha_0=alpha_0),
        "m": NodeCovarianceBundle(full8_m.missing, alpha_0=alpha_0),
        "w": NodeCovarianceBundle(full8_m.wb, alpha_0=alpha_0),
    }

    # Deterministic MAP calibration for 8-rev
    w2_det_calib = predict_w2_det_and_locked_mc(full_head, pooled["calib"], dev, m_samples=4, seed=0)["dz_det"]
    cal8 = fit_node_wise_calibration(
        full8_m.coarse.predict_logits(frames_all["calib"]),
        full8_m.missing.predict_logits(frames_all["calib"]),
        full8_m.wb.predict_logits(frames_all["calib"]),
        w2_det_calib,
        frames_all["calib"]["y_true"].to_numpy(dtype=int),
        fit_wb_bias=False,
    )

    # Deterministic MAP calibration for 16-rev physics nodes strictly on calib 16-rev segments
    # Pair each 16-rev calib segment with recording-mean G2 MAP logit (read-only frozen waveform head)
    df16_cal = df16[df16["split"] == "calib"].reset_index(drop=True)
    cal8_files = frames_all["calib"]["file"].to_numpy()
    w2_cal_rec_map = {fn: float(w2_det_calib[cal8_files == fn].mean()) for fn in pd.unique(cal8_files)}
    zg2_16_cal = np.array([w2_cal_rec_map[fn] for fn in df16_cal["file"]], dtype=np.float64)
    cal16 = fit_node_wise_calibration(
        m16_bundle["full_model"].coarse.predict_logits(df16_cal),
        m16_bundle["full_model"].missing.predict_logits(df16_cal),
        m16_bundle["full_model"].wb.predict_logits(df16_cal),
        zg2_16_cal,
        df16_cal["y_true"].to_numpy(dtype=int),
        fit_wb_bias=False,
    )

    # Fit Shift Detectors (strictly informational telemetry; never used for policy gating!)
    y_src_arr = src8["y_true"].to_numpy(dtype=int)
    det_phys = SourceManifoldShiftDetector().fit(np.log1p(src8[list(PCOLS)].to_numpy(dtype=np.float64)), y_src_arr)
    det_wave = SourceManifoldShiftDetector().fit(pooled["source_oof"], y_src_arr)

    # Compute per-record initial (V4 tail_risk_aware) + live 16-rev reassessment on all 40 files
    rec_rows = []
    policy_calib_src = []
    per_file_blobs = {}

    for sp in ("source_oof", "calib", "test", "test_ood"):
        fr8 = frames_all[sp]
        files_sp = fr8["file"].to_numpy()
        y_sp = fr8["y_true"].to_numpy(dtype=int)
        d_phys, _ = det_phys.score(np.log1p(fr8[list(PCOLS)].to_numpy(dtype=np.float64)))
        d_wave, _ = det_wave.score(pooled[sp])

        for f_i, fn in enumerate(pd.unique(files_sp)):
            mf = files_sp == fn
            df_f = fr8.loc[mf].reset_index(drop=True)
            spd = float(df_f["speed"].iloc[0])
            yt = int(df_f["y_true"].iloc[0])

            if sp == "source_oof":
                k_fold = uniq_spds.index(spd)
                m8, cov8 = fold8_m[k_fold], fold8_cov[k_fold]
                m16, cov16 = m16_bundle["fold_models"][k_fold], m16_bundle["fold_covs"][k_fold]
                head_w2 = fold_heads[k_fold]
            else:
                m8, cov8 = full8_m, full8_cov
                m16, cov16 = m16_bundle["full_model"], m16_bundle["full_cov"]
                head_w2 = full_head

            xc = m8.coarse.design_matrix(df_f)
            xm = m8.missing.design_matrix(df_f)
            xw = m8.wb.design_matrix(df_f)
            muc, sigc, zc_m = sample_antithetic_node_logits(cov8["c"], xc, "hybrid_cr1_fp_null", m_draws, seed=f_i * 10 + 1)
            mum, sigm, zm_m = sample_antithetic_node_logits(cov8["m"], xm, "hybrid_cr1_fp_null", m_draws, seed=f_i * 10 + 2)
            muw, sigw, zw_m = sample_antithetic_node_logits(cov8["w"], xw, "hybrid_cr1_fp_null", m_draws, seed=f_i * 10 + 3)

            rw = predict_w2_det_and_locked_mc(
                head_w2, pooled[sp][mf], dev, m_samples=m_draws, seed=500 + f_i, lock_mask_across_windows=True
            )
            zg2_m = rw["dz_samples"]
            res_w = propagate_and_summarize(
                zc_m, zm_m, zw_m, zg2_m, muc, sigc, mum, sigm, muw, sigw, rw["dz_det"], rw["sigma_z_g2"], cal8
            )
            res7 = aggregate_recording_7methods(res_w["p_m"], zc_m, zm_m, zw_m, zg2_m, cal=cal8)
            tr = res7["tail_risk_aware"]
            lo = res7["icc_logodds_pool"]

            p_w5_f = w5_probs[sp][mf]
            d_js_m = float(js_divergence(res_w["p_mean"], p_w5_f).mean())
            g1_h = res_w["p_mean"][:, [1, 2, 4]].sum(axis=1)
            g1_w = p_w5_f[:, [1, 2, 4]].sum(axis=1)
            dg1_m = float(np.abs(g1_h - g1_w).mean())
            snr_q10 = float(np.quantile(res_w["snr_z"], 0.10))

            # Execute actual 16-rev reassessment (both pure 16-rev & 8+16-rev log-odds)
            df16_f = df16[(df16["split"] == sp) & (df16["file"] == fn)].reset_index(drop=True)
            t_r0 = time.perf_counter()
            ra = predict_16rev_record(
                m16, cov16, df16_f, zg2_m, cal16, cal8["T_g2"], m_samples=m_draws, seed=900 + f_i,
                z8_rec_draws=(zc_m, zm_m, zw_m), cal_phys8=cal8
            )
            t_ra = time.perf_counter() - t_r0

            risk_p16 = compute_record_cost_and_risk(ra["p16_draws"], ra["p16_mean"])
            risk_comb = compute_record_cost_and_risk(ra["p_comb_draws"], ra["p_comb_mean"])

            init_stats = {
                "P_r_mean": tr["P_r"], "P_r_draws": tr["P_r_draws"],
                "H_r": tr["H_r"], "U_epi_r": tr["U_epi_r"], "snr_q10": snr_q10,
                "d_js_mean": d_js_m, "delta_g1_mean": dg1_m,
                "d_phys_q90": float(np.quantile(d_phys[mf], 0.90)),
                "d_wave_q90": float(np.quantile(d_wave[mf], 0.90)),
            }
            reass_stats = {
                "P_r_mean": ra["p_comb_mean"], "P_r_draws": ra["p_comb_draws"],
                "H_r": ra["H_r_comb"], "U_epi_r": ra["U_epi_r_comb"],
            }
            if sp in ("source_oof", "calib"):
                policy_calib_src.append({"split": sp, **init_stats})

            per_file_blobs[(sp, fn)] = {
                "sp": sp, "file": fn, "y_true": yt, "speed": spd,
                "init_stats": init_stats, "reass_stats": reass_stats,
                "lo_stats": lo, "ra": ra, "risk_p16": risk_p16, "risk_comb": risk_comb,
                "t_reassess_model_sec": round(t_ra, 5),
                "win_acc_init": round(float((res_w["pred"] == yt).mean()), 4),
            }
            rec_rows.append({
                "split": sp, "file": fn, "y_true": yt, "true_name": NAMES[yt], "speed": spd,
                "win_acc_8rev": round(float((res_w["pred"] == yt).mean()), 4),
                "init_pred": NAMES[tr["pred"]], "init_correct": int(tr["pred"] == yt),
                "init_H_r": round(tr["H_r"], 5), "init_R_q90": round(tr["R_acc_q90"], 4), "init_snr_q10": round(snr_q10, 4),
                "lo8_pred": NAMES[lo["pred"]], "lo8_correct": int(lo["pred"] == yt), "lo8_R_q90": round(lo["R_acc_q90"], 4),
                "pure16_pred": NAMES[risk_p16["pred"]], "pure16_correct": int(risk_p16["pred"] == yt),
                "pure16_H_r": round(ra["H_r_16"], 5), "pure16_R_q90": round(risk_p16["R_acc_q90"], 4),
                "comb8_16_pred": NAMES[risk_comb["pred"]], "comb8_16_correct": int(risk_comb["pred"] == yt),
                "comb8_16_H_r": round(ra["H_r_comb"], 5), "comb8_16_R_q90": round(risk_comb["R_acc_q90"], 4),
                "d_js_mean": round(d_js_m, 4), "delta_g1_mean": round(dg1_m, 4),
            })

    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(out_dir / "reassessment_per_file.csv", index=False)

    # Zero-peeking check on source_oof: calibrate policy thresholds strictly on source_oof quantiles
    src_only = [r for r in policy_calib_src if r["split"] == "source_oof"]
    tau_js = round(float(max(0.20, np.quantile([r["d_js_mean"] for r in src_only], 0.90))), 4)
    tau_dg1 = round(float(max(0.15, np.quantile([r["delta_g1_mean"] for r in src_only], 0.95))), 4)
    pol_cfg = default_policy_config(tau_js=tau_js, tau_dg1=tau_dg1, tau_snr_q10=1.50, tau_hr_accept=0.45)

    decisions = []
    comp_rows = []
    for sp in ("source_oof", "calib", "test", "test_ood"):
        items = [v for v in per_file_blobs.values() if v["sp"] == sp]
        modes = {
            "Initial_always_accept": [],
            "Hypothetical_escalate_without_reassess": [],
            "Actual_16rev_plus_8rev_reassess_policy": [],
            "Always_16rev_comb_accept": [],
            "Oracle_reassess_upper_bound": [],
        }
        for it in items:
            yt = it["y_true"]
            # Actual traceable policy execution
            dec = evaluate_policy_for_record(
                it["file"], "HierSOIP-Unified-v1.0.0", it["init_stats"], pol_cfg,
                reassess_fn=lambda r=it["reass_stats"]: r,
            )
            decisions.append({"split": sp, "true_class": NAMES[yt], "speed_hz": it["speed"], **dec})

            # Compare counterfactual costs & accuracy across the 5 strategies
            p_init = NAMES.index(dec["initial_prediction"])
            p_fin = NAMES.index(dec["final_prediction"])
            p_comb = it["risk_comb"]["pred"]
            p_pure16 = it["risk_p16"]["pred"]

            modes["Initial_always_accept"].append((int(p_init == yt), float(COST[yt, p_init])))
            if dec["selected_action"] == "ACCEPT":
                modes["Hypothetical_escalate_without_reassess"].append((int(p_init == yt), float(COST[yt, p_init])))
            else:
                # Escalate directly to HUMAN_REVIEW without calling 16-rev tool
                modes["Hypothetical_escalate_without_reassess"].append((1, float(C_REVIEW)))

            # Actual Reassessment Policy: if HUMAN_REVIEW -> reviewed cleanly (cost + C_REVIEW + any reassess cost)
            c_reass = float(C_REASSESS_ASSUMED) if dec["reassessment_executed"] else 0.0
            if dec["final_action"] == "ACCEPT":
                modes["Actual_16rev_plus_8rev_reassess_policy"].append((int(p_fin == yt), c_reass + float(COST[yt, p_fin])))
            else:
                # Human catches residual uncertainty at cost C_REVIEW
                modes["Actual_16rev_plus_8rev_reassess_policy"].append((1, c_reass + float(C_REVIEW)))

            modes["Always_16rev_comb_accept"].append((int(p_comb == yt), float(C_REASSESS_ASSUMED) + float(COST[yt, p_comb])))

            # Oracle upper bound: magically picks optimal action knowing truth (only spends C_REVIEW if BOTH initial & reass fail)
            if p_init == yt:
                oc = 0.0
            elif p_comb == yt:
                oc = float(C_REASSESS_ASSUMED)
            else:
                oc = float(C_REVIEW)
            modes["Oracle_reassess_upper_bound"].append((1, oc))

        for mname, pairs in modes.items():
            comp_rows.append({
                "split": sp, "n_files": len(pairs), "strategy": mname,
                "acc_effective": round(float(np.mean([p[0] for p in pairs])), 4),
                "mean_cost": round(float(np.mean([p[1] for p in pairs])), 4),
            })

    pd.DataFrame(comp_rows).to_csv(out_dir / "reassessment_comparison.csv", index=False)
    (out_dir / "local_40files_decisions.json").write_text(
        json.dumps({"policy_config": pol_cfg, "decisions": decisions}, indent=2), encoding="utf-8"
    )
    print(f"[phase3] Step 3 complete in {time.time() - t0:.1f}s -> outputs/", flush=True)


if __name__ == "__main__":
    run()

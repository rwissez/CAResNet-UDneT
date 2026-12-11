"""Deterministic, traceable operational Diagnostic Policy (ACCEPT / REASSESS / HUMAN_REVIEW).

Rules use ONLY validated probability, epistemic risk, margin SNR, and cross-branch disagreement signals.
Raw Mahalanobis shift (d_phys, d_wave, s_shift) is strictly informational telemetry and NEVER a gating rule.
Cost matrix (COST), C_REVIEW=1.5, and C_REASSESS=0.25 are documented engineering assumptions.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np

P3_DIR = Path(__file__).resolve().parent
ROOT = P3_DIR.parent
for p in (str(ROOT), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from decision_024 import COST, C_REVIEW  # noqa: E402

C_REASSESS_ASSUMED = 0.25
NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")


def compute_record_cost_and_risk(p_r_draws: np.ndarray, p_r_mean: np.ndarray) -> dict[str, float]:
    """Compute Bayesian expected risk and 90th-percentile epistemic risk under COST."""
    pred = int(np.argmax(p_r_mean))
    r_acc = float((p_r_mean * COST[:, pred]).sum())
    draw_risks = (p_r_draws * COST[None, :, pred]).sum(axis=1)
    r_acc_q90 = float(np.quantile(draw_risks, 0.90))
    return {"pred": pred, "R_acc": r_acc, "R_acc_q90": r_acc_q90}


def default_policy_config(
    tau_js: float = 0.25,
    tau_dg1: float = 0.20,
    tau_snr_q10: float = 1.50,
    tau_hr_accept: float = 0.45,
) -> dict:
    return {
        "policy_version": "phase3-policy-v1.0.0",
        "cost_assumption_note": "Engineering cost assumptions (not measured field repair costs)",
        "C_REVIEW": float(C_REVIEW),
        "C_REASSESS": float(C_REASSESS_ASSUMED),
        "COST_matrix": COST.tolist(),
        "tau_risk_accept": float(C_REVIEW),     # R_acc_q90 <= 1.5
        "tau_risk_escalate": 2.50,              # unresolvable severe risk -> direct HUMAN_REVIEW
        "tau_snr_q10": float(tau_snr_q10),      # borderline boundary margin trigger
        "tau_js": float(tau_js),                # validated cross-branch JS divergence trigger
        "tau_dg1": float(tau_dg1),              # coarse G1 disagreement trigger
        "tau_hr_accept": float(tau_hr_accept),  # record entropy guardrail
        "raw_shift_gating": False,              # NEVER gate on saturated Mahalanobis s_shift
    }


def evaluate_policy_for_record(
    record_id: str,
    model_version: str,
    init_stats: dict,
    policy_cfg: dict,
    reassess_fn: Callable[[], dict] | None = None,
) -> dict:
    """Execute deterministic traceable 3-way policy with optional LIVE reassessment callback."""
    p_init = np.asarray(init_stats["P_r_mean"], dtype=np.float64)
    p_init_draws = np.asarray(init_stats["P_r_draws"], dtype=np.float64)
    risk0 = compute_record_cost_and_risk(p_init_draws, p_init)

    pred0 = risk0["pred"]
    r_acc0 = risk0["R_acc"]
    r_q90_0 = risk0["R_acc_q90"]
    h_r0 = float(init_stats["H_r"])
    u_epi0 = float(init_stats["U_epi_r"])
    snr_q10 = float(init_stats["snr_q10"])
    d_js = float(init_stats["d_js_mean"])
    dg1 = float(init_stats["delta_g1_mean"])
    d_phys_q90 = init_stats.get("d_phys_q90")
    d_wave_q90 = init_stats.get("d_wave_q90")

    warnings = []
    if d_wave_q90 is not None and float(d_wave_q90) > 60.0:
        warnings.append("WAVEFORM_FEATURE_SHIFT_INFO_ONLY")
    if d_phys_q90 is not None and float(d_phys_q90) > 15.0:
        warnings.append("PHYSICS_FEATURE_SHIFT_INFO_ONLY")
    if d_js > policy_cfg["tau_js"] or dg1 > policy_cfg["tau_dg1"]:
        warnings.append("CROSS_BRANCH_DISAGREEMENT")
    if snr_q10 < policy_cfg["tau_snr_q10"]:
        warnings.append("LOW_LOGIT_MARGIN_SNR")
    if r_q90_0 > policy_cfg["tau_risk_accept"]:
        warnings.append("HIGH_EXPECTED_MISCLASSIFICATION_RISK")

    triggered_rules = []
    tau_accept = float(policy_cfg["tau_risk_accept"])
    tau_esc = float(policy_cfg["tau_risk_escalate"])

    # Step 1: Rule selection strictly from predictive/epistemic/branch/risk measures (no raw s_shift!)
    need_reassess = False
    direct_review = False

    if r_q90_0 > tau_esc and h_r0 > 0.85:
        direct_review = True
        triggered_rules.append("R1_UNRESOLVABLE_SEVERE_RISK_AND_ENTROPY")
    else:
        if r_q90_0 > tau_accept:
            need_reassess = True
            triggered_rules.append("R2A_RISK_Q90_EXCEEDS_C_REVIEW")
        if snr_q10 < policy_cfg["tau_snr_q10"] and r_q90_0 > 0.35:
            need_reassess = True
            triggered_rules.append("R2B_LOW_MARGIN_SNR_Q10")
        if d_js > policy_cfg["tau_js"] or dg1 > policy_cfg["tau_dg1"]:
            need_reassess = True
            triggered_rules.append("R2C_BRANCH_DISAGREEMENT")
        if h_r0 > policy_cfg["tau_hr_accept"]:
            need_reassess = True
            triggered_rules.append("R2D_HIGH_RECORD_ENTROPY")

    if not direct_review and not need_reassess:
        triggered_rules.append("R0_LOW_RISK_CONSISTENT_ACCEPT")
        return {
            "record_id": record_id,
            "model_version": model_version,
            "initial_prediction": NAMES[pred0],
            "initial_probabilities": {NAMES[i]: round(float(p_init[i]), 6) for i in range(5)},
            "initial_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
            "initial_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
            "selected_action": "ACCEPT",
            "triggered_rules": triggered_rules,
            "warnings": warnings,
            "reassessment_tool": None,
            "reassessment_executed": False,
            "reassessment_result": None,
            "final_prediction": NAMES[pred0],
            "final_probabilities": {NAMES[i]: round(float(p_init[i]), 6) for i in range(5)},
            "final_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
            "final_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
            "final_action": "ACCEPT",
            "evidence": {
                "d_js_mean": round(d_js, 5),
                "delta_g1_mean": round(dg1, 5),
                "d_phys_q90_info": None if d_phys_q90 is None else round(float(d_phys_q90), 3),
                "d_wave_q90_info": None if d_wave_q90 is None else round(float(d_wave_q90), 3),
                "raw_shift_gating": False,
            },
        }

    if direct_review:
        return {
            "record_id": record_id,
            "model_version": model_version,
            "initial_prediction": NAMES[pred0],
            "initial_probabilities": {NAMES[i]: round(float(p_init[i]), 6) for i in range(5)},
            "initial_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
            "initial_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
            "selected_action": "HUMAN_REVIEW",
            "triggered_rules": triggered_rules,
            "warnings": warnings + ["ESCALATED_TO_HUMAN_REVIEW"],
            "reassessment_tool": None,
            "reassessment_executed": False,
            "reassessment_result": None,
            "final_prediction": NAMES[pred0],
            "final_probabilities": {NAMES[i]: round(float(p_init[i]), 6) for i in range(5)},
            "final_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
            "final_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
            "final_action": "HUMAN_REVIEW",
            "evidence": {
                "d_js_mean": round(d_js, 5),
                "delta_g1_mean": round(dg1, 5),
                "d_phys_q90_info": None if d_phys_q90 is None else round(float(d_phys_q90), 3),
                "d_wave_q90_info": None if d_wave_q90 is None else round(float(d_wave_q90), 3),
                "raw_shift_gating": False,
            },
        }

    # Execute actual physical reassessment tool (16-rev + 8-rev ICC log-odds evidence)
    if reassess_fn is None:
        triggered_rules.append("R3_REASSESS_TOOL_UNAVAILABLE_FALLBACK_REVIEW")
        return {
            "record_id": record_id,
            "model_version": model_version,
            "initial_prediction": NAMES[pred0],
            "initial_probabilities": {NAMES[i]: round(float(p_init[i]), 6) for i in range(5)},
            "initial_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
            "initial_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
            "selected_action": "REASSESS",
            "triggered_rules": triggered_rules,
            "warnings": warnings + ["REASSESS_TOOL_UNAVAILABLE"],
            "reassessment_tool": "phys_16rev_plus_8rev_icc_logodds",
            "reassessment_executed": False,
            "reassessment_result": None,
            "final_prediction": NAMES[pred0],
            "final_probabilities": {NAMES[i]: round(float(p_init[i]), 6) for i in range(5)},
            "final_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
            "final_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
            "final_action": "HUMAN_REVIEW",
            "evidence": {
                "d_js_mean": round(d_js, 5),
                "delta_g1_mean": round(dg1, 5),
                "d_phys_q90_info": None if d_phys_q90 is None else round(float(d_phys_q90), 3),
                "d_wave_q90_info": None if d_wave_q90 is None else round(float(d_wave_q90), 3),
                "raw_shift_gating": False,
            },
        }

    ra = reassess_fn()
    p_fin = np.asarray(ra["P_r_mean"], dtype=np.float64)
    p_fin_draws = np.asarray(ra["P_r_draws"], dtype=np.float64)
    risk_fin = compute_record_cost_and_risk(p_fin_draws, p_fin)
    h_fin = float(ra["H_r"])
    u_fin = float(ra["U_epi_r"])

    if risk_fin["R_acc_q90"] <= tau_accept and h_fin <= 0.65:
        fin_act = "ACCEPT"
        triggered_rules.append("R3_REASSESS_RESOLVED_TO_ACCEPT")
    else:
        fin_act = "HUMAN_REVIEW"
        triggered_rules.append("R3_REASSESS_STILL_UNCERTAIN_HUMAN_REVIEW")
        warnings.append("ESCALATED_AFTER_REASSESSMENT")

    return {
        "record_id": record_id,
        "model_version": model_version,
        "initial_prediction": NAMES[pred0],
        "initial_probabilities": {NAMES[i]: round(float(p_init[i]), 6) for i in range(5)},
        "initial_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
        "initial_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
        "selected_action": "REASSESS",
        "triggered_rules": triggered_rules,
        "warnings": warnings,
        "reassessment_tool": "phys_16rev_plus_8rev_icc_logodds",
        "reassessment_executed": True,
        "reassessment_result": {
            "predicted_class": NAMES[risk_fin["pred"]],
            "probabilities": {NAMES[i]: round(float(p_fin[i]), 6) for i in range(5)},
            "H_r": round(h_fin, 5),
            "U_epi_r": round(u_fin, 6),
            "R_acc": round(risk_fin["R_acc"], 4),
            "R_acc_q90": round(risk_fin["R_acc_q90"], 4),
        },
        "final_prediction": NAMES[risk_fin["pred"]],
        "final_probabilities": {NAMES[i]: round(float(p_fin[i]), 6) for i in range(5)},
        "final_uncertainty": {"H_r": round(h_fin, 5), "U_epi_r": round(u_fin, 6), "snr_q10": round(snr_q10, 4)},
        "final_risk": {"R_acc": round(risk_fin["R_acc"], 4), "R_acc_q90": round(risk_fin["R_acc_q90"], 4)},
        "final_action": fin_act,
        "evidence": {
            "d_js_mean": round(d_js, 5),
            "delta_g1_mean": round(dg1, 5),
            "d_phys_q90_info": None if d_phys_q90 is None else round(float(d_phys_q90), 3),
            "d_wave_q90_info": None if d_wave_q90 is None else round(float(d_wave_q90), 3),
            "raw_shift_gating": False,
        },
    }

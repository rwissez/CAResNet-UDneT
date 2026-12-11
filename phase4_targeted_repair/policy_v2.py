"""Phase 4 Task C: Conservative Reassessment & Waveform Consistency Guardrail Policy (v2.0.0).

Fixes the Phase 3 correlated-failure mode exposed at 50-55 Hz where shared Node C errors in
both 8-rev and 16-rev physics allowed false ACCEPT outcomes after reassessment.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np

P4_DIR = Path(__file__).resolve().parent
ROOT = P4_DIR.parent
for p in (str(ROOT), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from decision_024 import COST, C_REVIEW  # noqa: E402

C_REASSESS_ASSUMED = 0.25
NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")


def compute_record_cost_and_risk(p_r_draws: np.ndarray, p_r_mean: np.ndarray) -> dict[str, float]:
    pred = int(np.argmax(p_r_mean))
    r_acc = float((p_r_mean * COST[:, pred]).sum())
    draw_risks = (p_r_draws * COST[None, :, pred]).sum(axis=1)
    r_acc_q90 = float(np.quantile(draw_risks, 0.90))
    return {"pred": pred, "R_acc": r_acc, "R_acc_q90": r_acc_q90}


def default_policy_v2_config(
    tau_js_init: float = 0.20,
    tau_dg1_init: float = 0.25,
    tau_snr_q10: float = 1.50,
    tau_hr_accept: float = 0.45,
    tau_hr_post_accept: float = 0.55,
    tau_dg1_guard: float = 0.35,
    tau_js_post_guard: float = 0.35,
) -> dict:
    return {
        "policy_version": "phase4-policy-v2.0.0",
        "cost_assumption_note": "Assumed engineering cost matrix (COST, C_REVIEW=1.5, C_REASSESS=0.25)",
        "C_REVIEW": float(C_REVIEW),
        "C_REASSESS": float(C_REASSESS_ASSUMED),
        "COST_matrix": COST.tolist(),
        "tau_risk_accept": float(C_REVIEW),
        "tau_risk_escalate": 2.50,
        "tau_snr_q10": float(tau_snr_q10),
        "tau_js_init": float(tau_js_init),
        "tau_dg1_init": float(tau_dg1_init),
        "tau_hr_accept": float(tau_hr_accept),
        "tau_hr_post_accept": float(tau_hr_post_accept),
        "tau_dg1_guard": float(tau_dg1_guard),
        "tau_js_post_guard": float(tau_js_post_guard),
        "enable_g2_waveform_guardrail": True,
        "enable_post_disagreement_guardrail": True,
        "raw_shift_gating": False,
    }


def evaluate_policy_v2_for_record(
    record_id: str,
    model_version: str,
    init_stats: dict,
    policy_cfg: dict,
    reassess_fn: Callable[[], dict] | None = None,
) -> dict:
    """Execute conservative traceable v2 policy with G2-waveform & post-reassessment guardrails."""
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
    p_w5_mean = np.asarray(init_stats["P_w5_r_mean"], dtype=np.float64) if "P_w5_r_mean" in init_stats else None
    g1_w5 = float(p_w5_mean[[1, 2, 4]].sum()) if p_w5_mean is not None else None
    d_phys_q90 = init_stats.get("d_phys_q90")
    d_wave_q90 = init_stats.get("d_wave_q90")

    warnings = []
    if d_wave_q90 is not None and float(d_wave_q90) > 60.0:
        warnings.append("WAVEFORM_FEATURE_SHIFT_INFO_ONLY")
    if d_phys_q90 is not None and float(d_phys_q90) > 15.0:
        warnings.append("PHYSICS_FEATURE_SHIFT_INFO_ONLY")
    if d_js > policy_cfg["tau_js_init"] or dg1 > policy_cfg["tau_dg1_init"]:
        warnings.append("CROSS_BRANCH_DISAGREEMENT")
    if snr_q10 < policy_cfg["tau_snr_q10"]:
        warnings.append("LOW_LOGIT_MARGIN_SNR")
    if r_q90_0 > policy_cfg["tau_risk_accept"]:
        warnings.append("HIGH_EXPECTED_MISCLASSIFICATION_RISK")

    triggered_rules = []
    tau_accept = float(policy_cfg["tau_risk_accept"])
    tau_esc = float(policy_cfg["tau_risk_escalate"])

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
        if d_js > policy_cfg["tau_js_init"] or dg1 > policy_cfg["tau_dg1_init"]:
            need_reassess = True
            triggered_rules.append("R2C_BRANCH_DISAGREEMENT")
        if h_r0 > policy_cfg["tau_hr_accept"]:
            need_reassess = True
            triggered_rules.append("R2D_HIGH_RECORD_ENTROPY")

    base_ev = {
        "d_js_mean": round(d_js, 5),
        "delta_g1_mean": round(dg1, 5),
        "g1_w5_mean": None if g1_w5 is None else round(g1_w5, 5),
        "d_phys_q90_info": None if d_phys_q90 is None else round(float(d_phys_q90), 3),
        "d_wave_q90_info": None if d_wave_q90 is None else round(float(d_wave_q90), 3),
        "raw_shift_gating": False,
    }
    base_init = {
        "initial_prediction": NAMES[pred0],
        "initial_probabilities": {NAMES[i]: round(float(p_init[i]), 6) for i in range(5)},
        "initial_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
        "initial_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
    }

    if not direct_review and not need_reassess:
        triggered_rules.append("R0_LOW_RISK_CONSISTENT_ACCEPT")
        return {
            "record_id": record_id, "model_version": model_version, **base_init,
            "selected_action": "ACCEPT", "triggered_rules": triggered_rules, "warnings": warnings,
            "reassessment_tool": None, "reassessment_executed": False, "reassessment_result": None,
            "final_prediction": NAMES[pred0], "final_probabilities": base_init["initial_probabilities"],
            "final_uncertainty": base_init["initial_uncertainty"], "final_risk": base_init["initial_risk"],
            "final_action": "ACCEPT", "evidence": base_ev,
        }

    if direct_review or reassess_fn is None:
        return {
            "record_id": record_id, "model_version": model_version, **base_init,
            "selected_action": "HUMAN_REVIEW" if direct_review else "REASSESS",
            "triggered_rules": triggered_rules, "warnings": warnings + ["ESCALATED_TO_HUMAN_REVIEW"],
            "reassessment_tool": None if direct_review else "phys_16rev_repaired_plus_8rev_icc",
            "reassessment_executed": False, "reassessment_result": None,
            "final_prediction": NAMES[pred0], "final_probabilities": base_init["initial_probabilities"],
            "final_uncertainty": base_init["initial_uncertainty"], "final_risk": base_init["initial_risk"],
            "final_action": "HUMAN_REVIEW", "evidence": base_ev,
        }

    ra = reassess_fn()
    p_fin = np.asarray(ra["P_r_mean"], dtype=np.float64)
    p_fin_draws = np.asarray(ra["P_r_draws"], dtype=np.float64)
    risk_fin = compute_record_cost_and_risk(p_fin_draws, p_fin)
    h_fin = float(ra["H_r"])
    u_fin = float(ra["U_epi_r"])
    pred_f = risk_fin["pred"]

    # Guardrail 1: G2-waveform vs G1 coarse conflict check against frozen W5
    g1_fin = float(p_fin[[1, 2, 4]].sum())
    g2_guard_tripped = False
    post_js_tripped = False
    if policy_cfg.get("enable_g2_waveform_guardrail", True) and g1_w5 is not None:
        g1_pred_fin = pred_f in (1, 2, 4)
        w5_pred_cls = int(np.argmax(p_w5_mean))
        w5_strongly_g2 = (g1_w5 < 0.35) or (w5_pred_cls in (0, 3) and abs(g1_fin - g1_w5) > policy_cfg["tau_dg1_guard"])
        if g1_pred_fin and w5_strongly_g2:
            g2_guard_tripped = True
            triggered_rules.append("G1_BLOCK_ACCEPT_G2_WAVEFORM_CONFLICT")
            warnings.append("G2_WAVEFORM_GUARDRAIL_TRIPPED")

    # Guardrail 2: Unresolved cross-branch divergence after reassessment (JS between final posterior and W5)
    if policy_cfg.get("enable_post_disagreement_guardrail", True) and p_w5_mean is not None:
        pc = np.clip(p_fin, 1e-12, 1.0); pc /= pc.sum()
        qc = np.clip(p_w5_mean, 1e-12, 1.0); qc /= qc.sum()
        m_v = 0.5 * (pc + qc)
        js_post = float(0.5 * ((pc * (np.log(pc) - np.log(m_v))).sum() + (qc * (np.log(qc) - np.log(m_v))).sum()))
        dg1_post = abs(g1_fin - g1_w5)
        if dg1_post > policy_cfg["tau_dg1_guard"] and js_post > policy_cfg["tau_js_post_guard"]:
            post_js_tripped = True
            triggered_rules.append("G2_BLOCK_ACCEPT_POST_REASSESS_DISAGREEMENT")
            warnings.append("POST_REASSESS_CONFLICT")

    if (
        not g2_guard_tripped
        and not post_js_tripped
        and risk_fin["R_acc_q90"] <= tau_accept
        and h_fin <= float(policy_cfg["tau_hr_post_accept"])
    ):
        fin_act = "ACCEPT"
        triggered_rules.append("R3_REASSESS_RESOLVED_TO_ACCEPT")
    else:
        fin_act = "HUMAN_REVIEW"
        triggered_rules.append("R3_REASSESS_ESCALATED_TO_HUMAN_REVIEW")
        warnings.append("ESCALATED_AFTER_REASSESSMENT")

    ra_res = {
        "predicted_class": NAMES[pred_f],
        "probabilities": {NAMES[i]: round(float(p_fin[i]), 6) for i in range(5)},
        "H_r": round(h_fin, 5),
        "U_epi_r": round(u_fin, 6),
        "R_acc": round(risk_fin["R_acc"], 4),
        "R_acc_q90": round(risk_fin["R_acc_q90"], 4),
    }
    return {
        "record_id": record_id, "model_version": model_version, **base_init,
        "selected_action": "REASSESS", "triggered_rules": triggered_rules, "warnings": warnings,
        "reassessment_tool": "phys_16rev_repaired_plus_8rev_icc", "reassessment_executed": True, "reassessment_result": ra_res,
        "final_prediction": NAMES[pred_f], "final_probabilities": ra_res["probabilities"],
        "final_uncertainty": {"H_r": round(h_fin, 5), "U_epi_r": round(u_fin, 6), "snr_q10": round(snr_q10, 4)},
        "final_risk": {"R_acc": round(risk_fin["R_acc"], 4), "R_acc_q90": round(risk_fin["R_acc_q90"], 4)},
        "final_action": fin_act, "evidence": base_ev,
    }

# 10 — Diagnostic Agent Output Schema and Decision Policy Specification

**Audit Reference**: [record_aggregation.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/record_aggregation.py), [run_phase2_5.py#L905-L974](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/run_phase2_5.py#L905-L974), [e3_agent_interface_audit.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e3_agent_interface_audit.csv).

*Per Phase 2.5 authorization (§10, §12), the Agent is **NOT** implemented or deployed yet; this document specifies the validated read-only diagnostic interface and counterfactual policy.*

---

## 1. Window-Level & Recording-Level Output Interface Schema

Every diagnostic event outputs structured probabilistic, uncertainty, and shift telemetry rather than a bare softmax label:

### A. Window-Level Outputs (`i = 1..N_r`, `M = 30` epistemic draws)
- `P_mean[i, 0:5]`: Valid probability distribution ($\sum_c P_c = 1$) via partition-conserving `node_wise_no_bias` fusion.
- `y_pred[i]`: `argmax(P_mean[i])` in `{healthy, broken, missing_tooth, root_crack, wear}`.
- `H_pred[i]`, `U_epi[i]`, `SNR_z[i]`: Total entropy, epistemic mutual information (`hybrid_plus_mc`), and active-path logit SNR.
- `D_JS[i]`, `delta_g1[i]`: Jensen-Shannon divergence and coarse-group probability gap `|P_hier(G1) - P_W5(G1)|` against frozen `W_CAResNet`.
- `d_phys[i]`, `d_wave[i]`: Class-conditional Ledoit-Wolf Mahalanobis diagnostics (telemetry only).

### B. Recording-Level Outputs (Operating Target for Agent)
- `P_r_tail[0:5]`, `pred_base`, `R_acc`, `R_acc_q90`: From `tail_risk_aware` pooling (`alpha_tail = 0.20`) + `90th` quantile epistemic expected cost under `COST`.
- `P_r_lo[0:5]`, `pred_lo`, `R_lo`, `R_lo_q90`: From `icc_logodds_pool` multi-window reassessment pooling.
- `H_r`, `U_epi_r`, `snr_q10`, `d_js_mean`, `delta_g1_mean`, `s_shift_q90`. `[Directly supported by experimental evidence]`

---

## 2. Cost Matrix & Cost-Sensitive Three-Way Decision Rule

Using the asymmetric domain maintenance cost matrix `COST[true, pred]` ([024/decision_024.py#L22-L32](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/024/decision_024.py#L22-L32)) with severe missed-fault penalties (`Broken->Healthy = 10`, `Wear->Healthy = 12`, `Missing/RootCrack->Healthy = 8`, `Wear<->Broken = 5`) and operational intervention costs **`C_REVIEW = 1.5`**, **`C_REASSESS = 0.25`**:

1. **Guardrail (`HUMAN_REVIEW`)**: Escalate immediately if uncalibrated quantile exceeds extreme hard bound `s_shift_q90 > tau_shift` (or sensor fault), incurring `C_REVIEW = 1.5`.
2. **Targeted Physics/Multi-Window Reassessment (`REASSESS`)**: Invoke `icc_logodds_pool` (`+ C_REASSESS = 0.25`) iff cross-branch conflict or borderline epistemic margin holds:
   `(d_js_mean > tau_js) OR (delta_g1_mean > tau_dg1) OR (0.25 < R_acc_q90 <= tau_cost AND snr_q10 < 1.5)`
   Accept reassessed prediction `pred_lo` if `R_lo_q90 <= tau_cost`, else escalate to `HUMAN_REVIEW` (`cost = 1.75`).
3. **Standard Acceptance (`ACCEPT`)**: Accept `pred_base` iff `R_acc_q90 <= tau_cost (1.5)`; else `HUMAN_REVIEW`. `[Supported by mathematical derivation]`

---

## 3. Crucial Policy Revision Required Before Deployment

1. **Do NOT Use Uncalibrated `s_shift` as an Operational Rejection Gate**: E3 proved that `s_shift_q90 = 1.000` for **every** Condition-2 recording (`calib`, `test`, `test_ood`) because `SourceManifoldShiftDetector` detects *operating condition difference*, not *model error* (`d_wave` error AUROC `0.28–0.33`). An operational `s_shift` gate with `tau_shift < 1.0` would blindly send 100% of Condition-2 inputs to `HUMAN_REVIEW`! Replace `s_shift` in hard rejection rules with **`SNR_z` / `H_r` / `D_JS` / `R_acc_q90`** (`AUROC = 0.86–0.96`). `[Directly supported by experimental evidence]`
2. **Tighten Reassessment Triggers vs Cost Overhead**: With current `source_oof` 95th-percentile `tau_js = 0.1794`, 60% of `test` (`3/5`) and `test_ood` (`6/10`) files triggered `REASSESS` (`+0.15` to `+0.30` compute overhead) even though `always_accept` already had `0.000` error on `calib/test/test_ood`. Only genuine error cases like `B1_20.MAT` (`R_acc_q90 = 1.774 > 1.5`, `win_acc = 0.2795`) warrant intervention. `[Directly supported by experimental evidence]`

---

## 4. Evidence Required Before Implementing the Live Agent

1. Validation on untouched `40–55 Hz` external data + multi-specimen rig recordings providing real unseen-specimen recording failures (currently only `1/40` file fails, `B1_20.MAT`, making ROC/cost optimization noisy). `[Requires additional experiments]`
2. Empirical calibration of `tau_js`, `tau_dg1`, `tau_snr`, and `R_acc_q90` on genuine hard/erroneous recordings from an expanded validation fold rather than Condition-1 OOF quantiles alone. `[Requires additional experiments]`
3. Operational verification of an active reassessment action (e.g., acquiring a longer **16-revolution** angle-domain envelope window, not merely re-pooling identical `4096`-sample windows, so `C_reassess = 0.25` buys genuinely new physical information). `[Plausible but not yet experimentally validated]`

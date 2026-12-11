# 09 — Traceable Operational Diagnostic Policy

**Implementation**: [policy.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/policy.py), [model_bundle/policy_config.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/model_bundle/policy_config.json). **Trace Logs**: [local_40files_decisions.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/local_40files_decisions.json).

---

## 1. Decision Inputs, Validated Thresholds & Explicit Cost Assumptions (§10)

### Validated Trigger Signals (Fitted Strictly on `source_oof` + Cost Theory)
1. `R_acc_q90`: 90th-percentile epistemic Bayesian risk over `M = 128` parameter+MC draws under asymmetric `COST` matrix (`Broken->Healthy = 10`, `Wear->Healthy = 12`, `Missing/RootCrack->Healthy = 8`, `Wear<->Broken = 5`).
2. `snr_q10`: 10th-percentile hierarchical margin-to-std ratio along the predicted path (`tau_snr_q10 = 1.50`).
3. `H_r`: Recording predictive entropy (`tau_hr_accept = 0.45`).
4. `d_js_mean` & `delta_g1_mean`: Cross-branch JS divergence and G1 mass discrepancy against frozen `CAResNet` (`tau_js = 0.20`, `tau_dg1 = 0.2632` from `source_oof` quantiles).
5. **Banned Gating Signal (`raw_shift_gating = false`)**: Raw Mahalanobis `d_phys`, `d_wave`, and `s_shift` are emitted strictly as informational telemetry warnings (`WAVEFORM_FEATURE_SHIFT_INFO_ONLY` when `d_wave_q90 > 60`), **NEVER** as accept/review gates (since Phase 2.5 proved Condition-2 `s_shift` saturates at `1.0` with `0.28–0.33` error AUROC). `[Directly supported by experimental evidence]`

### Engineering Cost Assumptions vs Measured Repair Costs
- **`COST` Matrix, `C_REVIEW = 1.5`, and `C_REASSESS = 0.25`** are explicit **assumed engineering utility values** normalizing severe missed-fault penalties relative to inspection labor (`policy_config.json`), NOT empirical field maintenance invoices from wind-farm logs. `[Supported by mathematical derivation]`

---

## 2. Deterministic Traceable Decision Tree

1. **`R1_UNRESOLVABLE_SEVERE_RISK_AND_ENTROPY` -> Direct `HUMAN_REVIEW`**: Triggered if initial $R_{\text{acc}, q90} > 2.50$ AND $H_r > 0.85$.
2. **`R2` Triggers -> Execute `REASSESS` (`phys_16rev_plus_8rev_icc_logodds`, `+0.25` cost)**:
   - `R2A_RISK_Q90_EXCEEDS_C_REVIEW`: $R_{\text{acc}, q90} > 1.50$
   - `R2B_LOW_MARGIN_SNR_Q10`: $\text{snr}_{q10} < 1.50$ AND $R_{\text{acc}, q90} > 0.35$
   - `R2C_BRANCH_DISAGREEMENT`: $\bar{D}_{\text{JS}} > 0.20$ OR $\bar{\Delta}_{g1} > 0.2632$
   - `R2D_HIGH_RECORD_ENTROPY`: $H_r > 0.45$
3. **`R3` Post-Reassessment Final Gate**:
   - **`R3_REASSESS_RESOLVED_TO_ACCEPT` -> `ACCEPT`** if $R_{\text{acc}, q90}^{\text{reassess}} \le 1.50$ AND $H_r^{\text{reassess}} \le 0.65$.
   - **`R3_REASSESS_STILL_UNCERTAIN_HUMAN_REVIEW` -> `HUMAN_REVIEW`** otherwise.
4. **`R0_LOW_RISK_CONSISTENT_ACCEPT` -> `ACCEPT`**: All metrics clean, skip reassessment (`0` overhead).

---

## 3. Concrete Trace Example (`W2_25.MAT`, `cli_example_W2_25.json`)

Running `cli.py` on completely unseen-label raw `W2_25.MAT` (`25 Hz`, `7,055` windows) produces a full traceable audit trail:
- **Initial (`V4` `tail_risk_aware`)**: `wear` (`P = 0.7194`, `broken = 0.2563`), `H_r = 0.6943`, `U_epi_r = 0.0330`, `snr_q10 = 0.3610`, `R_acc_q90 = 2.0940`.
- **Triggered Rules**: `["R2A_RISK_Q90_EXCEEDS_C_REVIEW", "R2B_LOW_MARGIN_SNR_Q10", "R2C_BRANCH_DISAGREEMENT", "R2D_HIGH_RECORD_ENTROPY"]` -> `selected_action = "REASSESS"`.
- **Executed Tool (`0.2987s`)**: `phys_16rev_plus_8rev_icc_logodds` -> `wear` (`P = 0.9415`, `broken = 0.0541`), `H_r = 0.2390`, `R_acc_q90 = 0.7646 <= 1.5`.
- **Final Outcome**: `R3_REASSESS_RESOLVED_TO_ACCEPT` -> `final_prediction = "wear"`, `final_action = "ACCEPT"`. `[Directly supported by experimental evidence]`

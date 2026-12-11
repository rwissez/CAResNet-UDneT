# Final Agent & Uncertainty Interface (`v2.0.0` + Adapter `v2.1.0`)

Verified against [inference_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/inference_v2.py), [windgear_backend_adapter.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/windgear_backend_adapter.py), and [verification_metrics.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/verification_metrics.json).

## 1. Strict Semantic Separation of Quantities

| Quantity | Symbol & Field | Mathematical Definition | Physical / Statistical Meaning |
|---|---|---|---|
| **Predictive Entropy** | $H$: `record_entropy_H_r`, `window_entropy_series` | $-\sum_{c=1}^5 \bar{p}_c \log \bar{p}_c$ | **Total predictive dispersion**; mixes epistemic & noise ambiguity; blind to extrapolation far into wrong half-space. |
| **Epistemic Mutual Info** | $U_{\text{epi}}$: `record_epistemic_mi_U_epi_r`, `window_epistemic_mi_series` | $H(\bar{p}) - \frac{1}{M}\sum_{m=1}^M H(p^{(m)})$ | **Parameter-induced disagreement** across `Hybrid CR1+FPNull` physics draws + locked `GAP+GMP` MC Dropout ($M=128$). |
| **Aleatoric Entropy** | `aleatoric_conditional_entropy_null: null` | **Intentionally `null`** | Non-identifiable under hard one-hot cross-entropy (`025-B` $\rho_{\text{epi,alea}}=0.9924$). |
| **Margin-Normalized Logit SNR** | `window_snr_z_series`, `window_snr_z_q10` | $\min_{e \in \text{path}(\hat{y})} |\mu_e| / \sqrt{\sigma_e^2 + 10^{-8}}$ | Epistemic boundary margin in parameter stds along active hierarchical path (dominant error detector: `all_40_55 AUROC=0.7586`). |
| **Branch Disagreement** | `d_js_mean`, `delta_g1_mean`, `g1_w5_mean` | $\text{JS}(\bar{p}, p_{W5})$ and $|G_1^{\text{hier}} - G_1^{W5}|$ | Empirical **cross-modal discrepancy** between CNN (`W5`) and hierarchical physics (`P`). |
| **Distribution Shift** | `d_phys_mahalanobis_q90_info`, `d_wave_mahalanobis_q90_info` | $\min_c \sqrt{(x-\mu_c)^\top \hat{\Sigma}_{\text{LW}}^{-1}(x-\mu_c)}$ | **Covariate feature distance** vs `source_oof` (informational only; `raw_shift_gating=False`). |

## 2. All 12 Required Output Components Confirmed

1. **Five-class probabilities**: `record_probabilities` & `window_predictions["probs"]` (`[N, 5]`, `[healthy, broken, missing_tooth, root_crack, wear]`).
2. **Predicted class**: `predicted_class` + `decision_evidence.initial_prediction / final_prediction`.
3. **Predictive entropy**: `predictive_uncertainty.record_entropy_H_r`, `window_entropy_mean`, `window_entropy_q90`, `window_entropy_series`.
4. **Epistemic mutual information**: `parameter_uncertainty.record_epistemic_mi_U_epi_r`, `window_epistemic_mi_mean`, `window_epistemic_mi_series`, `window_snr_z_q10`.
5. **Physical branch predictions**: `branch_comparison.physics_node_g1_coarse_prob`, `physics_node_missing_given_g1_prob`, `physics_node_wear_given_wb_prob`, `physics_g1_sub_probabilities`.
6. **Branch disagreement**: `branch_disagreement.d_js_mean`, `delta_g1_mean`, `g1_w5_mean` + `branch_comparison.w5_record_probabilities`.
7. **Signal-quality indicators**: `signal_quality` (`n_samples`, `sample_rate_hz`, `duration_sec`, `nan_inf_count`, `zero_variance_flag`, per-channel `rms`, `peak`, `std`, `crest_factor`, `near_peak_ratio`).
8. **Distribution-shift indicators**: `d_phys_mahalanobis_q90_info`, `d_wave_mahalanobis_q90_info`, `input_metadata.speed_regime_status`, warning `HIGH_SPEED_EXPERIMENTAL_REGIME` (`>35 Hz`).
9. **Window-level uncertainty**: `window_predictions` + `[N]` float arrays `window_entropy_series`, `window_epistemic_mi_series`, `window_snr_z_series`.
10. **Record-level aggregated uncertainty**: `record_entropy_H_r`, `record_epistemic_mi_U_epi_r`, `record_risk.expected_cost_R_acc`, `epistemic_q90_cost_R_acc_q90`.
11. **Triggered decision rules**: `decision_evidence.triggered_rules` (`R0`, `R1`, `R2A–R2D`, `G1_BLOCK_ACCEPT_G2_WAVEFORM_CONFLICT`, `G2_BLOCK_ACCEPT_POST_REASSESS_DISAGREEMENT`, `R3_REASSESS_*`).
12. **Final Agent action**: `agent_action` (`ACCEPT` | `HUMAN_REVIEW`; internal `REASSESS` executed automatically before final escalation/accept).

## 3. Temporally Correlated Window Aggregation Justification

Overlapping `4096/2048` windows share `50%` sample overlap and recording-level specimen/speed correlation ($N_{\text{eff}} \ll N_r$). Averaging window uncertainties independently shrinks epistemic spread artificially by $1/\sqrt{N_r}$. Our pipeline couples each draw $m \in \{1,\dots,128\}$ across all $N_r$ windows (`tail_risk_aware` on `P_r_draws` with $0.80 \cdot \text{mean} + 0.20 \cdot \text{worst-20\%}$ risk quantile; `0.5 * 8-rev + 0.5 * 16-rev` log-odds pooling during reassessment), preserving true parameter-level variance cleanly (`0/80` false accepts across all files).

## 4. Verified Real-Data Example Trace (`W2_25.MAT`, 25 Hz Cond 2)

From [output_W2_25_mat.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/examples/output_W2_25_mat.json):
- `signal_quality`: `14,450,688` samples (`301.056s`, `48 kHz`), `ch0 rms=66.43`, `ch1 rms=20.59`, `nan_inf=0`.
- `branch_comparison`: frozen `W5` alone predicted **`missing_tooth` (`0.6052`)**, while Physics G1 gave **`wear = 0.8021`** (`g1=0.9567`, `wear|wb=0.8442`).
- `decision_evidence`: Initial `wear (0.7005)`, `H_r=0.81486`, `snr_q10=0.3152`, `R_q90=2.1175` $\rightarrow$ triggered `R2A–D` (`REASSESS`) $\rightarrow$ repaired 16-rev resolved to **`wear (0.962946)`**, `H_r=0.16533`, `R_q90=0.4038` $\rightarrow$ **`agent_action = "ACCEPT"`**.

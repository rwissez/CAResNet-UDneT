# Diagnostic Agent Integration & Record-Level Aggregation Feasibility

Audited against [inference_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/inference_v2.py), [policy_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/policy_v2.py), [record_aggregation.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/record_aggregation.py), and [schema.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/inference_pkg/schema.py).

## 1. Existing `inference_v2.py` Signal-to-Agent Coverage Matrix

| Required Diagnostic Output (§7) | Current `InferenceReport` (`schema_v1.0.0`) Status | Retraining Needed? | Notes / Optional Zero-Retraining Upgrade |
|---|---|---|---|
| Five-class probability vector | **Yes**: `record_probabilities` (`5` classes) + `window_predictions["probs"]` | No | Exact same-draw average over calibrated hierarchical draws. |
| Predicted class | **Yes**: `predicted_class` + `decision_evidence.initial_prediction / final_prediction` | No | — |
| Predictive entropy | **Yes**: `predictive_uncertainty.record_entropy_H_r`, `window_entropy_mean/q90/series` | No | Total uncertainty $H$. |
| Epistemic uncertainty | **Yes**: `parameter_uncertainty.record_epistemic_mi_U_epi_r`, `window_epistemic_mi_series`, `window_snr_z_q10` | No | Combines `Hybrid CR1+FPNull` (8/16-rev physics) + locked `G2` MC Dropout. |
| Aleatoric uncertainty | **Explicitly `null`**: `predictive_uncertainty.aleatoric_conditional_entropy_null = None` | **Not supported** | Non-identifiable under one-hot CE (`025-B` $\rho = 0.9924$). Keep `null` honestly rather than emitting fake aleatoric decomposition. |
| Physical branch prediction | **Implicit / Missing explicit field** (`W5` `g1_w5_mean` is in `branch_disagreement`; pure-physics standalone probs not serialized separately) | **No (inference-only)** | Can be computed in `<1 ms` by forwarding cached 60-dim physics classifier (no extra model training needed) if frontend wants side-by-side display. |
| Distribution-shift indicators | **Yes**: `branch_disagreement.d_phys_mahalanobis_q90_info`, `d_wave_mahalanobis_q90_info`, `d_js_mean`, `delta_g1_mean`, `g1_w5_mean` + warning `HIGH_SPEED_EXPERIMENTAL_REGIME` | No | Informational shift telemetry (`raw_shift_gating = False`). |
| Window-level & Record-level uncertainty | **Yes**: per-window arrays + record summaries | No | — |

## 2. Mathematically Justified Record-Level Aggregation Under Overlapping Windows

Continuous 4096-sample windows with `stride=2048` overlap by **50%**, and consecutive windows share identical operating condition and gear specimen state (strong intraclass correlation, $N_{\text{eff,ICC}} \ll N_r$). Two mistakes occur if windows are treated naively:
1. **Multiplying/averaging window uncertainties independently ($H_{\text{mean}}$ or independent Bayes rule)** ignores shared parameter draw $\theta^{(m)}$, severely underestimating recording epistemic uncertainty and producing overconfident `ACCEPT`s.
2. **Pure unweighted window averaging** dilutes localized incipient fault bursts appearing in ~15–20% of revolutions.

`record_aggregation.py` + `inference_v2.py` resolve both cleanly using **two coherent same-draw mechanisms** (zero retraining required):
- **Initial Tail-Risk-Aware Same-Draw Pooling (`P_r_draws`)**:
  For each parameter/MC realization $m \in \{1,\dots,128\}$, keep one fixed parameter draw across all $N_r$ windows, compute worst-quintile window mask $\mathcal{T} = \{n : \min_a (\bar{P}_n^\top C_{:,a}) \ge Q_{0.80}\}$, and aggregate within draw $m$:
  $$P_r^{(m)} = 0.80 \cdot \frac{1}{N_r}\sum_{n=1}^{N_r} P_n^{(m)} + 0.20 \cdot \frac{1}{|\mathcal{T}|}\sum_{n \in \mathcal{T}} P_n^{(m)}, \quad \bar{P}_r = \frac{1}{M}\sum_{m=1}^M P_r^{(m)}.$$
  Because parameter draw $m$ is coupled across all windows, $H(\bar{P}_r) - \mathbb{E}_m[H(P_r^{(m)})]$ measures true **shared-parameter recording epistemic MI** without $1/N_r$ independence shrinkage, and $R_{\text{acc}, q90} = Q_{0.90}\big(\sum_c P_{r,c}^{(m)} \text{COST}[c, \hat{y}_r]\big)$ bounds worst-decile risk.
- **Reassessment Pooling (`phys_16rev_repaired_plus_8rev_icc`)**:
  When `R2A–R2D` triggers, average per-draw node logits in log-odds space (`0.5 * mean_n(z_8rev^(m) / T_8) + 0.5 * mean_s(z_16rev^(m) / T_16)`) before applying the hierarchical factorization — respecting ICC stationarity while injecting genuine 16-rev finer order-resolution evidence.

## 3. Complete Agent Decision Contract (`ACCEPT` / `REASSESS` / `HUMAN_REVIEW`)

`evaluate_policy_v2_for_record` in `policy_v2.py` / `inference_v2.py` already satisfies all 6 required decision fields:
1. **`predicted_class`**: `initial_prediction` and `final_prediction`
2. **`record_probabilities`**: calibrated 5-class simplex (`initial_probabilities`, `reassessment_result.probabilities`, `final_probabilities`)
3. **`uncertainty_indicators`**: `H_r`, `U_epi_r`, `snr_q10`, plus `R_acc` and `R_acc_q90`
4. **`decision_evidence`**: `branch_disagreement` (`d_js_mean`, `delta_g1_mean`, `g1_w5_mean`, `d_phys_q90_info`, `d_wave_q90_info`) & `reassessment_result`
5. **`triggered_rules`**: e.g. `R0_LOW_RISK_CONSISTENT_ACCEPT`, `R1_UNRESOLVABLE_SEVERE_RISK_AND_ENTROPY`, `R2A–R2D`, `G1_BLOCK_ACCEPT_G2_WAVEFORM_CONFLICT`, `G2_BLOCK_ACCEPT_POST_REASSESS_DISAGREEMENT`, `R3_REASSESS_*`
6. **`agent_action`**: `ACCEPT` / `HUMAN_REVIEW` (with internal `selected_action = "REASSESS"` executed automatically when triggered; zero-false-accept `0/80` verified across all `40` dev + `40` `40–55 Hz` files).

**Frontend Integration Summary**: Everything in §§1–3 already runs cleanly via [inference_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/inference_v2.py) (`model_bundle_v2/`) with **zero model retraining** and backward-compatible `schema_version = "1.0.0"`. Only minor optional JSON enrichment (adding standalone physics-branch 5-class probabilities into `decision_evidence` if UI side-by-side display requires it) remains if desired.

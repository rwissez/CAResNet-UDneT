# Task C: Repaired 16-Revolution Reassessment and Policy v2 Guardrails

Source artifacts: [policy_v2.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/policy_v2.py), [task_c_reassessment_policy.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/task_c_reassessment_policy.csv), [r5_per_record_decisions_80files.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r5_per_record_decisions_80files.json).

## 1. Phase 3 Failure Mechanism Addressed

In Phase 3 (`P0_Phase3_R0_PolicyV1`), both the 8-rev initial model and 16-rev reassessment tool used `All60` Node C. At `50–55 Hz`, correlated Node C failures on 4 records (`R2_55.MAT`, `R1_50.MAT`, `N1_55.MAT`, `R1_55.MAT`) artificially deflated `R_acc_q90 <= 1.5` and `H_r <= 0.65`, letting wrong predictions pass reassessment into `4` false `ACCEPT`s (`4/17 = 23.53%` accepted error rate on `all_40_55`, `mean_cost = 1.4062`).

## 2. Policy v2 (`R5`) Repairs

1. **Repaired 16-Rev Reassessment Model**: Replace `All60` + `Linear` inside 16-rev physics with `A2b_Dimless58` Node C + `B4_TanhShrink_k05` WB SpeedProj (`calibration_v2.json` fitted on `calib` 16-rev segments).
2. **`G1_BLOCK_ACCEPT_G2_WAVEFORM_CONFLICT`**: If post-reassessment prediction falls in `G1` (`broken/missing_tooth/wear`), block `ACCEPT` and escalate to `HUMAN_REVIEW` whenever frozen `W5` favors `G2` (`g1_w5 < 0.35` or `argmax(P_w5) in {0, 3}` with `|G1_fin - G1_w5| > 0.35`).
3. **`G2_BLOCK_ACCEPT_POST_REASSESS_DISAGREEMENT`**: Block `ACCEPT` after reassessment when residual branch JS divergence exceeds `0.35` and `|G1_fin - G1_w5| > 0.35`, plus tighter post-reassessment entropy (`tau_hr_post_accept = 0.55` vs Phase 3 `0.65`) and `raw_shift_gating = False`.

## 3. Policy Ablation Across All 80 Records (`40` Dev + `40` at `40–55 Hz`)

| Policy Mode | Eval Group (`N`) | Init File Acc | Final Pred Acc | Effective Acc | Reassess Rate | Accept Cov | Human Review | False ACCEPT | Mean Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P0_Phase3_R0_PolicyV1` | `dev_20_35_all40` (`40`) | 97.50% | 100.0% | 100.0% | 60.0% | 87.50% | 12.50% | **0** | 0.3375 |
| `P0_Phase3_R0_PolicyV1` | `all_40_55` (`40`) | 72.50% | 72.50% | 90.00% | 77.50% | 42.50% | 57.50% | **4** | 1.4062 |
| `P1_Phase3_R0_GuardrailV2` | `all_40_55` (`40`) | 72.50% | 72.50% | 95.00% | 77.50% | 37.50% | 62.50% | **2** | 1.3313 |
| `P2_Repaired_R4_PolicyV1` | `dev_20_35_all40` (`40`) | **100.0%** | 100.0% | 100.0% | 67.50% | **95.00%** | 5.00% | **0** | **0.2437** |
| `P2_Repaired_R4_PolicyV1` | `all_40_55` (`40`) | **87.50%** | **87.50%** | **100.0%** | 80.00% | **50.00%** | 50.00% | **0** | **0.9500** |
| **`P3_Repaired_R4_GuardrailV2_R5`** | `dev_20_35_all40` (`40`) | **100.0%** | 100.0% | 100.0% | 72.50% | 85.00% | 15.00% | **0** | 0.4062 |
| **`P3_Repaired_R4_GuardrailV2_R5`** | `all_40_55` (`40`) | **87.50%** | **87.50%** | **100.0%** | 80.00% | 45.00% | 55.00% | **0** | 1.0250 |

## 4. Resolution of the 4 Previously False-Accepted Phase 3 Records

In `P3_Repaired_R4_GuardrailV2_R5` ([r5_per_record_decisions_80files.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r5_per_record_decisions_80files.json)):
- `R2_55.MAT`: Corrected to `root_crack` (`init` and `fin`), escalated cleanly via `REASSESS -> HUMAN_REVIEW` (`H_r0=0.94349`, `R_q90_0=2.4721`).
- `R1_50.MAT`: Corrected to `root_crack`, caught directly by `R1_UNRESOLVABLE_SEVERE_RISK_AND_ENTROPY` (`H_r0=1.28824`, `R_q90_0=2.9038`) -> `HUMAN_REVIEW`.
- `N1_55.MAT`: Corrected to `healthy`, caught directly by `R1_UNRESOLVABLE_SEVERE_RISK_AND_ENTROPY` (`H_r0=1.18977`, `R_q90_0=6.8187`) -> `HUMAN_REVIEW`.
- `R1_55.MAT`: Still misclassified at window/record level (`wear`), caught directly by `R1_UNRESOLVABLE_SEVERE_RISK_AND_ENTROPY` (`H_r0=1.36400`, `R_q90_0=3.1179`) -> `HUMAN_REVIEW`.
- Across all `80` records (`dev_20_35_all40` + `all_40_55`), **false `ACCEPT` count = `0`** (`effective_acc = 100%`). Notice `P2` vs `P3`: because repaired `R4` + repaired `16-rev` already eliminated the 4 false accepts, adding conservative `G1`/`G2` guardrails (`P3`) adds structural safety against future waveform/physics conflicts at a modest coverage cost (`95% -> 85%` on `20–35 Hz`, `50% -> 45%` on `40–55 Hz`; `W2_20`, `B2_25`, `B2_30`, `B2_35`, `W2_30`, `W2_35`, `W2_45`, `B2_50`, `B2_55` escalated conservatively).

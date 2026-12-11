# Final Architecture for Presentation (`Hier-SOIP` v2.0.0)

Source data: [FINAL_RESULTS_SUMMARY.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/FINAL_RESULTS_SUMMARY.csv), [r0_to_r5_per_speed.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r0_to_r5_per_speed.csv), [task_c_reassessment_policy.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/task_c_reassessment_policy.csv), [handover_audit_metrics.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/handover_audit_metrics.json).

## 1. Architecture & Decision Flow Diagrams

```mermaid
flowchart LR
    Raw["Raw 2-Ch Vibration + speed_hz"] --> Win["4096-pt Windows (stride 2048)"]
    Raw --> Angle8["Centered 8-Rev Order Physics (60-dim)"]
    Win --> CNN["Frozen CAResNet + GAP+GMP G2 Head (Locked MC Dropout, M=128)"]
    Angle8 --> PhysNodes["Repaired Hier-Phys Nodes (Hybrid CR1+FPNull, M=128)"]
    PhysNodes --> Factor["Draw-by-Draw Node-Calibrated Fusion (T_calib)"]
    CNN --> Factor
    Factor --> Agg["Tail-Risk Record Aggregation (P_r, H_r, U_epi_r, SNR_q10, R_q90)"]
    Agg --> Pol{"Policy v2 Guardrails"}
    Pol -- "R0: Low Risk & Margin" --> Acc["ACCEPT"]
    Pol -- "R1: Severe Risk & Entropy" --> HR["HUMAN_REVIEW"]
    Pol -- "R2A-D: Ambiguous / Disagreement" --> Re16["16-Rev Repaired Physics + W5 G1/G2 Guardrails"]
    Re16 -- "Safe (R_q90<=1.5, H<=0.55, No Conflict)" --> Acc
    Re16 -- "Residual Conflict or Risk" --> HR
```

```mermaid
flowchart TD
    Root["All Samples"] --> NodeC["Node C: A2b_Dimless58 (No SpeedProj)"]
    NodeC -- "G2: 1 - g1" --> HeadG2["GAP+GMP Locked MC: z_g2 / T_g2"]
    HeadG2 -- "1 - q2" --> H["Healthy (0)"]
    HeadG2 -- "q2" --> RC["Root Crack (3)"]
    NodeC -- "G1: g1" --> NodeM["Node M: Order48"]
    NodeM -- "qm" --> MT["Missing Tooth (2)"]
    NodeM -- "1 - qm" --> NodeW["Node W: Order48 + B4_TanhShrink_k05"]
    NodeW -- "1 - qw" --> BT["Broken Tooth (1)"]
    NodeW -- "qw" --> WR["Wear (4)"]
```

## 2. Phase 3 (`R0_Phase3_V4`) vs Phase 4 (`R4_Combined_Joint_Unc`) Summary

| Split (Governance Role) | Metric | `R0_Phase3_V4` | `R1_NodeC_Repair_Only` | **`R4_Combined_Joint_Unc`** | `Delta (R4 vs R0)` |
|---|---|---:|---:|---:|---|
| `test` (`25 Hz`, read-only) | Acc (`Files`, 95% CI) | **96.52%** (`5/5`) | 94.03% (`5/5`) | 94.14% (`5/5`, `[0.893, 0.988]`) | -2.38 pp |
| `test_ood` (`30–35 Hz`, read-only) | Acc (`Files`, 95% CI) | **94.72%** (`10/10`) | 93.71% (`10/10`) | 93.18% (`10/10`, `[0.858, 0.990]`) | -1.54 pp |
| `cond1_40_55` (`40–55 Hz`, repair bench) | Acc (`Files`, 95% CI) | 64.44% (`14/20`) | 83.54% (`19/20`) | **85.34%** (`20/20`, `[0.782, 0.911]`) | **+20.90 pp** (`[+8.8, +34.8]`) |
| `cond2_40_55` (`40–55 Hz`, repair bench) | Acc (`Files`, 95% CI) | 69.15% (`15/20`) | **77.39%** (`18/20`) | 74.99% (`15/20`, `[0.651, 0.846]`) | +5.84 pp |
| **`all_40_55` (`40` files, repair bench)** | **Acc (`Macro-F1`, `Files`)** | 66.80% (`0.6757`, `29/40`) | **80.45%** (`0.8133`, `37/40`) | **80.15%** (`0.8093`, `35/40`) | **+13.35 pp** (`[+3.8, +23.2]`) |
| `all_40_55` Per-Class Recalls | `Healthy / Crack / Broken / Miss / Wear` | `56.7 / 33.4 / 80.2 / 84.6 / 79.9%` | `77.5 / 81.1 / 80.0 / 84.6 / 79.1%` | **`78.0 / 82.0 / 93.2 / 83.5 / 64.0%`** | `Healthy +21.3, Crack +48.6, Broken +13.1, Wear -15.8 pp` |
| `all_40_55` Calibration & Uncertainty | `NLL / ECE / Brier` | 0.8190 / 0.0999 / 0.4539 | **0.5083 / 0.0242 / 0.2793** | 0.5321 / 0.0284 / 0.2920 | NLL `-35%`, ECE `-72%` |
| `all_40_55` Error Detection | `AUROC(Ent / Epi / SNR_z) \| AURC / Risk@80` | `0.759 / 0.750 / 0.707 \| 0.175 / 0.297` | `0.784 / 0.776 / 0.789 \| 0.071 / 0.136` | `0.738 / 0.746 / 0.759 \| 0.084 / 0.142` | `AURC -52%`, `Risk@80 -52%` |

## 3. Speed-Specific Accuracy Trajectory (`40 -> 55 Hz`, `R0` vs `R4`)

- `Cond 1` (`40 / 45 / 50 / 55 Hz`): `R0` `89.59% -> 61.47% -> 57.70% -> 49.17%` (`14/20` files) $\rightarrow$ `R4` **`92.42% -> 93.26% -> 85.13% -> 70.50%`** (`20/20` files).
- `Cond 2` (`40 / 45 / 50 / 55 Hz`): `R0` `84.48% -> 75.48% -> 62.44% -> 53.73%` (`15/20` files) $\rightarrow$ `R4` `79.30% -> 83.55% -> 74.69% -> 62.05%` (`15/20` files).

## 4. Key Ablation & Agent Takeaways

1. **Classification**: `A2b_Dimless58` Node C is responsible for almost the entire high-speed accuracy recovery (`+13.65 pp` over `R0`, `+39,757` net windows corrected); `B4_TanhShrink_k05` rescues `50–55 Hz` Broken recall (`80.16% -> 93.25%`) at the cost of Condition-2 Wear recall (`62.26% -> 38.80%`). `A4_WaveSoft` overfits Condition-1 `20–35 Hz` (`NLL 4.52` at `40–55 Hz`).
2. **Uncertainty**: Without `Hybrid CR1+FPNull`, `R4_WaveMC_Only` drops to `AUROC(SNR_z) = 0.5104` on `40–55 Hz`.
3. **Agent Safety (`40–55 Hz`)**: Policy v2 (`P3`) achieves **`0` false accepts across all 80 records** (`40–55 Hz` false accepts `4 -> 0`, coverage `42.5% -> 45.0%`, accepted-set accuracy `76.47% -> 100.0%`, mean cost `1.4062 -> 1.0250`), dominating Phase 3 cleanly across every matched coverage point (`35%–75%`).

## 5. Honest Validation Boundary & Limitations

- `40–55 Hz` was previously inspected during Phase 3 failure analysis; therefore all Phase 4 metrics on `40–55 Hz` represent a **repair-evaluation benchmark**, NOT independent untouched confirmatory validation.
- All experiments use single-rig BJUT WT-Planetary data (`48 kHz`). External parallel-shaft benchmarks such as `MCC5-THU` (`12.8 kHz`) are physically incompatible with the fixed order/envelope extractor.

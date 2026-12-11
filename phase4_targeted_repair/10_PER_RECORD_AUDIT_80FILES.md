# Record-Level Audit Across All 80 WT-Planetary Files (`R5`)

Source artifact: [r5_per_record_decisions_80files.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r5_per_record_decisions_80files.json).

## 1. Aggregate Record-Level Results (`P3_Repaired_R4_GuardrailV2_R5`)

| Cohort | Files | Init Pred Correct | Final Pred Correct | `ACCEPT` Count (`Cov`) | `HUMAN_REVIEW` Count (`Rate`) | False `ACCEPT` Count | Effective Safe Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `source_oof` (`20–35 Hz` Cond 1) | 20 | 20/20 | 20/20 | 20 (`100%`) | 0 (`0%`) | **0** | 100.0% |
| `calib` (`20 Hz` Cond 2) | 5 | 5/5 | 5/5 | 4 (`80%`) | 1 (`20%`: `W2_20`) | **0** | 100.0% |
| `test` (`25 Hz` Cond 2) | 5 | 5/5 | 5/5 | 4 (`80%`) | 1 (`20%`: `B2_25`) | **0** | 100.0% |
| `test_ood` (`30–35 Hz` Cond 2) | 10 | 10/10 | 10/10 | 6 (`60%`) | 4 (`40%`: `B2_30, B2_35, W2_30, W2_35`) | **0** | 100.0% |
| `cond1_40_55` (`40–55 Hz` Cond 1) | 20 | 19/20 | 19/20 | 11 (`55%`) | 9 (`45%`) | **0** | 100.0% |
| `cond2_40_55` (`40–55 Hz` Cond 2) | 20 | 16/20 | 16/20 | 7 (`35%`) | 13 (`65%`) | **0** | 100.0% |
| **Total Across All 80 Files** | **80** | **75/80** | **75/80** | **52 (`65.0%`)** | **28 (`35.0%`)** | **0** | **100.0%** |

## 2. Spotlight Records Verified Directly

| Record | Split | True Class | Phase 4 `R5` Pred (`Init -> Fin`) | Action (`Sel -> Fin`) | `H_r0` / `R_q90_0` | Outcome & Notes |
|---|---|---|---|---|---:|---|
| `B1_20.MAT` | `source_oof` | `broken` | `broken -> broken` | `REASSESS -> ACCEPT` | 0.702 / 1.655 | Resolved cleanly by repaired 16-rev reassessment. |
| `W2_25.MAT` | `test` | `wear` | `wear -> wear` | `REASSESS -> ACCEPT` | 0.817 / 2.127 | Resolved cleanly (also verified live CLI: `22.48s`). |
| `R2_45.MAT` | `cond2_40_55` | `root_crack` | `root_crack -> root_crack` | `REASSESS -> ACCEPT` | 0.685 / 1.543 | Repaired from Phase 3 failure (also verified live CLI: `21.45s`). |
| `R2_55.MAT` | `cond2_40_55` | `root_crack` | `root_crack -> root_crack` | `REASSESS -> HUMAN_REVIEW` | 0.943 / 2.472 | Former Phase 3 false ACCEPT; now predicted right & safely escalated. |
| `R1_50.MAT` | `cond1_40_55` | `root_crack` | `root_crack -> root_crack` | `HUMAN_REVIEW -> HUMAN_REVIEW` | 1.288 / 2.904 | Former Phase 3 false ACCEPT; caught by `R1` severe risk + entropy. |
| `N1_55.MAT` | `cond1_40_55` | `healthy` | `healthy -> healthy` | `HUMAN_REVIEW -> HUMAN_REVIEW` | 1.190 / 6.819 | Former Phase 3 false ACCEPT; caught by `R1` severe risk + entropy. |
| `R1_55.MAT` | `cond1_40_55` | `root_crack` | `wear -> wear` | `HUMAN_REVIEW -> HUMAN_REVIEW` | 1.364 / 3.118 | Only missed Cond-1 file at window/file pred; safely caught by `R1`. |
| `W2_40/50/55` | `cond2_40_55` | `wear` | `broken -> broken` | `REASSESS -> HUMAN_REVIEW` | — | Three Condition-2 Wear->Broken files; all 3 blocked from ACCEPT. |
| `M2_55.MAT` | `cond2_40_55` | `missing_tooth` | `broken -> broken` | `REASSESS -> HUMAN_REVIEW` | — | High-speed 55 Hz Cond-2 Missing->Broken; safely blocked from ACCEPT. |

Notice that on `dev_20_35_all40`, `R5` achieves **40/40 (`100%`) raw record accuracy** and `0` false ACCEPTs; on `40–55 Hz`, `R5` achieves `35/40` (`87.5%`) raw record accuracy (`19/20` Cond 1, `16/20` Cond 2) and **`0/40` false ACCEPTs** (`18/18` auto-accepted files are 100% correct, and all `5/5` wrong record predictions go to `HUMAN_REVIEW`).

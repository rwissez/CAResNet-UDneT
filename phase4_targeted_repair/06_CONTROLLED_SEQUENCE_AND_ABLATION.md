# Controlled Progression (`R0–R5`) and Final Ablation Table

Source artifacts: [final_ablation_table.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/final_ablation_table.csv), [r0_to_r5_results.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r0_to_r5_results.csv), [r0_to_r5_per_speed.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r0_to_r5_per_speed.csv), [r0_to_r5_confusions.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r0_to_r5_confusions.json).

## 1. Controlled Ablation Summary (`20–35 Hz` Dev & `40–55 Hz` Repair Benchmark)

| Stage / Model | `source_oof` Acc (`F1`) | `test` Acc (`Files`) | `test_ood` Acc (`Files`) | `cond1_40_55` Acc (`Files`) | `cond2_40_55` Acc (`Files`) | `all_40_55` Acc (`Files`) | `all_40_55` NLL / ECE | `all_40_55` `AUROC(SNR_z)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_W_CAResNet` | 97.24% | 64.99% (`3/5`) | 59.20% (`6/10`) | 68.82% (`15/20`) | 63.08% (`13/20`) | 65.95% (`28/40`) | 4.1853 / 0.3118 | — |
| `B1_Phys_All60_5cls` | 95.02% | 65.32% (`3/5`) | 69.27% (`7/10`) | — | — | — | — | — |
| `B3_RefConfAdaptive` | **99.12%** | 70.38% (`4/5`) | 65.98% (`6/10`) | — | — | — | — | — |
| `024_E2b` | 95.93% | 85.34% (`4/5`) | 89.33% (`9/10`) | — | — | — | — | — |
| `027_GAPGMP_D2` | 95.00% | 86.81% (`4/5`) | 89.71% (`9/10`) | — | — | — | — | — |
| `R0_Phase3_V4` | 94.07% | **96.52%** (`5/5`) | **94.72%** (`10/10`) | 64.44% (`14/20`) | 69.15% (`15/20`) | 66.80% (`29/40`) | 0.8190 / 0.0999 | 0.7072 |
| `R1_NodeC_Repair_Only` | 96.89% | 94.03% (`5/5`) | 93.71% (`10/10`) | 83.54% (`19/20`) | **77.39%** (`18/20`) | **80.45%** (`37/40`) | **0.5083 / 0.0242** | **0.7886** |
| `R2_SpeedProj_Repair_Only` | 94.26% | 96.61% (`5/5`) | 94.21% (`10/10`) | 66.24% (`14/20`) | 66.98% (`13/20`) | 66.62% (`27/40`) | 0.8428 / 0.1037 | 0.7374 |
| `R3_Combined_Det` | 96.90% | 94.11% (`5/5`) | 93.16% (`10/10`) | 84.80% (`20/20`) | 74.08% (`16/20`) | 79.43% (`36/40`) | 0.6069 / 0.0626 | 0.7535 |
| **`R4_Combined_Joint_Unc`** | 97.00% | 94.14% (`5/5`) | 93.18% (`10/10`) | **85.34%** (`20/20`) | 74.99% (`15/20`) | 80.15% (`35/40`) | 0.5321 / 0.0284 | 0.7586 |
| `R4_SoftWave_Joint_Unc` | 97.52% | 93.86% (`5/5`) | 88.61% (`10/10`) | 74.81% (`16/20`) | 67.38% (`13/20`) | 71.09% (`29/40`) | 4.5152 / 0.1713 | 0.6959 |

## 2. Per-Speed Breakdown (`40–55 Hz`: `R0` vs `R1` vs `R4`)

| Slice | `R0_Phase3_V4` Acc (`Files`) | `R1_NodeC_Repair_Only` Acc (`Files`) | `R4_Combined_Joint_Unc` Acc (`Files`) |
|---|---:|---:|---:|
| `cond1_40Hz` | 89.59% (`5/5`) | **92.99%** (`5/5`) | 92.42% (`5/5`) |
| `cond1_45Hz` | 61.47% (`3/5`) | 91.11% (`5/5`) | **93.26%** (`5/5`) |
| `cond1_50Hz` | 57.70% (`3/5`) | 81.73% (`5/5`) | **85.13%** (`5/5`) |
| `cond1_55Hz` | 49.17% (`3/5`) | 68.26% (`4/5`) | **70.50%** (`5/5`) |
| `cond2_40Hz` | **84.48%** (`4/5`) | 81.41% (`4/5`) | 79.30% (`4/5`) |
| `cond2_45Hz` | 75.48% (`4/5`) | **86.40%** (`5/5`) | 83.55% (`4/5`) |
| `cond2_50Hz` | 62.44% (`4/5`) | **76.64%** (`5/5`) | 74.69% (`4/5`) |
| `cond2_55Hz` | 53.73% (`3/5`) | **64.66%** (`4/5`) | 62.05% (`3/5`) |

## 3. Paired Cluster Bootstrap Significance (`R4` vs `R0`)

- `all_40_55`: `+13.35 pp` window acc (`delta_vs_R0_ci95 = [+0.0382, +0.2318]`), strictly positive 95% cluster bootstrap interval across 40 files.
- `cond1_40_55`: `+20.90 pp` window acc (`delta_vs_R0_ci95 = [+0.0877, +0.3477]`), improving file accuracy from `14/20` to `20/20`.
- `cond2_40_55`: `+5.84 pp` window acc (`delta_vs_R0_ci95 = [-0.0616, +0.1926]`), with Broken recall up `+12.02 pp` (`81.06% -> 93.08%`) and Wear recall down `-23.46 pp` (`62.26% -> 38.80%`).
- `test` (`25 Hz` Cond 2): `-2.38 pp` (`[-0.0480, -0.0025]`, `5/5` files preserved); `test_ood` (`30/35 Hz` Cond 2): `-1.54 pp` (`[-0.0269, -0.0055]`, `10/10` files preserved).

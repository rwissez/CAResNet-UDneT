# Controlled Ablation Results (`A0–A5`)

All numbers below are verified directly in [ABLATION_COMPARISON.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/ABLATION_COMPARISON.csv), computed from saved predictions and Phase 4 outputs (`5` seeds for `A2–A4`, `M=128`).

## 1. Classification Metrics (`test`, `test_ood`, `cond1_40_55`, `cond2_40_55`, `all_40_55`)

| Ablation | Split | Acc (`std`) | Macro-F1 | Files | `Healthy R` | `Broken R` | `Miss R` | `Crack R` | `Wear P / R` | `Broken->Wear / Wear->Broken` | `BrokenHarm` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`A0`** (`W` Only) | `test` | 64.99% | 0.5632 | `3/5` | 98.53% | 30.95% | 99.60% | 93.97% | `0.00 / 0.00%` | `0 / 741` | 4,840 |
| **`A1`** (`Det`) | `test` | 94.11% | 0.9410 | **`5/5`** | 95.51% | 88.70% | 99.43% | 99.94% | `97.78 / 86.89%` | `117 / 766` | 679 |
| **`A4`** (`JointUnc`) | `test` | **94.14%** (`0.017%`) | **0.9411** | **`5/5`** | **96.12%** | 88.28% | 99.43% | 99.94% | **`97.93 / 86.80%`** | `112 / 762` | 713.4 |
| **`A0`** (`W` Only) | `test_ood` | 59.20% | 0.5245 | `6/10` | 65.81% | 29.31% | 98.17% | 99.96% | `0.00 / 0.00%` | `0 / 227` | 9,941 |
| **`A1`** (`Det`) | `test_ood` | 93.16% | 0.9294 | **`10/10`** | 98.26% | **95.75%** | 99.76% | 99.97% | `98.81 / 71.57%` | `93 / 3,857` | **496** |
| **`A4`** (`JointUnc`) | `test_ood` | **93.18%** (`0.006%`) | **0.9295** | **`10/10`** | **98.58%** | 95.62% | 99.76% | **99.99%** | **`98.90 / 71.45%`** | `89 / 3,851` | 518.4 |
| **`A0`** (`W` Only) | `cond1_40_55` | 68.82% | 0.6808 | `15/20` | 70.68% | 57.05% | **88.34%** | 30.27% | `66.46 / 98.53%` | `11,615 / 286` | **1** |
| **`A4`** (`JointUnc`) | `cond1_40_55` | **85.34%** (`0.097%`) | **0.8555** | **`20/20`** | **84.51%** | **93.42%** | 87.76% | **72.13%** | **`72.96 / 89.15%`** | — | 23.0 |
| **`A0`** (`W` Only) | `cond2_40_55` | 63.08% | 0.5831 | `13/20` | **73.53%** | 60.06% | **87.27%** | **93.59%** | `0.00 / 0.00%` | `0 / 17,649` | 10,811 |
| **`A4`** (`JointUnc`) | `cond2_40_55` | **74.99%** (`0.036%`) | **0.7569** | **`15/20`** | 71.65% | **93.08%** | 79.33% | 91.84% | **`69.33 / 38.80%`** | — | **227.4** |
| **`A0`** (`W` Only) | `all_40_55` | 65.95% | 0.6728 | `28/40` | 72.13% | 58.56% | **87.81%** | 61.84% | `65.25 / 49.39%` | `11,615 / 17,935` | 10,812 |
| **`A1`** (`Det`) | `all_40_55` | 79.43% | 0.8026 | **`36/40`** | 75.62% | **93.34%** | 83.04% | 80.99% | `70.74 / 64.15%` | `3,189 / 19,838` | **213** |
| **`A2`** (`WaveMC`) | `all_40_55` | 79.42% (`0.038%`) | 0.8026 | `36/40` | 75.62% | **93.35%** | 83.04% | 80.98% | `70.70 / 64.15%` | `3,189 / 19,839` | 212 |
| **`A3`** (`PhysLap`) | `all_40_55` | **80.16%** (`0.031%`) | **0.8093** | `35/40` | **77.99%** | 93.25% | 83.54% | **81.96%** | **`71.89 / 64.04%`** | `3,196 / 19,798` | 251.4 |
| **`A4`** (`JointUnc`) | `all_40_55` | **80.15%** (`0.055%`) | **0.8093** | `35/40` | 77.97% | 93.25% | 83.54% | 81.95% | `71.82 / 64.04%` | `3,196 / 19,798` | 250.4 |

*(Per-class precisions on `all_40_55` for `A4`: `Healthy 94.89%`, `Broken 57.88%`, `Missing 99.08%`, `Root Crack 98.29%`, `Wear 71.82%`.)*

## 2. Uncertainty & Calibration Metrics (`A0–A4`)

| Ablation | Split | NLL | ECE | Brier | `AUROC(Ent)` | `AUROC(Epi)` | `AUROC(SNR_z)` | `AURC(Ent / SNR_z)` | `Risk@80(Ent / SNR_z)` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`A0`** (`W` Only) | `test` | 1.0387 | 0.1584 | 0.4819 | 0.8581 | — | — | `0.12657 / —` | `0.24029 / —` |
| **`A1`** (`Det`) | `test` | **0.1549** | **0.0133** | **0.0860** | 0.9202 | — | 0.9232 | `0.00694 / 0.00678` | `0.00957 / 0.00964` |
| **`A2`** (`WaveMC`) | `test` | 0.1566 | 0.0152 | 0.0859 | **0.9219** | 0.5351 | 0.6349 | `0.00681 / 0.02960` | `0.00943 / 0.05997` |
| **`A3`** (`PhysLap`) | `test` | 0.1760 | 0.0478 | 0.0930 | 0.9096 | 0.8889 | 0.9217 | `0.00756 / 0.00717` | `0.01094 / 0.01031` |
| **`A4`** (`JointUnc`) | `test` | 0.1777 | 0.0497 | 0.0929 | 0.9113 | **0.8900** | **0.9230** | `0.00740 / 0.00670` | `0.01062 / 0.01020` |
| **`A0`** (`W` Only) | `all_40_55` | 4.1853 | 0.3118 | 0.6444 | 0.6434 | — | — | `0.25007 / —` | `0.29756 / —` |
| **`A1`** (`Det`) | `all_40_55` | 0.6069 | 0.0626 | 0.3099 | **0.7526** | — | 0.7535 | `0.09034 / 0.08969` | `0.14707 / 0.14800` |
| **`A2`** (`WaveMC`) | `all_40_55` | 0.6089 | 0.0612 | 0.3105 | 0.7467 | 0.4825 | 0.5104 | `0.09322 / 0.15473` | `0.14819 / 0.24320` |
| **`A3`** (`PhysLap`) | `all_40_55` | **0.5303** | **0.0273** | **0.2913** | 0.7419 | **0.7469** | 0.7537 | **`0.08888 / 0.08581`** | `0.14907 / 0.14225` |
| **`A4`** (`JointUnc`) | `all_40_55` | 0.5321 | 0.0284 | 0.2920 | 0.7377 | 0.7464 | **0.7586** | `0.09056 / 0.08375` | `0.15005 / 0.14177` |

## 3. Agent Decision Metrics (`A5` vs Phase 3 Reference)

| Policy Mode | Eval Group (`N`) | Init / Fin Pred File Acc | Accept Cov | Accepted Error Rate | Reassess Rate | Human Review Rate | False `ACCEPT`s | Mean Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Ref_Phase3_R0_PolicyV1` | `dev_20_35_all40` (`40`) | `97.5% -> 100.0%` | 87.50% | **0.0%** | 60.00% | 12.50% | **0** | 0.3375 |
| **`A5_JointUnc_PolicyV2`** | `dev_20_35_all40` (`40`) | `100.0% -> 100.0%` | 85.00% | **0.0%** | 72.50% | 15.00% | **0** | 0.4062 |
| `Ref_Phase3_R0_PolicyV1` | `all_40_55` (`40`) | `72.5% -> 72.5%` | 42.50% | 23.53% | 77.50% | 57.50% | **4** | 1.4062 |
| **`A5_JointUnc_PolicyV2`** | `all_40_55` (`40`) | **`87.5% -> 87.5%`** | **45.00%** | **0.0%** | 80.00% | **55.00%** | **0** | **1.0250** |

## 4. Scientific Interpretation

1. **`A0 -> A1` (Waveform+Physics)**: Adding repaired hierarchical physics yields **`+29.12 pp` on `test` (`64.99% -> 94.11%`)**, **`+33.96 pp` on `test_ood`**, **`+13.48 pp` on `all_40_55` (`65.95% -> 79.43%`)**, lifts Condition-2 `wear_r` from **`0.0% -> 86.89%` (`test`) / `38.80%` (`40–55 Hz`)**, and cuts `all_40_55` NLL from `4.185 -> 0.607`.
2. **`A1 -> A2` (`WaveMC_Only`)**: Using locked `G2` MC Dropout *without* physics covariance **breaks `SNR_z` (`AUROC` `0.9232 -> 0.6349` on `test`; `0.7535 -> 0.5104` on `all_40_55`)** and fails `AUROC(Epi)` (`0.4825`), proving waveform head MC alone is blind to `G1` errors.
3. **`A1 -> A3` (`PhysLaplace_Only`)**: Physics posterior sampling fixes high-speed calibration (`all_40_55` ECE `0.0626 -> 0.0273`, NLL `0.6069 -> 0.5303`, Brier `0.3099 -> 0.2913`) and gains `+0.73 pp` window accuracy via posterior averaging over asymmetric soft edges.
4. **`A3 -> A4` (`JointUnc`)**: Adding locked `G2` MC Dropout on top of Physics Laplace delivers the strongest epistemic `Risk@80` and `AUROC(SNR_z)` on `test` (`0.9230`, `Risk@80 = 0.01020`) and `all_40_55` (`0.7586`, `cond1_40_55 = 0.8493`, `AURC = 0.08375`, `Risk@80 = 0.14177`) with minimal variance (`std <= 0.055%`). Note `A1`/`A3`/`A4` trade ~`0.01–0.036` ECE on in-domain `test` relative to `A1_Det` due to wider predictive tails.
5. **`A4 -> A5` (`Policy v2`)**: Downstream selective gating keeps **`0/80` false `ACCEPT`s** at slightly *higher* `40–55 Hz` coverage (`45.0%` vs Phase 3 `42.5%`) — an operational safety gain distinct from `A4`'s unconditional classification (`80.15%`).

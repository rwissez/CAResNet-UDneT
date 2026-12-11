# 06 — External Generalization Results on Sealed `40–55 Hz` WT-Planetary Holdout

**Artifact Sources**: [external_holdout_summary.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/external_holdout_summary.csv), [external_holdout_by_speed_cond.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/external_holdout_by_speed_cond.csv), [external_holdout_per_file.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/external_holdout_per_file.csv), [external_holdout_confusions.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/external_holdout_confusions.json), [external_holdout_decisions.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/external_holdout_decisions.json).

*Notice: Per §6–§8, these results evaluate the **already-frozen `model_bundle/`** strictly read-only on `285,464` untouched windows across `40` files (`40–55 Hz`). The `40–55 Hz` holdout is same-rig unseen-operating-condition validation (`BJUT` rig), NOT cross-device validation.*

---

## 1. Aggregate Generalization Summary Across All `40` Holdout Files (`285,464` Windows)

| Model | Slice (`Files`) | Win Acc `[95% CI]` | Macro-F1 | `delta vs A1 CI95` | File Acc | `BrokenHarm` | Healthy R | Broken R | Missing R | Crack R | Wear R | NLL / ECE | `AUROC(U_epi)` / `SNR_z` |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `B0_W_CAResNet` | `all_holdout` (`40`) | 0.6595 `[.5364,.7680]` | 0.6728 | `[-.1088,+.1190]` | 28/40 | 10,812 | 0.7213 | 0.5856 | 0.8780 | **0.6184** | 0.4939 | 4.185 / .3118 | — |
| `A1_IDHier_NoSpeedProj` | `all_holdout` (`40`) | 0.6513 `[.5462,.7523]` | 0.6527 | ref | 27/40 | 1 | 0.5399 | **0.9488** | 0.8298 | 0.3251 | 0.6200 | 1.015 / .1827 | — |
| `V1_Unified_Det` | `all_holdout` (`40`) | 0.6582 `[.5541,.7564]` | 0.6650 | `[-.0286,+.0448]` | 29/40 | 1 | 0.5420 | 0.8032 | 0.8349 | 0.3199 | **0.7987** | 0.947 / .1683 | — (`0.7457` SNR) |
| **`V4_Unified_Joint_Unc`** | **`all_holdout` (`40`)** | **0.6678** `[.5650,.7644]` | **0.6753** | `[-.0194,+.0547]` | **29/40** | **1** | 0.5667 | 0.8018 | 0.8458 | 0.3330 | **0.7988** | **0.821 / .1025** | **0.7548** / 0.7075 |
| `B0_W_CAResNet` | `cond1_all` (`20`) | **0.6882** `[.5285,.8331]` | **0.6808** | `[-.1066,+.1617]` | **15/20** | 1 | **0.7068** | 0.5706 | 0.8834 | 0.3027 | **0.9853** | 3.735 / .2834 | — |
| `A1_IDHier_NoSpeedProj` | `cond1_all` (`20`) | 0.6504 `[.4847,.8040]` | 0.6254 | ref | 14/20 | 0 | 0.3025 | **0.9478** | 0.8696 | 0.2513 | 0.8879 | 1.030 / .1876 | — |
| `V4_Unified_Joint_Unc` | `cond1_all` (`20`) | 0.6442 `[.4768,.7991]` | 0.6355 | `[-.0502,+.0286]` | 14/20 | 0 | 0.3165 | 0.7925 | **0.8875** | 0.2576 | 0.9738 | **0.913 / .1441** | **0.7797** / 0.7223 |
| `B0_W_CAResNet` | `cond2_all` (`20`) | 0.6308 `[.4564,.7960]` | 0.5831 | `[-.2050,+.1615]` | 13/20 | 10,811 | 0.7353 | 0.6006 | 0.8727 | **0.9359** | 0.0000 | 4.633 / .3402 | — |
| `A1_IDHier_NoSpeedProj` | `cond2_all` (`20`) | 0.6523 `[.5233,.7745]` | 0.6586 | ref | 13/20 | 1 | 0.7696 | **0.9497** | 0.7901 | 0.3994 | 0.3508 | 1.001 / .1777 | — |
| **`V4_Unified_Joint_Unc`** | **`cond2_all` (`20`)** | **0.6913** `[.5774,.7905]` | **0.7016** | `[-.0255,+.1035]` | **15/20** | **1** | **0.8088** | 0.8110 | 0.8043 | 0.4088 | **0.6229** | **0.729 / .0618** | **0.7324** / 0.7021 |

`[Directly supported by experimental evidence]`

---

## 2. Speed-by-Speed & Condition Trajectory (`40 -> 55 Hz`, `V4` vs `A1` vs `B0`)

| Speed / Cond (`5` files each) | `B0` Acc | `A1` Acc | `V4` Acc | `V4` Wear R | `A1` Wear R | `V4` Broken R | `V4` Healthy R | `V4` Crack R | `B0` Crack R | `V4` File Acc | `V4` NLL / ECE | `V4` `AUROC(U_epi)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `cond1_40Hz` | **0.9543** | 0.8748 | 0.8963 | 0.9190 | 0.8405 | 0.9399 | 0.7361 | **0.8974** | 0.8654 | 5/5 | .317 / .091 | **0.8487** |
| `cond1_45Hz` | **0.7518** | 0.6310 | 0.6153 | **0.9933** | 0.9581 | 0.8018 | 0.2128 | 0.1354 | 0.3440 | 3/5 | .772 / .178 | **0.8273** |
| `cond1_50Hz` | 0.5310 | **0.5987** | 0.5750 | **0.9912** | 0.8927 | 0.6637 | 0.2947 | 0.0085 | 0.0000 | 3/5 | 1.004 / .196 | 0.7310 |
| `cond1_55Hz` | **0.5153** | 0.4978 | 0.4911 | **0.9914** | 0.8610 | 0.7645 | **0.0184** | **0.0018** | 0.0000 | 3/5 | 1.556 / .299 | 0.6674 |
| `cond2_40Hz` | 0.7012 | 0.8160 | **0.8447** | **0.4062** | 0.2706 | 0.9653 | **0.9796** | 0.9043 | **0.9997** | 4/5 | .419 / .043 | 0.7428 (`SNR 0.762`) |
| `cond2_45Hz` | 0.6613 | 0.7021 | **0.7550** | **0.7042** | 0.4615 | 0.8961 | **0.8084** | 0.4224 | **0.9999** | 4/5 | .584 / **.015** | **0.7848** |
| `cond2_50Hz` | **0.6272** | 0.5917 | 0.6252 | **0.6415** | 0.3173 | 0.6784 | 0.7456 | 0.1979 | **0.9431** | **4/5** | .794 / .099 | 0.7192 |
| `cond2_55Hz` | 0.5322 | 0.4967 | **0.5373** | **0.7393** | 0.3535 | 0.7015 | 0.7045 | 0.0765 | **0.7965** | 3/5 | 1.127 / .177 | 0.5909 |

`[Directly supported by experimental evidence]`

---

## 3. Core Empirical Conclusions From Sealed Holdout

1. **Severe Performance Drop Above `40 Hz` Refutes Naive Extrapolation Claims**: Accuracy falls from **`96.52% test` / `94.72% test_ood`** (`20–35 Hz`) down to **`66.78%` overall** (`84.47% cond2_40Hz -> 53.73% cond2_55Hz`, `89.63% cond1_40Hz -> 49.11% cond1_55Hz`), proving why sealed external validation was strictly indispensable! `[Directly supported by experimental evidence]`
2. **Uncertainty Ranked Real Errors Before Reassessment**: Across all `40` files, **100% (`11/11`)** of initial recording failures had $R_{\text{acc}, q90} \in [1.54, 3.29] > 1.50$, yielding **`0` silent initial acceptances**; `V4` also cut probability NLL (`4.185 B0 / 1.015 A1 -> 0.821`) and ECE (`0.3118 B0 / 0.1827 A1 -> 0.1025`). However, error-detection AUROC weakened at `55 Hz` (`0.667` `cond1_55Hz`, `0.591` `cond2_55Hz`) because the `All60` Node C mistake became systematically **high-confidence** (`z_c = +4.2 to +6.7`), allowing `4` wrongly reassessed files (`R2_55`, `R1_50`, `N1_55`, `R1_55`) to slip through `R3_REASSESS_RESOLVED_TO_ACCEPT` (`13/17 = 76.5%` post-policy accept accuracy). `[Directly supported by experimental evidence]`
3. **`SpeedProj` Linear Extrapolation Helped `Cond 2 Wear` (+27.2 pp) But Hurt `Broken` (-14.7 pp)**: On Condition 2, `V4` raised Wear recall from `0.3508` (`A1`) to `0.6229` (`B0 = 0.0000`), lifting `cond2_all` from `0.6523 -> 0.6913` (`15/20` files vs `13/20`); simultaneously, extrapolating $(s - 27.5)\beta_{\text{spd}}$ out to `+27.5 Hz` shifted Broken logits into Wear (`broken_r 0.9488 A1 -> 0.8018 V4`), dropping `cond1_all` slightly (`0.6504 -> 0.6442`). `[Directly supported by experimental evidence]`

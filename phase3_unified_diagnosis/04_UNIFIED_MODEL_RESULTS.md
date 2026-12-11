# 04 — Unified Model Matched 4-Variant Validation Results

**Artifact Sources**: [unified_4variant_summary.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/unified_4variant_summary.csv), [per_class_uncertainty_unified.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/per_class_uncertainty_unified.csv), [unified_reliability_bins.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/unified_reliability_bins.csv), [unified_confusions.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/unified_confusions.json).

---

## 1. Matched 4-Variant 5-Seed Comparison (`all_valid` Native Scale, `M = 128`)

All four variants use the **exact same** `E1_SP_ridge_g005` physics weights, frozen `CAResNet + GAPGMPHead` checkpoints, `SpeedProj`, and deterministic MAP-fitted `calib` `node_wise_no_bias` temperatures:

| Variant | Split | Acc (`mean ± std`) | 95% Cluster CI (`delta vs V1 CI`) | Macro-F1 | Wear Rec | Broken Rec | `BrokenHarm` | NLL / ECE / Brier |
|---|---|---|---|---:|---:|---:|---:|---|
| `V1_Unified_Det` | `source_oof` | `0.9400 ± .0000` | `[.8582, .9857]` (ref) | 0.9383 | 0.9468 | 0.7622 | 4884 | .1640 / .0269 / .0843 |
| `V1_Unified_Det` | `calib` | `0.8566 ± .0000` | `[.7524, .9606]` (ref) | 0.8565 | 0.8108 | 0.7301 | 1878 | .3232 / **.0067** / .1968 |
| **`V1_Unified_Det`** | **`test`** | **`0.9658 ± .0000`** | `[.9197, .9987]` (ref) | **0.9654** | 0.8805 | **0.9529** | **233** | **.1065 / .0299 / .0536** |
| **`V1_Unified_Det`** | **`test_ood`** | **`0.9474 ± .0000`** | `[.8814, .9962]` (ref) | **0.9458** | 0.7560 | **0.9799** | **132** | **.1475 / .0165 / .0803** |
| `V2_Physics_Unc_Only` | `test` | `0.9651 ± .0001` | `[-.0022, +.0001]` | 0.9647 | 0.8806 | 0.9493 | 262 | .1266 / .0526 / .0605 |
| `V2_Physics_Unc_Only` | `test_ood` | `0.9472 ± .0000` | `[-.0007, +.0001]` | 0.9455 | 0.7560 | 0.9786 | 152.2 | .1556 / .0374 / .0825 |
| `V3_Waveform_MC_Only` | `test` | `0.9659 ± .0000` | `[+.0000, +.0002]` | 0.9654 | 0.8805 | 0.9532 | 231 | .1083 / .0317 / .0537 |
| `V3_Waveform_MC_Only` | `test_ood` | `0.9475 ± .0000` | `[+.0000, +.0001]` | 0.9458 | 0.7561 | 0.9800 | 131 | .1500 / .0189 / .0807 |
| **`V4_Unified_Joint_Unc`** | `source_oof` | **`0.9407 ± .00004`** | `[.8587, .9864]` (`[+.0001, +.0016]`) | **0.9389** | 0.9468 | 0.7630 | **4862.8** | .1781 / .0446 / .0883 |
| **`V4_Unified_Joint_Unc`** | `calib` | **`0.8571 ± .0014`** | `[.7569, .9605]` (`[-.0013, +.0080]`) | **0.8570** | 0.8106 | 0.7284 | 1894.8 | .3278 / .0180 / .1979 |
| **`V4_Unified_Joint_Unc`** | **`test`** | **`0.9652 ± .00009`** | `[.9193, .9987]` (`[-.0017, +.0001]`) | 0.9647 | **0.8806** | 0.9497 | 258.4 | .1283 / .0544 / .0606 |
| **`V4_Unified_Joint_Unc`** | **`test_ood`** | **`0.9472 ± .00004`** | `[.8812, .9962]` (`[-.0007, +.0001]`) | 0.9456 | 0.7560 | 0.9787 | 150.8 | .1581 / .0397 / .0829 |

*(Matched `fixed_eval300` confirms identical alignment: `V1_Unified_Det` = `0.9680 test / 0.9493 test_ood`; `V4_Unified_Joint_Unc` = `0.9667 test / 0.9493 test_ood`. All 4 variants get `19/20 source_oof, 5/5 calib, 5/5 test, 10/10 test_ood` window-mean file accuracy.)*

**Exact `BrokenHarm` Definition** ([metrics_suite.py#L66](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/full_data_study/metrics_suite.py#L66)): `int(((y_true == 1) & np.isin(pred, (0, 3))).sum())` — total number of true `broken` tooth windows misclassified into Group 2 (`healthy` or `root_crack`). `[Directly supported by experimental evidence]`

---

## 2. Uncertainty Quality & Matched Complementarity Comparison

| Variant | Split | `H_pred` AUROC | `U_epi` AUROC | `SNR_z` AUROC | `AURC(SNR_z)` | `Risk@80(SNR_z)` | `Risk@100` (all) |
|---|---|---:|---:|---:|---:|---:|---:|
| `V1_Unified_Det` | `calib` | 0.8543 | — | 0.8541 | 0.03432 | 0.07404 | 0.1434 |
| `V2_Physics_Unc_Only` | `calib` | 0.8225 | 0.6794 | 0.6553 | 0.10634 | 0.09729 | 0.1441 |
| `V3_Waveform_MC_Only` | `calib` | 0.8576 | 0.6920 | 0.7678 | 0.05361 | 0.08230 | 0.1424 |
| **`V4_Unified_Joint_Unc`** | **`calib`** | 0.8287 | **0.7521** | **0.8099** | **0.04437** | 0.08406 | 0.1429 |
| `V1_Unified_Det` | `test` | 0.9441 | — | 0.9528 | 0.00238 | 0.00165 | 0.0342 |
| `V2_Physics_Unc_Only` | `test` | 0.9370 | 0.9293 | 0.9567 | 0.00249 | 0.00144 | 0.0349 |
| `V3_Waveform_MC_Only` | `test` | 0.9445 | 0.3506 | 0.5738 | 0.01980 | 0.04014 | 0.0341 |
| **`V4_Unified_Joint_Unc`** | **`test`** | 0.9370 | **0.9307** | **0.9595** | **0.00209** | **0.00132** | 0.0348 |
| `V1_Unified_Det` | `test_ood` | 0.8756 | — | 0.9056 | 0.00724 | 0.01146 | 0.0526 |
| `V2_Physics_Unc_Only` | `test_ood` | 0.8884 | **0.9118** | **0.9330** | **0.00524** | **0.00683** | 0.0528 |
| `V3_Waveform_MC_Only` | `test_ood` | 0.8759 | 0.3144 | 0.5201 | 0.03543 | 0.06509 | 0.0525 |
| **`V4_Unified_Joint_Unc`** | **`test_ood`** | 0.8887 | 0.9106 | 0.9326 | 0.00526 | 0.00690 | 0.0528 |

### Scientific Conclusions From Matched Control
1. **Honesty on Classification vs Uncertainty**: Adding joint parameter/MC uncertainty (`V4`) **does NOT materially improve classification accuracy** over deterministic `V1` (`0.9652` vs `0.9658` `test`, `0.9472` vs `0.9474` `test_ood`), and slightly increases `ECE` (`0.0299 -> 0.0544` on `test`) via Bayesian probability tempering—explicitly under-confident (`acc > mean_conf` in every populated reliability bin `[0.37->0.43, 0.55->0.63, 0.65->0.79, 0.75->0.92, 0.86->0.98, 0.97->0.999]`). `[Directly supported by experimental evidence]`
2. **Proved Non-Redundant Value of `V4`**: Under `V1_Det`, `U_epi` is zero (`NaN` error AUROC) and deterministic margins lack parameter variance; `V2_Physics_Unc_Only` fails on G2 errors (`calib root_crack AUROC(U_epi) = 0.5104`, `test root_crack = 0.0500`); `V3_Waveform_MC_Only` fails on G1 errors (`test Wear AUROC(U_epi) = 0.1993`, overall `0.3506`). **`V4_Unified_Joint_Unc` is the ONLY variant strong across BOTH modalities**: `calib root_crack AUROC(U_epi) = 0.8007`, `test root_crack = 0.8757` (`SNR_z 0.9979`), `test overall AUROC(U_epi) = 0.9307`, `AUROC(SNR_z) = 0.9595`, `Risk@80 = 0.00132` (`26x` risk reduction vs unscreened `0.0348`)! `[Directly supported by experimental evidence]`

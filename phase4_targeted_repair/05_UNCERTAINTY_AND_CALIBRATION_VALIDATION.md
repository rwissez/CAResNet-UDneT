# Uncertainty Recalibration and Propagation Validation (`R4`)

Source artifacts: [r4_covariance_diagnostics.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r4_covariance_diagnostics.json), [r0_to_r5_results.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r0_to_r5_results.csv), [r4_reliability_bins.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r4_reliability_bins.csv), [calibration_v2.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/calibration_v2.json).

## 1. Refitted Covariance Conditioning (`Hybrid CR1 + Fixed-Prior Nullspace`, $\alpha_0=10$)

Refitting covariances strictly on `source_oof` after replacing `A0_All60` (`d_aug=61`) with `A2b_Dimless58` (`d_aug=59`) improved Node C covariance conditioning by **818x**:

| Model & Node | `d_aug` | `rank` | `trace` | `max_eig` | `min_eig` | `cond_pos` |
|---|---:|---:|---:|---:|---:|---:|
| `R0_Phase3_V4` Node C (`all60`) | 61 | 61 | 6.9326 | 0.8387 | $6.735 \times 10^{-7}$ | **1,245,229.6** |
| **`R4_Combined_Joint_Unc` Node C (`dimless58`)** | 59 | 59 | 7.5837 | 0.8841 | **$5.805 \times 10^{-4}$** | **1,522.9** |
| `R4_Combined_Joint_Unc` Node M (`order48`) | 49 | 49 | 4.4528 | 0.3294 | $4.825 \times 10^{-5}$ | 6,826.3 |
| `R4_Combined_Joint_Unc` Node W (`order48 + tanh`) | 49 | 49 | 4.2252 | 0.4359 | $2.514 \times 10^{-2}$ | 17.34 |

## 2. Node-Wise MAP `calib` Temperatures (`v2.0.0`)

Fitted strictly on deterministic MAP logits of `calib` (`Condition 2, 20 Hz`, no WB bias):
- **8-rev**: `T_coarse = 1.3722`, `T_miss = 0.8172`, `T_wb = 1.1267`, `b_wb = 0.0`, `T_g2 = 3.7446`.
- **16-rev**: `T_coarse = 0.5570`, `T_miss = 0.2500`, `T_wb = 0.2500`, `b_wb = 0.0`, `T_g2 = 0.2500`.

## 3. Uncertainty Ablation Across Deterministic, Phys-Only, WaveMC-Only, and Joint (`5` seeds, `M=128`)

| Model | Split | Acc (`std`) | NLL | ECE | Brier | HiConf Err (`>=0.9`, cond) | AUROC (`Ent`) | AUROC (`Epi`) | AUROC (`SNR_z`) | AURC (`SNR_z`) | Risk@80 (`SNR_z`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_Phase3_V4` | `test` | 96.52% (`0.009%`) | 0.1283 | 0.0543 | 0.0606 | 0.00062 | 0.9345 | 0.9307 | 0.9595 | 0.00209 | 0.00132 |
| `R4_Combined_Joint_Unc` | `test` | 94.14% (`0.017%`) | 0.1777 | 0.0497 | 0.0929 | 0.00251 | 0.9113 | 0.8900 | 0.9230 | 0.00670 | 0.01020 |
| `R0_Phase3_V4` | `test_ood` | 94.72% (`0.004%`) | 0.1581 | 0.0397 | 0.0829 | 0.00647 | 0.8835 | 0.9105 | 0.9325 | 0.00527 | 0.00691 |
| `R4_Combined_Joint_Unc` | `test_ood` | 93.18% (`0.006%`) | 0.1854 | 0.0278 | 0.1032 | 0.01014 | 0.8720 | 0.8843 | 0.9120 | 0.00898 | 0.01535 |
| `R0_Phase3_V4` | `all_40_55` | 66.80% (`0.019%`) | 0.8190 | 0.0999 | 0.4539 | 0.07195 | **0.7593** | **0.7500** | 0.7072 | 0.17453 | 0.29696 |
| `R3_Combined_Det` | `all_40_55` | 79.43% (`n=1`) | 0.6069 | 0.0626 | 0.3099 | 0.09412 | 0.7526 | — | 0.7535 | 0.08969 | 0.14800 |
| `R4_WaveMC_Only` | `all_40_55` | 79.42% (`0.038%`) | 0.6089 | 0.0612 | 0.3105 | 0.09476 | 0.7467 | 0.4825 | 0.5104 | 0.15473 | 0.24320 |
| `R4_PhysUnc_Only` | `all_40_55` | **80.16%** (`0.031%`) | **0.5303** | **0.0273** | **0.2913** | **0.06099** | 0.7419 | **0.7469** | 0.7537 | 0.08581 | 0.14225 |
| **`R4_Combined_Joint_Unc`** | `all_40_55` | **80.15%** (`0.055%`) | 0.5321 | 0.0284 | 0.2920 | 0.06161 | 0.7377 | 0.7464 | **0.7586** | **0.08375** | **0.14177** |

## 4. Key Takeaways

1. **Calibration & High-Speed Risk Sharpness**: On `all_40_55`, `R4_Combined_Joint_Unc` reduces NLL (`0.8190 -> 0.5321`), ECE (`0.0999 -> 0.0284`), Brier (`0.4539 -> 0.2920`), `AURC(SNR_z)` (`0.1745 -> 0.0838`), and `Risk@80(SNR_z)` (`0.2970 -> 0.1418`). Reliability bins ([r4_reliability_bins.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r4_reliability_bins.csv)) show `all_40_55` accuracy closely tracking confidence across `[0.4, 1.0]` (e.g. bin `[0.8, 0.9]`: `mean_conf=0.8535, acc=0.8576, gap=0.0041`, vs `R0`'s `gap=0.1680`).
2. **Physics Parameter Covariance vs Head-Only MC**: `R4_WaveMC_Only` collapses on `AUROC(Epi)` (`0.4825`) and `AUROC(SNR_z)` (`0.5104`) at `40–55 Hz` because deterministic physics nodes yield $\sigma_c=\sigma_m=\sigma_w=0$ (`mean_snr_z = 25,744`), making G1 errors appear infinitely confident. Hybrid CR1+FPNull covariance (`R4_PhysUnc_Only` and `R4_Combined_Joint_Unc`) provides the dominant epistemic error-detection signal, while joint sampling adds `cond1_40_55` `AUROC(SNR_z) = 0.84925` vs `0.83018` (`PhysUnc_Only`) and keeps `>=0.9` high-confidence conditional error at `0.06161` vs `0.09412` (`Det`).

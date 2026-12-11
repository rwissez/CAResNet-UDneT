# 07 — E2 Uncertainty Estimation Results (5-Seed Controlled Evaluation)

**Artifact Sources**: [e2_alpha0_sensitivity.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_alpha0_sensitivity.csv), [e2_uncertainty_5seed.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_uncertainty_5seed.csv), [e2_scale_stability.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_scale_stability.csv), [e2_per_class_uncertainty.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_per_class_uncertainty.csv).

---

## 1. Zero-Peeking Prior Sensitivity Sweep (`source_oof`, `E1_SP_ridge_g005`)

Prior strength $\alpha_0 \in \{2.5, 5.0, 10.0, 20.0, 40.0\}$ was swept strictly on `source_oof` ([e2_alpha0_sensitivity.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_alpha0_sensitivity.csv)):

| Estimator | $\alpha_0$ | `wb_rank` | `wb_cond` | `wb_trace` | `src_oof` Acc | `src_oof` NLL | `src_oof` ECE | `src_oof` AUROC `U_epi` | `src_oof` AUROC `SNR_z` | `src_oof` AURC `U_epi` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp_neff_laplace` | 2.5 | 49 | 61.50 | 18.8856 | 0.9355 | 0.3125 | 0.1639 | 0.6921 | 0.8589 | 0.0256 |
| `fp_neff_laplace` | 10.0 | 49 | 17.56 | 5.2179 | 0.9378 | 0.2334 | 0.0953 | 0.7791 | 0.9163 | 0.0172 |
| `fp_neff_laplace` | 40.0 | 49 | 6.23 | 1.4820 | 0.9389 | 0.1847 | 0.0439 | 0.8712 | 0.9367 | 0.0108 |
| `hybrid_cr1_fp_null` | 2.5 | 49 | 42.20 | 15.6762 | 0.9368 | 0.2194 | 0.0725 | 0.8087 | 0.8405 | 0.0155 |
| `hybrid_cr1_fp_null` | **10.0** | **49** | **17.18** | **4.2092** | **0.9370** | **0.1793** | **0.0022** | **0.8654** | **0.8815** | **0.0121** |
| `hybrid_cr1_fp_null` | 40.0 | 49 | 10.17 | 1.0778 | 0.9394 | 0.1656 | 0.0148 | 0.8926 | 0.8992 | 0.0104 |

`hybrid_cr1_fp_null` at **`alpha_0^* = 10.0`** hits virtually **exact zero-peeking calibration (`ECE = 0.0022` on `source_oof`)**, bounded conditioning (`cond = 17.18`), and avoids over-shrinking nullspace uncertainty. Note `hybrid` is substantially **less sensitive to $\alpha_0$** than `fp_neff_laplace` alone (`ECE` stays `0.0022–0.0725` vs `0.0439–0.1639` across a 16x $\alpha_0$ span). `[Directly supported by experimental evidence]`

---

## 2. 5-Seed Comparison Across 7 Methods (`E1_SP_ridge_g005`, `all_valid` native scale)

`M = 30` stochastic draws across 5 seeds (`seeds = 0..4`, [e2_uncertainty_5seed.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_uncertainty_5seed.csv)):

| Method | Split | Win Acc (`mean ± std`) | ECE | NLL | AUROC `H_pred` | AUROC `U_epi` | AUROC `SNR_z` | AURC `U_epi` | AURC `SNR_z` | Risk@80 `SNR_z` |
|---|---|---|---|---|---|---|---|---|---|---|
| `MAP_det` | `test` | `0.9661 ± .0000` | .0273 | .1072 | .9444 | — | — | — | — | — |
| `MAP_det` | `test_ood` | `0.9476 ± .0000` | .0113 | .1502 | .8751 | — | — | — | — | — |
| `cluster_cr1_cen` | `calib` | `0.8501 ± .0027` | .0093 | .3290 | .8299 | .6932 | .6903 | .0743 | .0838 | .0977 |
| `cluster_cr1_cen` | `test` | `0.9648 ± .0020` | .0379 | .1149 | .9358 | .9265 ± .0076 | .9503 ± .0045 | .0035 | .0027 | .0023 |
| `cluster_cr1_cen` | `test_ood` | `0.9462 ± .0015` | .0226 | .1520 | .8835 | **0.9194** ± .0048 | **0.9384** ± .0030 | .0062 | **.0050** | **.0060** |
| **`fp_neff_laplace`** | `test` | `0.9599 ± .0056` | **.1081** | **.2027** | .9185 | .8093 ± .0356 | .9468 ± .0086 | .0105 | .0034 | .0040 |
| **`fp_neff_laplace`** | `test_ood` | `0.9424 ± .0028` | **.0890** | **.2294** | .8576 | .6975 ± .0499 | .8728 ± .0078 | .0250 | .0110 | .0185 |
| `hybrid_cr1_fp_null` | `calib` | `0.8606 ± .0083` | .0147 | .3192 | .8223 | .6749 ± .0104 | .6409 ± .0266 | .0758 | .1061 | .0973 |
| `hybrid_cr1_fp_null` | `test` | `0.9658 ± .0029` | .0520 | .1250 | .9362 | .9257 ± .0071 | .9547 ± .0057 | .0034 | .0025 | .0014 |
| `hybrid_cr1_fp_null` | `test_ood` | `0.9466 ± .0028` | .0360 | .1559 | .8872 | .9026 ± .0091 | .9337 ± .0057 | .0072 | .0053 | .0068 |
| `mc_dropout_only` | `calib` | `0.8569 ± .0002` | .0067 | .3233 | .8417 | .6940 ± .0006 | .7723 ± .0005 | .0768 | .0530 | .0841 |
| `mc_dropout_only` | `test` | `0.9659 ± .0000` | .0317 | .1083 | .9376 | **0.3560** ± .0004 | **0.5779** ± .0007 | .0389 | .0196 | .0394 |
| `mc_dropout_only` | `test_ood` | `0.9475 ± .0000` | .0189 | .1500 | .8793 | **0.3154** ± .0002 | **0.5192** ± .0003 | .0619 | .0355 | .0649 |
| **`hybrid_plus_mc`** | `calib` | `0.8608 ± .0082` | .0168 | **.3192** | .8229 | **0.7469** ± .0064 | **0.8007** ± .0175 | **.0525** | **.0450** | .0840 |
| **`hybrid_plus_mc`** | `test` | `0.9658 ± .0028` | .0528 | .1257 | .9358 | **0.9271** ± .0071 | **0.9576** ± .0054 | **.0033** | **.0021** | **.0013** |
| **`hybrid_plus_mc`** | `test_ood` | `0.9466 ± .0028` | .0371 | .1572 | .8853 | `0.9011 ± .0093` | `0.9333 ± .0057` | .0073 | .0053 | .0069 |

---

## 3. Three Decisive Empirical Findings

### A. Proof of Genuine G1 / G2 Modality Complementarity ([e2_per_class_uncertainty.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_per_class_uncertainty.csv))
- Why does `mc_dropout_only` appear weak overall on `test` (`AUROC U_epi = 0.3560`) and `test_ood` (`0.3154`), while failing to catch Wear↔Broken errors? Because `W_head_2` **only governs G2 (`healthy` vs `root_crack`)**! On `test` and `test_ood`, `G2` errors are almost zero (`4` and `2` root-crack windows), while `G1` Wear↔Broken errors (`710`–`3475` windows) receive zero epistemic signal from `W_head_2`.
- **On `calib` (`R2_20.MAT` where `1,913` G2 root-crack errors actually happen!)**:
  - `hybrid_cr1_fp_null` alone gets `root_crack` `AUROC U_epi = 0.5049` (pure coin flip—physics node C cannot see internal waveform G2 uncertainty!).
  - **`hybrid_plus_mc` jumps `calib` `root_crack` `AUROC U_epi` from `0.5049 -> 0.7364`** and overall `calib` `AUROC SNR_z` from `0.6409 -> 0.8007`, cutting `calib` `AURC U_epi` from `0.0758 -> 0.0525`! On `test` `root_crack`, `AUROC U_epi` rises `0.0370 -> 0.8239`.
  - **Conclusion**: Retaining both physics-branch `hybrid_cr1_fp_null` (handles G1) AND `B2a` head-only MC Dropout (handles G2) is **experimentally indispensable** and non-redundant! `[Directly supported by experimental evidence]`

### B. Scale Stability `300 -> all_valid` ([e2_scale_stability.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_scale_stability.csv))
- Under `mc_dropout_only`, `U_epi` collapses across `300 -> all_valid` on `test` (`0.14x`) and `test_ood` (`0.17x`).
- Under `hybrid_plus_mc` (`E1_SP_ridge_g005`), `U_epi` preserves **`0.57–0.63x`** stability on `test`/`test_ood` and retains `Risk@80 SNR_z = 0.0013` (`test`), `0.0069` (`test_ood`). (The `0.57x` change comes from genuine reduction of `N_eff` noise with 24x more training windows, NOT collapsed posterior variance.) `[Directly supported by experimental evidence]`

### C. Negative Result: `fp_neff_laplace` Alone Degrades Both Accuracy and Calibration
- `fp_neff_laplace` drops `test` accuracy `0.9661 -> 0.9599` and `test_ood` `0.9476 -> 0.9424`, while exploding `ECE` to `0.1081` (`test`) and `0.0890` (`test_ood`) because isotropic scalar Fisher tempering over-inflates variance along already tight sample directions! Using it **only inside the nullspace of centered CR1** (`hybrid_cr1_fp_null`) fixes both defects cleanly. `[Directly supported by experimental evidence]`

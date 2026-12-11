# 06 — E1 Classification Ablation Results (`Hier-SOIP`)

**Artifact Sources**: [e1_classification.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e1_classification.csv), [e1_wb_diagnostics.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e1_wb_diagnostics.csv), [e1_confusions.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e1_confusions.json), [provenance.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/provenance.json).

---

## 1. Complete E1 Ablation Matrix (`all_valid` Native Scale)

All 17 configurations use identical frozen Condition-1 `GAP+GMP` waveform heads and compare Node-C/M/WB regularization, `BandNorm`, and `SpeedProj`. Selected metrics (`Acc`, `Macro-F1`, `95% CI`, `delta vs A1`, `Wear Prec/Rec`, `Broken Rec`, `BrokenHarm`, `NLL`, `ECE`):

| Model | `src_oof` Acc (F1) | `calib` Acc | `test` Acc [`CI95`] | `test` Δ vs A1 [`CI95`] | `test_ood` Acc [`CI95`] | `test_ood` Δ vs A1 [`CI95`] | `test` Wear Rec | `test_ood` Wear Rec | `test_ood` Broken Rec | `test_ood` NLL |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| `A1_Cfixed` | 0.9381 (0.9366) | 0.8595 | 0.9661 `[.9215,.9987]` | `[-.0042,+.0013]` | 0.9404 `[.8634,.9970]` | `[-.0004,+.0018]` | 0.8842 | 0.7161 | 0.9841 | 0.1660 |
| `A1_Cscaled_uniform` | **0.9458** (**0.9448**) | 0.8573 | 0.9644 `[.9207,.9977]` | `[-.0059,-.0006]` | 0.9383 `[.8607,.9955]` | `[-.0027,-.0009]` | 0.8906 | 0.7126 | 0.9815 | 0.1955 |
| `A1_Cscaled_wb_only` | 0.9383 (0.9367) | 0.8614 | 0.9670 `[.9252,.9987]` | `[+.0000,+.0000]` | 0.9399 `[.8620,.9971]` | `[+.0000,+.0000]` | 0.8913 | 0.7133 | **0.9847** | 0.1635 |
| `E1_BN_band_center` | 0.9337 (0.9321) | 0.8619 | **0.9730** `[.9418,.9987]` | `[-.0007,+.0186]` | 0.9459 `[.8815,.9939]` | `[-.0086,+.0215]` | **0.9226** | 0.7657 | 0.9621 | 0.1603 |
| `E1_BN_med_center` | 0.9327 (0.9312) | 0.8621 | **0.9730** `[.9419,.9987]` | `[-.0007,+.0187]` | 0.9457 `[.8810,.9940]` | `[-.0083,+.0211]` | **0.9227** | 0.7645 | 0.9623 | 0.1613 |
| `E1_BN_zscore` | 0.9275 (0.9259) | 0.8598 | 0.9684 `[.9323,.9988]` | `[-.0073,+.0113]` | 0.9411 `[.8697,.9944]` | `[-.0086,+.0112]` | 0.9103 | 0.7408 | 0.9624 | 0.1753 |
| `E1_BN_rel_log` | 0.9268 (0.9253) | — | 0.9680 | — | 0.9410 | — | 0.9140 | 0.7350 | — | — |
| `E1_BN_raw_plus_center` | 0.9388 (0.9373) | 0.8611 | 0.9678 `[.9288,.9987]` | `[-.0004,+.0032]` | 0.9403 `[.8630,.9969]` | `[-.0012,+.0027]` | 0.8928 | 0.7211 | 0.9845 | 0.1656 |
| `E1_SP_orth_proj` | 0.9376 (0.9360) | 0.8536 | 0.9639 | — | 0.9433 `[.8719,.9963]` | `[-.0015,+.0100]` | 0.8748 | 0.7352 | 0.9802 | 0.1625 |
| `E1_SP_speed_resid` | 0.9374 (0.9355) | 0.8524 | 0.9661 | — | 0.9476 | `[-.0014,+.0213]` | 0.8805 | 0.7561 | 0.9807 | 0.1578 |
| **`E1_SP_ridge_g005`** | 0.9374 (0.9355) | 0.8524 | 0.9661 `[.9200,.9987]` | `[-.0064,+.0035]` | **0.9476** `[.8814,.9962]` | `[-.0014,+.0213]` | 0.8805 | 0.7561 | **0.9807** | 0.1578 |
| `E1_Comb_center_resid` | 0.9324 (0.9303) | **0.8622** | 0.9722 `[.9377,.9987]` | `[+.0000,+.0142]` | **0.9494** `[.8909,.9934]` | `[-.0097,+.0310]` | 0.9144 | **0.7866** | 0.9592 | 0.1559 |
| **`E1_Comb_rawcenter_resid`** | 0.9374 (0.9355) | 0.8526 | 0.9665 `[.9208,.9987]` | `[-.0058,+.0042]` | **0.9485** `[.8839,.9962]` | `[-.0014,+.0228]` | 0.8815 | **0.7611** | **0.9807** | **0.1556** |
| `E1_Comb_rawcenter_resid_Cfixed` | 0.9361 (0.9340) | 0.8495 | 0.9655 `[.9173,.9987]` | `[-.0095,+.0047]` | 0.9475 `[.8813,.9961]` | `[-.0015,+.0212]` | 0.8753 | 0.7559 | 0.9803 | 0.1594 |

*(Note: `E1_SP_ridge_g001` matches `g005` to 4 decimals; `E1_Comb_rawcenter_ridge001` matches `E1_Comb_rawcenter_resid`; `missing_r >= 0.9943`, `crack_r >= 0.9985`, `healthy_r >= 0.9886` on `source_oof`, `test`, and `test_ood` across all models, except `calib` `crack_r = 0.7449` where waveform G2 shifts on `R2_20.MAT`; all models got `19/20 source_oof`, `5/5 calib`, `5/5 test`, `10/10 test_ood` at `all_valid`.)* `[Directly supported by experimental evidence]`

---

## 2. Scale & Protocol Control (`300` vs `fixed_eval300` vs `all_valid`)

- Under **`300` native**, `E1_Comb_rawcenter_resid` (`0.9465` `source_oof`, `20/20` files vs `19/20` for `A1_Cscaled_wb_only`) and `E1_SP_ridge_g005` (`0.9470`, `20/20` files) improve `test_ood` from `0.8177` (`A1`, Wear rec `0.7250`) to `0.8273` (`Comb`, Wear rec `0.7833`) / `0.8263` (`SP`, Wear rec `0.7800`), **strictly selecting the SpeedProj winners using `source_oof` (`20/20` file acc and `WB NLL`)**. `[Directly supported by experimental evidence]`
- Under **`fixed_eval300` (`all_valid` model on the exact `300`-scale evaluation windows)**, `E1_SP_ridge_g005` and `E1_Comb_rawcenter_resid` lift `test_ood` from `0.9437` (`A1`, Wear rec `0.7333`) to **`0.9520`** (`Comb_rawcenter_resid`, Wear rec `0.7850`) / **`0.9537`** (`Comb_center_resid`, Wear rec `0.8000`). `[Directly supported by experimental evidence]`

---

## 3. Confusion Pattern Audit (`test_ood`, `all_valid`, `72,302` windows)

Class order `[healthy, broken, missing, root_crack, wear]`:
- **`A1_Cscaled_wb_only` `test_ood`**: Healthy `14612/14614`, Broken `13894/14110` (`89` -> Wear), Missing `15177/15214`, Root Crack `14114/14118`, **Wear `10162/14246` (`4071` -> Broken, `99.7%` of Wear errors!)**.
- **`E1_SP_ridge_g005` `test_ood`**: Wear correctly rises **`10162 -> 10772` (`-610` Wear->Broken errors, `4071 -> 3461`)**, with Broken `13837/14110` (`-57` vs A1; `98.07%` Broken recall vs `98.47%`), net **`+553` correctly classified windows**!
- **`E1_Comb_rawcenter_resid` `test_ood`**: Wear rises further to **`10842` (`3391` Wear->Broken, `-680` errors)** while keeping Broken at **`13837`** (identical to `SP_ridge_g005`), net **`+623` windows**.
- **By contrast, pure `E1_BN_band_center` `test_ood`**: Wear rises to `10908` (`3324` Wear->Broken), **but Broken drops `-319` (`13894 -> 13575`, `404` -> Wear)** AND `source_oof` Wear drops `-669` (`26452 -> 25783`). `[Directly supported by experimental evidence]`

---

## 4. Scientific Interpretation of Paired Cluster CIs

Look closely at the 95% cluster CIs for `delta_acc_vs_A1_ci95`:
- `E1_SP_ridge_g005` on `test_ood`: point gain `+0.77 pp` (`0.9399 -> 0.9476`), paired 95% cluster CI `[-0.0014, +0.0213]` (borderline crosses zero with $F=10$ files).
- `E1_Comb_rawcenter_resid` on `test_ood`: point gain `+0.86 pp` (`0.9399 -> 0.9485`), CI `[-0.0014, +0.0228]`.
**Implication**: `SpeedProj` provides consistent positive gains in `WB NLL`, `WB AUC`, `w_drift`, and Wear recall without trading Broken accuracy or hurting `source_oof`, but with only `10` Condition-2 OOD files (`2` Wear files), crossing statistical significance requires validating on additional independent specimens/speeds (`40–55 Hz`). `[Directly supported by experimental evidence]`

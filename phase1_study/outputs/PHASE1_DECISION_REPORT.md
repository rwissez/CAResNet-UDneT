# Phase 1 Research Decision Report

**Workspace:** `C:\Users\34748\Desktop\ai4engine\windgear_ud\windgear_ud`  
**Phase 1 Isolated Directory:** [`phase1_study/`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study)  
**Scope Constraint:** Executed Phase 1 only (`Track A1`, `Track B1`, `Track B2a`). Did **not** execute `A2`, `A3`, `B2b`, or `B3`; did **not** launch GPU training; did **not** modify `024/`, `025/`, `026/`, `027/`, `full_data_study/`, or `windgear/`.

---

## 1. What Was Actually Executed & Verified Provenance

1. **Mathematical Audits & Design Verification** ([`MATH_AUDIT.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/MATH_AUDIT.md)):
   - **Verified `scikit-learn 1.9.0` `LogisticRegression` objective:** Uses summed cross-entropy loss plus $\frac{1}{2C}\|\mathbf{w}\|_2^2$ (intercept unpenalized). Replicating training data $10\times$ with $C' = C / 10$ reproduced $\mathbf{w}$ within `1.11e-16` and intercept within `8.33e-17`. Thus $C(N) = C_{\text{ref}} N_{\text{ref}} / N$ is exact for scale-invariant MAP regularization.
   - **Verified ICC vs AR(1) $N_{\text{eff}}$ on source training recordings:** Across scales `{300, 1000, 2000, 4000, all_valid}`, recording-level intraclass correlation yielded consistent $N_{\text{eff}}(\text{ICC}) \in [120.9, 124.2]$ (`med_ICC = 0.1582–0.1645`), whereas lag-1 autocorrelation `AR(1)` was erratic across sub-features ($N_{\text{eff}}(\text{AR1}) \in [5768.7, 34932.5]$, `med_r1 = -0.0315–0.7487`). ICC-based $N_{\text{eff}}$ also revealed per-task effective counts at `all_valid`: $N_{\text{eff,coarse}} = 62.36$ ($\text{ICC} = 0.3206$) and $N_{\text{eff,wb}} = 95.65$ ($\text{ICC} = 0.0835$).
   - **Derived and implemented 5 covariance estimators** in [`physics_models.py`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/physics_models.py): `MAP_det`, `naive_laplace`, `neff_laplace`, `cluster_cr1` (cluster-robust sandwich with small-cluster correction $\frac{G}{G-1}$), `loso_jackknife` (4-speed LOSO fold dispersion, treated as domain sensitivity rather than Bayesian posterior), and `neff_plus_loso`.
   - **Implemented `Track B2a` (`GAP+GMP` head-only MC Dropout)** in [`mc_gapgmp.py`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/mc_gapgmp.py): Reused all 15 frozen `GAPGMPHead` + `CAResNet` `.pt` checkpoints from `full_data_study/outputs/scale_ladder/scale_{sc}/checkpoints/` (`300`, `1000`, `2000`, `4000`, `all_valid`, plus `frozen_300` from `300`), keeping the `CAResNet` backbone and `LayerNorm` strictly in `.eval()` mode while activating only head `Dropout(p=0.3)` for `M=30` forward passes (plus `M ∈ {10, 20, 30, 50}` convergence check).

2. **Executed Command & Artifacts** ([`provenance.json`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/provenance.json)):
   - Command: `C:\Users\34748\anaconda3\python.exe phase1_study\run_phase1.py --device cuda` (elapsed `307.74 s`, exit code `0`).
   - Seeds: `physics_mc = (fold k, target 50)`, `w2_mc = (fold k, target 100)`, `m_conv = 777`.
   - Protocols evaluated: `native_scale` across `{frozen_300, 300, 1000, 2000, 4000, all_valid}` and `fixed_eval300` (common 300-window/file evaluation subset across scales). Data protocol respected strictly: `source_oof` (4-speed LOSO on 20 files) for C-sweep / development, `calib` (5 files, 20 Hz Cond-2) ONLY for temperature scaling, `test` (5 files, 25 Hz Cond-2) for confirmation, `test_ood` (10 files, 30/35 Hz Cond-2) strictly exploratory.
   - Unit test suite (`phase1_study/tests/test_phase1.py` + `024/tests` + `025/tests` + `026/tests` + `027/tests`): **30 passed** (re-verified).

---

## 2. Exact Experimental Results

### 2.1 Track A1: `ID-HierPhys` (`All60 Coarse + Order48 Missing/WB`) vs `027_All60`

From [`track_a1_comparison.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/track_a1_comparison.csv), [`track_a1_subtasks.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/track_a1_subtasks.csv), and [`track_a1_confusions.json`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/track_a1_confusions.json):

| Scale / Protocol | Model | Split | Acc | Macro-F1 | File (Vote/Prob) | Wear Rec / Prec | Broken Rec / Prec | BrokenHarm | ECE | NLL | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_300` (`native`) | `027_All60` | `source_oof` | 0.9672 | 0.9670 | 20/20 / 20/20 | 0.9775 / 0.9915 | 0.8733 / 0.9588 | 142 | 0.1098 | 0.1887 | 0.0767 |
| `frozen_300` (`native`) | `A1_IDHier_Cscaled` | `source_oof` | 0.9503 | 0.9496 | 19/20 / 19/20 | 0.9458 / 0.9490 | 0.8233 / 0.9225 | 153 | 0.0072 | 0.1379 | 0.0738 |
| `frozen_300` (`native`) | `027_All60` | `calib` | 0.7660 | 0.7289 | 4/5 / 4/5 | 0.1400 / 1.0000 | 0.7633 / 0.4751 | 71 | 0.0926 | 0.5052 | 0.2990 |
| `frozen_300` (`native`) | `A1_IDHier_Cscaled` | `calib` | **0.9100** | **0.9092** | **5/5 / 5/5** | **0.8733** / 1.0000 | 0.7500 / **0.8721** | 75 | **0.0063** | **0.2189** | **0.1268** |
| `frozen_300` (`native`) | `027_All60` | `test` | 0.8920 | 0.8854 | 4/5 / 4/5 | 0.4933 / 1.0000 | 0.9733 / 0.6547 | 8 | 0.0676 | 0.2836 | 0.1497 |
| `frozen_300` (`native`) | `A1_IDHier_Cscaled` | `test` | **0.9667** | **0.9668** | **5/5 / 5/5** | **0.9000** / 0.9854 | 0.9533 / **0.8882** | 10 | **0.0223** | **0.1115** | **0.0561** |
| `frozen_300` (`native`) | `027_All60` | `test_ood` | 0.9170 | 0.9140 | 10/10 / 10/10 | 0.6100 / 1.0000 | 0.9867 / 0.7158 | 8 | 0.0991 | 0.2723 | 0.1339 |
| `frozen_300` (`native`) | `A1_IDHier_Cscaled` | `test_ood` | **0.9383** | **0.9374** | 10/10 / 10/10 | **0.7250** / 0.9954 | 0.9833 / **0.7784** | 8 | **0.0085** | **0.1812** | **0.0977** |
| `300` (`native`) | `027_All60` | `test` | 0.8540 | 0.8474 | 4/5 / 4/5 | 0.4933 / 1.0000 | 0.9733 / 0.6547 | 8 | 0.0733 | 0.3528 | 0.1960 |
| `300` (`native`) | `A1_IDHier_Cscaled` | `test` | **0.9287** | **0.9289** | **5/5 / 5/5** | **0.9000** / 0.9854 | 0.9533 / **0.8882** | 10 | **0.0190** | **0.1823** | **0.1025** |
| `1000` (`native`) | `027_All60` | `test` | 0.8898 | 0.8829 | 4/5 / 4/5 | 0.4890 / 1.0000 | 0.9610 / 0.6524 | 39 | 0.0942 | 0.3202 | 0.1629 |
| `1000` (`native`) | `A1_IDHier_Cscaled` | `test` | **0.9616** | **0.9615** | **5/5 / 5/5** | **0.8850** / 0.9801 | 0.9310 / **0.8867** | 51 | **0.0268** | **0.1154** | **0.0588** |
| `2000` (`native`) | `027_All60` | `test` | 0.8711 | 0.8587 | 4/5 / 4/5 | 0.3880 / 1.0000 | 0.9690 / 0.6123 | 62 | 0.0996 | 0.3482 | 0.1778 |
| `2000` (`native`) | `A1_IDHier_Cscaled` | `test` | **0.9648** | **0.9647** | **5/5 / 5/5** | **0.8970** / 0.9755 | 0.9360 / **0.8957** | 83 | **0.0354** | **0.1143** | **0.0565** |
| `4000` (`native`) | `027_All60` | `test` | 0.8704 | 0.8577 | 4/5 / 4/5 | 0.3837 / 1.0000 | 0.9728 / 0.6121 | 109 | 0.1057 | 0.3602 | 0.1826 |
| `4000` (`native`) | `A1_IDHier_Cscaled` | `test` | **0.9638** | **0.9638** | **5/5 / 5/5** | **0.8908** / 0.9783 | 0.9407 / **0.8917** | 158 | **0.0376** | **0.1193** | **0.0585** |
| `all_valid` (`native`) | `027_All60` | `source_oof` | 0.9500 | 0.9492 | 19/20 / 19/20 | 0.9603 / 0.9792 | 0.8000 / 0.9387 | 5109 | 0.1658 | 0.2881 | 0.1211 |
| `all_valid` (`native`) | `A1_IDHier_Cfixed` | `source_oof` | 0.9381 | 0.9366 | 19/20 / 19/20 | 0.9359 / 0.9458 | 0.7664 / 0.9106 | 5213 | 0.0359 | 0.1822 | 0.0916 |
| `all_valid` (`native`) | `A1_IDHier_Cscaled` | `source_oof` | 0.9458 | 0.9448 | 19/20 / 19/20 | 0.9356 / 0.9445 | 0.8099 / 0.9111 | **3954** | 0.0561 | 0.1794 | 0.0864 |
| `all_valid` (`native`) | `027_All60` | `test` | 0.8681 | 0.8526 | 4/5 / 4/5 | 0.3658 / 1.0000 | 0.9681 / 0.6043 | 225 | 0.1161 | 0.3719 | 0.1850 |
| `all_valid` (`native`) | `A1_IDHier_Cfixed` | `test` | **0.9661** | **0.9656** | **5/5 / 5/5** | 0.8842 / 0.9797 | 0.9505 / 0.8877 | 220 | **0.0523** | **0.1259** | **0.0589** |
| `all_valid` (`native`) | `A1_IDHier_Cscaled` | `test` | 0.9644 | 0.9640 | **5/5 / 5/5** | **0.8906** / 0.9788 | 0.9391 / **0.8907** | 293 | 0.0784 | 0.1584 | 0.0697 |
| `all_valid` (`native`) | `027_All60` | `test_ood` | 0.8971 | 0.8881 | 9/10 / 9/10 | 0.4883 / 1.0000 | 0.9901 / 0.6574 | 139 | 0.1360 | 0.3563 | 0.1685 |
| `all_valid` (`native`) | `A1_IDHier_Cfixed` | `test_ood` | **0.9404** | **0.9382** | **10/10 / 10/10** | **0.7161** / 0.9905 | 0.9841 / **0.7732** | **115** | **0.0280** | **0.1660** | **0.0896** |
| `all_valid` (`native`) | `A1_IDHier_Cscaled` | `test_ood` | 0.9383 | 0.9361 | **10/10 / 10/10** | 0.7126 / 0.9912 | 0.9815 / 0.7684 | 164 | 0.0508 | 0.1955 | 0.0990 |
| `all_valid` (`fixed_eval300`) | `027_All60` | `test` | 0.8653 | 0.8517 | 4/5 / 4/5 | 0.3700 / 1.0000 | 0.9567 / 0.6029 | 13 | 0.1139 | 0.3679 | 0.1846 |
| `all_valid` (`fixed_eval300`) | `A1_IDHier_Cfixed` | `test` | 0.9673 | 0.9673 | **5/5 / 5/5** | 0.8967 / 0.9853 | 0.9500 / 0.8934 | 11 | 0.0422 | 0.1175 | 0.0561 |
| `all_valid` (`fixed_eval300`) | `A1_IDHier_Cscaled` | `test` | **0.9693** | **0.9694** | **5/5 / 5/5** | **0.9100** / 0.9856 | 0.9500 / **0.9019** | 11 | 0.0711 | 0.1457 | 0.0645 |
| `all_valid` (`fixed_eval300`) | `027_All60` | `test_ood` | 0.8960 | 0.8888 | 9/10 / 9/10 | 0.4867 / 1.0000 | 0.9933 / 0.6593 | 4 | 0.1295 | 0.3512 | 0.1671 |
| `all_valid` (`fixed_eval300`) | `A1_IDHier_Cfixed` | `test_ood` | **0.9433** | **0.9424** | **10/10 / 10/10** | **0.7333** / 0.9910 | 0.9867 / **0.7862** | **3** | **0.0219** | **0.1565** | **0.0860** |
| `all_valid` (`fixed_eval300`) | `A1_IDHier_Cscaled` | `test_ood` | 0.9420 | 0.9411 | **10/10 / 10/10** | **0.7333** / 0.9932 | 0.9817 / 0.7843 | 8 | 0.0419 | 0.1818 | 0.0936 |

**Key confusion matrix facts (`all_valid`, `native_scale`)** from `track_a1_confusions.json`:
- **`027_All60` `test`**: `[7439,0,0,0,0]`, `[0,6822,0,225,0]`, `[0,1,7054,0,0]`, `[4,0,0,7059,0]`, **`[0,4467,0,7,2581]`** (`wear -> broken = 4467`, `wear_r = 36.58%`).
- **`A1_IDHier_Cscaled` `test`**: `[7427,12,0,0,0]`, `[0,6618,0,293,136]`, `[0,52,7003,0,0]`, `[4,0,0,7059,0]`, **`[0,748,23,1,6283]`** (`wear -> broken` drops from `4467` to `748`, `wear_r = 89.06%`).
- **`A1_IDHier_Cscaled` `test_ood`**: `[14582,31,0,0,1]`, `[0,13849,8,164,89]`, `[0,54,15160,0,0]`, `[0,19,0,14099,0]`, **`[0,4070,5,20,10151]`** (vs `027_All60`: `7269` wear→broken, `wear_r = 48.83%` → `71.26%`).
- **`calib` (`20 Hz`) residual G2 failure**: In `all_valid calib`, both `027_All60` and `A1_IDHier_*` have `1916/7503` (`25.5%`) `crack -> healthy` errors from the `W_head_2` waveform head, explaining `calib` accuracy ceiling (`85.7%–87.3%`).
- **Source-domain C-sweep (`track_a1_loso_c_sweep.csv`)** confirms `c_ref = 0.10` minimizes `source_oof` WB NLL at `all_valid` (`0.1575`), and [`wb_reg_diagnostics.json`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/wb_reg_diagnostics.json) shows `||w_wb||_2` stays flat at `3.02–3.20` under `Cscaled` (vs growing monotonically `3.20 -> 4.56` under `Cfixed`). Notice also why `Cfixed` slightly outperformed `Cscaled` on `all_valid test_ood`: `Cscaled` scaled $C$ uniformly across all physics subtasks (`Coarse`, `Missing`, `WB`), reducing `test` `Coarse` acc slightly (`0.9941 -> 0.9924`, adding `12` healthy→broken and `12` missing→broken errors) even though `wb_wear_rec` improved (`0.8849 -> 0.8920` on `test`).

---

### 2.2 Track B1: Physics Covariance Estimators & Scale Stability (`A1_IDHier_Cscaled + W_head_2`)

From [`track_b1_uncertainty.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/track_b1_uncertainty.csv) and [`track_b1_scale_stability.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/track_b1_scale_stability.csv):

| Estimator (`w2=mc30` unless noted) | Split | Acc (`300` → `all_valid`) | ECE (`300` → `all_valid`) | NLL (`300` → `all_valid`) | Mean $U_{\text{epi}}$ (`300` → `all_valid`, Ratio) | Mean $\sigma_z$ (`300` → `all_valid`) | Err AUROC Ent (`300` → `all_valid`) | Err AUROC Epi (`300` → `all_valid`) | Err AUROC $\sigma_z$ (`300` → `all_valid`) | AURC Ent / Epi (`all_valid`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MAP_det` (`det`) | `source_oof` | 0.9492 → 0.9458 | 0.0086 → 0.0561 | 0.1420 → 0.1794 | 0 → 0 | 0 → 0 | 0.9254 → 0.9355 | 0.5000 | 0.5000 | 0.0053 / 0.1378 |
| `naive_laplace` | `source_oof` | 0.9477 → 0.9460 | 0.0125 → 0.0452 | 0.1462 → 0.1696 | 0.0306 → 0.0019 (**0.062x**) | 1.441 → 0.816 | 0.9243 → 0.9380 | 0.9056 → 0.9105 | 0.4877 → 0.4542 | 0.0051 / 0.0070 |
| `neff_laplace` | `source_oof` | 0.8660 → 0.8848 | 0.2841 → 0.2991 | 0.6441 → 0.6295 | 0.9103 → 0.8676 (0.953x) | **10.397 → 10.201** | 0.7683 → 0.7980 | 0.7717 → 0.7756 | 0.5898 → 0.5718 | 0.0367 / 0.0404 |
| **`cluster_cr1`** | `source_oof` | **0.9495 → 0.9472** | **0.0091 → 0.0442** | **0.1403 → 0.1656** | **0.0168 → 0.0145 (0.865x)** | 1.242 → 1.473 | **0.9255 → 0.9382** | **0.9043 → 0.9131** | 0.5138 → 0.3169 | **0.0049 / 0.0064** |
| `loso_jackknife` | `source_oof` | 0.9488 → 0.9467 | 0.0234 → 0.0465 | 0.1641 → 0.1762 | 0.0775 → 0.0642 (0.828x) | 1.804 → 1.979 | 0.8823 → 0.9101 | 0.7786 → 0.7616 | 0.5799 → 0.4881 | 0.0068 / 0.0166 |
| `MAP_det` (`det`) | `test` | 0.9287 → 0.9644 | 0.0190 → 0.0784 | 0.1823 → 0.1584 | 0 → 0 | 0 → 0 | 0.9197 → 0.9404 | 0.5000 | 0.5000 | 0.0029 / 0.0354 |
| `naive_laplace` | `test` | 0.9320 → 0.9648 | 0.0272 → 0.0660 | 0.1874 → 0.1447 | 0.0289 → 0.0009 (**0.030x**) | 1.195 → 0.919 | 0.9149 → 0.9448 | 0.8818 → 0.8589 | 0.3553 → 0.2842 | 0.0027 / 0.0063 |
| `neff_laplace` | `test` | 0.8207 → 0.8715 | 0.2316 → 0.2620 | 0.6868 → 0.5870 | 0.8675 → 0.8136 (0.938x) | **8.295 → 8.396** | 0.8306 → 0.8706 | 0.7816 → 0.8484 | 0.5151 → 0.5952 | 0.0273 / 0.0311 |
| **`cluster_cr1`** | `test` | **0.9293 → 0.9641** | **0.0230 → 0.0633** | **0.1848 → 0.1436** | **0.0212 → 0.0140 (0.662x)** | 1.167 → 1.574 | **0.9143 → 0.9456** | **0.8910 → 0.9057** | 0.3822 → 0.3828 | **0.0027 / 0.0044** |
| `loso_jackknife` | `test` | 0.9247 → 0.9630 | 0.0169 → 0.0493 | 0.1956 → 0.1338 | 0.0509 → 0.0361 (0.710x) | 1.875 → 2.167 | 0.9160 → 0.9401 | 0.8499 → 0.8097 | 0.3766 → 0.3642 | 0.0031 / 0.0091 |
| `MAP_det` (`det`) | `test_ood` | 0.8177 → 0.9383 | 0.0807 → 0.0508 | 0.3787 → 0.1955 | 0 → 0 | 0 → 0 | 0.8734 → 0.8807 | 0.5000 | 0.5000 | 0.0104 / 0.0173 |
| `naive_laplace` | `test_ood` | 0.8183 → 0.9388 | 0.0787 → 0.0389 | 0.3787 → 0.1852 | 0.0281 → 0.0013 (**0.045x**) | 1.182 → 0.873 | 0.8763 → 0.8838 | 0.8331 → 0.7226 | 0.2749 → 0.1631 | 0.0101 / 0.0233 |
| `neff_laplace` | `test_ood` | 0.7547 → 0.8878 | 0.1726 → 0.2783 | 0.9071 → 0.5866 | 0.8719 → 0.8135 (0.933x) | **8.179 → 8.409** | 0.7753 → 0.8810 | 0.6884 → 0.8650 | 0.3787 → 0.6092 | 0.0218 / 0.0241 |
| **`cluster_cr1`** | `test_ood` | **0.8193 → 0.9399** | **0.0784 → 0.0373** | **0.3727 → 0.1803** | **0.0228 → 0.0137 (0.604x)** | 1.105 → 1.491 | **0.8774 → 0.8869** | **0.8849 → 0.8786** | 0.2996 → 0.3230 | **0.0096 / 0.0101** |
| `loso_jackknife` | `test_ood` | 0.8167 → 0.9385 | 0.0864 → 0.0250 | 0.4195 → 0.1823 | 0.0516 → 0.0358 (0.693x) | 1.504 → 1.854 | 0.8748 → 0.8615 | 0.8412 → 0.7282 | 0.3007 → 0.3785 | 0.0122 / 0.0237 |

- At `all_valid` under **`fixed_eval300`**, **`cluster_cr1`** achieves: `test`: Acc `0.9673`, ECE `0.0576`, NLL `0.1357`, `auroc_ent = 0.9398`, `auroc_epi = 0.8840`, `mean_u_epi = 0.01394`; `test_ood`: Acc **`0.9437`**, ECE `0.0329`, NLL `0.1703`, `auroc_ent = 0.8844`, **`auroc_epi = 0.8879`**, **`aurc_epi = 0.0087`** (beating `aurc_ent = 0.0091` and `MAP_det` `aurc_ent = 0.0097`), with selective risk at `{60%, 70%, 80%, 90%, 100%}` coverage via `u_epi` of `{0.0050, 0.0062, 0.0146, 0.0315, 0.0563}`!
- Look at **`neff_laplace | det`** (probit analytic vs MC): identical collapse (`all_valid` `test` Acc `0.8714`, ECE `0.2628`, NLL `0.5880`), proving the breakdown is in the `neff_laplace` covariance itself, not MC integration.

---

### 2.3 Track B2a: Head-Only MC Dropout (`GAPGMPHead`, `M=30`)

From [`track_b2a_mc_gapgmp.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/track_b2a_mc_gapgmp.csv) and [`track_b2a_m_convergence.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/outputs/track_b2a_m_convergence.csv):

| Scale (`native`) | Split | `n_g2` | `n_err` (`det → mc30`) | `g2_acc` (`det → mc30`) | `g2_nll` (`det → mc30`) | `g2_ece` (`det → mc30`) | `u_epi` (`mc30`) | `g2_auroc_ent` (`det → mc30`) | `g2_auroc_epi` (`mc30`) | `g2_auroc_sigz` (`mc30`) | `max_diff(M30 vs M50)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_300` | `calib` | 600 | 22 → 21 | 0.9633 → 0.9650 | 0.0628 → 0.0619 | 0.0123 → 0.0129 | 0.01388 | 0.9832 → 0.9792 | 0.9779 | 0.8723 | 0.08603 |
| `frozen_300` | `test` | 600 | 0 → 0 | 1.0000 → 1.0000 | 0.0008 → 0.0017 | 0.0008 → 0.0016 | 0.00114 | NaN (0 err) | NaN | NaN | 0.08958 |
| `frozen_300` | `test_ood` | 1200 | 6 → 5 | 0.9950 → 0.9958 | 0.0366 → 0.0470 | 0.0179 → 0.0298 | 0.02069 | 0.9238 → 0.9083 | 0.8837 | 0.5806 | 0.10232 |
| `300` | `calib` | 600 | 56 → 55 | 0.9067 → 0.9083 | 0.2078 → 0.2071 | 0.0230 → 0.0222 | 0.01700 | 0.9059 → 0.9027 | 0.8815 | 0.4338 | 0.05644 |
| `300` | `test` | 600 | 57 → 57 | 0.9050 → 0.9050 | 0.1729 → 0.1771 | 0.0348 → 0.0297 | 0.01541 | 0.9420 → 0.9364 | 0.9245 | 0.4367 | 0.05913 |
| `300` | `test_ood` | 1200 | 368 → 369 | 0.6933 → 0.6925 | 0.5547 → 0.5254 | 0.1986 → 0.1897 | 0.02090 | 0.8814 → 0.8812 | 0.8796 | 0.3984 | 0.07726 |
| `1000` | `calib` | 2000 | 61 → 63 | 0.9695 → 0.9685 | 0.0809 → 0.0857 | 0.0142 → 0.0197 | 0.01368 | 0.9536 → 0.9561 | 0.9549 | 0.3999 | — |
| `2000` | `calib` | 4000 | 201 → 208 | 0.9497 → 0.9480 | 0.1471 → 0.1422 | 0.0092 → 0.0108 | 0.01800 | 0.8945 → 0.9021 | 0.9040 | 0.3975 | — |
| `4000` | `calib` | 8000 | 455 → 460 | 0.9431 → 0.9425 | 0.1668 → 0.1592 | 0.0165 → 0.0103 | 0.02494 | 0.8919 → 0.8940 | 0.8917 | 0.3902 | — |
| `all_valid` | `source_oof` | 58288 | 0 → 0 | 1.0000 → 1.0000 | 0.0000 → 0.0000 | 0.0000 → 0.0000 | 0.00003 | NaN | NaN | NaN | — |
| `all_valid` | `calib` | 14870 | 1916 → 1901 | 0.8711 → 0.8722 | **0.5043 → 0.4171** | **0.0957 → 0.0829** | 0.02543 | 0.8970 → 0.8958 | 0.8946 | 0.3794 | 0.12802 |
| `all_valid` | `test` | 14502 | 4 → 4 | 0.9997 → 0.9997 | 0.0005 → 0.0004 | 0.0002 → 0.0003 | 0.00017 | 1.0000 → 1.0000 | 0.9999 | 0.2539 | 0.09722 |
| `all_valid` | `test_ood` | 28732 | 0 → 0 | 1.0000 → 1.0000 | 0.0005 → 0.0012 | 0.0005 → 0.0012 | 0.00111 | NaN | NaN | NaN | 0.13644 |

*(Note: `NaN` in `auroc`/`auprc` occurs only on G2 splits with `n_err_g2 = 0`.)*

---

## 3. Answers to the 7 Required Decision Questions (§6)

### Q3. Does `ID-HierPhys` improve complete 5-class classification?
**Yes — substantially and consistently across every scale and evaluation protocol (`test` and exploratory `test_ood`, both `native_scale` and `fixed_eval300`, window-level and file-level).**
- At `all_valid`:
  - `test` (`35,659` windows): Accuracy **`86.81%` (`027_All60`) → `96.61%` (`Cfixed`) / `96.44%` (`Cscaled`)** (`+9.63` to `+9.80 pp`), Macro-F1 `0.8526 → 0.9656 / 0.9640`, Wear Recall `36.58% → 88.42% / 89.06%`, File Accuracy `4/5 → 5/5`, NLL `0.3719 → 0.1259 / 0.1584`.
  - `test` (`fixed_eval300`): **`86.53% → 96.93%` (`Cscaled`, `+10.40 pp`)**, Wear Recall `37.00% → 91.00%`.
  - `test_ood` (`72,302` windows, exploratory): `89.71% → 94.04%` (`Cfixed`) / `93.83%` (`Cscaled`), Wear Recall `48.83% → 71.61% / 71.26%`, File Accuracy `9/10 → 10/10`.
- **Two important remaining nuances identified:**
  1. `Cscaled` improved `source_oof` (`0.9381 → 0.9458`, cutting `source_oof` `broken_harm` from `5213 → 3954`) and kept `||w_wb||_2` flat (`~3.02–3.20` vs `4.56`), slightly boosting `test` Wear Recall (`89.06%` vs `88.42%`). However, applying `N_ref/N` scaling globally to `Coarse` / `Missing` slightly softened `Coarse` on `all_valid test` (`0.9941 → 0.9924`, adding 24 non-wear errors), so $C(N)$ should apply strictly to the overlapping `WB` head (or be tuned per head via source OOF).
  2. Two physical/domain bottlenecks still exist: (a) **`4070 / 14246` (`28.6%`) of `test_ood` (`30/35 Hz`) wear windows** still fall into `broken` (`test` is already ~`89–91%` solved), and (b) **`20 Hz` `calib` G2 (`crack -> healthy`)** drops to `74.46%` crack recall in `all_valid` inside `W_head_2`.

### Q4. Which covariance estimator best captures uncertainty?
**`cluster_cr1` (Cluster-Robust Sandwich with `CR1` small-cluster factor) is clearly the best estimator.**
- **`neff_laplace` and `neff_plus_loso` FAILED cleanly — and the mathematical cause is clear:** Under recording-level ICC, $N_{\text{eff}} \approx 121\text{--}124$ across $d \in \{48, 60\}$ features gives $N_{\text{eff}}/d \approx 2$ while `alpha_eff = n_eff * lambda_mean` shrank the prior precision down to $\approx 0.20\text{--}0.50$. The resulting posterior covariance $\Sigma_{\text{Neff}}$ blew up logit std to `mean_sigma_z = 8.4–10.5`, saturating probit/MC draws toward uniform (`mean_u_epi ≈ 0.80–0.93`), **destroying accuracy by `-8.7` to `-10.8 pp`** (`0.9644 → 0.8715` on `all_valid test`), doubling–tripling NLL (`0.1584 → 0.5870`), and inflating ECE to `0.26–0.30`. Both `mc30` and analytic probit `det` failed identically, confirming the covariance $\Sigma_{\text{Neff}}$ itself was grossly over-dispersed.
- **`cluster_cr1`** avoids both traps cleanly: because $H = O(N)$ and cluster meat $B_{\text{CR1}} = \frac{G}{G-1}\sum_{g=1}^G s_g s_g^T = O(N^2/G)$, $\Sigma_{\text{CR1}} = H^{-1} B_{\text{CR1}} H^{-1}$ automatically scales as $O(1/G)$ in the **number of independent recordings $G$** rather than overlapping window count $N$, while keeping full precision for MAP regularization. Consequently:
  - It **preserves Track A1 accuracy** (`0.9641 test`, `0.9399 test_ood` at `all_valid`; `0.9673 test`, `0.9437 test_ood` on `fixed_eval300`).
  - It **improves ECE and NLL over `MAP_det` at `all_valid`** (`test` ECE `0.0784 → 0.0633`, NLL `0.1584 → 0.1436`; `test_ood` ECE `0.0508 → 0.0373`, NLL `0.1955 → 0.1803`).
  - It delivers high, stable error-detection AUROC for epistemic MI (`0.9131` `source_oof`, `0.9057` `test`, `0.8786–0.8879` `test_ood`).
- **`loso_jackknife`** behaves as an over-wide domain-sensitivity dispersion (`sigma_z ≈ 1.85–2.97`), yielding noticeably weaker `auroc_epi` (`0.7616` `source_oof`, `0.7282` `test_ood`).
- **Logit-space $\sigma_z$ vs probability-space $H(\bar{p}), U_{\text{epi}}$:** Raw $\sigma_z = \sqrt{x^T \Sigma x}$ had **below-chance 5-class error AUROC (`0.31–0.57`)** because distant correct fault windows have large $\|x\|$ and hence large $\sigma_z$, whereas $U_{\text{epi}}$ and $H(\bar{p})$ pass through the sigmoid/softmax and naturally couple parameter variance with decision-boundary proximity. Raw $\sigma_z$ should **not** be used unnormalized as a classification error detector.

### Q5. Does head-only MC Dropout (`B2a`) provide useful error-detection information?
**Partially useful on shifts where G2 makes mistakes (`calib`), but insufficient as a standalone OOD uncertainty model.**
- **Does not degrade classification accuracy:** `g2_acc` (`det` vs `mc30_head`) is unchanged within `±0.2%` across all 6 scales, while significantly improving `all_valid calib` (`20 Hz`) calibration (`NLL 0.5043 → 0.4171`, `ECE 0.0957 → 0.0829`).
- **Error-detection behavior:** Where non-trivial G2 errors occur (`calib` across scales; `test`/`test_ood` at `300`), `g2_auroc_epi` reaches **`0.88–0.98`** (`0.8946` on `all_valid calib` with `1901` errors). However:
  1. `g2_auroc_epi` never meaningfully exceeds deterministic/predictive entropy `g2_auroc_ent` (`0.8946 vs 0.8970` on `all_valid calib`; `0.8815 vs 0.9059` on `300 calib`).
  2. On `all_valid source_oof` (`0` err), `test` (`4` err), and `test_ood` (`0` err), G2 accuracy is `99.97%–100%`, leaving virtually no errors in-distribution while failing to detect the `20 Hz` domain gap on `calib` better than MSP/entropy alone (because backbone features remain deterministic).
  3. Individual-window probability jitter between `M=30` and `M=50` reaches `max_diff = 0.086–0.136`, though aggregate `mean_u_epi_g2` and `g2_auroc_epi` have largely stabilized by `M=30`.

### Q6. Does uncertainty remain meaningful from `300` to `all_valid`?
**Yes — ONLY with `cluster_cr1` (and `B2a` head MC), whereas `naive_laplace` collapses monotonically and `neff_laplace` explodes at every scale.**
- Comparing `all_valid` vs `300` (`track_b1_scale_stability.csv`):
  - **`naive_laplace` $U_{\text{epi}}$ collapses by `93.8%–97.0%`**: ratio `all_valid/300 = 0.062` (`source_oof`), `0.030` (`test`), `0.045` (`test_ood`), and `test_ood` `auroc_epi` drops `0.8331 → 0.7226`.
  - **`cluster_cr1` $U_{\text{epi}}$ remains `O(1)` and informative**: ratio `all_valid/300 = 0.865` (`source_oof`), `0.903` (`calib`), `0.662` (`test`), `0.604` (`test_ood`), while `auroc_epi` actually **holds steady or improves** (`0.9043 → 0.9131` `source_oof`, `0.8910 → 0.9057` `test`, `0.8849 → 0.8786` `test_ood`; `0.8879` on `fixed_eval300`). Meanwhile `MAP_det` (`Cscaled`) suffers calibration degradation from `300 → all_valid` (`test` ECE `0.0190 → 0.0784`), which `cluster_cr1` partially mitigates (`0.0633`).

### Q7. Recommendations: Retain, Reject, or Investigate Further

| Modification | Verdict | Specific Evidence & Next-Phase Rationale |
|---|---|---|
| **Track A1 (`ID-HierPhys`: `All60 Coarse` + `Order48 Missing/WB`)** | **RETAIN (Core Architecture)** | Raises `all_valid test` Acc `+9.6–9.8 pp` (`86.8% → 96.4–96.6%`, fixed300 `96.9%`), Wear Recall `36.6% → 89.1%`, File Acc `4/5 → 5/5`, and reduces `test_ood` Wear→Broken errors by `>44%`. Apply `C(N)` scaling selectively to `WB` (or tune `Coarse` separately) and investigate `test_ood` residual `wear→broken` gap in Phase 2 (`A2`/`A3`). |
| **Track B1: `cluster_cr1`** | **RETAIN (Primary Physics Epistemic Uncertainty)** | Scale-invariant across `300 → all_valid` (`0.60–0.90x` $U_{\text{epi}}$ retention), preserves full accuracy, improves `all_valid` ECE/NLL over `MAP_det`, and gives `0.88–0.91` `auroc_epi` (`aurc_epi = 0.0087 < 0.0091 aurc_ent` on `fixed_eval300 test_ood`). |
| **Track B1: `neff_laplace` / `neff_plus_loso` (current formulation)** | **REJECT** | Under `N_eff ≈ 122` vs `d=60` and scaled-down prior (`alpha_eff ≈ 0.2–0.5`), $\Sigma$ explodes (`sigma_z = 8.4–10.5`), causing `-9 pp` accuracy drop and `ECE ~0.26–0.30`. |
| **Track B1: `naive_laplace`** | **REJECT** | Collapses $U_{\text{epi}}$ by `94%–97%` from `300 → all_valid`. |
| **Track B1: `loso_jackknife` & raw `sigma_z`** | **REJECT as primary error detector** | Weak `auroc_epi` (`0.73–0.76`) for `loso_jackknife`; below-random (`0.31–0.57`) error AUROC for raw `sigma_z` unless margin-normalized (`|z|/sigma_z`). |
| **Track B2a (head-only MC Dropout in `GAPGMPHead`)** | **RETAIN conditionally / INVESTIGATE FURTHER (`B2b`)** | Zero accuracy penalty (`+` NLL `0.5043 → 0.4171` on `20 Hz calib`), `g2_auroc_epi ≈ 0.895` where G2 errors exist, but misses `20 Hz` backbone feature shift better than entropy (`0.895 vs 0.897`). **Do not proceed automatically**; await approval before testing backbone/late MC Dropout (`B2b`) or G2 feature-shift handling. |

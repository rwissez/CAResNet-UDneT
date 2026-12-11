# 09 — External Validation Protocol (Untouched `40–55 Hz` WT-Planetary & Specimen Expansion)

**Reference Downloader**: [scripts/download_wt.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/scripts/download_wt.py).

---

## 1. Why Current `test` (`25 Hz`) and `test_ood` (`30/35 Hz`) Are Insufficient Confirmatory Evidence

1. **Limited Physical Specimens**: Across the entire `all_valid` corpus (`287,712` windows), there are only **`40` `.MAT` recordings**: `20` `source_oof` (`Cond 1`), `5` `calib` (`20 Hz`, `Cond 2`), `5` `test` (`25 Hz`, `Cond 2`), and `10` `test_ood` (`30/35 Hz`, `Cond 2`)—i.e., **only `1` Wear file per speed** (`W2_25.MAT`, `W2_30.MAT`, `W2_35.MAT`). Paired 95% cluster CIs at $F=5$ or $F=10$ span `4–10 pp`, crossing zero between `E1_SP_ridge_g005` (`0.9476`) and `A1_Cscaled_wb_only` (`0.9399`). `[Directly supported by experimental evidence]`
2. **Retrospective Feature Selection Risk (`Order48` / `Excl12`)**: The 12-feature exclusion defining `Order48` was discovered after inspecting Condition-2 failures in branches `021–027`. Therefore all Phase 2.5 `Order48` results on `20–35 Hz` are **exploratory** until confirmed on untouched recordings that played zero role in feature engineering, regularization design, or speed-projection tuning. `[Directly supported by experimental evidence]`

---

## 2. Explicit Scope Distinction: Unseen-Speed vs Cross-Platform Generalization

From [scripts/download_wt.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/scripts/download_wt.py), the upstream repository (`Liudd-BJUT/WT-planetary-gearbox-dataset`) stores higher-speed operating regimes beyond our currently downloaded `20/25/30/35 Hz` subset (`40/45/50/55 Hz`, subject to live GitHub LFS availability check).

- **What `40–55 Hz` WT-Planetary Tests**: Genuine **unseen-speed extrapolation beyond the `[20, 35] Hz` training range** (`SpeedProj` linear extrapolation + `Order48` stability) on balanced 5-class faults. `[Requires additional experiments]`
- **What `40–55 Hz` WT-Planetary Does NOT Test**: Because those recordings come from the **exact same BJUT test rig and gear specimens**, strong accuracy on `40–55 Hz` **cannot** be claimed as cross-device, cross-sensor-mount, or cross-specimen physical generalization. Cross-rig claims require an independent external planetary/helical gearbox benchmark (with verified tach/encoder availability for 8-rev angle resampling). `[Supported by mathematical derivation]`

---

## 3. Zero-Peeking Preregistered Protocol Before Execution

Prior to downloading or running `40–55 Hz` data (`--speeds 40 45 50 55` via [scripts/download_wt.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/scripts/download_wt.py)):

1. **Freeze Entire Inference Pipeline First**: Lock exact model artifact from `source_oof`-selected `E1_SP_ridge_g005` (with `E1_Comb_rawcenter_resid` as preregistered co-candidate), `hybrid_cr1_fp_null` (`alpha_0^* = 10.0`), `node_wise_no_bias` temperatures (`T_c=1.7082, T_m=0.8049, T_wb=1.1289, T_g2=3.7358`), and frozen `W_head_2` `GAP+GMP` checkpoints (`M=30`). **Zero parameter, threshold, or feature changes permitted after unsealing `40–55 Hz`.** `[Requires additional experiments]`
2. **Pre-Run Integrity Checks**: Verify SHA/file counts, load torque/speed metadata, fault labels `{healthy, broken, missing_tooth, root_crack, wear}`, tachometer zero-crossings / resampling validity, and confirm **zero file overlap** with existing `40` `.MAT` files. `[Requires additional experiments]`
3. **Confirmatory Primary & Secondary Endpoints**:
   - **Primary**: 5-class Accuracy, Macro-F1, Wear Recall, Broken Recall, `BrokenHarm`, and recording-level file accuracy across `B0_W_CAResNet`, `027_GAPGMP_D2`, `A1_IDHier_SelCwb`, `E1_SP_ridge_g005`, and `E1_Comb_rawcenter_resid` (including cluster-bootstrap CIs vs `A1` and `027`).
   - **Secondary (Uncertainty)**: NLL, ECE, Brier, `AUROC(U_epi)`, `AUROC(SNR_z)`, `AURC`, and `Risk@80` under `hybrid_plus_mc`.
   - **Falsification Criterion**: If `SpeedProj` linear extrapolation $(s - \bar{s})\beta_{\text{spd}}$ **over-corrects** at `45–55 Hz` (nonlinear high-speed degradation causing `E1_SP_ridge_g005 < A1_IDHier_SelCwb` on `test_ext`), abandon raw linear extrapolation or clamp speed extrapolation before retraining. `[Plausible but not yet experimentally validated]`
4. **Statistical Power Requirement**: With only ~20 files across 4 speeds × 5 classes, report exact per-file results and cluster CIs rather than window-level significance claims; pair with a second physical test rig to establish cross-specimen generalization. `[Supported by mathematical derivation]`

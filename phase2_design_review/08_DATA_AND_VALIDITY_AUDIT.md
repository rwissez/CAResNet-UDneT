# 08. Data & Experimental Validity Audit

**Verified Sources:** [`all_valid_meta.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/full_data_study/cache/all_valid_meta.csv), [`scale_indices.json`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/full_data_study/cache/scale_indices.json), [`manifest.json`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/full_data_study/cache/manifest.json), [`EXTERNAL_DATASET_AUDIT.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/full_data_study/EXTERNAL_DATASET_AUDIT.md), and our Phase 2 table [`file_inventory_40.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/audit_tables/file_inventory_40.csv).

---

## 1. Complete 40-File Inventory, Overlap & Sampling Verification

- **40 Original `.MAT` Recordings Fully Accounted For (`287,712` total `all_valid` windows):**
  - `train` (`source_oof`): **`20` files** (`Condition 1`, `4 speeds {20, 25, 30, 35 Hz} × 5 classes`), **`143,404`** windows (`7,055–7,831` windows/file).
  - `calib`: **`5` files** (`Condition 2`, `20 Hz × 5 classes`: `N2_20`, `B2_20`, `M2_20`, `R2_20`, `W2_20`), **`36,347`** windows (`7,055–7,503` windows/file).
  - `test`: **`5` files** (`Condition 2`, `25 Hz × 5 classes`: `N2_25`, `B2_25`, `M2_25`, `R2_25`, `W2_25`), **`35,659`** windows (`7,047–7,439` windows/file).
  - `test_ood` *(strictly exploratory)*: **`10` files** (`Condition 2`, `{30, 35 Hz} × 5 classes`), **`72,302`** windows (`7,055–7,775` windows/file) `[Directly supported by existing experimental evidence]`.
- **Scale-Ladder Nested Construction (`scale_indices.json`):** `300 (12,000) -> 1000 (40,000) -> 2000 (80,000) -> 4000 (160,000) -> all_valid (287,712)` evenly subsamples windows within the exact same 40 files (`300/1000/2000/4000` per file vs all stride-`2048` windows) `[Directly supported by existing experimental evidence]`.
- **Zero Data Leakage Between Splits:** Independent verification confirmed **0 overlapping window indices** across `train/calib/test/test_ood` (`287,712` unique out of `287,712`) and **0 overlapping filenames** across splits `[Directly supported by existing experimental evidence]`.
- **Preprocessing Parity:** [`manifest.json`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/full_data_study/cache/manifest.json) L98 confirms `max_abs_diff_vs_024_features_300 = 0.0` (exact match between cached `all_valid_physics.npy` and canonical `024/outputs/features_300/`) `[Directly supported by existing experimental evidence]`.

---

## 2. Window Overlap, Intraclass Correlation (ICC), and Effective Sample Size ($N_{\text{eff}}$)

Every `all_valid` file uses fixed stride **`2048` samples** (`42.67 ms` at `48 kHz`) across `~300.7–334.2 s` recordings (`file_inventory_40.csv`):
- **Waveform window (`4096` samples):** Exact **`50.0%` sample overlap** between adjacent windows across all 40 files `[Directly supported by existing experimental evidence]`.
- **Physics 8-revolution window (`ceil(8 * 48000 / speed)` samples):**
  - At `20 Hz`: `19,200` samples → **`89.33%` adjacent physics-context overlap** (`19,200 - 2048 = 17,152` shared samples per step!).
  - At `25 Hz`: `15,360` samples → **`86.67%` physics overlap**.
  - At `30 Hz`: `12,800` samples → **`84.00%` physics overlap**.
  - At `35 Hz`: `10,972` samples → **`81.33%` physics overlap** `[Directly supported by existing experimental evidence]`.

**Consequence (`ICC` and $N_{\text{eff}}$ Audit, `phase1_repro_check.json`):**  
Because windows are drawn from stationary continuous recordings of single test specimens, within-recording correlation (`ICC`) caps effective independent window information sharply regardless of sampling stride:
- `Coarse` (`F = 20` files, `143,404` windows): `ICC = 0.3206` → **$N_{\text{eff}} = 62.36$** (`0.043%` of window count).
- `Missing` (`F = 12` files, `85,116` windows): `ICC = 0.1628` → **$N_{\text{eff}} = 73.66$**.
- `WB` (`F = 8` files, `56,696` windows): `ICC = 0.0835` → **$N_{\text{eff}} = 95.65$** `[Directly supported by existing experimental evidence]`.

**287,712 `all_valid` windows are NOT 287,712 independent samples.** Drawing more overlapping windows reduces *within-file sampling variance* slightly, leaving **file-level systematic shifts completely unchanged**.

---

## 3. Four-Tier Statistical Independence Hierarchy & Scientific Implications

| Independence Tier | Count in Current Dataset | What Variations Are Tested Across Units? | Statistical Implication |
|---|---|---|---|
| **Tier 1: Windows (`all_valid`)** | **`287,712`** (`143,404` train) | Short-time phase & local noise (`50%` wave / `81–89%` phys overlap) | Overstates effective sample size by `1,500–2,300×`; `naive_laplace` collapses `U_epi` `[Directly supported by existing experimental evidence]` |
| **Tier 2: Recordings (`.MAT` files)** | **`40`** (`20` train, `5` calib, `5` test, `10` ood) | Operating speed (`20–35 Hz`) + Load condition (`Cond 1 vs 2`) | **Only `F=8` recordings (`4 B1 + 4 W1`) train `WB`** (`CR1` rank $\le 8$, `test` has only `1` file/class!) `[Directly supported by existing experimental evidence]` |
| **Tier 3: Machined Fault Specimens** | **`5` physical gears** (`1` per fault class) | True geometric fault variations | **All splits (`train`, `calib`, `test`, `test_ood`) test the SAME 5 gears across loads/speeds** (`EXTERNAL_DATASET_AUDIT.md`) `[Directly supported by existing experimental evidence]` |
| **Tier 4: Test Rig / Platform** | **`1` BJUT Planetary Rig** | Geometry, housing resonances, sensor mountings | No cross-rig generalization proven yet (`MCC5-THU` is parallel-shaft, `12.8 kHz`) `[Directly supported by existing experimental evidence]` |

---

## 4. Metric Consistency & Required Confirmatory Governance

- **Metric parity audited:** `phase1_study`, `full_data_study`, and `verify_phase2_audit.py` use identical class indices `(0..4)`, identical `10`-bin ECE, Brier, NLL, and file-level aggregation (`vote` & `mean_prob`). **Note on `fixed_eval300` vs `native_scale`:** Reporting both removes any artifact from `20 Hz` vs `25 Hz` window length counts (e.g., `A1_Cscaled` `all_valid test`: `0.9644` `native` vs `0.9693` `fixed_eval300`) `[Directly supported by existing experimental evidence]`.
- **Mandatory Next-Stage Dataset Expansion Governance:**
  1. Download and lock the **`40` untouched higher-speed WT-Planetary recordings (`40, 45, 50, 55 Hz`)** verified on `Liudd-BJUT/WT-planetary-gearbox-dataset` (`EXTERNAL_DATASET_AUDIT.md`) as a **sealed high-speed extrapolation holdout** (never inspected during development/tuning) `[Requires additional experiments]`.
  2. Prepare **`MCC5-THU`** (`12.8 kHz`, two-stage parallel-shaft) strictly as a **cross-rig OOD escalation benchmark** (`s_shift -> HUMAN_REVIEW` rate) rather than pretending fixed `WT-Planetary` kinematics apply directly `[Directly supported by existing experimental evidence]`.
  3. Explicitly disclose **single-specimen-per-class (`Tier 3 = 5`)** as a scientific scope boundary in any manuscript `[Directly supported by existing experimental evidence]`.

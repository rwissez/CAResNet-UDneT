# Branch 027 Existing Experimental Results Independent Verification (`EXPERIMENT_RESULT_VERIFICATION.md`)

---

## 1. Artifact & Checkpoint Reproducibility Audit (`027/outputs/formal_20261210/`)

| Artifact | Verification Procedure | Max Abs Diff vs Saved CSV | Status |
|---|---|---|---|
| `A/{attn, gap_gmp, flatten, gap}_fold{0..3}.pt` & `A/source_oof.csv` | Reloaded fold checkpoints + `A/fold_cache/fold_{0..3}.pt`, reran forward pass | **`3.28e-07`** | **INDEPENDENTLY VERIFIED** |
| `A/head2_full.pt` & `A/{calib, test, test_ood}.csv` | Reloaded `head2_full.pt` (`gap_gmp`, 40ep) + `015/feature_cache/{calib,test,test_ood}.pt` | `calib: 2.47e-07`, `test: 2.42e-07`, `test_ood: 2.43e-07` | **INDEPENDENTLY VERIFIED** |
| `B_last/fold{0..3}.pt` & `B_last/source_oof.csv` | Verified 4 fold checkpoints, manifests, 20 epochs logged | `source_oof` only (`calib/test/test_ood` missing) | **PARTIALLY COMPLETED** |
| `B_full`, `C_lambda_{0.5,1,2}`, `D`, `E` | No formal artifacts (`train.stderr.log` crashed at `B_full` launch) | — | **INTERRUPTED / NOT EXECUTED** (do not cite `smoke_20261210` or `smoke_d`) |

---

## 2. Conditional Group-2 Performance vs. End-to-End Hierarchical 5-Class Audit (`027-A` Winner `gap_gmp`)

> **Mandatory Distinction**: `027-A`'s `100%` (`test`) and `99.5%` (`test_ood`) apply **only** to **ground-truth Group-2 windows** (`healthy` vs `root_crack`, `2` files in `calib`/`test`, `4` files in `test_ood`), NOT to 5-class diagnostic accuracy.

| Split | Oracle Group-2 Acc (`N_win` / `N_files`) | Oracle Healthy Rec / Prec | Oracle Root-Crack Rec / Prec | Binary Confusion `[H, R]` | Per-File Oracle Acc | `P` Routed-to-G2 End-to-End Acc (`N_routed`, `G1->G2 FN`, `G2->G1 FP`) |
|---|---:|---:|---:|---|---|---:|
| **`source_oof`** | **100.0%** (`2400` / `8`) | 100% / 100% | 100% / 100% | `[[1200,0],[0,1200]]` | All `8` files `1.0000` | **95.71%** (`2492`, `FN=107`, `FP=15`) |
| **`calib`** | **96.33%** (`600` / `2`) | 100% / 93.17% | 92.67% / 100% | `[[300,0],[22,278]]` | `N2_20: 1.0`, `R2_20: 0.9267` | **86.04%** (`666`, `FN=71`, `FP=5`) |
| **`test`** | **100.0%** (`600` / `2`) | 100% / 100% | 100% / 100% | `[[300,0],[0,300]]` | `N2_25: 1.0`, `R2_25: 1.0` | **97.01%** (`602`, `FN=18`, `FP=16`) |
| **`test_ood`** (探索) | **99.50%** (`1200` / `4`) | 99.00% / 100% | 100% / 99.01% | `[[594,6],[0,600]]` | `N2_30: 0.9967, N2_35: 0.9833, R2_30/35: 1.0` | **98.01%** (`1207`, `FN=19`, `FP=12`) |

---

## 3. End-to-End 5-Class Integration (`027-A + 024 P/WB` vs Frozen `024/E2` & `024/E2b` on Identical Windows)

| Split | `024/E2` 5-Cls Acc / F1 / File | `024/E2b` 5-Cls Acc / F1 / Healthy Rec | `027-A + 024 P/WB` 5-Cls Acc / F1 / Healthy Rec / Crack Rec | Fixed vs `024/E2b` | Harmed vs `024/E2b` |
|---|---:|---:|---:|---:|---:|
| **`source_oof`** (`6000`) | 97.48% / 0.9746 / `20/20` | **97.57%** / **0.9755** / 98.67% | 97.45% / 0.9744 / 98.75% / 100.0% | `2` | `9` |
| **`calib`** (`1500`) | **79.60%** / **0.7538** / `4/5` | 79.33% / 0.7490 / 98.33% | 78.33% / 0.7378 / 98.33% / 92.67% | `5` | `20` |
| **`test`** (`1500`) | 85.93% / 0.8491 / `4/5` | **87.27%** / **0.8658** / 95.00% | **87.27%** / **0.8658** / 95.00% / 99.67% | `0` | `0` |
| **`test_ood`** (`3000`, 探索) | 87.73% / 0.8737 / `9/10` | 88.53% / 0.8828 / 85.50% | **90.83%** / **0.9058** / **97.00%** / 99.67% | **`69`** | **`0`** |

**Key Audit Conclusion**:
1. Conditional Group-2 accuracy (`100%` / `99.5%`) hides **`71` (`calib`), `18` (`test`), and `19` (`test_ood`)** upstream `G1->G2` coarse-routing errors (`P` routing true tooth faults into $G_2$).
2. On `test`, `027-A` matches `024/E2b` identically (`0` fixed, `0` harmed); on `calib` and `source_oof`, `027-A` (`gap_gmp`) introduces slightly more errors (`20` and `9` harmed on `R2_20`) than `fc_5` renormalization; on exploratory `test_ood`, `027-A` fixes **`69`** `N2_30/35` `healthy -> root_crack` errors with **`0` new errors**.
3. Formal `027-B`, `027-C`, `027-D`, and `027-E` must now be completed (after fixing `P0-2` and `P1-1` in `027/run_027.py`) to obtain complete pipeline evidence.

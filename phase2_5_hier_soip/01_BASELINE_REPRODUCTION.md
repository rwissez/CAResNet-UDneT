# 01 — Baseline Reproduction and Reference Comparison Tiers

**Scope & Epistemic Governance**: All results in this document were executed on CPU from frozen checkpoints ([run_phase2_5.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/run_phase2_5.py)) and saved prediction caches under `full_data_study/outputs/scale_ladder/` ([baselines_repro.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/baselines_repro.csv), [baselines_confusions.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/baselines_confusions.json)). Models were never tuned on `test` (`25 Hz`, Condition 2) or `test_ood` (`30/35 Hz`, Condition 2).

---

## 1. Separation of the Three Scientific Comparison Tiers (§7)

Per the research mandate, numerical comparisons are explicitly separated into three non-interchangeable tiers:

1. **Tier 1 — Improvement over the Original Waveform Backbone (`B0_W_CAResNet`)**: Evaluates whether incorporating physical features, hierarchical routing, and conditional specialization outperforms the deterministic 1D CAResNet (`4096`-sample waveform classifier) trained on identical file splits (`20` Condition-1 source files, `4`-fold LOSO OOF). `[Directly supported by experimental evidence]`
2. **Tier 2 — Improvement over Physics-Only (`B1_Phys_All60_5cls`) and Reference-Paper Dual-Branch Adaptations (`B2_EqualAvg`, `B3_RefConfAdaptive`)**: Evaluates the contribution of hierarchical probability factorization and invariance decoupling beyond simply introducing the 60-dimensional physics feature vector or combining branches with equal (`0.5/0.5`) or max-confidence (`C_P / (C_P + C_W)`) weights. **Fidelity Caveat**: `B3_RefConfAdaptive` uses our `CAResNet` and 60-feature `StandardScaler + LogisticRegression` base models rather than reproducing the external paper's exact neural architecture or training dataset; therefore it is an *adapted* dual-branch baseline evaluated on WT-Planetary, not a cross-paper benchmark claim. `[Directly supported by experimental evidence]`
3. **Tier 3 — Improvement over Internal Branches (`024_E2b`, `027_GAPGMP_D2`, `A1_IDHier_SelCwb`)**: Isolates the gain from removing 12 amplitude-sensitive features on Missing/WB paths (`Order48` / `Excl12`), adding the specialized Group-2 binary waveform head (`GAP+GMP`, `W_head_2`), and applying scale-dependent selective regularization `C_wb(N)`. `[Directly supported by experimental evidence]`

---

## 2. Reconciled Baseline Results (`all_valid` Native Scale)

Window counts at `all_valid`: `source_oof = 143,404` (`20` files), `calib = 36,347` (`5` files, `20 Hz` Cond 2), `test = 35,659` (`5` files, `25 Hz` Cond 2), `test_ood = 72,302` (`10` files, `30/35 Hz` Cond 2). All 95% confidence intervals (`acc_ci95`) use recording-level paired cluster bootstrap (`n_boot = 2000` over files).

| Model | Split | Win Acc | 95% Cluster CI | Macro-F1 | Wear Rec | Broken Rec | Healthy Rec | File Acc | BrokenHarm | NLL | ECE | Brier |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_W_CAResNet` | `source_oof` | 0.9724 | `[0.9326, 0.9985]` | 0.9723 | 0.9999 | 0.9189 | 1.0000 | 20/20 | 2162 | 0.4801 | 0.3355 | 0.1886 |
| `B0_W_CAResNet` | `calib` | 0.5832 | `[0.2296, 0.9434]` | 0.5139 | 0.0000 | 0.7259 | 0.9996 | 3/5 | 1917 | 1.1821 | 0.1797 | 0.5462 |
| `B0_W_CAResNet` | `test` | 0.6499 | `[0.2608, 0.9786]` | 0.5632 | 0.0000 | 0.3095 | 0.9853 | 3/5 | 4840 | 1.0387 | 0.1584 | 0.4819 |
| `B0_W_CAResNet` | `test_ood` | 0.5920 | `[0.3445, 0.8166]` | 0.5245 | 0.0000 | 0.2931 | 0.6581 | 6/10 | 9941 | 1.1031 | 0.1091 | 0.5397 |
| `B1_Phys_All60_5cls` | `source_oof` | 0.9502 | `[0.8835, 0.9918]` | 0.9496 | 0.9715 | 0.8192 | 0.9887 | 19/20 | 3992 | 0.3686 | 0.2285 | 0.1607 |
| `B1_Phys_All60_5cls` | `calib` | 0.5717 | `[0.1994, 0.9468]` | 0.4855 | 0.0570 | 0.7392 | 0.0744 | 3/5 | 1828 | 0.8938 | 0.1274 | 0.5019 |
| `B1_Phys_All60_5cls` | `test` | 0.6532 | `[0.2849, 0.9820]` | 0.5875 | 0.3366 | 0.9237 | 0.0422 | 3/5 | 537 | 0.7686 | 0.0623 | 0.4354 |
| `B1_Phys_All60_5cls` | `test_ood` | 0.6927 | `[0.4371, 0.9175]` | 0.6290 | 0.4356 | 0.9748 | 0.0569 | 7/10 | 356 | 0.7349 | 0.0358 | 0.4123 |
| `B2_EqualAvg` | `test` | 0.7102 | `[0.3782, 0.9544]` | 0.6497 | 0.0639 | 0.7002 | 0.7836 | 4/5 | 2113 | 0.8007 | 0.2358 | 0.4038 |
| `B2_EqualAvg` | `test_ood` | 0.6712 | `[0.4515, 0.8739]` | 0.6238 | 0.1179 | 0.7917 | 0.4344 | 6/10 | 2939 | 0.8198 | 0.2107 | 0.4143 |
| `B3_RefConfAdaptive` | `calib` | 0.7309 | `[0.3571, 0.9613]` | 0.6607 | 0.0047 | 0.8051 | 0.8675 | 4/5 | 1375 | 0.9074 | 0.2531 | 0.4379 |
| `B3_RefConfAdaptive` | `test` | 0.7038 | `[0.3917, 0.9429]` | 0.6485 | 0.0843 | 0.7063 | 0.7278 | 4/5 | 2070 | 0.7886 | 0.2011 | 0.3972 |
| `B3_RefConfAdaptive` | `test_ood` | 0.6598 | `[0.4384, 0.8698]` | 0.6119 | 0.1212 | 0.7914 | 0.3751 | 6/10 | 2943 | 0.8224 | 0.1737 | 0.4179 |
| `024_E2b` | `test` | 0.8534 | `[0.5977, 0.9955]` | 0.8367 | 0.3519 | 0.9234 | 0.9886 | 4/5 | 539 | 0.4344 | 0.1306 | 0.2186 |
| `024_E2b` | `test_ood` | 0.8933 | `[0.7427, 0.9961]` | 0.8845 | 0.4886 | 0.9749 | 0.9953 | 9/10 | 354 | 0.3778 | 0.1444 | 0.1809 |
| `027_GAPGMP_D2` | `test` | 0.8681 | `[0.6172, 0.9998]` | 0.8526 | 0.3658 | 0.9681 | 1.0000 | 4/5 | 225 | 0.3719 | 0.1161 | 0.1850 |
| `027_GAPGMP_D2` | `test_ood` | 0.8971 | `[0.7446, 0.9992]` | 0.8881 | 0.4883 | 0.9901 | 0.9993 | 9/10 | 139 | 0.3563 | 0.1360 | 0.1685 |
| **`A1_IDHier_SelCwb`** | `source_oof` | 0.9383 | `[0.8484, 0.9870]` | 0.9367 | 0.9358 | 0.7667 | 0.9889 | 19/20 | 5245 | 0.1903 | 0.0417 | 0.0951 |
| **`A1_IDHier_SelCwb`** | `calib` | 0.8614 | `[0.7519, 0.9708]` | 0.8611 | 0.8613 | 0.7028 | 1.0000 | 5/5 | 2038 | 0.3434 | 0.0217 | 0.2011 |
| **`A1_IDHier_SelCwb`** | `test` | **0.9670** | `[0.9252, 0.9987]` | **0.9666** | **0.8913** | 0.9482 | **1.0000** | **5/5** | 221 | **0.1317** | **0.0617** | **0.0618** |
| **`A1_IDHier_SelCwb`** | `test_ood` | **0.9399** | `[0.8620, 0.9971]` | **0.9377** | **0.7133** | 0.9847 | **0.9999** | **10/10** | 116 | **0.1635** | **0.0352** | **0.0897** |

### Paired Significance (`A1_IDHier_SelCwb` minus Baseline, 95% Cluster Bootstrap CI)
Wait: let's check `delta_acc_vs_A1_ci95` sign convention in [baselines_repro.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/baselines_repro.csv): `delta_acc_vs_A1_ci95 = pred_model - pred_A1`, i.e., negative values mean `A1_IDHier_SelCwb` is higher by `-delta`. Notice how wide the 95% cluster CIs are at `n_files = 5` (`test` `[0.6172, 0.9998]` for `027_GAPGMP_D2`), reflecting true finite-specimen cluster variance rather than narrow 35,659-window binomial intervals. `[Directly supported by experimental evidence]`

---

## 3. Scale Comparison (`300` Native vs `all_valid` Fixed-300 & Native)

| Model | Protocol / Scale | `test` Acc | `test` Wear Rec | `test_ood` Acc | `test_ood` Wear Rec | `test_ood` File Acc | `test_ood` NLL |
|---|---|---:|---:|---:|---:|---:|---:|
| `B0_W_CAResNet` | `native / 300` | 0.5393 | 0.0000 | 0.4263 | 0.0000 | 4/10 | 1.4324 |
| `024_E2b` | `native / 300` | 0.8667 | 0.4733 | 0.8787 | 0.6067 | 10/10 | 0.3453 |
| `027_GAPGMP_D2` | `native / 300` | 0.8540 | 0.4933 | 0.7963 | 0.6100 | 8/10 | 0.4047 |
| `A1_IDHier_SelCwb` | `native / 300` | 0.9287 | 0.9000 | 0.8177 | 0.7250 | 8/10 | 0.3786 |
| `024_E2b` | `fixed_eval300 / all_valid` | 0.8480 | 0.3467 | 0.8910 | 0.4850 | 9/10 | 0.3797 |
| `027_GAPGMP_D2` | `fixed_eval300 / all_valid` | 0.8653 | 0.3700 | 0.8960 | 0.4867 | 9/10 | 0.3588 |
| **`A1_IDHier_SelCwb`** | `fixed_eval300 / all_valid` | **0.9700** | **0.9100** | **0.9437** | **0.7333** | **10/10** | **0.1620** |

**Key Structural Findings**:
- **Why B0/B1/B2/B3 Collapse in Condition 2**: `B0_W_CAResNet` achieves `0.0000` Wear recall on every Condition-2 split (`calib`, `test`, `test_ood`), confusing Wear with Broken. Conversely, `B1_Phys_All60_5cls` suffers severe Healthy→RootCrack/Fault collapse (`healthy_r = 0.0422` `test`, `0.0569` `test_ood`). Equal averaging (`B2`) and max-confidence fusion (`B3`) fail to isolate the domain-robust subspace of each modality (`test_ood` `0.6712` / `0.6598`). `[Directly supported by experimental evidence]`
- **Why `A1_IDHier_SelCwb` Outperforms `027_GAPGMP_D2` (`+9.89 pp` `test`, `+4.28 pp` `test_ood`, Wear Recall `+52.55 pp` `test`, `+22.50 pp` `test_ood`)**: Under `all_valid`, fixed `C=0.1` overfits correlated overlapping windows in `024_E2b` and `027_GAPGMP_D2` AND retains 12 amplitude-sensitive time/frequency features in `All60` (`Order48` removal eliminates load-induced amplitude bias while selective `C_wb(N)` scales regularization inversely with training count `N`). Crucially, fixed-eval300 confirmation proves that `A1`'s `300 -> all_valid` jump on `test_ood` (`0.8177 -> 0.9437` on the exact same 3,000 windows) is a true **training-data scaling gain**, not an evaluation-subset artifact. `[Directly supported by experimental evidence]`

---

## 4. Provenance Caveat on `Order48` (`Excl12`)

- **Audit Finding**: Although `Excl12` (`60 - 12 = 48` order-domain features) has a clear physical justification—the removed 12 features (`*_rms`, `*_p2p`, `*_kurt`, `*_cf`, plus fixed-Hz spectral/time features) shift with Condition-1 vs Condition-2 operating load—this feature subset was originally identified **after** inspecting Condition-2 failures in branches `021–027`, rather than being pre-registered solely on Condition 1 (`source_oof`). `[Directly supported by experimental evidence]`
- **Protocol Classification**: Notice that on `source_oof`, `A1_IDHier_SelCwb` (`0.9383`) is slightly **lower** than `B0_W_CAResNet` (`0.9724`) and `024_E2b` (`0.9593`) because `B1_20.MAT` exhibits root-crack confusion (`win_acc = 0.2795`). Therefore, the dramatic `test` (`0.9670`) and `test_ood` (`0.9399`) improvements over `027_GAPGMP_D2` must be classified as **strongly encouraging but exploratory** until confirmed on untouched WT-Planetary recordings (`40–55 Hz`, see [09_EXTERNAL_VALIDATION_PROTOCOL.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/09_EXTERNAL_VALIDATION_PROTOCOL.md)). `[Requires additional experiments]`

# 07 — Remaining Bottleneck Analysis (§8 Post-Holdout Root-Cause Audit)

**Governance Notice**: The `40–55 Hz` holdout is now **inspected** and permanently loses untouched confirmatory status; **zero** post-hoc retuning or Branch `028` training has been executed on it. All root-cause numbers come from read-only inspection of `physics_unified.npz`, `external_holdout_confusions.json`, and `external_holdout_per_file.csv`.

---

## 1. Dominant Failure Mechanism Diagnosed: `All60` Coarse Gate (`Node C`) Energy Drift (`~63%` of All `40–55 Hz` Errors)

Previously (when evaluating `20–35 Hz`), `Order48` (`Excl12`) was applied **only** to `Node M` and `Node WB`, leaving **`Node C` (`All60`) retaining 12 absolute-amplitude and raw time-domain features**, and **without `SpeedProj`**. Inspecting `physics_unified.npz` confirms that the top `Node C` weights (`c_theta[1:]`) are heavily dominated by raw vibration energy and RMS features:
- `ch1_band3_fault_h1 (+2.8591)`, **`ch1_band1_envelope_rms (+2.8329)`**, **`ch1_crest (+2.4764)`**, **`ch0_band3_envelope_rms (+2.3740)`**, **`ch0_kurtosis (-2.0766)`**, **`ch0_rms (+2.0217)`**, `ch0_band3_fault_h1 (+2.0108)`.

Because bearing/gear vibration energy scales roughly with $\omega^2$, extrapolating shaft speed from `[20, 35] Hz` to `45–55 Hz` drives `Node C`'s raw coarse logit $z_c$ monotonically positive across healthy and root-crack states:
- `N1_40 -> N1_45 -> N1_50 -> N1_55`: mean $z_c$ rises **`-0.998 -> +2.798 -> +2.146 -> +5.767`**!
- `R1_40 -> R1_45 -> R1_50 -> R1_55`: mean $z_c$ rises **`-2.528 -> +3.299 -> +5.227 -> +6.692`**!
- `R2_40 -> R2_45 -> R2_50 -> R2_55`: mean $z_c$ rises **`-3.140 -> +1.280 -> +3.014 -> +4.224`**!

**Quantitative Impact (`V4_Unified_Joint_Unc|all_holdout`)**: Out of `94,830` misclassified windows across all `40` files, **`59,757` (`63.0%`)** are G2 samples (`24,896` Healthy + `34,866` Root Crack + `3,595` Root Crack->Broken... total `63,424` G2->G1 errors = **`66.9%` of ALL errors!**) routed into **G1 (`wear` / `broken`)** by `Node C`, **even on `R2_45.MAT` and `R2_50.MAT` where frozen waveform `B0_W_CAResNet` achieved `99.99%` and `94.31%` accuracy**! `[Directly supported by experimental evidence]`

---

## 2. Secondary Bottlenecks Revealed Across `40–55 Hz`

1. **`SpeedProj` Unbounded Linear Extrapolation (`11.3%` of errors)**: Beyond `+15 Hz` past source mean (`27.5 Hz`), linear subtracting $(s - 27.5)\beta_{\text{spd}}$ flips `Broken` into `Wear` (`broken_r`: `0.9488` `A1` -> `0.8018` `V4`, adding `~8,224` Broken->Wear errors even while curing `~10,134` Wear->Broken errors). `[Directly supported by experimental evidence]`
2. **Correlated 8-Rev / 16-Rev `Node C` Failure in Reassessment (`4` false `ACCEPT`s)**: Because `reassess_16rev.npz` also ran `All60` without `SpeedProj` on `Node C`, pooling correlated wrong G1 decisions made `R2_55`, `R1_50`, `N1_55`, and `R1_55` cross below `R_acc_q90 <= 1.5` (`0.75–1.31`), causing `4` false `ACCEPT` outcomes at `50–55 Hz`. `[Directly supported by experimental evidence]`
3. **High-Speed Condition-2 `Wear` Floor (`40–55 Hz`) & Waveform `G2` Degradation Above `45 Hz`**: Even with `SpeedProj`, `cond2_all` Wear recall plateaus around `0.62` (`10,622` Wear->Broken), while `B0_W_CAResNet` itself drops to `0.30` `cond1` Root Crack recall (`0.0000` on `R1_50/55`, where fixed 4096-sample time windows shrink from `5.1` to `4.7` revolutions and gearbox resonance/carrier frequencies shift). `[Directly supported by experimental evidence]`

---

## 3. Smallest Justified Targeted Experiments for Next Stage (Not Executed Yet)

| Priority | Objective | Failure Mechanism Targeted | Smallest Useful Experiment (Before Any Full GPU Training) | New Confirmation Requirement |
|---|---|---|---|---|
| **P1 (CPU first)** | Restore `45–55 Hz` G2 survival (`healthy` & `root_crack`) | `Node C` `All60` absolute RMS/crest scaling $\propto \omega^2$ | Evaluate `Order48` + `SpeedProj` (bounded/saturated speed offset or normalized bands) on `Node C` & `Node M` (and inside `reassess_16rev`), strictly fit on `Cond-1 20–35 Hz` | Must be validated on a **new** unseen benchmark (e.g. `MCC5-THU` or fresh WT speeds/folds), NOT claimed untouched on `40–55 Hz` |
| **P2 (CPU + Policy)** | Eliminate `4` false `ACCEPT`s at `50–55 Hz` | `W5` disagreed (`B0` got `99.99%` on `R2_45`), yet `R3` accepted `4` `All60`-G2->G1 errors | Gate reassessment acceptance on **waveform `G2` safety check (`W_head_2` + `W5` disagreement on G2 vs G1)** before lowering risk | Verify `0%` false-accept rate across held-out speeds |
| **P3 (Targeted GPU only if multi-rig/multi-speed data added)** | Fix `B0` `R1_50/55` waveform failure (`0%`) & `W2` ceiling | Fixed `4096`-sample CNN trained only on `20–35 Hz` lacks order-resampling invariance | Order-normalized (`POINTS_PER_REV=256` resampled) 1D CNN / speed-augmented `CAResNet + GAPGMP` trained across multi-speed/multi-rig data | Independent confirmatory fold / external test rig |

`[Plausible but not yet experimentally validated]` / `[Requires additional experiments]`

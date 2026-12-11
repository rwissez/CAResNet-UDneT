# Task B: Bounded `SpeedProj` Extrapolation Repair (`WB` Node)

Source artifacts: [repairs.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/repairs.py), [task_b_loso_extrap.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/task_b_loso_extrap.csv), [task_b_speedproj.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/task_b_speedproj.csv).

## 1. Root Cause Diagnosed in Phase 3

Linear `SpeedProj` (`xs - (s - s_mean) * beta_spd`, `ridge_gamma=0.05`) was fitted on Condition 1 (`20–35 Hz`, `s_mean = 27.5 Hz`). At `50–55 Hz` (`delta = +22.5` to `+27.5 Hz`, `3–3.7x` the training half-span), unbounded extrapolation shifted `z_wb` upward cleanly enough to over-correct `broken` teeth into `wear`: on `all_40_55`, `broken_r` dropped from `94.88%` (`B0_NoSpeedProj`) to `80.32%` (`B1_Linear_g005`), falling to `67.27%` at `50 Hz` and `73.48%` at `55 Hz`.

## 2. Dev-Only Extrapolative LOSO Selection (`20–30 -> 35 Hz`, `25–35 -> 20 Hz`)

| Model | `Extrap_Up (20-30 -> 35 Hz)` WB NLL / AUC | `Extrap_Down (25-35 -> 20 Hz)` WB NLL / AUC | Mean Dev-Extrap WB NLL |
|---|---:|---:|---:|
| `B0_NoSpeedProj` | 0.20613 / 0.97828 | 0.11303 / 0.99437 | 0.15958 |
| `B1_Linear_g005` | 0.22581 / 0.97665 | 0.11171 / 0.99457 | 0.16876 |
| `B2_Clipped_d75` | 0.20489 / 0.97665 | 0.10163 / 0.99457 | 0.15326 |
| `B3_Tanh_d75` | 0.19872 / 0.97701 | **0.09881** / 0.99456 | 0.14877 |
| **`B4_TanhShrink_k05`** | **0.19202** / 0.97810 | 0.10100 / 0.99453 | **0.14651** |

`B4_TanhShrink_k05` ($\Delta(s) = 7.5 \tanh((s - \bar{s})/7.5)$, $\beta = 0.5 \hat{\beta}_{\text{ridge}}$) won strictly on development extrapolative LOSO mean WB NLL (`0.14651` vs `0.16876` for `B1_Linear_g005`).

## 3. Isolated Task B Behavior (with `A0_All60` Node C Held Fixed)

| Model | `test` Acc | `test_ood` Acc | `all_40_55` Broken Recall | `all_40_55` Wear Recall | `cond2_40_55` Wear Recall | `all_40_55` 5-cls Acc | `all_40_55` WB Mean `z_broken` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `B0_NoSpeedProj` | 96.68% | 93.99% | **94.88%** | 62.00% | 35.08% | 65.13% | -4.6492 |
| `B1_Linear_g005` | 96.58% | **94.74%** | 80.32% | **79.87%** | **62.28%** | 65.82% | -2.1099 |
| `B2_Clipped_d75` | 96.58% | 94.74% | 91.62% | 68.57% | 43.80% | **66.00%** | -3.2363 |
| `B3_Tanh_d75` | 96.64% | 94.57% | 91.49% | 68.87% | 44.25% | 65.96% | -3.4145 |
| **`B4_TanhShrink_k05`** | **96.67%** | 94.24% | 93.61% | 64.93% | 38.87% | 65.51% | -4.1486 |

## 4. Scientific Finding: The Broken-vs-Wear Extrapolation Trade-Off

Replacing `B1_Linear_g005` with `B4_TanhShrink_k05` successfully eliminates high-speed Broken-tooth over-correction (`broken_r`: `80.32% -> 93.61%` isolated; `79.98% R1 -> 93.25% R4` combined with repaired Node C), restoring `50 Hz` (`67.27% -> 88.55%`) and `55 Hz` (`73.48% -> 94.37%`) Broken-tooth recall. However, Condition-2 high-speed `wear` loses relative harmonic energy that `B1_Linear`'s large negative offset partially compensated (`cond2_40_55` `wear_r`: `62.28% B1 -> 38.87% B4`). Consequently, in `R0–R4` ([r0_to_r5_results.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r0_to_r5_results.csv)), `R1_NodeC_Repair_Only` (`80.45%`, `37/40` files) and `R4_Combined_Joint_Unc` (`80.15%`, `35/40` files) sit at nearly identical overall `all_40_55` accuracy while trading Condition-1 `20/20` Broken recall (`93.42% R4` vs `79.25% R1`) against Condition-2 Wear recall (`38.80% R4` vs `62.18% R1`). We keep `B4_TanhShrink_k05` because it wins dev LOSO strictly without holdout selection and prevents dangerous Broken-tooth misdiagnosis at high speeds, while documenting this trade-off honestly.

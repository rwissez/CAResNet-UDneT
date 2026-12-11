# Preserved Negative Results and Known System Limitations

Source artifacts: [task_a_node_c.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/task_a_node_c.csv), [task_b_speedproj.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/task_b_speedproj.csv), [r0_to_r5_results.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/r0_to_r5_results.csv).

## 1. Preserved Negative Results

1. **`A4_WaveSoft_Dimless54` / `A4_WaveSoft_Order48` (Catastrophic Source-OOF Overfitting to `W5`)**:
   - Won `source_oof` overall NLL (`0.00579` vs `0.03117` for `A2b_Dimless58`) because `W5` is near-perfect on `20–35 Hz` Condition 1, assigning `~86%` weight (`1 - 0.1397`) to `W5`.
   - Failed severely on unseen high speeds (`all_40_55` Coarse NLL `4.33853`, `R4_SoftWave_Joint_Unc` 5-class NLL `4.51520`, accuracy `71.09%`, `29/40` files, `broken_harm = 9,585.6` vs `250.4` in `R4_Combined_Joint_Unc`). **Rejected.**
2. **`A1_Order48` & `A3_Order48_Tanh` (Dropping Envelope Ratios Hurts In-Domain Condition 2)**:
   - Removing envelope ratios without replacement drops `test` accuracy from `96.58%` (`A0`) to `84.78%` (`A1`) and `calib` `healthy_r` to `51.39%`, confirming inter-band energy distribution is physically informative for `G1/G2` separation when amplitude-normalized.
3. **`R4_WaveMC_Only` (MC Dropout Alone Without Physics Covariance Fails Error Detection)**:
   - On `all_40_55`, `R4_WaveMC_Only` yields `AUROC(Epi) = 0.48251` and `AUROC(SNR_z) = 0.51037` (`mean_snr_z = 25,744`) because deterministic physics nodes emit zero logit variance inside `G1`, leaving MC Dropout blind to `G1` errors. **Physics parameter covariance (`Hybrid CR1+FPNull`) is mandatory.**

## 2. Residual System Limitations

- **Dev `test` / `test_ood` Modest Drop**: Replacing `All60` with `Dimless58` lowers `test` accuracy `-2.38 pp` (`96.52% -> 94.14%`, `5/5` files kept) and `test_ood` `-1.54 pp` (`94.72% -> 93.18%`, `10/10` files kept).
- **Condition-2 High-Speed `Wear` Recall Drop Under `B4_TanhShrink_k05`**: At `40–55 Hz` Condition 2, dampening linear speed extrapolation lifts `broken_r` (`81.06% -> 93.08%`) at the expense of `wear_r` (`62.26% -> 38.80%`). File accuracy on `cond2_40_55` stays `15/20` (vs `18/20` for `R1_NodeC_Repair_Only`, where `W2_45`/`W2_50` remained `wear` vs `broken`), though `Policy v2` escalates all 5 missed Condition-2 files safely to `HUMAN_REVIEW` (`0` false accepts).
- **Single-Rig Dataset & Post-Inspection Status**: Only BJUT WT-Planetary data (`40` dev + `40` at `40–55 Hz`) was evaluated; zero-shot cross-machine validation remains untested and blocked by kinematic mismatch.
- **Unresolving `R1_55.MAT` & `cond2` High-Speed `Wear` Files**: At `55 Hz`, `R1_55.MAT` (`root_crack` -> `wear`) and `M2_55.MAT` (`missing_tooth` -> `broken`, only 44.08% window recall) remain misclassified at the window level and require `HUMAN_REVIEW`.

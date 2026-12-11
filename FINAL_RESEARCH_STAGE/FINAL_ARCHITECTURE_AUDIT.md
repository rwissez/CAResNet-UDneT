# Final Architecture Audit (`Phase 2.5 -> Phase 3 -> Phase 4 R4+R5`)

Audited directly against source code, checkpoints, and saved metrics across [phase2_5_hier_soip](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/hier_soip.py), [phase3_unified_diagnosis](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/unified_model.py), [phase4_targeted_repair](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/repairs.py), [model_bundle_v2](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/model_bundle_v2/artifact_manifest.json), and [ABLATION_COMPARISON.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/ABLATION_COMPARISON.csv).

## 1. End-to-End Architecture Diagram (`v2.0.0` + Backend Adapter `v2.1.0`)

```mermaid
flowchart LR
    Raw["Raw 2-Ch Vibration + speed_hz"] --> SQ["Signal Quality Check (RMS, Peak, Crest, NaN/Flat)"]
    Raw --> Win["4096-pt Windows (stride 2048)"]
    Raw --> P8["Centered 8-Rev Physics phys8 [N, 60]"]
    Raw -. "Triggered by R2A-D" .-> P16["16-Rev Physics phys16 [24, 60]"]

    Win --> CNN["Frozen CAResNet (dropout=0.0, W_full.pt) -> fmap [N, 192, 64]"]
    CNN --> W5["Frozen fc(12288->5) -> w5_probs [N, 5] (Deterministic)"]
    CNN --> Pool["GAP+GMP Pooling -> pooled [N, 384]"]

    Pool --> G2["GAPGMPHead (gapgmp_full.pt, LayerNorm eval, Locked Dropout 0.3, M=128) -> zg2_m"]
    P8 --> Nodes["Node C: A2b_Dimless58 | Node M: Order48 | Node W: Order48+TanhShrink(k=0.5,d=7.5)"]
    Nodes --> Hyb["Hybrid CR1+FPNull Antithetic Parameter Draws (M=128) -> zc_m, zm_m, zw_m"]

    G2 --> Fuse["Draw-by-Draw Calibrated Factorization (node_wise_no_bias calib T) -> p_m [M, N, 5]"]
    Hyb --> Fuse
    Fuse --> WinMetrics["p_mean, H, U_epi (MI), SNR_z"]
    Fuse --> Agg["Same-Draw Tail-Risk Aggregation (0.80 mean + 0.20 worst-20%) -> P_r_draws, H_r, U_epi_r, R_acc_q90"]
    W5 --> Pol["Policy v2 R5 (R0, R1, R2A-D, G1 Waveform Guardrail, G2 Post-Reassess Guardrail)"]
    Pool -. "Mahalanobis d_wave" .-> Info["Informational Shift Telemetry (raw_shift_gating=False)"]
    P8 -. "Mahalanobis d_phys" .-> Info
    Agg --> Pol
    P16 --> Pol
    Pol --> Out["Final Output (ACCEPT / HUMAN_REVIEW) + Triggered Rules + Evidence"]
```

## 2. Explicit Answers to the Seven Stage-1 Audit Questions

1. **Which architecture currently provides the best classification performance?**  
   - At `40–55 Hz` (post-inspection repair benchmark): **`R1_NodeC_Repair_Only`** (`80.45%`, `Macro-F1 = 0.8133`, `37/40` files, `cond2_40_55 = 77.39%` `18/20`) and **`R4_Combined_Joint_Unc`** (`80.15%`, `Macro-F1 = 0.8093`, `35/40` files, `cond1_40_55 = 85.34%` **`20/20`**) lead all baselines (`B0_W_CAResNet`: `65.95%`, `28/40`; `R0_Phase3_V4`: `66.80%`, `29/40`).
   - Within development `20–35 Hz` (`test`/`test_ood`): `R0_Phase3_V4` (`96.52%` `5/5`, `94.72%` `10/10`) leads `R4` (`94.14%` `5/5`, `93.18%` `10/10`) by `+2.38 pp` / `+1.54 pp` because Condition-2 `A2b_Dimless58` trades slight in-domain Condition-2 margin (`-2.4 pp`) to eliminate `+15.5 pp` high-speed G1 flooding.
   - Across `40–55 Hz + 20–35 Hz` combined reliability, `R4_Combined_Joint_Unc` is selected strictly by `source_oof` (`97.00%`, `20/20`) + dev extrapolative LOSO (`WB NLL = 0.14651` vs linear `0.16876`).

2. **Which architecture provides the most reliable uncertainty estimates?**  
   **`R4_Combined_Joint_Unc`** (closely matched by `R4_PhysUnc_Only`): on `all_40_55`, it reduces NLL `0.8190 -> 0.5321` (`-35%`), ECE `0.0999 -> 0.0284` (`-72%`), Brier `0.4539 -> 0.2920`, `AURC(SNR_z)` `0.1745 -> 0.0838`, and `Risk@80` `0.2970 -> 0.1418`, with `cond1_40_55` `AUROC(SNR_z) = 0.8493` and Node C Hybrid `cond_pos` improved `818x` (`1,245,230 -> 1,522.9`). In contrast, `R4_WaveMC_Only` fails badly at `40–55 Hz` (`AUROC(SNR_z) = 0.5104`, `AUROC(Epi) = 0.4825`).

3. **Which components contribute to classification improvement?**  
   - **Coarse Node C (`A2b_Dimless58`)**: Dominant driver (`+13.65 pp` over `R0`, `+39,757` net windows fixed on `all_40_55`), replacing speed-scaling `All60` RMS amplitudes with `Order48` + gain-invariant envelope band ratios + shape.
   - **Specialized `GAP+GMP` G2 Head** (`gapgmp_full.pt`): Replaces shifted `W5` G2 predictions (`crack_r` up `+48.55 pp` at `40–55 Hz` when unlocked by repaired Node C).
   - **Bounded WB `B4_TanhShrink_k05`**: Cures `50–55 Hz` Broken->Wear over-extrapolation (`broken_r 80.16% -> 93.25%`) while trading off `cond2_40_55` `wear_r` (`62.26% -> 38.80%`).

4. **Which components contribute to uncertainty improvement?**  
   - **Physics `Hybrid CR1 + Fixed-Prior Nullspace` ($\alpha_0 = 10$)** is the primary epistemic error-detection driver across `G1` and `Node C`.
   - **Locked `GAPGMPHead` MC Dropout (`M=128`, `p=0.3`)** contributes complementary `G2` uncertainty (`cond1_40_55` `AUROC(SNR_z)` lifts `0.8302 -> 0.8493` over `PhysUnc_Only`).
   - **Calib `node_wise_no_bias` temperatures** align probability calibration (`all_40_55` ECE `0.0626 Det -> 0.0284 R4`).

5. **Which components improve Agent decision quality?**  
   - Same-draw tail-risk aggregation (`0.80 mean + 0.20 worst-20%`) + repaired `16-rev` reassessment + `Policy v2` (`G1`/`G2` guardrails, `tau_hr_post_accept = 0.55`): eliminates all `4` Phase 3 high-speed false `ACCEPT`s (`R2_55`, `R1_50`, `N1_55`, `R1_55`), achieving **`0/80` false accepts** (`100.0%` accepted-set acc, `all_40_55` coverage `45.0%` vs Phase 3's `42.5%`, mean cost `1.4062 -> 1.0250`).

6. **Are there components that increase computational cost without measurable benefit?**  
   - **Attention Pooling (`027/AttnPoolHead`)**: `4.5x` more parameters than `GAP+GMP` (`6,979` vs `1,538`) with worse `source_oof` NLL (`0.001281` vs `0.000651`) — **already excluded from `v2.0.0`**.
   - **Heteroscedastic Scale Head (`025-B`)**: Non-identifiable under hard labels ($\rho_{\text{epi,alea}} = 0.9924$) — **already excluded**.
   - **128 MC passes in `R4_WaveMC_Only` without Physics Laplace**: Adds runtime with near-random `AUROC(SNR_z) = 0.5104`; MC passes are only useful alongside Hybrid physics sampling (`128` locked matrix passes take `<0.2s` GPU).
   - **Live 8-rev CPU extraction (`~15–17s` per 300s file)**: Dominant runtime bottleneck (~70% of latency), whereas `workflow/unc` takes `~5s` and `reassess_16rev` takes `~0.35s`. This physics feature cost is warranted by `+14.2 pp` 5-class accuracy gain over `CAResNet` alone (`80.15%` vs `65.95%`).

7. **Are any current results affected by data leakage, calibration leakage, or test-driven selection?**  
   - **No training or calibration leakage**: Scalers, covariances, `SpeedProjectorV2`, and `CAResNet`/`GAPGMPHead` weights fit exclusively on Condition-1 `source_oof` (`20` files, `20–35 Hz`); node temperatures (`T_coarse`, `T_miss`, `T_wb`, `T_g2`) fit exclusively on deterministic `calib` (`5` files, `20 Hz` Cond 2); `test` and `test_ood` remain strictly read-only.
   - **Explicit Validation Boundary**: Because Phase 3's error diagnosis on the `40` `40–55 Hz` files directly motivated the Phase 4 target repairs (Tasks A/B/C), all `40–55 Hz` metrics MUST be reported as a **post-inspection repair benchmark**, never as untouched confirmatory holdout (even though zero `40–55 Hz` labels/features were used during fitting or model selection).

## 3. Module-by-Module Cross-Phase Progression

| Stage | Coarse Gate `C` | Fine Tooth `M / W` | Waveform Head | Uncertainty | Calibration | Decision Policy |
|---|---|---|---|---|---|---|
| `Phase 2.5` (`Hier-SOIP`) | `All60` (`C=0.1`) | `Order48` + linear `SpeedProj` | `GAP+GMP` `G2` | `Hybrid CR1+FPNull` + locked MC (`G2`) | `node_wise_no_bias` (`calib`) | 7-method agg explored |
| `Phase 3` (`V4` / `R0`) | `All60` (`C=0.1`) | `Order48` + linear `SpeedProj` | `GAP+GMP` + `W5` ref | `Hybrid CR1+FPNull` + `M=128` locked MC | Same (`T` on `calib`) | `Policy v1` + raw `16-rev` |
| `Phase 4` (`R4+R5`, **`v2.0.0`**) | **`A2b_Dimless58`** (`No SpeedProj`) | `Order48` + **`B4_TanhShrink(k=0.5,d=7.5)`** | Frozen `W_full` + `GAPGMP` (`v1` weights) | Refitted `Hybrid CR1+FPNull` (`cond_C 1523`) + `M=128` MC | Refitted `8-rev` & `16-rev` `calib` MAP | **`Policy v2`** (`G1`/`G2` guardrails, `T_hr=0.55`, repaired `16-rev`) |

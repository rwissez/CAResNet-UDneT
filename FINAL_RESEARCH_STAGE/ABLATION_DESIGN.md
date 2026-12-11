# Controlled Ablation Design (`A0–A5`)

Source configuration: [phase4_provenance.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase4_targeted_repair/outputs/phase4_provenance.json), [ABLATION_COMPARISON.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/ABLATION_COMPARISON.csv), [run_stage_verification.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/FINAL_RESEARCH_STAGE/run_stage_verification.py).

## 1. Purpose and Isolation Design

Every step `A0 -> A5` isolates exactly one architectural mechanism under **identical splits, identical frozen checkpoints (`W_full.pt`, `gapgmp_full.pt`), identical feature caches (`all_valid`, `holdout_40_55_bundle.npz`), and identical deterministic MAP calibration protocols (`calib` 20 Hz Condition 2)** — with zero retraining:

| Ablation ID | Mapped System | Isolated Scientific Question | What Changes vs Previous Step |
|---|---|---|---|
| **`A0`** (`B0_W_CAResNet`) | Deterministic `CAResNet` (`W_full.pt`) | Pure waveform deep-learning classification & entropy baseline | Baseline 5-class waveform-only CNN (`dropout=0.0`) |
| **`A1`** (`R3_Combined_Det`) | Frozen `W` (`GAP+GMP`) + Repaired `Hier-Phys` (`Dimless58` Node C + `Order48` Node M + `Order48+TanhShrink` Node W), Deterministic | Does adding hierarchical scale-invariant physical features improve classification & calibration? | Adds `Dimless58`/`Order48+TanhShrink` physics hierarchy + `calib` MAP node temperatures; all parameter & dropout variances $= 0$ |
| **`A2`** (`R4_WaveMC_Only`) | `A1` + Locked `GAP+GMP` MC Dropout (`M=128`, `5` seeds) | Does waveform head epistemic uncertainty alone improve error detection? | Enables recording-coherent `Dropout(p=0.3)` on `G2` head (`physics_cov = MAP_det`, $\sigma_c=\sigma_m=\sigma_w=0$) |
| **`A3`** (`R4_PhysUnc_Only`) | `A1` + `Hybrid CR1+FPNull` Physics Covariance ($\alpha_0=10$, `M=128`, `5` seeds) | Does cluster-aware physics posterior uncertainty improve calibration & error detection? | Enables antithetic posterior sampling on physics Nodes C/M/W (`GAPGMP` kept deterministic) |
| **`A4`** (`R4_Combined_Joint_Unc`) | `A1` + Joint (`Hybrid CR1+FPNull` + Locked `GAP+GMP` MC Dropout, `M=128`, `5` seeds) | Does joint waveform + physics epistemic propagation improve overall reliability & uncertainty? | Enables BOTH physics parameter covariance AND locked `G2` MC Dropout simultaneously per draw $m$ |
| **`A5`** (`P3_Repaired_R4_GuardrailV2_R5`) | `A4` + Tail-Risk Aggregation + Repaired `16-rev` Reassessment + `Policy v2` Guardrails | Does uncertainty-guided selective reassessment & conflict gating eliminate false accepts safely? | Applies downstream `ACCEPT` / `REASSESS` / `HUMAN_REVIEW` policy (`80` files) without altering classifier weights |

## 2. Evaluation Splits & Non-Leakage Governance

- **`source_oof` (`20` files, `143,404` windows, Cond 1 `20–35 Hz`)**: Leave-one-speed-out CV inside Condition 1; used strictly for Task A (`A2b_Dimless58`) & Task B extrapolative LOSO (`B4_TanhShrink_k05`) selection, physics fitting, and covariance estimation.
- **`calib` (`5` files, `36,347` windows, Cond 2 `20 Hz`)**: Used strictly for `node_wise_no_bias` scalar temperatures (`T_coarse`, `T_miss`, `T_wb`, `T_g2`).
- **`test` (`5` files, `35,659` windows, Cond 2 `25 Hz`)** & **`test_ood` (`10` files, `72,302` windows, Cond 2 `30–35 Hz`)**: Strictly read-only development-range evaluation.
- **`cond1_40_55` (`20` files), `cond2_40_55` (`20` files), `all_40_55` (`40` files, `285,464` windows)**: Documented post-inspection high-speed repair benchmark; never used to fit weights, scalers, covariances, or temperatures.

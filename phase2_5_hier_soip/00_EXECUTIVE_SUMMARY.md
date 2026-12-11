# 00 — Executive Summary: Phase 2.5 Hier-SOIP Research Package

**Workspace**: `phase2_5_hier_soip/` ([run_phase2_5.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/run_phase2_5.py)) | **Runtime**: CPU-only (`760.06s`, zero GPU retraining, zero frozen branch edits) | **Tests**: `5/5` unit checks ([test_phase2_5.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/tests/test_phase2_5.py)) | **Provenance**: [provenance.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/provenance.json).

---

## 1. Headline Bottom Line & Final Decision

- **Classification (Objective 1)**: Zero-peeking `source_oof`-selected `Hier-SOIP` (`E1_SP_ridge_g005`: `All60` Coarse + `Order48` Missing + `SpeedProj(ridge)` WB with selective `C_wb(N)`, fused with frozen `GAP+GMP` G2 waveform head + `node_wise_no_bias` calibration) achieves **`97.00%` `test` (`25 Hz`) accuracy, `95.15%` `test_ood` (`30/35 Hz`) accuracy, and `39/40` (`100%` `calib/test/ood`) file-level accuracy**, cutting Condition-2 `test_ood` Wear→Broken errors by `610–680` windows vs `A1` while preserving Broken recall (`98.07%`) vs `89.71%` (`027_GAPGMP_D2`) and `59.20%` (`B0_W_CAResNet`). `[Directly supported by experimental evidence]`
- **Uncertainty (Objective 2)**: Joint `hybrid_plus_mc` (`hybrid_cr1_fp_null` at $\alpha_0^*=10.0$ + head-only `B2a` MC Dropout) preserves accuracy (`0.9658` vs `0.9661` `MAP_det` on `test`), restores exact full-rank (`49/49`) well-conditioned (`cond = 17.18`) WB covariance, avoids `fp_neff_laplace`'s ECE explosion (`0.0528` vs `0.1081`), retains `0.57–0.63x` `300 -> all_valid` scale stability, and **proves genuine G1/G2 complementarity** (`calib` `root_crack` error AUROC jumps `0.5049 -> 0.7364`; `test` `AUROC SNR_z = 0.9576`, `Risk@80 = 0.0013`). `[Directly supported by experimental evidence]`
- **GO / NO-GO Decision**: **NO-GO on immediate full-CNN GPU retraining; GO on sealed `40–55 Hz` WT-Planetary external validation first** (`11_FINAL_RESEARCH_DECISION.md`). Virtually all remaining errors are cross-condition linear `WB` (`Order48`) failures rather than `CAResNet` `G2` capacity limits, and `Order48` remains exploratory pending untouched validation. `[Requires additional experiments]`

---

## 2. Complete Summary Comparison (`all_valid` Native Scale unless noted)

| Pipeline Stage / Variant | `src_oof` Acc | `calib` Acc | `test` Acc | `test_ood` Acc | `test` / `ood` Wear Rec | File Acc (`ood`) | `test` NLL / ECE | Uncertainty `test` (`SNR_z` AUROC) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `B0_W_CAResNet` | 0.9724 | 0.5832 | 0.6499 | 0.5920 | 0.000 / 0.000 | 6/10 | 1.0387 / .1584 | — |
| `B1_Phys_All60_5cls` | 0.9502 | 0.5717 | 0.6532 | 0.6927 | 0.337 / 0.436 | 7/10 | 0.7686 / .0623 | — |
| `B3_RefConfAdaptive` | 0.9912 | 0.7309 | 0.7038 | 0.6598 | 0.084 / 0.121 | 6/10 | 0.7886 / .2011 | — |
| `024_E2b` | 0.9593 | 0.6806 | 0.8534 | 0.8933 | 0.352 / 0.489 | 9/10 | 0.4344 / .1306 | — |
| `027_GAPGMP_D2` | 0.9500 | 0.6957 | 0.8681 | 0.8971 | 0.366 / 0.488 | 9/10 | 0.3719 / .1161 | — |
| `A1_IDHier_SelCwb` | 0.9383 | 0.8614 | 0.9670 | 0.9399 | 0.891 / 0.713 | **10/10** | 0.1317 / .0617 | `0.9496` (`MAP` H) |
| **`E1_SP_ridge_g005` (`MAP`)** | 0.9374 | 0.8524 | 0.9661 | **0.9476** | 0.881 / **0.756** | **10/10** | 0.1352 / .0637 | — |
| **`E1_SP_ridge_g005` + `hybrid_plus_mc`** (5-seed) | 0.9384 | 0.8608 | 0.9658 | 0.9466 | — | **10/10** | 0.1257 / .0528 | **`0.9576` (`AURC .0021`)** |
| **`E1_SP_ridge_g005` + `hybrid_plus_mc` + `node_wise_no_bias`** | 0.9354 | **0.8766** | **0.9700** | **0.9515** | — | **10/10** | **0.1110 / .0365** | **`0.9557` (`test` overall)** |

`[Directly supported by experimental evidence]`

---

## 3. Three Key Challenged Assumptions

1. **Pure `BandNorm` is Rejected by Zero-Peeking Selection**: Despite lifting `test` to `0.9730`, `E1_BN_band_center` degrades `source_oof` (`0.9383 -> 0.9337`, `WB NLL 0.1575 -> 0.2049`); only `SpeedProj` (`E1_SP_ridge_g005`) or `raw_plus_band_center` preserves `source_oof` (`03_BANDNORM_SPEEDPROJ_ANALYSIS.md`). `[Directly supported by experimental evidence]`
2. **Calibration Bias `b_wb` Overfits `calib`**: Enabling `b_wb` boosts `test_ood` to `0.9675` **by hurting `source_oof` (`0.9299`) and `test` Broken recall (`0.9151`)**, proving `node_wise_no_bias` (`max_g1_mass_violation = 0.0`, `calib` NLL `0.2893`, `source_oof` NLL `0.1793`) is the scientifically sound choice (`08_E3_JOINT_RESULTS.md`). `[Directly supported by experimental evidence]`
3. **Raw Feature-Distance Shift (`s_shift`, `d_phys`, `d_wave`) Saturates Across Conditions**: All Condition-2 files hit `s_shift = 1.0` (`d_wave` error AUROC `0.28–0.33`). Future Agent policies must gate on **`SNR_z`, `H_r`, `U_epi`, `R_acc_q90`, and `D_JS`**, NOT uncalibrated `s_shift` (`08_E3_JOINT_RESULTS.md`, `10_AGENT_INTERFACE.md`). `[Directly supported by experimental evidence]`

---

## 4. Deliverable Index (`phase2_5_hier_soip/`)

- [01_BASELINE_REPRODUCTION.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/01_BASELINE_REPRODUCTION.md) — Three comparison tiers, `300`/`fixed_eval300`/`all_valid` reconciliation, `Order48` provenance caveat.
- [02_CLASSIFICATION_ARCHITECTURE.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/02_CLASSIFICATION_ARCHITECTURE.md) — Partition-conserving factorization, param inventory, `sklearn` `C_wb(N)` proof.
- [03_BANDNORM_SPEEDPROJ_ANALYSIS.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/03_BANDNORM_SPEEDPROJ_ANALYSIS.md) — Exact `BandNorm`/`SpeedProj` formulations, logit-drift audit, pure-BandNorm critique.
- [04_UNCERTAINTY_MODEL.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/04_UNCERTAINTY_MODEL.md) — `Cluster CR1`, `fp_neff_laplace`, `hybrid_cr1_fp_null`, `B2a` MC Dropout, hierarchical `SNR_z`.
- [05_RECORD_LEVEL_AGGREGATION.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/05_RECORD_LEVEL_AGGREGATION.md) — 7 aggregation methods, `icc_logodds_pool` vs `tail_risk_aware`, 40-file cluster bootstrap.
- [06_E1_CLASSIFICATION_RESULTS.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/06_E1_CLASSIFICATION_RESULTS.md) — Complete 17-config E1 ablation matrices, CIs, and confusion reductions.
- [07_E2_UNCERTAINTY_RESULTS.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/07_E2_UNCERTAINTY_RESULTS.md) — $\alpha_0$ sweep, 5-seed benchmarks, G1/G2 complementarity proof, scale stability.
- [08_E3_JOINT_RESULTS.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/08_E3_JOINT_RESULTS.md) — Node-wise vs global calibration, shift detector failure analysis, Agent cost audit.
- [09_EXTERNAL_VALIDATION_PROTOCOL.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/09_EXTERNAL_VALIDATION_PROTOCOL.md) — Zero-peeking `40–55 Hz` WT-Planetary protocol & multi-rig requirements.
- [10_AGENT_INTERFACE.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/10_AGENT_INTERFACE.md) — Read-only telemetry schema, `COST`-derived three-way policy, deployment prerequisites.
- [11_FINAL_RESEARCH_DECISION.md](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/11_FINAL_RESEARCH_DECISION.md) — Direct answers to §13.1–10 and the **GO / NO-GO** decision.

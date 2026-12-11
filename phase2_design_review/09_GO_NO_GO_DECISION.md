# 09. Phase 2 GO / NO-GO Decision & Priority Roadmap

## Overall Verdict: **CONDITIONAL GO (CPU Candidate 1 Verification Only) / NO-GO for Premature GPU Training**

Based on the Phase 1 reproducibility audit, covariance spectrum audit, and physical first-principles root-cause analysis, **we are ready to proceed with lightweight, zero-GPU-training implementation & verification of Candidate 1 (`Hier-SOIP` + Node-Wise Calibration + Full-Rank Hybrid Uncertainty)**, and **NOT ready** to launch expensive end-to-end GPU CNN training (`Candidate 2` / `B2b`) or full Agent deployment.

---

## 1. Track-by-Track Readiness & Gating Criteria

| Track / Component | Decision | Gate / Condition to Advance | Rationale Grounded in Audit Evidence |
|---|---|---|---|
| **Candidate 1 Stage A (`Hier-SOIP`: `BandNorm` / `SpeedProj` on `Order48` + Selective $C_{\text{wb}}(N)$ + NodeCal)** | **GO (CPU Implementation Approved Upon User Sign-Off)** | **Selection Gate (`source_oof` + `calib` ONLY):** `(1)` `SOIP` achieves equal or higher `source_oof` `Macro-F1` and lower `WB NLL` than `A1_Cscaled` (`0.9458` acc / `0.1575` WB NLL); `(2)` Node-wise calibration preserves exact coarse mass (`violation < 1e-12`) and beats `027_All60` & `A1` on `calib` NLL/ECE. **Confirmation (`test`):** hold/beat `A1` `test` Acc (`0.9644–0.9693`). | Reuses cached `all_valid_physics.npy` & frozen `W_CAResNet` checkpoints (`< 60 s` CPU, zero GPU cost). Directly targets the exact `W1 -> W2_ood` `-3.486` Band-2/3 speed-load shift causing `28.6%` residual `test_ood` `wear -> broken` errors `[Directly supported by existing experimental evidence]`, `[Supported by mathematical derivation]`. |
| **Full-Rank Hybrid Physics Uncertainty (`CR1-cen` + `P_null * FP-Neff * P_null`) + Joint `B2a` (`Head-Only MC`)** | **GO (Integrate with Candidate 1 Above)** | **Uncertainty Gate:** `(1)` `min_eig > 0` across all nodes; `(2)` `all_valid / 300` $U_{\text{epi}}$ ratio stays $\ge 0.50$; `(3)` Five-class error AUROC & AURC improve or hold vs `cluster_cr1` (`test 0.9057 / 0.0044`, `test_ood 0.8786–0.8879`); `(4)` `d_phys`, `d_wave`, `D_JS` audited on `calib` (`20 Hz` G2 shift). | Fixes both `CR1`'s `86.56%` `WB` nullspace blind spot (`7/49` centered rank) and `neff_laplace`'s prior-downscaling explosion (`288.5 -> 4.42` trace), already proven to lower `WB test_ood` probit NLL (`0.3401 -> 0.3203`) `[Directly supported by existing experimental evidence]`, `[Supported by mathematical derivation]`. |
| **Candidate 3 (`TempPool-HierState` $K \in \{4,8,16\}$ Segment Layer)** | **GO as Optional Evaluation Add-On (`E4`)** | Must be evaluated strictly at matched horizon ($K=4,8,16$) in a **separate table** from single-window (`K=1`) metrics `[Supported by mathematical derivation]`. | `0` free model parameters (`< 1 s` CPU); tests variance reduction on files with positive `z_mean` (`W2_35: +1.25 ± 2.97`) `[Directly supported by existing experimental evidence]`. |
| **Confirmatory Dataset Acquisition (`WT-Planetary 40–55 Hz` + `MCC5-THU`)** | **GO (Data Acquisition Only — Keep Sealed!)** | Freeze **Candidate 1** checkpoints & `calib` thresholds **before** evaluating any `40–55 Hz` recording `[Requires additional experiments]`. | Provides the **only untouched within-rig high-speed confirmatory set** (`test_ood` `30/35 Hz` is already inspected and exploratory) + external cross-rig escalation test (`EXTERNAL_DATASET_AUDIT.md`) `[Directly supported by existing experimental evidence]`. |
| **Candidate 2 (`MS-PhyWave` End-to-End CNN) & `B2b` (Backbone MC Dropout)** | **NO-GO (Deferred to Phase 3)** | Trigger **ONLY IF** Candidate 1 (`Hier-SOIP`) hits a verified `source_oof` or `40–55 Hz` representation ceiling **or** if `d_wave` cannot flag `calib 20 Hz` G2 errors for Agent review `[Requires additional experiments]`. | High risk of Condition-1 file memorization (`F=8` `WB` files; `W_CAResNet` collapsed `97.24% -> 59.20%`) and `6–12 GPU-hours` cost not yet justified `[Directly supported by existing experimental evidence]`. |
| **Full Downstream Agent Implementation** | **NO-GO Until Ablations `E1–E3` Pass** | Advance only after Candidate 1 classification + Hybrid/B2a/Shift uncertainty pass both `source_oof/calib` gates and `test` confirmation `[Requires additional experiments]`. | Preserves research priority: **Classification correctness first → Reliable uncertainty second → Cost-sensitive Agent third**. |

---

## 2. Immediate Next Action Checklist (Awaiting User Approval)

1. Approve implementing Candidate 1 (`Hier-SOIP`, Node-Wise Calibration, Full-Rank Hybrid Uncertainty + `B2a` + `d_phys/d_wave/D_JS` shift vector) inside an isolated `phase2_impl/` or `candidate1_study/` runner using cached features & frozen checkpoints (`0` GPU retraining).
2. Execute the causal ablation ladder `Baseline → A → B1/B2/B3 → C → D → E1 → E2 → E3` (+ separate `E4`) strictly under the `source_oof / calib / test / exploratory test_ood` governance rules.
3. Simultaneously download & seal `WT-Planetary 40–55 Hz` (`40` files) for post-freeze confirmatory evaluation before deciding whether Phase 3 (`Candidate 2`) is needed.

**No implementation files or training jobs will be started until your explicit GO approval.**

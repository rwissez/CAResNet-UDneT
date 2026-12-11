# 12 — Final Research Decision: Answers to §16 Questions & Evidence-Based Recommendation

**Governance Notice**: Zero GPU retraining executed. Every claim maps directly to verified Phase 3 CSV/JSON deliverables and live raw-`.MAT` tests.

---

## 1. Explicit Answers to All 10 Final Research Questions (§16)

### Q1. Does the unified classification model preserve the Phase 2.5 classification gains?
- **Answer**: **Yes—once E1/E2/E3 configuration drift and `seed = 0` variance are eliminated.** On the exact matched `all_valid` benchmark (`MAP` `calib` `node_wise_no_bias` temperatures, `M=128`), `V1_Unified_Det` achieves **`96.58%` `test`** (`96.80%` `fixed_eval300`) and **`94.74%` `test_ood`** (`94.93%` `fixed_eval300`), while `V4_Unified_Joint_Unc` preserves **`96.52% ± 0.009%` `test`** and **`94.72% ± 0.004%` `test_ood`** (`39/40` file accuracy across `source_oof/calib/test/test_ood`)—matching Phase 2.5 E1 (`96.61%` / `94.76%`) with `>30x` lower seed noise (`std <= 0.009 pp` vs `0.28 pp`). Phase 2.5 E3's `97.00%` / `95.15%` was audited as a single-seed (`seed=0`) artifact. `[Directly supported by experimental evidence]`

### Q2. Does it produce meaningful uncertainty estimates without sacrificing classification accuracy?
- **Answer**: **Yes on the `20–35 Hz` benchmark (`delta acc = -0.06 pp`, CI `[-0.0017, +0.0001]`).** Under matched `V1–V4`, `V4_Unified_Joint_Unc` loses essentially zero accuracy while lifting `test` error detection to **`AUROC(U_epi) = 0.9307`**, **`AUROC(SNR_z) = 0.9595`**, **`AURC(SNR_z) = 0.00209`**, and **`Risk@80(SNR_z) = 0.00132`**, AND proves modality complementarity: `calib` (`R2_20` G2 errors) rises from `0.6794` (`V2`) / `0.6920` (`V3`) to **`0.7521` `AUROC(U_epi)`** (`0.8099` `SNR_z`) in `V4`, with every reliability bin slightly conservative (`acc > mean_conf`). `[Directly supported by experimental evidence]`

### Q3. Do the classification and uncertainty improvements persist under previously unseen operating speeds (`40–55 Hz`)?
- **Answer**: **At `40 Hz` Cond 2 (`84.47% V4` vs `81.60% A1` vs `70.12% B0`) and `45 Hz` Cond 2 (`75.50% V4` vs `70.21% A1` vs `66.13% B0`), YES—but across `45–55 Hz` overall accuracy degrades sharply to `66.78%` (`29/40` files).** Across `cond2_all` (`40–55 Hz`), `V4` still beats `B0` and `A1` (`0.6913` vs `0.6308 B0`, `0.6523 A1`; `Wear recall 0.6229` vs `0.3508 A1` / `0.0000 B0`; `NLL 0.729` vs `4.633 B0`), and initial uncertainty flagged `11/11` initial recording errors (`R_acc_q90 > 1.5`), **but** overall high-speed classification collapses above `40 Hz` and `AUROC(U_epi)` weakens to `0.59–0.67` at `55 Hz`. `[Directly supported by experimental evidence]`

### Q4. What remains the dominant classification failure mechanism?
- **Answer**: **`All60` Coarse Gate (`Node C`) RMS/amplitude shift at `45–55 Hz` accounts for `~63–67%` of all `40–55 Hz` errors (`63,424` of `94,830` windows), NOT `Wear <-> Broken`!** Retaining 12 unnormalized amplitude/crest features on `Node C` without `Order48` filtering or `SpeedProj` drives Healthy (`z_c = -1.0 -> +5.77`) and Root Crack (`z_c = -2.5 -> +6.69`) overwhelmingly into G1 (`wear`), even when `CAResNet` (`B0`) achieves `99.99%` on `R2_45.MAT` and `94.31%` on `R2_50.MAT`. Secondary errors are bounded `SpeedProj` over-extrapolation at `50–55 Hz` (`broken_r 0.9488 -> 0.8018`) and waveform G2 decay on `R1_50/55`. `[Directly supported by experimental evidence]`

### Q5. Can uncertainty identify predictions requiring additional diagnostic evidence?
- **Answer**: **Yes on initial assessment (`100%` recall across ALL erroneous files in both corpora: `1/1` local `B1_20.MAT` and `11/11` holdout errors triggered `R_acc_q90 > 1.50`), provided raw `s_shift` is banned as a hard gate.** Initial `V4` produced **`0` silent false acceptances across all `80` files (`40` local + `40` holdout)** prior to reassessment (`09_DIAGNOSTIC_POLICY.md`, `06_EXTERNAL_VALIDATION_RESULTS.md`). `[Directly supported by experimental evidence]`

### Q6. Does actual reassessment improve diagnostic correctness or reduce operational risk?
- **Answer**: **Yes on `20–35 Hz` (`B1_20.MAT` flipped `root_crack -> broken`, reaching `40/40 = 100%` file accuracy and cutting `source_oof` cost `0.90 -> 0.30`; `W2_25.MAT` risk resolved `2.05 -> 0.87`), BUT EXPOSED A CORRELATED FAILURE MODE at `50–55 Hz`.** Because the 16-rev reassessment classifier copied the same flawed `All60` Node C, pooling `8-rev + 16-rev` amplified the shared `Node C` mistake on `4` high-speed files (`R2_55`, `R1_50`, `N1_55`, `R1_55`), converting safe initial `REASSESS` escalations into `4` wrong `ACCEPT` decisions (`13/17 = 76.5%` holdout accept accuracy). Reassessment is only safe when its tool is **physically orthogonal or less biased** than the initial gate! `[Directly supported by experimental evidence]`

### Q7. Can the model process a raw unseen vibration recording independently of historical experiment artifacts?
- **Answer**: **Yes.** `WindGearDiagnosticEngine` (`inference_pkg/`) + frozen `model_bundle/` loads raw `.mat`/`.npy`/`.npz`/`.csv` files or arrays cleanly with **zero labels, splits, or experiment caches**, verified by `test_phase3_reproducibility.py` (`3/3 PASSED`, raw physics diff `< 1e-4`, stochastic `M=128` diff `< 5e-4`) and live CLI execution on `W2_25.MAT` (`19.61s` end-to-end on RTX 5060 GPU + 8 CPU workers). `[Directly supported by experimental evidence]`

### Q8. Can the frontend Agent consume genuine classification, uncertainty, warning, and decision outputs?
- **Answer**: **Yes.** Versioned `schema_v1.0.0` (`schema.py`, `schema_v1.json`) exports full `window_predictions`, `record_probabilities`, `predictive_uncertainty` (w/ window entropy series, explicit `null` for unidentifiable aleatoric entropy), `parameter_uncertainty` (coherent `U_epi_r`, `window_snr_z_series`), `branch_disagreement`, `record_risk`, traceable `triggered_rules` (`R0–R3`), real `reassessment_result`, `processing_time`, `limitations`, and live streaming `progress_callback` events, plus optional decoupled JSON server (`api_server.py`). `[Directly supported by experimental evidence]`

### Q9. Is additional architecture optimization necessary before formal final ablation experiments?
- **Answer**: **YES—specifically fixing `Node C` (`All60` -> `Order48` + bounded `SpeedProj`) and `R3` reassessment independence before locking the final architecture for publication ablations!** Running formal final ablations or full GPU retraining on the current `All60` `Node C` architecture would leave a diagnosed `63%`-error bug at `45–55 Hz` unaddressed. `[Directly supported by experimental evidence]`

### Q10. Is the model ready to serve as the scientific backend of the operational Diagnostic Agent?
- **Answer**: **Infrastructure & interface: YES (`v1.0.0` production-ready engineering contract). Unattended scientific deployment above `40 Hz` or cross-rig: NOT YET (`CONDITIONAL`).** It is ready right now for **platform integration testing, traceable UI display, and BJUT `[20, 40] Hz` prototype Agent workflows**, but **NOT ready for autonomous high-speed (`>40 Hz`) or cross-machine unattended acceptance** until `Node C` speed invariance and cross-rig validation are resolved. `[Directly supported by experimental evidence]`

---

## 2. Explicit Evidence-Based Recommendation

1. **Do NOT deploy `v1.0.0` autonomously above `40 Hz`**, and **do NOT tweak thresholds against the inspected `40–55 Hz` holdout**.
2. **Immediate Priority (Targeted P1 Fix + New Confirmation Protocol)**:
   - Update `Node C` and `Node M` (and `reassess_16rev`) on `Cond-1 20–35 Hz` only using **`Order48` + bounded `SpeedProj`** (clamped extrapolation / speed-invariant normalization) plus a **post-reassessment G2-waveform guardrail** (never allow `R3` to accept a G1 reassessment if `W5`/`W_head_2` strongly indicates `G2`).
   - Because BJUT `40–55 Hz` has now been inspected, establish an **independent confirmation benchmark** (`MCC5-THU` or fresh physical test recordings / pre-registered speed CV split) for formal final validation before publication or field deployment. `[Requires additional experiments]`

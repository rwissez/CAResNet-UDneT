# 00. Phase 2 Design Review — Executive Summary

**Review Package Directory:** [`phase2_design_review/`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review)  
**Scope Compliance:** Read-only code & metric audit (`0` new GPU trainings launched; `024/`, `025/`, `026/`, `027/`, `full_data_study/`, `phase1_study/`, and `windgear/` untouched). Every claim below is categorized into the four required epistemic states.

---

## 1. Document Index

- [`01_PHASE1_REPRODUCIBILITY_AUDIT.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/01_PHASE1_REPRODUCIBILITY_AUDIT.md) — Independent refit check (`max diff <= 4.4e-5`), Track A1 / B1 / B2a audits, `CR1` rank deficiency (`7/49` centered on `WB`), and Fixed-Prior `Neff-Laplace` fix.
- [`02_FIRST_PRINCIPLES_ANALYSIS.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/02_FIRST_PRINCIPLES_ANALYSIS.md) — Gearbox kinematics resolution theorem (`W` vs `P`), exact decomposition of `test_ood` Wear failure (`AUC = 0.9808` vs `71.4%` recall), and branch-interaction audit.
- [`03_CANDIDATE_ARCHITECTURES.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/03_CANDIDATE_ARCHITECTURES.md) — Full 10-point evaluation of 3 architectures (`Hier-SOIP` selected priority, `MS-PhyWave` deferred, `TempPool-HierState` complementary layer).
- [`04_MATHEMATICAL_DERIVATIONS.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/04_MATHEMATICAL_DERIVATIONS.md) — Exact hierarchical conservation, proof of `0.1584` global temperature distortion, node-wise calibration, and `SOIP` invariance transforms.
- [`05_UNCERTAINTY_FRAMEWORK.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/05_UNCERTAINTY_FRAMEWORK.md) — Joint non-redundant $H(\bar{p})$, Full-Rank Hybrid Covariance $\Sigma_{\text{hyb}}$, `B2a` head MC, $\text{SNR}_z$, $(d_{\text{phys}}, d_{\text{wave}}, D_{\text{JS}})$, and `source_oof` CDF normalization.
- [`06_ABLATION_EXPERIMENT_PLAN.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/06_ABLATION_EXPERIMENT_PLAN.md) — Causal ablation ladder `Baseline -> A -> B1/B2/B3 -> C -> D -> E1 -> E2 -> E3 (+ E4)` under zero-leakage governance.
- [`07_AGENT_DECISION_FRAMEWORK.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/07_AGENT_DECISION_FRAMEWORK.md) — Model-to-Agent interface, same-draw epistemic upper-quantile risk $R_{\text{acc}}^{(0.90)}$, conflict & shift rules for `ACCEPT / REASSESS / HUMAN_REVIEW`.
- [`08_DATA_AND_VALIDITY_AUDIT.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/08_DATA_AND_VALIDITY_AUDIT.md) — Complete 40-file audit (`287,712` windows, `50%` wave / `81.3%–89.3%` phys overlap, 4-tier independence hierarchy, untouched `40–55 Hz` governance).
- [`09_GO_NO_GO_DECISION.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/09_GO_NO_GO_DECISION.md) — Explicit **CONDITIONAL GO** (`Candidate 1` CPU implementation) / **NO-GO** (GPU CNN retraining `Candidate 2` & premature Agent).
- **Verified Audit Script & Tables:** [`verify_phase2_audit.py`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/verify_phase2_audit.py) → [`audit_tables/`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/audit_tables).

---

## 2. Explicit Answers to the 12 Mandatory Review Questions (§VIII.1–12)

### Q1. Which Phase 1 findings are genuinely supported by experimental evidence?
1. `ID-HierPhys` (`All60 Coarse + Order48 Missing/WB`) raises `all_valid` 5-class accuracy from `86.81%` (`027_All60`) to `96.44%–96.61%` (`test`, `fixed_eval300`: `96.93%`) and `89.71%` to `93.83%–94.04%` (`test_ood`), lifting `test` Wear recall from `36.58%` to `89.06%`, `test_ood` Wear recall from `48.83%` to `71.26%–71.61%`, and file accuracy to `5/5` (`test`) & `10/10` (`test_ood`), independently reproduced within `4.4e-5` (`phase1_repro_check.json`) `[Directly supported by existing experimental evidence]`.
2. Naive Laplace epistemic MI $U_{\text{epi}}$ collapses by `93.8%–97.0%` from `300` to `all_valid`, whereas `Cluster CR1` preserves scale invariance (`0.60–0.90x` $U_{\text{epi}}$ ratio), full accuracy (`96.41%` `test`), and `0.8786–0.9131` error-detection AUROC `[Directly supported by existing experimental evidence]`.
3. Phase 1 `neff_laplace` failed (`-9.3 pp` accuracy, `sigma_z = 8.4–10.5`) because it scaled down the prior precision (`alpha_eff = 0.10–0.40`), not because of MC integration `[Directly supported by existing experimental evidence]`.
4. Head-only MC Dropout (`B2a`, `1,538`-param `GAPGMPHead`) preserves `G2` accuracy, cuts `all_valid calib` (`20 Hz`) NLL from `0.5043 -> 0.4171`, and achieves `0.8946` error AUROC on `calib` without over-parameterizing the frozen `140,458`-param backbone `[Directly supported by existing experimental evidence]`.

### Q2. Which findings have statistical or mathematical limitations?
1. **`CR1` Severe Rank Deficiency (`F < d + 1`):** `CR1` has rank `16/61` (`coarse`), `12/49` (`missing`), and **`8/49` (`7/49` centered)** on `wb`, leaving **`86.56%`** of `test_ood` `wb` feature energy inside a zero-variance nullspace; plus uncentered L2 ridge residuals inflate `missing` meat trace by `14.5%` (`covariance_spectrum_audit.csv`) `[Directly supported by existing experimental evidence]`.
2. **`CR1` vs Bayes:** `CR1` is a frequentist penalized M-estimator sandwich covariance, not a Bayesian posterior `[Supported by mathematical derivation]`.
3. **Global Temperature Scaling Partition Violation:** Applying $T = 1.6819$ after 5-class fusion alters coarse probability mass $\sum_{c \in G_1} P_c$ by up to **`0.1584`** (`partition_distortion_audit.json`) `[Directly supported by existing experimental evidence]`, `[Supported by mathematical derivation]`.
4. **Uniform $C(N)$ Softened `Coarse`:** Applying $N_{\text{ref}}/N$ scaling uniformly across all subtasks trimmed `test` `Coarse` accuracy from `0.9941` (`Cfixed`) to `0.9924` (`Cscaled`) `[Directly supported by existing experimental evidence]`.
5. **Single-Specimen & Exploratory OOD Ceiling:** `40` `.MAT` files represent only **`5` physical faulted gears** (`1` per class on `1` BJUT rig), `287,712` windows have `50%` waveform / `81–89%` physics overlap, and `test_ood` (`30/35 Hz`) is exploratory `[Directly supported by existing experimental evidence]`.

### Q3. What is the actual source of the observed classification improvements?
Removing the `12` absolute RMS/crest/kurtosis/envelope-RMS features from `Missing` and `WB` stopped Condition-1 amplitude shortcuts from dominating `Wear vs Broken` (`All60 WB` collapsed to `36.6%` `test` Wear recall, while `Order48 WB` jumped to `89.1%`), paired with the `GAP+GMP` waveform head isolating `Root Crack` where physics fails (`41–51%`) `[Directly supported by existing experimental evidence]`. Neither class priors (`Wear:Broken ≈ 50:50` in `train`) nor data leakage caused the improvement `[Directly supported by existing experimental evidence]`.

### Q4. Why does Wear recognition remain difficult under cross-operating conditions?
Not because classes overlap (`WB` achieves `AUC = 0.9808` on `test_ood` and `0.9894` on `test`), but because: (1) Wear logits drift monotonically negative with speed inside `train` (`W1_20 +6.02 -> W1_35 +4.13`) and across Condition-2 load (`W2_30 +1.96`, `W2_35 +1.25`, total shift `W1 -> W2_ood = -3.486`); (2) **`56.4%`** of that shift (`-1.968`) comes from fixed-Hz `ch1_band3` (`-1.146`) & `ch1_band2` (`-0.822`) transfer shifts as gear meshing frequency sweeps `437.5–765.6 Hz` across static Hz filters; and (3) single 8-rev window spread (`z_std = 2.69–2.97`) pushes `33.6%` of `W2_35` windows below zero despite `100%` file-mean accuracy (`z_mean = +1.25`) `[Directly supported by existing experimental evidence]`, `[Supported by mathematical derivation]`.

### Q5. How should waveform and physical branches be integrated?
Preserve **disjoint physical hierarchical factorization** (`Physics -> Coarse & G1`, `Waveform GAP+GMP -> G2`), verified mathematically by the $4096$-sample waveform Rayleigh limit (`11.72 Hz > carrier sideband 4.38–7.66 Hz`) vs 8-rev physics envelope smearing of `Root Crack` `[Supported by mathematical derivation]`, `[Directly supported by existing experimental evidence]`. Reject unconstrained softmax/PoE averaging (which collapsed `test` Wear recall to `1%–7%` in `extra_baselines`), and use cross-branch disagreement ($D_{\text{JS}}, \Delta G_1$) strictly as a **read-only Agent `REASSESS` guard** rather than letting `W` overwrite `Order48` `WB` `[Directly supported by existing experimental evidence]`, `[Plausible but not yet experimentally validated]`.

### Q6. Should `Cluster CR1` and MC Dropout both be retained?
**Yes — when `CR1` is upgraded to Full-Rank Hybrid (`CR1-cen + FP-Neff nullspace`) and both act on disjoint tree edges.** `Hybrid P` handles physics uncertainties (`Coarse, Missing, WB`) while `B2a` head-only MC Dropout handles waveform `G2` (`{Healthy, Crack}`), so they measure uncertainty on **disjoint modalities and classes without double-counting** `[Supported by mathematical derivation]`, `[Directly supported by existing experimental evidence]`.

### Q7. What is the most promising new architecture to investigate?
**Candidate 1 (`Hier-SOIP`)**: `All60` `Coarse` + Speed-Deconfounded & Within-Band Log-Ratio Normalized `Order48` (`Missing/WB`) + selective $C_{\text{wb}}(N)$ + Node-Wise Partition-Conserving Calibration + `GAP+GMP` `W_head_2` + Read-Only Conflict Guard (`~1,697` trainable params, `< 60 s` CPU, `0` GPU retraining) `[Supported by mathematical derivation]`, `[Plausible but not yet experimentally validated]`. (`Candidate 2 MS-PhyWave` is deferred to Phase 3; `Candidate 3 TempPool-HierState` serves as an optional `K>1` segment/record wrapper `E4` `[Requires additional experiments]`.)

### Q8. How should uncertainty estimation be integrated with the classification model?
Joint same-draw MC sampling (`M=30`) across the 3 `Hybrid` physics edges and `B2a` head dropout outputs predictive mean $\bar{p}$, predictive entropy $H(\bar{p})$, epistemic MI $U_{\text{epi}}$, margin-normalized $\text{SNR}_z = |\mu_z|/\sigma_z$ (replacing unnormalized $\sigma_z$), and `source_oof` CDF-normalized shift indicators $(d_{\text{phys}}, d_{\text{wave}}, D_{\text{JS}})$, aggregated via same-draw weighting to preserve non-vanishing recording uncertainty `[Supported by mathematical derivation]`, `[Directly supported by existing experimental evidence]`.

### Q9. How should the next-stage ablation experiments be designed?
Execute the strict causal ladder (`Baseline -> A -> B1/B2/B3 -> C -> D -> E1 -> E2 -> E3`, plus separate `E4`) with `5` seeds across `native_scale` and `fixed_eval300`, enforcing strict `source_oof` selection, `calib`-only calibration, single-pass `test` confirmation, exploratory `test_ood`, and a **sealed `40–55 Hz` confirmatory WT-Planetary split** `[Requires additional experiments]`.

### Q10. How should the Diagnostic Agent use the model outputs?
Consume $\bar{P}_r$, epistemic `90%` upper-quantile cost risk $R_{\text{acc}}^{(0.90)}(r)$ under `COST`, cross-branch conflict $D_{\text{JS},r}$, and `source_oof`-referenced shift exceedance $s_{\text{shift},r}$ to select `HUMAN_REVIEW` (`s_shift > tau` or high `R_acc^(0.90)`), `REASSESS` (`D_JS` conflict or `{Broken, Wear}` high-variance margin via $K=16$ `TempPool` / 16-rev audit, cost `0.25`), or `ACCEPT` (`tau_cost <= 1.5`), never crude `confidence > 90%` rules `[Supported by mathematical derivation]`, `[Plausible but not yet experimentally validated]`.

### Q11. Are we ready to proceed to formal implementation?
**YES — conditionally for CPU-based Candidate 1 (`Hier-SOIP` + Hybrid Uncertainty + NodeCal, zero GPU retraining); NO for end-to-end GPU CNN retraining (`Candidate 2` / `B2b`) or premature Agent deployment [`09_GO_NO_GO_DECISION.md`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/09_GO_NO_GO_DECISION.md)** `[Directly supported by existing experimental evidence]`, `[Requires additional experiments]`.

### Q12. What additional experiments or theoretical justifications are still required?
1. Execute Candidate 1 ablations `E1` (`SOIP`), `E2` (`NodeCal`), `E3` (`Complete C1 + Hybrid + B2a`) to verify experimentally whether `SOIP` reduces `test_ood` `wear -> broken` drift without hurting `source_oof` or `Missing`/`Broken` `[Requires additional experiments]`.
2. Download and evaluate sealed **`40–55 Hz` WT-Planetary** recordings after freezing Candidate 1 for genuine unseen-speed confirmatory evidence (`EXTERNAL_DATASET_AUDIT.md`) `[Requires additional experiments]`.
3. Evaluate `MCC5-THU` strictly as a cross-rig OOD rejection benchmark (`s_shift` → `HUMAN_REVIEW` rate) `[Requires additional experiments]`.
4. Decide whether Phase 3 (`Candidate 2`) is even needed only after observing Candidate 1's `40–55 Hz` and `calib 20 Hz` `G2` ceiling `[Requires additional experiments]`.

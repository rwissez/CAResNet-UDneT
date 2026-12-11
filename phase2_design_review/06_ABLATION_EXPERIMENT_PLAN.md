# 06. Causal Ablation Experiment Plan

To establish the individual causal contribution of every retained and newly proposed component without confounding architectural, calibration, and uncertainty effects, the next execution phase will evaluate the following controlled experimental ladder. *(Do NOT run GPU training before approval.)*

---

## 1. Controlled Experimental Ladder

All rows use **identical file-level splits** (`20 train / 5 calib / 5 test / 10 exploratory test_ood`, plus genuinely untouched `40–55 Hz` confirmatory holdout once acquired), **identical aligned `all_valid` + `fixed_eval300` windows**, and **5 random seeds** where stochastic MC / network initialization is involved (`[Requires additional experiments]`).

| ID | Waveform Branch | Physics Branch | Uncertainty / Calibration | What It Isolates (Causal Control) |
|---|---|---|---|---|
| **Baseline B0** | `CAResNet` (`All-W`) | None | None | Pure reference waveform model (`scale_ladder`) |
| **Baseline B1** | None | `All60` LR (`5-class`) | None | Pure reference-paper physics (`extra_baselines`) |
| **Baseline B3** | `CAResNet` | `All60` LR | Confidence-adaptive `max-p` | Adapted reference dual-branch fusion (`extra_baselines`) |
| **Baseline 024/027** | `GAP+GMP` | `027_All60` LR | Global $T_{\text{post}}$ (`MAP_det`) | Unmodified Phase 1 baseline (`027_All60`) |
| **Group A (`ID-HierPhys`)** | `GAP+GMP` (`det`) | `All60 Coarse` + `Order48 Miss/WB` (selective $C_{\text{wb}}(N)$) | Global $T_{\text{post}}$ (`MAP_det`) | **Causal effect of feature-invariant `ID-HierPhys`** + selective $C(N)$ |
| **Group B1 (`+ CR1-cen`)** | `GAP+GMP` (`det`) | Same as A | Centered `Cluster CR1` on `P` | Effect of recording-level sandwich covariance (vs rank-deficient baseline) |
| **Group B2 (`+ FP-Neff`)** | `GAP+GMP` (`det`) | Same as A | Fixed-Prior Tempered `Neff-Laplace` ($\alpha_0 = 10$) | Effect of fixed prior in `Neff-Laplace` (`covariance_spectrum_audit.csv`) |
| **Group B3 (`+ Hybrid P`)** | `GAP+GMP` (`det`) | Same as A | $\Sigma_{\text{hyb}} = \Sigma_{\text{CR1-cen}} + P_{\text{null}}\Sigma_{\text{FP}}P_{\text{null}}$ | Effect of filling `CR1`'s 41-D `WB` nullspace with $\Sigma_{\text{FP}}$ |
| **Group C (`+ Head MC`)** | `GAP+GMP` (`MC30`) | Same as A | Head-only MC Dropout (`W_head_2`, `M=30`) only | Effect of `W_head_2` epistemic sampling alone on G2 & 5-class metrics |
| **Group D (`+ Joint Unc`)** | `GAP+GMP` (`MC30`) | Same as A | Same-draw joint `Hybrid P` + `Head MC` + $(d_{\text{phys}}, d_{\text{wave}}, D_{\text{JS}}, \text{SNR}_z)$ | Non-redundant joint uncertainty + shift detection without changing features |
| **Group E1 (`+ SOIP`)** | `GAP+GMP` (`det`) | `All60 Coarse` + `SOIP-Order48` (`BandNorm` / `SpeedProj` selected on `source_oof`) | `MAP_det` (`T_post`) | **Causal classification gain of `SOIP` speed/band invariance** |
| **Group E2 (`+ NodeCal`)** | `GAP+GMP` (`det`) | `Hier-SOIP` | **Node-wise calibration** (`T_coarse, T_miss, T_wb, T_g2`; test $b_{\text{wb}}=0$ vs reg $b_{\text{wb}}$) | Effect of exact coarse-mass conservation vs global $T_{\text{post}}$ |
| **Group E3 (`Final C1`)** | `GAP+GMP` (`MC30`) | `Hier-SOIP` (Complete Candidate 1) | Complete Uncertainty Framework (Group D + NodeCal) | **Complete Candidate 1 system** (Classification + Uncertainty + Agent inputs) |
| **Optional E4 (`Segment`)** | `Hier-SOIP` + `MC30` | `Hier-SOIP` + `TempPool-HierState` ($K \in \{4,8,16\}$) | Same-draw ICC-discounted log-odds pooling | Variance reduction at multi-window segment horizon *(reported in separate table, NEVER mixed with $K=1$)* |

---

## 2. Strict Experimental Protocol & Selection Rules

1. **Zero Test / OOD Peeking:**
   - All hyperparameters ($C_{\text{ref}}$, `SOIP` sub-variant `BandNorm` vs `BandNorm+SpeedProj`, $\alpha_0$, optional $\lambda_b$) MUST be selected strictly on **`source_oof` (4-speed Condition-1 LOSO)** using `Macro-F1`, `WB NLL`, and `BrokenHarm`.
   - **`calib` (20 Hz Condition 2, 5 files)** is permitted ONLY for: (a) fitting scalar temperatures $\tau_e$ (and regularized $b_{\text{wb}}$ if selected cleanly), and (b) fitting Agent decision thresholds (`07_AGENT_DECISION_FRAMEWORK.md`).
   - **`test` (25 Hz Condition 2, 5 files)** is touched once per frozen candidate configuration for confirmation.
   - **`test_ood` (30/35 Hz Condition 2, 10 files)** is explicitly reported as **exploratory** cross-condition generalization (because inspected in `001–027`).
   - **Independent Confirmatory Validation (`40–55 Hz`):** Newly acquired untouched `40–55 Hz` WT-Planetary recordings (`EXTERNAL_DATASET_AUDIT.md`) must remain strictly sealed until Candidate 1 checkpoints & thresholds are frozen `[Requires additional experiments]`.
2. **Protocols & Seeds:**
   - Report both **`native_scale`** (`300 / 1000 / 2000 / 4000 / all_valid`, verifying scale invariance) and **`fixed_eval300`** (`1,500 calib / 1,500 test / 3,000 test_ood`, removing evaluation-set size confounding).
   - Run **5 seeds** (`0, 1, 2, 3, 4`) for stochastic MC sampling (`P + W_2`) and across the 5 saved `GAPGMPHead` checkpoint seeds (`full_data_study/outputs/multiseed_027/` or re-seeded head fits) and report `mean ± std`.
3. **Mandatory Metrics Suite:**
   - **Classification:** Window Accuracy, Macro-F1, File Accuracy (Vote & Mean-Prob), full $5\times 5$ confusion matrices, per-class Precision / Recall / F1 (especially **Wear, Broken, Missing**), and `BrokenHarm` (`Broken`/`Wear` → `Healthy`/`Crack`, and `Wear ↔ Broken` separately).
   - **Uncertainty & Calibration:** ECE (10 bins), NLL, Brier Score, Error AUROC & AUPRC (for $1-\max\bar{p}$, $H(\bar{p})$, $U_{\text{epi}}$, $\text{SNR}_z$, $d_{\text{phys}}$, $d_{\text{wave}}$, $D_{\text{JS}}$), Risk-Coverage curves, AURC, Selective Risk at `{60, 70, 80, 90, 100}%` coverage, and `all_valid / 300` stability ratio.
   - **Compute & Footprint:** Trainable vs frozen parameter counts, CPU/GPU fit time, and per-1,000-window inference latency `[Requires additional experiments]`.

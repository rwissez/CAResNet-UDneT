# Branch 026 Experiment Plan (Source-Validated & Non-Test-Driven)

> **Canonical Protocol**: Identical to `024/run_024.py`: 40 original files × 300 windows/file = 12,000 windows (`4096/2048`, `48 kHz`), file-level split: `train` (Condition 1, 20 files: `20/25/30/35 Hz`), `calib` (Condition 2, 5 files: `20 Hz`), `test` (Condition 2, 5 files: `25 Hz`), and `test_ood` (Condition 2, 10 files: `30/35 Hz`, **strictly exploratory**).

---

## 1. Strict Model-Selection & Anti-Leakage Governance

To completely eliminate test-driven selection:
1. **Forbidden**: `test` (`25 Hz`) and `test_ood` (`30/35 Hz`) labels, accuracies, ECEs, or costs must **never** be used to pick hyperparameters ($\alpha, \eta, C_{\text{wb}}, \lambda_{\tau,\text{wb}}, \lambda_{b,\text{wb}}, \lambda_\tau, \lambda_b, \beta, \tau_{\text{shift}}, \tau_{\text{conf}}$) or to accept/reject a module (`026-A1/A2/A3`, `026-B1/B2`, `026-C`).
2. **Permitted Development Protocols**:
   - **Source 4-Speed Leave-One-Speed-Out (LOSO) CV** inside `train` (`4` folds, each holding out `1` speed = `5` files as unlabeled pseudo-target and labeled OOF validation set, trained on the other `15` files): selects feature sets (`A1`), `alpha` (`A2`), `eta` (`A3`), regularizers (`C_wb`, $\lambda$), `beta`, and `Scheme A` vs. `Scheme B`.
   - **`calib`-Only Post-Hoc Fitting** (`Condition 2, 20 Hz`, `5` files): estimates unsupervised $(\hat{\mu}_2, \hat{\Sigma}_2)$ and fits permitted calibration/threshold parameters (`tau_wb`, `b_wb`, `T_post`, `tau_shift`, or control `QuadraticRegBCTS`) using internal `calib` loss/cross-fit without inspecting `test` or `test_ood`.
3. **Read-Only Evaluation**: `test` and exploratory `test_ood` are executed **once** per frozen configuration and reported transparently with 2,000-bootstrap file-level/window-level intervals as evaluation outcomes—never filtered post-hoc.

---

## 2. Targeted Experiment Sequence

| ID | Research Hypothesis | Exact Modules Active | Frozen Baseline / Control | Selection Dataset | Primary Metrics Reported (on Frozen Eval) |
|---|---|---|---|---|---|
| `026-Base` | Exact identity sanity check of `026` harness | All `026` toggles off ($\alpha=0,\eta=0,\beta=0,\tau_{\text{wb}}=1,b_{\text{wb}}=0$) | `024/E2b_factorized_wb` (`test 87.27%`, `OOD 88.53%`) | Verify diff $< 10^{-12}$ | Window Acc, Macro-F1, `wear` Recall, ECE, NLL, AURC |
| `026-A1` | **Load-invariant spectral energy ratios** (`v_wb`, `30`-dim) reduce scale/load bias in `{broken, wear}` without false wear alarms | `SpectralEnergyExtractor` + `LoadInvariantWB` (`Train {1,4}`) | `024` `WB` (`60`-dim `u_p`) | `C_wb` via Source 4-speed LOSO `G_14` Macro-F1 & NLL | `G_14` `{broken, wear}` recall/prec, full 5-class Acc, Macro-F1 |
| `026-A2` | **Mean-only Condition Alignment** ($\eta=0$) corrects shared Condition 1 $\to$ 2 shift in $u_p$ cleanly without small-sample covariance distortion | `026-A1` + `MeanAligner` ($\alpha$ via LOSO; unlabeled $\hat{\mu}_2$ from `calib`) | `026-A1` ($\alpha=0$) and `024/E2` | $\alpha \in \{0, 0.25, 0.5, 0.75, 1.0\}$ via Source LOSO NLL & Macro-F1 | `P` accuracy, `E2b` accuracy, $\tilde{d}_{\text{align}}$ shift separation (`calib` vs `test` vs `test_ood`) |
| `026-A3` | **Damped Covariance CORAL Ablation** ($\eta > 0$) tests whether shrinkage covariance matching helps or harms relative to Mean-Only alignment (`n_eff=5`) | `026-A2` + `CoralAligner` ($\eta > 0$) | `026-A2` ($\eta=0$) | $\eta \in \{0.1, 0.25, 0.5, 1.0\}$ via Source LOSO NLL | Compare LOSO, `test`, and `test_ood` vs. `026-A2` to test small-$n_{\text{eff}}$ covariance degradation hypothesis |
| `026-B1` | **Hierarchical Conditional Calibration** ($\tilde{q}_{\text{wear}}$ on `calib` $\mathcal{I}_{14}$ + scalar $T_{\text{post}}$) reduces ECE/NLL and `wear -> broken` confusion while preserving $g_{14}$ and $g_2$ | `026-A2` + `HierarchicalWBCalibrator` ($\tau_{\text{wb}}, b_{\text{wb}}, T_{\text{post}}$) | `024` `T_post`-only calibration on `026-A2` | $\lambda_{\tau,\text{wb}}, \lambda_{b,\text{wb}}$ via Source LOSO `I_14` cross-fit NLL; $(\tau_{\text{wb}}, b_{\text{wb}}, T_{\text{post}})$ on `calib` | ECE, NLL, `wear` Recall/Prec, `broken` Recall, $g_1/g_2$ mass error $= 0$ |
| `026-B2` | **Global 5-Class Quadratic Reg-BCTS Control** tests global 5-class bias+temp vs. partition-preserving `026-B1` (never stacked with `B1`) | `026-A2` + `QuadraticRegBCTS` ($\tau \in [0.1,4.0], \mathbf{1}^\top b=0$) | `026-B1` (Primary) & `024` `T_post` | $\lambda_\tau, \lambda_b$ via Source LOSO cross-fit; $(\tau,b)$ on `calib` | ECE, NLL, `healthy` & `wear` recall, cross-group distortion |
| `026-C1` | **Shift-Modulated $T_{\text{eff}}$ Ablation** ($\beta = 0$ vs. $\beta > 0$) tests whether dynamic $T_{\text{eff}}$ hurts `healthy` expected acceptance cost $E_{\text{accept}}(0)$ | `026-B1` + `ShiftModTemp` ($\beta > 0$) vs. `beta = 0` | `026-B1` ($\beta = 0$) | $\beta$ on Source LOSO NLL & AURC | `healthy` $E_{\text{accept}}(0)$, Coverage@0% risk, AURC, ECE, Error-detection AUROC |
| `026-C2` | **Record Aggregation Ablation**: `Scheme A` (unweighted mean) vs. `Scheme B` (`1 - H/ln5` weighted) | `026-B1` + `Scheme A` vs `Scheme B` | Frozen `024` `Scheme B` | Source LOSO record risk-coverage & NLL | Record Acc, File-level NLL, AURC, Error AUROC |
| `026-C3` | **Operational 16-Rev Reassessment & Strict-Priority 3-Way Agent** resolves `{broken, wear}` ties and enforces Priority 1 OOD guard | Complete pipeline `026-A2 + B1` + `Reassess16Rev` + `StrictPriorityAgent` | `024` `policy_cost_conf`, `policy_maxp_rule`, `always_accept`, `always_review` | Thresholds $(\tau_{\text{shift}}, \tau_{\text{conf}})$ from Source LOSO / `calib` quantiles only | Record operational cost, Auto-accept coverage, Selective risk, Reassess rate, Human review rate |

---

## 3. Evaluation Metrics & Acceptance Criteria (Pre-Registered Before Seeing `test`/`test_ood`)

Every experiment `026-A1..C3` logs the unified `024` + trustworthiness metric suite on **Source LOSO OOF** (primary decision basis), **`test` (25 Hz)** (confirmatory single-run evaluation within Condition 2), and **`test_ood` (30/35 Hz)** (**strictly exploratory**):
1. **Classification**: Window Accuracy, Macro-F1, Per-Class Precision/Recall, 5×5 Confusion Matrix, Record-Level Accuracy (`5` `test` files; `10` exploratory `test_ood` files).
2. **Calibration**: ECE (`15` bins), NLL, Brier score, and group-mass drift $|P'(G_1) - P_{\text{E2b}}(G_1)|$.
3. **Proxy Risk & Selective Prediction**: Error-detection AUROC / AUPR using `1 - max p`, `H(p)`, $D_{\text{JS}}(p_W, p_P)$, and $\tilde{d}_{\text{align}}$; Risk-Coverage curve, **AURC**, and selective risk at `{60%, 70%, 80%, 90%, 100%}` coverage.
4. **Operational Decision**: Expected operational cost (`COST` from `024/decision_024.py` with `C_REVIEW = 1.5`), automatic acceptance rate, 16-rev reassessment invocation/resolution rate, and human review rate.

**Non-Test Selection Rule**: A candidate modification advances from `026-A` $\to$ `026-B` $\to$ `026-C` if and only if it **improves or preserves Source 4-Speed LOSO Macro-F1, NLL, and ECE without degrading within-group source precision**, and satisfies all analytical unit tests (identity reduction, convex uniqueness, partition preservation, priority safety). Failure to improve on `test` or exploratory `test_ood` is **reported honestly as a negative or mixed empirical result**, not patched by tuning on `test`/`test_ood`.

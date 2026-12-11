# Branch 025 Experiment Plan: MC Dropout & Hierarchical Uncertainty Propagation

> **Status**: Planned — awaiting user approval of the revised mathematical design before launching any training.  
> **Frozen Reference**: `024/E2b_factorized_wb` (`024/outputs/run_300win/`).

---

## 1. Canonical Protocol & Anti-Leakage Contract

- **Dataset**: 40 WT-Planetary `.MAT` files × 300 windows/file = **12,000 SHA-256-verified windows** (`length=4096`, `stride=2048`, `per_window_std`, `fs=48 kHz`).
- **Splits**: `train` (Cond 1 @ 20/25/30/35 Hz, 20 files / 6,000 win, 4-speed OOF `fold_0..3`), `calib` (Cond 2 @ 20 Hz, 5 files / 1,500 win), `test` (Cond 2 @ 25 Hz, 5 files / 1,500 win), `test_ood` (Cond 2 @ 30/35 Hz, 10 files / 3,000 win, **exploratory**).
- **Zero-Leakage Rules**: `test` and `test_ood` labels never enter training, dropout rate tuning, $S/M$ selection, refiner training, $T_{\text{post}}$ fitting, or threshold selection. Every source OOF fold initializes from the matching `015/b/outputs_40/pipeline/oof/fold_{k}/stage_a_best.pt` (for partial fine-tune) or trains strictly on the 15 training files of fold `k`.

---

## 2. Targeted Experiment Sequence (`025-A` through `025-D`)

| ID | Research Question | Exact Modification & Scope | Control Group | Primary Metrics | Acceptance Criteria | Failure / Kill Criteria |
|---|---|---|---|---|---|---|
| **025-A** | Can properly trained MC Dropout produce useful classification epistemic uncertainty on 4096-pt `CAResNet`? | **A1**: Partial fine-tune (`stage3+fc` + `Dropout1d(0.1/0.15)` + `Dropout(0.20)`) from `015` checkpoints (`M=30` passes). **A2**: Full retrain with MC Dropout from scratch. **A3 (Opt)**: 3-seed Deep Ensemble comparison. Also check $M \in \{10,20,30,50\}$ stability on `source_oof`. | Inference-only Dropout on `stage_a.pt` (sanity negative control) & frozen `024/E2b` | `W` acc, `E2b` acc, error-detection AUROC($U_{\text{epi},W}$), OOD shift AUROC (`calib/test` vs `test_ood`), $M$-convergence | Training with Dropout preserves `W` `source_oof >= 92%` (`healthy >= 85%` OOD after `E2b`); $U_{\text{epi}, W}$ beats deterministic inference-only dropout on error AUROC ($\ge 0.70$) and OOD shift AUROC ($\ge 0.65$) | If MC Dropout fails to preserve `healthy` `G2` accuracy (`< 80%` OOD) or collapses to zero epistemic variance (`< 0.01`), adjust dropout rate strictly on `source_oof` or report negative MC Dropout result |
| **025-B** | Does a latent-logit `ScaleHead` capture meaningful classification aleatoric uncertainty? | Attach `ScaleHead(192->5)` on winning `025-A` `MC_CAResNet`, trained via MC-softmax NLL ($S=16$). Compare **Gaussian** vs **Laplace** latent logit distributions. | `025-A` (homoscedastic `ScaleHead` disabled) | NLL, ECE, error AUROC($U_{\text{alea}, W}$), correlation $\rho(U_{\text{epi}}, U_{\text{alea}})$ | $U_{\text{alea}, W}$ achieves error AUROC $\ge 0.75$, $\rho(U_{\text{epi}}, U_{\text{alea}}) < 0.90$, and improves `source_oof` NLL without degrading accuracy | If Gaussian & Laplace `ScaleHead` overfit or collapse $\sigma_W \to \sigma_{\min}$ identically, report negative aleatoric-head result and omit `ScaleHead` from `025-C` |
| **025-C** | Does propagating `(W, P, WB)` uncertainties through `E2b` and applying bounded refinement improve reliability & accuracy? | Propagate MC Dropout (`W`) + Laplace posteriors (`P`, `WB`) + IQR jitter jointly through `Phi_E2b` (`M=30` draws). Compare **C1**: unrefined MC-propagated `E2b` vs **C2**: bounded 3-axis residual refiner + `calib` $T_{\text{post}}$. | Frozen `024/E2` & `024/E2b` | Window acc, Macro-F1, `wear` & `healthy` recall, `broken_harm`, ECE, NLL, propagated error AUROC, interaction variance $\Delta_{\text{inter}}$ | Propagated `025-C1` improves OOD NLL (`< 0.3556`) or error AUROC over point `024/E2b`; `025-C2` improves or matches `024/E2b` (`OOD >= 88.53%`, `10/10` files, `broken_harm <= 19`) | If learned refiner `025-C2` degrades OOD accuracy or `broken_harm` vs `025-C1`, kill learned refiner ($\gamma_{\max}=0$) and keep `025-C1` (pure propagated `E2b`) |
| **025-D** | Does propagated hierarchical uncertainty enable effective 3-way operational Agent decisions? | Same-draw record aggregation ($P_r^{(m)}$) + `calib`-frozen thresholds routing to `accept` / `physics_reassess` / `human_review`. | `024/E2b` (`decision_024.py`: `policy_cost_conf` & `policy_maxp_rule`) | Record acc, AURC, selective risk @ `50/60/70/80/100%`, `policy_cost`, `human_review` & `physics_reassess` rates, `wear` capture | `<= 10%` selective risk at `80%` automatic/reassessed coverage (`0` errors on `test_ood` 8/10), `100%` `wear` non-accept capture, lower human-review workload / cost than `024/E2b` `policy_cost_conf` (`0.60`) | If `physics_reassess` fails to separate recoverable `W`-shift cases from true errors, revert to 2-way `accept` / `human_review` |

---

## 3. Mandatory Full Evaluation Suite

Every run reports on `source_oof`, `calib`, `test`, and `test_ood` (explicitly marked `exploratory`):
- Window Accuracy & Macro-F1 (+ file-level bootstrap 95% CI), class-wise P/R, `broken_harm`, $5\times 5$ confusion matrices, Record Accuracy (Scheme B & vote).
- Top-label ECE (10 bins), NLL, Brier score, fitted $T_{\text{post}}$.
- Error-detection AUROC/AUPRC and OOD-shift AUROC for each uncertainty component ($U_{\text{epi}, W}, U_{\text{epi}, P}, U_{\text{alea}, W}, U_{\text{alea}, P}, U_{\text{epi, hier}}, H(\bar{p}), 1-\max \bar{p}, D_{\text{JS}}$).
- Record & window Risk-Coverage curves, AURC, selective risk @ `50/60/70/80/100%` (`None` if 0 accepted), operational cost (`COST`, $C_{\text{review}}=1.5$), `physics_reassess` & `human_review` rates.

# Branch 025 Implementation Plan

> **Status**: Specification ready — do NOT execute training or modify `024/`, `026/`, `027/`, or `windgear/` before user approval.

---

## 1. Module Layout (`025/`)

```text
025/
  DESIGN.md                     # Direction correction, MC Dropout redesign, module audit
  MATHEMATICAL_DERIVATION.md    # Complete formulas, nested sampling, Laplace P/WB, propagation
  ARCHITECTURE.md               # Detailed tensor diagram, dropout placement, gradient flow
  EXPERIMENT_PLAN.md            # 025-A through 025-D protocol & acceptance gates
  IMPLEMENTATION_PLAN.md        # This implementation blueprint
  mc_caresnet.py                # MCCAResNet (CAResNet + Dropout1d in stage2/3 + pre-fc Dropout) + partial/full trainer
  scale_head.py                 # Categorical ScaleHead (Gaussian & Laplace latent logits + MC-softmax NLL)
  physics_laplace.py            # Bayesian Laplace posterior H^-1 for P & WB + IQR aleatoric perturbation
  hierarchical_propagation.py   # Joint (W, P, WB) MC hierarchical propagation through Phi_E2b + covariance audit
  uncertainty_refiner.py        # Bounded zero-init 3-axis log-prob refiner + calib T_post
  agent_decision_025.py         # Same-draw record aggregation & 3-way operational Agent
  run_025.py                    # End-to-end 025-A/B/C/D orchestrator writing 025/outputs/run_300win/
  tests/
    test_025.py                 # Unit & contract tests
  outputs/
    run_300win/                 # Isolated checkpoints, CSVs, gate_report.json, RESULTS.md
```

---

## 2. Exact Reuse & Tensor Interfaces

| Component | Source Reuse | Tensor Contract & Config |
|---|---|---|
| `MCCAResNet` | Wraps `CAResNet` (`windgear/models/caresnet.py`) & `enable_mc_dropout` (`windgear/uncertainty/epistemic.py`) | `[B, 1, 4096]` $\to$ `stage2` `[B, 48, 256]` + `Dropout1d(0.10)` $\to$ `stage3` (`Dropout1d(0.15)` after each `ResECABlock`) `[B, 192, 64]` $\to$ `Flatten` `[B, 12288]` + `Dropout(0.20)` $\to$ `fc` `[B, 5]`. Loads `015/.../oof/fold_{k}/stage_a_best.pt` (`source_oof`) or `stage_a.pt` (full) for `025-A1` partial fine-tune (`stage3+fc`, `lr=5e-5`, `15` epochs). |
| `ScaleHead` | Adapts `ScaleHead(192, 5)` (`windgear/models/caresnet_ud.py`) | `[B, 192, 64]` $\to$ `GAP` `[B, 192]` $\to$ `LayerNorm(192)` $\to$ `Linear(192, 5)` clamped `[-8.0, 4.0]`. Samples $S=16$ Gaussian or Laplace latent logits around `mu_W` and optimizes exact categorical MC-softmax NLL. |
| `PhysicsLaplace` | Reads `024/outputs/features_300/{split}.csv` & `021/train.py` `PCOLS` | Fits convex L2 LogisticRegression (`C=0.1`) on source fold; computes closed-form Hessian $H_P^{-1}$ / $H_{\text{wb}}^{-1}$; draws $M=30$ posterior weight samples $\to$ `[M, N, 5]` and `[M, N]` (`q_wb`), plus $S=16$ IQR feature jitter draws. |
| `JointPropagation` | Calls `factorized_posterior` (`024/routing_factorized.py`) per MC draw | Jointly evaluates $p_{\text{E2b}}^{(m)} = \Phi_{\text{E2b}}(p_W^{(m)}, p_P^{(m)}, q_{\text{wb}}^{(m)})$ across $M=30$ draws $\to$ `[M, N, 5]`, decomposing `U_epi_hier`, `U_alea_hier`, and branch-coupling variance $\Delta_{\text{inter}}$. |
| `UncertaintyRefiner` | Standalone `nn.Module` | Input `ell [N, 5]`, `u [N, 7]` $\to$ monotonic $\gamma(u) \in [0, 0.5]$ + zero-init `17->16->3` axes head $\to$ `p_ref [N, 5]`. Trained on `source_oof` (`lr=5e-4`, `40` epochs). Followed by `fit_post_temperature` on `calib`. |
| `AgentDecision025` | Extends `024/decision_024.py` (`COST`, `C_REVIEW=1.5`) | Computes `P_r^(m)` per MC draw across 300 windows (`[300, M, 5] -> [M, 5]`), decomposes record `U_epi_r` & `U_alea_r`, fits thresholds on `calib` (`n=5`), outputs 3-way `accept` / `physics_reassess` / `human_review`. |

---

## 3. Unit Test Checklist (`025/tests/test_025.py`)

1. **MC Dropout Active-Eval Contract**: `enable_mc_dropout` keeps `ChannelNorm` (`LayerNorm`) in eval mode while enabling `Dropout1d`/`Dropout` across repeated forward passes; `mc_samples=1` yields `U_epi == 0`, `mc_samples=30` yields `U_epi >= 0`.
2. **Categorical ScaleHead Contract**: Gaussian and Laplace latent-logit MC softmax outputs strictly lie in $\Delta^4$ and sum to `1.0`; MC-softmax NLL loss is finite and differentiable wrt both `mu_W` and `logvar_W`.
3. **Laplace Physics Posterior**: Hessian $H$ is strictly symmetric positive definite (`min_eig > 0`); zero-jitter & zero-covariance limit recovers point-estimate `024/E2b` identically.
4. **Joint Hierarchical Propagation**: Verify that coupled $(g_{14}^{(m)}, q_{\text{wb}}^{(m)})$ MC sampling captures non-zero $\text{Cov}(g_{14}, q_{\text{wb}})$ and preserves $\sum_c p_{\text{E2b}}^{(m)}(c) = 1$ for every draw $m$.
5. **3-Way Agent & Zero-Leakage**: Verify `accept`, `physics_reassess`, `human_review` partition 100% of records and never touch `test`/`test_ood` labels during fitting.

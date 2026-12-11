# Branch 027 Implementation Plan

> **Status**: Specification ready — do NOT launch training or modify `024/`, `025/`, `026/`, or `015/` before user approval.

---

## 1. Module Layout (`027/`)

```text
027/
  DESIGN.md                     # Architectural review, revisions, and pooling analysis
  MATHEMATICAL_DERIVATION.md    # Hierarchical Bayes model, NLL decomposition, error propagation
  ARCHITECTURE.md               # Detailed diagram, tensor shapes, parameter & gradient tables
  EXPERIMENT_PLAN.md            # Progressive 027-A through 027-E experimental plan
  IMPLEMENTATION_PLAN.md        # This implementation blueprint
  waveform_heads.py             # W_head_2 pooling variants (AttnPool, GAP+GMP, RegFlatten, GAP) + MultiTaskCAResNet
  physics_specialized.py        # P_coarse, P_tooth3, 027-D0 restricted control, 027-D2 2-stage physics
  hierarchical_fusion.py        # fuse_soft, fuse_hard, coarse_error_propagation_audit
  train_waveform.py             # 4-speed OOF + full source trainer for 027-A, 027-B, 027-C
  run_027.py                    # End-to-end 027-A..E orchestrator writing 027/outputs/run_300win/
  tests/
    test_027.py                 # Unit & contract tests
  outputs/
    run_300win/                 # Isolated checkpoints, CSVs, gate_report.json, RESULTS.md
```

---

## 2. Exact Reuse, Tensor Shapes, and Training Details

| Module | Reuse / Input Source | Exact Tensor Operations & Config |
|---|---|---|
| `waveform_heads.py` | Wraps `CAResNet` (`windgear/models/caresnet.py`) | `AttnPoolHead`: `[B,192,64]` $\to$ `Conv1d(192->32, k=1)->Tanh->Conv1d(32->1, k=1)->Softmax(dim=-1)` $\to$ weighted sum `[B,192]` $\to$ `LayerNorm(192)->Dropout(0.3)->Linear(192,2)`. `GAPGMPHead`: `[B,384] -> Linear(384,2)`. `RegFlattenHead`: `[B,12288] -> LayerNorm->Dropout(0.5)->Linear(12288,2)`. `MultiTaskCAResNet`: shares `CAResNet.forward_feature_map`, keeps `fc_5` (`12288->5`) + attaches selected `W_head_2` (`[B,2]`). |
| `train_waveform.py` | Initializes fold $k$ from `015/.../oof/fold_{k}/stage_a_best.pt` and full model from `015/.../stage_a.pt`; reads `feature_cache/*.pt` (`027-A`) or SHA-256-verified raw `4096` windows from `data/wt_split/` (`027-B/C`) | `027-A`: frozen backbone, AdamW (`lr=5e-4, wd=1e-2`), batch `64`, `40` epochs on $G_2$ (`2,400` win). `027-B`: freeze `stem, stage1, stage2`, unfreeze `stage3` (`lr=1e-5`) + `W_head_2` (`lr=1e-4`), `20` epochs on $G_2$. `027-C`: `stage3` (`1e-5`) + `fc_5` & `W_head_2` (`1e-4`), `20` epochs on all `6,000` win with ground-truth $G_2$-masked CE ($\lambda_{\text{mtl}}$ chosen on nested source OOF). |
| `physics_specialized.py` | Reads `024/outputs/features_300/{train,calib,test,test_ood}.csv` | Fits `P_coarse` (`StandardScaler + LogisticRegression(C=0.1)`), `P_tooth3` (`C=0.1, balanced`, $y \in \{1,2,4\}$ only), `027-D0` (5-class restricted), and `027-D2` (2-stage `{2}` vs `{1,4}` + `WB`) in 4-speed OOF and full source `train`. |
| `hierarchical_fusion.py` | Uses `fit_post_temperature`, `apply_temperature`, `compute_metrics` (`024/routing_factorized.py`) | Implements `fuse_soft(g1, q_tooth, q_w2) -> [N,5]`, `fuse_hard(...) -> [N,5]`, and `audit_coarse_errors(y_true, g1, pred_soft, pred_hard)` quantifying downstream conditional errors when $G_1$/$G_2$ is misrouted. |
| `run_027.py` | Uses `evaluate_record_decisions` (`024/decision_024.py`) | Evaluates `024/E2`, `024/E2b`, `027-A..E` on identical `12,000` windows; outputs `comparison.csv`, `per_file.csv`, `coarse_audit.csv`, `records.csv`, `risk_coverage.csv`, `gate_report.json`, `RESULTS.md`. |

---

## 3. Unit Test Checklist (`027/tests/test_027.py`)

1. **Pooling Head Contracts**: All 4 `W_head_2` variants map `[B, 192, 64]` $\to$ `[B, 2]`; `AttnPool` attention weights strictly sum to `1.0` across `T=64` frames.
2. **Gradient Masking & Freeze Verification**: In `027-B`, `stem/stage1/stage2` parameters have `requires_grad=False`; in `027-C`, a batch with zero $G_2$ samples produces zero gradient on `W_head_2` while still updating `fc_5`.
3. **Training-Label Isolation**: Assert `P_tooth3` receives only labels `{1, 2, 4}` and `W_head_2` receives only ground-truth `{0, 3}` labels (never `P_coarse` predictions).
4. **Simplex & Partition Consistency**: `fuse_soft` and `fuse_hard` produce non-negative rows summing to `1.0` with $\sum_{c \in G_1} p(c) = g_1$ and $\sum_{c \in G_2} p(c) = 1 - g_1$.
5. **Coarse-Error Audit**: Verify `audit_coarse_errors` reports exact `G1->G2` / `G2->G1` counts and demonstrates soft recovery vs hard zero-probability failure.

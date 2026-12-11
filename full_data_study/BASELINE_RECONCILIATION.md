# Baseline Reconciliation & GAP+GMP Parameter Audit

## 1. Resolution of the Frozen `024/E2b` Baseline Discrepancy

### Root Cause
In `027/run_027.py:reference_branch_probs()` (lines 166–175 prior to fix):
- For `source_oof`, `027` loaded `base_logits` from `015/b/outputs_40/pipeline/oof/fold_{k}/held_stream.pt` and applied raw `softmax(base_logits, dim=1)`.
- However, for `calib`, `test`, and `test_ood`, `027` loaded `arr["probs"]` from `015/b/outputs_40/pipeline/A/{split}.npz`, which already contained **`015` Stage-A temperature-scaled probabilities** (for example, `calib.npz probs[0] = [0.9025, 0.0268, 0.0305, 0.0231, 0.0171]` vs raw `softmax(logits) = [1.0, 5.85e-16, 2.12e-15, 1.33e-16, 6.57e-18]`).
- By contrast, frozen `024/run_024.py` loads `015/b/outputs_40/pipeline/A/{split}.csv` and calls `021/train.py:w_prob()`, which applies raw `softmax` (`T=1`) to `logit_healthy..logit_wear`.
- Feeding pre-tempered `W` probabilities into `factorized_posterior` slightly altered the `W` conditional ratio `w0 / (w0 + w3)` and shifted `T_post` from `2.1530` to `1.6435`, creating the spurious mismatch (`test 87.47%`, `broken_harm=14` vs frozen `024` `test 87.27%`, `broken_harm=17`).

### Fix & Verification
- Updated `027/run_027.py:reference_branch_probs()` to load `015/b/outputs_40/pipeline/A/{split}.csv`, align strictly by `sample_id` (verifying `y_true` and `file` match), and compute `reference_p.w_prob(aligned_csv)` identically to `024/run_024.py`.
- Re-executed `027/run_027.py --stage E --output 027/outputs/formal_20261210` and `pytest 024/tests 025/tests 026/tests 027/tests -q` (all 26 tests pass).
- Historical `024/outputs/run_300win/` files were **not** modified.

| Baseline | Split | 024 Frozen Acc | 027 Reconciled Acc | 024 Macro-F1 | 027 Macro-F1 | 024 Harm | 027 Harm | 024 ECE | 027 ECE | 024 NLL | 027 NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `024_E2` (`T=2.2137`) | `source_oof` | 0.9748 | 0.9748 | 0.9746 | 0.9746 | 117 | 117 | 0.1196 | 0.1196 | 0.1853 | 0.1853 |
| `024_E2` (`T=2.2137`) | `calib` | 0.7960 | 0.7960 | 0.7538 | 0.7538 | 39 | 39 | 0.0669 | 0.0669 | 0.5161 | 0.5161 |
| `024_E2` (`T=2.2137`) | `test` | 0.8593 | 0.8593 | 0.8491 | 0.8491 | 17 | 17 | 0.0791 | 0.0791 | 0.3801 | 0.3801 |
| `024_E2` (`T=2.2137`) | `test_ood` | 0.8773 | 0.8773 | 0.8737 | 0.8737 | 19 | 19 | 0.0886 | 0.0886 | 0.3719 | 0.3719 |
| `024_E2b` (`T=2.1530`) | `source_oof` | 0.9757 | 0.9757 | 0.9755 | 0.9755 | 103 | 103 | 0.1138 | 0.1138 | 0.1772 | 0.1772 |
| `024_E2b` (`T=2.1530`) | `calib` | 0.7933 | 0.7933 | 0.7490 | 0.7490 | 39 | 39 | 0.0699 | 0.0699 | 0.5125 | 0.5125 |
| `024_E2b` (`T=2.1530`) | `test` | 0.8727 | 0.8727 | 0.8658 | 0.8658 | 17 | 17 | 0.0921 | 0.0921 | 0.3523 | 0.3523 |
| `024_E2b` (`T=2.1530`) | `test_ood` | 0.8853 | 0.8853 | 0.8828 | 0.8828 | 19 | 19 | 0.0959 | 0.0959 | 0.3556 | 0.3556 |

## 2. Exact Parameter Audit of `027` `GAPGMPHead`

Verified directly from `027/waveform_heads.py:GAPGMPHead` and `027/outputs/formal_20261210/A/head2_full.pt`:

- Input feature map from CAResNet `forward_feature_map(x)`: `[B, 192, 64]`
- Concatenated pooling `[features.mean(-1), features.amax(-1)]`: `[B, 384]`
- `classifier`: `nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.3), nn.Linear(384, 2))`

| Tensor Key | Shape | Dtype | Parameter Count | Layer |
| --- | --- | --- | ---: | --- |
| `classifier.0.weight` | `(384,)` | `torch.float32` | 384 | `LayerNorm(384)` scale |
| `classifier.0.bias` | `(384,)` | `torch.float32` | 384 | `LayerNorm(384)` shift |
| `classifier.2.weight` | `(2, 384)` | `torch.float32` | 768 | `Linear(384, 2)` weight |
| `classifier.2.bias` | `(2,)` | `torch.float32` | 2 | `Linear(384, 2)` bias |
| **Total** | — | — | **1,538** | `GAPGMPHead` |

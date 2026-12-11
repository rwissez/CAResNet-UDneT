# 03 — Mathematical Review and Empirical Validation Checks

**Reference Code**: [unified_model.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/unified_model.py). **Verification Artifact**: [math_validation_checks.json](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase3_unified_diagnosis/outputs/math_validation_checks.json).

---

## 1. Hierarchical Draw-Wise Propagation & Jensen's Gap (§4.1)

For every parameter draw $m \in \{1..M\}$ and window $i$, node logits scaled by frozen MAP temperatures $(T_c, T_m, T_{\text{wb}}, T_{g2}) = (1.99856, 0.81716, 1.30799, 3.74461)$ map strictly inside the tree factorization:
$$g_1^{(m)} = \sigma\Big(\frac{z_c^{(m)}}{T_c}\Big), \quad q_m^{(m)} = \sigma\Big(\frac{z_m^{(m)}}{T_m}\Big), \quad q_w^{(m)} = \sigma\Big(\frac{z_{\text{wb}}^{(m)}}{T_{\text{wb}}}\Big), \quad q_2^{(m)} = \sigma\Big(\frac{z_{g2}^{(m)}}{T_{g2}}\Big)$$
producing valid 5-class probability vectors $P_i^{(m)} \in \Delta^4$ which are then averaged: $\bar{P}_i = \frac{1}{M}\sum_{m=1}^M P_i^{(m)}$.

### Verified Numerical Invariants
- **Non-negativity & Exact Normalization**: Verified across all `287,712` windows (`test_math_invariants_exact_partition_and_spd` and `run_unified_validation.py`): $\min P_{i,c} > 0$, $\max_i |\sum_c \bar{P}_{i,c} - 1| < 10^{-11}$. `[Directly supported by experimental evidence]`
- **Exact Coarse-Group Mass Conservation**: $\max_i |\bar{P}_i(G_1) - \frac{1}{M}\sum_m \sigma(z_{c,i}^{(m)}/T_c)| < 10^{-10}$, guaranteeing downstream `(T_m, T_wb, T_g2)` calibration never alters coarse group probabilities. `[Supported by mathematical derivation]`
- **Non-Zero Jensen's Gap (Why Plugging Mean Logits Fails)**: Comparing exact draw-averaged probabilities $\mathbb{E}_\theta[P(\theta)]$ against deterministic plug-in $P(\mathbb{E}[\theta])$ yields substantial L1 gaps (`math_validation_checks.json`):
  - `calib`: mean L1 = **`0.04557`**, max L1 = **`0.40106`**
  - `test`: mean L1 = **`0.04675`**, max L1 = **`0.44109`**
  - `test_ood`: mean L1 = **`0.04293`**, max L1 = **`0.40434`**
  Therefore averaging complete 5-class stochastic vectors is mathematically required rather than plugging mean edge logits into the nonlinear tree. `[Directly supported by experimental evidence]`

---

## 2. Hybrid Covariance Statistical Nature & Conditioning (§4.2)

For each physics node, $\Sigma_{\text{hyb}} = \Sigma_{\text{CR1-cen}} + P_{\text{null}} \Sigma_{\text{FP}} P_{\text{null}}^\top$:
- **What `Cluster CR1` Estimates**: Empirical cluster-robust sandwich covariance across the $F$ independent recordings ($F=20$ Coarse, $F=12$ Missing, $F=8$ WB), capturing true between-recording and speed-fold variance without window-autocorrelation optimism, but strictly limited to $\operatorname{rank} \le F - 1$.
- **What `fp_neff_laplace` Estimates**: An ICC-tempered Hessian inverse $( \frac{N_{\text{eff}}}{N} X_b^\top W X_b + \operatorname{diag}(10^{-4}, \alpha_0 \mathbf{1}) )^{-1}$ providing smooth prior-stabilized uncertainty along directions unspanned by the $F$ recording score vectors.
- **Verified SPD & Rank Diagnostics (`math_validation_checks.json`)**:
  - **Node C (`d_aug=61`)**: `rank = 61/61`, `trace = 6.9326`, $\lambda_{\min} = 6.74\times 10^{-7}$, `cond = 1.25e6` (reflects wide Condition-1 multi-order range in `All60`, strictly SPD).
  - **Node M (`d_aug=49`)**: `rank = 49/49`, `trace = 4.4528`, $\lambda_{\min} = 4.82\times 10^{-5}$, `cond = 6826.3`.
  - **Node WB (`d_aug=49`)**: `rank = 49/49`, `trace = 4.2092`, $\lambda_{\min} = 0.02639$, **`cond = 17.18`** (extremely well-conditioned).
- **Epistemic Disclaimer**: $\Sigma_{\text{hyb}}$ is a **pragmatic sandwich-plus-prior statistical approximation** constructing a valid PSD full-rank sampling ellipsoid across correlated recordings; it is **NOT** derived from an exact Bayesian likelihood over correlated windows. `[Supported by mathematical derivation]`

---

## 3. MC Convergence & Recording-Coherent Locked vs IID Dropout (§4.3–§4.4)

### A. Antithetic Monte Carlo Convergence (`test`, `35,659` windows, `V4`)
| Draws `M` | `test` Acc | `test` NLL | Mean `U_epi` | `AUROC(U_epi)` | `AUROC(SNR_z)` | Mean L1 vs `M=256` | Max L1 vs `M=256` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0.96528 | 0.12690 | 0.04311 | 0.93100 | 0.95926 | 0.01260 | 0.20301 |
| 64 | 0.96523 | 0.12676 | 0.04211 | 0.93765 | 0.95935 | 0.00808 | 0.10717 |
| **128** | **0.96534** | **0.12633** | **0.04177** | **0.93761** | **0.95920** | **0.00499** | **0.08797** |
| 256 (ref) | 0.96525 | 0.12781 | 0.04474 | 0.93661 | 0.95933 | 0.00000 | 0.00000 |

`M = 128` cuts mean probability L1 discrepancy below `0.005` while preserving full `AUROC` stability (`0.9376` / `0.9592`), justifying `M = 128` as the Phase 3 standard. `[Directly supported by experimental evidence]`

### B. Mathematical Proof on `calib R2_20.MAT` (`7,503` windows): Locked vs IID MC Dropout
In `R2_20.MAT` (the sole G2 borderline recording), comparing recording-coherent **locked** dropout masks (one Bernoulli draw $m$ shared across all `7,503` windows) vs **naive window-i.i.d.** dropout (`seed=42`, `M=128`):
- **Window-IID MC Dropout**: `std(q_rec(crack)) = 0.001466`, recording `U_epi_r(G2) = 5.6e-6` (**collapses by $\sim 1/\sqrt{7503}$ as an artifact of summing independent window noise!**).
- **Recording-Coherent Locked MC Dropout**: `std(q_rec(crack)) = 0.070878`, recording `U_epi_r(G2) = 0.01308` (**`2,336x` larger true model parameter dispersion preserved at the recording level!**).

This directly validates §4.4 experimentally. `[Directly supported by experimental evidence]`

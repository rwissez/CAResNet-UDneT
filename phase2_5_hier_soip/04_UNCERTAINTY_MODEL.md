# 04 — Uncertainty Model: Hybrid Covariance, Head-Only MC Dropout, and `SNR_z`

**Implementation**: [uncertainty_models.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/uncertainty_models.py).

---

## 1. Epistemic Distinction: What Each Quantity Measures

Phase 2.5 strictly avoids conflating distinct statistical objects:

| Symbol | Name | Space / Source | What It Actually Measures |
|---|---|---|---|
| `U_epi` | Mutual Information | Probability space (`H[E[p]] - E[H[p]]`) | Parameter/dropout disagreement inducing predictive variance across `M = 30` draws |
| `H_pred` | Predictive Entropy | 5-class probability vector | Total predictive ambiguity (combines near-boundary class overlap + epistemic spread) |
| `sigma_z` | Latent Logit Std | Active hierarchy logit path | Combined physics (`NodeCovarianceBundle`) + waveform (`mc_gapgmp`) logit std |
| `SNR_z` | Hierarchical Margin SNR | Logit margin / logit std | Distance to the nearest active decision gate along the predicted path in std units |
| `d_phys`, `d_wave` | Mahalanobis Distance | Feature space (`All60` & `GAP+GMP 384`) | Distance from Condition-1 class centroids (**domain shift detector, NOT calibrated error probability**) |
| `D_JS`, `delta_g1` | Branch Disagreement | Cross-branch (`Hier-SOIP` vs `W5`) | Structural disagreement between physics-gated posterior and raw 5-class CAResNet |

`[Supported by mathematical derivation]`

---

## 2. Physical-Branch Covariance Estimators

For any binary physics node with design matrix $X_b \in \mathbb{R}^{N \times d_{\text{aug}}}$ ($d_{\text{aug}} = d+1$), balanced weights $w_i$, predicted probabilities $\hat{p}_i = \sigma(X_{b,i}\theta_{\text{MAP}})$, and Hessian $H_{\text{naive}} = X_b^\top W X_b + \operatorname{diag}(10^{-4}, C_{\text{used}}^{-1}\mathbf{1})$ with $\Sigma_{\text{naive}} = H_{\text{naive}}^{-1}$ ([uncertainty_models.py#L54-L93](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/uncertainty_models.py#L54-L93)):

1. **Cluster CR1 & Centered CR1 (`cluster_cr1`, `cluster_cr1_cen`)**: Let $g_f = \sum_{i \in f} w_i (y_i - \hat{p}_i) x_{b,i} \in \mathbb{R}^{d_{\text{aug}}}$ for recording $f \in \{1..F\}$ (`F = 20` Coarse, `F = 12` Missing, `F = 8` WB):
   $$\Sigma_{\text{CR1}} = \frac{F}{F-1} \Sigma_{\text{naive}} \Big(\sum_{f=1}^F g_f g_f^\top\Big) \Sigma_{\text{naive}}, \qquad \Sigma_{\text{CR1-cen}} = \frac{F}{F-1} \Sigma_{\text{naive}} \Big(\sum_{f=1}^F (g_f - \bar{g})(g_f - \bar{g})^\top\Big) \Sigma_{\text{naive}}$$
   **Structural Defect — Rank Deficiency**: $\operatorname{rank}(\Sigma_{\text{CR1-cen}}) \le F - 1$ (`<= 19` in $d_{\text{aug}}=61$ for Coarse, `<= 11` in $49$ for Missing, `<= 7` in $49$ for WB!). Thus CR1 is blind in $42$, $38$, and $42$ orthogonal directions respectively! `[Supported by mathematical derivation]`

2. **Fixed-Prior Tempered $N_{\text{eff}}$-Laplace (`fp_neff_laplace`)**: Estimates recording intraclass correlation $\text{ICC}$ and effective independent sample size $N_{\text{eff}}$ via `compute_icc_neff`, forming:
   $$H_{\text{FP}} = \frac{N_{\text{eff}}}{N} (X_b^\top W X_b) + \operatorname{diag}\big(10^{-4}, \alpha_0 \mathbf{1}\big), \qquad \Sigma_{\text{FP}} = H_{\text{FP}}^{-1}$$
   Using fixed $\alpha_0$ prevents prior precision from collapsing relative to $N_{\text{eff}}$ as $N \to 287\text{k}$, but treats dependence through a single scalar tempering ratio. `[Supported by mathematical derivation]`

3. **Hybrid Covariance (`hybrid_cr1_fp_null`)**: Let $P_{\text{null}} = V_{\text{null}} V_{\text{null}}^\top$ project onto the nullspace of $\Sigma_{\text{CR1-cen}}$ (eigenvalues $\le 10^{-10}\lambda_{\max}$). Define the candidate hybrid covariance:
   $$\Sigma_{\text{hyb}} = \Sigma_{\text{CR1-cen}} + P_{\text{null}} \Sigma_{\text{FP}} P_{\text{null}}^\top$$
   Sample factor: $F_{\text{hyb}} = [F_{\text{CR1-cen}},\; P_{\text{null}} L_{\text{FP}}] \in \mathbb{R}^{d_{\text{aug}} \times (F + d_{\text{aug}})}$ so $F_{\text{hyb}} F_{\text{hyb}}^\top = \Sigma_{\text{hyb}}$ identically.
   - **Verified Matrix Properties (WB node, $\alpha_0^* = 10.0$ on `source_oof`, [e2_alpha0_sensitivity.csv](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/outputs/e2_alpha0_sensitivity.csv))**:
     **Exact Full Rank**: `rank = 49 / 49` (vs `7 / 49` for CR1-cen), **SPD**: $\lambda_{\min} > 0$, well-conditioned (`wb_cond = 17.18` at $\alpha_0=10.0$, bounded between `10.17` at $\alpha_0=40$ and `42.20` at $\alpha_0=2.5$).
   - **Scientific Epistemic Status**: $\Sigma_{\text{hyb}}$ is a **frequentist sandwich + tempered prior hybrid statistical model**, NOT an exact Bayesian posterior. It is statistically justified for rank completion and finite-cluster stability, while its prior scale $\alpha_0$ introduces sensitivity that must be selected strictly on `source_oof` (`alpha_0* = 10.0`). `[Supported by mathematical derivation]`

---

## 3. Head-Only MC Dropout (`W_head_2` B2a) & Joint Propagation

Frozen CAResNet feature maps (`[B, 192, 64]`) and BatchNorm buffers remain strictly in `.eval()` / `torch.no_grad()`. During inference (`M = 30` stochastic passes), only `GAPGMPHead.classifier[1]` (`Dropout(p=0.3)`) is activated, producing $q_{2}^{(m)} = \sigma(z_{g2}^{(m)})$ across `m = 1..30` ([mc_gapgmp.py#L125-L149](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase1_study/mc_gapgmp.py#L125-L149)). `[Directly supported by experimental evidence]`

Pairing draw `m` of physics logits `(zc^(m), zm^(m), zw^(m))` from `hybrid_cr1_fp_null` with draw `m` of waveform logits `zg2^(m)` via `fuse_from_node_logits` gives $M=30$ valid 5-class probabilities $P^{(m)}$ (`sum = 1`), from which:
- $\bar{P} = \frac{1}{M}\sum_{m=1}^M P^{(m)}$, predictive entropy $H_{\text{pred}} = H(\bar{P})$, and mutual information $U_{\text{epi}} = H(\bar{P}) - \frac{1}{M}\sum_{m=1}^M H(P^{(m)})$.
- **Hierarchical Logit `SNR_z`** ([uncertainty_models.py#L150-L179](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/uncertainty_models.py#L150-L179)): For predicted class $\hat{y}$, takes the minimum margin-to-std ratio along its active binary gates:
  $$\text{SNR}_z = \begin{cases} \min(\text{SNR}_c, \text{SNR}_{g2}) & \hat{y} \in \{0, 3\} \\ \min(\text{SNR}_c, \text{SNR}_m) & \hat{y} = 2 \\ \min(\text{SNR}_c, \text{SNR}_m, \text{SNR}_w) & \hat{y} \in \{1, 4\} \end{cases}, \qquad \text{SNR}_k = \frac{|\mu_{z,k}|}{\sqrt{\sigma_{z,k}^2 + 10^{-8}}}$$
`[Supported by mathematical derivation]`

---

## 4. Shift Detection Module Limitation

`SourceManifoldShiftDetector` ([uncertainty_models.py#L182-L227](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/uncertainty_models.py#L182-L227)) fits a shared within-class Ledoit-Wolf shrinkage precision matrix strictly on Condition-1 training features (`All60` physics & `384`-d waveform) and reports minimum class Mahalanobis distance `d` plus source-OOF empirical CDF quantile `q`. **Crucial caveat verified in E3**: any unseen-load recording (`calib`, `test`, `test_ood` in Condition 2) lies completely outside Condition-1 covariance (`d_wave` jumps `18.9 -> 186–191`), saturating `s_shift = max(q_phys, q_wave) = 1.0` for **every** Condition-2 file—so raw `s_shift` detects *operating condition change* rather than *misclassification likelihood*. `[Directly supported by experimental evidence]`

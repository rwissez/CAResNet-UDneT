# 05. Unified Mathematical Framework for Uncertainty

This framework strictly separates and unifies **four distinct statistical quantities**: (1) Total Predictive Uncertainty, (2) Hierarchical Epistemic / Parameter Uncertainty, (3) Input Distribution Shift, and (4) Decision-Boundary SNR, avoiding naive arithmetic summation of uncalibrated scales `[Supported by mathematical derivation]`.

---

## 1. Deconstructing the Four Uncertainty Quantities

| Quantity | Formula / Space | What It Measures | Failure Mode If Misused |
|---|---|---|---|
| **1. Total Predictive Entropy $H(\bar{p})$** | $-\sum_{c=0}^4 \bar{p}_c(x)\log \bar{p}_c(x)$ | Combined aleatoric ambiguity + epistemic spread in 5-class probability space | Sensitive to temperature $\tau$ and collapses if model is overconfident OOD `[Directly supported by existing experimental evidence]` |
| **2. Epistemic Mutual Information $U_{\text{epi}}^{\text{MI}}(x)$** | $H(\bar{p}(x)) - \frac{1}{M}\sum_{m=1}^M H(p^{(m)}(x))$ | Disagreement across plausible parameter draws $\theta^{(m)}$ induced by finite recording count $F$ (`P`) & head weights (`W_2`) | Vanishes exponentially in saturated tails ($|\mu_z| \gg 1$), missing far-OOD inputs `[Supported by mathematical derivation]` |
| **3. Domain / Feature Shift $(d_{\text{phys}}, d_{\text{wave}}, D_{\text{JS}})$** | Mahalanobis distances in `P` & `W` + JS branch disagreement | Input deviation from the Condition-1 training manifold in feature space (`no label needed`) | Distance from centroid $\neq$ probability of error along decision-orthogonal directions `[Plausible but not yet experimentally validated]` |
| **4. Margin-Normalized Logit SNR $\text{SNR}_z(x)$** | $\min_{e \in \text{active}(x)} \frac{|\mu_{z,e}(x)|}{\sqrt{\sigma_{z,e}^2(x) + \epsilon}}$ | How many parameter standard deviations a prediction sits from the decision boundary | **Raw $\sigma_z(x)$ without $|\mu_z|$ gave `0.31–0.57` AUROC** in Phase 1 because extreme confident samples have huge $\|x\|$ `[Directly supported by existing experimental evidence]` |

---

## 2. Fixing Cluster `CR1`: The Full-Rank Hybrid Physics Covariance

Phase 1 + our Phase 2 spectrum audit ([`covariance_spectrum_audit.csv`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/audit_tables/covariance_spectrum_audit.csv)) revealed two defects when `CR1` and `Neff-Laplace` were tested separately:
- **Defect A (`CR1` Rank Deficiency):** With $F \in \{8, 12, 20\} < d+1 \in \{49, 61\}$, $\Sigma_{\text{CR1}}$ has rank $\le F$ (`7/49` centered on `wb`!), leaving **`86.56%`** of `test_ood` `wb` feature energy inside its zero-variance nullspace (`59.70%` `missing`, `60.57%` `coarse`) `[Directly supported by existing experimental evidence]`.
- **Defect B (Phase 1 `Neff-Laplace` Over-Dispersion):** Scaling prior precision $\alpha_{\text{eff}} = N_{\text{eff}} \lambda_{\text{mean}} \in [0.10, 0.40]$ caused $\operatorname{tr}(\Sigma_{\text{Neff}}) = 288.5$ (`coarse`) and `26.48` (`wb`), ruining accuracy by `-9.3 pp` `[Directly supported by existing experimental evidence]`.
- **Defect C (`CR1` Penalty Centering):** Under L2 shrinkage $\sum_f g_f \neq 0$, inflating uncentered `missing` meat trace by `14.5%` (`cen_ratio = 0.8732`) `[Directly supported by existing experimental evidence]`.

### Mathematical Construction of $\Sigma_{\text{hyb}}$
For each binary physics node $e \in \{\text{coarse}, \text{miss}, \text{wb}\}$:
1. Compute **Centered Cluster Sandwich Covariance**:
   $$
   \bar{g} = \frac{1}{F_e}\sum_{f=1}^{F_e} g_f, \qquad \Sigma_{\text{CR1-cen},e} = \frac{F_e}{F_e - 1}\, H_{\text{reg},e}^{-1} \left[\sum_{f=1}^{F_e}(g_f - \bar{g})(g_f - \bar{g})^\top\right] H_{\text{reg},e}^{-1}.
   $$
2. Compute **Fixed-Prior Tempered `Neff-Laplace` Covariance** (keeping prior precision $\alpha_0 = 10.0$ independent of $N$ while tempering only likelihood by $N_{\text{eff},e}^{\text{ICC}}/N_e$):
   $$
   H_{\text{FP},e} = \frac{N_{\text{eff},e}^{\text{ICC}}}{N_e}\, F_{\text{full},e} + \operatorname{diag}(10^{-4},\, \alpha_0, \dots, \alpha_0), \qquad \Sigma_{\text{FP},e} = H_{\text{FP},e}^{-1}.
   $$
3. Let $P_{\text{null},e} = U_{0,e} U_{0,e}^\top$ be the orthogonal projector onto the zero-eigenvalue subspace of $\Sigma_{\text{CR1-cen},e}$ ($\lambda_j \le 10^{-10}\lambda_{\max}$). Define the **Full-Rank Hybrid Covariance**:
   $$
   \Sigma_{\text{hyb},e} = \Sigma_{\text{CR1-cen},e} + P_{\text{null},e}\, \Sigma_{\text{FP},e}\, P_{\text{null},e}.
   $$

**Theorem (Properties of $\Sigma_{\text{hyb},e}$):**  
1. **Strict Positive Definiteness (Full Rank $d_e + 1$):** Every direction in $\operatorname{span}(U_{\text{pos}})$ carries empirical recording-level uncertainty $\Sigma_{\text{CR1-cen},e}$, while its orthogonal complement carries full-rank Bayesian prior-bounded variance $P_{\text{null},e}\Sigma_{\text{FP},e}P_{\text{null},e} \succ 0$ on `null(CR1)`. Verified in `covariance_spectrum_audit.csv`: ranks `61/61` (`coarse`), `49/49` (`missing`), `49/49` (`wb`), min eigenvalues strictly positive (`7.3e-5`, `9.8e-5`, `0.0237`) `[Supported by mathematical derivation]`, `[Directly supported by existing experimental evidence]`.  
2. **$O(1/F_e)$ Replication Invariance:** Under $k\times$ overlapping window replication inside fixed $F_e$ files, both $\Sigma_{\text{CR1-cen},e}$ and $\frac{N_{\text{eff},e}^{\text{ICC}}}{N_e} F_{\text{full},e}$ remain $O(1)$ `[Supported by mathematical derivation]`.  
3. **Empirically Improves OOD NLL:** Verified on `WB test_ood`, probit NLL improves from `0.3401` (`cr1_raw`) / `0.3667` (`naive_laplace`) down to **`0.3203` (`hybrid_cr1_fp_null`)** at unchanged accuracy (`0.8529`) `[Directly supported by existing experimental evidence]`.

---

## 3. Non-Redundant Joint Sampling of `Hybrid Physics` + `Head-Only MC Dropout`

Consider a single Monte Carlo index $m \in \{1, \dots, M\}$ ($M = 30$):
- Sample physics edge parameters **independently across its 3 disjoint binary factors**:
  $\theta_e^{(m)} = \hat{\theta}_e + L_{\text{hyb},e} \xi_e^{(m)}$, where $L_{\text{hyb},e} = \big[L_{\text{CR1-cen},e},\, P_{\text{null},e} \operatorname{chol}(\Sigma_{\text{FP},e})\big] \in \mathbb{R}^{(d_e+1)\times(F_e + d_e + 1)}$ and $\xi_e^{(m)} \sim \mathcal{N}(0, I)$, giving $(g_1^{(m)}, q_m^{(m)}, q_w^{(m)})$.
- Independently draw one head dropout mask $z_{\text{drop}}^{(m)} \sim \text{Bernoulli}(1 - 0.3)$ inside `GAPGMPHead` on the deterministic pooled representation $\psi_W(x)$ (with `LayerNorm` & `CAResNet` in `.eval()`), giving $q_2^{(m)}$.
- Apply node-wise `calib` temperatures $\tau_e$, then compose exact 5-class draw $p^{(m)}(x) = \text{Fuse}\!\big(\tilde{g}_1^{(m)}, \tilde{q}_m^{(m)}, \tilde{q}_w^{(m)}, \tilde{q}_2^{(m)}\big)$.

**Proof of Zero Double-Counting:**  
Parameter uncertainty enters *through completely disjoint tree branches and parameter sets* ($\theta_{\text{coarse}}, \theta_{\text{miss}}, \theta_{\text{wb}}$ on physics features $\phi$; $W_{\text{head},2}$ on waveform features $\psi_W$). Even though $\phi$ and $\psi_W$ come from the same vibration recording, the Bayesian variance of *model parameters* across those separate heads factorizes across conditionally independent tasks (`G1` vs `G2`, and nested `Missing | G1` vs `WB | {1,4}`) `[Supported by mathematical derivation]`. (Within `W_head_2`, keeping `M=30` yields minor single-window MC variance `max_diff <= 0.136`, reducible if needed via $M=50$ at `< 0.1 s` GPU cost.)

---

## 4. Distribution-Shift & Cross-Branch Disagreement Metrics

All three shift detectors use **unlabeled `train` source statistics only** (shrinkage Ledoit-Wolf covariance $(\hat{\mu}_{\text{src}}, \hat{\Sigma}_{\text{src}})$ or nearest class-conditional prototype):
1. **Physics Feature Shift Distance ($d_{\text{phys}}$):**  
   $$
   d_{\text{phys}}(x) = \min_{c \in \{0..4\}} \sqrt{(\phi_{\text{all}}(x) - \hat{\mu}_{c,\text{phys}})^\top \hat{\Sigma}_{\text{LW,phys}}^{-1} (\phi_{\text{all}}(x) - \hat{\mu}_{c,\text{phys}})}.
   $$
   Detects unmodeled Hz-band / envelope anomalies (`Order48 + Excl12`) even if logistic logits saturate `[Plausible but not yet experimentally validated]`.
2. **Waveform Representation Shift Distance ($d_{\text{wave}}$):**  
   Computed in normalized `384`-d `GAP+GMP` feature space $\psi_W(x)$ using class-conditional Ledoit-Wolf distance $\min_{c \in \{0..4\}}$ (`source_oof` pooled features). Directly targets the unmodeled `20 Hz` Cond-2 `calib` waveform shift (`crack -> healthy`) `[Plausible but not yet experimentally validated]`.
3. **Cross-Branch Disagreement ($D_{\text{JS}}$):**  
   Comparing normalized coarse-group agreement or 5-class JSD between full-model $\bar{p}(x)$ and an auxiliary 5-class waveform reference $p_{W5}(x)$:
   $$
   D_{\text{JS}}(x) = \operatorname{JSD}\!\big(\bar{p}(x) \,\|\, p_{W5}(x)\big) \in [0, \log 2], \qquad \Delta G_1(x) = |\bar{g}_1(x) - p_{W5}(G_1 \mid x)|.
   $$

---

## 5. Joint Representation & Statistical Normalization (No Arbitrary Addition)

Because nats (`H`, `U_epi`), Mahalanobis $\chi$ distances (`d_phys`, `d_wave`), and margin SNR have incompatible units and tails, **do NOT add them linearly**. Instead, construct a **calibrated 5-tuple uncertainty state vector** using empirical CDF (conformal rank $q$-values) anchored strictly to **`source_oof` quantiles** (`N=143,404` windows / `20` files):
$$
\mathbf{u}(x) = \Big[\, H(\bar{p}(x)),\;\; U_{\text{epi}}^{\text{MI}}(x),\;\; \text{SNR}_z(x),\;\; d_{\text{phys}}(x),\;\; d_{\text{wave}}(x),\;\; D_{\text{JS}}(x) \,\Big]^\top,
$$
and compute a distribution-free **Source-OOF Marginal Exceedance Score**:
$$
s_{\text{shift}}(x) = \max\!\Big(\hat{F}_{\text{src}}^{\text{phys}}(d_{\text{phys}}(x)),\;\; \hat{F}_{\text{src}}^{\text{wave}}(d_{\text{wave}}(x))\Big) \in [0, 1],
$$
where $\hat{F}_{\text{src}}(\cdot)$ is the empirical CDF on `source_oof`. For recording $r$ with $N_r$ windows:
- Aggregate posterior **per MC draw first** (`same-draw aggregation`, `025/agent_decision_025.py`) $P_r^{(m)} = \sum_{n=1}^{N_r} w_n p_n^{(m)}$, preserving within-recording parameter correlation so **recording epistemic MI $U_{\text{epi},r} = H(\bar{P}_r) - \frac{1}{M}\sum_m H(P_r^{(m)})$ does not vanish as $N_r \to \infty$** `[Directly supported by existing experimental evidence]`, `[Supported by mathematical derivation]`.
- Summarize recording shift via upper tail quantile $q_{90}(s_{\text{shift}, n \in r})$ or median alongside $U_{\text{epi},r}$ and $H(\bar{P}_r)$ `[Supported by mathematical derivation]`.

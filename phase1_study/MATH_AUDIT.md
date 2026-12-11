# Phase 1 Mathematical Audit (`MATH_AUDIT.md`)

This document records the exact mathematical equations verified directly against the installed `scikit-learn 1.9.0` and `PyTorch` implementations prior to executing Phase 1.

---

## 1. Track A1: `LogisticRegression` Objective & Scale-Consistent Regularization

In `scikit-learn 1.9.0`, `LogisticRegression(C=C, class_weight=...)` solves the penalized weighted log-likelihood:
$$
\min_{w, b} \; \frac{1}{2C}\|w\|_2^2 + \sum_{i=1}^{N} s_i \, \ell\!\left(y_i, w^\top x_i + b\right),
$$
where `class_weight="balanced"` assigns $s_i = \frac{N}{K \cdot N_{y_i}}$ so that $\sum_{i=1}^{N} s_i = N$.

- **Failure of fixed $C = 0.1$**: Dividing by $N$ yields the per-sample empirical objective $\frac{1}{2 C N}\|w\|_2^2 + \frac{1}{N}\sum_{i=1}^N s_i \ell_i$. Holding $C=0.1$ fixed while scaling correlated windows from `300/file` ($N=6{,}000$) to `all_valid` ($N=143{,}404$) decreases effective per-sample L2 regularization by $23.9\times$, inflating $\|w\|_2$ from $2.30$ to $4.69$ on `WB` and overfitting to Condition-1 shortcuts.
- **Scale-invariant regularization**: Replicating any dataset $k\times$ preserves $\frac{1}{N}\sum_i s_i \ell_i$; setting $C(N) = C_{\text{ref}} \cdot \frac{N_{\text{ref}}}{N}$ keeps $\frac{1}{2 C(N) N} = \frac{\lambda_{\text{mean}}}{2}$ strictly constant.
- **Direct verification (`test_phase1.py`)**: On $10\times$ exact data replication, `LogisticRegression(C=0.1)` vs `LogisticRegression(C=0.01)` matched to **`1.11e-16`** in coefficients and **`8.33e-17`** in intercept.

### Task-Decoupled Invariance Mapping (`ID-HierPhys`)
For each sub-task in the `D2` hierarchy:
- **Coarse gate ($G_1 = \{1,2,4\}$ vs $G_2 = \{0,3\}$)**: Uses `All60` (`48` dimensionless order ratios + `8` RMS envelope/time amplitudes + `4` crest/kurtosis). Anchor at `300`-win: $N_{\text{ref}}=6{,}000, C_{\text{ref}}=0.1$ ($\lambda_{\text{mean}}=1/600$).
- **Missing-tooth gate (`Missing` vs `{Broken, Wear}` inside $G_1$)**: Uses `Order48` (strictly dimensionless local-floor-normalized harmonic & sideband ratios). Anchor at `300`-win: $N_{\text{ref}}=3{,}600, C_{\text{ref}}=0.1$ ($\lambda_{\text{mean}}=1/360$).
- **Wear-vs-Broken gate (`Wear` vs `Broken` inside $\{1, 4\}$)**: Uses `Order48` strictly, eliminating the 8 load-dependent absolute RMS features and 4 sign-flipping crest/kurtosis features. Anchor at `300`-win: $N_{\text{ref}}=2{,}400, C_{\text{ref}}=0.1$ ($\lambda_{\text{mean}}=1/240$). *(Source-only 4-speed LOSO sweep over scale-invariant $\lambda_{\text{mean}}$ multipliers is also verified.)*

---

## 2. Track B1: Why $N_{\text{eff}}$ Cannot Use Lag-1 AR(1) & Exact Formulation of the 3 Covariance Estimators

### A. Recording-Level ICC $N_{\text{eff}}$ vs. Lag-1 AR(1) $N_{\text{eff}}$
Empirical check across `scale_indices.json` in `train` (`20` files):
- Because `make_windows` subsamples `300 -> 1000 -> 2000 -> 4000 -> all_valid` across a fixed 5-minute file, lag-1 autocorrelation $r_1$ reflects *stride spacing* rather than *recording-level pseudo-replication* ($r_1 = 0.02 \to -0.03 \to 0.07 \to 0.45 \to 0.75$), giving erratic $N_{\text{eff}}^{\text{AR1}} = 5{,}769 \to 34{,}933 \to 20{,}612$.
- Instead, we compute the **within-class one-way random-effects ANOVA Intraclass Correlation Coefficient (ICC)** across recordings (`file` clusters) per feature dimension and take the median across classes/features:
  $$
  \text{ICC} = \operatorname{clip}\!\left(\frac{\text{MSB} - \text{MSW}}{\text{MSB} + (n_0 - 1)\,\text{MSW}},\, 0,\, 1\right), \qquad N_{\text{eff}}^{\text{ICC}} = \sum_{f=1}^{F} \frac{n_f}{1 + (n_f - 1)\,\text{ICC}}.
  $$
- Verified directly across scales: `med_ICC` stays constant at `0.158–0.165`, giving **$N_{\text{eff}}^{\text{ICC}} = 124.2,\; 120.9,\; 122.8,\; 122.1,\; 122.6$** (invariant to sampling density!).

### B. Regularization-Consistent `Neff-Laplace` Posterior
Using $\alpha_{\text{eff}} = N_{\text{eff}} \lambda_{\text{mean}}$ so the prior scales consistently with $N_{\text{eff}}$ likelihood terms (note $\hat{\theta}_{\text{MAP}}$ minimizes the $N$-scaled objective so its MAP point matches, while the posterior precision scales both likelihood and prior to the $N_{\text{eff}}$ sample unit):
$$
H_{\text{eff}} = \frac{N_{\text{eff}}}{N} \, \tilde{X}^\top \operatorname{diag}\!\big(s_i \hat{p}_i(1-\hat{p}_i)\big) \tilde{X} + \operatorname{diag}\!\left(10^{-4},\; N_{\text{eff}}\lambda_{\text{mean}}, \dots, N_{\text{eff}}\lambda_{\text{mean}}\right), \qquad \Sigma_{\text{Neff}} = H_{\text{eff}}^{-1}.
$$
When $N$ increases by replication ($n_f \to k n_f$, fixed $F$ and fixed $\text{ICC} > 0$), $N_{\text{eff}}$ converges to a finite asymptote $\le F / \text{ICC}$, so **both $\frac{N_{\text{eff}}}{N}\tilde{X}^\top W \tilde{X}$ and $N_{\text{eff}}\lambda_{\text{mean}}$ remain bounded $O(1)$**.

### C. Finite-Cluster Corrected Sandwich (`CR1`)
With $F$ independent recordings (`F=20` for Coarse, `12` for Missing, `8` for WB):
$$
g_f = \sum_{i \in f} s_i (y_i - \hat{p}_i)\tilde{x}_i \in \mathbb{R}^{d+1}, \qquad B = \sum_{f=1}^{F} g_f g_f^\top, \qquad H_{\text{reg}} = \tilde{X}^\top W \tilde{X} + \operatorname{diag}\!\left(10^{-4},\; \tfrac{1}{C(N)},\dots,\tfrac{1}{C(N)}\right),
$$
$$
\Sigma_{\text{CR1}} = \frac{F}{F - 1}\, H_{\text{reg}}^{-1} B H_{\text{reg}}^{-1}.
$$
- Under $k\times$ replication inside files, $H_{\text{reg}} \to k H_{\text{reg}}$ (since $1/C(kN)=k/C(N)$) and $g_f \to k g_f \implies B \to k^2 B$, so $\Sigma_{\text{CR1}}$ is **strictly invariant to $k$** without needing an explicit $N_{\text{eff}}$ formula.
- **Caveat**: $\operatorname{rank}(\Sigma_{\text{CR1}}) \le \min(d+1, F)$. Samples are drawn directly via the exact low-rank square-root factor $L = \sqrt{\frac{F}{F-1}} H_{\text{reg}}^{-1} G^\top \in \mathbb{R}^{(d+1)\times F}$: $\theta^{(m)} = \hat{\theta} + L \xi^{(m)}$, $\xi^{(m)} \sim \mathcal{N}(0, I_F)$.

### D. `LOSO-Jackknife` Domain Sensitivity Dispersion *(Not a Bayesian Posterior)*
Let $S_{\text{full}}$ standardize features on all $K=4$ source speeds (`20, 25, 30, 35 Hz`). Fitting $\hat{\theta}^{(-k)}$ on the common $S_{\text{full}}$-standardized design matrix excluding speed $k$ gives leave-one-speed-out empirical dispersion:
$$
\bar{\theta} = \frac{1}{K}\sum_{k=1}^{K} \hat{\theta}^{(-k)}, \qquad \Sigma_{\text{LOSO}} = \frac{K-1}{K} \sum_{k=1}^{K} \big(\hat{\theta}^{(-k)} - \bar{\theta}\big)\big(\hat{\theta}^{(-k)} - \bar{\theta}\big)^\top.
$$
Because $K=4$, $\operatorname{rank}(\Sigma_{\text{LOSO}}) \le 3$; it measures **cross-speed parameter sensitivity**, not within-domain Bayesian parameter variance. For joint draw generation we compare pure $\Sigma_{\text{LOSO}}$ (via exact $K$-column factor) and combined $\Sigma_{\text{Neff}} + \Sigma_{\text{LOSO}}$.

### E. Probability-Space vs. Logit-Space Uncertainty
- **Probability-space**: predictive entropy $H(\bar{p}) = -\sum_c \bar{p}_c \log \bar{p}_c$, top-class margin uncertainty $1 - \max_c \bar{p}_c$, and BALD mutual information $U_{\text{epi}}^{\text{MI}} = H(\bar{p}) - \frac{1}{M}\sum_{m=1}^M H(p^{(m)})$. Near decision saturation ($|\mu_z| \gg 1$), $\text{Var}(\sigma(z)) \approx [\sigma(\mu_z)(1-\sigma(\mu_z))]^2 \sigma_z^2$ vanishes exponentially even when $x$ is far OOD!
- **Logit-space**: exact analytical predictive logit standard deviation $\sigma_z(x) = \sqrt{\tilde{x}^\top \Sigma \tilde{x}}$ does **not** vanish under logit saturation, and allows checking probit-approximated expectation $\sigma\!\big(\mu_z / \sqrt{1 + \frac{\pi}{8}\sigma_z^2}\big)$ against MC draw averaging. We combine sub-task logit stds into an interpretable 5-class summary $\sigma_z^{\text{hier}}(x) = \sqrt{\bar{g}_1 \sigma_{z,\text{coarse}}^2 + \bar{g}_1(1-\bar{q}_m)\sigma_{z,\text{wb}}^2 + (1-\bar{g}_1)\sigma_{z,\text{g2}}^2}$.

---

## 3. Track B2a: Head-Only MC Dropout in `GAP+GMP`

`GAPGMPHead` (`027/waveform_heads.py`, `1,538` trainable params) has structure:
`LayerNorm(384) -> Dropout(p=0.3) -> Linear(384, 2)`.
- Backbone `CAResNet` (`ChannelNorm`) and `GAPGMPHead.classifier[0]` (`LayerNorm(384)`) remain strictly in `.eval()` mode (`requires_grad=False`, zero stochastic batch statistics).
- Only `GAPGMPHead.classifier[1]` (`nn.Dropout(0.3)`) is set to `.train()` during `M=30` inference passes (tested for convergence across `M in {10, 20, 30, 50}`).
- Produces deterministic `q_det(x)`, MC mean `q_mc(x)`, Group-2 BALD MI `U_epi,G2(x)`, and logit-space std `sigma_z,G2(x)` directly propagated alongside Track B1 draws through the partition-consistent hierarchy.

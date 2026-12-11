# Branch 025 Mathematical Derivation: MC Dropout, Scale Head, and Hierarchical Uncertainty Propagation

> **Scope**: Complete mathematical derivations for Branch `025` anchored on frozen `024/E2b_factorized_wb`.  
> **Notation**: Vectors are column vectors unless indexed; $\Delta^{K-1} = \{p \in \mathbb{R}_{\ge 0}^K : \sum_k p_k = 1\}$ denotes the $(K-1)$-simplex; $H(p) = -\sum_k p_k \log(p_k + \epsilon)$ denotes Shannon entropy in nats.

---

## 1. MC Dropout Predictive Distribution (Waveform Branch `W`)

### 1.1 Variational Posterior Induced by Structured Dropout
Let $x_w \in \mathbb{R}^{1 \times 4096}$ denote a standardized vibration window and let $\omega = \{W_\ell\}_{\ell \in \mathcal{L}_{\text{drop}}}$ denote the stochastic parameters in the Dropout-equipped layers of `CAResNet` (`stage2` output channels, `stage3` `ResECABlock` channels, and `fc` input features). Under Gal & Ghahramani's variational interpretation, Dropout defines a factorized Bernoulli variational distribution $q_\phi(\omega)$:
$$\omega_\ell = \hat{W}_\ell \cdot \text{diag}(z_\ell), \qquad z_{\ell, j} \stackrel{\text{i.i.d.}}{\sim} \text{Bernoulli}(1 - p_\ell)$$
where $\hat{W}_\ell$ are the learned weights (scaled by $(1 - p_\ell)^{-1}$ during active Dropout so $\mathbb{E}_{q_\phi}[W_\ell] = \hat{W}_\ell$) and $p_\ell \in (0, 1)$ are fixed dropout rates (`p_s2 = 0.10`, `p_s3 = 0.15`, `p_fc = 0.20`). Note that `ChannelNorm` (`LayerNorm` across channels) and `Conv1d` deterministic filters in `stem` and `stage1` remain deterministic.

### 1.2 Predictive Quantities Over $M$ Stochastic Forward Passes
Drawing $\omega^{(m)} \stackrel{\text{i.i.d.}}{\sim} q_\phi(\omega)$ for $m = 1, \dots, M$, each forward pass yields deterministic conditional logits $\mu_W^{(m)}(x_w) = f_W(x_w; \omega^{(m)}) \in \mathbb{R}^5$ and conditional class probabilities:
$$p_W^{(m)}(y = c \mid x_w, \omega^{(m)}) = \text{softmax}\!\left(\mu_W^{(m)}(x_w)\right)_c, \qquad c \in \{0, 1, 2, 3, 4\}$$
From $\{p_W^{(m)}\}_{m=1}^M$, the approximate Bayesian predictive distribution and uncertainty summaries are:
- **Predictive Mean** (Monte Carlo estimator of $\int p(y \mid x_w, \omega)\,q_\phi(\omega)\,d\omega$):
  $$\bar{p}_W(c \mid x_w) = \frac{1}{M} \sum_{m=1}^M p_W^{(m)}(c \mid x_w) \in \Delta^4$$
- **Predictive Variance (Per-Class & Total Trace)**:
  $$\text{Var}_q\big[p_W(c \mid x_w)\big] = \frac{1}{M}\sum_{m=1}^M \big(p_W^{(m)}(c \mid x_w) - \bar{p}_W(c \mid x_w)\big)^2, \qquad V_W^{\text{epi}}(x_w) = \sum_{c=0}^4 \text{Var}_q\big[p_W(c \mid x_w)\big]$$
- **Total Predictive Entropy** (measures *total* predictive uncertainty = epistemic + aleatoric):
  $$U_{\text{total}, W}(x_w) = H\!\big(\bar{p}_W(\cdot \mid x_w)\big) = -\sum_{c=0}^4 \bar{p}_W(c \mid x_w)\log \bar{p}_W(c \mid x_w)$$
- **BALD Mutual Information** (measures **epistemic uncertainty** only, i.e., expected reduction in entropy upon observing true weights $\omega$):
  $$U_{\text{epi}, W}(x_w) = \mathcal{I}(Y; \omega \mid x_w) = H\!\big(\bar{p}_W(\cdot \mid x_w)\big) - \frac{1}{M}\sum_{m=1}^M H\!\big(p_W^{(m)}(\cdot \mid x_w)\big) \ge 0$$
  By Jensen's inequality on the strictly concave function $H(\cdot)$, $U_{\text{epi}, W}(x_w) \ge 0$ holds **always**, with equality iff all $M$ MC passes produce identical probability vectors.

---

## 2. Aleatoric Uncertainty via Heteroscedastic Scale Head

### 2.1 Why Regression NLL Cannot Be Used for Classification
In `UDNet` (`uem.py`), the signal is continuous ($y(t) \in \mathbb{R}$) and follows a heteroscedastic Gaussian/Laplace regression likelihood $p(y \mid \mu, \sigma)$. For 5-class fault diagnosis, the target is a discrete one-hot label $y \in \{0, 1, 2, 3, 4\}$: applying regression MSE/Gaussian NLL to discrete class indices is mathematically invalid (imposes arbitrary metric ordering $0 < 1 < 2 < 3 < 4$). Instead, following Kendall & Gal (2017), **heteroscedastic noise is placed on the latent logits $z_W \in \mathbb{R}^5$** prior to `softmax`.

### 2.2 Latent Logit Distributions (`Gaussian` vs `Laplace`)
Given MC-Dropout feature map $F^{(m)}(x_w) \in \mathbb{R}^{192 \times 64}$, the Mean Head produces $\mu_W^{(m)} \in \mathbb{R}^5$, and the Scale Head (`LayerNorm(192) -> Linear(192, 5)`, clamped to $[\eta_{\min}, \eta_{\max}] = [-8.0, 4.0]$) produces raw scale parameter $\eta^{(m)} \in \mathbb{R}^5$:
- **Gaussian Latent Logits** (`025-B1`):
  $$\log \sigma_W^2 = \eta^{(m)}, \qquad \sigma_W = \exp(\tfrac{1}{2}\eta^{(m)}), \qquad z_W^{(m, s)} = \mu_W^{(m)} + \sigma_W \odot \epsilon^{(m, s)}, \quad \epsilon^{(m, s)} \sim \mathcal{N}(0, I_5)$$
- **Laplace Latent Logits** (`025-B2`, heavier-tailed robustness to impulsive vibration outliers):
  $$\log b_W = \eta^{(m)}, \qquad b_W = \exp(\eta^{(m)}), \qquad \sigma_W^2 = 2 b_W^2, \qquad z_W^{(m, s)} = \mu_W^{(m)} + b_W \odot \xi^{(m, s)}$$
  where $\xi_c = -\text{sign}(u_c)\log(1 - 2|u_c|)$, $u_c \sim \text{Uniform}(-\tfrac{1}{2}, \tfrac{1}{2})$ (inverse-CDF sampling, zero variance discontinuity).

### 2.3 Categorical Likelihood & Training Loss
Each latent logit sample $z_W^{(m, s)}$ is mapped to $\Delta^4$ via $\pi^{(m, s)} = \text{softmax}(z_W^{(m, s)})$. Integrating over the latent noise with $S$ Monte Carlo samples yields the **categorical aleatoric likelihood**:
$$p_W^{(m)}(y = c \mid x_w, \omega^{(m)}) \approx \frac{1}{S}\sum_{s=1}^S \text{softmax}\!\left(z_W^{(m, s)}\right)_c$$
and the exact **Monte Carlo Log-Likelihood loss** (using log-sum-exp for numerical stability):
$$\mathcal{L}_{\text{alea}}(x_w, y; \omega^{(m)}) = -\log\!\left(\frac{1}{S}\sum_{s=1}^S \text{softmax}\!\left(z_W^{(m, s)}\right)_y + \epsilon\right) = -\text{LogSumExp}_{s=1}^S\Big(\log\text{softmax}(z_W^{(m,s)})_y\Big) + \log S$$
**Interpretation**: When a window is inherently ambiguous (e.g., overlapping `healthy` and faint `root_crack`), increasing $\sigma_{W,c}(x_w)$ spreads `softmax` samples across competing classes, smoothing $p_W^{(m)}$ and lowering peak confidence without forcing $\mu_W$ to diverge. Unlike `UEM1d` reconstruction variance, $\sigma_W(x_w)$ is directly calibrated by categorical cross-entropy on fault labels.

---

## 3. Joint Uncertainty Decomposition ($M \times S$ Nested Sampling)

Let $(\omega^{(m)})_{m=1}^M \sim q_\phi(\omega)$ denote $M$ epistemic MC Dropout passes, and for each $m$, let $(\epsilon^{(m,s)})_{s=1}^S$ denote $S$ aleatoric logit draws. Define:
$$p^{(m)} = \frac{1}{S}\sum_{s=1}^S \text{softmax}\!\left(z^{(m, s)}\right) \in \Delta^4, \qquad \bar{p} = \frac{1}{M}\sum_{m=1}^M p^{(m)} \in \Delta^4$$
1. **Predictive Entropy Decomposition**:
   $$U_{\text{total}} = H(\bar{p}), \qquad U_{\text{alea}} = \frac{1}{M}\sum_{m=1}^M H\!\left(p^{(m)}\right), \qquad U_{\text{epi}} = U_{\text{total}} - U_{\text{alea}} \ge 0$$
2. **Law of Total Variance (Covariance Form on Probability Vector $p$)**:
   $$\Sigma_{\text{total}}(x) = \text{Cov}_{m, s}\!\big[\pi^{(m, s)}\big] = \underbrace{\frac{1}{M}\sum_{m=1}^M \text{Cov}_{s}\!\big[\pi^{(m, s)} \mid \omega^{(m)}\big]}_{\Sigma_{\text{alea}}(x)\text{ (within-mask noise)}} + \underbrace{\text{Cov}_{m}\!\big[p^{(m)}\big]}_{\Sigma_{\text{epi}}(x)\text{ (between-mask epistemic)}}$$
   Taking the trace gives the exact scalar identity $V_{\text{total}} = V_{\text{alea}} + V_{\text{epi}}$.

**Identifiability Analysis**: Under single-label supervision $(x_i, y_i)$, $U_{\text{epi}}$ and $U_{\text{alea}}$ are identifiable *architecturally* rather than purely from label noise: $U_{\text{alea}}$ is constrained by the low-capacity `ScaleHead` (`965` params) as a smooth function of `GAP(F)` reflecting *in-distribution label overlap*, whereas $U_{\text{epi}}$ arises from *weight/channel mask sensitivity* (`stage2`/`stage3`/`fc` Bernoulli masks) which amplifies when an OOD input activates inconsistent feature channels. Empirically, identifiability must still be verified (`025-B`) by checking correlation $\rho(U_{\text{epi}}, U_{\text{alea}}) < 0.90$ and verifying that $U_{\text{epi}}$ increases more strongly than $U_{\text{alea}}$ from `train` to `test_ood`.

---

## 4. Uncertainty Propagation Through Hierarchical `E2b` Fusion

### 4.1 Bayesian Laplace Posterior for Physics Branches `P` and `WB`
Let `P` be the source-fitted L2-regularized multinomial logistic regression ($\theta_P \in \mathbb{R}^{5 \times 60}$, precision $\alpha_P = 1/C = 10.0$) and `WB` be the binary L2-regularized logistic regression on `{1, 4}` ($\theta_{\text{wb}} \in \mathbb{R}^{60}$, precision $\alpha_{\text{wb}} = 10.0$). Since both objectives are **strictly convex**, the Laplace approximation around the MAP solution $\hat{\theta}$ gives an asymptotically exact Gaussian parameter posterior:
$$q(\theta_{\text{wb}}) = \mathcal{N}\!\left(\hat{\theta}_{\text{wb}},\, H_{\text{wb}}^{-1}\right), \qquad H_{\text{wb}} = \sum_{i \in \{1,4\}} \hat{q}_i(1 - \hat{q}_i)\, \tilde{x}_{p,i}\tilde{x}_{p,i}^\top + \alpha_{\text{wb}} I_{60} \succ 0$$
and analogously for each class block of $H_P = \nabla^2_{\theta_P} \mathcal{L}_P(\hat{\theta}_P) + \alpha_P I_{300}$ (or block-diagonal per-class Hessian / Fisher information matrix). Drawing $\theta_P^{(m)} \sim \mathcal{N}(\hat{\theta}_P, H_P^{-1})$ and $\theta_{\text{wb}}^{(m)} \sim \mathcal{N}(\hat{\theta}_{\text{wb}}, H_{\text{wb}}^{-1})$ captures **physics epistemic uncertainty** (`u_epi_P`, `sigma_wb`) in closed form!  
For **physics aleatoric uncertainty**, we additionally perturb $u_p^{(m, s)} = u_p + \eta_{\text{iqr}} \odot \zeta^{(m, s)}$ scaled by source within-file feature IQR (reflecting local vibration non-stationarity within an 8-revolution window).

### 4.2 Exact Hierarchical Factorization & Nonlinear Covariance Propagation
Recall `E2b` defines the deterministic fusion map $\Phi_{\text{E2b}}(p_W, p_P, q_{\text{wb}}) \in \Delta^4$:
$$g_1 = p_P(1) + p_P(2) + p_P(4), \qquad g_2 = p_P(0) + p_P(3) = 1 - g_1, \qquad g_{14} = p_P(1) + p_P(4)$$
$$p_{\text{E2b}}(c) = \begin{cases}
g_2 \cdot \dfrac{p_W(c)}{p_W(0) + p_W(3)}, & c \in \{0, 3\} \\[6pt]
g_{14} \cdot (1 - q_{\text{wb}}), & c = 1 \\[4pt]
p_P(2), & c = 2 \\[4pt]
g_{14} \cdot q_{\text{wb}}, & c = 4
\end{cases}$$
**Crucial Statistical Dependence**: Although $p_W$ (from `x_w`) and $(p_P, q_{\text{wb}})$ (from `x_p`) use distinct models, $g_2$ and $p_P(2)$ and $g_{14}$ all share the **same** $\theta_P$ and $x_p$, and $g_{14}$ and $q_{\text{wb}}$ share the **same** input $x_p$! Assuming independence between $g_{14}$ and $q_{\text{wb}}$ is false: by Goodman's exact variance identity for products of dependent random variables $A = g_{14}, B = q_{\text{wb}}$:
$$\text{Var}(AB) = \mathbb{E}[A]^2 \text{Var}(B) + \mathbb{E}[B]^2 \text{Var}(A) + 2\mathbb{E}[A]\mathbb{E}[B]\text{Cov}(A, B) + \text{Var}(A)\text{Var}(B) + \text{Cov}(A, B)^2 - \dots$$
and similarly for $p_{\text{E2b}}(0) = g_2 \cdot r_W$ where $r_W = \frac{p_W(0)}{p_W(0) + p_W(3)}$:
$$\text{Var}(g_2 \cdot r_W) \approx \mathbb{E}[g_2]^2 \text{Var}(r_W) + \mathbb{E}[r_W]^2 \text{Var}(g_2) + \text{Var}(g_2)\text{Var}(r_W)$$
Therefore, **we do NOT approximate products by assuming independence**. Instead, we propagate uncertainty via **Joint Hierarchical Monte Carlo Sampling**:
For $m = 1, \dots, M$ ($M=30$):
1. Sample $\omega_W^{(m)} \sim q_\phi(\omega)$ (and $S$ aleatoric logit noises) $\to p_W^{(m)}(x_w)$.
2. Sample $\theta_P^{(m)} \sim \mathcal{N}(\hat{\theta}_P, H_P^{-1})$ and $\theta_{\text{wb}}^{(m)} \sim \mathcal{N}(\hat{\theta}_{\text{wb}}, H_{\text{wb}}^{-1})$ (with $S$ shared IQR input perturbations $u_p^{(m,s)}$) $\to (p_P^{(m)}, q_{\text{wb}}^{(m)})$.
3. Evaluate the exact partition-consistent posterior:
   $$p_{\text{E2b}}^{(m)} = \Phi_{\text{E2b}}\!\big(p_W^{(m)}, p_P^{(m)}, q_{\text{wb}}^{(m)}\big) \in \Delta^4$$
4. Apply post-fusion `calib` temperature scaling $T_{\text{post}}$ (`calib` only):
   $$p_{\text{cal}}^{(m)} = \text{softmax}\!\left(\frac{\log(p_{\text{E2b}}^{(m)} + \epsilon)}{T_{\text{post}}}\right)$$
Because each sample $m$ preserves exact simplex conservation ($\sum_c p_{\text{cal}}^{(m)}(c) = 1$) and shared input/parameter coupling, the resulting ensemble $\{p_{\text{cal}}^{(m)}\}_{m=1}^M$ yields **exact propagated hierarchical uncertainty**:
$$\bar{p}_{\text{hier}} = \frac{1}{M}\sum_{m=1}^M p_{\text{cal}}^{(m)}, \qquad U_{\text{epi, hier}} = H(\bar{p}_{\text{hier}}) - \frac{1}{M}\sum_{m=1}^M H(p_{\text{cal}}^{(m)}), \qquad U_{\text{alea, hier}} = \frac{1}{M}\sum_{m=1}^M H(p_{\text{cal}}^{(m)}) - \text{MI}_{\text{aleatoric}}$$
(Specifically, running nested $(m, s)$ through $\Phi_{\text{E2b}}$ separates $U_{\text{epi, hier}}$ from $U_{\text{alea, hier}}$ cleanly, and the interaction variance $\Delta_{\text{inter}} = \text{Var}(p_{\text{E2b}}^{(m)}) - \text{Var}_{\text{indep}}$ explicitly quantifies uncertainty induced by branch coupling!)

### 4.3 Record-Level Uncertainty Propagation (300 Correlated Windows)
Let a recording $r$ consist of windows $\{x_i\}_{i=1}^{300}$. Because adjacent windows overlap by 50% and share the same physical machine, averaging window uncertainties assumes independence and underestimates epistemic variance. Instead, for each joint MC draw $m \in \{1, \dots, M\}$, we aggregate across windows *first* using Scheme B weights $w_i = \max(1 - H(\bar{p}_{\text{hier}}^{(i)})/\ln 5, 10^{-6})$:
$$P_r^{(m)} = \frac{\sum_{i=1}^{300} w_i\, p_{\text{cal}}^{(i, m)}}{\sum_{i=1}^{300} w_i} \in \Delta^4, \qquad \bar{P}_r = \frac{1}{M}\sum_{m=1}^M P_r^{(m)}$$
Then record-level epistemic uncertainty is $U_{\text{epi}, r} = H(\bar{P}_r) - \frac{1}{M}\sum_m H(P_r^{(m)})$, which remains strictly non-zero even when 300 windows are aggregated!

---

## 5. Uncertainty-Guided Refinement & Optimization Objectives

### 5.1 Bounded Hierarchical Log-Odds Residual Refinement
Let $\ell_{\text{base}}(x) = \log(\bar{p}_{\text{hier}}(x) + \epsilon) \in \mathbb{R}^5$, and form the 7-D normalized uncertainty vector:
$$u(x) = \big[\tilde{U}_{\text{epi}, W},\; \tilde{U}_{\text{alea}, W},\; \tilde{U}_{\text{epi}, P},\; \tilde{U}_{\text{alea}, P},\; \tilde{\sigma}_{\text{wb}},\; D_{\text{JS}}(\bar{p}_W, \bar{p}_P),\; H(\bar{p}_{\text{hier}})/\ln 5\big] \in [0, 1]^7$$
Parameterize three interpretable residual log-odds axes $\delta(x) = [\delta_{\text{group}}, \delta_{\text{nt}}, \delta_{\text{bw}}]^\top = g_\psi(u(x), \ell_W, \ell_P) \in \mathbb{R}^3$ (last linear layer zero-initialized), mapped to $\mathbb{R}^5$ via fixed zero-sum basis $A_{\text{axes}} \in \mathbb{R}^{3 \times 5}$:
$$A_{\text{axes}}^\top \delta = \Big[-\tfrac{1}{2}\delta_{\text{group}} + \tfrac{1}{2}\delta_{\text{nt}},\;\; \tfrac{1}{2}\delta_{\text{group}} - \tfrac{1}{2}\delta_{\text{bw}},\;\; \tfrac{1}{2}\delta_{\text{group}},\;\; -\tfrac{1}{2}\delta_{\text{group}} - \tfrac{1}{2}\delta_{\text{nt}},\;\; \tfrac{1}{2}\delta_{\text{group}} + \tfrac{1}{2}\delta_{\text{bw}}\Big]^\top$$
Gated by a monotonic uncertainty gate $\gamma(u) = \gamma_{\max}\,\sigma(\text{softplus}(w_\gamma)^\top u + b_\gamma) \in [0, \gamma_{\max}]$ ($\gamma_{\max} = 0.5$):
$$\tilde{\ell}(x) = \ell_{\text{base}}(x) + \gamma(u(x)) \cdot (A_{\text{axes}}^\top \delta(x)), \qquad p_{\text{ref}}(x) = \text{softmax}(\tilde{\ell}(x))$$
- **Boundary & Safety Guarantees**:
  1. At initialization ($\delta \equiv 0$), $p_{\text{ref}}(x) \equiv \bar{p}_{\text{hier}}(x)$ identically.
  2. When both branches agree and are confident ($u \approx 0$), $\gamma(u)$ is small and predictions preserve `E2b`.
  3. Because $\mathbf{1}^\top (A_{\text{axes}}^\top \delta) = \frac{1}{2}\delta_{\text{group}}$ shifts only $G_1$ vs $G_2$ without coupling `healthy` to `broken`, `healthy -> broken` leakage remains blocked.
  4. **Harmful-Correction Guard**: If on source 4-speed OOF $p_{\text{ref}}$ degrades NLL or `broken_harm` vs unrefined $\bar{p}_{\text{hier}}$, refinement is disabled ($\gamma_{\max} = 0$) and uncertainty is used solely in calibration and 3-way Agent routing.

### 5.2 Complete Training Objectives & Gradient Propagation
1. **Stage 1 (`MC_CAResNet` + `ScaleHead_W`) on `train` (20 files, 4-speed OOF + full)**:
   $$\mathcal{L}_W(\theta_W, \theta_{\text{scale}}) = -\frac{1}{N_{\text{tr}}} \sum_{i=1}^{N_{\text{tr}}} \log\!\left(\frac{1}{S}\sum_{s=1}^S \text{softmax}\big(\mu_W^{(m)}(x_i) + \sigma_W^{(m)}(x_i)\odot \epsilon^{(s)}\big)_{y_i}\right) + \lambda_W \|\theta_W\|_2^2$$
   Gradients flow into `stage3 + fc + ScaleHead` (in `025-A1` partial fine-tune; or full `MC_CAResNet + ScaleHead` in `025-A2`) with active MC Dropout masks.
2. **Stage 2 (`P` & `WB` + Laplace Hessians)** on `train`: Convex L2-penalized logistic regression ($C=0.1$) + closed-form Hessian inversion $H^{-1}$. Zero neural gradients.
3. **Stage 3 (`UncertaintyRefiner`) on `source_oof` (4-speed CV)**:
   $$\mathcal{L}_{\text{ref}}(\psi, w_\gamma, b_\gamma) = -\frac{1}{N_{\text{tr}}}\sum_{i=1}^{N_{\text{tr}}}\log p_{\text{ref}}(y_i \mid x_i) + \lambda_\delta \|\delta(x_i)\|_2^2 + \lambda_\gamma \|\psi\|_2^2$$
   All upstream backbones (`W`, `P`, `WB`) are **100% frozen**; gradients update only $\psi, w_\gamma, b_\gamma$.
4. **Stage 4 (`T_post` & 3-Way Thresholds)** on `calib` (`5` files, `1,500` windows): Scalar $T_{\text{post}}$ minimizes NLL on $\log(p_{\text{ref}} + \epsilon)/T_{\text{post}}$; thresholds $(\tau_{\text{conf}}, \tau_{\text{epi}}, \tau_{\text{alea}})$ fit exclusively on the 5 `calib` records.

### 5.3 Theoretical Limitations
1. **Laplace Approximation for `P` & `WB`**: Assumes log-posterior of logistic weights is locally quadratic; valid here because $N_{\text{tr}} = 6,000 \gg d = 60$ and L2 regularization ensures strong convexity.
2. **Source OOF Ceiling for Learned Refinement**: Because `E2b` already achieves `97.57%` on `source_oof`, only ~146 source windows are misclassified; the refiner must be tightly regularized ($\gamma_{\max} \le 0.5$) and audited against unrefined MC-propagated `E2b`.
3. **Single-Label Aleatoric Identifiability**: Without repeated human labels per window, `ScaleHead` captures input-conditional logit spread driven by feature overlap rather than true labeler disagreement.

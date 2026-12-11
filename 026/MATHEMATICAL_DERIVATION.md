# Branch 026 Mathematical Derivation (Revised)

> **Status**: Complete mathematical specification for Branch 026 (**Condition-Level Physics Alignment, Load-Invariant Spectral Energy Ratios, Hierarchical Conditional Calibration, and Shift-Aware Record Decision Policy**), revised to resolve all mathematical, statistical, and validation issues identified during pre-implementation review.
> **Scope & Independence**: Operates exclusively on `024/E2b_factorized_wb` as a frozen starting point without modifying `024/`, without using MC Dropout / probabilistic Scale Heads / residual log-probability refinement (Branch `025`), and without training specialized hierarchical heads `W_head_2`, `P_coarse`, or `P_tooth3` (Branch `027`).

---

## 1. Input Variables, Parameter Spaces, and Notation

Let each 48 kHz dual-channel vibration window of length $L = 4096$ (stride $2048$, $300$ windows per recording file, $40$ files = $12{,}000$ windows total) from file $r \in \{1,\dots,40\}$ with shaft frequency $f_{\text{shaft}, r} \in \{20, 25, 30, 35\}\text{ Hz}$ be denoted $x_i \in \mathbb{R}^{2 \times 4096}$, with ground-truth label:
$$y_i \in \mathcal{Y} = \{0:\text{healthy},\; 1:\text{broken},\; 2:\text{missing\_tooth},\; 3:\text{root\_crack},\; 4:\text{wear}\}.$$

Define the canonical fault-group partition of $\mathcal{Y}$:
- **Tooth-related faults**: $G_1 = \{1, 2, 4\}$ (`broken`, `missing_tooth`, `wear`), with the broken-vs-wear sub-pair $G_{14} = \{1, 4\}$.
- **Healthy and root crack**: $G_2 = \{0, 3\}$ (`healthy`, `root_crack`).

### 1.1 Waveform Branch $W$ (Frozen)
- Raw window $x_i \in \mathbb{R}^{2 \times 4096}$ passes through the frozen 1D CAResNet backbone (from Experiment `015`) producing intermediate feature map $F_W(x_i) \in \mathbb{R}^{192 \times 64}$, flattened feature vector $\text{vec}(F_W(x_i)) \in \mathbb{R}^{12288}$, logits $z_W(x_i) \in \mathbb{R}^5$, and pre-fusion waveform probabilities:
  $$p_W(x_i) = \text{softmax}(z_W(x_i)) \in \Delta^4.$$

### 1.2 Physics Branch $P$ (Frozen Extractor + Condition-Aligned Features)
From `012/physical.py` (`BANDS = ((400, 1300), (1300, 3700), (3700, 6300))`, `FAULT_ORDER = 3.125`, `CARRIER_ORDER = 0.21875`, `HARMONICS = (1,2,3,4)`, `REVOLUTIONS = 8`, `POINTS_PER_REV = 256`, `SAMPLE_RATE = 48000`), we extract raw 60-dim physics features $u_{\text{raw}}(x_i) \in \mathbb{R}_{\ge 0}^{60}$ (ordered as `PCOLS` in `021/train.py`: for each channel $c \in \{0,1\}$, $3$ broadband statistics `[rms, crest, kurtosis]`, $3$ band envelope RMS values `band{b}_envelope_rms` for $b \in \{1,2,3\}$, $12$ fault harmonics `band{b}_fault_h{1..4}`, and $12$ carrier sidebands `band{b}_side_h{1..4}`).

Log-compressed features are:
$$u_p(x_i) = \log(1 + u_{\text{raw}}(x_i)) \in \mathbb{R}^{60}.$$

Condition 1 training statistics of $u_p$ (over $N_1 = 6000$ windows, 20 files) are:
$$\mu_1 = \frac{1}{N_1}\sum_{i \in \mathcal{D}_{\text{train}}} u_p(x_i) \in \mathbb{R}^{60}, \qquad \Sigma_1 = \text{Cov}_{\text{LW}}\big(\{u_p(x_i)\}_{i \in \mathcal{D}_{\text{train}}}\big) \in \mathbb{S}_{++}^{60},$$
where $\text{Cov}_{\text{LW}}$ denotes the Ledoit-Wolf shrinkage covariance estimator. Condition 2 unlabeled `calib` (20 Hz, 5 files, $N_{\text{cal}} = 1500$ windows; effective independent sample count $n_{\text{eff}} \approx 5$) yields $(\hat{\mu}_2, \hat{\Sigma}_2)$.

The frozen source physics classifier $P$ (`StandardScaler` + multinomial `LogisticRegression(C=0.1, class_weight="balanced")`) maps any aligned physics vector $\tilde{u}_p(x_i) \in \mathbb{R}^{60}$ via:
$$z_P(\tilde{u}_p) = W_P \left( \frac{\tilde{u}_p - \mu_1}{\sigma_1} \right) + b_P \in \mathbb{R}^5, \qquad p_P(x_i) = \text{softmax}(z_P(\tilde{u}_p(x_i))) \in \Delta^4.$$

### 1.3 Frozen `024/E2b` Hierarchical Factorization Reference
From `024/routing_factorized.py`, given base branch probabilities $p_W \in \Delta^4$ and $p_P \in \Delta^4$ and optional `broken`-vs-`wear` conditional estimate $q_{\text{wear}} = P(Y=4 \mid Y \in \{1,4\}, x) \in (0,1)$:
$$\begin{aligned}
g_1 &= p_P(1) + p_P(2) + p_P(4), & g_2 &= 1 - g_1 = p_P(0) + p_P(3), \\
r_W(0) &= \frac{p_W(0)}{p_W(0) + p_W(3) + \epsilon}, & r_W(3) &= 1 - r_W(0), \\
r_P(2) &= \frac{p_P(2)}{g_1 + \epsilon}, & g_{14} &= g_1 \big(1 - r_P(2)\big) = p_P(1) + p_P(4),
\end{aligned}$$
yielding pre-calibration factorized probabilities:
$$\begin{aligned}
p_{\text{E2b}}(0) &= g_2\, r_W(0), & p_{\text{E2b}}(3) &= g_2\, r_W(3), & p_{\text{E2b}}(2) &= p_P(2), \\
p_{\text{E2b}}(1) &= g_{14}\, (1 - q_{\text{wear}}), & p_{\text{E2b}}(4) &= g_{14}\, q_{\text{wear}},
\end{aligned}$$
followed by frozen post-fusion scalar temperature scaling $T_{\text{post}}^{\text{ref}} = 2.1530$ ($\tau_{\text{ref}} = 1 / T_{\text{post}}^{\text{ref}} \approx 0.46447$). Notice $\sum_{c=0}^4 p_{\text{E2b}}(c) = g_2 + p_P(2) + g_{14} = g_2 + g_1 = 1$ identically whenever denominators are positive.

---

## 2. Load-Invariant Spectral Energy Ratios (Gain & RMS vs. Energy Clarification)

### 2.1 Explicit Distinction Between RMS Amplitude Ratio and Spectral Energy Ratio
In `012/physical.py`, `band{b}_envelope_rms` for channel $c \in \{0,1\}$ and band $b \in \{1,2,3\}$, denoted $\text{RMS}_{c,b}(x) \ge 0$, is the **root-mean-square amplitude** of the analytic envelope in frequency band $b$. By Parseval's theorem, the band energy over a fixed window duration $T_w$ is proportional to $\text{RMS}_{c,b}^2$, **not** $\text{RMS}_{c,b}$.

Accordingly, we distinguish:
- **Amplitude ratio**: $r^{\text{amp}}_{c,b}(x) = \dfrac{\text{RMS}_{c,b}(x)}{\sum_{k=1}^3 \text{RMS}_{c,k}(x) + \epsilon_{\text{amp}}}$.
- **Fractional spectral energy ratio** (used in Branch 026):
  $$r^{\text{eng}}_{c,b}(x) = \frac{\text{RMS}_{c,b}(x)^2}{\sum_{k=1}^3 \text{RMS}_{c,k}(x)^2 + \epsilon_e}, \qquad b \in \{1,2,3\},\; c \in \{0,1\},\; \epsilon_e = 10^{-12}.$$

Likewise, for each harmonic order $h \in \{1,2,3,4\}$, the energy-normalized fault harmonic and carrier sideband fractions are:
$$f^{\text{eng}}_{c,b,h}(x) = \frac{\text{Fault}_{c,b,h}(x)^2}{\text{RMS}_{c,b}(x)^2 + \epsilon_e}, \qquad s^{\text{eng}}_{c,b,h}(x) = \frac{\text{Side}_{c,b,h}(x)^2}{\text{RMS}_{c,b}(x)^2 + \epsilon_e},$$
plus log-energy ratios relative to channel broadband RMS, $\log\frac{\text{RMS}_{c,b}^2 + \epsilon_e}{\text{RMS}_c^2 + \epsilon_e}$ ($6$ features) and cross-channel band energy balance $\log\frac{\text{RMS}_{0,b}^2 + \epsilon_e}{\text{RMS}_{1,b}^2 + \epsilon_e}$ ($3$ features). Together with $6$ band energy ratios and $24 + 24$ normalized harmonic/sideband ratios (Wait: let's fix exact compact dimension $d_{\text{wb}} = 30$: $6$ band energy ratios $r^{\text{eng}}_{c,b}$ + $6$ broadband log-energy ratios + $12$ channel-averaged/band-resolved fault harmonic energy fractions + $6$ crest/kurtosis scale-free shape stats, or exact concatenation $v_{\text{wb}}(x) \in \mathbb{R}^{30}$ — explicitly dimensionless!). Notice that $v_{\text{wb}}(x)$ is built strictly as an augmentation/replacement feature vector for the `{broken, wear}` refiner `LoadInvariantWB`, preserving `024`'s `2`-class scope.

### 2.2 Asymptotic vs. Exact Gain-Invariance Proof
Suppose a change in operating load/transmission path introduces a multiplicative linear channel scaling $x \mapsto \kappa x$ with $\kappa > 0$. Since `band{b}_envelope_rms`, `Fault`, `Side`, and `rms` are positive homogeneous of degree $1$ in amplitude ($\text{RMS}_{c,b}(\kappa x) = \kappa\,\text{RMS}_{c,b}(x)$), we have:
$$r^{\text{eng}}_{c,b}(\kappa x) = \frac{\kappa^2 \text{RMS}_{c,b}(x)^2}{\kappa^2 \sum_{k=1}^3 \text{RMS}_{c,k}(x)^2 + \epsilon_e} = \frac{\text{RMS}_{c,b}(x)^2}{\sum_{k=1}^3 \text{RMS}_{c,k}(x)^2 + \epsilon_e / \kappa^2}.$$
Expanding for $E_{\text{tot}}(x) := \sum_{k=1}^3 \text{RMS}_{c,k}(x)^2 > 0$:
$$\left| r^{\text{eng}}_{c,b}(\kappa x) - \frac{\text{RMS}_{c,b}(x)^2}{E_{\text{tot}}(x)} \right| = \frac{\text{RMS}_{c,b}(x)^2}{E_{\text{tot}}(x)} \cdot \frac{\epsilon_e / \kappa^2}{E_{\text{tot}}(x) + \epsilon_e / \kappa^2} \le \frac{\epsilon_e}{\kappa^2 E_{\text{tot}}(x)}.$$
- **Exact gain invariance** holds **only** when $\epsilon_e = 0$ on strictly non-zero signals ($E_{\text{tot}}(x) > 0$).
- **With $\epsilon_e = 10^{-12} > 0$** (required for numerical safety on silent signals), $r^{\text{eng}}_{c,b}(\kappa x)$ satisfies **asymptotic gain invariance** as $\kappa^2 E_{\text{tot}}(x) \gg \epsilon_e$, with approximation error bounded by $O\big(\epsilon_e / (\kappa^2 E_{\text{tot}}(x))\big)$. Notice also that global amplitude scaling ($\kappa x$) cancels **only** shared scalar gain; **frequency-dependent transfer-function shifts** across operating loads alter the *relative* band ratios $r^{\text{eng}}_{c,b}$ between bands $b=1,2,3$, which motivates condition-level alignment in Section 3.

---

## 3. Reassessment of CORAL & Condition-Level Feature Alignment

### 3.1 Class-Conditional Shift Decomposition
Empirical inspection of Condition 1 (`20–35 Hz`) $\to$ Condition 2 (`20–35 Hz`) in 60-dim $u_p$ shows highly heterogeneous per-class shift vectors $\Delta\mu_c = \mu_{2,c} - \mu_{1,c}$:
- `healthy`: $\|\Delta\mu_0\|_2 = 6.867$, $\cos(\Delta\mu_0, \Delta\mu_{20\text{Hz}}) = 0.765$
- `wear`: $\|\Delta\mu_4\|_2 = 3.444$, $\cos(\Delta\mu_4, \Delta\mu_{20\text{Hz}}) = 0.531$
- `missing_tooth`: $\|\Delta\mu_2\|_2 = 2.659$, $\cos(\Delta\mu_2, \Delta\mu_{20\text{Hz}}) = 0.259$
- `root_crack`: $\|\Delta\mu_3\|_2 = 1.807$, $\cos(\Delta\mu_3, \Delta\mu_{20\text{Hz}}) = 0.307$
- `broken`: $\|\Delta\mu_1\|_2 = 1.748$, $\cos(\Delta\mu_1, \Delta\mu_{20\text{Hz}}) = 0.079$

Even at matched speed, $\mu_{2,c} = \mu_{1,c} + \Delta\mu_{\text{shared}} + \delta_c$ has a large class-specific residual $\delta_c \neq 0$, especially for `healthy` and `wear` vs. `broken`.

### 3.2 Why Full 60-Dim Covariance CORAL Is Not Justified as Primary
Consider the sample mean and covariance estimated from unlabeled `calib` ($N_{\text{cal}} = 1500$ overlapping windows across **only $M_{\text{cal}} = 5$ recording files**, one file per class):
1. **Effective sample size**: Consecutive 4096-sample windows overlap by $50\%$, and intra-file stationarity induces strong autocorrelation, so the effective independent sample count is $n_{\text{eff}} \approx M_{\text{cal}} = 5 \ll d = 60$. Between-class scatter has rank at most $5 - 1 = 4$ in $\mathbb{R}^{60}$.
2. **Shrinkage target vs. true distribution**: A full $60 \times 60$ linear CORAL operator $A_{\text{CORAL}} = \Sigma_1^{1/2} \hat{\Sigma}_2^{-1/2}$ (with $\Sigma_1 = \text{Cov}_{\text{LW}}$ and $\hat{\Sigma}_2 = \text{Cov}_{\text{LW}}$) aligns the **regularized shrinkage covariance estimates**, NOT the true population target distribution. With $n_{\text{eff}} \approx 5$ and $d = 60$, Ledoit-Wolf shrinks $\hat{\Sigma}_2$ heavily toward a scaled identity $\nu I_{60}$, injecting artificial isotropic curvature along unstimulated directions.
3. **Discriminative distortion**: Because $\Sigma_2 = \Sigma_{\text{within},2} + \Sigma_{\text{between},2}$ and $\delta_c \neq 0$, rotating/rescaling by $\Sigma_1^{1/2}\hat{\Sigma}_2^{-1/2}$ does **not** preserve the inter-class margin $w_P^\top (\tilde{u}_{p,a} - \tilde{u}_{p,b})$. Moment matching of first and second marginal moments across a mixture of 5 classes gives **no theoretical guarantee** of lower classification risk when class-conditional shifts differ.
4. **Prior sensitivity**: The sample target mean is $\hat{\mu}_2 = \sum_{c=0}^4 \hat{\pi}_{2,c} \hat{\mu}_{2,c}$. Under balanced commissioning (`calib` has $1$ file / $300$ windows per class, $\hat{\pi}_{2,c} = 1/5$), $\hat{\mu}_2 - \mu_1 = \frac{1}{5}\sum_{c=0}^4 \Delta\mu_c$ estimates the unweighted shared condition offset. If target proportions $\hat{\pi}_2$ are skewed, $\hat{\mu}_2$ biases toward the dominant class.

### 3.3 Mean-Only Alignment (Primary) vs. Damped Covariance CORAL (Ablation)
Consequently, Branch 026 adopts **Mean-Only Condition Alignment** as the primary physics alignment (`026-A2`):
$$\tilde{u}_p^{\text{mean}}(x_i) = u_p(x_i) - \alpha \left( \hat{\mu}_2 - \mu_1 \right), \qquad \alpha \in [0, 1],$$
where $\alpha$ is selected strictly on **source 4-speed Leave-One-Speed-Out (LOSO) cross-validation** (holding out speed $s$ as unlabeled pseudo-target to compute $\hat{\mu}_{\text{speed}=s}$, evaluated on all 4 held-out speeds without touching `test` or `test_ood`). Because $\tilde{u}_p^{\text{mean}}$ is a pure translation:
- It is an **exact Euclidean isometry** preserving all within-domain pairwise distances $\|\tilde{u}_p^{\text{mean}}(x_a) - \tilde{u}_p^{\text{mean}}(x_b)\|_2 = \|u_p(x_a) - u_p(x_b)\|_2$, intra-class covariances, and relative orientations of discriminative hyperplanes.
- It estimates only $60$ location parameters (with low estimator variance even at $n_{\text{eff}} = 5$ if intra-file noise is bounded) rather than $60 \times 61 / 2 = 1830$ covariance entries.

Damped covariance CORAL (`026-A3`) is retained **strictly as an empirical ablation**:
$$\tilde{u}_p^{\text{CORAL}}(x_i) = \hat{\mu}_1^{\text{eff}} + \big((1 - \eta) I_{60} + \eta\,\Sigma_1^{1/2}\hat{\Sigma}_2^{-1/2}\big)\big(u_p(x_i) - \hat{\mu}_2^{\text{eff}}\big),$$
where $\hat{\mu}_2^{\text{eff}} = (1-\alpha)\mu_1 + \alpha\hat{\mu}_2$ and $\eta \in [0, 1]$, reducing identically to Mean-Only Alignment at $\eta = 0$ and to frozen `024` at $(\alpha, \eta) = (0, 0)$.

### 3.4 Condition-Aligned Shift Distance
On Condition 1 whitening coordinates $\Sigma_1^{-1/2}$, define the aligned Mahalanobis shift score:
$$\tilde{d}_{\text{align}}(x_i) = \sqrt{\big(\tilde{u}_p(x_i) - \mu_1\big)^\top \Sigma_1^{-1} \big(\tilde{u}_p(x_i) - \mu_1\big)} \ge 0.$$
When $\tilde{u}_p$ removes only the Condition 1 $\to$ Condition 2 commissioning offset ($\alpha \in (0,1]$), normal Condition 2 shifted recordings (`20/25/30/35 Hz`) exhibit reduced $\tilde{d}_{\text{align}}$ relative to unaligned $d_{\text{shift}}$ in `024`, whereas truly anomalous or extreme unmodeled regimes preserve large $\tilde{d}_{\text{align}}$.

---

## 4. Calibration: Hierarchical Conditional Calibration (Primary) vs. Convex Quadratic Reg-BCTS (Control)

### 4.1 Correction of Non-Convexity in $(\log \tau)^2$
In the previous draft, the inverse-temperature penalty was $g(\tau) = \frac{\lambda_\tau}{2} (\log \tau)^2$ for $\tau > 0$. Differentiating twice:
$$g'(\tau) = \lambda_\tau \frac{\log \tau}{\tau}, \qquad g''(\tau) = \lambda_\tau \frac{1 - \log \tau}{\tau^2}.$$
Because $1 - \log\tau < 0$ for all $\tau > e \approx 2.7183$, $g(\tau)$ is **strictly concave for $\tau > e$** and therefore **not globally convex** on $\tau \in (0, \infty)$. The prior claim of global strict convexity and uniqueness from $(\log\tau)^2$ was mathematically false.

### 4.2 Corrected Globally Strictly Convex Quadratic Reg-BCTS
Let the frozen `024/E2b` reference inverse temperature be:
$$\tau_{\text{ref}} = \frac{1}{T_{\text{post}}^{\text{ref}}} = \frac{1}{2.1530} \approx 0.46447.$$
Define the feasible domain as the compact convex set:
$$\mathcal{C} = \Big\{ (\tau, b) \in \mathbb{R} \times \mathbb{R}^5 \;\Big|\; \tau_{\min} \le \tau \le \tau_{\max},\; \mathbf{1}^\top b = 0 \Big\}, \qquad [\tau_{\min}, \tau_{\max}] = [0.1, 4.0].$$
Given frozen base log-probabilities $\ell_i = \log(p_{\text{base}}(x_i) + \epsilon) \in \mathbb{R}^5$, define the Quadratic Reg-BCTS objective on `calib`:
$$\mathcal{L}_{\text{BCTS}}(\tau, b) = -\frac{1}{N_{\text{cal}}}\sum_{i=1}^{N_{\text{cal}}} \log \frac{\exp(\tau \ell_{i, y_i} + b_{y_i})}{\sum_{c=0}^4 \exp(\tau \ell_{i, c} + b_c)} + \frac{\lambda_\tau}{2}(\tau - \tau_{\text{ref}})^2 + \frac{\lambda_b}{2}\|b\|_2^2,$$
with $\lambda_\tau > 0, \lambda_b > 0$.

**Theorem (Global Strict Convexity and Unique Optimum on $\mathcal{C}$)**:
1. The negative log-likelihood term $L_{\text{CE}}(\tau, b)$ is a composition of convex log-sum-exp plus linear functions of $(\tau, b)$, hence convex in $(\tau, b)$ everywhere on $\mathbb{R} \times \mathbb{R}^5$ (its Hessian satisfies $\nabla^2 L_{\text{CE}} = \frac{1}{N_{\text{cal}}}\sum_i X_i^\top (\text{diag}(q_i) - q_i q_i^\top) X_i \succeq 0$).
2. The sum-zero constraint $\mathbf{1}^\top b = 0$ removes softmax shift invariance ($b \mapsto b + c\mathbf{1}$ leaves probabilities unchanged and is otherwise null-space flat if unconstrained). On the linear subspace $\mathcal{H} = \{(\tau, b) : \mathbf{1}^\top b = 0\}$, the Hessian of the regularizer is $\nabla^2 \mathcal{R} = \text{diag}(\lambda_\tau, \lambda_b, \dots, \lambda_b) \succ 0$ identically everywhere.
3. Consequently, $\nabla^2 \mathcal{L}_{\text{BCTS}}(\tau, b) \succeq \min(\lambda_\tau, \lambda_b) I \succ 0$ on $\mathcal{C}$, making $\mathcal{L}_{\text{BCTS}}$ **globally strongly convex** on the non-empty compact convex set $\mathcal{C}$ with a **unique global minimizer** $(\tau^*, b^*) \in \mathcal{C}$.
4. Notice also that if $\lambda_b \to \infty$ (forcing $b^* = 0$) and $\tau_{\text{ref}}$ is replaced by $\lambda_\tau \to 0$, it reduces to `fit_post_temperature` in `024/routing_factorized.py`; if $\lambda_\tau \to \infty$ and $\lambda_b \to \infty$, $(\tau^*, b^*) \to (\tau_{\text{ref}}, 0)$, reproducing `024/E2b` identically.

### 4.3 Selection of Hierarchical Conditional Calibration (`026-B1`, Primary) Over Global 5-Class Calibration (`026-B2`, Control)
Although Quadratic Reg-BCTS is globally strictly convex, adding unconstrained per-class biases $b \in \mathbb{R}^5$ after 5-class fusion breaks E2b's probability partition invariance: shifting $b_4$ upward simultaneously steals mass from **both** $G_1$ (`broken`) and $G_2$ (`healthy`, `root_crack`). Because Condition 1 $\to$ Condition 2 mainly shifts the `broken`-vs-`wear` boundary inside $G_{14} = \{1, 4\}$ (`wear -> broken = 220` on `calib`), while $g_1$ vs. $g_2$ and `healthy` vs. `root_crack` are already well-separated on source/calib (`94–99%`), **Hierarchical Conditional Calibration (`026-B1`)** is strictly superior in structural fidelity and parameter parsimony.

Specifically, restrict calibration on `calib` to the conditional log-odds $\ell_{\text{wb}}(x_i) = \log\frac{q_{\text{wear}}(x_i) + \epsilon}{1 - q_{\text{wear}}(x_i) + \epsilon} \in \mathbb{R}$ over `calib` samples with $y_i \in G_{14} = \{1, 4\}$ (binary target $z_i = \mathbb{I}[y_i = 4]$):
$$\tilde{q}_{\text{wear}}(x_i) = \sigma\big(\tau_{\text{wb}}\,\ell_{\text{wb}}(x_i) + b_{\text{wb}}\big), \qquad \tau_{\text{wb}} \in [0.1, 4.0],\; b_{\text{wb}} \in \mathbb{R},$$
minimizing the strongly convex regularized binary cross-entropy:
$$\mathcal{L}_{\text{wb}}(\tau_{\text{wb}}, b_{\text{wb}}) = -\frac{1}{|\mathcal{I}_{14}|}\sum_{i \in \mathcal{I}_{14}}\Big[z_i\log \tilde{q}_{\text{wear},i} + (1 - z_i)\log(1 - \tilde{q}_{\text{wear},i})\Big] + \frac{\lambda_{\tau,\text{wb}}}{2}(\tau_{\text{wb}} - 1)^2 + \frac{\lambda_{b,\text{wb}}}{2}b_{\text{wb}}^2.$$
Since the Hessian of binary logistic loss is positive semidefinite and the quadratic penalty has constant Hessian $\text{diag}(\lambda_{\tau,\text{wb}}, \lambda_{b,\text{wb}}) \succ 0$, $\mathcal{L}_{\text{wb}}$ is **globally strongly convex** with a **unique solution** $(\tau_{\text{wb}}^*, b_{\text{wb}}^*)$.

Plugging $\tilde{q}_{\text{wear}}$ back into the hierarchical factorization gives:
$$\begin{aligned}
p_{\text{hier}}(0) &= g_2\, r_W(0), \qquad p_{\text{hier}}(3) = g_2\, r_W(3), \qquad p_{\text{hier}}(2) = p_P(2), \\
p_{\text{hier}}(1) &= g_{14}\,\big(1 - \tilde{q}_{\text{wear}}\big), \qquad p_{\text{hier}}(4) = g_{14}\,\tilde{q}_{\text{wear}}.
\end{aligned}$$
**Exact Partition Preservation**: For every $x_i$:
$$p_{\text{hier}}(1) + p_{\text{hier}}(4) = g_{14}\big((1 - \tilde{q}_{\text{wear}}) + \tilde{q}_{\text{wear}}\big) = g_{14} = p_{\text{E2b}}(1) + p_{\text{E2b}}(4),$$
and $p_{\text{hier}}(0) + p_{\text{hier}}(3) = g_2 = p_{\text{E2b}}(0) + p_{\text{E2b}}(3)$. All group masses are **identically preserved**, only $2$ parameters $(\tau_{\text{wb}}, b_{\text{wb}})$ are learned on $\mathcal{I}_{14}$, and a single scalar post-fusion temperature $T_{\text{post}} = 1/\tau_{\text{post}}$ (`1` parameter) is subsequently fitted on all `calib` (`024`'s `fit_post_temperature`, optionally weakly regularized toward $\tau_{\text{ref}}$), for **3 calibration parameters total** (never stacked with 5-class biases `026-B2`).

| Property | `026-B1`: Hierarchical Conditional (`wb` + $T_{\text{post}}$) — **Primary** | `026-B2`: Global 5-Class Quadratic Reg-BCTS — **Control** |
|---|---|---|
| Trainable parameters on `calib` | **3**: $(\tau_{\text{wb}}, b_{\text{wb}}, T_{\text{post}})$ | **6** (effective **5**): $(\tau, b_0..b_4)$ with $\sum b_c = 0$ |
| Preserves $P(G_1)$ vs. $P(G_2)$ | **Yes (exact)** | No (biases shift cross-group mass) |
| Preserves $P(\{1,4\}) = g_{14}$ | **Yes (exact)** | No |
| Global strict convexity | **Yes** (binary + scalar T, $\lambda > 0$) | **Yes** (on $\{\tau \in [0.1, 4.0], \mathbf{1}^\top b = 0\}$) |
| Overfitting risk on $n_{\text{eff}} \approx 5$ files | Lower (addresses only `{1,4}` shift + 1 global $T$) | Higher (4 free bias DOFs across 5 single-file classes) |

---

## 5. Shift-Modulated Temperature $T_{\text{eff}}(x)$ and Exact Cost-Rule Analysis

### 5.1 Bounded Log-Probability Formulation and Uniform Limiting Behavior
To prevent raw unbounded logits $z(x)$ from growing linearly with $\tilde{d}_{\text{align}}(x)$, temperature modulation acts strictly on **clamped log-probabilities**:
$$\ell(x_i) = \log\big(p_{\text{hier}}(x_i) + \epsilon\big) \in [\log\epsilon, 0]^5, \qquad \|\ell(x_i)\|_\infty \le |\log\epsilon| = 12\log 10 \approx 27.63.$$
Define the base temperature $T_{\text{post}} > 0$ and shift-modulated effective temperature:
$$T_{\text{eff}}(x_i) = T_{\text{post}} \left( 1 + \beta \cdot \max\big(0,\, \tilde{d}_{\text{align}}(x_i) - d_0\big) \right), \qquad \beta \ge 0,\; d_0 \ge 0,$$
where $d_0$ is the source `train` 95th-percentile threshold of Mahalanobis distance. The output distribution is:
$$p_{\text{cal}}(x_i) = \text{softmax}\left( \frac{\ell(x_i)}{T_{\text{eff}}(x_i)} \right) \in \Delta^4.$$

**Exact Limiting Condition for Uniform Convergence**:
$$\lim_{\tilde{d}_{\text{align}} \to \infty} p_{\text{cal},c}(x_i) = \frac{1}{5} \quad \forall c \in \{0,\dots,4\}$$
holds **if and only if** $\beta > 0$ **and** $\dfrac{\max_c \ell_c(x_i) - \min_c \ell_c(x_i)}{T_{\text{eff}}(x_i)} \to 0$. Because $\ell(x_i) \in [\log\epsilon, 0]^5$ is uniformly bounded ($\max_c \ell_c - \min_c \ell_c \le |\log\epsilon|$), $\beta > 0 \implies T_{\text{eff}}(x_i) \to \infty$ guarantees uniform convergence to $(1/5,\dots,1/5)$. Had linear logits $z_P(x_i) = O(\tilde{d}_{\text{align}})$ been used without clamping, $\|z_P\| / T_{\text{eff}}$ would converge to a non-zero finite directional limit rather than $(1/5,\dots,1/5)$.

### 5.2 Negative Trade-Off Analysis: Why Higher $T_{\text{eff}}$ Can Hurt `healthy` Acceptance
Let $p(T) = \text{softmax}(\ell / T)$ for a window whose argmax is $c^*$. By standard properties of the softmax exponential family, as $T$ increases strictly (assuming non-uniform $\ell$):
1. Predictive entropy $H(p(T))$ increases **strictly monotonically**, while maximum probability $\max_c p_c(T)$ decreases **strictly monotonically** (shifting mass away from $c^*$ toward all non-argmax classes $c \neq c^*$).
2. **Crucial negative side effect on `healthy` ($c^* = 0$)**: From `024/decision_024.py`, column $0$ of `COST` is `COST[:, 0] = [0, 10, 8, 8, 12]`. Therefore, the expected operational cost of accepting `healthy` under predicted distribution $p(T)$ is:
   $$E_{\text{accept}}(0;\, p(T)) = \sum_{y=0}^4 \text{COST}[y, 0]\, p_y(T) = 10 p_1(T) + 8 p_2(T) + 8 p_3(T) + 12 p_4(T) \ge 8\big(1 - p_0(T)\big).$$
   Increasing $T$ for a shifted **correctly classified** `healthy` window lowers $p_0(T)$, directly **increasing** $E_{\text{accept}}(0)$ (by at least $8|\Delta p_0|$) and lowering confidence $c_r = \max_c P_r(c)$. When $E_{\text{accept}} > C_{\text{review}} = 1.5$ or $c_r < \tau_{\text{conf}}$, correctly classified shifted `healthy` records are unnecessarily rejected, **reducing automatic acceptance coverage**!
3. **Confidence attenuation vs. classification improvement**: Because temperature scaling is order-preserving on log-probabilities ($\arg\max_c \ell_c/T = \arg\max_c \ell_c$ for all $T > 0$), **dynamic temperature $T_{\text{eff}}$ never changes window-level argmax predictions** and cannot fix misclassifications; it only scales predictive sharpness. If a misclassified window has small $\tilde{d}_{\text{align}}$ or a correctly classified shifted `healthy` window has large $\tilde{d}_{\text{align}}$, dynamic $T_{\text{eff}}$ degrades utility rather than improving it. Therefore, $\beta = 0$ is tested as an explicit primary control against $\beta > 0$ (`026-C1`), and **the shift gate $\bar{d}_r > \tau_{\text{shift}}$** is separated from probability calibration via strict priority rules.

### 5.3 Exact Verification of `COST` Under Uniform Distribution and Decision Priority
Using the exact matrix from `024/decision_024.py`:
$$\text{COST} = \begin{pmatrix}
0 & 2 & 2 & 2 & 2 \\
10 & 0 & 3 & 3 & 5 \\
8 & 3 & 0 & 3 & 4 \\
8 & 3 & 3 & 0 & 4 \\
12 & 5 & 6 & 5 & 0
\end{pmatrix}, \qquad C_{\text{review}} = 1.5.$$
Under $p_{\text{unif}} = (0.2, 0.2, 0.2, 0.2, 0.2)$, the exact expected acceptance costs $E_{\text{unif}}(c) = \frac{1}{5}\sum_{y=0}^4 \text{COST}[y, c]$ for actions $c \in \{0,1,2,3,4\}$ are:
- $c=0$ (`healthy`): $(0 + 10 + 8 + 8 + 12)/5 = 38/5 = \mathbf{7.60}$
- $c=1$ (`broken`): $(2 + 0 + 3 + 3 + 5)/5 = 13/5 = \mathbf{2.60}$
- $c=2$ (`missing_tooth`): $(2 + 3 + 0 + 3 + 6)/5 = 14/5 = \mathbf{2.80}$
- $c=3$ (`root_crack`): $(2 + 3 + 3 + 0 + 5)/5 = 13/5 = \mathbf{2.60}$
- $c=4$ (`wear`): $(2 + 5 + 4 + 4 + 0)/5 = 15/5 = \mathbf{3.00}$

Thus $\min_{c} E_{\text{unif}}(c) = \mathbf{2.60} > C_{\text{review}} = 1.50$, so an unmasked uniform distribution fails the cost gate $E_{\text{accept}} \le 1.50$. **However**, a heuristic `maxp` or `legacy` rule without an explicit top-priority shift guard could still override cost checks if priority ordering is ambiguous. Hence, Branch 026 establishes a **strict ordered 4-step decision priority**:
1. **Priority 1 — Severe OOD Guard (`human_review`, preempts all)**: If record-level shift $\bar{d}_r > \tau_{\text{shift}}$ (calibrated on `calib` shift quantile), immediately route to `human_review`.
2. **Priority 2 — Cost & Confidence Acceptance (`accept`)**: Else if $E_{\text{accept}}(\hat{y}_r; P_r) \le C_{\text{review}} = 1.5$ **and** confidence $c_r = P_r(\hat{y}_r) \ge \tau_{\text{conf}}$ **and** $\hat{y}_r \neq \text{wear}$ (optional wear guard checked via `policy_cost_conf` vs. `policy_maxp_rule`), route to `accept`.
3. **Priority 3 — Operational 16-Revolution Physics Reassessment (`physics_reassess`)**: Else if the top-2 predicted classes of $P_r$ are $\{1, 4\}$ (`broken` and `wear`), execute the 16-rev re-extraction pipeline (Section 6.2). If post-reassessment margin $|P_r^{(16)}(1) - P_r^{(16)}(4)| \ge \delta_{\text{reassess}} = 0.15$ and $E_{\text{accept}}^{(16)} \le C_{\text{review}}$, update decision to `accept_after_reassess`; otherwise escalate to `human_review`.
4. **Priority 4 — Default Fallback (`human_review`)**: Otherwise route to `human_review`.

---

## 6. Statistical Proxies vs. Uncertainty, Record Aggregation, and 16-Rev Reassessment

### 6.1 Epistemic/Aleatoric Clarification
Branch 026 does **not** perform variational/Bayesian inference over weights or heteroscedastic label noise. Therefore:
- Predictive entropy $H(p_{\text{cal}})$, confidence margin $1 - \max_c p_{\text{cal}, c}$, branch Jensen-Shannon divergence $D_{\text{JS}}(p_W, p_P)$, and aligned Mahalanobis score $\tilde{d}_{\text{align}}(x)$ are explicitly classified as **statistical uncertainty proxies and out-of-distribution shift indicators**, **not** a rigorous decomposition of epistemic vs. aleatoric uncertainty.

### 6.2 Record Aggregation: Scheme A vs. Scheme B Comparison
Given $N_r = 300$ windows $\{x_i\}_{i \in r}$ in recording $r$:
- **Frozen `024` Scheme B (Entropy-Weighted)**:
  $$w_i^{\text{B}} = \max\Big(0,\; 1 - \frac{H(p_{\text{cal}}(x_i))}{\log 5}\Big) + 10^{-3}, \qquad P_r^{\text{B}}(c) = \frac{\sum_{i \in r} w_i^{\text{B}}\, p_{\text{cal}, c}(x_i)}{\sum_{i \in r} w_i^{\text{B}}}.$$
- **Scheme A (Unweighted Uniform Record Mean)**:
  $$w_i^{\text{A}} = 1, \qquad P_r^{\text{A}}(c) = \frac{1}{N_r}\sum_{i \in r} p_{\text{cal}, c}(x_i).$$

**Identified Risk of Scheme B**: (i) If a model makes systematic **high-confidence errors** (low entropy $H$ on the wrong class), `Scheme B` assigns *higher* weight to erroneous windows than uncertain correct windows; (ii) when $\beta > 0$ (`026-C1`), $w_i^{\text{B}}$ becomes nonlinearly coupled to $\tilde{d}_{\text{align}}(x_i)$ via $T_{\text{eff}}(x_i)$. Consequently, Branch 026 always evaluates **both Scheme A and Scheme B** under identical classifiers and selects the aggregation rule strictly on source 4-speed OOF calibration/risk metrics.

### 6.3 Operational Definition of 16-Revolution Physics Reassessment
Every `024` recording file $r$ has raw duration $\approx 12.8\text{ s}$ ($\ge 256$ revolutions at $20\text{ Hz}$). Adjacent overlapping windows `[start_j, start_j + 4096]` in recording $r$ are non-overlapping across $2$-window steps ($8192$ samples $\approx 0.171\text{ s}$, yielding $3.4\text{–}6.0$ revolutions per $8192$-sample pair, or $\approx 25\text{–}40$ k samples for $16$ contiguous revolutions). At sampling rate $48\text{ kHz}$, $16$ shaft revolutions at $20\text{–}35\text{ Hz}$ correspond to $N_{16} = \lfloor 16 \cdot f_s / f_{\text{shaft},r} \rfloor \in [21{,}942,\; 38{,}400]$ contiguous samples (`5` to `10` consecutive stride-$2048$ windows stitched once per file without overlap).
- Calling `012/physical.py` with `REVOLUTIONS = 16` and `POINTS_PER_REV = 256` (`4096` uniform angle samples) halves the discrete order-domain bin spacing from $\Delta o_8 = 1/8 = 0.125\text{ X}$ to $\Delta o_{16} = 1/16 = \mathbf{0.0625\text{ X}}$, directly separating the carrier sidebands at $k \cdot 3.125\text{ X} \pm 0.21875\text{ X}$ from the primary meshing harmonics with $2\times$ sidelobe suppression.
- Passing the 16-rev spectral energy ratio vector $v_{\text{wb}}^{(16)}(r)$ through `LoadInvariantWB` + hierarchical `026-B1` recalibration yields $P_r^{(16)} \in \Delta^4$ in a single pass per flagged record (no ground-truth labels used).

---

## 7. Exact Reduction to Frozen `024/E2b` and Guarantees vs. Empirical Hypotheses

### 7.1 Exact Reduction Identity (`026` $\to$ `024/E2b`)
Setting the module switches $(\alpha, \eta, \text{use\_inv\_wb}, \tau_{\text{wb}}, b_{\text{wb}}, \beta, \tau_{\text{post}}, \text{reassess}) = (0, 0, \text{False}, 1, 0, 0, \tau_{\text{ref}}, \text{False})$ gives:
1. $\tilde{u}_p = u_p$, so $p_P$ matches frozen `024` $P$ identically;
2. `WB` uses original 60-dim $u_p$, so $q_{\text{wear}}$ matches `024/E2b` identically;
3. $\tilde{q}_{\text{wear}} = \sigma(1 \cdot \ell_{\text{wb}} + 0) = q_{\text{wear}}$, so $p_{\text{hier}} = p_{\text{E2b}}$ identically;
4. $\beta = 0, T_{\text{eff}} = 1/\tau_{\text{ref}} = 2.1530$, so $p_{\text{cal}}$ matches frozen `024/E2b` to floating-point precision ($< 10^{-12}$);
5. Priority 1 threshold $\tau_{\text{shift}} = \infty$ and `reassess=False` recover `024` record decisions identically.

### 7.2 Summary: Mathematical Guarantees vs. Empirical Hypotheses

| Statement | Classification | Condition / Scope |
|---|---|---|
| Mean-only shift $\tilde{u}_p^{\text{mean}}$ preserves Euclidean distances and intra-class covariances of $u_p$ | **Mathematical Guarantee** | Exact translation isometry in $\mathbb{R}^{60}$ |
| $r^{\text{eng}}_{c,b}(\kappa x) = r^{\text{eng}}_{c,b}(x) + O(\epsilon_e / (\kappa^2 E_{\text{tot}}))$ | **Mathematical Guarantee** | Multiplicative amplitude gain $\kappa > 0$, $\epsilon_e > 0$ |
| $\mathcal{L}_{\text{BCTS}}(\tau, b)$ with $\frac{\lambda_\tau}{2}(\tau - \tau_{\text{ref}})^2 + \frac{\lambda_b}{2}\|b\|_2^2$ on $[0.1,4.0] \times \{\mathbf{1}^\top b=0\}$ has a unique global minimum | **Mathematical Guarantee** | $\lambda_\tau > 0, \lambda_b > 0$ |
| `026-B1` preserves $p_{\text{hier}}(1)+p_{\text{hier}}(4) = g_{14}$ and $p_{\text{hier}}(0)+p_{\text{hier}}(3) = g_2$ identically | **Mathematical Guarantee** | Exact conditional factorization |
| $\lim_{\tilde{d}_{\text{align}}\to\infty} p_{\text{cal}} = (1/5,\dots,1/5)$ on clamped $\ell(x) \in [\log\epsilon, 0]^5$ | **Mathematical Guarantee** | Requires $\beta > 0$ and bounded $\|\ell\|_\infty$ |
| $\min_c E_{\text{unif}}(c) = 2.60 > C_{\text{review}} = 1.50$ under `024` `COST` | **Mathematical Guarantee** | Exact arithmetic check on `024` `COST` |
| Mean-only alignment ($\alpha > 0$) improves `calib`/`test`/`test_ood` accuracy over `024/E2b` despite $\delta_c \neq 0$ | **Empirical Hypothesis** | Must be tested on source 4-speed OOF first |
| Fractional spectral energy ratios $v_{\text{wb}}$ improve Condition 2 `{broken, wear}` recall without false wear alarms | **Empirical Hypothesis** | Depends on whether cross-band shape carries wear info under load shift |
| `026-B1` reduces ECE/NLL and `wear -> broken` confusion more reliably than `026-B2` | **Empirical Hypothesis** | Evaluated on source OOF + `calib`, verified on frozen `test` |
| 16-rev reassessment resolves `{broken, wear}` ambiguity and reduces operational cost vs. `policy_maxp_rule` | **Empirical Hypothesis** | Operationalized in `026-C`; `test_ood` treated as exploratory |

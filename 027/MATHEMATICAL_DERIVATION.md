# Branch 027 Mathematical Derivation: Physics-Guided Hierarchical Specialized Classification

> **Scope**: Complete probabilistic formulation, cross-modal conditional assumptions, coarse-error propagation analysis, specialized head & multi-task objectives, and additive NLL decomposition theorem for Branch `027`.

---

## 1. Hierarchical Probability Model & Partition Consistency

### 1.1 Label Space Partition & Exact Law of Total Probability
Let the 5-class fault label be $Y \in \mathcal{Y} = \{0, 1, 2, 3, 4\}$ (`0: healthy`, `1: broken`, `2: missing_tooth`, `3: root_crack`, `4: wear`), partitioned into two disjoint groups:
$$G_1 = \{1, 2, 4\} \text{ (tooth-surface faults)}, \qquad G_2 = \{0, 3\} \text{ (healthy \& root crack)}, \qquad G_1 \cap G_2 = \emptyset,\; G_1 \cup G_2 = \mathcal{Y}$$
Define the binary group indicator $Z = \mathbb{I}[Y \in G_1] \in \{0, 1\}$. Given paired multimodal observations $(x_w, x_p)$ where $x_w \in \mathbb{R}^{1 \times 4096}$ (time-domain vibration window) and $x_p \in \mathbb{R}^{60}$ (8-revolution envelope-order log-physics vector), the **exact** law of total probability gives:
$$P(Y = c \mid x_w, x_p) = \begin{cases}
P(Z = 1 \mid x_w, x_p) \cdot P(Y = c \mid Z = 1, x_w, x_p), & c \in G_1 \\[4pt]
P(Z = 0 \mid x_w, x_p) \cdot P(Y = c \mid Z = 0, x_w, x_p), & c \in G_2
\end{cases}$$

### 1.2 Structured Cross-Modal Approximation (`027` Factorization)
Because $x_w$ and $x_p$ capture different physical scales (short `85.3 ms` high-frequency transients vs `8-revolution` envelope-order periodicity), Branch `027` replaces the joint conditionals with **modality-specialized conditional sufficiency assumptions**:
1. **Coarse-Group Sufficiency of Physics**: $P(Z = 1 \mid x_w, x_p) \approx g_1(x_p) := P_{\text{coarse}}(Z = 1 \mid x_p)$, with $g_2(x_p) = 1 - g_1(x_p)$.
2. **Within-$G_1$ Sufficiency of Physics**: $P(Y = c \mid Z = 1, x_w, x_p) \approx q_{\text{tooth}}(c \mid x_p)$ for $c \in \{1, 2, 4\}$.
3. **Within-$G_2$ Sufficiency of Waveform**: $P(Y = c \mid Z = 0, x_w, x_p) \approx q_{W2}(c \mid x_w)$ for $c \in \{0, 3\}$.

This yields the **Soft Hierarchical Posterior**:
$$p_{\text{soft}}(c \mid x_w, x_p) = \begin{cases}
g_1(x_p)\, q_{\text{tooth}}(c \mid x_p), & c \in \{1, 2, 4\} \\[4pt]
g_2(x_p)\, q_{W2}(c \mid x_w), & c \in \{0, 3\}
\end{cases}$$
and the **Hard Hierarchical Routing** control:
$$p_{\text{hard}}(c \mid x_w, x_p) = \begin{cases}
\mathbb{I}[g_1(x_p) \ge 0.5]\, q_{\text{tooth}}(c \mid x_p), & c \in \{1, 2, 4\} \\[4pt]
\mathbb{I}[g_1(x_p) < 0.5]\, q_{W2}(c \mid x_w), & c \in \{0, 3\}
\end{cases}$$

### 1.3 Formal Verification of Probabilistic Properties
- **Non-negativity**: $g_1, g_2 \in (0, 1)$, $q_{\text{tooth}}(c) \in (0, 1)$, $q_{W2}(c) \in (0, 1)$ $\implies p_{\text{soft}}(c) > 0$ and $p_{\text{hard}}(c) \ge 0$ for all $c \in \mathcal{Y}$.
- **Normalization**:
  $$\sum_{c=0}^4 p_{\text{soft}}(c \mid x_w, x_p) = g_1(x_p)\underbrace{\sum_{c \in G_1} q_{\text{tooth}}(c \mid x_p)}_{=1} + g_2(x_p)\underbrace{\sum_{c \in G_2} q_{W2}(c \mid x_w)}_{=1} = g_1(x_p) + (1 - g_1(x_p)) = 1$$
- **Conditional & Partition Consistency**: Summing over $G_1$ yields $\sum_{c \in G_1} p_{\text{soft}}(c) = g_1(x_p)$ exactly, and conditioning on $Z=1$ recovers $\frac{p_{\text{soft}}(c)}{\sum_{k \in G_1} p_{\text{soft}}(k)} = q_{\text{tooth}}(c \mid x_p)$ identically.
- **Exact vs Structured Approximation**: Because $(x_w, x_p)$ are deterministic transforms of the same raw recording, $x_w$ and $x_p$ are **not** conditionally independent given $Y$; hence `027` is a **structured modality-partitioned approximation**, NOT an exact factorization assuming $x_w \perp x_p \mid Y$.
- **Normalization $\neq$ Calibration**: Even though $\sum_c p_{\text{soft}}(c) = 1$ holds algebraically, $g_1$ (`20` files), $q_{\text{tooth}}$ (`12` files), and $q_{W2}$ (`8` files) are trained on different subsets with different regularizations and experience Condition 2 shift. Therefore, **post-fusion Temperature Scaling $T_{\text{post}}$ on `calib` (`p_cal = softmax(log(p_soft + eps) / T_post)`) is strictly required** for probability calibration.

---

## 2. Physics Coarse Classification (`P_coarse`) & Error Propagation

### 2.1 Binary Objective and Natural (`3:2`) vs Balanced (`1:1`) Priors
In the balanced 5-class source dataset (`4` files/class), Group 1 has $12$ files (`3,600` windows, prior $\pi_1 = 0.60$) and Group 2 has $8$ files (`2,400` windows, prior $\pi_2 = 0.40$). Training `P_coarse` (`w_c \in \mathbb{R}^{60}, b_c \in \mathbb{R}`) minimizes:
$$\mathcal{L}_{\text{coarse}}(w_c, b_c) = -\frac{1}{N_{\text{src}}}\sum_{i=1}^{N_{\text{src}}} \alpha_{Z_i}\Big[Z_i \log g_1(x_{p,i}) + (1 - Z_i)\log(1 - g_1(x_{p,i}))\Big] + \frac{1}{2C}\|(w_c, b_c)\|_2^2$$
- With **natural priors** ($\alpha_0 = \alpha_1 = 1$), $g_1(x_p)$ directly estimates the true posterior $P(Z=1 \mid x_p)$ under uniform 5-class prevalence.
- With **balanced priors** ($\alpha_1 = \frac{1}{2\pi_1}, \alpha_0 = \frac{1}{2\pi_0}$), Bayes' rule shifts the log-odds by:
  $$\log\frac{g_1^{\text{bal}}(x_p)}{1 - g_1^{\text{bal}}(x_p)} = \log\frac{g_1^{\text{nat}}(x_p)}{1 - g_1^{\text{nat}}(x_p)} - \log\frac{\pi_1}{\pi_0} = \log\frac{g_1^{\text{nat}}(x_p)}{1 - g_1^{\text{nat}}(x_p)} - \log(1.5)$$
  shifting mass by $\approx -0.4055$ nats toward Group 2. In `027-D`, we test both on source 4-speed OOF NLL/Brier to verify whether natural `3:2` priors yield better-calibrated $g_1, g_2$ for soft fusion.

### 2.2 Theoretical Comparison: Hard Routing vs Soft Hierarchical Fusion
Consider a window whose true label is $y \in G_1$ (e.g., `wear`), but `P_coarse` misclassifies the group ($g_1(x_p) < 0.5$):
- **Under Hard Routing ($p_{\text{hard}}$)**: $p_{\text{hard}}(c) = 0$ for **all** $c \in G_1$. The sample is routed exclusively to `W_head_2`, which was trained only on `{healthy, root_crack}` (an OOD input for `W_head_2`!) and predicts `healthy` or `root_crack` with **zero probability of recovery** (`100%` error and severe safety penalty `COST[wear, healthy] = 12`).
- **Under Soft Hierarchical Fusion ($p_{\text{soft}}$)**: Suppose `P_coarse` is mildly wrong ($g_1 = 0.42, g_2 = 0.58$), while `P_tooth3` is confident ($q_{\text{tooth}}(\text{wear}) = 0.90$) and `W_head_2` is ambiguous on the OOD fault ($q_{W2}(\text{healthy}) = 0.55, q_{W2}(\text{root\_crack}) = 0.45$). Then:
  $$p_{\text{soft}}(\text{wear}) = 0.42 \times 0.90 = 0.378 > \max(0.58 \times 0.55,\; 0.58 \times 0.45) = 0.319$$
  **Soft fusion recovers the correct prediction** whenever $\max_{c \in G_1} g_1 q_{\text{tooth}}(c) > \max_{k \in G_2} (1-g_1) q_{W2}(k)$, i.e.:
  $$g_1 > \frac{\max_{k \in G_2} q_{W2}(k)}{\max_{c \in G_1} q_{\text{tooth}}(c) + \max_{k \in G_2} q_{W2}(k)}$$
  However, if `P_coarse` is confidently wrong ($g_1 \to 0$), soft fusion also fails — proving why `P_coarse` group entropy $H(g_1, g_2)/\ln 2$ and `d_phys` remain essential in the Agent review layer.

---

## 3. Specialized Waveform Binary Head (`W_head_2`) & Multi-Task Loss

Given `CAResNet` feature map $F(x_w) = [h_1, \dots, h_{64}] \in \mathbb{R}^{192 \times 64}$, let $y_{\text{bin}} = \mathbb{I}[y = 3] \in \{0:\text{healthy}, 1:\text{root\_crack}\}$ on Group 2 windows ($y \in G_2$).

### 3.1 Four Temporal Aggregation Formulations for `W_head_2`
1. **Regularized Flatten**: $v = \text{LayerNorm}(\text{vec}(F)) \in \mathbb{R}^{12288}$, $z_{W2} = W_{\text{flat}}\,\text{Dropout}_{0.5}(v) + b$ (`49,154` params). Preserves exact temporal position.
2. **Attentive Temporal Pooling (`AttnPool`, Primary Localized Alternative)**:
   $$e_t = v_a^\top \tanh(W_a h_t + b_a), \qquad \alpha_t = \frac{\exp(e_t)}{\sum_{\tau=1}^{64} \exp(e_\tau)}, \qquad \bar{h}_{\text{attn}} = \sum_{t=1}^{64} \alpha_t h_t \in \mathbb{R}^{192}$$
   where $W_a \in \mathbb{R}^{32 \times 192}, v_a \in \mathbb{R}^{32}$, followed by `LayerNorm(192) -> Dropout(0.3) -> Linear(192, 2)` (`6,594` params). **Shift-invariant** yet able to attend selectively to transient root-crack bursts (`64`-frame resolution).
3. **Concatenated `GAP + GMP`**: $\bar{h}_{\text{gm}} = \big[\frac{1}{64}\sum_t h_t;\; \max_t h_t\big] \in \mathbb{R}^{384} \to \text{LayerNorm} \to \text{Dropout}_{0.3} \to \text{Linear}(384, 2)$ (`1,538` params).
4. **Plain `GAP` Control**: $\bar{h}_{\text{gap}} = \frac{1}{64}\sum_t h_t \in \mathbb{R}^{192} \to \text{LayerNorm} \to \text{Dropout}_{0.3} \to \text{Linear}(192, 2)$ (`770` params).

### 3.2 Training Objectives (Strategies A, B, and C)
- **Strategies A (`027-A`) & B (`027-B`)** — Trained strictly on ground-truth Group 2 samples ($N_{G_2} = 2,400$ windows across 8 source files):
  $$\mathcal{L}_{W2}(\theta_{\text{sub}}) = -\frac{1}{N_{G_2}}\sum_{i: y_i \in G_2} \log \text{softmax}\!\big(z_{W2}(x_{w,i})\big)_{y_{\text{bin}, i}} + \frac{\lambda_{\text{wd}}}{2}\|\theta_{\text{sub}}\|_2^2$$
  In `027-A`, $\theta_{\text{sub}} = \theta_{\text{head2}}$ (`stem..stage3` frozen). In `027-B`, $\theta_{\text{sub}} = (\theta_{\text{stage3\_last}}, \theta_{\text{head2}})$ or $(\theta_{\text{stage3}}, \theta_{\text{head2}})$ with differential learning rates (`1e-5` vs `1e-4`).
- **Strategy C (`027-C` Multi-Task Learning)** — Trained on **all 20 source files** ($N_{\text{src}} = 6,000$ windows) using ground-truth labels:
  $$\mathcal{L}_{\text{MTL}}(\theta_{\text{stage3}}, \theta_{5}, \theta_{\text{head2}}) = \frac{1}{N_{\text{src}}}\sum_{i=1}^{N_{\text{src}}} \mathcal{L}_{\text{CE}, 5}(z_5(x_{w,i}), y_i) + \lambda_{\text{mtl}} \frac{\sum_{i=1}^{N_{\text{src}}} \mathbb{I}[y_i \in G_2]\,\mathcal{L}_{\text{CE}, 2}\!\big(z_{W2}(x_{w,i}), y_{\text{bin}, i}\big)}{\max\!\big(\sum_{i=1}^{N_{\text{src}}}\mathbb{I}[y_i \in G_2], 1\big)}$$
  - **Gradient Interaction**: For any shared `stage3` parameter $\theta_s$:
    $$\nabla_{\theta_s}\mathcal{L}_{\text{MTL}} = \nabla_{\theta_s}\mathcal{L}_{\text{CE},5} + \lambda_{\text{mtl}}\,\mathbb{I}[y \in G_2]\,\nabla_{\theta_s}\mathcal{L}_{\text{CE},2}$$
    On $G_1$ windows (`broken`, `missing_tooth`, `wear`), `fc_5` anchors `stage3` to preserve all 5 fault representations across 20 files (preventing 8-file collapse); on $G_2$ windows, the auxiliary binary gradient sharpens `healthy` vs `root_crack` discrimination. Whether `fc_5` helps (regularization) or competes (`gradient conflict`) is directly tested by `027-C` vs `027-B` on 4-speed OOF; $\lambda_{\text{mtl}} \in \{0.5, 1.0, 2.0\}$ is selected strictly on source 4-speed OOF Group-2 NLL/Macro-F1.

---

## 4. Specialized Physics Three-Class Classifier (`P_tooth3`)

For $y \in G_1 = \{1:\text{broken},\; 2:\text{missing\_tooth},\; 4:\text{wear}\}$ ($N_{G_1} = 3,600$ source windows across 12 files), `P_tooth3` minimizes balanced 3-class logistic loss:
$$\mathcal{L}_{\text{tooth3}}(\theta_{T3}) = -\frac{1}{N_{G_1}}\sum_{i: y_i \in G_1} w_{y_i}\log \text{softmax}(\theta_{T3}^\top \tilde{x}_{p,i} + b_{T3})_{y_i} + \frac{1}{2C}\|\theta_{T3}\|_2^2$$
To test *why* `wear` underperforms (`47.3%` test / `60.7%` OOD), `027-D` also tests a **2-stage hierarchical physics formulation** (`027-D2`): since `missing_tooth` already achieves `100%` recall (`0` errors in `test`/`test_ood`) via massive `3.125X` harmonic amplitude, split $G_1$ into $q_{\text{miss}} = P(\text{missing\_tooth} \mid G_1)$ vs $\{1, 4\}$, and delegate `{broken, wear}` exclusively to a binary `wear vs broken` hyperplane $q_{\text{wb}}$ (paralleling `024/E2b` cleanly inside the specialized physics branch!).

---

## 5. Training Decomposition Theorem & Theoretical Limitations

### 5.1 Exact Additive Decomposition of Hierarchical NLL
Because $G_1$ and $G_2$ are disjoint, for any training sample $(x_{w,i}, x_{p,i}, y_i)$:
$$-\log p_{\text{soft}}(y_i \mid x_{w,i}, x_{p,i}) = \underbrace{-\log g_{Z_i}(x_{p,i})}_{\text{Coarse Group NLL}} \;+\; \underbrace{\mathbb{I}[y_i \in G_1]\big(-\log q_{\text{tooth}}(y_i \mid x_{p,i})\big)}_{\text{Group 1 Specialized NLL}} \;+\; \underbrace{\mathbb{I}[y_i \in G_2]\big(-\log q_{W2}(y_i \mid x_{w,i})\big)}_{\text{Group 2 Specialized NLL}}$$
**Fundamental Consequence**:
1. Minimizing the exact 5-class hierarchical NLL over independent parameters $(\theta_{\text{coarse}}, \theta_{\text{tooth3}}, \theta_{W2})$ is **mathematically equivalent** to minimizing each of the three specialized losses independently!
2. **When Joint End-to-End Fine-Tuning Differs**: Only if gradients from $-\log p_{\text{soft}}$ were allowed to flow through $g_1$ and $q_{\text{tooth}}$ jointly with shared features would a mismatch arise (e.g., joint training could down-weight $g_1$ on hard `wear` samples or make `W_head_2` absorb physics mistakes). Therefore, **independent / sequential specialized training followed by post-fusion `calib` temperature scaling $T_{\text{post}}$** is cleaner, prevents gradient competition, and preserves full interpretability.

### 5.2 Degenerate Solutions & Theoretical Limitations
1. **8-File Effective Sample Size in Group 2 (`027-A/B`)**: With only `4` `healthy` and `4` `root_crack` source files, high-capacity `Flatten` or unfrozen `stage3` can memorize file-level noise (yielding `100%` window acc on seen files while failing at unseen Condition 2 speeds). File-level 4-speed OOF CV and bootstrap CIs are mandatory.
2. **Coarse-Error Blind Spot**: Independently trained `W_head_2` has no calibrated rejection option for misrouted $G_1$ inputs; only Soft fusion + post-fusion `calib` $T_{\text{post}}$ + Agent `H(g1, g2)` / `d_phys` monitoring prevent catastrophic silent failures.
3. **Unaddressed Load Shift in Physics `wear` Features**: Specializing `P_tooth3` improves boundary focus on $\{1, 2, 4\}$ without changing the underlying 60-dim feature shift between Condition 1 and Condition 2 (which is independently investigated in Branch `026`).

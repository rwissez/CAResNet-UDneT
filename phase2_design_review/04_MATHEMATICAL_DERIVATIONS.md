# 04. Mathematical Derivations

This document rigorously derives: (1) the exact hierarchical 5-class probability structure, (2) global vs. node-wise calibration & mass conservation, (3) Candidate 1 (`Hier-SOIP`) speed/band invariance transforms, and (4) training-to-inference objective consistency.

---

## 1. Hierarchical Probability Factorization & Partition Conservation

Let fault classes be indexed $\mathcal{Y} = \{0:\text{Healthy},\, 1:\text{Broken},\, 2:\text{Missing},\, 3:\text{Root Crack},\, 4:\text{Wear}\}$, partitioned into two mutually exclusive physical macro-groups:
$$
G_1 = \{1, 2, 4\} \quad (\text{tooth-loss / surface faults}), \qquad G_2 = \{0, 3\} \quad (\text{intact profile / root-crack}).
$$

Define four binary Bernoulli sub-models over disjoint tree edges $\mathcal{E} = \{\text{coarse}, \text{miss}, \text{wb}, \text{g2}\}$:
1. **Coarse Edge** (Physics `All60` $\phi_{\text{all}} \in \mathbb{R}^{60}$): $g_1(x) = \sigma\!\big(z_{\text{coarse}}(\phi_{\text{all}})\big) \in (0, 1)$, modeling $P(Y \in G_1 \mid x)$. By exact complement, $P(Y \in G_2 \mid x) = 1 - g_1(x)$.
2. **Missing Edge** (Physics `SOIP-Order48` $\phi_{\text{ord}} \in \mathbb{R}^{D_{\text{ord}}}$): $q_m(x) = \sigma\!\big(z_{\text{miss}}(\phi_{\text{ord}})\big) \in (0, 1)$, modeling $P(Y = 2 \mid Y \in G_1, x)$.
3. **Wear-vs-Broken Edge** (Physics `SOIP-Order48` $\phi_{\text{ord}}$): $q_w(x) = \sigma\!\big(z_{\text{wb}}(\phi_{\text{ord}})\big) \in (0, 1)$, modeling $P(Y = 4 \mid Y \in \{1, 4\}, x)$.
4. **Waveform Group-2 Edge** (`CAResNet` `GAP+GMP` $\psi_W \in \mathbb{R}^{384}$): $q_{2}(x) = \text{softmax}\!\big(\mathbf{z}_{\text{g2}}(\psi_W)\big)_1 = \sigma\!\big(z_{\text{g2},1} - z_{\text{g2},0}\big)$, modeling $P(Y = 3 \mid Y \in G_2, x)$, with $1 - q_2(x) = P(Y = 0 \mid Y \in G_2, x)$.

By the chain rule of conditional probability:
$$
\begin{aligned}
q_{\text{tooth}}(x) &= \Big[\underbrace{(1 - q_m(x))(1 - q_w(x))}_{\text{Broken } (1)},\;\; \underbrace{q_m(x)}_{\text{Missing } (2)},\;\; \underbrace{(1 - q_m(x)) q_w(x)}_{\text{Wear } (4)}\Big], \\
P(Y = c \mid x) &=
\begin{cases}
g_1(x)\, q_{\text{tooth},c}(x), & c \in G_1 = \{1, 2, 4\}, \\
(1 - g_1(x))\, \big[\mathbf{1}_{c=0}(1 - q_2(x)) + \mathbf{1}_{c=3} q_2(x)\big], & c \in G_2 = \{0, 3\}.
\end{cases}
\end{aligned}
$$

**Conservation Proof:**  
- **Non-negativity:** Since $g_1, q_m, q_w, q_2 \in (0, 1)$, every $P(Y=c \mid x) > 0$.  
- **Group mass conservation:** $\sum_{c \in G_1} P(Y=c \mid x) = g_1(x) \big[(1-q_m)(1-q_w) + q_m + (1-q_m)q_w\big] = g_1(x) \big[(1-q_m) + q_m\big] = g_1(x)$, and $\sum_{c \in G_2} P(Y=c \mid x) = (1 - g_1(x))(1 - q_2 + q_2) = 1 - g_1(x)$.  
- **Total normalization:** $\sum_{c=0}^4 P(Y=c \mid x) = g_1(x) + (1 - g_1(x)) \equiv 1$ identically `[Supported by mathematical derivation]`.

---

## 2. Proof of Global Temperature Distortion vs. Node-Wise Calibration

### Why Global Post-Fusion Temperature Scaling Violates Coarse Mass Conservation
Suppose $T_{\text{post}} \neq 1$ is applied directly to $\log P(Y=c \mid x)$ (`run_phase1.py` L291–310):
$$
P^{(T)}(Y=c \mid x) = \frac{P(Y=c \mid x)^{1/T}}{\sum_{j=0}^4 P(Y=j \mid x)^{1/T}}.
$$
Then the post-temperature Group-1 probability is:
$$
g_1^{(T)}(x) = \frac{g_1^{1/T} S_1(T)}{g_1^{1/T} S_1(T) + (1-g_1)^{1/T} S_2(T)}, \qquad S_k(T) = \sum_{c \in G_k} P(Y=c \mid Y \in G_k, x)^{1/T}.
$$
Because $|G_1| = 3 \neq |G_2| = 2$, even for uniform conditionals ($S_1(T) = 3^{1 - 1/T} \neq 2^{1 - 1/T} = S_2(T)$), $S_1(T)/S_2(T) \neq 1$ whenever $T \neq 1$. Moreover, `S_1(T)` depends on intra-group sharpness: if `W_head_2` is sharp ($S_2 \approx 1$) while `Missing/WB` is split between Broken & Wear ($S_1 \approx 2^{1 - 1/T}$), $g_1^{(T)} \neq g_1$ even at $g_1 = 0.5$! Audited numerically at $T = 1.6819$ in [`partition_distortion_audit.json`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_design_review/audit_tables/partition_distortion_audit.json): **$\max |g_1^{(T)} - g_1| = 0.1459$ (uniform), $0.1184$ (sharp), and $0.1584$ (mixed)** `[Directly supported by existing experimental evidence]`, `[Supported by mathematical derivation]`.

### Exact Partition-Conserving Node-Wise Calibration (Candidate 1)
Instead of distorting 5-class probabilities post-fusion, calibrate **each conditional logit node independently on `calib`** before fusion:
$$
\tilde{g}_1(x) = \sigma\!\left(\frac{z_{\text{coarse}}(x)}{\tau_{\text{coarse}}}\right),\quad
\tilde{q}_m(x) = \sigma\!\left(\frac{z_{\text{miss}}(x)}{\tau_{\text{miss}}}\right),\quad
\tilde{q}_w(x) = \sigma\!\left(\frac{z_{\text{wb}}(x) + b_{\text{wb}}}{\tau_{\text{wb}}}\right),\quad
\tilde{q}_2(x) = \sigma\!\left(\frac{z_{\text{g2},1}(x) - z_{\text{g2},0}(x)}{\tau_{\text{g2}}}\right),
$$
where:
- $\tau_e \in [0.25, 10.0]$ is the convex 1D binary NLL minimizer fitted **strictly on ground-truth samples reaching edge $e$ in `calib`** (`calib` all 5 classes for `coarse`; $G_1$ for `miss`; $\{1,4\}$ for `wb`; $G_2$ for `g2`) `[Supported by mathematical derivation]`.
- Because $P(Y=c \mid x)$ is recomposed via Section 1 after node calibration, **$\sum_{c \in G_1} \tilde{P}(Y=c \mid x) \equiv \tilde{g}_1(x)$ to machine precision (`2.22e-16` verified in `partition_distortion_audit.json`)** `[Supported by mathematical derivation]`, `[Directly supported by existing experimental evidence]`.
- *(Optional bounded bias $b_{\text{wb}}$ hypothesis)*: A regularized scalar bias $b_{\text{wb}}$ inside $\tilde{q}_w$ (fit on `calib` `{1,4}` with penalty $\frac{\lambda_b}{2} b_{\text{wb}}^2$, $\lambda_b \ge 10$) models Condition-2 load offset without altering class-ordering AUC; **must be tested explicitly as an ablation (`E2b`) against $b_{\text{wb}} = 0$ (`E2a`) so we do not confuse threshold shifting on `calib` (`20 Hz`) with speed-shift invariance (`30/35 Hz`)** `[Plausible but not yet experimentally validated]`.

---

## 3. Speed-Deconfounded & Band-Normalized Order Invariance (`SOIP-Order48`)

From [`012/physical.py`](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/012/physical.py), each `Order48` feature in channel $c \in \{0,1\}$ and fixed Hz band $b \in \{1,2,3\}$ has raw value $r_{c,b,k} = A_{c,b,k} / \text{floor}_{c,b}$, where $k \in \{\text{fault}_{1..4}, \text{side}_{1..4}\}$ (8 features per `(c,b)` block). Under fixed-Hz bandpass transfer shifts across speed/load, every feature in block $(c,b)$ is multiplied by an unknown band-transfer gain $\alpha_{c,b}(\text{speed}, \text{load})$ plus fault-relative modulation `[Supported by mathematical derivation]`:

1. **Within-Band Log-Ratio Centering (`SOIP-BandNorm`):**  
   Let $u_{c,b,k} = \log(1 + r_{c,b,k})$. Subtracting the `(c,b)` block mean across the 8 orders yields:
   $$
   \tilde{u}^{\text{band}}_{c,b,k} = u_{c,b,k} - \frac{1}{8}\sum_{j=1}^8 u_{c,b,j}.
   $$
   In the high-SNR regime ($r_{c,b,j} \gg 1$), multiplicative band gain $\alpha_{c,b}$ adds $\log \alpha_{c,b}$ equally to all 8 entries in `(c,b)` and **cancels identically**, isolating the relative shape between `fault_h{1..4}` and `side_h{1..4}` inside that band `[Supported by mathematical derivation]`.
   *(Note: this reduces each 8-d block rank by 1 -> effective rank `42`, handled safely by L2 ridge regularization; we also retain/test concatenating raw $u$ vs purely centered $\tilde{u}^{\text{band}}$ in `E1`)* `[Plausible but not yet experimentally validated]`.

2. **Source-Only Speed-Residualized Orthogonal Projection (`SOIP-SpeedProj`):**  
   In `train` (Condition 1, $K=4$ nominal speeds $\{20, 25, 30, 35\text{ Hz}\}$), fit class-centered speed correlation exclusively on source training data (zero target leakage!):
   Let $\bar{x}_y \in \mathbb{R}^D$ be class-$y$ mean of standardized $\tilde{u}$ in `train`, and let residual $\delta_i = x_i - \bar{x}_{y_i}$ capture within-class variation across speeds (`20, 25, 30, 35 Hz`). Define the unit-norm speed-drift axis from the first principal right singular vector (or mean linear regression slope vs speed $s_i$) of **within-class differences across source speeds**:
   $$
   \mathbf{v}_{\text{spd}} = \frac{\sum_{y \in \{1,4\}} \operatorname{Cov}_{\text{src}}(x, s \mid Y=y)}{\left\|\sum_{y \in \{1,4\}} \operatorname{Cov}_{\text{src}}(x, s \mid Y=y)\right\|_2} \in \mathbb{R}^D, \qquad \Pi_{\perp} = I_D - \mathbf{v}_{\text{spd}}\mathbf{v}_{\text{spd}}^\top.
   $$
   **Theorem (Zero Target Leakage & Exact Speed-Slope Annihilation):**  
   - $\mathbf{v}_{\text{spd}}$ uses **only Condition-1 training labels and speeds** (`source_oof` inside each LOSO fold excludes the held-out speed? Wait — inside a 4-speed LOSO fold, `v_spd` is fit on the **3 training speeds** of that fold!).  
   - Any feature shift parallel to $\mathbf{v}_{\text{spd}}$ obeys $\mathbf{v}_{\text{spd}}^\top (\Pi_\perp x) \equiv 0$, removing the linear `-1.89` source speed-drift axis by construction `[Supported by mathematical derivation]`.
   - **Trade-off to verify in `E1`:** Because speed shifts on a fixed rig correlate with Band 2/3 crossing, $\Pi_\perp$ improves extrapolation *if* Condition-2 shift shares geometry with Condition-1 speed shift, and is hypothesis-tested strictly on `source_oof` (`3 -> 1` held-out speed) first `[Plausible but not yet experimentally validated]`.

---

## 4. Training-Inference Consistency & Gradient Flow

Every trainable component in Candidate 1 matches its exact inference forward pass:

| Module | Trainable Params | Supervision & Objective | Gradients Applied To | Inference Behavior |
|---|---|---|---|---|
| `CAResNet` Backbone | `140,458` | **Frozen** (`scale_ladder` checkpoint, `requires_grad=False`) | None | Strictly `.eval()` (`ChannelNorm` deterministic) |
| `GAPGMPHead` (`W_head_2`) | `1,538` | `train` $G_2$ windows only, binary CE (`Dropout(0.3)` during training) | `LayerNorm(384)` + `Linear(384,2)` | `LayerNorm` in `.eval()`, **only `Dropout(0.3)` active for $M=30$ passes** (`mc_gapgmp.py`) |
| `Coarse` LR (`All60`) | `61` | `train` all 5 classes ($Y \in G_1$), binary L2-LR ($C_{\text{coarse}}$) | `Coarse` weights & bias | Frozen MAP + `Cluster CR1/Hybrid` covariance draws + $\tau_{\text{coarse}}$ |
| `Missing` LR (`Order48`) | `49` | `train` $G_1$ windows ($Y=2$ vs $\{1,4\}$), L2-LR ($C_{\text{miss}}$) | `Missing` weights & bias | Frozen MAP + `Cluster CR1/Hybrid` covariance draws + $\tau_{\text{miss}}$ |
| `WB` LR (`SOIP-Order48`) | `49` (or `+42`) | `train` $\{1,4\}$ (`balanced`), **selective $C_{\text{wb}}(N) = C_{\text{ref}} N_{\text{ref}}/N$** | `WB` weights & bias | Frozen MAP + `Cluster CR1/Hybrid` covariance draws + $\tau_{\text{wb}}$ |
| Node Calibrators | `4` scalars (`tau_e`) | `calib` split only (binary NLL per node) | `tau_e` only (`calib`) | Applied before exact hierarchical composition |

No ground-truth target labels leak into model weights or $\Pi_\perp$, no predicted physical routing enters `W_head_2` training, and post-calibration inference executes the **identical** partition-conserving algebraic equations `[Supported by mathematical derivation]`.

# Branch 025 Design: MC Dropout-Centered Uncertainty Modeling & Hierarchical Propagation

> **Status**: Revised design complete — awaiting user review and approval before implementation/execution.  
> **Direction Correction**: **MC Dropout is restored as the primary epistemic uncertainty method** (`CAResNet` stochastic forward passes). Deep Ensemble is downgraded strictly to an optional reference comparison.  
> **Frozen Reference Baseline**: `024/E2b_factorized_wb` ([`024/outputs/run_300win/RESULTS.md`](../024/outputs/run_300win/RESULTS.md)) — strictly frozen and unmodified.  
> **Mathematical Details**: Full proofs, nested sampling formulas, Laplace physics posteriors, and covariance propagation derivations are in [`025/MATHEMATICAL_DERIVATION.md`](MATHEMATICAL_DERIVATION.md).

---

## 1. Critical Review of Previous Uncertainty Methods (`001`–`024`)

| Method / Module | Prior Implementation | What Remains Valid | What Must Be Revised / Rejected |
|---|---|---|---|
| **CAResNet (`015/stage_a.pt`)** | 4096-pt 1D CAResNet (`201,903` params: `stem 2.9K`, `stage1 6.7K`, `stage2 9.3K`, `stage3 121.6K`, `fc 61.4K` on `[B, 12288]`), trained with `dropout=0.0`. | Retaining `Flatten [B, 12288]` is essential (`GAP` lost `-6.2pp` test acc in Phase 2 `二期结果/00_README.md`). | Cannot run inference-only MC Dropout on deterministic `stage_a.pt` (`dropout=0.0` gives zero variance). Must insert structured Dropout layers and train/fine-tune with Dropout active. |
| **UDNet (`UEM1d`, `UDL1d`)** | `windgear/models/udnet_caresnet.py`, `uem.py`, `udl.py`: waveform denoising uncertainty $\sigma^2_{\text{recon}}(t)$ over `[B, 1, L]` with Gaussian/Laplace NLL. | Concept of separating epistemic mask variance from heteroscedastic aleatoric scale is clean. | **Reject** transferring $\sigma^2_{\text{recon}}(t)$ into classification uncertainty: Phase 2 OOD accuracy was `46.73%` (Gaussian) / `57.87%` (Laplace), and denoising residuals reflect waveform synthesis ambiguity, not fault class boundaries. |
| **CAResNet-UD (`RandomChannelMask`, `ScaleHead`)** | `windgear/models/caresnet_ud.py`: `RandomChannelMask(0.15)` + `ScaleHead(192->5)` + `MultiScaleFEM` + `GAP`. | `RandomChannelMask` (structured 1D channel MC Dropout), `ScaleHead` latent logit variance, and exact Bayesian MI decomposition $H_{\text{epi}} = H_{\text{total}} - H_{\text{alea}}$ are mathematically valid. | Replace `GAP` + `MultiScaleFEM` gating (which underperformed `M0` in Phase 2) with the frozen `Flatten` architecture + `E2b` hierarchical factorization; replace regression-style intuition with categorical MC-softmax NLL. |
| **MC Dropout (`epistemic.py`)** | `windgear/uncertainty/epistemic.py`: `enable_mc_dropout`, `mc_dropout_probs`, `decompose`. | Exact `enable_mc_dropout` (keeping `LayerNorm`/`BatchNorm` in eval mode) and MI decomposition (`H_total = H_alea + H_epi`). | Single weak `Dropout(0.1)` only at `fc` gave weak epistemic signal in Phase 1; must place structured channel Dropout in `stage2`/`stage3` + `fc` and train with Dropout active. |
| **Confidence-Guided Refinement (`014`/`015`/`021`)** | Learned scalar gate $\alpha(w, p)$ or `BiGRU` refiner (`M5`). | Idea of using uncertainty to modulate predictions and trigger `review`. | `021` scalar gate collapsed OOD (`57.1%`, `0%` wear); `BiGRU` refiner dropped OOD `-1.5` to `-1.9pp`. Must preserve `E2b` partition structure and enforce bounded, zero-initialized, uncertainty-gated refinement. |
| **Experiment `024/E2b`** | Partition-consistent factorization (`G_tooth={1,2,4}` from `P`, `G_nt={0,3}` from `W`, continuous `WB` split) + post-fusion `T_post=2.153`. | Preserves `10/10` OOD files (`88.53%`), `85.5%` healthy recall, `100%` wear precision. | Deterministic point estimates ignore epistemic/aleatoric uncertainty in `W`, `P`, and `WB`, and do not propagate uncertainty through the hierarchical product. |

---

## 2. Redesigned MC Dropout in 4096-Sample `CAResNet`

### 2.1 Where Dropout Should Be Inserted (and Why)

`CAResNet` (`length=4096`) has `201,903` parameters concentrated heavily in `stage3` (`121,638`, `60.2%`) and `fc` (`61,445`, `30.4%`):

1. **`stem` (`2.9K`) & `stage1` (`6.7K`) — NO Dropout**: Early `Conv1d(k=5)` layers detect narrow-band high-frequency tooth-crack impulses (`[B, 48, 1024]`). Dropping raw low-level filter channels corrupts phase/impulse alignment before local feature aggregation.
2. **`stage2` output (`[B, 48, 256]`) — Light Channel `Dropout1d(p=0.10)`**: Introduces mild spatial-scale feature stochasticity without destabilizing `stage3` downsampling.
3. **`stage3` `ResECABlock` outputs (`[B, 128, 64]` and `[B, 192, 64]`, `60.2%` of params) — Structured Channel `Dropout1d(p=0.15)`**: Because `ResECABlock` uses **channel concatenation** (`[g; x]`), applying `Dropout1d` across channels after each `ResECABlock` acts as stochastic feature-bank / sub-network selection across `64` temporal frames, directly capturing feature-extractor epistemic uncertainty under Condition 2 shift (following `RandomChannelMask` in `caresnet_ud.py`, generalized to `Dropout1d` in `mc_caresnet.py`).
4. **Pre-`fc` Flattened Representation (`[B, 12288]`, `30.4%` of params) — Elementwise `Dropout(p=0.20)`**: Directly injects variational Bernoulli weight noise into the `12288 -> 5` decision boundary (`fc.weight`), capturing classifier-head uncertainty.

### 2.2 Training Strategy: Why Inference-Only Dropout Fails & How to Train

- **Why inference-only Dropout on `015/stage_a.pt` is rejected**: `stage_a.pt` was trained deterministically (`dropout=0.0`); its weights co-adapt assuming every channel is always present at scale `1.0`. Turning on `Dropout1d` at test time without Dropout-aware training shifts internal activation statistics and degrades base accuracy while producing noisy, uncalibrated variance rather than Bayesian posterior samples.
- **Two Controlled Training Strategies (Selected Strictly via Source 4-Speed OOF)**:
  1. **Strategy 1 — Partial Fine-Tuning (`025-A1`, Primary Low-Risk)**: Initialize from frozen `015` checkpoints (`oof/fold_{0..3}/stage_a_best.pt` for OOF, `stage_a.pt` for full source), freeze `stem + stage1 + stage2` (`18,820` params, `9.3%`), insert `Dropout1d` (`0.10`/`0.15`) + `Dropout(0.20)`, and fine-tune `stage3 + fc` (`183,083` params, `90.7%`) with small learning rate (`lr=5e-5`, cosine, `15` epochs) on source `train`. Preserves learned low-level filters while adapting `stage3 + fc` to MC Dropout co-adaptation.
  2. **Strategy 2 — Full 4096-pt Retraining (`025-A2`, Controlled Comparison)**: Train the full `MC_CAResNet` (`201,903` params) from scratch on source `train` (`30` epochs, `lr=1e-4`, matching `015` budget) with MC Dropout active throughout training.
- **Number of Stochastic Passes ($T$)**: Evaluate convergence of predictive entropy $H(\bar{p})$ and mutual information $I(Y, \omega \mid x)$ across $T \in \{10, 20, 30, 50\}$ on source OOF (`calib`-free). Default **$T = 30$** for inference (since `stage3 + fc` on `[N, 192, 64]` or `[N, 1, 4096]` takes `<1 s` per file on GPU, and `T >= 20` stabilizes Monte Carlo variance of BALD mutual information to `<2%` relative error).
- **Deep Ensemble**: Included strictly as an **optional non-primary comparison** (`025-OptEns`) in `025-A`, never replacing MC Dropout.

---

## 3. Aleatoric Uncertainty (`ScaleHead`) & Joint Decomposition

- **Role of `ScaleHead` for 5-Class Classification**: Rather than predicting waveform reconstruction variance, `ScaleHead` predicts class-wise latent logit log-variances $\log \sigma_W^2(x) \in \mathbb{R}^5$ (`[-8.0, 4.0]`) from `[B, 192, 64]` (pooled via `LayerNorm(192) -> Linear(192, 5)`). Stochastic latent logits $z_W = \mu_W + \sigma_W \odot \epsilon$ (testing **Gaussian** vs **Laplace** noise in `025-B`) are mapped to valid categorical probabilities via **Monte Carlo softmax integration**:
  $$p(y=c \mid x, \omega) = \frac{1}{S}\sum_{s=1}^S \text{softmax}\!\left(z_W^{(s)}\right)_c$$
- **Joint Nested Sampling ($M \times S$)**: For each of $M = T = 30$ MC Dropout weight masks $\omega^{(m)}$, draw $S = 16$ aleatoric logit noises $\epsilon^{(m,s)}$, yielding $p^{(m)} = \frac{1}{S}\sum_s \text{softmax}(z^{(m,s)})$ and $\bar{p} = \frac{1}{M}\sum_m p^{(m)}$. Decompose via:
  - **Predictive Entropy Decomposition**: $U_{\text{total}} = H(\bar{p})$, $U_{\text{alea}} = \frac{1}{M}\sum_m H(p^{(m)})$, $U_{\text{epi}} = U_{\text{total}} - U_{\text{alea}} \ge 0$.
  - **Law of Total Variance Decomposition** (on class probabilities & log-odds): $\text{Var}[p] = \underbrace{\mathbb{E}_\omega[\text{Var}_\epsilon(p \mid \omega)]}_{\text{aleatoric}} + \underbrace{\text{Var}_\omega(\mathbb{E}_\epsilon[p \mid \omega])}_{\text{epistemic}}$.

---

## 4. Propagating Uncertainty Through Hierarchical `E2b` Fusion

A central contribution of Branch `025` is propagating uncertainty from **all three sources** (`W`, `P`, and `WB`) through the nonlinear `E2b` factorization rather than attaching uncertainty only to `W`:

1. **Bayesian Posterior on Physics Branches `P` and `WB`**:
   - Both `P` (5-class L2-regularized Logistic Regression, `305` params) and `WB` (binary L2-regularized Logistic Regression, `61` params) have strictly convex objectives on `train`.
   - Using the **Laplace approximation** at the MAP estimate $\hat{\theta}$, the parameter posterior is $\theta_P \sim \mathcal{N}(\hat{\theta}_P, H_P^{-1})$ and $\theta_{\text{wb}} \sim \mathcal{N}(\hat{\theta}_{\text{wb}}, H_{\text{wb}}^{-1})$, where $H = X^\top W_{\text{diag}} X + \frac{1}{C}I$ is computed analytically in closed form!
2. **Joint Monte Carlo Hierarchical Propagation**:
   - Because `g1 = p_P(1) + p_P(2) + p_P(4)` and `q_wb` both depend on the **same physics feature vector $x_p$**, they are statistically dependent under input/domain shift. Assuming independence would misestimate $\text{Var}(g_1 \cdot q_{\text{wb}})$.
   - By drawing joint samples $m = 1, \dots, M$ of $(\omega_W^{(m)}, \theta_P^{(m)}, \theta_{\text{wb}}^{(m)})$ (with nested $S$ aleatoric logit & IQR feature perturbations) and passing each draw through the exact `E2b` factorization $\Phi_{\text{E2b}}(p_W^{(m)}, p_P^{(m)}, q_{\text{wb}}^{(m)})$ + post-fusion `T_post`, we obtain an empirical hierarchical predictive ensemble $\{p_{\text{E2b}}^{(m)}\}_{m=1}^M$ that preserves all branch dependencies and cross-term covariances $\text{Cov}(g_1, q_{\text{wb}})$ automatically!
3. **Record-Level Propagation**: Window-level MC draws cannot be averaged assuming 300 i.i.d. windows (shared recording). Record-level uncertainty aggregates the `M` **record-level** posteriors $P_r^{(m)} = \text{Agg}_{\text{SchemeB}}(\{p_{\text{E2b}}^{(i, m)}\}_{i=1}^{300})$ *across the same MC draw $m$* first, then computes record-level epistemic MI $H(\bar{P}_r) - \frac{1}{M}\sum_m H(P_r^{(m)})$!

---

## 5. Uncertainty-Guided Refinement & 3-Way Operational Agent

- **Selected Mechanism (`025-C`)**: **Hierarchical Log-Odds Residual Refinement** applied *after* `E2b` factorization and *before* `calib` $T_{\text{post}}$ (never a global scalar gate $\alpha$). Parameterized along the 3 exact hierarchical axes ($\Delta_{\text{group}}, \Delta_{\text{nt}}, \Delta_{\text{bw}}$), zero-initialized, bounded by $\gamma(u) \in [0, \gamma_{\max}]$ where $u$ combines propagated epistemic/aleatoric uncertainties and branch disagreement $D_{\text{JS}}$. If $\gamma(u)$ is unreliable or overfits source OOF, the zero-init + L2 penalty shrinks updates back to exact `E2b`.
- **3-Way Operational Agent (`025-D`)**:
  - **`accept`**: Low propagated epistemic uncertainty ($U_{\text{epi}, r} \le \tau_{\text{epi}}$), low aleatoric uncertainty ($U_{\text{alea}, r} \le \tau_{\text{alea}}$), $E_{\text{accept}} \le C_{\text{review}}$, $\hat{y}_r \neq \text{wear}$.
  - **`physics_reassess`**: Moderate uncertainty driven by $W$-branch epistemic uncertainty ($U_{\text{epi}, W, r} > \tau_{\text{epi}, W}$) or `{broken, wear}` epistemic variance while $P$ is stable ($U_{\text{epi}, P, r} \le \tau_{\text{epi}, P}$, $d_{\text{phys}} \le \text{cap}$).
  - **`human_review`**: High $U_{\text{epi}, P}$, high joint aleatoric uncertainty $U_{\text{alea}, r}$, $E_{\text{accept}} > C_{\text{review}}$, or physical inconsistency.

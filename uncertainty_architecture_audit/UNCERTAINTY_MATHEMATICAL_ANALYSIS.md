# Mathematical Feasibility, Identifiability, and Statistical Validation of Uncertainty Methods

## 1. Predictive Entropy $H(p)$
For deterministic calibrated five-class probabilities $p(x) = [p_1,\dots,p_5] \in \Delta^4$, Shannon predictive entropy is:
$$H(p) = -\sum_{c=1}^{5} p_c \log p_c \in [0, \ln 5].$$
- **What it captures**: Total predictive dispersion across the five fault classes; immediately computable from any Softmax vector (`w5_probs` or `p_mean`).
- **What it cannot do**: (1) **Cannot decompose** parameter ignorance (epistemic) vs overlapping signal noise (aleatoric); (2) **fails silently on covariate/domain shifts** when uncalibrated logits extrapolate cleanly far into the wrong half-space — proven directly in Phase 4 `40–55 Hz` where `R0_Phase3_V4` misclassified `healthy/root_crack` with high confidence (`hi_conf_err_90_cond = 0.0720`) and `B0_W_CAResNet` achieved only `AUROC(Ent) = 0.6434` (at `0.6595` accuracy).

## 2. Epistemic Uncertainty Approaches

### 2.1 MC Dropout & Mutual Information (BALD)
Approximating the weight posterior $q(\theta)$ via $M$ stochastic forward realizations $\theta^{(m)} \sim q(\theta)$ yields $p^{(m)}(y \mid x) = P(y \mid x, \theta^{(m)})$ and mean $\bar{p}(y \mid x) = \frac{1}{M}\sum_{m=1}^M p^{(m)}$. Total predictive uncertainty minus expected conditional entropy gives epistemic **Mutual Information (BALD)**:
$$U_{\text{epi}}(x) = I(y; \theta \mid x) = H\big(\bar{p}(y \mid x)\big) - \frac{1}{M}\sum_{m=1}^M H\big(p^{(m)}(y \mid x)\big) \ge 0.$$
- **Verified Architectural Constraint**:
  - `CAResNet` (`W_full.pt`) was trained with `dropout = 0.0` (`nn.Identity()`). Injecting dropout at inference without retraining shifts feature expectations and corrupts calibration (`025-A0`: `test` acc collapsed `87.27% -> 64.67%`, `wear_r = 0.0%`). Even partial fine-tuning (`025-A1`) degraded `test` `W` (`67.53%`, `wear_r = 0.0%`).
  - Conversely, `GAPGMPHead` (`gapgmp_full.pt`) contains an explicitly trained `Dropout(p=0.3)` over `LayerNorm(384)`. Locking the Bernoulli mask across all windows of a recording makes each pass $m$ a coherent parameter realization $\theta_{\text{G2}}^{(m)}$. However, `GAPGMPHead` **only governs `G2` (`healthy` vs `root_crack`)**: running MC Dropout alone (`R4_WaveMC_Only`) gives `AUROC(Epi) = 0.4825` and `AUROC(SNR_z) = 0.5104` on `all_40_55` because `G1` (`broken/missing/wear`) has zero variance (`sigma_c = sigma_m = sigma_w = 0`).

### 2.2 Deep Ensembles
Training $M \ge 5$ independent full backbones gives nonparametric empirical posterior coverage, **but**: `multiseed_027` saved `0` `.pt` checkpoints and `multiseed_025` contains `20` checkpoints only for 300-window partial-FT experiments (where single-rig Condition-1 training still collapses `W` under Condition-2 shift). Building a 5-seed full ensemble requires retraining `CAResNet` across folds (`4 x 5 = 20` full GPU runs) without solving the single-rig domain shift.

### 2.3 Hybrid CR1 + Fixed-Prior Nullspace Laplace (Physics Nodes) & Last-Layer Laplace (`G2`)
Inside [uncertainty_models.py](file:///C:/Users/34748/Desktop/ai4engine/windgear_ud/windgear_ud/phase2_5_hier_soip/uncertainty_models.py), each binary logistic physics node $\theta_{\text{MAP}} \in \mathbb{R}^{d_{\text{aug}}}$ has Hessian $H_{\text{naive}} = X_b^\top W X_b + \text{diag}(10^{-4}, \alpha_{\text{full}})$ across $F=20$ Condition-1 recording clusters. Because windows overlap by 50% (heavy temporal correlation, $N_{\text{eff}} \ll N_{\text{tr}}$), standard Laplace underestimates variance. Phase 2.5/3/4 use:
$$\Sigma_{\text{hyb}} = \Sigma_{\text{CR1-cen}} + P_{\text{null}} \Sigma_{\text{FP-Neff}} P_{\text{null}}, \quad \Sigma_{\text{CR1-cen}} = \frac{F}{F-1} H_{\text{naive}}^{-1} \Big(\sum_{f=1}^F (g_f - \bar{g})(g_f - \bar{g})^\top\Big) H_{\text{naive}}^{-1},$$
where $P_{\text{null}}$ projects onto the kernel of rank-$19$ centered CR1 and $\Sigma_{\text{FP-Neff}} = \big(\frac{N_{\text{eff,ICC}}}{N_{\text{tr}}} X_b^\top W X_b + \text{diag}(10^{-4}, \alpha_0)\big)^{-1}$ ($\alpha_0 = 10.0$).
- **Statistical Assumption & Caveats**: This is an asymptotic sandwich + fixed-prior nullspace proxy, **not** an exact Bayesian posterior; `16-rev` Node C (`480` segments, `d=59`) has flat Fisher eigenvalues yielding `cond = 9.20e8` (`reassess_16rev_v2.npz`), whereas `8-rev` Node C (`physics_v2.npz`) is well-conditioned (`cond = 1,522.87`, down `818x` from Phase 3's `1,245,230`).
- **Last-Layer Laplace on `GAP+GMP` (`Linear(384, 2)`)**: Mathematically feasible without retraining (`384x384` generalized Gauss-Newton curvature around trained `gapgmp_full.pt` + cached `pool_source_oof`), though it only affects `G2` where locked MC Dropout already operates cleanly.

## 3. Aleatoric Uncertainty via Heteroscedastic Scale Head
Consider latent logit perturbation $z(x) = \mu(x) + \sigma(x) \odot \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, I)$ or Laplace) with Monte Carlo predictive distribution:
$$p(y \mid x) = \mathbb{E}_\varepsilon\big[\text{Softmax}\big(\mu(x) + \sigma(x) \odot \varepsilon\big)\big].$$
- **Feasibility & Non-Identifiability**: Cannot run without training a new $\sigma(x)$ head on top of `pooled_gapgmp` (`W_full.pt` has no scale head). More fundamentally, under **hard single-label one-hot cross-entropy** on deterministic dataset targets, increasing $\sigma(x)$ flattens the expected Softmax toward uniform when $\mu(x)$ is wrong (`ECE` tuning disguised as noise) or drives $\sigma(x) \to 0$ when separated — making genuine data noise unidentifiable from epistemic model misspecification.
- **Empirical Confirmation (`025/outputs/run_300win/RESULTS.md`)**: On `025-B1` (Gaussian Scale Head) and `025-B2` (Laplace Scale Head) over `A1_partial`:
  - Rank correlation between epistemic and aleatoric uncertainty reached **$\rho_{\text{epi,alea}} = 0.9924$** (`025-B1`) and **$\rho_{\text{epi,alea}} = 0.9892$** (`025-B2`) — proving non-identifiability!
  - `source_oof` NLL worsened from `0.1762` (`A1`) to `0.1888` (`B1/B2`), and `test` error detection dropped (`err_auroc_u_alea_w = 0.8253` vs `err_auroc_u_epi_w = 0.8463`). **Verdict: Reject Scale Head addition.**

## 4. Feature-Level Shift Indicators vs Bayesian Uncertainty
`SourceManifoldShiftDetector` computes minimum class-conditional Ledoit-Wolf Mahalanobis distance across `log1p(phys60)` (`[N, 60]`) and `pooled_gapgmp` (`[N, 384]`):
$$d(x) = \min_{c \in \{0..4\}} \sqrt{(x_s - \mu_c)^\top \hat{\Sigma}_{\text{LW}}^{-1} (x_s - \mu_c)}.$$
- $d(x)$ measures **input covariate distance in feature space** (`P(x)` mismatch), which is **not** a calibrated class posterior uncertainty (`P(y \mid x)`): a condition-shifted `test_ood` or `cond1_40Hz` record can exhibit `d_wave_q90 > 60` while remaining 95–100% accurately classified (`CLI W2_25.MAT`: `d_wave_q90 = 176.9` yet `p(wear) = 0.9629`). Therefore `raw_shift_gating = False` must remain strictly informational.

## 5. Statistical Validation Protocol (§6)
- **Strict Split Roles**: Select hyperparameters/features exclusively via `source_oof` (`20` Cond-1 files, `20–35 Hz`) + Condition-1 extrapolative LOSO; fit binary node temperatures strictly via deterministic `calib` (`20 Hz`, Cond 2); keep `test` (`25 Hz`, `5` files) and exploratory `test_ood` (`30–35 Hz`, `10` files) read-only; treat `40–55 Hz` (`40` files) strictly as a **post-inspection repair benchmark** (no cross-rig claim; `MCC5-THU` is physically incompatible).
- **Error-Specific Discrimination Check**: Valid uncertainty must rank *misclassified* windows above *correct* windows across both easy and hard classes (`Wear/Broken`). On Phase 4 `R4_Combined_Joint_Unc`:
  - Within `test` (`wear_r = 86.80%`): `AUROC(SNR_z) = 0.9230`, `AURC = 0.00670`, `Risk@80 = 0.01020`, `hi_conf_err_90_cond = 0.00251`.
  - Within `all_40_55` (`broken_r = 93.25%`, `wear_r = 64.04%`): `R4` reduces `ECE` by `72%` (`0.0999 -> 0.0284`), `NLL` by `35%` (`0.8190 -> 0.5321`), lifts `AUROC(SNR_z)` (`0.7072 -> 0.7586`; `cond1_40_55` `0.8493`), and cuts `AURC` (`0.1745 -> 0.0838`) & `Risk@80` (`0.2970 -> 0.1418`).

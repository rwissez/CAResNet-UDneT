# Branch 026 Design — Condition-Level Physics Alignment, Load-Invariant Spectral Ratios, and Hierarchical Conditional Calibration

> **Frozen Reference Baseline**: `024/E2b_factorized_wb` (`T_post = 2.1530`; canonical 40 files × 300 windows = 12,000 windows). Do not overwrite `024/` or launch training prior to design approval.
> **Branch Independence**: Branch `026` uses **deterministic** Condition-level physics alignment, load-invariant spectral energy features, hierarchical conditional `{broken, wear}` calibration, and shift-aware operational policies. It shares **zero** newly proposed mechanisms with Branch `025` (MC Dropout + ScaleHead + uncertainty-guided residual log-probability refinement) or Branch `027` (specialized hierarchical heads `W_head_2`, `P_coarse`, `P_tooth3`).

---

## 1. Review and Revision of Previous Research Recommendations

Because no pre-existing external Gemini proposal file was found anywhere in the workspace, we audited and revised the earlier `026` design draft directly against `024/E2b` outputs and the 6 mathematical review items:

| Original `026` Draft Element | Problem Originally Addressed | Issue Found During Mathematical Review | Decision & Revision |
|---|---|---|---|
| **Quadratic $(\log \tau)^2$ Reg-BCTS** | Prevent calibration overfitting on 5-file `calib` | $(\log \tau)^2$ has second derivative $(1 - \log\tau)/\tau^2 < 0$ for $\tau > e$, falsifying global convexity; unconstrained 5-class biases disturb `E2b` partition mass | **Revised**: Replaced penalty with globally strictly convex $\frac{\lambda_\tau}{2}(\tau - \tau_{\text{ref}})^2 + \frac{\lambda_b}{2}\|b\|_2^2$ ($\tau \in [0.1,4.0], \mathbf{1}^\top b = 0, \tau_{\text{ref}} = 1/2.1530$) **and demoted 5-class Reg-BCTS (`026-B2`) to a control** |
| **Global 5-Class Bias Calibration** | Fix `wear -> broken` under-recall after Condition 1 $\to$ 2 shift | Altering per-class biases across all 5 classes breaks `E2b` invariance $P(G_1)$ vs. $P(G_2)$ | **Replaced as Primary**: Selected **Hierarchical Conditional Calibration (`026-B1`)** exclusively on `{broken, wear}` inside $G_{14}$ (`2` params) + single post-fusion $T_{\text{post}}$ (`1` param), preserving group masses identically |
| **Full Covariance Physics CORAL** | Remove Condition 1 $\to$ 2 shift in 60-dim $u_p$ | `calib` has $n_{\text{eff}} \approx 5$ files $\ll d = 60$; class shifts differ strongly (`healthy` norm `6.87` vs. `broken` `1.75`); CORAL matches Ledoit-Wolf shrinkage estimates rather than true covariance and can distort discriminative directions | **Revised**: Demoted covariance CORAL (`eta > 0`) to a secondary ablation (`026-A3`); promoted **Mean-Only Alignment (`026-A2`, $\eta = 0$)** as primary because pure translation is an exact Euclidean isometry |
| **Spectral Ratios (`band_env_rms` ratio)** | Load/gain invariance for `{broken, wear}` | Amplitude ratio $\text{RMS}_b / \sum \text{RMS}_k$ differs from spectral **energy** ratio $\text{RMS}_b^2 / \sum \text{RMS}_k^2$; nonzero $\epsilon$ gives *asymptotic* not *exact* gain invariance | **Revised**: Defined explicit squared-RMS **fractional spectral energy ratios** $r^{\text{eng}}_{c,b}$ and harmonic energy ratios, with exact $O(\epsilon / \kappa^2 E_{\text{tot}})$ asymptotic invariance bound |
| **Shift-Modulated $T_{\text{eff}}(x)$** | Prevent overconfident OOD errors and improve coverage | Increasing $T_{\text{eff}}$ lowers $p_0(T)$ on shifted `healthy` records, **increasing** $E_{\text{accept}}(0) \ge 8(1-p_0)$ and hurting coverage; also cannot change argmax predictions | **Revised**: Applied to bounded $\ell(x) \in [\log\epsilon, 0]^5$ for valid uniform limit, added strict negative-trade-off ablation against $\beta = 0$, and separated severe OOD escalation via Priority 1 $\bar{d}_r > \tau_{\text{shift}}$ |
| **CORAL / Entropy as "Uncertainty" & Test-Driven Gates** | Record selective risk & module selection | Neither $D_{\text{JS}}$ nor $\tilde{d}_{\text{align}}$ decomposes epistemic/aleatoric uncertainty; `Scheme B` can amplify confident errors; original plan gated modules using `test`/`test_ood` | **Revised**: Reclassified all metrics strictly as **statistical proxies / shift indicators**; evaluated both `Scheme A` and `Scheme B`; operationally specified 16-rev reassessment; **eliminated all `test`/`test_ood` model-selection gates** |

---

## 2. Remaining Technical Bottlenecks After `024/E2b`

Direct failure-mode analysis on frozen `024/E2b` (`test` `87.27%`, Macro-F1 `0.8658`, `ECE 0.0921`; exploratory `test_ood` `88.53%`, Macro-F1 `0.8828`, `ECE 0.0959`) reveals four non-redundant bottlenecks:

1. **Asymmetric Within-Group Confusions Under Condition Shift**:
   - `wear -> broken`: `220/300` on `calib`, `148/300` on `test`, `231/600` on `test_ood` (`wear` recall only `47.33%` on `test` and `60.67%` on `test_ood`, despite `100%` precision).
   - `healthy -> root_crack` on exploratory `test_ood`: `74/600` (`healthy` recall drops from `95.00%` at `25 Hz` to `85.50%` at `30/35 Hz`), even though `W` and `P` separately show heterogeneous condition shifts (`P healthy` shift norm `6.867` vs. `P broken` `1.748`).
2. **Scale Sensitivity of Unnormalized Physics Features in `WB` and `P`**: `u_p` relies heavily on raw log-envelope magnitudes that vary with sensor mounting/operating condition (`024` shift norms `2.423–3.105` across `20–35 Hz`), causing conservative `q_wear` thresholds tuned on Condition 1 to fire weakly on Condition 2 `wear`.
3. **Unstructured Post-Fusion Calibration vs. Conditional Boundary Shift**: Scalar $T_{\text{post}} = 2.1530$ leaves `ECE = 0.0921` (`test`) / `0.0959` (`test_ood`) because it uniformly softens all 5 logits without correcting the Condition 2 `{broken, wear}` log-odds shift inside $G_{14}$.
4. **Heuristic Record Policy Coupling**: `024`'s `policy_cost_conf` accepts only `60%` of exploratory OOD records (`policy_cost = 0.60`), while `024` has no implemented multi-revolution reassessment path when top-2 classes are `{broken, wear}`.

---

## 3. Revised Research Hypotheses

- **H1 (Load-Invariant Energy Ratios + Mean-Only Condition Alignment)**: Supplementing `024` `{broken, wear}` classification with dimensionless **fractional spectral energy ratios** $v_{\text{wb}}(x) \in \mathbb{R}^{30}$ (`026-A1`) and translating $u_p(x)$ by the unlabeled commissioning offset $-\alpha(\hat{\mu}_2 - \mu_1)$ (`026-A2`, with $\alpha$ selected via source 4-speed LOSO validation) reduces Condition 1 $\to$ Condition 2 bias in $P$ and `WB` while preserving within-domain Euclidean distances and avoiding small-$n_{\text{eff}}$ covariance distortion (tested against damped covariance CORAL `026-A3`).
- **H2 (Hierarchical Conditional `{broken, wear}` Calibration)**: Regularized binary calibration of `WB` log-odds on `calib` `{1, 4}` windows (`026-B1`, 2 params) followed by scalar $T_{\text{post}}$ (1 param) corrects the asymmetric `wear -> broken` probability threshold while preserving $g_{14}$ and $g_2$ partitions identically, achieving lower ECE/NLL and better Macro-F1 than global 5-class Quadratic Reg-BCTS (`026-B2`).
- **H3 (Strict-Priority Decision Policy & 16-Rev Reassessment)**: An explicit priority policy—(1) severe shift guard $\bar{d}_r > \tau_{\text{shift}} \to \text{human\_review}$, (2) cost & confidence acceptance, (3) 16-revolution angle-domain (`0.0625X` order resolution) `physics_reassess` for `{broken, wear}` ties—improves operational utility without sacrificing safety, while ablating whether shift-modulated $T_{\text{eff}}$ (`beta > 0`) harms `healthy` acceptance coverage and comparing unweighted `Scheme A` vs. entropy-weighted `Scheme B`.

---

## 4. Module Inventory & Relation to `024/E2b`

1. **Frozen Modules (Zero Weight Updates)**:
   - `W` (CAResNet 1D backbone + 5-class head from `015`) $\to p_W \in \Delta^4$.
   - `P` (`StandardScaler` + multinomial `LogisticRegression`, 60-dim $u_p$) $\to p_P \in \Delta^4$.
   - `E2b` exact probability factorization equation (`factorized_posterior`).
2. **Newly Added / Revised Modules (`026` Only)**:
   - `MeanAligner` (`026-A2`, primary) and `CoralAligner` (`026-A3`, secondary ablation) on 60-dim $u_p$, using source `train` ($\mu_1, \Sigma_1$) and unlabeled `calib` ($\hat{\mu}_2, \hat{\Sigma}_2$).
   - `SpectralEnergyExtractor` + `LoadInvariantWB` (`026-A1`): extracts 30-dim gain-normalized spectral energy ratios $v_{\text{wb}}(x) \in \mathbb{R}^{30}$ + regularized L2 logistic classifier for `{broken, wear}` trained strictly on `train` $\{1, 4\}$.
   - `HierarchicalWBCalibrator` (`026-B1`, primary): strictly convex 2-param binary calibration $(\tau_{\text{wb}}, b_{\text{wb}})$ on `calib` $\mathcal{I}_{14}$, plus scalar $T_{\text{post}}$ on all `calib`. Control: `QuadraticRegBCTS` (`026-B2`, $\lambda_\tau > 0, \lambda_b > 0, \mathbf{1}^\top b = 0, \tau \in [0.1,4.0]$).
   - `Reassess16Rev` (`026-C`): runs `012/physical.py` with `REVOLUTIONS = 16` on stitched contiguous signal segments of records flagged with top-2 $\in \{1, 4\}$.
   - `StrictPriorityAgent` (`026-C`): evaluates `Scheme A` vs. `Scheme B` and `beta = 0` vs. `beta > 0` strictly under source LOSO / `calib`-tuned thresholds.

---

## 5. Limitations, Non-Claims, and Operational Scope

1. **No Independent Confirmatory OOD Set**: The 10 `test_ood` files (`Condition 2, 30/35 Hz`) have already been inspected during `015–024`. All `test_ood` numbers produced in `026` will be explicitly reported as **exploratory evaluation only**, never as confirmatory generalization or model-selection criteria.
2. **No Decomposition of Epistemic vs. Aleatoric Uncertainty**: Branch `026` monitors statistical proxies ($\tilde{d}_{\text{align}}$, $D_{\text{JS}}$, $H(p_{\text{cal}})$) only. Rigorous epistemic/aleatoric modeling belongs to Branch `025`.
3. **Prior Sensitivity of Mean Alignment**: Unsupervised $\hat{\mu}_2$ reflects the commissioning class balance of `calib` ($1$ file/class); if future field commissioning data contains unbalanced classes, $\hat{\mu}_2$ will shift toward the majority fault class unless matched against healthy commissioning baselines.

# 03. Candidate Architectures (First-Principles Design)

Based on the physical resolution theorem (`02_FIRST_PRINCIPLES_ANALYSIS.md`) and Phase 1 reproducibility audit (`01_PHASE1_REPRODUCIBILITY_AUDIT.md`), we evaluate **three substantially different architecture candidates**. Each candidate is specified across all 10 required dimensions (§III.3).

---

## Candidate 1 (`Hier-SOIP`): Speed-Deconfounded & Band-Normalized Hierarchical Physics + `GAP+GMP` Waveform *(SELECTED PRIORITY)*

1. **Core research idea:** Preserve the physically proven `Coarse/G1/G2` decomposition while eliminating the exact causes of cross-condition `WB` logit drift (`W1_20..W1_35` `-1.89` speed drift and `Band2/3` `-3.486` load-transfer drift), applying **node-wise partition-conserving calibration** instead of post-fusion global temperature scaling, and adding a read-only cross-branch conflict guard.
2. **Specific problem addressed:**
   - Solves `WB` threshold/mean-logit negative shift (`W2_35 z_mean = +1.25` vs `W1_20 +6.02`) despite `0.9808–0.9894` underlying AUC (`wb_shift_and_perfile.csv`) `[Directly supported by existing experimental evidence]`.
   - Eliminates `0.1584` global temperature partition-mass violation (`partition_distortion_audit.json`) `[Supported by mathematical derivation]`.
   - Fixes `Coarse` over-smoothing under uniform $C(N)$ (`0.9941 -> 0.9924` on `test`) by applying $C(N)$ selectively to `WB` `[Directly supported by existing experimental evidence]`.
   - Fixes `Cluster CR1` 41-D nullspace blind spot (`86.56%` `test_ood` `WB` energy) via Full-Rank Hybrid Covariance (`05_UNCERTAINTY_FRAMEWORK.md`) `[Directly supported by existing experimental evidence]`.
3. **Complete model architecture:**
   ```
   Raw Window x_W [B, 4096] ──► Frozen CAResNet Backbone (140,458 p) ──► phi_W [B, 384]
                                  ├─► GAPGMPHead (1,538 p, MC p=0.3) ──► T_g2 cal ──► q_G2 [0,3]
                                  └─► Auxiliary P_W5 (or 2-class G1 vs G2 check) ──► Conflict D_JS (read-only)
   8-Rev Physics u [B, 60]
     ├─► All60 (log1p + Std) ──► Coarse Gate (61 p, T_coarse) ──► g1 = P(G1|x)
     └─► SOIP-Order48 [48 raw + Band-LogRatio / Speed-Orthogonal]
           ├─► Missing Gate (49 p, C=0.1, T_missing) ──► q_m = P(Missing | G1)
           └─► WB Gate (49 p, selective C_wb(N), T_wb, Hybrid Cov) ──► q_w = P(Wear | 1,4)
     ──► Exact Disjoint Hierarchical Fusion ──► P_5 [B, 5] + [M, B, 5] + [H, U_epi, d_shift, SNR_z, D_JS]
   ```
4. **Mathematical foundations:** Within-band log-ratio / speed-residualized projection removes linear speed/band-floor offsets estimated **solely on Condition-1 4-speed source data** (`04_MATHEMATICAL_DERIVATIONS.md`), while exact binary tree factorization + node-wise calibration strictly conserves $P(G_1|x)$ `[Supported by mathematical derivation]`.
5. **Training objectives and loss functions:** Frozen backbone cross-entropy on `W_head_2` (`L_g2`); L2-penalized binary logistic objectives per tree edge (`L_coarse`, `L_missing`, `L_wb` with selective $C_{\text{wb}}(N)$); zero end-to-end joint backpropagation through `P` so `W` cannot corrupt `WB` `[Supported by mathematical derivation]`.
6. **Parameter count & compute cost:**
   - Trainable parameters: `1,538` (`GAPGMPHead`) + `61` (`Coarse`) + `49` (`Missing`) + `49` (`WB`) = **`1,697`** trainable parameters on top of `140,458` frozen `CAResNet` backbone params (plus `61,445` Flatten head only if auxiliary 5-class check is retained).
   - GPU cost: **Zero new GPU training required for Stage 1 verification** (reuses existing `scale_ladder` checkpoints; `< 60 s` CPU fit/eval for `all_valid` including `Order48` transforms and Hybrid covariance).
7. **Expected advantages:** Directly targets the exact source of the remaining `28.6%` `test_ood` `wear -> broken` error with near-zero overfitting risk on `F = 20` recordings `[Plausible but not yet experimentally validated]`.
8. **Potential failure mechanisms:** Removing linear speed correlation via orthogonal projection could also remove speed-modulated wear severity cues if wear fault harmonics scale nonlinearly with shaft speed; also `Band 3` (`3700–6300 Hz`) resonance inversion under Condition-2 load cannot be solved purely by source-speed regression if load invariance differs from speed invariance `[Plausible but not yet experimentally validated]`.
9. **Differences from `027` and Phase 1 `A1`:** Replaces `027`'s raw `All60` physics features and global post-fusion temperature scaling (`T_post`) with speed/band-normalized `SOIP-Order48`, selective $C_{\text{wb}}(N)$, node-wise partition-conserving calibration, read-only conflict monitoring, and Full-Rank Hybrid uncertainty `[Supported by mathematical derivation]`.
10. **Experiments required:** Step-by-step controlled causal ablations `E1` (`+SOIP`), `E2` (`+NodeWiseCalib`), and `E3` (`Complete Candidate 1`) evaluated on `source_oof`, `calib`, `test`, exploratory `test_ood`, and held-out `40–55 Hz` (`06_ABLATION_EXPERIMENT_PLAN.md`) `[Requires additional experiments]`.

---

## Candidate 2 (`MS-PhyWave`): End-to-End Multi-Scale Dual-Channel Waveform + Angle-Domain 1D CNN *(DEFERRED TO PHASE 3)*

1. **Core idea:** Feed full 8-revolution angle-resampled envelope signals (`[B, 6, 2048]` across 2 channels × 3 order bands) alongside raw `4096` dual-channel waveforms (`[B, 2, 4096]`) into a lightweight dual-stem 1D CNN trained end-to-end with Group-DRO over the 4 source speeds (`{20, 25, 30, 35 Hz}`).
2. **Problem addressed:** Eliminates the fixed-Hz bandpass filterbank altogether by learning **order-synchronous bandpass / envelope filters** and directly combining fine temporal impulse resolution (`Root Crack` `calib 20 Hz`) with multi-revolution order morphology (`Wear vs Broken`).
3. **Model architecture:** Two parallel ResNet/SE-1D stems (`Stem_W`: `[B,2,4096] -> [B,128]` multi-scale kernels `3, 9, 25`; `Stem_Order`: `[B,6,2048] -> [B,128]` order-domain envelope CNN) → gated bilinear fusion (`[B,256]`) → hierarchical 3-head output (`G1`, `Missing/WB`, `G2`) with spectral-normed residual blocks + MC Dropout (`p=0.2`).
4. **Mathematical foundations:** Order-domain resampling $x(\theta)$ transforms time $t \mapsto \theta = \int f_r dt$, making $O_{\text{fault}} = 3.125$ and $O_c = 0.21875$ invariant to $f_r$, while Group-DRO $\min_\theta \max_{k \in \{20,25,30,35\}} \mathcal{L}_k(\theta)$ enforces worst-speed robustness `[Plausible but not yet experimentally validated]`.
5. **Training objective:** Weighted hierarchical binary cross-entropies under Group-DRO + domain-invariance contrastive penalty across speed pairs sharing the same class label `[Plausible but not yet experimentally validated]`.
6. **Parameter count & compute cost:** ~`320,000–450,000` parameters; requires full angle-domain resampling of `287,712` raw 19.2k-sample chunks (`~15–25 GB` RAM/cache) and **multi-epoch GPU training across 4 LOSO folds + 5 seeds (~`6–12 GPU-hours`)** `[Requires additional experiments]`.
7. **Expected advantages:** Can resolve both `20 Hz` `calib` `Root Crack` shift (`25.5%` error) and `Band 2/3` Condition-2 resonance distortion where shallow linear features hit their ceiling.
8. **Potential failure mechanisms:** With only **`F=8` training files (`1` specimen per fault, Condition 1 only)** for `Wear` vs `Broken` (`4` files each), a deep CNN can easily memorize recording-specific background noise (`ICC = 0.08–0.32`), replicating `W_CAResNet`'s Condition-2 collapse (`97.24%` source OOF → `59.20%` `test_ood`!) `[Directly supported by existing experimental evidence]`.
9. **Differences from `027` & `A1`:** Replaces hand-crafted `Order48` linear head and single-channel `ch0` waveform stem with end-to-end learned dual-channel angle-domain CNN features.
10. **Experiments required:** Full 4-fold LOSO hyperparameter sweep + 5-seed multi-scale GPU training, only justified if Candidate 1 hits a verified representation ceiling `[Requires additional experiments]`.

---

## Candidate 3 (`TempPool-HierState`): Multi-Window ICC-Discounted Log-Odds Filtering *(COMPLEMENTARY RECORD/SEGMENT LAYER)*

1. **Core idea:** Aggregate $K \in \{4, 8, 16\}$ consecutive windows inside a stream by pooling node log-odds with an **ICC-discounted precision factor $\gamma(K, \text{ICC}) = \frac{1}{1 + (K-1)\hat{\rho}_{\text{within}}}$** before applying Bayes classification and Agent risk scoring.
2. **Problem addressed:** Directly addresses Cause #3 of `test_ood` Wear errors (`wb_shift_and_perfile.csv`): `W2_35.MAT` has true **recording mean `z_mean = +1.25` (`100%` file accuracy)**, yet `z_std = 2.97` causes `33.6%` of single 8-rev windows to fall below zero `[Directly supported by existing experimental evidence]`.
3. **Model architecture:** Wraps **either** Candidate 1 or frozen `A1`: given window logits $\{z_{t,e}\}_{t=1}^K$ and window epistemic variances $\{\sigma^2_{t,e}\}$, computes discounted log-odds mean $\bar{z}_e = \frac{1}{K}\sum_{t=1}^K z_{t,e}$ and ICC-adjusted variance $\bar{\sigma}^2_{K,e} = \frac{1}{\gamma K} \cdot (\text{within var}) + \bar{\sigma}^2_{\text{epi,CR1}}$ (note epistemic cluster error does *not* average down across windows within the same file!).
4. **Mathematical foundations:** Exact linear-Gaussian hierarchical pooling under compound-symmetric intra-recording correlation $\rho_{\text{within}}$, strictly distinguishing **reducible stochastic window variance** ($\propto 1/K_{\text{eff}}$) from **irreducible recording-level epistemic variance** (`CR1`) `[Supported by mathematical derivation]`.
5. **Training objectives & losses:** Zero extra parameters (`1` interpretable $\hat{\rho}_e$ estimated from `source_oof` autocovariance, or `0` free params on fixed $K$); preserves single-window MAP fit `[Supported by mathematical derivation]`.
6. **Parameter count & compute cost:** **`0` new learned weights** (`4` scalar intra-file correlation parameters $\hat{\rho}_e$ estimated from source recordings); `< 1 s` CPU inference overhead `[Supported by mathematical derivation]`.
7. **Expected advantages:** Expected to reduce single-window `z_std` inside stationary runs by $\sqrt{K_{\text{eff}}}$, lifting `W2_35` segment-level recall toward its `>90%` file-mean regime while preserving realistic recording-level uncertainty `[Plausible but not yet experimentally validated]`.
8. **Potential failure mechanisms:** Cannot fix systematic mean-logit bias (e.g. if a future file has negative `z_mean`) and **must never be compared directly against single-window (`K=1`) metrics** as if it were a stronger single-window model `[Supported by mathematical derivation]`.
9. **Differences from `027` & `A1`:** Replaces ad-hoc window confidence weighting (`aggregate_record` Scheme B in `024/decision_024.py`) with statistically valid ICC-discounted log-odds & non-shrinking epistemic aggregation.
10. **Experiments required:** Evaluate cleanly as `E4` strictly at matched segment horizons (`K=4, 8, 16`) alongside single-window (`K=1`) Candidate 1 metrics (`06_ABLATION_EXPERIMENT_PLAN.md`) `[Requires additional experiments]`.

---

## Side-by-Side Comparison & Priority Selection

| Dimension | Candidate 1 (`Hier-SOIP`) | Candidate 2 (`MS-PhyWave`) | Candidate 3 (`TempPool-HierState`) |
|---|---|---|---|
| **New Trainable Params** | `~1,697` (linear + `GAPGMPHead`) | `~320k–450k` | `0` (pools any base model) |
| **Compute Budget** | `< 1 min` CPU (+ frozen ckpts) | `6–12` GPU-hours | `< 1 s` CPU |
| **Overfitting Risk (`F=20` files)** | **Very Low** | **High** (Cond-1 file memorization) | **Near Zero** |
| **Targets Primary Bottleneck (`WB` drift + `CR1` nullspace + `T` distortion)** | **Yes — all 3 directly** | Indirectly (black-box CNN) | Only window variance ($K>1$) |
| **Selection Verdict** | **PRIORITY SELECTION (Next Stage)** | **Deferred to Phase 3 (contingent on C1 ceiling)** | **Attach as `E4` Segment/Record Layer** |

**Why Candidate 1 (`Hier-SOIP`) Must Be Prioritized:**  
Candidate 1 exploits our deepest Phase 1 + Phase 2 empirical finding: `ID-HierPhys` already separates `Wear` and `Broken` with `AUC = 0.9808–0.9894` (`wb_shift_and_perfile.csv`) using only linear models on `Order48`, and `W_head_2` achieves `99.97%–100%` G2 accuracy on `test`/`test_ood` (`track_b2a_mc_gapgmp.csv`). The gap is not lack of CNN capacity—deep `W_CAResNet` suffered catastrophic Condition-1 overfitting (`97.24% -> 59.20%` `test_ood`, `0.00%` Wear recall). Prioritizing Candidate 1 maximizes signal-to-overfitting ratio at near-zero GPU cost before risking heavy Candidate 2 training `[Directly supported by existing experimental evidence]`, `[Supported by mathematical derivation]`.
